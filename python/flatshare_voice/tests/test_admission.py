"""Serve mode's admission: the calls the worker takes, what it tells LiveKit, and its status file."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web
from livekit.agents import AgentServer, AssignmentTimeoutError, JobExecutorType, ipc, utils
from livekit.protocol import agent

from flatshare_voice.admission import Admission, Availability, Monitor, ServiceProbe

from .fakes import REPO, SERVING, eventually, gateway, serving


class Request:
    """A call that LiveKit offers. Once accepted, it runs when LiveKit has assigned its job, which
    ends with ``error`` if LiveKit does not."""

    def __init__(
        self,
        calls: list[Any],
        log: list[str] | None = None,
        *,
        room: str = "RM_a",
        assigned: asyncio.Event | None = None,
        error: Exception | None = None,
    ) -> None:
        self.room = SimpleNamespace(sid=room)
        self.calls, self.log = calls, [] if log is None else log
        self.assigned, self.error = assigned, error

    async def accept(self) -> None:
        self.log.append(f"accept {self.room.sid}")
        if self.assigned is not None:
            await self.assigned.wait()
        if self.error is not None:
            raise self.error
        self.calls.append(self)

    async def reject(self, *, terminate: bool = True) -> None:
        assert terminate is False  # so that another worker may take it
        self.log.append(f"refuse {self.room.sid}")


def service(name: str = "engine") -> ServiceProbe:
    """A service that is ready. The tests say when it is not."""
    probe = ServiceProbe("/none.sock", "/ready", name)
    probe.ready, probe.why = True, "/ready answered 200"
    return probe


# The gate


def test_the_load_is_the_share_of_calls_and_full_while_none_may_come(tmp_path: Path) -> None:
    calls, engine, drain = [], service(), tmp_path / "drain"
    admission = Admission(2, calls.__len__, probes=[engine], drain=drain)
    loads = []
    for call in range(4):
        loads.append(admission.load())
        calls.append(call)
    assert loads == [0.0, 0.5, 1.0, 1.0]
    calls.clear()
    engine.ready, engine.why = False, "/ready answered 503: warming"
    assert admission.load() == 1.0
    assert admission.closed() == "the engine does not serve: /ready answered 503: warming"
    engine.ready = True
    drain.touch()
    assert admission.load() == 1.0
    assert admission.closed() == f"draining: {drain} exists"
    drain.unlink()
    assert admission.load() == 0.0 and admission.closed() is None


def test_calls_that_come_together_are_taken_up_to_max_calls_exactly() -> None:
    async def scenario() -> None:
        calls, log, assigned = [], [], asyncio.Event()
        admission = Admission(2, calls.__len__)
        requests = [Request(calls, log, room=f"RM_{n}", assigned=assigned) for n in range(3)]
        tasks = [asyncio.create_task(admission.request(request)) for request in requests]
        await asyncio.sleep(0.01)
        # Two are accepted and do not run yet. LiveKit only guesses how much they will load.
        assert (admission.accepting, admission.calls(), admission.load()) == (2, 2, 1.0)
        assigned.set()
        await asyncio.gather(*tasks)
        assert (admission.accepting, len(calls), admission.refused) == (0, 2, 1)
        calls.pop()  # a call ends, and the next is taken
        await admission.request(Request(calls, log, room="RM_3"))
        assert log == ["accept RM_0", "accept RM_1", "refuse RM_2", "accept RM_3"]

    asyncio.run(scenario())


def test_no_call_is_taken_while_the_gate_is_closed(tmp_path: Path) -> None:
    calls, log, engine, drain = [], [], service(), tmp_path / "drain"
    admission = Admission(9, calls.__len__, probes=[engine], drain=drain)

    def offer(room: str) -> None:
        asyncio.run(admission.request(Request(calls, log, room=room)))

    engine.ready = False
    offer("engine-down")
    engine.ready = True
    offer("serving")
    drain.touch()
    offer("draining")
    drain.unlink()
    offer("open")
    assert log == ["refuse engine-down", "accept serving", "refuse draining", "accept open"]


def test_livekit_holds_the_worker_full_at_max_calls() -> None:
    # LiveKit's own check, over the load that the worker gives it. Its process pool is a stand-in.
    def available(calls: int, **options: Any) -> bool:
        server = AgentServer(**options)
        server._devmode, server._reserved_slots, server._worker_load = False, 0, 0.0
        running = [SimpleNamespace(running_job=object())] * calls
        server._proc_pool = SimpleNamespace(processes=running)
        asyncio.run(server._refresh_worker_load())
        return server._is_available()

    calls: list[Any] = []
    admission = Admission(2, calls.__len__)
    found = []
    for call in range(4):
        found.append(available(call, load_fnc=admission.load, load_threshold=1.0))
        calls.append(call)
    assert found == [True, True, False, False]
    assert available(6, load_fnc=lambda: 0.0)  # bench mode


# A call's place at the gateway


def test_a_call_that_does_not_run_gives_its_place_back(sockets: Path) -> None:
    async def scenario() -> list[str]:
        async with gateway(sockets) as fake:
            calls: list[Any] = []
            admission = Admission(2, calls.__len__, gateway=fake.path)
            # LiveKit assigns the job to nobody.
            lost = Request(calls, fake.asked, room="RM_lost", error=AssignmentTimeoutError())
            with pytest.raises(AssignmentTimeoutError):
                await admission.request(lost)
            fake.refusal = "no_call_slot"
            await admission.request(Request(calls, fake.asked, room="RM_full"))
            fake.refusal = None
            await admission.request(Request(calls, fake.asked, room="RM_ok"))
            assert (admission.accepting, admission.refused, len(calls)) == (0, 1, 1)
            return fake.asked

    assert asyncio.run(scenario()) == [
        *("place voice-RM_lost", "accept RM_lost", "end voice-RM_lost"),
        *("place voice-RM_full", "end voice-RM_full", "refuse RM_full"),
        *("place voice-RM_ok", "accept RM_ok"),
    ]


def test_a_call_that_is_being_placed_holds_its_line(sockets: Path) -> None:
    async def scenario() -> list[str]:
        async with gateway(sockets) as fake:
            calls: list[Any] = []
            admission = Admission(1, calls.__len__, gateway=fake.path)
            fake.open.clear()
            first = asyncio.create_task(admission.request(Request(calls, fake.asked, room="RM_1")))
            await asyncio.sleep(0.05)
            await admission.request(Request(calls, fake.asked, room="RM_2"))
            fake.open.set()
            await first
            return fake.asked

    assert asyncio.run(scenario()) == ["place voice-RM_1", "refuse RM_2", "accept RM_1"]


@pytest.mark.parametrize("stop", ["drain", "speech server", "cancel"])
def test_a_gate_that_closes_during_the_placement_gives_the_place_back(
    sockets: Path, stop: str
) -> None:
    async def scenario() -> list[str]:
        async with gateway(sockets) as fake:
            calls: list[Any] = []
            speech, drain = service("speech server"), sockets / "drain"
            admission = Admission(1, calls.__len__, probes=[speech], drain=drain, gateway=fake.path)
            fake.open.clear()
            never = asyncio.Event()
            request = Request(calls, fake.asked, room="RM_1", assigned=never)
            pending = asyncio.create_task(admission.request(request))
            await asyncio.sleep(0.05)
            if stop == "drain":
                drain.touch()
            elif stop == "speech server":
                speech.ready = False
            fake.open.set()
            if stop == "cancel":
                await asyncio.sleep(0.05)  # LiveKit has the answer, and the job does not come
                pending.cancel()
            await eventually(pending.done)
            assert admission.accepting == 0
            drain.unlink(missing_ok=True)
            speech.ready = True
            await admission.request(Request(calls, fake.asked, room="RM_2"))
            return fake.asked

    after = {"cancel": ["accept RM_1", "end voice-RM_1"]}
    assert asyncio.run(scenario()) == [
        "place voice-RM_1",
        *after.get(stop, ["end voice-RM_1", "refuse RM_1"]),
        *("place voice-RM_2", "accept RM_2"),
    ]


# The services, and the status file


@pytest.mark.parametrize(
    ("path", "status", "body", "ready", "why"),
    [
        ("/ready", 200, "ready\n", True, "/ready answered 200"),
        ("/ready", 503, "warming\nthe engine starts\n", False, "/ready answered 503: warming"),
        # A gateway that has no /ready says nothing of its engine.
        ("/ready", 404, "", True, "/ready answered 404: calls are taken by capacity alone"),
        ("/ready", 405, "", True, "/ready answered 405: calls are taken by capacity alone"),
        ("/health", 404, "missing", False, "/health answered 404: missing"),
    ],
)
def test_a_service_is_ready_when_it_says_so(
    sockets: Path, path: str, status: int, body: str, ready: bool, why: str
) -> None:
    async def answer(_: web.Request) -> web.Response:
        return web.Response(status=status, text=body)

    async def scenario() -> ServiceProbe:
        async with serving(sockets / "service.sock", [web.get(path, answer)]):
            probe = ServiceProbe(str(sockets / "service.sock"), path)
            assert (probe.ready, probe.why) == (False, "not asked yet")
            await asyncio.to_thread(probe.ask)
            return probe

    probe = asyncio.run(scenario())
    assert (probe.ready, probe.why) == (ready, why)
    probe.ask()  # and nobody is there now
    assert not probe.ready
    assert probe.why.startswith(f"{path} on {sockets}/service.sock did not answer: ")


def test_the_status_file_says_what_the_worker_runs_and_whether_it_takes_calls(
    sockets: Path,
) -> None:
    status = sockets / "voice-worker.json"
    settings = {
        "mode": "serve",
        "max_calls": 2,
        "audio": "microphone",
        "turn_detection": "model",
        "turn_hints": True,
    }
    calls: list[Any] = ["a call"]
    said = []

    async def scenario() -> None:
        async with gateway(sockets) as fake:
            engine = ServiceProbe(fake.path, "/ready")
            admission = Admission(2, calls.__len__, probes=[engine])
            monitor = Monitor(
                admission, status, settings, lambda: said.append(admission.closed() is None)
            )

            async def written() -> dict[str, Any]:
                await asyncio.to_thread(monitor.tick)
                return json.loads(status.read_text())

            first = await written()
            assert first | settings | {"schema": 1, "pid": os.getpid(), "refused": 0} == first
            assert (first["active_calls"], first["admitting"]) == (1, True)
            assert first["reason"] == "1 of 2 calls"
            # What deploy/bin/serving-check asks of a release.
            check = [sys.executable, str(REPO / "deploy/bin/serving-check"), str(SERVING)]
            command = [*check, "--voice", str(status), "--voice-pid", str(os.getpid())]
            done = await asyncio.to_thread(
                subprocess.run, command, capture_output=True, text=True, check=False
            )
            assert done.returncode == 0, done.stdout + done.stderr

            calls.append("another")
            full = await written()
            assert (full["admitting"], full["reason"]) == (False, "2 of 2 calls")
            calls.clear()
            fake.ready = (503, "drained\n")
            down = await written()
            assert down["admitting"] is False
            assert down["reason"] == "the engine does not serve: /ready answered 503: drained"
            await written()

    asyncio.run(scenario())
    # LiveKit hears of the gate as it opens and closes, and not each time it is looked at.
    assert said == [True, False]
    assert [path.name for path in sockets.glob("*json*")] == ["voice-worker.json"]


# What LiveKit is told, and when


class CallProcess:
    """A call's process in the SDK's pool, which holds the job until the process has gone."""

    def __init__(self) -> None:
        self.running_job = object()
        self.exited = asyncio.Event()

    async def join(self) -> None:
        await self.exited.wait()


async def statuses_after_a_call_ends(at_once: bool) -> list[agent.UpdateWorkerStatus]:
    """What a worker of two calls tells LiveKit when one of them ends. The server is as its ``run()``
    sets it up, with the SDK's own process pool, but without a connection."""
    server = AgentServer(load_fnc=lambda server: len(server.active_jobs) / 2, load_threshold=1.0)
    availability = Availability(server) if at_once else None
    loop = asyncio.get_running_loop()
    server._devmode = False
    server._msg_chan = utils.aio.Chan[agent.WorkerMessage](128, loop=loop)
    server._previous_status = agent.WorkerStatus.WS_FULL
    server._worker_load, server._reserved_slots = 1.0, 0
    pool = server._proc_pool = ipc.proc_pool.ProcPool(
        initialize_process_fnc=lambda _: None,
        job_entrypoint_fnc=lambda _: None,
        session_end_fnc=None,
        simulation_end_fnc=None,
        num_idle_processes=0,
        initialize_timeout=10.0,
        close_timeout=10.0,
        session_end_timeout=10.0,
        inference_executor=None,
        job_executor_type=JobExecutorType.PROCESS,
        mp_ctx=multiprocessing.get_context("spawn"),
        memory_warn_mb=0,
        memory_limit_mb=0,
        http_proxy=None,
        loop=loop,
    )
    ends, goes_on = CallProcess(), CallProcess()
    pool._executors.extend([ends, goes_on])
    server.emit("worker_started")
    ends.exited.set()
    await pool._monitor_process_task(ends)
    if availability is not None:
        await asyncio.gather(*availability.sending)
    sent = []
    while not server._msg_chan.empty():
        sent.append(server._msg_chan.recv_nowait().update_worker)
    return sent


def test_livekit_hears_of_a_free_line_as_soon_as_a_call_ends() -> None:
    assert (
        asyncio.run(statuses_after_a_call_ends(at_once=False)) == []
    )  # until the SDK's next round
    [update] = asyncio.run(statuses_after_a_call_ends(at_once=True))
    available = agent.WorkerStatus.WS_AVAILABLE
    assert (update.status, update.load, update.job_count) == (available, 0.5, 1)


def test_the_monitors_thread_reaches_livekit_once_the_worker_has_started() -> None:
    async def scenario() -> list[str]:
        sent = []

        async def note(what: str) -> None:
            sent.append(what)

        server = AgentServer(load_fnc=lambda: 0.0)
        server._proc_pool = SimpleNamespace(on=lambda *_: None)
        server._refresh_worker_load = lambda: note("load")
        server._update_worker_status = lambda: note("status")
        availability = Availability(server)
        await asyncio.to_thread(availability.changed)  # too early: it registers with its true state
        server.emit("worker_started")
        await asyncio.to_thread(availability.changed)
        await asyncio.gather(*availability.sending)
        return sent

    assert asyncio.run(scenario()) == ["load", "status"]
