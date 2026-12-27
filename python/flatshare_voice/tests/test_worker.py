"""The worker as LiveKit runs it: its start in each mode, and a call from its first request to its
end."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from livekit.agents import AgentServer, AgentSession, APIConnectOptions, APIError

from flatshare_voice import admission, worker
from flatshare_voice.protocol import AGENT_NAME

from .fakes import (
    CALL,
    REPO,
    SERVE,
    SESSION,
    SOCKETS,
    FakeJob,
    FakeSink,
    Gateway,
    Signals,
    eventually,
    frame,
    gateway,
    settings,
)
from .mocks import TRANSCRIPT, OpenAIMocks

ONCE = APIConnectOptions(max_retry=0)


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> Callable[[dict[str, str]], None]:
    """Sets the worker's environment."""
    for name in [name for name in os.environ if name.startswith("FLATSHARE_")]:
        monkeypatch.delenv(name)

    def set_to(env: dict[str, str]) -> None:
        for name, value in env.items():
            monkeypatch.setenv(name, value)

    return set_to


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[AgentServer]:
    """The servers given to LiveKit's command line, which runs none here."""
    servers: list[AgentServer] = []
    monkeypatch.setattr(worker.cli, "run_app", servers.append)
    monkeypatch.setattr(sys, "argv", ["flatshare-voice-worker", "start"])
    return servers


def test_a_wrong_setting_stops_the_worker_before_it_registers(environment, runs) -> None:
    # Read only with the first call, it would fail every call of a worker that seems to serve.
    environment(SOCKETS | {"FLATSHARE_EVENTS": "false"})
    with pytest.raises(SystemExit, match="flatshare-voice-worker: FLATSHARE_EVENTS must be"):
        worker.main()
    assert runs == []


def test_a_command_that_takes_no_calls_needs_no_settings(environment, runs, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["flatshare-voice-worker", "download-files"])
    worker.main()
    assert len(runs) == 1


def test_bench_mode_takes_every_call(environment, runs) -> None:
    environment(SOCKETS | {"FLATSHARE_IDLE_PROCESSES": "4"})
    worker.main()
    [server] = runs
    assert server.load_fnc() == 0.0
    assert server._request_fnc is None  # LiveKit then accepts each
    assert (server._agent_name, server._entrypoint_fnc) == (AGENT_NAME, worker.entrypoint)
    assert (server._host, server._num_idle_processes) == ("127.0.0.1", 4)


def test_serve_mode_takes_calls_by_capacity(environment, runs, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(admission.Monitor, "start", admission.Monitor.tick)  # without its thread
    status = tmp_path / "status.json"
    environment(SOCKETS | SERVE | {"FLATSHARE_VOICE_STATUS": str(status)})
    worker.main()
    [server] = runs
    gate = server._request_fnc.__self__
    assert isinstance(gate, admission.Admission) and gate.max_calls == 2
    assert server._load_threshold == 1.0
    # The first round has asked the gateway, which is not there: no call may come, and the file says
    # why.
    assert server.load_fnc() == 1.0
    written = json.loads(status.read_text())
    assert (written["mode"], written["max_calls"], written["admitting"]) == ("serve", 2, False)
    assert written["reason"].startswith("the engine does not serve: /ready on ")


def test_the_portable_node_waits_for_its_speech_server_and_places_no_call(monkeypatch) -> None:
    monkeypatch.setattr(admission.Monitor, "start", lambda _: None)
    profile = str(REPO / "deploy/portable/voice.json")
    speech = SOCKETS["FLATSHARE_STT_UDS"]  # one server for both
    portable = settings(
        **SERVE | {"FLATSHARE_SERVING_PROFILE": profile, "FLATSHARE_TTS_UDS": speech}
    )
    gate = worker.by_capacity(AgentServer(), portable)
    assert [(probe.service, probe.uds, probe.path) for probe in gate.probes] == [
        ("engine", SOCKETS["FLATSHARE_LLM_UDS"], "/ready"),
        ("speech server", speech, "/health"),
    ]
    assert gate.gateway is None


def test_a_process_loads_the_voice_activity_detector_before_its_call(environment, monkeypatch):
    environment(SOCKETS | {"FLATSHARE_AUDIO": "microphone"})
    monkeypatch.setattr(worker.silero.VAD, "load", lambda **options: options)
    process = FakeJob().proc
    worker.prewarm(process)
    assert process.userdata["vad"] == settings(FLATSHARE_AUDIO="microphone").vad_options()


class Session(Signals, AgentSession):
    """LiveKit's own session, which notes how it is started in the place of joining the room."""

    latest: Session

    async def start(self, agent: Any, **options: Any) -> None:
        self._agent, self.start_options = agent, options
        self.sink = self.output.audio = FakeSink()
        Session.latest = self


@pytest.fixture
def start(environment, monkeypatch, sockets) -> Callable[..., Any]:
    """Starts a call at a gateway, as LiveKit does once a process has its job."""
    monkeypatch.setattr(worker, "AgentSession", Session)

    async def call(fake: Gateway, **env: str) -> tuple[Session, FakeJob]:
        speech = {
            f"FLATSHARE_{server.upper()}_UDS": str(sockets / f"phastform-{server}.sock")
            for server in ("stt", "tts")
        }
        environment({"FLATSHARE_LLM_UDS": fake.path} | speech | env)
        job = FakeJob()
        await worker.entrypoint(job)
        return Session.latest, job

    return call


@pytest.mark.parametrize(("switch", "told"), [("on", ["session_closed"]), ("off", [])])
def test_a_served_call_from_its_start_to_its_end(start, sockets, switch, told) -> None:
    async def scenario() -> tuple[Session, FakeJob, Gateway]:
        async with gateway(sockets) as fake:
            session, job = await start(fake, **SERVE, FLATSHARE_EVENTS=switch)
            await session.hold_a_call()
            await eventually(lambda: fake.chats)
            await job.end()
            return session, job, fake

    session, job, fake = asyncio.run(scenario())
    # The session is LiveKit's, as the settings have it.
    assert session.vad is job.proc.userdata["vad"]
    assert session.current_agent.instructions == worker.INSTRUCTIONS
    options = session.options
    assert (options.endpointing["min_delay"], options.endpointing["max_delay"]) == (0.5, 3.0)
    assert options.interruption["min_duration"] == 0.6 and options.aec_warmup_duration == 3.0
    patience = session._conn_options.llm_conn_options
    assert (patience.max_retry, patience.timeout) == (1, 30.0)
    assert session.start_options["room"] is job.room and session.start_options["record"] is False
    assert session.start_options["room_options"].delete_room_on_close
    # The gateway places the call, hears of its turn, may be told that it ended, and gets the place
    # back.
    assert fake.asked == [f"place {SESSION}", f"end {SESSION}"]
    assert fake.placements[0]["reason"] == "start"
    assert [chat["max_tokens"] for chat in fake.chats] == [1]
    assert {headers["x-session-id"] for headers in fake.headers} == {SESSION}
    assert fake.events() == told


def test_a_measured_call_tells_the_gateway_every_event_and_nothing_else(start, sockets) -> None:
    async def scenario() -> tuple[Session, Gateway]:
        async with gateway(sockets) as fake:
            session, job = await start(fake, FLATSHARE_TURN_DETECTION="vad")
            await session.hold_a_call()
            await job.end()
            return session, fake

    session, fake = asyncio.run(scenario())
    options = session.options
    assert (options.endpointing["min_delay"], options.endpointing["max_delay"]) == (0.5, 3.0)
    assert options.aec_warmup_duration is None
    assert fake.events() == list(CALL)
    assert fake.asked == fake.chats == []


def test_a_call_whose_node_fails_asks_for_another_when_the_caller_speaks(start, sockets) -> None:
    async def scenario() -> Gateway:
        async with gateway(sockets) as fake:
            session, job = await start(fake, **SERVE)
            with pytest.raises(APIError):  # nothing listens on the node's socket
                await session.stt.recognize([frame()], conn_options=ONCE)
            session.user("speaking")
            await eventually(lambda: len(fake.placements) == 2)
            await job.end()
            return fake

    fake = asyncio.run(scenario())
    assert fake.placements[1]["reason"] == "node_failed"
    assert fake.placements[1]["failed_node"] == "gray"


def test_without_nodes_a_call_uses_the_configured_sockets(start, sockets: Path) -> None:
    async def scenario(mocks: OpenAIMocks) -> Gateway:
        env = {
            "FLATSHARE_STT_UDS": mocks.stt_uds,
            "FLATSHARE_TTS_UDS": mocks.tts_uds,
            "FLATSHARE_STT_MODEL": "whisper-mlx",
            "FLATSHARE_TTS_MODEL": "kokoro-mlx",
            "FLATSHARE_TTS_VOICE": "bm_george",
        }
        async with gateway(sockets) as fake:
            fake.refusal = "not_found"  # as a gateway answers that has no such route
            session, job = await start(fake, **SERVE | env)
            heard = await session.stt.recognize([frame()], conn_options=ONCE)
            assert heard.alternatives[0].text == TRANSCRIPT
            async with session.tts.synthesize("Hello there.", conn_options=ONCE) as speech:
                assert [audio async for audio in speech]
            await job.end()
            return fake

    with OpenAIMocks(sockets, speech_seconds=0.2) as mocks:
        fake = asyncio.run(scenario(mocks))
        [transcription], [speech] = mocks.transcriptions(), mocks.speech_requests()
    assert transcription.fields["model"] == "whisper-mlx"
    assert (speech.body["model"], speech.body["voice"]) == ("kokoro-mlx", "bm_george")
    assert fake.asked == [f"place {SESSION}"]  # and there is no place to give back
