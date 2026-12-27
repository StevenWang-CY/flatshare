"""``flatshare-bench e2 run``: measure one configuration beside its load, into a run directory (:func:`run_point`).

:meth:`Point.measure` is the run, step by step; this package's README says what each is for. The calls are the window
that every number covers, or, without calls, ``[agents] window_s`` of the replay. A failure at any step ends the run:
``run.json`` says ``"status": "failed"`` and why, and everything the run started is stopped. The GPU node's engine is
checked and never switched: ``benchmarks/e2/campaign.sh`` does that.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import shutil
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from flatshare_bench.e2.arm import Arm, E2Error, arm_record, flag_values, load_arm
from flatshare_bench.e2.configure import check_node, configure, reach_node
from flatshare_bench.e2.engine import (
    check_engine,
    describe_engine,
    profile_flags,
    reset_prefix_cache,
)
from flatshare_bench.e2.host import (
    GATEWAY,
    WORKER,
    Host,
    Node,
    Systemd,
    exclusive,
    read_env,
    redacted,
)
from flatshare_bench.e2.replay import STOP_S, Replay, Sessions
from flatshare_bench.e2.rundir import RunRecord, fresh, stale_install, versions, write_json
from flatshare_bench.e2.summary import (
    OUTCOMES,
    gateway_request_lines,
    kv_values,
    logged_requests,
    render,
    summarize_point,
    worker_lines,
)
from flatshare_bench.e2.tools import NEEDS_WAITID, Process, pause, tool_scope, until
from flatshare_bench.transport import client, fetch
from flatshare_stats import metric_samples

REPLAY_S = 10800
"""How long AIPerf is told to replay: longer than any calls, after which it is stopped."""
CALL_TURN_S = 130.0
"""The longest a call's turn can take: the line, a reply, an interruption and its reply, the quiet wait."""
CALLERS_EXIT_S = 120.0
"""The longest the callers may take to exit once their calls ended, writing the calls' audio if asked to."""
SESSIONS_END_S = 30.0
"""How long the worker's sessions may take to log their end once the callers have left."""
GATEWAY_IDLE_S = 30.0
"""How long the gateway may take to end its requests once the run's tools have stopped."""
BUSY = ("flatshare_gateway_streams_active", "flatshare_gateway_admission_waiting")
"""The gateway's gauges that are zero when it is idle: the responses it relays and the requests it holds back."""
KV_SAMPLE_S = 0.5
"""How often a run with agents samples the engine's KV cache unless told otherwise."""


def run_point(
    arm_file: Path,
    out: Path,
    host: Host | None = None,
    systemd: Systemd | None = None,
    *,
    node: str | None = None,
    gpu_source: Mapping[str, str | None] | None = None,
    agents_seed: int | None = None,
    kv_sample_s: float = KV_SAMPLE_S,
    save_audio: bool = False,
) -> dict[str, Any]:
    """Measure the configuration of ``arm_file`` into ``out`` and return its summary.

    ``node`` is the GPU node to measure, by default the host's own, and ``gpu_source`` each node's deployed revision,
    which run.json keeps. ``agents_seed`` replaces the file's ``[agents] seed``. The engine's KV cache is sampled
    every ``kv_sample_s`` seconds of the calls beside agents, or not at all when it is 0. ``save_audio`` has the
    callers keep each call's audio.
    """
    if not hasattr(os, "waitid"):
        raise E2Error(NEEDS_WAITID)
    if stale := stale_install():
        raise E2Error(stale)
    arm = load_arm(arm_file)
    host = host or Host.load()
    systemd = systemd or Systemd()
    on = host.node_for(node)
    if gpu_source is not None and on.name not in gpu_source:
        raise E2Error(
            f"the run measures {on.name}, and --gpu-source names {', '.join(gpu_source) or 'no node'}"
        )
    check_node(arm, host, on)
    seed = arm.agents.seed if agents_seed is None else agents_seed
    agents = arm.agents.sessions > 0
    with exclusive(host):
        fresh(out, "run.json", "run")
        shutil.copyfile(arm_file, out / "arm.toml")
        record = RunRecord(
            out / "run.json",
            {
                "kind": "e2-point",
                "name": arm.name,
                "status": "running",
                "host": platform.node(),
                "node": on.name,
                "started": time.time(),
                "arm": arm_record(arm),
                "versions": versions(host, gpu_source),
                "save_audio": save_audio,
                "agents_seed": seed if agents else None,
                "kv_sample_s": (kv_sample_s or None) if agents else None,
            },
        )
        try:
            record.end_leftovers(host)
            summary = Point(arm, out, host, on, systemd, record).measure()
        except BaseException as exc:
            record.fail(exc)
            raise
        record.finish()
        return summary


@dataclass
class Point:
    """One run of a configuration into ``out``. ``record`` holds its options and gets what each step finds."""

    arm: Arm
    out: Path
    host: Host
    node: Node
    systemd: Systemd
    record: RunRecord
    running: contextlib.ExitStack = field(default_factory=contextlib.ExitStack)
    """Stops what the run started, however it ends, the last first."""

    def measure(self) -> dict[str, Any]:
        with self.running:
            server, model = self._check_engine()
            self._configure_host()
            reset_prefix_cache(self.node.engine_url, server)
            # The gateway is idle now: the base of the check that its journal kept a line for each request.
            idle = (time.time(), _ended(self.host))
            replay = self._start_agents(model) if self.arm.agents.sessions else None
            start = self._snapshot("start")
            with self._kv_sampler():
                if self.arm.voice.callers:
                    end, callers = self._call(replay)
                else:
                    end, callers = self._agents_alone(replay, start), None
            self._snapshot("end")
            if callers is not None:
                _callers_exit(callers)
            self.record["window"] = {"start": start, "end": end}
            if replay is not None:
                self._stop_agents(replay)
            self._keep_logs(start, end, idle)
            return self._summarize(start, end)

    def _check_engine(self) -> tuple[str, str]:
        """Reach the engine and check that it is the one the file asks for; returns its server and its model."""
        host, node, record = self.host, self.node, self.record
        base = profile_flags(host.profile)
        record["profile"] = host.profile
        if host.preflight:
            record["preflight"] = preflight_summary(Path(host.preflight))
        if (reached := reach_node(node, self.systemd)) is not None:
            record.say(f"{node.name} through {node.tunnel}")
            record["tunnel"] = reached
        info = describe_engine(node.engine_url)
        write_json(self.out / "engine.json", redacted(info.config))
        engine = {"server": info.server, "version": info.version, "pool_tokens": info.pool_tokens}
        record["engine"] = engine  # before the check, which fails on a wrong engine
        record["engine"] = engine | {"flags": check_engine(self.arm.engine, info, base=base)}
        model = (flag_values(base) | flag_values(self.arm.engine.flags))["--model"]
        return info.server, model

    def _configure_host(self) -> None:
        arm, host, node = self.arm, self.host, self.node
        self.record.say(f"configuring the host for {arm.name}, GPU node {node.name}")
        self.record["cyan"] = configure(arm, host, self.systemd, node)
        until(
            lambda: _ready(host.gateway_url),
            60.0,
            f"{host.gateway_url}/ready did not answer within 60 s: the engine or the router is down",
        )

    def _start_agents(self, model: str) -> Replay:
        """Start the replay, and return once it has run for the warm-up."""
        agents, seed = self.arm.agents, self.record["agents_seed"]
        self.record.say(f"AIPerf: {agents.sessions} session trees through the gateway, seed {seed}")
        what = Sessions(agents.sessions, agents.data, seed, agents.think_cap, model)
        replay = Replay(self.host, self.out, what, REPLAY_S)
        self.running.callback(replay.stop, STOP_S)
        replay.warm_up(agents.warmup, self.record.say)
        return replay

    def _kv_sampler(self) -> contextlib.AbstractContextManager[Any]:
        interval = self.record["kv_sample_s"]
        if interval is None:
            return contextlib.nullcontext()
        return KvSampler(self.node.engine_url, self.out / "metrics" / "engine-kv.csv", interval)

    def _call(self, replay: Replay | None) -> tuple[float, Process]:
        """Play the calls, which the replay must outlast; returns when they ended, and the callers, which may still
        be writing the calls' audio."""
        voice = self.arm.voice
        warmup = f" after {voice.warmup_turns} warm-up" if voice.warmup_turns else ""
        self.record.say(f"calls: {voice.callers} callers, {voice.turns} turns each{warmup}")
        options = {
            "--corpus": self.host.root / "data" / "callers",
            "--callers": voice.callers,
            "--turns": voice.turns,
            "--barge-in": voice.barge_in,
            "--seed": voice.seed,
            "--warmup-turns": voice.warmup_turns,
            "--out": self.out / "bots",
        }
        command = [*self.host.callers("bots"), *(str(w) for item in options.items() for w in item)]
        if self.record["save_audio"]:
            command.append("--save-audio")
        env = os.environ | read_env(self.host.config / "livekit.env")
        log, scope = self.out / "bots.log", tool_scope(self.host)
        callers = Process("flatshare-voice bots", command, log, env, scope)
        self.running.callback(callers.stop, 30.0)
        deadline = time.monotonic() + CALL_TURN_S * (voice.warmup_turns + voice.turns) + 120
        ended = self.out / "bots" / "summary.json"  # written as the calls end, before any audio
        while not callers.exited() and not ended.exists():
            if replay is not None and replay.exited():
                raise replay.failure("exited while the calls ran, so its load did not cover them")
            if time.monotonic() > deadline:
                raise callers.failure("did not finish in time")
            pause()
        end = time.time()
        if not ended.exists():  # they exited before their calls ended
            _callers_exit(callers)
        return end, callers

    def _agents_alone(self, replay: Replay | None, start: float) -> float:
        """The window of a run without calls, from ``start``; returns when it ended."""
        assert replay is not None  # load_arm: a run without calls has agents
        window_s = self.arm.agents.window_s
        self.record.say(f"no calls: the agents alone for {window_s:g} s")
        while (left := start + window_s - time.time()) > 0:
            if replay.exited():
                raise replay.failure("exited during the window, so its load did not cover it")
            pause(left)
        return time.time()

    def _snapshot(self, when: str) -> float:
        """Save the ``/metrics`` of the gateway and the engine; returns the time it finished."""
        metrics = self.out / "metrics"
        metrics.mkdir(exist_ok=True)
        for name, address in (
            ("gateway", self.host.gateway_socket),
            ("engine", self.node.engine_url),
        ):
            try:
                (metrics / f"{name}-{when}.prom").write_text(fetch(address))
            except httpx.HTTPError as exc:
                raise E2Error(f"GET /metrics from {address}: {exc}") from None
        return time.time()

    def _stop_agents(self, replay: Replay) -> None:
        self.record.say("stopping AIPerf")
        self.record["aiperf"] = {"exit_status": replay.stop(STOP_S)}
        if replay.status:
            raise replay.failure("failed when stopped")

    def _keep_logs(self, start: float, end: float, idle: tuple[float, tuple[float, float]]) -> None:
        """Keep the gateway's request lines of the window (gateway.jsonl), once its journal is known to have them all,
        and the worker's journal of the calls (voice-worker.log)."""
        if lines := gateway_request_lines(self.systemd.journal(GATEWAY, start, until=end)):
            (self.out / "gateway.jsonl").write_text("".join(f"{line}\n" for line in lines))
        self.record["gateway_log"] = _check_gateway_log(self.host, self.systemd, idle)
        if self.arm.voice.callers:
            journal = _worker_journal(self.systemd, start, self.arm.voice.callers)
            (self.out / "voice-worker.log").write_text(journal)

    def _summarize(self, start: float, end: float) -> dict[str, Any]:
        arm = self.arm
        try:
            metrics = summarize_point(
                self.out,
                start,
                end,
                agents=arm.agents.sessions > 0,
                warmup_turns=arm.voice.warmup_turns,
                calls=arm.voice.callers > 0,
            )
        except ValueError as exc:
            raise E2Error(str(exc)) from None
        summary = {"name": arm.name, "arm": arm.arm, "label": arm.label} | metrics
        write_json(self.out / "summary.json", summary)
        self.record.say(render(summary))
        return summary


def preflight_summary(path: Path) -> dict[str, Any]:
    """What a record keeps of a single host's preflight: when it ran, and each check that was not ok with its reason
    and what it changes in what the results mean."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {"path": str(path), "error": f"{type(exc).__name__}: {exc}"}
    return {
        "path": str(path),
        "time": data.get("time"),
        "counts": data.get("counts"),
        "not_ok": [
            {key: check.get(key) for key in ("check", "status", "value", "reason", "effect")}
            for check in data.get("checks", [])
            if check.get("status") != "ok"
        ],
    }


def _ready(address: str) -> bool:
    with contextlib.suppress(httpx.HTTPError), client(address, timeout=5) as http:
        return http.get("/ready").status_code == 200
    return False


def _callers_exit(callers: Process) -> None:
    """Wait for the callers to exit, and check how."""
    deadline = time.monotonic() + CALLERS_EXIT_S
    while not callers.exited():
        if time.monotonic() > deadline:
            raise callers.failure("did not exit after the calls")
        pause()
    if callers.stop() not in (0, 3):  # 3: some turns failed, which the summary counts
        raise callers.failure("failed")


def _ended(host: Host) -> tuple[float, float]:
    """The requests the gateway has ended, and those it relays or holds back, from its metrics."""
    ended = busy = 0.0
    for name, _, value in metric_samples(fetch(host.gateway_socket), (OUTCOMES, *BUSY)):
        if name == OUTCOMES:
            ended += value
        else:
            busy += value
    return ended, busy


def _check_gateway_log(
    host: Host, systemd: Systemd, idle: tuple[float, tuple[float, float]]
) -> dict[str, int]:
    """Check that the gateway's journal has a line for every request it ended since ``idle``, a moment when it was
    idle (the time, and :func:`_ended`): the first bytes come from those lines, and journald drops lines that come
    faster than its limit. It waits for the gateway to be idle again, so that both counts end at one moment."""
    since, (before, _) = idle
    deadline = time.monotonic() + GATEWAY_IDLE_S
    last = None
    while True:
        ended, busy = _ended(host)
        if busy == 0 and ended == last:
            break
        if time.monotonic() > deadline:
            raise E2Error(
                f"the gateway did not go idle within {GATEWAY_IDLE_S:.0f} s after the run's tools stopped"
            )
        last = ended
        pause()
    now = time.time()
    lines = [
        request
        for at, request in logged_requests(systemd.journal(GATEWAY, since, until=now))
        if since < at <= now and "class" in request and "outcome" in request
    ]
    counted = round(ended - before)
    if len(lines) != counted:
        raise E2Error(
            f"the gateway's journal kept {len(lines)} request lines of the {counted} requests it ended "
            "during the run: journald dropped some, and the first bytes would come from the rest"
        )
    return {"request_lines": len(lines), "requests_ended": counted}


def _worker_journal(systemd: Systemd, since: float, calls: int) -> str:
    """The worker's journal of the calls, once each call's session has logged its end: a session ends when its room is
    deleted, and sends its last events after that."""
    deadline = time.monotonic() + SESSIONS_END_S
    while True:
        journal = systemd.journal(WORKER, since, until=time.time())
        turns, sessions = worker_lines(journal)
        if len(sessions) >= calls or not (turns or sessions) or time.monotonic() > deadline:
            return journal
        pause()


class KvSampler:
    """Samples the engine's KV cache use and its running and waiting requests every ``interval`` seconds while its
    context is open, a line each into ``path``. A sample without an answer is left out.

    It keeps one connection: through the tunnel a new one is an SSH session on the GPU node, whose CPU would pay for it
    twice a second while the node is measured. A request that fails drops it, and the next sample opens another.
    """

    def __init__(self, address: str, path: Path, interval: float) -> None:
        self.address = address
        self.path = path
        self.interval = interval
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self) -> None:
        self._thread.start()

    def __exit__(self, *exc: object) -> None:
        self._stopped.set()
        self._thread.join()

    def _sample(self) -> None:
        http: httpx.Client | None = None
        with self.path.open("w") as samples:
            samples.write("time,kv_cache_usage,running,waiting\n")
            while not self._stopped.is_set():
                at = time.time()
                values = None
                try:
                    http = http or client(self.address, timeout=2.0)
                    response = http.get("/metrics")
                    response.raise_for_status()
                    values = kv_values(response.text)
                except httpx.HTTPError:
                    if http is not None:
                        http.close()
                    http = None
                if values is not None:
                    samples.write(f"{at:.6f}," + ",".join(f"{v:g}" for v in values) + "\n")
                    samples.flush()
                self._stopped.wait(max(0.0, at + self.interval - time.time()))
        if http is not None:
            http.close()
