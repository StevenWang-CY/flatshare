"""A soak's load: the callers (:class:`Calls`) and AIPerf (:class:`Agents`).

Each runs for the whole window. A run that ends sooner is followed by another, after a wait that grows while the runs
keep ending soon after their start. Every run has an entry in soak.json (``calls_runs``, ``agents_runs``) and a
directory (``calls/run-NNN``, ``agents/run-NNN``).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flatshare_bench.e2.host import Host, read_env
from flatshare_bench.e2.replay import STOP_S, Replay, Sessions
from flatshare_bench.e2.tools import Process, tool_scope
from flatshare_bench.soak.options import SoakOptions
from flatshare_bench.soak.rundir import SoakRecord

BACKOFF_S = (10.0, 30.0, 120.0, 600.0)
"""How long to wait before the next run: the first after a run that lasted, and one further for each run in a row that
ended within ``QUICK_S`` of its start."""
QUICK_S = 300.0
LEFT_S = 60.0
"""No run starts with less of the window than this left."""
OUTLAST_S = 300
"""How much longer than the window AIPerf is told to replay. The soak stops it, after the calls."""
LAST_TURN_S = 150.0
"""How long the callers may take to end each call with its current turn once interrupted."""
HANG_UP_S = 30.0
"""How long they may take to hang up at a second interruption, and to write their summary."""
HURRIED_S = 10.0
"""How long a program gets to end once the soak has to end soon."""


class Signals:
    """SIGINT and SIGTERM while the soak runs. The first ends it (``first`` is its name), the second makes it hurry,
    and a third aborts it."""

    def __init__(self) -> None:
        self.first: str | None = None
        self.hurry = False

    def __enter__(self) -> Signals:
        self._previous = {s: signal.signal(s, self._take) for s in (signal.SIGINT, signal.SIGTERM)}
        return self

    def __exit__(self, *exc: object) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)

    def _take(self, signum: int, _frame: object) -> None:
        name = signal.Signals(signum).name
        if self.first is None:
            self.first = name
        elif not self.hurry:
            self.hurry = True
        else:
            raise KeyboardInterrupt(name)


@dataclass
class Run:
    """One run of a program: its process, its entry in the record and its directory."""

    process: Process
    info: dict[str, Any]
    directory: Path


class Load:
    """A program that runs for the whole window, in as many runs as that takes."""

    kind: str
    """``calls`` or ``agents``, which names its runs in the record."""

    def __init__(
        self, options: SoakOptions, host: Host, record: SoakRecord, signals: Signals
    ) -> None:
        self.options = options
        self.host = host
        self.record = record
        self.signals = signals
        self.run: Run | None = None
        self.quick = 0
        """How many runs in a row ended soon after their start."""
        self.next_at = 0.0
        """When the next run may start."""

    def start(self, left: float) -> None:
        """Start a run for the ``left`` seconds of the window."""
        raise NotImplementedError

    def result(self, run: Run) -> dict[str, Any]:
        """What a run's own summary adds to its entry in the record."""
        raise NotImplementedError

    def ends_at(self, run: Run) -> float:
        """When a run is to end by itself."""
        return run.info["started"] + run.info["duration_s"]

    def tend(self, end: float) -> None:
        """Take note of a run that has ended, and start the next one when it may, in the window until ``end``."""
        if self.run is not None and self.run.process.exited():
            self._ended(self.run)
        now = time.time()
        if self.run is None and now >= self.next_at and end - now > LEFT_S:
            self.start(end - now)

    def resume(self) -> None:
        """Let a run start at once, as after a pause."""
        self.quick, self.next_at = 0, 0.0

    def _next(self) -> tuple[int, Path]:
        """The next run's number and its directory."""
        number = len(self.record[f"{self.kind}_runs"])
        directory = self.record.path.parent / self.kind / f"run-{number:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        return number, directory

    def _started(self, run: Run, **event: Any) -> None:
        self.run = run
        key = f"{self.kind}_runs"
        self.record[key] = [*self.record[key], run.info]
        self.record.event({"event": f"{self.kind}_started", "run": run.info["run"], **event})

    def _ended(self, run: Run) -> None:
        """Record a run that ended by itself, and set when the next may start."""
        status, now = run.process.stop(), time.time()
        if status == 0 and now >= self.ends_at(run) - 5:
            self._close(run, "planned")
            self.resume()
            return
        self._close(run, "ended")
        self.quick = self.quick + 1 if now - run.info["started"] < QUICK_S else 0
        wait = BACKOFF_S[min(max(self.quick, 1), len(BACKOFF_S)) - 1]
        self.next_at = now + wait
        number = run.info["run"]
        event = {"event": f"{self.kind}_ended", "run": number}
        self.record.event(event | {"exit_status": status, "restart_in_s": wait})
        self.record.say(
            f"{run.process.name} run {number} ended (exit status {status}); again in {wait:g} s"
        )

    def _close(self, run: Run, how: str, grace: float = 0.0) -> None:
        """Stop what is left of a run within ``grace`` seconds, and complete its entry in the record."""
        status = run.process.stop(grace)
        run.info |= {"ended": time.time(), "exit_status": status, "how": how} | self.result(run)
        if status:
            run.info["log_tail"] = run.process.tail()
        self.record.write()
        self.run = None


class Calls(Load):
    """The callers (``flatshare-voice arrivals``): calls that arrive at random moments of the window. ``status_file``
    is where the voice worker says how many it carries."""

    kind = "calls"

    def __init__(self, *args: Any, status_file: Path) -> None:
        super().__init__(*args)
        self.status_file = status_file

    def start(self, left: float) -> None:
        options, host = self.options, self.host
        number, directory = self._next()
        first_call = self._first_call()
        settings = {
            "--corpus": host.root / "data" / "callers",
            "--calls-per-hour": f"{options.calls_per_hour:g}",
            "--duration": f"{left:.0f}",
            "--turns": options.turns,
            "--warmup-turns": options.warmup_turns,
            "--barge-in": f"{options.barge_in:g}",
            "--seed": options.caller_seed,
            "--run": number,
            "--first-call": first_call,
            "--dispatch-timeout": f"{options.dispatch_timeout_s:g}",
            "--max-open": options.max_open,
            "--worker-status": self.status_file,
            "--out": directory,
        }
        command = [*host.callers("arrivals"), *(str(w) for item in settings.items() for w in item)]
        env = os.environ | read_env(host.config / "livekit.env")
        log, scope = directory / "arrivals.log", tool_scope(host)
        process = Process("flatshare-voice arrivals", command, log, env, scope)
        info = {"run": number, "started": time.time(), "first_call": first_call}
        info["duration_s"] = round(left)
        self._started(Run(process, info, directory), first_call=first_call)
        self.record.say(
            f"calls run {number}: {options.calls_per_hour:g} an hour for {left / 3600:.2f} h, from call {first_call}"
        )

    def _first_call(self) -> int:
        """The number of the next run's first call: one past every call that the runs before have numbered."""
        found = -1
        for path in self.record.path.parent.glob("calls/run-*/*.jsonl"):
            key = "call" if path.name == "attempts.jsonl" else "caller"
            for line in path.read_text(errors="replace").splitlines():
                with contextlib.suppress(ValueError, AttributeError, TypeError):  # a line cut short
                    found = max(found, int(json.loads(line).get(key)))
        return found + 1

    def result(self, run: Run) -> dict[str, Any]:
        with contextlib.suppress(OSError, ValueError):
            counts = json.loads((run.directory / "summary.json").read_text())
            kept = ("attempts", "outcomes", "turns", "errors")
            return {"summary": {key: counts.get(key) for key in kept}}
        return {}

    def finish(self) -> None:
        """End the calls with the window: no call arrives any more, and those in progress play to their end, for
        ``drain_s`` at most."""
        if self.run is not None and self.signals.first is None:
            self.record.say(
                "the window ends: no call arrives, and the calls in progress play to their end"
            )
            self._wait(self.run.process, self.options.drain_s)
            if self.run.process.exited():
                self._close(self.run, "planned")
        self.stop()

    def stop(self, last_turn_s: float = LAST_TURN_S) -> None:
        """Interrupt the callers, so that each call ends with its current turn, and again after ``last_turn_s``, so
        that they hang up."""
        if self.run is None:
            return
        process = self.run.process
        for patience in (last_turn_s, HANG_UP_S):
            if process.exited():
                break
            with contextlib.suppress(ProcessLookupError):
                os.kill(process.popen.pid, signal.SIGINT)
            self._wait(process, patience)
        self._close(self.run, "stopped", grace=5.0)

    def _wait(self, process: Process, seconds: float) -> None:
        """Wait for the callers to exit: ``seconds`` at most, and no more than HURRIED_S once the soak hurries."""
        deadline = time.monotonic() + seconds
        while not process.exited() and time.monotonic() < deadline:
            if self.signals.hurry:
                deadline = min(deadline, time.monotonic() + HURRIED_S)
            time.sleep(0.2)


class Agents(Load):
    """AIPerf, which replays recorded sessions of coding agents that ask for ``model``."""

    kind = "agents"

    def __init__(self, *args: Any, model: str) -> None:
        super().__init__(*args)
        self.model = model

    def start(self, left: float) -> None:
        options = self.options
        number, directory = self._next()
        duration = math.ceil(left) + OUTLAST_S
        if options.agents_run_hours:
            duration = min(duration, math.ceil(options.agents_run_hours * 3600))
        started, seed = time.time(), options.agents_seed
        what = Sessions(
            options.agents_sessions, options.agents_data, seed, options.think_cap_s, self.model
        )
        replay = Replay(self.host, directory, what, duration)
        info = {"run": number, "started": started, "seed": seed}
        info |= {"sessions": options.agents_sessions, "duration_s": duration}
        self._started(Run(replay, info, directory), seed=seed)
        self.record.say(f"AIPerf run {number}: {what.sessions} session trees, seed {seed}")

    def warm_up(self) -> None:
        """Return once the replay has run for the warm-up, or as soon as a signal ends the soak."""
        assert self.run is not None
        self.run.process.warm_up(
            self.options.agents_warmup_s, self.record.say, lambda: self.signals.first is not None
        )
        self._note_profiling()

    def tend(self, end: float) -> None:
        self._note_profiling()
        super().tend(end)

    def _note_profiling(self) -> None:
        """Record when the replay began, once it has."""
        run = self.run
        if run is not None and "profiling" not in run.info and run.process.begun():
            run.info["profiling"] = run.process.since
            self.record.write()

    def ends_at(self, run: Run) -> float:
        return run.info.get("profiling", math.inf) + run.info["duration_s"]

    def result(self, run: Run) -> dict[str, Any]:
        return {"export": aiperf_export(run.directory / "aiperf")}

    def stop(self) -> None:
        if self.run is not None:
            self.record.say("stopping AIPerf")
            self._close(self.run, "stopped", HURRIED_S if self.signals.hurry else STOP_S)


def aiperf_export(artifacts: Path) -> dict[str, Any] | None:
    """What a soak's record keeps of AIPerf's own summary of a run; None without one."""
    try:
        data = json.loads((artifacts / "profile_export_aiperf.json").read_text())
    except (OSError, ValueError):
        return None

    def average(key: str) -> Any:
        return (data.get(key) or {}).get("avg")

    ttft: Mapping[str, Any] = data.get("time_to_first_token") or {}
    return {
        "request_count": average("request_count"),
        "completed_request_count": average("completed_request_count"),
        "request_error_rate": average("request_error_rate"),
        "total_usage_prompt_tokens": average("total_usage_prompt_tokens"),
        "total_usage_completion_tokens": average("total_usage_completion_tokens"),
        "benchmark_duration_s": average("benchmark_duration"),
        "ttft_ms": {key: ttft.get(key) for key in ("p50", "p99")} if ttft else None,
        "errors": [
            {"type": (e.get("error_details") or {}).get("type"), "count": e.get("count")}
            for e in data.get("error_summary") or []
            if isinstance(e, dict)
        ],
        "was_cancelled": data.get("was_cancelled"),
    }
