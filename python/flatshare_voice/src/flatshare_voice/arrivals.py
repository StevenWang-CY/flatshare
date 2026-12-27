"""Calls that arrive at random for hours, and what became of each (``flatshare-voice arrivals``).

A soak needs calls as a telephone line gets them. They are a Poisson process, so some come while the
worker is full. Each is a :class:`~.bots.Caller`, whose turns are measured as ``bots`` measures them,
and each attempt has an ``outcome``:

- ``accepted``: the agent joined. The call ``completed`` its turns, was ``dropped`` when the agent or
  the room went away, or was ``cut`` by the end of the run;
- ``refused``: no agent joined. The worker's status file says why (:func:`refusal`);
- ``failed``: the caller could not join the room, so the service never saw the call;
- ``skipped``: ``max_open`` calls were open, the load generator's own bound;
- ``abandoned``: the run was stopped before the outcome was known.

A run lasts ``duration_s``, and then until its calls have played their turns. SIGINT or SIGTERM ends
each call with its current turn, and a second one at once. The run directory gets ``run.json``,
``attempts.jsonl``, ``turns.jsonl`` and ``summary.json`` either way.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import math
import platform
import random
import signal
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO

from flatshare_stats import percentiles, replies, v2v_samples

from .audio import agents, ms, until
from .bots import JOIN_STAGGER_S, BotsConfig, Caller, Corpus, Row, config_record, write_json

OUTCOMES = ("accepted", "refused", "failed", "skipped", "abandoned")
ENDED = ("completed", "dropped", "cut")
"""How an accepted call ended."""
STALE_S = 5.0
"""A running worker writes its status every second, so an older one is of a worker that has gone."""


@dataclass(frozen=True)
class ArrivalsConfig:
    """When the calls come, and how each goes (``bots``)."""

    bots: BotsConfig
    calls_per_hour: float
    duration_s: float
    run: int = 0
    """The run's number in its soak. A run that follows a pause then has arrival times of its own."""
    first_call: int = 0
    """The number of the run's first call: how many the soak has made before."""
    dispatch_timeout: float = 15.0
    """How long a caller waits for the agent. A worker with an idle process joins in about a second,
    and LiveKit does not offer a room twice."""
    connect_timeout: float = 30.0
    """How long the join of a room may take. LiveKit's SDK tries more than once, for 5 s each."""
    max_open: int = 8
    """The attempts that may be open at once."""
    worker_status: Path | None = None
    """The worker's status file."""

    def __post_init__(self) -> None:
        if not 0 < self.calls_per_hour < math.inf:
            raise ValueError(f"calls_per_hour must be above 0, got {self.calls_per_hour}")
        if not 0 <= self.duration_s < math.inf:
            raise ValueError(f"duration_s must be 0 or more seconds, got {self.duration_s}")
        if self.run < 0 or self.first_call < 0:
            raise ValueError("run and first_call cannot be negative")
        if self.max_open < 1:
            raise ValueError(f"max_open must be 1 or more, got {self.max_open}")
        for name in ("dispatch_timeout", "connect_timeout"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be seconds above 0, got {getattr(self, name)}")


def arrival_offsets(
    calls_per_hour: float, duration_s: float, seed: int, run: int = 0
) -> Iterator[float]:
    """When the calls of a run arrive, in seconds from its start. The gaps between them are
    exponential, and only the seed and the run's number decide them, whatever the calls meet."""
    rng = random.Random(f"arrivals-{seed}-{run}")
    at = rng.expovariate(calls_per_hour / 3600.0)
    while at < duration_s:
        yield at
        at += rng.expovariate(calls_per_hour / 3600.0)


def read_status(path: Path | None) -> dict[str, Any] | None:
    """What the worker last wrote to its status file (:mod:`.admission`), and how old it is. None
    where there is no such file."""
    if path is None:
        return None
    try:
        status = json.loads(path.read_text())
        updated = status.get("updated")
    except (AttributeError, OSError, ValueError):  # no file, or not the worker's
        return None
    keys = ("mode", "max_calls", "active_calls", "admitting", "reason", "refused", "pid")
    age = round(time.time() - updated, 1) if isinstance(updated, (int, float)) else None
    return {key: status.get(key) for key in (*keys, "node_binding")} | {"age_s": age}


def refusal(before: Mapping[str, Any] | None, after: Mapping[str, Any] | None) -> tuple[str, str]:
    """Why no agent came, and what tells, from the worker's status as the call was made and as it was
    given up:

    - ``no_status``: there is none, since a worker in bench mode writes none;
    - ``worker_down``: no running worker has written it;
    - ``draining``: a release drains the worker;
    - ``engine``: a service that the calls need is not ready;
    - ``capacity``: the worker was full, or it refused a call between two writes of its status;
    - ``placement``: it refused a call while it had room, so the gateway had no node for the call;
    - ``no_agent``: it refused nothing. LiveKit held it full, or lost the dispatch.
    """
    seen = [status for status in (before, after) if status is not None]
    if not seen:
        return "no_status", "the worker wrote no status file: it does not run serve mode"
    fresh = [s for s in seen if s.get("age_s") is not None and s["age_s"] <= STALE_S]
    if not fresh:
        age = seen[-1].get("age_s")
        return "worker_down", f"the worker's status is {age} s old: no worker writes it"
    closed = [str(status.get("reason") or "") for status in fresh if not status.get("admitting")]
    for reason in closed:
        if reason.startswith("draining"):
            return "draining", reason
        if "does not serve" in reason:
            return "engine", reason
    if closed:
        return "capacity", closed[0]
    first, last = ((status or {}).get("refused") for status in (before, after))
    if first is not None and last is not None and last > first:
        refused = f"the worker refused {last - first} job request(s) meanwhile"
        if any(status.get("node_binding") for status in fresh):
            return "placement", f"{refused} with room for the call: no GPU node took it"
        return "capacity", refused
    return "no_agent", f"the worker admitted calls ({fresh[-1].get('reason')}) and refused none"


class Arrivals:
    """One run of arriving calls, into the directory ``out``."""

    def __init__(
        self,
        config: ArrivalsConfig,
        out: Path,
        corpus: Corpus | None = None,
        caller: Callable[..., Caller] = Caller,
    ) -> None:
        self.config = config
        self.out = out
        self.corpus = corpus or Corpus(config.bots.corpus)
        self.make_caller = caller
        self.run_id = uuid.uuid4().hex[:8]
        self.stopped_by: str | None = None
        """The signal that ends the run early, once one has come."""
        self.attempts: list[dict[str, Any]] = []
        self.rows: list[Row] = []
        self._stop = asyncio.Event()
        self._open: set[asyncio.Task[None]] = set()

    async def run(self) -> dict[str, Any]:
        """Make the calls. Returns the run's summary, which it writes as well."""
        self.out.mkdir(parents=True, exist_ok=True)
        loop, signals = asyncio.get_running_loop(), (signal.SIGINT, signal.SIGTERM)
        for signum in signals:
            loop.add_signal_handler(signum, self._signalled, signum)
        status = self.config.worker_status
        config = asdict(self.config) | {"bots": config_record(self.config.bots)}
        config["worker_status"] = str(status) if status is not None else None
        run = {
            "kind": "voice-arrivals",
            "config": config,
            "host": platform.node(),
            "run_id": self.run_id,
            "started": time.time(),
        }
        write_json(self.out / "run.json", run)
        try:
            with (
                (self.out / "attempts.jsonl").open("a") as attempts,
                (self.out / "turns.jsonl").open("a") as turns,
            ):
                await self._arrive(attempts, turns)
        finally:
            for signum in signals:
                loop.remove_signal_handler(signum)
        summary = summarize_run(self.attempts, self.rows, self.config.bots.reply_timeout)
        run |= {"finished": time.time(), "stopped_by": self.stopped_by}
        write_json(self.out / "run.json", run)
        write_json(self.out / "summary.json", summary)
        return summary

    def _signalled(self, signum: int) -> None:
        name = signal.Signals(signum).name
        if self.stopped_by is None:
            self.stopped_by = name
            self._stop.set()
            print(f"{name}: no call comes now, and each ends with its current turn", flush=True)
        else:
            print(f"{name} again: every call hangs up now", flush=True)
            for task in self._open:
                task.cancel()

    async def _until(self, at: float) -> bool:
        """Wait until the monotonic time ``at``. False once the run is to stop."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop.wait(), max(0.0, at - time.monotonic()))
        return not self._stop.is_set()

    async def _arrive(self, attempts: TextIO, turns: TextIO) -> None:
        """Start each call when it is due, and wait until all have ended."""
        config, start = self.config, time.monotonic()
        offsets = arrival_offsets(
            config.calls_per_hour, config.duration_s, config.bots.seed, config.run
        )
        last_join = -math.inf
        for number, offset in enumerate(offsets, config.first_call):
            due = start + offset
            if not await self._until(max(due, last_join + JOIN_STAGGER_S)):
                break
            due_at = time.time() - (time.monotonic() - due)
            attempt = {"run": config.run, "call": number, "due": round(due_at, 3)}
            if len(self._open) >= config.max_open:
                detail = f"{len(self._open)} attempts were open"
                attempt |= {"outcome": "skipped", "reason": "max_open", "detail": detail}
                self._note(attempts, attempt)
                continue
            last_join = time.monotonic()
            task = asyncio.create_task(self._attempt(attempt, due, turns))
            self._open.add(task)
            task.add_done_callback(functools.partial(self._ended, attempts, attempt))
        # The run lasts its time even if its calls end sooner: a soak starts another when it ends.
        await self._until(start + config.duration_s)
        while self._open:
            await asyncio.wait(set(self._open))

    def _ended(self, attempts: TextIO, attempt: dict[str, Any], task: asyncio.Task[None]) -> None:
        self._open.discard(task)
        if task.cancelled():  # before it began
            attempt |= {"outcome": "abandoned", "reason": "hung_up"}
        self._note(attempts, attempt)

    def _note(self, attempts: TextIO, attempt: dict[str, Any]) -> None:
        """Write the attempt's line, and say what became of it."""
        self.attempts.append(attempt)
        print(json.dumps(attempt), file=attempts, flush=True)
        said = attempt["outcome"]
        if "reason" in attempt:
            said += f" ({attempt['reason']}: {attempt.get('detail')})"
        if attempt["outcome"] == "accepted":
            said += f", {attempt['ended']} after {attempt['turns']} turns"
        print(f"call {attempt['call']}: {said}", flush=True)

    async def _attempt(self, attempt: dict[str, Any], due: float, turns: TextIO) -> None:
        """Make the call that was due at the monotonic time ``due``, and add to ``attempt`` what
        becomes of it."""
        config = self.config
        caller = self.make_caller(config.bots, self.corpus, attempt["call"], self.run_id)
        rows: list[Row] = []

        def record(row: Row) -> None:
            rows.append(row)
            line = {"run": config.run, **row, "at": round(time.time(), 3)}
            print(json.dumps(line), file=turns, flush=True)

        attempt["started"] = round(time.time(), 3)
        attempt["late_ms"] = ms(max(0.0, time.monotonic() - due))
        attempt["worker"] = read_status(config.worker_status)
        attempt["room"] = caller.room_name
        try:
            await self._call(caller, attempt, record)
        except asyncio.CancelledError:  # a second signal: the attempt keeps what it measured
            asyncio.current_task().uncancel()
            if attempt.get("outcome") == "accepted":
                attempt |= {"ended": "cut", "reason": "hung_up"}
            else:
                attempt |= {"outcome": "abandoned", "reason": "hung_up"}
        except Exception as error:  # a fault of the caller's own, which does not end the run
            if attempt.setdefault("outcome", "failed") == "accepted":
                attempt["ended"] = "dropped"
            attempt |= {"reason": "error", "detail": _describe(error)}
        finally:
            with contextlib.suppress(Exception):
                await caller.hang_up()
            attempt["caller_max_lateness_ms"] = ms(caller.max_lateness_s)
            attempt["ended_at"] = round(time.time(), 3)
            attempt["turns"] = len(rows)
            attempt["errors"] = sum("error" in row for row in rows)
            self.rows += rows

    async def _call(
        self, caller: Caller, attempt: dict[str, Any], record: Callable[[Row], None]
    ) -> None:
        """Take the call as far as it goes: into the room, to the agent, and through its turns."""
        config, room = self.config, caller.room
        try:
            await asyncio.wait_for(caller.join(), config.connect_timeout)
        except Exception as error:
            attempt |= {"outcome": "failed", "reason": "connect", "detail": _describe(error)}
            return
        joined = time.monotonic()
        try:
            await until(lambda: agents(room), config.dispatch_timeout, "no agent came")
        except TimeoutError:
            after = read_status(config.worker_status)
            reason, detail = refusal(attempt["worker"], after)
            attempt |= {"outcome": "refused", "reason": reason, "detail": detail}
            attempt["worker_after"] = after
            return
        attempt |= {"outcome": "accepted", "dispatch_ms": ms(time.monotonic() - joined)}
        try:
            await caller.listening()
        except TimeoutError as error:
            attempt |= {"ended": "dropped", "reason": "never_listened", "detail": str(error)}
            return
        attempt["listening_ms"] = ms(time.monotonic() - joined)
        completed = await caller.play(
            record, lambda: self.stopped_by is None and room.isconnected() and bool(agents(room))
        )
        if completed:
            attempt["ended"] = "completed"
        elif self.stopped_by is not None:
            attempt |= {"ended": "cut", "reason": self.stopped_by}
        else:
            why = "the agent left the room" if room.isconnected() else "the room disconnected"
            attempt |= {"ended": "dropped", "reason": "agent_left", "detail": why}


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def summarize_run(
    attempts: list[dict[str, Any]], rows: list[Row], timeout_s: float
) -> dict[str, Any]:
    """The attempts by outcome and reason, and the measured turns as ``bots`` sums them up."""

    def by_reason(outcome: str) -> dict[str, int]:
        reasons = Counter(a["reason"] for a in attempts if a["outcome"] == outcome)
        return dict(sorted(reasons.items()))

    outcomes = Counter(attempt["outcome"] for attempt in attempts)
    ended = Counter(attempt.get("ended") for attempt in attempts)
    measured = [row for row in rows if not row.get("warmup")]
    v2v, censored = v2v_samples(measured, timeout_s * 1000)
    return {
        "attempts": sum(outcomes[outcome] for outcome in ("accepted", "refused", "failed")),
        "outcomes": {outcome: outcomes[outcome] for outcome in OUTCOMES},
        "refused_by": by_reason("refused"),
        "failed_by": by_reason("failed"),
        "ended": {how: ended[how] for how in ENDED},
        "turns": len(measured),
        "errors": sum("error" in row for row in measured),
        "v2v_ms": percentiles(v2v, censored),
        "replies": replies(measured),
        "caller_max_lateness_ms": max(
            (attempt.get("caller_max_lateness_ms", 0.0) for attempt in attempts), default=0.0
        ),
    }
