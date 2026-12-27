"""Calls that arrive at random: when, what becomes of each, and how a run ends."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from livekit import rtc

from flatshare_voice import arrivals, bots
from flatshare_voice.arrivals import (
    Arrivals,
    ArrivalsConfig,
    arrival_offsets,
    read_status,
    refusal,
    summarize_run,
)
from flatshare_voice.bots import BotsConfig, Row

from .fakes import REPLY_S, FakeRoom, corpus


def test_the_calls_arrive_as_a_poisson_process() -> None:
    times = list(arrival_offsets(60.0, 2000 * 3600.0, seed=0))
    assert len(times) == pytest.approx(120_000, rel=0.02)
    assert times == sorted(times) and times[0] > 0 and times[-1] < 2000 * 3600
    # The gaps are exponential: they spread as wide as their mean, and what is left of a gap after a
    # minute is distributed as the whole gap was.
    gaps = [after - before for before, after in zip([0.0, *times], times, strict=False)]
    assert statistics.fmean(gaps) == pytest.approx(60.0, rel=0.02)
    assert statistics.stdev(gaps) == pytest.approx(60.0, rel=0.03)
    left = [gap - 60 for gap in gaps if gap > 60]
    assert len(left) / len(gaps) == pytest.approx(1 / 2.71828, rel=0.03)
    assert statistics.fmean(left) == pytest.approx(60.0, rel=0.03)


def test_the_seed_and_the_run_fix_the_arrival_times() -> None:
    def times(hours: float = 3.0, seed: int = 4, run: int = 0) -> list[float]:
        return list(arrival_offsets(30.0, hours * 3600, seed, run))

    assert times() == times() != times(run=1)
    assert times() != times(seed=5)
    assert times(hours=1) == [at for at in times() if at < 3600] and times(hours=0) == []


# Why a call was refused


def status(**fields: Any) -> dict[str, Any]:
    """The status of a worker that serves one call of two."""
    return {
        "mode": "serve",
        "max_calls": 2,
        "active_calls": 1,
        "admitting": True,
        "reason": "1 of 2 calls",
        "refused": 0,
        "pid": 7,
        "age_s": 0.4,
    } | fields


FULL = {"admitting": False, "reason": "2 of 2 calls"}
DOWN = {"admitting": False, "reason": "the engine does not serve: /ready answered 503"}
DRAINING = {"admitting": False, "reason": "draining: /run/x.drain exists"}
NODES = {"node_binding": True}


@pytest.mark.parametrize(
    ("before", "after", "reason", "detail"),
    [
        (status(**FULL), status(), "capacity", "2 of 2 calls"),
        (status(), status(**FULL), "capacity", "2 of 2 calls"),
        # It refused a call between two writes of its status.
        (status(refused=3), status(refused=4), "capacity", "refused 1 job request(s) meanwhile"),
        # It had room, so the gateway found the call no node.
        (
            status(refused=3, **NODES),
            status(refused=4, **NODES),
            "placement",
            "no GPU node took it",
        ),
        (status(**FULL, **NODES), status(refused=4, **NODES), "capacity", "2 of 2 calls"),
        (status(**DOWN), status(**FULL), "engine", DOWN["reason"]),
        (status(**DRAINING), None, "draining", DRAINING["reason"]),
        (None, None, "no_status", "does not run serve mode"),
        (status(age_s=40.0), status(age_s=55.0), "worker_down", "55.0 s old"),
        (status(age_s=40.0), status(**FULL), "capacity", "2 of 2 calls"),
        # It would have taken the call: LiveKit did not offer it.
        (status(), status(), "no_agent", "admitted calls (1 of 2 calls) and refused none"),
    ],
)
def test_the_workers_status_says_why_no_agent_came(before, after, reason, detail) -> None:
    found, said = refusal(before, after)
    assert found == reason and detail in said


def test_the_workers_status_is_read_with_its_age(tmp_path: Path) -> None:
    path = tmp_path / "voice-worker.json"
    assert read_status(None) is None and read_status(path) is None
    for broken in ("{not json", "[]"):
        path.write_text(broken)
        assert read_status(path) is None
    written = {key: value for key, value in status().items() if key != "age_s"}
    path.write_text(json.dumps(written | {"updated": time.time() - 2.5, "profile": "p"}))
    read = read_status(path)
    assert read.pop("age_s") == pytest.approx(2.5, abs=0.3)
    assert read == written | {"node_binding": None}
    path.write_text(json.dumps(written | NODES))
    assert (read_status(path)["node_binding"], read_status(path)["age_s"]) == (True, None)


# A run


@dataclass(frozen=True)
class Plan:
    """What a call meets."""

    connect: str | None = None
    """Why it cannot join its room."""
    agent: bool = True
    listens: bool = True
    leaves_after: int | None = None
    """The turns after which the agent leaves."""
    breaks: bool = False
    """Whether the caller itself fails."""
    turn_s: float = 0.01


class PlannedCaller:
    """A caller whose call goes as its plan says."""

    def __init__(self, config: BotsConfig, index: int, run_id: str, plan: Plan) -> None:
        self.config, self.index, self.plan = config, index, plan
        self.room_name = f"flatshare-bot-{run_id}-{index}"
        self.remote_participants: dict[str, Any] = {}
        self.room = SimpleNamespace(
            remote_participants=self.remote_participants, isconnected=lambda: not self.hung_up
        )
        self.max_lateness_s = 0.002
        self.hung_up = False

    async def join(self) -> None:
        if self.plan.connect is not None:
            raise ConnectionError(self.plan.connect)
        if self.plan.agent:
            agent = SimpleNamespace(kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT)
            self.remote_participants["agent"] = agent

    async def listening(self) -> None:
        if not self.plan.listens:
            raise TimeoutError("the agent never listened")

    async def play(self, record: Callable[[Row], None], go_on: Callable[[], bool]) -> bool:
        for number in range(self.config.warmup_turns + self.config.turns):
            if not go_on():
                return False
            await asyncio.sleep(self.plan.turn_s)
            if self.plan.breaks:
                raise RuntimeError("no sound card")
            if self.plan.leaves_after == number + 1:
                self.remote_participants.clear()
            warmup = {"warmup": True} if number < self.config.warmup_turns else {}
            record({"caller": self.index, "turn": number, "v2v_ms": 1500.0} | warmup)
        return True

    async def hang_up(self) -> None:
        self.hung_up = True


class Run:
    """A run of calls due at ``offsets``, and what it wrote. Call k meets ``plans[k]``."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        directory: Path,
        plans: dict[int, Plan],
        offsets: list[float],
        *,
        worker: dict[str, Any] | None = None,
        signals: tuple[float, ...] = (),
        turns: int = 3,
        **config: Any,
    ) -> None:
        monkeypatch.setattr(arrivals, "arrival_offsets", lambda *_: iter(offsets))
        monkeypatch.setattr(arrivals, "JOIN_STAGGER_S", 0.0)
        status_file, out = directory / "voice-worker.json", directory / "run"
        status_file.write_text(json.dumps((worker or status()) | {"updated": time.time() + 60}))
        calls = BotsConfig("ws://fake", "key", "secret", directory, turns=turns, warmup_turns=1)
        settings = {"calls_per_hour": 60.0, "duration_s": max(offsets), "dispatch_timeout": 0.2}
        config = ArrivalsConfig(calls, worker_status=status_file, **(settings | config))
        callers = []

        def caller(config: BotsConfig, _: Any, index: int, run_id: str) -> PlannedCaller:
            callers.append(PlannedCaller(config, index, run_id, plans.get(index, Plan())))
            return callers[-1]

        async def scenario() -> dict[str, Any]:
            for at in signals:
                asyncio.get_running_loop().call_later(at, os.kill, os.getpid(), signal.SIGINT)
            return await Arrivals(config, out, corpus(), caller).run()

        started = time.monotonic()
        self.summary = asyncio.run(scenario())
        self.seconds = time.monotonic() - started
        assert all(caller.hung_up for caller in callers)

        def lines(name: str) -> list[dict[str, Any]]:
            return [json.loads(line) for line in (out / name).read_text().splitlines()]

        self.attempts = {attempt["call"]: attempt for attempt in lines("attempts.jsonl")}
        self.turns = lines("turns.jsonl")
        self.record = json.loads((out / "run.json").read_text())
        assert json.loads((out / "summary.json").read_text()) == self.summary


def test_every_attempt_is_written_with_its_outcome(monkeypatch, tmp_path: Path) -> None:
    plans = {
        1: Plan(connect="connection refused"),
        2: Plan(agent=False),
        3: Plan(listens=False),
        4: Plan(leaves_after=2),
        5: Plan(breaks=True),
    }
    run = Run(monkeypatch, tmp_path, plans, [0.0, 0.02, 0.04, 0.06, 0.08, 0.1], run=2)
    keys = ("outcome", "ended", "reason", "detail", "turns")
    assert {call: tuple(map(attempt.get, keys)) for call, attempt in run.attempts.items()} == {
        0: ("accepted", "completed", None, None, 4),
        1: ("failed", None, "connect", "ConnectionError: connection refused", 0),
        2: ("refused", None, "no_agent", "the worker admitted calls (1 of 2 calls) and refused none", 0),
        3: ("accepted", "dropped", "never_listened", "the agent never listened", 0),
        4: ("accepted", "dropped", "agent_left", "the agent left the room", 2),
        5: ("accepted", "dropped", "error", "RuntimeError: no sound card", 0),
    }  # fmt: skip
    for call, attempt in run.attempts.items():
        assert attempt["run"] == 2 and attempt["room"].endswith(f"-{call}")
        assert attempt["late_ms"] >= 0 and attempt["due"] <= attempt["started"] + 0.001
        assert attempt["started"] <= attempt["ended_at"] and attempt["errors"] == 0
        assert attempt["caller_max_lateness_ms"] == 2.0 and attempt["worker"]["active_calls"] == 1
        assert ("dispatch_ms" in attempt) == (attempt["outcome"] == "accepted")
        assert ("listening_ms" in attempt) == (call in (0, 4, 5))
        assert ("worker_after" in attempt) == (attempt["outcome"] == "refused")
    # Each turn is the caller's line, with the run's number and the time at which it ended.
    first = [turn for turn in run.turns if turn["caller"] == 0]
    assert [(turn["run"], turn["turn"], turn.get("warmup")) for turn in first] == [
        *((2, 0, True), (2, 1, None), (2, 2, None), (2, 3, None))
    ]
    assert all(run.record["started"] <= turn["at"] + 0.001 for turn in run.turns)
    assert run.summary["ended"] == {"completed": 1, "dropped": 3, "cut": 0}
    assert (run.summary["attempts"], run.summary["turns"]) == (6, 4)
    assert (run.record["kind"], run.record["stopped_by"]) == ("voice-arrivals", None)
    assert run.record["config"]["bots"]["api_secret"] == "<redacted>"


def test_a_full_worker_refuses_by_capacity(monkeypatch, tmp_path: Path) -> None:
    run = Run(monkeypatch, tmp_path, {0: Plan(agent=False)}, [0.0], worker=status(**FULL))
    assert (run.attempts[0]["reason"], run.attempts[0]["detail"]) == ("capacity", "2 of 2 calls")
    assert run.summary["refused_by"] == {"capacity": 1}


def test_a_call_that_is_due_while_too_many_are_open_is_skipped(monkeypatch, tmp_path) -> None:
    long = {40: Plan(turn_s=0.1)}
    run = Run(monkeypatch, tmp_path, long, [0.0, 0.05, 0.6], max_open=1, first_call=40)
    assert run.attempts[41] | {"due": 0} == {
        "run": 0,
        "call": 41,
        "due": 0,
        "outcome": "skipped",
        "reason": "max_open",
        "detail": "1 attempts were open",
    }
    assert [run.attempts[call]["ended"] for call in (40, 42)] == ["completed"] * 2
    assert (run.summary["outcomes"]["skipped"], run.summary["attempts"]) == (1, 2)


def test_a_signal_ends_each_call_with_its_current_turn(monkeypatch, tmp_path: Path) -> None:
    long = {0: Plan(turn_s=0.05)}
    run = Run(monkeypatch, tmp_path, long, [0.0, 30.0], signals=(0.3,), turns=40)
    [attempt] = run.attempts.values()  # the second call never came
    assert [attempt[key] for key in ("outcome", "ended", "reason")] == ["accepted", "cut", "SIGINT"]
    assert 2 <= attempt["turns"] < 41 and len(run.turns) == attempt["turns"]
    assert run.record["stopped_by"] == "SIGINT" and run.record["finished"] > run.record["started"]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # Python's own again


def test_a_second_signal_hangs_up_at_once(monkeypatch, tmp_path: Path) -> None:
    plans = {0: Plan(turn_s=5.0), 1: Plan(agent=False)}
    run = Run(monkeypatch, tmp_path, plans, [0.0, 0.01], signals=(0.1, 0.2), dispatch_timeout=5.0)
    assert run.seconds < 3.0
    cut, unknown = run.attempts[0], run.attempts[1]
    assert (cut["outcome"], cut["ended"], cut["reason"]) == ("accepted", "cut", "hung_up")
    assert (unknown["outcome"], unknown["reason"]) == ("abandoned", "hung_up")
    assert run.summary["outcomes"]["abandoned"] == 1 and run.summary["attempts"] == 1


def test_a_run_lasts_its_time_and_then_until_its_calls_have_ended(monkeypatch, tmp_path) -> None:
    for name, turn_s, duration in (("calls", 0.1, 0.0), ("time", 0.01, 0.5)):
        (tmp_path / name).mkdir()
        run = Run(
            monkeypatch, tmp_path / name, {0: Plan(turn_s=turn_s)}, [0.0], duration_s=duration
        )
        assert run.attempts[0]["ended"] == "completed" and 0.4 <= run.seconds < 2.0
    # A signal ends the wait too.
    (tmp_path / "signal").mkdir()
    run = Run(monkeypatch, tmp_path / "signal", {}, [0.0], duration_s=60.0, signals=(0.2,))
    assert run.seconds < 5.0


@pytest.mark.parametrize(
    ("room", "outcome", "reason", "left"),
    [
        ({}, "accepted", None, True),
        ({"agent_after": None}, "refused", "capacity", True),
        ({"refuse": "connection refused"}, "failed", "connect", False),
    ],
)
def test_real_callers_meet_each_outcome(
    monkeypatch, tmp_path: Path, room: dict[str, Any], outcome: str, reason: str | None, left: bool
) -> None:
    rooms = FakeRoom.install(monkeypatch, **room)
    monkeypatch.setattr(bots, "QUIET_S", 0.2)
    monkeypatch.setattr(arrivals, "arrival_offsets", lambda *_: iter([0.0]))
    status_file = tmp_path / "voice-worker.json"
    status_file.write_text(json.dumps(status(**FULL) | {"updated": time.time() + 60}))
    calls = BotsConfig(
        "ws://fake", "key", "s" * 32, tmp_path, turns=2, warmup_turns=1, barge_in=0.0, think=(0.0, 0.0)
    )  # fmt: skip
    config = ArrivalsConfig(calls, 60.0, 0.0, dispatch_timeout=0.5, worker_status=status_file)
    asyncio.run(Arrivals(config, tmp_path / "run", corpus()).run())
    [attempt] = map(json.loads, (tmp_path / "run/attempts.jsonl").read_text().splitlines())
    turns = [json.loads(line) for line in (tmp_path / "run/turns.jsonl").read_text().splitlines()]
    assert (attempt["outcome"], attempt.get("reason")) == (outcome, reason)
    assert [room.left for room in rooms] == [left]
    assert len(turns) == attempt["turns"] == (3 if outcome == "accepted" else 0)
    late = attempt["caller_max_lateness_ms"]
    assert all(-10 - late <= turn["v2v_ms"] - REPLY_S * 1000 <= 20 + late for turn in turns)


def test_the_summary_counts_the_attempts_and_the_measured_turns() -> None:
    attempts = [
        {"outcome": "accepted", "ended": "completed", "caller_max_lateness_ms": 4.0},
        {"outcome": "accepted", "ended": "cut", "reason": "SIGINT"},
        {"outcome": "refused", "reason": "engine"},
        {"outcome": "refused", "reason": "capacity"},
        {"outcome": "refused", "reason": "capacity"},
        {"outcome": "failed", "reason": "connect"},
        {"outcome": "skipped", "reason": "max_open"},
    ]
    rows = [
        {"caller": 0, "turn": 0, "warmup": True, "v2v_ms": 9000.0},
        {"caller": 0, "turn": 1, "v2v_ms": 1500.0, "barge_in": False},
        {"caller": 0, "turn": 2, "error": "the agent did not start speaking"},
    ]
    summary = summarize_run(attempts, rows, 30.0)
    counted = {"accepted": 2, "refused": 3, "failed": 1, "skipped": 1, "abandoned": 0}
    assert (summary["attempts"], summary["outcomes"]) == (6, counted)
    assert summary["refused_by"] == {"capacity": 2, "engine": 1}
    assert summary["failed_by"] == {"connect": 1}
    assert summary["ended"] == {"completed": 1, "dropped": 0, "cut": 1}
    assert (summary["turns"], summary["errors"]) == (2, 1)
    percentiles = {"p50": 15_750.0, "p95": 28_575.0, "p99": 29_715.0}
    assert summary["v2v_ms"] == {"n": 2, "censored": 1} | percentiles
    assert summary["caller_max_lateness_ms"] == 4.0
