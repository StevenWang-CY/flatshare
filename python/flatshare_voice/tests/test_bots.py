"""The measuring callers, with a fake agent in their rooms: what they play, what they time, and how
a run is summed up."""

from __future__ import annotations

import asyncio
import itertools
import json
import time
import wave
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from flatshare_voice import bots
from flatshare_voice.bots import BotsConfig, Caller, Row, run_bots, summarize

from .fakes import REPLY_S, SPOKEN_S, FakeRoom, corpus, line


def config(**changes: Any) -> BotsConfig:
    """Calls without waits, whose interruptions begin as soon as the reply does."""
    quick = {"think": (0.0, 0.0), "barge_in_delay": (0.05, 0.05), "reply_timeout": 2.0}
    return BotsConfig("ws://fake", "key", "s" * 32, Path("corpus"), **(quick | changes))


@pytest.fixture(autouse=True)
def short_silences(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bots, "QUIET_S", 0.2)
    monkeypatch.setattr(bots, "TAIL_S", 0.1)


def hold(monkeypatch: pytest.MonkeyPatch, config: BotsConfig, **room: Any) -> tuple[Caller, list]:
    """A whole call in a fake room, and its rows."""
    FakeRoom.install(monkeypatch, **room)
    rows: list[Row] = []

    async def scenario() -> Caller:
        caller = Caller(config, corpus(), 0, "test")
        await caller.call(rows.append)
        return caller

    return asyncio.run(scenario()), rows


def as_answered(v2v_ms: float, caller: Caller) -> bool:
    """Whether a latency is the fake agent's, as far as the loop that runs both sides allows: a frame
    of 10 ms either way, one more for the agent's side, and as late as the loop ever was."""
    late = caller.max_lateness_s * 1000
    return REPLY_S * 1000 - 10 - late <= v2v_ms <= REPLY_S * 1000 + 20 + late


# What a call plays


def play(
    monkeypatch: pytest.MonkeyPatch,
    config: BotsConfig,
    index: int = 0,
    go_on: Callable[[list[Row]], bool] = lambda _: True,
    unanswered: int | None = None,
) -> list[Row]:
    """A call's rows, with sound that takes no time. The turn ``unanswered`` gets no reply."""
    FakeRoom.install(monkeypatch)

    async def scenario() -> list[Row]:
        caller = Caller(config, corpus(), index, "test")
        rows: list[Row] = []

        async def spoken(_: Any) -> dict[str, float]:
            return dict.fromkeys(("start", "onset", "speech_end", "end"), time.monotonic())

        async def answered(t: float, _: float) -> float:
            if len(rows) == unanswered:
                raise TimeoutError("the agent did not start speaking")
            return t

        async def at_once(t: float, *_: float) -> float:
            return t

        monkeypatch.setattr(caller.microphone, "play", spoken)
        monkeypatch.setattr(caller.agent_audio, "first_onset_after", answered)
        monkeypatch.setattr(caller.agent_audio, "silent_after", at_once)
        monkeypatch.setattr(caller.agent_state, "left_speaking_after", at_once)
        monkeypatch.setattr(bots, "QUIET_S", 0.0)
        completed = await caller.play(rows.append, lambda: go_on(rows))
        assert completed == (len(rows) == config.warmup_turns + config.turns)
        return rows

    return asyncio.run(scenario())


def script(rows: list[Row]) -> list[tuple[str | None, str | None]]:
    return [(row.get("clip"), row.get("barge_in_clip")) for row in rows]


def test_a_calls_script_comes_from_its_seed_alone(monkeypatch) -> None:
    for seed in range(10):
        call = {"turns": 8, "barge_in": 0.5, "barge_in_delay": (0.0, 0.0), "seed": seed}
        plain = script(play(monkeypatch, config(**call)))
        assert len(plain) == 8 and 0 < sum(barge is not None for _, barge in plain) < 8
        # A warm-up turn opens the call, and is never interrupted.
        warmed = play(monkeypatch, config(**call, warmup_turns=1))
        assert warmed[0]["warmup"] and not warmed[0]["barge_in"]
        assert script(warmed[1:]) == plain and not any("warmup" in row for row in warmed[1:])
        # A turn that fails, and an early end, leave the others as they were.
        failed = play(monkeypatch, config(**call), unanswered=2)
        assert failed[2] == {"caller": 0, "turn": 2, "error": "the agent did not start speaking"}
        assert script(failed[3:]) == plain[3:]
        stopped = play(monkeypatch, config(**call), go_on=lambda rows: len(rows) < 2)
        assert script(stopped) == plain[:2]
    assert play(monkeypatch, config(), go_on=lambda _: False) == []


@pytest.mark.parametrize(
    ("index", "lines"),
    [(0, ["turn-0", "turn-1", "turn-2"]), (1, ["turn-3", "turn-4", "turn-5"]), (2, ["turn-6", "turn-7", "turn-0"])],
)  # fmt: skip
def test_a_caller_in_order_plays_the_corpus_from_their_own_line_on(
    monkeypatch, index: int, lines: list[str]
) -> None:
    ordered = config(turns=3, warmup_turns=1, barge_in=0.0, in_order=True)
    warmup, *measured = play(monkeypatch, ordered, index)
    assert warmup["warmup"] and [row["clip"] for row in measured] == lines


# What a call measures


def loud(channel: np.ndarray) -> list[tuple[float, float]]:
    """When each stretch of sound in a channel begins and ends, in seconds."""
    samples = np.flatnonzero(np.abs(channel.astype(int)) > 3000)
    breaks = np.flatnonzero(np.diff(samples) > 240)  # longer than a tone's own quiet
    starts, ends = samples[np.r_[0, breaks + 1]], samples[np.r_[breaks, -1]]
    return list(zip(starts / 24_000, ends / 24_000, strict=True))


def test_a_saved_call_lines_up_what_the_caller_said_with_what_they_heard(
    monkeypatch, tmp_path: Path
) -> None:
    turns = [(line("plain", 0.3), None, 0.0), (line("cut", 0.3), line("barge"), 0.05)]
    monkeypatch.setattr(Caller, "draw", lambda _, number, __: turns[number])
    caller, rows = hold(monkeypatch, config(turns=2, save_audio=True))
    caller.save(tmp_path, rows)
    with wave.open(str(tmp_path / "call-0.wav")) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (2, 2, 24_000)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).reshape(-1, 2)
    saved = json.loads((tmp_path / "call-0.json").read_text())
    assert (saved["caller"], saved["rate"], saved["channels"]) == (0, 24_000, ["caller", "agent"])
    assert saved["seconds"] == pytest.approx(len(pcm) / 24_000, abs=1e-3)
    offset = time.time() - time.monotonic()
    assert saved["start"]["wall"] - saved["start"]["monotonic"] == pytest.approx(offset, abs=0.1)
    # Each turn is its line in turns.jsonl, with the times of its events in the sound.
    first, second = saved["turns"]
    assert [{"caller": 0} | turn for turn in (first, second)] == [
        row | {"at": turn["at"]} for row, turn in zip(rows, (first, second), strict=True)
    ]
    assert first["at"].keys() == {"start", "speech_end", "reply", "end"}
    interruption = {"barge_in", "barge_in_speech_end", "silence", "barge_in_reply"}
    assert second["at"].keys() == first["at"].keys() | interruption
    # The sound has them there: the caller's lines on the left, and the agent's replies on the right.
    exactly = 0.015 + caller.max_lateness_s
    said, heard = loud(pcm[:, 0]), loud(pcm[:, 1])
    ends = [
        first["at"]["speech_end"],
        second["at"]["speech_end"],
        second["at"]["barge_in_speech_end"],
    ]
    replies = [first["at"]["reply"], second["at"]["reply"], second["at"]["barge_in_reply"]]
    assert [end for _, end in said] == pytest.approx(ends, abs=exactly)
    assert [start for start, _ in heard] == pytest.approx(replies, abs=exactly)
    measured = [first["v2v_ms"], second["v2v_ms"], second["v2v_after_barge_in_ms"]]
    assert all(as_answered(v2v, caller) for v2v in measured), measured


def test_a_reply_ends_when_the_agent_says_so_and_not_when_it_pauses(monkeypatch) -> None:
    calls = config(turns=2, barge_in=0.0)
    _, rows = hold(monkeypatch, calls, pause=0.6)
    for row in rows:
        assert row["end_by"] == "state"
        assert row["reply_pauses_ms"] == [pytest.approx(600, abs=30)]
        assert row["reply_audio_ms"] == pytest.approx((2 * SPOKEN_S + 0.6) * 1000, abs=30)
    replies = summarize(rows, [0.0])["replies"]
    assert (replies["n"], replies["ended_by_state"]) == (2, 2)
    assert replies["with_a_pause_over_500_ms"] == replies["with_a_pause_of_quiet_s"] == 2


def test_silence_ends_the_reply_of_an_agent_that_says_nothing_of_itself(monkeypatch) -> None:
    calls = config(turns=1, barge_in=0.0, reply_timeout=0.4)
    caller, [row] = hold(monkeypatch, calls, states=False)
    assert row["end_by"] == "silence" and as_answered(row["v2v_ms"], caller)
    assert row["reply_audio_ms"] == pytest.approx(SPOKEN_S * 1000, abs=30)


def test_an_interruption_without_an_answer_fails_the_turn_and_keeps_its_reply(monkeypatch) -> None:
    calls = config(turns=1, barge_in=1.0, reply_timeout=0.5)
    caller, [row] = hold(monkeypatch, calls, answers=1)
    assert row["error"] == "the agent did not start speaking"
    assert row["barge_in"] and "v2v_after_barge_in_ms" not in row
    assert as_answered(row["v2v_ms"], caller)
    summary = summarize([row], [0.0], timeout_s=0.5)
    assert summary["errors"] == 1 and summary["v2v_ms"]["p99"] == pytest.approx(500, abs=5)
    assert (summary["v2v_ms"]["n"], summary["v2v_ms"]["censored"]) == (2, 1)


# A run


def test_a_run_writes_its_turns_and_its_record(monkeypatch, tmp_path: Path) -> None:
    rooms = FakeRoom.install(monkeypatch)
    monkeypatch.setattr(bots, "Corpus", lambda _: corpus())
    calls = config(callers=3, turns=1, barge_in=0.0, save_audio=True)
    summary = asyncio.run(run_bots(calls, tmp_path / "run"))
    # LiveKit can lose the agent of a room that is made together with another.
    joined = [room.joined_at for room in rooms]
    assert all(b - a >= bots.JOIN_STAGGER_S * 0.9 for a, b in itertools.pairwise(joined))
    assert all(room.left for room in rooms)

    def read(name: str) -> Any:
        return json.loads((tmp_path / "run" / name).read_text())

    rows = [json.loads(row) for row in (tmp_path / "run/turns.jsonl").read_text().splitlines()]
    assert sorted(row["caller"] for row in rows) == [0, 1, 2]
    assert summary == read("summary.json") and (summary["turns"], summary["errors"]) == (3, 0)
    run = read("run.json")
    assert run["kind"] == "voice-bots" and run["started"] <= run["finished"]
    assert run["config"]["api_secret"] == "<redacted>" and run["config"]["callers"] == 3
    assert [read(f"call-{index}.json")["caller"] for index in range(3)] == [0, 1, 2]
    assert not list((tmp_path / "run").glob(".*"))  # nothing is left half written


def test_the_receivers_counts_say_how_much_sound_it_made_up() -> None:
    async def counts(*stats: Any) -> dict[str, int] | None:
        async def get_stats() -> list[Any]:
            return list(stats)

        caller = SimpleNamespace(agent_track=SimpleNamespace(get_stats=get_stats))
        return await Caller.receiver_counts(caller)

    inbound = SimpleNamespace(
        total_samples_received=4800, concealed_samples=480, silent_concealed_samples=240
    )
    other = SimpleNamespace(HasField=lambda _: False)
    receiver = SimpleNamespace(
        HasField=lambda field: field == "inbound_rtp",
        inbound_rtp=SimpleNamespace(inbound=inbound),
    )
    assert asyncio.run(counts(other, receiver)) == {
        "samples": 4800,
        "concealed": 480,
        "silent_concealed": 240,
    }
    assert asyncio.run(counts(other)) is None


def test_the_summary_counts_what_never_came_at_the_timeout() -> None:
    rows = [
        {"caller": 0, "turn": 0, "v2v_ms": 2500.0, "barge_in": False, "warmup": True},
        {"caller": 0, "turn": 1, "v2v_ms": 800.0, "barge_in": False},
        {"caller": 0, "turn": 2, "v2v_ms": 900.0, "barge_in": True, "interrupted_speech": True,
         "barge_in_to_silence_ms": 620.0, "v2v_after_barge_in_ms": 1000.0},
        {"caller": 1, "turn": 0, "v2v_ms": 1100.0, "barge_in": True, "interrupted_speech": False,
         "v2v_after_barge_in_ms": 950.0},
    ]  # fmt: skip
    summary = summarize(rows, [0.004, 0.012])
    assert (summary["turns"], summary["errors"]) == (3, 0)  # a warm-up turn is no part of it
    assert summary["v2v_ms"] == {"n": 5, "p50": 950.0, "p95": 1080.0, "p99": 1096.0}
    assert (summary["barge_ins"], summary["barge_ins_after_the_reply"]) == (2, 1)
    assert summary["caller_max_lateness_ms"] == 12.0
    failed = [
        {"caller": 1, "turn": 1, "error": "the agent did not start speaking"},
        # The reply came, and after the interruption the agent never fell silent.
        {"caller": 1, "turn": 2, "v2v_ms": 700.0, "barge_in": True, "interrupted_speech": True,
         "error": "the agent did not stop speaking"},
        {"caller": 1, "turn": 3, "error": "the agent did not start speaking", "warmup": True},
    ]  # fmt: skip
    summary = summarize(rows + failed, [0.0], timeout_s=30.0)
    assert (summary["turns"], summary["errors"]) == (5, 2)
    assert summary["v2v_ms"] == {
        "n": 8, "censored": 2, "p50": 975.0, "p95": 30_000.0, "p99": 30_000.0
    }  # fmt: skip
    silence = summary["barge_in_to_silence_ms"]
    assert (silence["n"], silence["censored"], silence["p50"]) == (2, 1, 15_310.0)
