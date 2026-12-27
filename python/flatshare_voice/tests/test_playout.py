"""How a reply played, from its frames' arrival and what the room's output reports."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from flatshare_voice.playout import Playout

from .fakes import FakeSink, frame

BURST = (100.0, 100.01, 100.02, 100.03, 100.04)
"""A first sentence of 0.5 s, whose frames of 0.1 s arrive together."""


class Reply:
    """A reply whose frames go through the playout to a sink, on a clock that the test sets."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sink = FakeSink()
        self.playout = Playout(self.sink, clock=lambda: self.now)

    def segment(self, arrivals: tuple[float, ...], *runs: tuple[float, float, float]) -> None:
        """Frames that arrive at these times and play in ``runs``: start, offset and duration."""
        self.arrive(arrivals)
        self.playout.flush()
        for started_at, offset, duration in runs:
            self.sink.on_playback_progressed(
                started_at=started_at, offset=offset, duration=duration
            )
        played = sum(duration for _, _, duration in runs)
        self.sink.on_playback_finished(playback_position=played, interrupted=False)

    def arrive(self, times: tuple[float, ...]) -> None:
        async def capture() -> None:
            for self.now in times:
                await self.playout.capture_frame(frame())

        asyncio.run(capture())

    def pause(self, *times: float) -> None:
        """The caller makes a sound: LiveKit pauses again and again while it hears it."""
        for self.now in times:
            self.playout.pause()

    def resume(self, at: float) -> None:
        self.now = at
        self.playout.resume()


@pytest.mark.parametrize(
    ("arrivals", "runs", "found"),
    [
        # The second sentence comes 0.2 s after the first has played out, and the third while 0.1 s
        # of the second is left.
        (
            (*BURST, 100.7, 100.71, 100.72, 100.9, 100.91),
            [(100.0, 0.0, 0.5), (100.7, 0.5, 0.5)],
            {"stalls_ms": [200.0], "inventory_low_ms": 0.0},
        ),
        # The second sentence comes with 0.1 s of the first still to play.
        (
            (*BURST, 100.4, 100.41, 100.42),
            [(100.0, 0.0, 0.8)],
            {"stalls_ms": [], "inventory_low_ms": 100.0},
        ),
        # Synthesis keeps ahead. That the first frame plays at once is no shortage.
        ((100.0, 100.08, 100.16), [(100.0, 0.0, 0.3)], {"stalls_ms": []}),
    ],
)
def test_a_replys_gaps_and_its_least_audio_ahead(
    arrivals: tuple[float, ...], runs: list[tuple[float, float, float]], found: dict[str, Any]
) -> None:
    reply = Reply()
    reply.segment(arrivals, *runs)
    length = round(100.0 * len(arrivals), 1)
    assert reply.playout.take() == {"audio_ms": length, "played_ms": length} | found
    assert reply.playout.take() == {}  # it is told once
    assert (reply.sink.frames, reply.sink.calls) == (len(arrivals), ["flush"])


def test_a_pause_is_no_stall_and_a_gap_between_two_segments_is() -> None:
    reply = Reply()
    reply.arrive(BURST)
    reply.pause(100.2)
    reply.resume(100.6)
    # The output drops the 0.1 s that it held as it paused.
    reply.segment((), (100.0, 0.0, 0.2), (100.6, 0.3, 0.2))
    reply.segment((101.1, 101.11), (101.1, 0.0, 0.2))
    assert reply.playout.take() == {"audio_ms": 700.0, "played_ms": 600.0, "stalls_ms": [300.0]}
    assert reply.sink.calls == ["pause", "resume", "flush", "flush"]


def test_a_gap_after_an_interruption_is_a_stall_again() -> None:
    reply = Reply()
    reply.arrive(BURST)
    reply.pause(100.2, 100.23, 100.26)
    reply.resume(100.4)
    reply.segment((), (100.0, 0.0, 0.2), (100.4, 0.2, 0.3))
    reply.segment((101.0, 101.01), (101.0, 0.0, 0.2))
    assert reply.playout.take()["stalls_ms"] == [300.0]
    reply.segment((200.0, 200.5), (200.0, 0.0, 0.1), (200.5, 0.1, 0.1))
    assert reply.playout.take()["stalls_ms"] == [400.0]


def test_a_pause_that_no_resume_ends_lasts_into_the_next_reply() -> None:
    reply = Reply()
    reply.arrive((100.0, 100.01))
    reply.pause(100.1)
    reply.segment((), (100.0, 0.0, 0.1))
    assert reply.playout.take()["stalls_ms"] == []
    reply.resume(105.0)
    reply.segment((104.0, 104.01), (104.0, 0.0, 0.1), (105.0, 0.1, 0.1), (105.5, 0.1, 0.1))
    assert reply.playout.take()["stalls_ms"] == [400.0]


def test_what_nobody_measured_is_left_out() -> None:
    # A sink that does not say what it played.
    reply = Reply()
    reply.segment((100.0, 100.5))
    assert reply.playout.take() == {"audio_ms": 200.0, "played_ms": 0.0}
    # A segment that was under way when the playout was put above its output.
    sink = reply.sink
    asyncio.run(sink.capture_frame(frame()))
    sink.flush()
    sink.on_playback_finished(playback_position=0.1, interrupted=False)
    assert reply.playout.take() == {}


def test_the_session_waits_for_and_clears_the_output_through_the_playout() -> None:
    async def scenario() -> tuple[Any, Reply]:
        reply = Reply()
        await reply.playout.capture_frame(frame())
        reply.playout.flush()
        waiting = asyncio.create_task(reply.playout.wait_for_playout())
        await asyncio.sleep(0)
        assert not waiting.done()
        reply.playout.clear_buffer()
        reply.sink.on_playback_finished(playback_position=0.05, interrupted=True)
        return await asyncio.wait_for(waiting, 1.0), reply

    finished, reply = asyncio.run(scenario())
    assert (finished.playback_position, finished.interrupted) == (0.05, True)
    assert reply.sink.calls == ["flush", "clear_buffer"]
    assert reply.playout.take() == {"audio_ms": 100.0, "played_ms": 50.0}
