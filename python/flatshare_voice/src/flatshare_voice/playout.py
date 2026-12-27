"""How a reply played: how much of it, and when its audio ran out.

:class:`Playout` sits above the room's audio output and passes everything on. It notes when each
frame of a reply was ready, which stretches the output reports as played, and when the session
paused it to hear whether the caller interrupts.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from livekit import rtc
from livekit.agents.voice import io

STALL_MIN_S = 0.010
"""The shortest gap that counts as a stall: one frame, the unit WebRTC sends audio in."""


@dataclass
class _Segment:
    """A piece of a reply that has played out or was cut off. All times are in seconds."""

    frames: list[tuple[float, float]]
    """When each frame was ready, and its length."""
    runs: list[tuple[float, float, float]]
    """Each stretch that played: when it began, where it is in the segment, and its length."""
    played: float


class Playout(io.AudioOutput):
    """The audio output of a call's session, which measures the replies (:meth:`take`)."""

    def __init__(self, sink: io.AudioOutput, *, clock: Callable[[], float] = time.time) -> None:
        super().__init__(
            label="FlatsharePlayout",
            next_in_chain=sink,
            capabilities=io.AudioOutputCapabilities(pause=True),
        )
        self._clock = clock
        self._frames: list[tuple[float, float]] = []
        self._runs: list[tuple[float, float, float]] = []
        self._segments: list[_Segment] = []
        self._pauses: list[list[float]] = []
        """When each pause began and ended. One that has not ended lasts to infinity."""

    def take(self) -> dict[str, Any]:
        """How the reply that has just ended played, in ms:

        - ``audio_ms`` and ``played_ms``: how much audio it had, and how much of it was played;
        - ``stalls_ms``: each gap in the playback, except where the session paused it;
        - ``inventory_low_ms``: the least audio that was still ahead when a frame came late. A reply
          whose synthesis kept ahead of its playback has none.

        A sink that does not report what it played leaves the last two out, since they are unknown
        and not zero. A reply without audio gives nothing.
        """
        segments, self._segments = self._segments, []
        pauses, self._pauses = self._pauses, [p for p in self._pauses if p[1] == math.inf]
        if not segments:
            return {}
        found: dict[str, Any] = {
            "audio_ms": ms(sum(length for segment in segments for _, length in segment.frames)),
            "played_ms": ms(sum(segment.played for segment in segments)),
        }
        if not any(segment.runs for segment in segments):
            return found
        # The segments play one after another, so a gap may lie between two of them.
        runs = [run for segment in segments for run in sorted(segment.runs)]
        gaps = [(a[0] + a[2], b[0]) for a, b in itertools.pairwise(runs)]
        found["stalls_ms"] = [
            ms(end - start)
            for start, end in gaps
            if end - start >= STALL_MIN_S
            and not any(paused < end and resumed > start for paused, resumed in pauses)
        ]
        lows = [low for segment in segments if (low := _inventory_low(segment)) is not None]
        if lows:
            found["inventory_low_ms"] = ms(min(lows))
        return found

    # LiveKit's output interface: note what happens, and pass it on.

    @property
    def sample_rate(self) -> int | None:
        return self.next_in_chain.sample_rate

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self._frames.append((self._clock(), frame.duration))
        await self.next_in_chain.capture_frame(frame)
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()
        self.next_in_chain.flush()

    def clear_buffer(self) -> None:
        self.next_in_chain.clear_buffer()

    def pause(self) -> None:
        # LiveKit pauses again with every bit of speech it hears, and resumes once.
        if not self._pauses or self._pauses[-1][1] != math.inf:
            self._pauses.append([self._clock(), math.inf])
        super().pause()

    def resume(self) -> None:
        if self._pauses and self._pauses[-1][1] == math.inf:
            self._pauses[-1][1] = self._clock()
        super().resume()

    def on_playback_progressed(self, *, started_at: float, offset: float, duration: float) -> None:
        self._runs.append((started_at, offset, duration))
        super().on_playback_progressed(started_at=started_at, offset=offset, duration=duration)

    def on_playback_finished(self, *, playback_position: float, **more: Any) -> None:
        if self._pending_playback_count > 0:  # else the segment never came through here
            self._segments.append(_Segment(self._frames, self._runs, playback_position))
            self._frames, self._runs = [], []
        super().on_playback_finished(playback_position=playback_position, **more)


def _inventory_low(segment: _Segment) -> float | None:
    """The least audio ahead of the playhead when a frame came later than the one before it lasted,
    once the segment had begun to play. None if no frame did, or nothing tells where the playhead
    was."""
    runs = sorted(segment.runs)
    if not runs:
        return None

    def playhead(at: float) -> float:
        position = 0.0
        for started, offset, length in runs:
            if at < started:
                break
            position = offset + min(at - started, length)
        return position

    lows, ready = [], 0.0
    for (before, length), (at, _) in itertools.pairwise(segment.frames):
        ready += length
        if at >= runs[0][0] and at - before > length:
            lows.append(max(0.0, ready - playhead(at)))
    return min(lows, default=None)


def ms(seconds: float) -> float:
    return round(seconds * 1000, 1)
