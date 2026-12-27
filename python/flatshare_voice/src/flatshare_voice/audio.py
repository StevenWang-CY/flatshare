"""A caller's sound: a microphone that speaks clips in real time, the agent's speech as it is heard,
and a recording of both.

Every time is ``time.monotonic()`` in this process, so no clock offset enters a latency from the
microphone to the agent's audio.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import math
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from livekit import rtc

SAMPLE_RATE = 16_000
"""The microphone's and the corpus's."""
FRAME = SAMPLE_RATE // 100
"""The samples of 10 ms, the piece in which audio is sent."""
AGENT_RATE = 24_000
AGENT_SPEECH_RMS = 0.02
"""Agent audio at or above this RMS, of full scale, is speech."""
AGENT_STATE = "lk.agent.state"
"""The attribute in which a LiveKit agent says what it does. It says ``speaking`` until the last
frame of a reply has gone out, which is a little before the caller has heard it."""


def ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


async def until[T](condition: Callable[[], T], timeout: float, what: str) -> T:
    """Wait until ``condition()`` is true, and return what it gave. TimeoutError(``what``) if it never
    is."""
    deadline = time.monotonic() + timeout
    while not (found := condition()):
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        await asyncio.sleep(0.01)
    return found


@dataclass
class Clip:
    """A line of the corpus."""

    name: str
    samples: np.ndarray
    onset_frame: int
    """The first frame within 20 dB of the loudest, where the speech begins."""
    offset_frame: int
    """The frame after the last such one, where it ends."""

    @classmethod
    def load(cls, name: str, path: Path) -> Clip:
        with wave.open(str(path)) as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError(f"{path}: expected 16 kHz mono 16-bit PCM")
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
        rms = np.sqrt(np.mean(_in_frames(samples).astype(np.float64) ** 2, axis=1))
        speech = np.flatnonzero(rms >= 0.1 * rms.max())
        return cls(name, samples, int(speech[0]), int(speech[-1]) + 1)


def _in_frames(samples: np.ndarray) -> np.ndarray:
    """``samples`` with a frame to a row, the last one filled up with silence."""
    return np.pad(samples, (0, -len(samples) % FRAME)).reshape(-1, FRAME)


def write_wav(path: Path, samples: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    """Write 16-bit samples. A stereo sound has a column for each channel."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1 if samples.ndim == 1 else samples.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())


def resample(pcm: np.ndarray, up: int, down: int) -> np.ndarray:
    """16-bit PCM between 16 and 24 kHz, by way of 48 kHz: (2, 3) takes 24 kHz to 16, and (3, 2) back.
    A low-pass filter at 8 kHz keeps the speech band and lets nothing fold into it."""
    taps = 96
    n = np.arange(taps) - (taps - 1) / 2
    cutoff = 1 / 6  # 8 of 48 kHz
    fir = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(taps, 8.0)
    fir *= up / fir.sum()  # the zeros put in below take the gain away
    stuffed = np.zeros(len(pcm) * up)
    stuffed[::up] = pcm
    out = np.convolve(stuffed, fir, mode="same")[::down]
    return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def upsample_track(pcm: np.ndarray) -> np.ndarray:
    """``resample(pcm, 3, 2)`` of a whole call, one stretch of sound at a time: digital silence stays
    silence, so it takes the memory of the longest line and not of the call."""
    out = np.zeros(math.ceil(len(pcm) * 3 / 2), dtype=np.int16)
    sound = np.flatnonzero(pcm)
    if not len(sound):
        return out
    margin = 64  # samples of silence on each side, more than the filter's reach of 16
    breaks = np.flatnonzero(np.diff(sound) > 2 * margin)
    for first, last in zip(sound[np.r_[0, breaks + 1]], sound[np.r_[breaks, -1]], strict=True):
        start = max(0, first - margin) // 2 * 2  # even, to keep the output's sample phase
        stretch = resample(pcm[start : last + margin], 3, 2)
        out[start * 3 // 2 : start * 3 // 2 + len(stretch)] = stretch
    return out


class Recorder:
    """A track's frames, each with the time at which the caller sent or received it."""

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self.frames: list[tuple[float, np.ndarray]] = []

    def add(self, at: float, samples: np.ndarray) -> None:
        self.frames.append((at, samples))

    def signal(self, start: float, length: int) -> np.ndarray:
        """The track as ``length`` samples from ``start`` on. A frame can be late and never early, so
        the frame that came soonest after its turn dates the ones before it. A gap of a frame or more
        stays a gap."""
        out = np.zeros(length, dtype=np.int16)
        if not self.frames:
            return out
        sizes = np.array([len(samples) for _, samples in self.frames])
        slots = np.concatenate(([0], np.cumsum(sizes)[:-1]))
        late = (np.array([at for at, _ in self.frames]) - start) * self.rate - slots
        least = np.minimum.accumulate(late[::-1])[::-1]
        shift = least[0]
        for (_, samples), slot, floor in zip(self.frames, slots, least, strict=True):
            if floor - shift >= len(samples):
                shift = floor
            at = max(0, round(slot + shift))
            out[at : at + len(samples)] = samples[: max(0, length - at)]
        return out


class Microphone:
    """A track in real time: the clips that are played, and silence between them."""

    def __init__(self, recorder: Recorder | None = None) -> None:
        # A short queue, so that a frame is on its way within 50 ms of its capture.
        self.source = rtc.AudioSource(SAMPLE_RATE, 1, queue_size_ms=50)
        self.max_lateness_s = 0.0
        """How late a frame ever was, which says whether the caller kept up."""
        self._recorder = recorder
        self._clips: asyncio.Queue[tuple[Clip, asyncio.Future[dict[str, float]]]] = asyncio.Queue()
        self._due = 0.0

    def play(self, clip: Clip) -> asyncio.Future[dict[str, float]]:
        """Queue ``clip``. Its future gives when its ``start``, ``onset``, ``speech_end`` and ``end``
        went out."""
        done = asyncio.get_running_loop().create_future()
        self._clips.put_nowait((clip, done))
        return done

    async def run(self) -> None:
        silence = np.zeros(FRAME, dtype=np.int16)
        self._due = time.monotonic()
        while True:
            if self._clips.empty():
                await self._send(silence)
            else:
                clip, done = self._clips.get_nowait()
                first, *others = _in_frames(clip.samples)
                sent = [await self._send(first)]
                for frame in others:
                    await self._pace()
                    sent.append(await self._send(frame))
                done.set_result(
                    {
                        "start": sent[0],
                        "onset": sent[clip.onset_frame],
                        "speech_end": sent[min(clip.offset_frame, len(sent) - 1)],
                        "end": sent[-1],
                    }
                )
            await self._pace()

    async def _send(self, samples: np.ndarray) -> float:
        """Send a frame, and return when it went out."""
        await self.source.capture_frame(rtc.AudioFrame(samples.tobytes(), SAMPLE_RATE, 1, FRAME))
        now = time.monotonic()
        if self._recorder is not None:
            self._recorder.add(now, samples)
        return now

    async def _pace(self) -> None:
        """Wait until the next frame is due."""
        self._due += FRAME / SAMPLE_RATE
        late = time.monotonic() - self._due
        if late < 0:
            await asyncio.sleep(-late)
            return
        self.max_lateness_s = max(self.max_lateness_s, late)
        if late > 0.05:
            self._due = time.monotonic()  # rather than send what was missed in a burst


class AgentAudio:
    """The agent's speech as the caller hears it: ``spans`` of audio above the threshold, each with
    its start and its end."""

    GAP = 0.1
    """A quieter stretch that is shorter than this does not end a span."""

    def __init__(self, recorder: Recorder | None = None) -> None:
        self.spans: list[list[float]] = []
        self._recorder = recorder

    async def consume(self, track: rtc.Track) -> None:
        stream = rtc.AudioStream(track, sample_rate=AGENT_RATE, num_channels=1, frame_size_ms=10)
        try:
            async for event in stream:
                now = time.monotonic()
                received = np.frombuffer(event.frame.data, dtype=np.int16)
                if self._recorder is not None:
                    self._recorder.add(now, received.copy())
                if np.sqrt(np.mean((received / 32768.0) ** 2)) < AGENT_SPEECH_RMS:
                    continue
                if self.spans and now - self.spans[-1][1] <= self.GAP:
                    self.spans[-1][1] = now
                else:
                    self.spans.append([now, now])
        finally:
            await stream.aclose()

    def speaking_at(self, t: float) -> bool:
        return any(start <= t <= end + self.GAP for start, end in self.spans)

    def started_between(self, a: float, b: float) -> bool:
        return any(a < start < b for start, _ in self.spans)

    def gaps_between(self, a: float, b: float, shortest: float) -> list[float]:
        """The quiet of at least ``shortest`` seconds between the spans that start from ``a`` to
        ``b``."""
        spans = [span for span in self.spans if a <= span[0] <= b]
        gaps = [after[0] - before[1] for before, after in itertools.pairwise(spans)]
        return [gap for gap in gaps if gap >= shortest]

    async def first_onset_after(self, t: float, timeout: float) -> float:
        """When the agent first starts to speak after ``t``."""

        def started() -> float | None:
            return next((start for start, _ in self.spans if start > t), None)

        return await until(started, timeout, "the agent did not start speaking")

    async def end_of_span_at(self, t: float, timeout: float) -> float:
        """When the speech that was under way at ``t`` stopped."""

        def stopped() -> float | None:
            span = next((s for s in self.spans if s[0] <= t <= s[1] + self.GAP), [t, t])
            return span[1] if time.monotonic() - span[1] > self.GAP else None

        return await until(stopped, timeout, "the agent did not stop speaking")

    async def silent_after(self, t: float, quiet: float, timeout: float) -> float:
        """When the agent's last audio was, once ``quiet`` seconds have passed since it and since
        ``t``. Without audio after ``t`` it is ``t``."""

        def silent() -> float | None:
            last = max((end for _, end in self.spans if end >= t), default=t)
            return last if time.monotonic() - last >= quiet else None

        return await until(silent, timeout, "the agent did not stop speaking")


class AgentState:
    """What the agent said it was doing, and when the caller heard of each change."""

    def __init__(self) -> None:
        self.changes: list[tuple[float, str]] = []

    def record(self, state: str, at: float | None = None) -> None:
        if not self.changes or self.changes[-1][1] != state:
            self.changes.append((time.monotonic() if at is None else at, state))

    async def left_speaking_after(self, t: float, timeout: float) -> float | None:
        """When the agent first stopped speaking after ``t``, or None if it never says so."""

        def left() -> float | None:
            changes = itertools.pairwise(self.changes)
            return next((at for (_, was), (at, _) in changes if was == "speaking" and at > t), None)

        with contextlib.suppress(TimeoutError):
            return await until(left, timeout, "the agent did not stop speaking")
        return None


def agents(room: rtc.Room) -> list[rtc.RemoteParticipant]:
    return [
        participant
        for participant in room.remote_participants.values()
        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT
    ]
