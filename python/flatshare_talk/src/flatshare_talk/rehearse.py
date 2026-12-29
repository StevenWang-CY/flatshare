"""A talk without a person: your lines come from files, and nothing is played.

It takes the page's place. The microphone's blocks leave at their pace with the lines mixed in, the
speech that comes back is laid on the same time line, and both are kept as a stereo recording, you
on the left. The rest is the talk itself: the voice model, the agent and the repository are real.

A scene is a list of lines, said in order. Each waits for an event of the journal and then for some
seconds more::

    {"voice": "Samantha", "lines": [
        {"say": "Run the tests and fix what fails.", "after": "talk.open", "wait": 1},
        {"say": "How is it going?", "after": "step.print", "where": {"failed": 2}, "wait": 4},
        {"after": "agent.done", "wait": 6}]}

The last one says nothing and ends the talk. macOS speaks the lines, each into a file. The journal
gets two events more, ``you.say`` and ``you.said``, at the beginning and the end of each line.
"""

from __future__ import annotations

import asyncio
import subprocess
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .ear import BLOCK, RATE
from .journal import Event, Journal
from .line import BLOCK_S, Line

SPEECH_RATE = 48_000
CUE_S = 240.0
"""How long a line waits for its event before the rehearsal is given up."""
ROOM = 3e-4
"""The loudness (RMS) of the room: no microphone hears digital silence."""


class Held(Protocol):
    """A talk, as far as a rehearsal has to do with it."""

    journal: Journal
    line: Line


class Rehearsal:
    """The :class:`~flatshare_talk.line.Speaker` of a talk that nobody holds, from a scene as above.

    With ``echo``, that much of the voice (in dB) comes back through the microphone 40 ms later, as
    from a loudspeaker whose echo is not cancelled well.
    """

    def __init__(self, scene: dict[str, Any], *, echo: float | None = None) -> None:
        self._scene = [{"voice": scene.get("voice"), **line} for line in scene["lines"]]
        self._spoken = {
            (line["say"], line["voice"]): spoken(line["say"], line["voice"])
            for line in self._scene
            if "say" in line
        }
        self._gain = None if echo is None else 10 ** (echo / 20)
        self._yours: list[np.ndarray] = []
        """The microphone, block by block."""
        self._voice = np.zeros(0, np.float32)
        """The voice, on the same time line at 48 kHz."""
        self._begins = self._until = 0
        """The samples at which the newest reply begins, and at which all that has come is played."""
        self._sounding = False
        """The voice is heard, or there is a gap in what it says."""
        self._id = ""
        """The newest reply's."""
        self._begun = self._whole = self._dropped = self._awaited = False
        """Whether some of it has come, or all of it, whether nobody is to hear it, and whether the model
        waits for its end."""
        self._tells: list[tuple[int, Callable[[Line], None]]] = []
        """What the page would tell the line, and from which sample on."""
        self._line = np.zeros(0, np.float32)
        self._noise = np.random.default_rng(0)
        self._seen: list[Event] = []

    # The voice ---------------------------------------------------------------------------------

    @property
    def _now(self) -> int:
        """The sample that is being played."""
        return len(self._yours) * BLOCK * SPEECH_RATE // RATE

    def sound(self, pcm: bytes) -> None:
        if self._dropped:
            return
        speech = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        now, id = self._now, self._id
        start = max(now, self._until)
        if not (self._sounding and self._begun):
            self._sounding = self._begun = True
            self._tells.append((start, lambda line: line.sounds(id)))
        elif self._until < now:
            ms = (now - self._until) * 1000 // SPEECH_RATE
            self._tells.append((now, lambda line: line.gap(ms)))
        self._until = start + len(speech)
        if len(self._voice) < self._until:
            more = np.zeros(self._until - len(self._voice) + SPEECH_RATE, np.float32)
            self._voice = np.concatenate([self._voice, more])
        self._voice[start : self._until] = speech

    def cue(self, type: str, **fields: Any) -> None:
        match type:
            case "segment":
                self._id, self._begins = fields["id"], max(self._now, self._until)
                self._begun = self._whole = self._dropped = self._awaited = False
            case "whole":
                self._whole = True
            case "end":
                self._whole = self._awaited = True
            case "retract" if self._begins >= self._now:
                self._drop(self._begins)
                self._dropped = True
            case "hush":
                self._drop(self._now)
                self._sounding = self._awaited = False

    def _drop(self, at: int) -> None:
        self._voice[at : self._until] = 0
        self._until = min(self._until, at)

    # You ---------------------------------------------------------------------------------------

    async def hold(self, talk: Held) -> None:
        """Hold the talk to its end."""
        self._seen.extend(talk.journal.events)
        talk.journal.read(self._seen.append)
        speaking = asyncio.create_task(self._speak(talk))
        clock = asyncio.get_running_loop().time
        began = clock()
        while not speaking.done():
            await asyncio.sleep(max(0.0, began + (len(self._yours) + 1) * BLOCK_S - clock()))
            block = self._noise.normal(0, ROOM, BLOCK).astype(np.float32)
            said, self._line = self._line[:BLOCK], self._line[BLOCK:]
            block[: len(said)] += said
            if self._gain is not None:
                block += self._gain * self._echo()
            self._yours.append(block)
            tells, self._tells = self._tells, []
            for at, tell in tells:
                if at <= self._now:
                    tell(talk.line)
                else:
                    self._tells.append((at, tell))
            if self._whole and self._now >= self._until:
                self._plays_out(talk.line)
            pcm = (np.clip(block, -1, 1) * 32767).astype("<i2").tobytes()
            talk.line.hear(pcm)
        await speaking

    def _plays_out(self, line: Line) -> None:
        if self._sounding:
            self._sounding = False
            line.silent()
        if self._awaited:
            line.played(self._id)
            self._awaited = False

    def _echo(self) -> np.ndarray:
        start = self._now - SPEECH_RATE // 25
        heard = np.zeros(3 * BLOCK, np.float32)
        if start >= 0:
            piece = self._voice[start : start + 3 * BLOCK]
            heard[: len(piece)] = piece
        return heard.reshape(-1, 3).mean(axis=1)

    async def _speak(self, talk: Held) -> None:
        for line in self._scene:
            await self._cue(line["after"], line.get("where", {}))
            await asyncio.sleep(line.get("wait", 0))
            if "say" in line:
                talk.journal.note("you.say", text=line["say"])
                self._line = self._spoken[line["say"], line["voice"]]
                while len(self._line):
                    await asyncio.sleep(BLOCK_S / 4)
                talk.journal.note("you.said", text=line["say"])

    async def _cue(self, event: str, where: dict[str, Any]) -> None:
        """Wait until this has happened since the last line."""
        try:
            async with asyncio.timeout(CUE_S):
                while not any(
                    e["event"] == event and where.items() <= e.items() for e in self._seen
                ):
                    await asyncio.sleep(BLOCK_S / 4)
        except TimeoutError:
            raise RuntimeError(f"nothing like {event} {where} has happened") from None
        self._seen.clear()

    def save(self, path: Path) -> None:
        """Write the recording: you on the left, the voice on the right."""
        if not self._yours:  # the talk ended before its first block
            return
        you = np.repeat(np.concatenate(self._yours), 3)
        voice = np.zeros_like(you)
        voice[: len(self._voice)] = self._voice[: len(you)]
        both = (np.clip(np.stack([you, voice], axis=1), -1, 1) * 32767).astype("<i2")
        with wave.open(str(path), "wb") as file:
            file.setnchannels(2)
            file.setsampwidth(2)
            file.setframerate(SPEECH_RATE)
            file.writeframes(both.tobytes())


def spoken(text: str, voice: str) -> np.ndarray:
    """``text`` in one of macOS's voices, from its first sound to its last, at 16 kHz."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "line.wav"
        format = f"--data-format=LEI16@{RATE}"
        subprocess.run(["say", "-v", voice, "-o", path, format, text], check=True)
        with wave.open(str(path)) as file:
            pcm = file.readframes(file.getnframes())
    speech = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    loud = np.flatnonzero(np.abs(speech) > 0.02)  # the file begins and ends with silence
    return speech[loud[0] : loud[-1] + 1]
