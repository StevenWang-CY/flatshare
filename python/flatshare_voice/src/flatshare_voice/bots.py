"""Callers that measure the voice agent by the sound they hear (``flatshare-voice bots``).

A :class:`Caller` joins a room of its own, speaks lines of the corpus into it and times the agent's
audio. Voice-to-voice latency (V2V) runs from the end of a line to the agent's first sound. On a
share of the turns the caller interrupts the reply, which times two more things: how soon the agent
falls silent, and how soon it answers the interruption.

A turn fails when no reply comes in time. Its line in ``turns.jsonl`` has an ``error`` and keeps what
was measured before, and the summary counts the missing reply at the timeout, so a failure raises a
percentile rather than leaving it out.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import platform
import random
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from livekit import api, rtc

from flatshare_stats import percentiles, replies, v2v_samples

from .audio import (
    AGENT_RATE,
    AGENT_STATE,
    SAMPLE_RATE,
    AgentAudio,
    AgentState,
    Clip,
    Microphone,
    Recorder,
    agents,
    ms,
    until,
    upsample_track,
    write_wav,
)
from .protocol import AGENT_NAME

QUIET_S = 1.0
"""The shortest time from a reply's last sound to the next line. It is also the quiet that ends the
reply of an agent that does not publish its state."""
TAIL_S = 0.3
"""The quiet after the agent says that it has finished in which its last frames still arrive."""
PAUSE_S = 0.3
"""The shortest quiet inside a reply that counts as a pause."""
JOIN_STAGGER_S = 0.25
"""The time between two callers' joins. LiveKit's dispatcher can lose the job of a room that is
created within milliseconds of another, and does not try again."""

Row = dict[str, Any]
"""A turn's line in turns.jsonl."""


@dataclass(frozen=True)
class BotsConfig:
    """Who calls, and how the calls go."""

    url: str
    api_key: str
    api_secret: str
    corpus: Path
    callers: int = 2
    turns: int = 20
    barge_in: float = 0.25
    """The share of turns on which the caller interrupts the reply."""
    barge_in_delay: tuple[float, float] = (0.6, 1.5)
    """The seconds into a reply at which an interruption begins, from this range."""
    think: tuple[float, float] = (1.0, 3.0)
    """The seconds between a reply and the next line, from this range."""
    reply_timeout: float = 30.0
    seed: int = 0
    warmup_turns: int = 0
    """Turns that open a call unmeasured and without interruptions. They draw from a generator of
    their own, so the turns after them are those of the same call without them."""
    in_order: bool = False
    """Speak the corpus's lines in their order: caller i from line i x ``turns`` on."""
    save_audio: bool = False
    """Keep each call's sound, and write it once all calls have ended."""

    def __post_init__(self) -> None:
        if self.callers < 1 or self.turns < 1:
            raise ValueError("callers and turns must be 1 or more")
        if not 0.0 <= self.barge_in <= 1.0:
            raise ValueError("barge_in is a share of the turns, from 0 to 1")
        if self.warmup_turns < 0:
            raise ValueError("warmup_turns cannot be negative")


class Corpus:
    """The clips that ``render-callers`` wrote: lines, and interruptions."""

    def __init__(self, directory: Path) -> None:
        clips: dict[str, list[Clip]] = {"turn": [], "barge_in": []}
        for name, entry in sorted(json.loads((directory / "manifest.json").read_text()).items()):
            clips[entry["kind"]].append(Clip.load(name, directory / f"{name}.wav"))
        self.turns, self.barge_ins = clips["turn"], clips["barge_in"]
        if not self.turns or not self.barge_ins:
            raise ValueError(f"{directory}: the corpus needs turn and barge_in clips")


class Caller:
    """One caller, and their call."""

    def __init__(self, config: BotsConfig, corpus: Corpus, index: int, run_id: str) -> None:
        self.config = config
        self.corpus = corpus
        self.index = index
        self.rng = random.Random(config.seed * 1000 + index)
        self.room_name = f"flatshare-bot-{run_id}-{index}"
        self.room = rtc.Room()
        self.sent = Recorder(SAMPLE_RATE) if config.save_audio else None
        self.received = Recorder(AGENT_RATE) if config.save_audio else None
        self.microphone = Microphone(self.sent)
        self.agent_audio = AgentAudio(self.received)
        self.agent_state = AgentState()
        self.agent_track: rtc.Track | None = None
        self.moments: dict[int, dict[str, float]] = {}
        """When each turn's events happened, as far as it got."""
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def max_lateness_s(self) -> float:
        return self.microphone.max_lateness_s

    async def call(self, record: Callable[[Row], None]) -> None:
        """Hold the whole call, and give each turn's line to ``record``."""
        try:
            await self.join()
            await self.listening()
            await self.play(record)
        finally:
            await self.hang_up()

    async def join(self) -> None:
        """Join the room, whose token asks LiveKit for the agent, and open the microphone. The agent
        is followed from here on: its audio, and the state that it publishes."""

        def is_agent(participant: rtc.Participant) -> bool:
            return participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT

        @self.room.on("track_subscribed")
        def subscribed(track: rtc.Track, _: Any, participant: rtc.RemoteParticipant) -> None:
            if is_agent(participant) and track.kind == rtc.TrackKind.KIND_AUDIO:
                self.agent_track = track
                self._tasks.add(asyncio.create_task(self.agent_audio.consume(track)))

        @self.room.on("participant_attributes_changed")
        def attributes_changed(changed: dict[str, str], participant: rtc.Participant) -> None:
            if is_agent(participant) and AGENT_STATE in changed:
                self.agent_state.record(changed[AGENT_STATE])

        config = self.config
        agent = api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)])
        token = (
            api.AccessToken(config.api_key, config.api_secret)
            .with_identity(f"caller-{self.index}")
            .with_grants(api.VideoGrants(room_join=True, room=self.room_name))
            .with_room_config(agent)
        )
        await self.room.connect(config.url, token.to_jwt())
        track = rtc.LocalAudioTrack.create_audio_track("microphone", self.microphone.source)
        options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        await self.room.local_participant.publish_track(track, options)
        self._tasks.add(asyncio.create_task(self.microphone.run()))

    async def listening(self) -> None:
        """Wait until the agent listens, and half a second of silence more."""

        def listens() -> bool:
            states = (agent.attributes.get(AGENT_STATE) for agent in agents(self.room))
            return "listening" in states

        await until(listens, self.config.reply_timeout, "the agent never listened")
        self.agent_state.record("listening")
        await asyncio.sleep(0.5)

    async def hang_up(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.microphone.source.aclose()
        await self.room.disconnect()

    async def play(
        self, record: Callable[[Row], None], go_on: Callable[[], bool] = lambda: True
    ) -> bool:
        """Play the turns, the warm-up turns first, and give each one's line to ``record`` as it ends.
        The call ends before a turn for which ``go_on()`` is false. Returns whether it played all."""
        config = self.config
        warmup = random.Random(f"warmup-{config.seed}-{self.index}")
        for number in range(config.warmup_turns + config.turns):
            if not go_on():
                return False
            warm = number < config.warmup_turns
            try:
                row = await self.turn(number, warmup if warm else None)
            except TimeoutError as error:
                row = {"caller": self.index, "turn": number, "error": str(error)}
            if warm:
                row["warmup"] = True
            record(row)
            await asyncio.sleep((warmup if warm else self.rng).uniform(*config.think))
        return True

    def draw(self, number: int, warmup: random.Random | None) -> tuple[Clip, Clip | None, float]:
        """A turn's line, its interruption if it has one, and how far into the reply that begins. All
        are drawn before the turn plays, so a turn that fails leaves the later ones as they were."""
        config, rng = self.config, warmup or self.rng
        if config.in_order and warmup is None:
            measured = number - config.warmup_turns + self.index * config.turns
            line = self.corpus.turns[measured % len(self.corpus.turns)]
        else:
            line = rng.choice(self.corpus.turns)
        if warmup is not None or rng.random() >= config.barge_in:
            return line, None, 0.0
        delay = rng.uniform(*config.barge_in_delay)
        return line, rng.choice(self.corpus.barge_ins), delay

    async def turn(self, number: int, warmup: random.Random | None = None) -> Row:
        """Play one turn, and time it. A warm-up turn draws from ``warmup``."""
        audio, timeout = self.agent_audio, self.config.reply_timeout
        line, interruption, delay = self.draw(number, warmup)
        at = self.moments[number] = {}
        played = await self.microphone.play(line)
        at |= {"start": played["start"], "speech_end": played["speech_end"]}
        reply = at["reply"] = await audio.first_onset_after(played["speech_end"], timeout)
        counts = asyncio.create_task(self.receiver_counts())
        row: Row = {
            "caller": self.index,
            "turn": number,
            "clip": line.name,
            "v2v_ms": ms(reply - played["speech_end"]),
            # Whether the agent took a pause inside the line for its end.
            "spoke_during_turn": audio.started_between(played["onset"], played["speech_end"]),
            "barge_in": False,
        }
        try:
            if interruption is not None:
                await asyncio.sleep(max(0.0, reply + delay - time.monotonic()))
                reply = await self.interrupt(interruption, reply, row, at)
                await counts
                counts = asyncio.create_task(self.receiver_counts())
            end, row["end_by"] = await self.reply_end(reply)
            at["end"] = end
            row["reply_audio_ms"] = ms(end - reply)
            row["reply_pauses_ms"] = self.pauses(reply, end)
            before, after = await counts, await self.receiver_counts()
            if before is not None and after is not None:
                row["received"] = {key: after[key] - before[key] for key in after}
        except TimeoutError as error:
            row["error"] = str(error)
        finally:
            counts.cancel()
        return row

    async def interrupt(self, clip: Clip, reply: float, row: Row, at: dict[str, float]) -> float:
        """Speak over the reply that began at ``reply``, and add what comes of it to ``row`` and
        ``at``. Returns when the reply to the interruption began."""
        audio, timeout = self.agent_audio, self.config.reply_timeout
        played = await self.microphone.play(clip)
        onset, speech_end = played["onset"], played["speech_end"]
        at |= {"barge_in": onset, "barge_in_speech_end": speech_end}
        row |= {"barge_in": True, "barge_in_clip": clip.name}
        row["interrupted_speech"] = audio.speaking_at(onset)
        if row["interrupted_speech"]:
            silence = at["silence"] = await audio.end_of_span_at(onset, timeout)
            row["barge_in_to_silence_ms"] = ms(max(0.0, silence - onset))
        second = at["barge_in_reply"] = await audio.first_onset_after(speech_end, timeout)
        row["v2v_after_barge_in_ms"] = ms(second - speech_end)
        row["interrupted_reply_pauses_ms"] = self.pauses(reply, onset)
        return second

    async def reply_end(self, reply: float) -> tuple[float, str]:
        """When the last sound of the reply that began at ``reply`` was, and how the caller knows:
        from the agent's ``state``, or from QUIET_S of ``silence`` when it publishes none. Returns
        QUIET_S after that sound at the earliest."""
        audio, timeout = self.agent_audio, self.config.reply_timeout
        left = await self.agent_state.left_speaking_after(reply, timeout * 2)
        if left is None:
            return await audio.silent_after(reply, QUIET_S, timeout * 2), "silence"
        await audio.silent_after(left, TAIL_S, timeout)
        end = max((e for s, e in audio.spans if reply <= s <= time.monotonic()), default=reply)
        await asyncio.sleep(max(0.0, end + QUIET_S - time.monotonic()))
        return end, "state"

    def pauses(self, start: float, end: float) -> list[float]:
        return [ms(gap) for gap in self.agent_audio.gaps_between(start, end, PAUSE_S)]

    async def receiver_counts(self) -> dict[str, int] | None:
        """How many samples the caller's WebRTC receiver has played so far, and how many of them it
        made up because their packet had not come (concealed). None if it does not say."""
        if self.agent_track is None:
            return None
        try:
            stats = await asyncio.wait_for(self.agent_track.get_stats(), 1.0)
        except Exception:  # the turn is worth more than its counts
            return None
        for stat in stats:
            if stat.HasField("inbound_rtp"):
                inbound = stat.inbound_rtp.inbound
                return {
                    "samples": inbound.total_samples_received,
                    "concealed": inbound.concealed_samples,
                    "silent_concealed": inbound.silent_concealed_samples,
                }
        return None

    def save(self, out_dir: Path, rows: Iterable[Row]) -> None:
        """Write the call that ``save_audio`` kept, as the caller had it.

        ``call-<i>.wav`` has what the caller sent on the left and what they heard on the right.
        ``call-<i>.json`` says when it starts, and gives each turn as turns.jsonl does with the times
        of its events in seconds into the sound (``at``).
        """
        if self.sent is None or self.received is None:
            raise ValueError("the caller kept no audio: save_audio is off")
        tracks = [track for track in (self.sent, self.received) if track.frames]
        start = min(track.frames[0][0] for track in tracks)
        end = max(track.frames[-1][0] + len(track.frames[-1][1]) / track.rate for track in tracks)
        length = math.ceil((end - start) * AGENT_RATE)
        spoken = upsample_track(self.sent.signal(start, math.ceil((end - start) * SAMPLE_RATE)))
        stereo = np.zeros((length, 2), dtype=np.int16)
        stereo[: len(spoken), 0] = spoken[:length]
        stereo[:, 1] = self.received.signal(start, length)
        write_wav(out_dir / f"call-{self.index}.wav", stereo, AGENT_RATE)
        turns = [
            {key: value for key, value in row.items() if key != "caller"}
            | {"at": {event: round(t - start, 4) for event, t in self.moments[row["turn"]].items()}}
            for row in rows
        ]
        call = {
            "caller": self.index,
            "room": self.room_name,
            "rate": AGENT_RATE,
            "channels": ["caller", "agent"],
            "start": {"monotonic": start, "wall": start + time.time() - time.monotonic()},
            "seconds": round(length / AGENT_RATE, 3),
            "turns": turns,
        }
        write_json(out_dir / f"call-{self.index}.json", call)


def summarize(
    rows: Iterable[Row], lateness: Iterable[float], timeout_s: float = 30.0
) -> dict[str, Any]:
    """The summary of the measured turns. What a turn waited for in vain, a reply or the agent's
    silence, counts at the timeout."""
    rows = [row for row in rows if not row.get("warmup")]
    timeout_ms = timeout_s * 1000
    v2v, censored = v2v_samples(rows, timeout_ms)
    interrupted = [row for row in rows if row.get("barge_in")]
    silences = [r.get("barge_in_to_silence_ms") for r in interrupted if r["interrupted_speech"]]
    endless = silences.count(None)
    summary = {
        "turns": len(rows),
        "errors": sum("error" in row for row in rows),
        "v2v_ms": percentiles(v2v, censored),
        "barge_in_to_silence_ms": percentiles(
            [timeout_ms if silence is None else silence for silence in silences], endless
        ),
        "barge_ins": len(interrupted),
        "barge_ins_after_the_reply": len(interrupted) - len(silences),
        "caller_max_lateness_ms": ms(max(lateness, default=0.0)),
    }
    if any("reply_pauses_ms" in row for row in rows):
        summary["replies"] = replies(rows, quiet_ms=QUIET_S * 1000)
    return summary


async def run_bots(config: BotsConfig, out_dir: Path) -> dict[str, Any]:
    """Run the calls of ``config``, and write their record to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(config.corpus)
    run_id = uuid.uuid4().hex[:8]
    callers = [Caller(config, corpus, i, run_id) for i in range(config.callers)]
    rows: list[Row] = []
    started = time.time()
    with (out_dir / "turns.jsonl").open("w") as log:

        def record(row: Row) -> None:
            rows.append(row)
            print(json.dumps(row), file=log, flush=True)

        async def call(caller: Caller) -> None:
            await asyncio.sleep(caller.index * JOIN_STAGGER_S)
            await caller.call(record)

        await asyncio.gather(*map(call, callers))
    summary = summarize(rows, [c.max_lateness_s for c in callers], config.reply_timeout)
    run = {
        "kind": "voice-bots",
        "config": config_record(config),
        "host": platform.node(),
        "run_id": run_id,
        "started": started,
        "finished": time.time(),
    }
    write_json(out_dir / "run.json", run)
    write_json(out_dir / "summary.json", summary)
    if config.save_audio:  # last, so that it delays nothing that is measured
        for caller in callers:
            caller.save(out_dir, [row for row in rows if row["caller"] == caller.index])
    return summary


def config_record(config: BotsConfig) -> dict[str, Any]:
    """``config`` for a run's record, without its secret."""
    return asdict(config) | {"api_secret": "<redacted>", "corpus": str(config.corpus)}


def write_json(path: Path, data: Any) -> None:
    """Write ``data`` whole, so that a reader never sees half of it."""
    staged = path.with_name(f".{path.name}.{os.getpid()}")
    staged.write_text(json.dumps(data, indent=1) + "\n")
    staged.replace(path)
