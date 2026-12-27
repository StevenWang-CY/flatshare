"""What the tests put in the place of the gateway, of LiveKit's session and of a caller's room."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from aiohttp import web
from livekit import rtc
from livekit.agents import (
    CloseEvent,
    CloseReason,
    ConversationItemAddedEvent,
    UserStateChangedEvent,
    llm,
)
from livekit.agents.voice import io

from flatshare_voice.audio import AGENT_STATE, FRAME, Clip
from flatshare_voice.settings import Settings

from .mocks import FIRST_SENTENCE, gateway_answer, gateway_event

REPO = Path(__file__).resolve().parents[3]
SERVING = REPO / "deploy/phastform/serving.json"
"""A serving profile as deployed."""
RUNTIME = "/run/user/1007/flatshare"
SOCKETS = {
    "FLATSHARE_LLM_UDS": f"{RUNTIME}/gateway.sock",
    "FLATSHARE_STT_UDS": f"{RUNTIME}/phastform-stt.sock",
    "FLATSHARE_TTS_UDS": f"{RUNTIME}/phastform-tts.sock",
}
"""What the worker's unit sets."""
SERVE = {"FLATSHARE_VOICE_MODE": "serve", "FLATSHARE_SERVING_PROFILE": str(SERVING)}

SESSION = "voice-RM_a1B2c3"


def settings(**env: str) -> Settings:
    return Settings.from_env(SOCKETS | env)


# The gateway


class Gateway:
    """The gateway's socket. Its attributes say how it answers, and it keeps what it was asked."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = str(directory / "gateway.sock")
        self.open = asyncio.Event()
        """While it is not set, a request for a node and a batch of events wait for their answer."""
        self.open.set()
        self.ready = (200, "ready\n")
        self.node = "gray"
        """The node it places a call on."""
        self.refusal: str | None = None
        """The code of the error that answers a request for a node, from the gateway's own."""
        self.placement: Any = None
        """An answer to a request for a node, in place of the right one."""
        self.events_status = 202
        self.chat_error: str | None = None
        """The code of the error that answers a chat request, from the gateway's own."""
        self.stream_error: str | None = None
        """The type of the error event that ends a chat's stream, from the gateway's own."""

        self.asked: list[str] = []
        """The placements asked for and given back, in order, and what a test adds."""
        self.placements: list[dict[str, Any]] = []
        self.chats: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        """Of the placements and the chats, in order. The names are in lower case."""
        self.batches: list[list[dict[str, Any]]] = []

    def events(self) -> list[str]:
        """The types of all events that came."""
        return [event["type"] for batch in self.batches for event in batch]

    async def _keep(self, request: web.Request) -> Any:
        self.headers.append({name.lower(): value for name, value in request.headers.items()})
        return await request.json()

    async def _ready(self, _: web.Request) -> web.Response:
        return web.Response(status=self.ready[0], text=self.ready[1])

    async def _place(self, request: web.Request) -> web.Response:
        body = await self._keep(request)
        self.placements.append(body)
        self.asked.append(f"place {body['session_id']}")
        await self.open.wait()
        if self.refusal is not None:
            status, answer = gateway_answer(self.refusal)
            return web.json_response(answer, status=status)
        answer = {"session_id": body["session_id"], "class": "realtime", "node": self.node}
        for server in ("stt", "tts"):
            answer[server] = f"unix:{self.directory}/{self.node}-{server}.sock"
        return web.json_response(self.placement or answer)

    async def _end(self, request: web.Request) -> web.Response:
        session_id = request.match_info["id"]
        self.asked.append(f"end {session_id}")
        return web.json_response({"session_id": session_id, "ended": True})

    async def _events(self, request: web.Request) -> web.Response:
        self.batches.append(await request.json())
        await self.open.wait()
        answer = {"accepted": len(self.batches[-1]), "duplicates": 0}
        return web.json_response(answer, status=self.events_status)

    async def _chat(self, request: web.Request) -> web.StreamResponse:
        self.chats.append(await self._keep(request))
        if self.chat_error is not None:
            status, answer = gateway_answer(self.chat_error)
            return web.json_response(answer, status=status)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        choice = {"index": 0, "delta": {"content": FIRST_SENTENCE}, "finish_reason": None}
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        await response.write(f"data: {json.dumps(chunk | {'choices': [choice]})}\n\n".encode())
        end = gateway_event(self.stream_error) if self.stream_error else b"data: [DONE]\n\n"
        await response.write(end)
        return response


@asynccontextmanager
async def gateway(directory: Path) -> AsyncIterator[Gateway]:
    """A gateway at ``gateway.sock`` in ``directory``."""
    fake = Gateway(directory)
    routes = [
        web.get("/ready", fake._ready),
        web.post("/v1/sessions", fake._place),
        web.delete("/v1/sessions/{id}", fake._end),
        web.post("/v1/events", fake._events),
        web.post("/v1/chat/completions", fake._chat),
    ]
    async with serving(directory / "gateway.sock", routes):
        try:
            yield fake
        finally:
            fake.open.set()


@asynccontextmanager
async def serving(path: Path, routes: list[web.RouteDef]) -> AsyncIterator[None]:
    """An HTTP server with ``routes`` on the Unix socket ``path``."""
    app = web.Application()
    app.add_routes(routes)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1, handler_cancellation=True)
    await runner.setup()
    await web.UnixSite(runner, str(path)).start()
    try:
        yield
    finally:
        await runner.cleanup()


async def eventually(condition: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.005)


# LiveKit's session


USER = {
    "transcription_delay": 0.2123,
    "end_of_turn_delay": 0.6,
    "on_user_turn_completed_delay": 0.0,
}
REPLY = {
    "llm_node_ttft": 0.061,
    "llm_node_ttfs": 0.3015,
    "tts_node_ttfb": 0.1762,
    "playback_latency": 0.002,
    "e2e_latency": 1.1,
}
"""LiveKit's times of one turn, in seconds: the caller's message, and the reply to it."""


def frame(seconds: float = 0.1) -> rtc.AudioFrame:
    """A frame of silence as Kokoro would send it."""
    return rtc.AudioFrame.create(24_000, 1, round(24_000 * seconds))


class FakeSink(io.AudioOutput):
    """The room's audio output. A test reports the playback for it."""

    def __init__(self) -> None:
        capabilities = io.AudioOutputCapabilities(pause=True)
        super().__init__(label="FakeSink", next_in_chain=None, capabilities=capabilities)
        self.frames = 0
        self.calls: list[str] = []

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self.frames += 1

    def flush(self) -> None:
        super().flush()
        self.calls.append("flush")

    def clear_buffer(self) -> None:
        self.calls.append("clear_buffer")

    def pause(self) -> None:
        self.calls.append("pause")

    def resume(self) -> None:
        self.calls.append("resume")


class Signals:
    """What a LiveKit session tells of a call, for a session whose audio goes to ``sink``."""

    sink: FakeSink

    def user(self, state: str, was: str = "listening") -> None:
        self.emit("user_state_changed", UserStateChangedEvent(old_state=was, new_state=state))

    def message(self, role: str, metrics: dict[str, float], interrupted: bool = False) -> None:
        item = llm.ChatMessage(role=role, content=["..."], interrupted=interrupted, metrics=metrics)
        self.emit("conversation_item_added", ConversationItemAddedEvent(item=item))

    async def speak(self, played_s: float, *, interrupted: bool = False) -> None:
        """A reply's audio goes out, and the room reports how much of it was played."""
        await self.output.audio.capture_frame(frame())
        self.output.audio.flush()
        started = time.time()
        self.sink.on_playback_started(created_at=started)
        self.sink.on_playback_progressed(started_at=started, offset=0.0, duration=played_s)
        self.sink.on_playback_finished(playback_position=played_s, interrupted=interrupted)

    async def hold_a_call(self) -> None:
        """One turn, and the caller hangs up."""
        self.user("speaking")
        self.user("listening", was="speaking")
        self.message("user", USER)
        await self.speak(1.5)
        self.message("assistant", REPLY)
        self.emit("close", CloseEvent(reason=CloseReason.PARTICIPANT_DISCONNECTED))


CALL = (
    "user_speech_started",
    "user_turn_ended",
    "playback_started",
    "playback_ended",
    "session_closed",
)
"""The lifecycle events of :meth:`Signals.hold_a_call`."""


class FakeSession(rtc.EventEmitter[str], Signals):
    """A session as the worker's hooks see it: its signals, its conversation and its output."""

    def __init__(self) -> None:
        super().__init__()
        self.sink = FakeSink()
        self.output = SimpleNamespace(audio=self.sink)
        self.interruptions: list[bool] = []
        conversation = llm.ChatContext()
        for role, text in (
            ("system", "You are Ava."),
            ("user", "A table for four."),
            ("assistant", "For what time?"),
        ):
            conversation.add_message(role=role, content=text)
        self.current_agent = SimpleNamespace(chat_ctx=conversation)

    def interrupt(self, *, force: bool = False) -> None:
        self.interruptions.append(force)


class FakeJob:
    """What the worker uses of a job's context: its room, its process and its shutdown."""

    def __init__(self, room_sid: str = "RM_a1B2c3") -> None:
        self.job = SimpleNamespace(room=SimpleNamespace(sid=room_sid))
        self.room = object()
        self.proc = SimpleNamespace(userdata={"vad": object()})
        self.callbacks: list[Any] = []

    def add_shutdown_callback(self, callback: Any) -> None:
        self.callbacks.append(callback)

    async def end(self) -> None:
        """Run the shutdown callbacks as LiveKit does, together."""
        await asyncio.gather(*(callback() for callback in self.callbacks))


# A caller's room


REPLY_S, SPOKEN_S = 0.2, 0.4
"""The fake agent answers a line REPLY_S after it ends, with SPOKEN_S of tone."""


def tone(hz: float, seconds: float, rate: int) -> np.ndarray:
    t = np.arange(round(rate * seconds)) / rate
    return (np.sin(2 * np.pi * hz * t) * 10_000).astype(np.int16)


def line(name: str, seconds: float = 0.2) -> Clip:
    """A line of the corpus: a tone, with 0.1 s of silence on each side."""
    pad = np.zeros(10 * FRAME, dtype=np.int16)
    samples = np.concatenate([pad, tone(300, seconds, 16_000), pad])
    return Clip(name, samples, 10, 10 + round(seconds * 100))


def corpus(turns: int = 8, barge_ins: int = 4) -> SimpleNamespace:
    return SimpleNamespace(
        turns=[line(f"turn-{n}") for n in range(turns)],
        barge_ins=[line(f"barge-{n}") for n in range(barge_ins)],
    )


class FakeRoom(rtc.EventEmitter[str]):
    """A caller's room on LiveKit, with an agent in it. It is also the caller's microphone and the
    stream of what they hear.

    The agent joins ``agent_after`` seconds after the caller, or never, and answers the first
    ``answers`` lines it hears, or all. After ``pause`` seconds of quiet, a reply may go on for as
    long again. With ``states`` the agent says when it speaks. A room that has a reason to
    ``refuse`` lets nobody in.
    """

    def __init__(
        self,
        *,
        agent_after: float | None = 0.05,
        answers: int | None = None,
        pause: float | None = None,
        states: bool = True,
        refuse: str | None = None,
    ) -> None:
        super().__init__()
        self.kind = rtc.TrackKind.KIND_AUDIO  # as the agent's track
        self.agent = SimpleNamespace(
            kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT, attributes={AGENT_STATE: "listening"}
        )
        self.remote_participants: dict[str, Any] = {}
        self.local_participant = SimpleNamespace(publish_track=self._publish)
        self.joined_at: float | None = None
        self.left = False
        self._agent_after, self._answers, self._refuse = agent_after, answers, refuse
        self._starts = (0.0,) if pause is None else (0.0, SPOKEN_S + pause)
        """When each stretch of a reply's sound begins, from the reply's start."""
        self._states = states
        self._replies: list[float] = []
        self._hears_speech = False

    @classmethod
    def install(cls, monkeypatch: pytest.MonkeyPatch, **options: Any) -> list[FakeRoom]:
        """Give each caller a room with ``options`` in the place of LiveKit's. Returns the rooms."""
        rooms: list[FakeRoom] = []

        def room() -> FakeRoom:
            rooms.append(cls(**options))
            return rooms[-1]

        monkeypatch.setattr(rtc, "Room", room)
        monkeypatch.setattr(rtc, "AudioSource", lambda *_, **__: rooms[-1])
        monkeypatch.setattr(rtc, "AudioStream", lambda track, **_: track)
        create = staticmethod(lambda *_: None)
        monkeypatch.setattr(rtc.LocalAudioTrack, "create_audio_track", create)
        return rooms

    async def connect(self, url: str, token: str) -> None:
        if self._refuse is not None:
            raise rtc.ConnectError(self._refuse)
        assert url == "ws://fake" and token
        self.joined_at = time.monotonic()
        if self._agent_after is not None:
            asyncio.get_running_loop().call_later(self._agent_after, self._agent_joins)

    def isconnected(self) -> bool:
        return self.joined_at is not None and not self.left

    async def disconnect(self) -> None:
        self.left = self.joined_at is not None

    async def _publish(self, *_: Any) -> None:
        pass

    def _agent_joins(self) -> None:
        self.remote_participants["agent"] = self.agent
        self.emit("track_subscribed", self, None, self.agent)

    def _say(self, state: str) -> None:
        self.emit("participant_attributes_changed", {AGENT_STATE: state}, self.agent)

    async def capture_frame(self, sent: rtc.AudioFrame) -> None:
        """The caller's microphone. The agent answers a line when it falls quiet."""
        loud = int(np.abs(np.frombuffer(sent.data, dtype=np.int16)).max()) > 1000
        if self._hears_speech and not loud and len(self._replies) != self._answers:
            loop = asyncio.get_running_loop()
            start = time.monotonic() + REPLY_S
            self._replies.append(start)
            if self._states:
                loop.call_at(start, self._say, "speaking")
                loop.call_at(start + self._starts[-1] + SPOKEN_S, self._say, "listening")
        self._hears_speech = loud
        await asyncio.sleep(0)

    async def __aiter__(self) -> AsyncIterator[Any]:
        """What the caller hears: 10 ms every 10 ms, of a reply's tone or of silence."""
        speech, silence = tone(440, 0.01, 24_000), np.zeros(240, dtype=np.int16)
        due = time.monotonic()
        while True:
            due += 0.01
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            now = time.monotonic()
            sounds = any(
                0 <= now - reply - start < SPOKEN_S
                for reply in self._replies
                for start in self._starts
            )
            data = memoryview(speech if sounds else silence)
            yield SimpleNamespace(frame=SimpleNamespace(data=data))

    async def aclose(self) -> None:
        pass
