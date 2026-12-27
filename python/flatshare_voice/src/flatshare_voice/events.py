"""What the worker tells the gateway about a call, and the line it logs of each turn.

:class:`Lifecycle` follows the call's LiveKit session. It turns what happens into the lifecycle
events of docs/PROTOCOL.md, which :class:`EventSender` posts to the gateway, and logs each reply
with the time every stage of it took (the logger ``flatshare_voice.turns``).

Bench mode sends every event, for the policies that the evaluation compares. Serve mode sends
``session_closed`` alone, the one a serving gateway acts on.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx2 as httpx
from livekit.agents import (
    AgentSession,
    CloseEvent,
    ConversationItemAddedEvent,
    JobContext,
    UserStateChangedEvent,
    llm,
)
from livekit.agents.voice import io

from .playout import Playout, ms
from .protocol import BASE_URL

EVENTS_URL = f"{BASE_URL}/events"
SOURCE = "voice-worker"
"""Who sends the events, in the protocol's terms."""

QUEUE_LIMIT = 64
"""The events that may wait to be sent, about ten turns of them."""
POST_TIMEOUT_S = 1.0
"""The gateway answers in a millisecond. An event that is later than this would mislead."""
CLOSE_TIMEOUT_S = 2.0
"""How long the end of a call waits for its last events."""

STAGES = (
    "transcript_ms",
    "end_of_turn_ms",
    "llm_ttft_ms",
    "llm_first_sentence_ms",
    "turn_to_first_sentence_ms",
    "tts_first_audio_ms",
    "e2e_ms",
)
"""The stages in a turn's line, in the order of a turn. The package's README says where each begins
and ends, and flatshare-bench reads them."""

logger = logging.getLogger(__name__)
turn_logger = logging.getLogger("flatshare_voice.turns")


class EventSender:
    """Posts a call's events to the gateway from a task of its own, so that the call never waits.

    A full queue drops its oldest event, and a batch that the gateway does not take in time is lost.
    Neither is sent again, since a late event would mislead. Both are counted.
    """

    def __init__(self, session_id: str, uds: str) -> None:
        self.session_id = session_id
        self.sent = 0
        self.dropped = 0
        """Events never sent: pushed out of a full queue, or left in it at the end."""
        self.failed = 0
        """Events sent and not taken."""
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(QUEUE_LIMIT)
        self._batch: list[dict[str, Any]] = []
        """What is being posted."""
        self._count = 0
        # The gateway ignores an event id it has seen. A worker that joins the same room again must
        # not repeat the ids of the first time.
        self._nonce = uuid.uuid4().hex[:8]
        self._failing = False
        transport = httpx.AsyncHTTPTransport(uds=uds)
        self._client = httpx.AsyncClient(transport=transport, timeout=POST_TIMEOUT_S)
        self._task = asyncio.create_task(self._run(), name="lifecycle-events")

    def emit(self, event_type: str, **fields: int) -> None:
        """Queue one event, dated now."""
        self._count += 1
        if self._queue.full():
            self._queue.get_nowait()
            self._queue.task_done()
            self.dropped += 1
        event = {
            "event_id": f"{self.session_id}-{self._nonce}-{self._count}",
            "session_id": self.session_id,
            "at_ms": time.time_ns() // 1_000_000,
            "source": SOURCE,
            "type": event_type,
        }
        self._queue.put_nowait(event | fields)

    async def aclose(self) -> None:
        """Send what is queued, for CLOSE_TIMEOUT_S at most, and stop."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._queue.join(), CLOSE_TIMEOUT_S)
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self.failed += len(self._batch)
        self.dropped += self._queue.qsize()
        await self._client.aclose()

    async def _run(self) -> None:
        while True:
            self._batch = [await self._queue.get()]
            while not self._queue.empty():  # what was queued during a post goes in the next
                self._batch.append(self._queue.get_nowait())
            await self._post(self._batch)
            for _ in self._batch:
                self._queue.task_done()
            self._batch = []

    async def _post(self, batch: list[dict[str, Any]]) -> None:
        error = None
        try:
            response = await self._client.post(EVENTS_URL, json=batch)
            if response.status_code != 202:
                error = f"HTTP {response.status_code}: {response.text[:200]}"
        except httpx.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"
        # An outage logs one line as it begins and one as it ends. Its events are only counted.
        if error is None:
            self.sent += len(batch)
            if self._failing:
                logger.info("lifecycle events reach the control plane again")
        else:
            self.failed += len(batch)
            if not self._failing:
                logger.warning(
                    "lifecycle events do not reach the control plane: %s",
                    error,
                    extra={"session_id": self.session_id},
                )
        self._failing = error is not None


class Lifecycle:
    """A call's events and the lines of its turns. Without a ``sender`` there are only the lines, and
    without ``turn_events`` the only event is ``session_closed``."""

    def __init__(self, session_id: str, sender: EventSender | None, turn_events: bool) -> None:
        self.session_id = session_id
        self.turns = 0
        self._sender = sender
        self._turn_events = turn_events
        self._user: llm.MetricsReport = {}
        """LiveKit's times of the caller's last message, until the reply to it is logged."""
        self._playout: Playout | None = None

    def attach(self, session: AgentSession) -> None:
        """Follow a session that has started, which is when it has its audio output."""
        session.on("user_state_changed", _safely(self._user_state_changed))
        session.on("conversation_item_added", _safely(self._item_added))
        session.on("close", _safely(self._closed))
        if session.output.audio is not None:
            self._playout = session.output.audio = Playout(session.output.audio)
            self._playout.on("playback_started", _safely(self._playback_started))
            self._playout.on("playback_finished", _safely(self._playback_finished))

    async def aclose(self) -> None:
        """Send the last events, and log the call's end."""
        counts = {}
        if (sender := self._sender) is not None:
            await sender.aclose()
            counts = {
                "events_sent": sender.sent,
                "events_dropped": sender.dropped,
                "events_failed": sender.failed,
            }
        context = {"session_id": self.session_id, "turns": self.turns, **counts}
        logger.info("session ended", extra=context)

    def _emit(self, event_type: str, **fields: int) -> None:
        if self._sender is not None and (self._turn_events or event_type == "session_closed"):
            self._sender.emit(event_type, **fields)

    def _user_state_changed(self, event: UserStateChangedEvent) -> None:
        if event.new_state == "speaking":
            self._emit("user_speech_started")

    def _item_added(self, event: ConversationItemAddedEvent) -> None:
        """LiveKit adds the caller's message as the turn ends, and the reply once it has played."""
        message = event.item
        if not isinstance(message, llm.ChatMessage):
            return
        if message.role == "user":
            self._emit("user_turn_ended")
            self._user = message.metrics
            if self._playout is not None:
                self._playout.take()  # audio of no reply, which the next one must not claim
        elif message.role == "assistant":
            self._log_turn(message)

    def _playback_started(self, _: io.PlaybackStartedEvent) -> None:
        self._emit("playback_started")

    def _playback_finished(self, event: io.PlaybackFinishedEvent) -> None:
        kind = "interrupted" if event.interrupted else "playback_ended"
        self._emit(kind, played_ms=round(event.playback_position * 1000))

    def _closed(self, _: CloseEvent) -> None:
        self._emit("session_closed")

    def _log_turn(self, reply: llm.ChatMessage) -> None:
        """Log a reply: its stages, as LiveKit timed them, and how it played. A stage that LiveKit
        did not time is left out."""
        user, metrics = self._user, reply.metrics
        self._user = {}
        stages = {
            "transcript_ms": user.get("transcription_delay"),
            "end_of_turn_ms": user.get("end_of_turn_delay"),
            "llm_ttft_ms": metrics.get("llm_node_ttft"),
            "llm_first_sentence_ms": metrics.get("llm_node_ttfs"),
            "turn_to_first_sentence_ms": None,
            "tts_first_audio_ms": metrics.get("tts_node_ttfb"),
            "e2e_ms": metrics.get("e2e_latency"),
        }
        # LiveKit does not time the first sentence from the end of the turn. It is what remains of
        # the whole: the turn's end, the sentence, its first audio, and that audio's way out follow
        # one another, since speech is synthesized only once the reply is due.
        parts = (
            stages["e2e_ms"],
            stages["end_of_turn_ms"],
            stages["tts_first_audio_ms"],
            metrics.get("playback_latency"),
        )
        if None not in parts:
            stages["turn_to_first_sentence_ms"] = parts[0] - sum(parts[1:])
        turn_logger.info(
            "turn",
            extra={
                "session_id": self.session_id,
                "turn": self.turns,
                "interrupted": reply.interrupted,
                **{stage: ms(seconds) for stage, seconds in stages.items() if seconds is not None},
                **(self._playout.take() if self._playout is not None else {}),
            },
        )
        self.turns += 1


def observe(
    ctx: JobContext,
    session: AgentSession,
    session_id: str,
    *,
    uds: str | None,
    turn_events: bool = True,
) -> None:
    """Report a started session until the job ends. Its events go to the gateway's socket ``uds``,
    or nowhere without one."""
    sender = EventSender(session_id, uds) if uds is not None else None
    lifecycle = Lifecycle(session_id, sender, turn_events)
    lifecycle.attach(session)
    ctx.add_shutdown_callback(lifecycle.aclose)


def _safely(handler: Callable[[Any], None]) -> Callable[[Any], None]:
    """``handler`` with its errors logged. LiveKit's emitter would raise a TypeError of a handler's in
    whatever emitted the event, the audio path among them."""

    def guarded(event: Any) -> None:
        try:
            handler(event)
        except Exception:
            logger.exception("a lifecycle hook failed")

    return guarded
