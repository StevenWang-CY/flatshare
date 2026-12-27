"""A call's lifecycle events and turn lines, from LiveKit's signals to the gateway and the log."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import pytest
from livekit.agents import AgentHandoff, CloseEvent, CloseReason, ConversationItemAddedEvent
from livekit.agents.voice import io

from flatshare_voice import events
from flatshare_voice.playout import Playout

from .fakes import (
    CALL,
    REPLY,
    REPO,
    SESSION,
    USER,
    FakeJob,
    FakeSession,
    Gateway,
    eventually,
    gateway,
)

SCHEMA = json.loads(
    (REPO / "crates/flatshare-proto/schema/lifecycle_event.schema.json").read_text()
)
VARIANTS = {variant["properties"]["type"]["const"]: variant for variant in SCHEMA["oneOf"]}
"""The protocol's events by their type."""


class Kept:
    """A sender that keeps the events."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def emit(self, event_type: str, **fields: int) -> None:
        self.events.append({"type": event_type, **fields})


def followed() -> tuple[FakeSession, list[dict[str, Any]]]:
    """A session whose call is followed, and the events that come of it."""
    session, kept = FakeSession(), Kept()
    events.Lifecycle(SESSION, kept, turn_events=True).attach(session)
    return session, kept.events


def turns(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == "flatshare_voice.turns"]


def test_livekits_signals_become_the_protocols_events() -> None:
    session, sent = followed()

    async def scenario() -> None:
        session.user("speaking")
        session.user("listening")  # the end of speech is no event
        session.message("user", USER)
        await session.speak(2.0414, interrupted=True)
        session.message("assistant", REPLY, interrupted=True)
        session.user("away")
        session.message("user", USER)
        await session.speak(3.2)
        handoff = ConversationItemAddedEvent(item=AgentHandoff(new_agent_id="agent"))
        session.emit("conversation_item_added", handoff)
        session.emit("close", CloseEvent(reason=CloseReason.PARTICIPANT_DISCONNECTED))

    asyncio.run(scenario())
    assert sent == [
        {"type": "user_speech_started"},
        {"type": "user_turn_ended"},
        {"type": "playback_started"},
        {"type": "interrupted", "played_ms": 2041},
        {"type": "user_turn_ended"},
        {"type": "playback_started"},
        {"type": "playback_ended", "played_ms": 3200},
        {"type": "session_closed"},
    ]
    for event in sent:
        assert set(VARIANTS[event["type"]]["required"]) == set(event)


def test_a_turns_line_has_its_stages_and_how_the_reply_played(caplog) -> None:
    caplog.set_level(logging.INFO, logger="flatshare_voice.turns")
    session, _ = followed()
    assert isinstance(session.output.audio, Playout)

    async def scenario() -> None:
        session.message("user", USER)
        await session.speak(0.1)
        session.message("assistant", REPLY, interrupted=True)
        await session.speak(0.1)  # audio of no reply, which the next one does not claim
        session.message("user", USER)
        session.message("assistant", REPLY)
        session.message("assistant", {"llm_node_ttft": 0.05})  # a reply that answers nothing

    asyncio.run(scenario())
    first, second, third = turns(caplog)
    assert first.getMessage() == "turn"
    assert (first.session_id, first.turn, first.interrupted) == (SESSION, 0, True)
    assert {stage: getattr(first, stage) for stage in events.STAGES} == {
        "transcript_ms": 212.3,
        "end_of_turn_ms": 600.0,
        "llm_ttft_ms": 61.0,
        "llm_first_sentence_ms": 301.5,
        "turn_to_first_sentence_ms": 321.8,  # 1100 - 600 - 176.2 - 2
        "tts_first_audio_ms": 176.2,
        "e2e_ms": 1100.0,
    }
    assert (first.audio_ms, first.played_ms, first.stalls_ms) == (100.0, 100.0, [])
    assert (second.turn, second.e2e_ms, hasattr(second, "audio_ms")) == (1, 1100.0, False)
    assert [stage for stage in events.STAGES if hasattr(third, stage)] == ["llm_ttft_ms"]


def test_an_error_in_a_hook_stays_out_of_livekit(caplog) -> None:
    session, sent = followed()
    # LiveKit would raise it in the audio output, whose playback this event ends.
    broken = io.PlaybackFinishedEvent(playback_position=None, interrupted=False)
    session.output.audio.emit("playback_finished", broken)
    assert "a lifecycle hook failed" in caplog.text
    asyncio.run(session.speak(1.0))
    assert [event["type"] for event in sent] == ["playback_started", "playback_ended"]


@pytest.mark.parametrize(
    ("to_gateway", "turn_events", "sent"),
    [(True, True, CALL), (True, False, CALL[-1:]), (False, True, ())],
)
def test_the_end_of_a_call_sends_its_last_events_and_logs_the_counts(
    sockets: Path, caplog, to_gateway: bool, turn_events: bool, sent: tuple[str, ...]
) -> None:
    caplog.set_level(logging.INFO, logger="flatshare_voice")

    async def scenario() -> Gateway:
        async with gateway(sockets) as fake:
            session, job = FakeSession(), FakeJob()
            uds = fake.path if to_gateway else None
            events.observe(job, session, SESSION, uds=uds, turn_events=turn_events)
            await session.hold_a_call()
            await job.end()
            return fake

    assert asyncio.run(scenario()).events() == list(sent)
    assert len(turns(caplog)) == 1
    [ended] = [record for record in caplog.records if record.getMessage() == "session ended"]
    assert (ended.name, ended.session_id, ended.turns) == ("flatshare_voice.events", SESSION, 1)
    if to_gateway:
        counts = (ended.events_sent, ended.events_dropped, ended.events_failed)
        assert counts == (len(sent), 0, 0)
    else:
        assert not hasattr(ended, "events_sent")


# The delivery


def test_events_go_out_in_order_and_those_that_waited_together(sockets: Path) -> None:
    async def scenario() -> tuple[Gateway, events.EventSender]:
        async with gateway(sockets) as fake:
            fake.open.clear()
            sender = events.EventSender(SESSION, fake.path)
            sender.emit("user_speech_started")
            await eventually(lambda: fake.batches)
            sender.emit("user_turn_ended")
            sender.emit("playback_started")
            sender.emit("playback_ended", played_ms=1840)
            fake.open.set()
            await sender.aclose()
            return fake, sender

    began = time.time() * 1000
    fake, sender = asyncio.run(scenario())
    first, waited = fake.batches
    assert [event["type"] for event in first] == ["user_speech_started"]
    assert [event["type"] for event in waited] == [
        "user_turn_ended",
        "playback_started",
        "playback_ended",
    ]
    assert waited[-1]["played_ms"] == 1840
    nonce = first[0]["event_id"].split("-")[2]
    assert re.fullmatch(r"[0-9a-f]{8}", nonce)
    sources = [source["const"] for source in SCHEMA["$defs"]["EventSource"]["oneOf"]]
    for number, event in enumerate(first + waited, 1):
        assert event["event_id"] == f"{SESSION}-{nonce}-{number}"
        assert event["session_id"] == SESSION and event["source"] in sources
        assert began - 1 <= event["at_ms"] <= time.time() * 1000
        assert set(SCHEMA["required"]) <= set(event)
    assert (sender.sent, sender.dropped, sender.failed) == (4, 0, 0)


def test_a_worker_that_joins_a_room_again_repeats_no_event_id(sockets: Path) -> None:
    async def scenario() -> list[str]:
        async with gateway(sockets) as fake:
            for _ in range(2):
                sender = events.EventSender(SESSION, fake.path)
                sender.emit("user_speech_started")
                await sender.aclose()
            return [event["event_id"] for batch in fake.batches for event in batch]

    first, second = asyncio.run(scenario())
    assert first != second  # the gateway would drop a repeated one


def test_events_that_the_gateway_does_not_take_are_lost_and_an_outage_is_logged_once(
    sockets: Path, caplog, monkeypatch
) -> None:
    caplog.set_level(logging.INFO, logger="flatshare_voice.events")
    monkeypatch.setattr(events, "POST_TIMEOUT_S", 0.2)

    async def scenario() -> events.EventSender:
        async with gateway(sockets) as fake:
            sender = events.EventSender(SESSION, fake.path)
            fake.open.clear()
            sender.emit("user_speech_started")  # no answer in time
            await eventually(lambda: sender.failed == 1)
            fake.open.set()
            fake.events_status = 400
            sender.emit("user_turn_ended")
            await eventually(lambda: sender.failed == 2)
            fake.events_status = 202
            sender.emit("playback_started")
            await sender.aclose()
            assert fake.events() == ["user_speech_started", "user_turn_ended", "playback_started"]
            return sender

    sender = asyncio.run(scenario())
    assert (sender.sent, sender.dropped, sender.failed) == (1, 0, 2)
    began, ended = (record.getMessage() for record in caplog.records)
    assert began.startswith("lifecycle events do not reach the control plane: ReadTimeout")
    assert ended == "lifecycle events reach the control plane again"


def test_a_full_queue_drops_its_oldest_events(sockets: Path, monkeypatch) -> None:
    monkeypatch.setattr(events, "QUEUE_LIMIT", 3)

    async def scenario() -> tuple[Gateway, events.EventSender]:
        async with gateway(sockets) as fake:
            fake.open.clear()
            sender = events.EventSender(SESSION, fake.path)
            sender.emit("user_speech_started")
            await eventually(lambda: fake.batches)
            for _ in range(5):  # two more than it holds
                sender.emit("playback_started")
            fake.open.set()
            await sender.aclose()
            return fake, sender

    fake, sender = asyncio.run(scenario())
    assert [event["event_id"].rsplit("-")[-1] for event in fake.batches[1]] == ["4", "5", "6"]
    assert (sender.sent, sender.dropped, sender.failed) == (4, 2, 0)


@pytest.mark.parametrize("listening", [False, True])
def test_a_gateway_that_takes_nothing_does_not_hold_the_end_of_a_call(
    sockets: Path, monkeypatch, listening: bool
) -> None:
    monkeypatch.setattr(events, "CLOSE_TIMEOUT_S", 0.2)

    async def scenario() -> events.EventSender:
        async with gateway(sockets) as fake:
            fake.open.clear()
            sender = events.EventSender(SESSION, fake.path if listening else f"{fake.path}.none")
            for _ in range(3):
                sender.emit("user_speech_started")
                await asyncio.sleep(0.01)
            closing = time.monotonic()
            await sender.aclose()
            assert time.monotonic() - closing < 0.5
            return sender

    sender = asyncio.run(scenario())
    # The first was being sent, and the others were still in the queue.
    counts = (0, 2, 1) if listening else (0, 0, 3)
    assert (sender.sent, sender.dropped, sender.failed) == counts
