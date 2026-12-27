"""A turn announced to the engine when the caller stops speaking."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from flatshare_voice import hints, plugins

from .fakes import SESSION, FakeSession, Gateway, gateway

SPOKE = [("listening", "speaking"), ("speaking", "listening")]
"""The caller's states, before and after, as they speak once."""


def announce(sockets: Path, states: list[tuple[str, str]], error: str | None = None) -> Gateway:
    """What the gateway hears of a call whose caller goes through ``states``."""

    async def scenario() -> Gateway:
        async with gateway(sockets) as fake:
            fake.chat_error = error
            session, client = FakeSession(), plugins.openai_client(plugins.over(fake.path))
            pending = hints.attach(session, client, model="m", session_id=SESSION)
            for was, now in states:
                session.user(now, was=was)
            await asyncio.gather(*pending)
            await client.close()
            return fake

    return asyncio.run(scenario())


def test_the_end_of_speech_sends_the_conversation_so_far_for_one_token(sockets: Path) -> None:
    fake = announce(sockets, SPOKE)
    assert fake.chats == [
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "You are Ava."},
                {"role": "user", "content": "A table for four."},
                {"role": "assistant", "content": "For what time?"},
            ],
            "max_tokens": 1,
        }
    ]
    assert fake.headers[0]["x-session-id"] == SESSION
    assert fake.headers[0]["x-flatshare-class"] == "realtime"


@pytest.mark.parametrize(
    "states", [[("listening", "speaking")], [("away", "listening"), ("listening", "away")]]
)
def test_nothing_else_announces_a_turn(sockets: Path, states: list[tuple[str, str]]) -> None:
    assert announce(sockets, states).chats == []


def test_an_announcement_that_fails_is_only_lost(sockets: Path) -> None:
    fake = announce(sockets, SPOKE * 2, error="upstream_unavailable")
    assert len(fake.chats) == 2  # it is not tried again, and the next turn is announced
