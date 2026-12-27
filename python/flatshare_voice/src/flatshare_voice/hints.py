"""A turn announced to the engine before its request leaves.

LiveKit sends a turn's request when the transcript arrives. The caller stopped speaking a speech
recognition earlier, and at that moment the worker sends the conversation so far, for one token and
with the call's headers. The engine reads such a request as a turn on its way. It holds the agents'
prefill back for ``make_room.hint_hold_ms``, so the turn finds short steps, and it brings the
conversation's prefix back to the GPU. Nothing waits for the answer, and an announcement that fails
is only lost.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import openai
from livekit.agents import AgentSession, UserStateChangedEvent

from .protocol import realtime_headers

logger = logging.getLogger(__name__)

TIMEOUT_S = 2.0
"""The longest an announcement may take. By then the turn's own request has left."""


def attach(
    session: AgentSession, client: openai.AsyncClient, *, model: str, session_id: str
) -> set[asyncio.Task[None]]:
    """Announce each turn of ``session`` through ``client`` when the caller stops speaking. Returns
    the announcements under way."""
    pending: set[asyncio.Task[None]] = set()

    def state_changed(event: UserStateChangedEvent) -> None:
        if (event.old_state, event.new_state) != ("speaking", "listening"):
            return
        try:
            messages, _ = session.current_agent.chat_ctx.to_provider_format(format="openai")
        except Exception:
            logger.debug("no turn hint: the session has no agent now", exc_info=True)
            return
        task = asyncio.create_task(announce(client, model, session_id, messages))
        pending.add(task)
        task.add_done_callback(pending.discard)

    session.on("user_state_changed", state_changed)
    return pending


async def announce(
    client: openai.AsyncClient, model: str, session_id: str, messages: list[Any]
) -> None:
    try:
        await client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=1,
            extra_headers=realtime_headers(session_id),
            timeout=TIMEOUT_S,
        )
    except Exception:
        logger.debug("turn hint failed", exc_info=True)
