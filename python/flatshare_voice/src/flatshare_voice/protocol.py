"""Names the worker shares with the gateway and with its callers."""

from __future__ import annotations

import re

AGENT_NAME = "flatshare-voice"
"""The LiveKit agent that the worker registers, and that a caller's join token asks for."""

BASE_URL = "http://flatshare.invalid/v1"
"""Where every request goes. The connection is a Unix socket, so the host name is never looked up."""

SESSION_ID_HEADER = "X-Session-ID"
"""The conversation a request belongs to. The gateway routes and accounts by it."""

CLASS_HEADER = "X-Flatshare-Class"
REALTIME_CLASS = "realtime"
"""The class of a call's requests, which the engine serves before the agents'."""

_SESSION_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")
"""The gateway's rule for a session id (crates/flatshare-proto/src/session.rs)."""


def room_session_id(room_sid: str) -> str:
    """The session id of the call in a LiveKit room. Every room has its own SID, so two calls in
    rooms of the same name never share a session."""
    if not room_sid:
        raise ValueError("room_sid is empty")
    return f"voice-{room_sid}"


def realtime_headers(session_id: str) -> dict[str, str]:
    """The headers of a call's requests, as a new dict: LiveKit's LLM plugin adds its own to it."""
    if not _SESSION_ID.fullmatch(session_id):
        raise ValueError(f"invalid session id: {session_id!r}")
    return {SESSION_ID_HEADER: session_id, CLASS_HEADER: REALTIME_CLASS}
