"""What each request says of its session and its class, by the names of the Rust crate ``flatshare-proto``
(``headers.rs`` and ``class.rs``; a test holds the two equal)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Final

SESSION_HEADER: Final = "X-Session-ID"
"""The session: an agent and all of its subagents share one value."""
CLASS_HEADER: Final = "X-Flatshare-Class"
DEFAULT_MODEL: Final = "Qwen/Qwen3-4B-Instruct-2507-FP8"
"""The model of the reference engine: the probes' default, and that of ``configs/agentic_replay.yaml``."""


class SloClass(StrEnum):
    REALTIME = "realtime"
    INTERACTIVE = "interactive"
    BACKGROUND = "background"


ENGINE_PRIORITY: Final[Mapping[SloClass, int]] = {
    SloClass.REALTIME: 0,
    SloClass.INTERACTIVE: 1,
    SloClass.BACKGROUND: 2,
}
"""vLLM's ``priority`` of each class. vLLM schedules lower values first, and only under ``--scheduling-policy
priority``."""


def agent_headers(session_id: str) -> dict[str, str]:
    """The headers of an agent's request."""
    return {SESSION_HEADER: session_id, CLASS_HEADER: SloClass.BACKGROUND.value}


def agent_body(session_id: str) -> dict[str, Any]:
    """The body fields of an agent's request."""
    return {"prompt_cache_key": session_id, "priority": ENGINE_PRIORITY[SloClass.BACKGROUND]}
