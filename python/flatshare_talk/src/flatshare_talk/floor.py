"""The floor: whether the agent may act now.

You say "don't touch the database yet" while the agent works, and its next command could run before
your words reach it. The floor checks a call before it starts, and again after a click:

- **While you speak**, and until your words have been handed on, a call that acts waits. One that
  only reads goes on.
- **Once words are on their way**, a call that acts is turned back, once. The agent decided on it
  without them, so it reads them first and then decides again.
- **Words that the voice kept to itself** turn a call back as well, and the agent is told what they
  were (:mod:`.minutes`): the voice may be wrong about whom they were for.

A command already running can continue. A mere "stop" asks the agent to interrupt it
(:meth:`flatshare_talk.agent.Agent.stop`).

The wait has an end. A room that never falls silent holds the agent for ``longest_s`` and no more.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

LONGEST_S = 20.0
"""The longest a call waits."""


class Verdict(Enum):
    GO = "go"
    BACK = "back"
    """Not now: words of yours that the agent has not read are on their way to it."""


@dataclass
class Wait:
    """Time one call has spent waiting for speech, excluding time it waits for a click."""

    seconds: float = 0.0


class Floor:
    def __init__(
        self, *, longest_s: float = LONGEST_S, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.longest_s, self._clock = longest_s, clock
        self.yours = False
        """You speak, or what you said has not been handed on yet."""
        self._unread: dict[int, float] = {}
        """The words that the agent has yet to read, and until when an action is turned back for them."""
        self._last_sent: int | None = None
        self._changed = asyncio.Event()

    @property
    def unread(self) -> bool:
        return any(map(self.awaits, self._unread))

    def awaits(self, words: int) -> bool:
        """The agent may still read them. A hook of yours can drop a message, and nobody says so."""
        return self._clock() < self._unread.get(words, 0.0)

    def speaks(self) -> None:
        """You begin to speak."""
        self.yours = True

    def settles(self) -> None:
        """All that you have said is where it belongs."""
        self.yours = False
        self._changed.set()

    def sends(self, words: int) -> None:
        """Your words go to the agent. The floor no longer waits: it turns back."""
        self._last_sent = words
        self._unread[words] = self._clock() + self.longest_s
        self._changed.set()

    def reads(self, words: int) -> None:
        """The agent has them."""
        self._unread.pop(words, None)

    async def enter(
        self,
        on_wait: Callable[[], None] | None = None,
        *,
        reads: bool = True,
        wait: Wait | None = None,
    ) -> Verdict:
        """A call that acts asks to start. ``on_wait`` is called if it has to wait. Who does not get
        your messages, as a subagent does not, waits until you have said everything (``reads``)."""
        began = self._clock()
        limit = began + self.longest_s - (wait.seconds if wait else 0.0)
        before = self._last_sent

        def reconsider() -> bool:
            # A receipt can beat the wake-up. This call still predates the message.
            return reads and (before != self._last_sent or self.unread)

        while self.yours and not reconsider() and self._clock() < limit:
            if on_wait is not None:
                on_wait()
                on_wait = None
            self._changed.clear()
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(limit - self._clock()):
                    await self._changed.wait()
        if wait:
            wait.seconds += self._clock() - began
        return Verdict.BACK if reconsider() else Verdict.GO
