"""The minutes: what has been said, and how much of it each agent knows.

Your words for the agent reach it as a message. What the voice has answered itself does not, and the
subagents that the agent has sent off get no messages at all. They learn what they have missed with
their next step, or their next action is turned back for it.

A model decides on all the calls of one message at once. When the first of them brings news, the
others are older than the news, and those that act are turned back too.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from .line import Said

LINES_TOLD = 40
"""The most that an agent is told at once. Beside a television that is on, there is more."""


class Entry(NamedTuple):
    """Something that you have said."""

    said: Said
    answer: str | None = None
    """The voice's, if it has kept your words to itself. The agent has got the others as a message."""


class Minutes:
    """An agent goes by the id that Claude Code's hooks give it. The one that you talk with is ``""``.
    ``note`` tells what that one has to know about words of yours when it reads them."""

    def __init__(self, note: Callable[[Said], str] = lambda said: "") -> None:
        self._note = note
        self._entries: list[Entry] = []
        self._known: dict[str, int] = {}
        """How many of them each agent knows."""
        self._message: dict[str, str] = {}
        """The model's message that each call is in."""
        self._told_in: dict[str, str] = {}
        """The message in which an agent was when it was last told something."""
        self.until = 0.0
        """When you had said the last word of it all."""

    def words(self, said: Said) -> None:
        """You have told the agent this."""
        self._keep(Entry(said))

    def aside(self, said: Said, answer: str) -> None:
        """You have said this to the voice alone, as far as it takes it."""
        self._keep(Entry(said, answer))

    def _keep(self, entry: Entry) -> None:
        self._entries.append(entry)
        self.until = max(self.until, entry.said.at)

    def decided(self, calls: list[str], message: str) -> None:
        """A model has decided on these calls in one message."""
        self._message.update(dict.fromkeys(calls, message))

    def news(self, agent: str = "", call: str = "") -> str:
        """What ``agent`` does not know yet. It is told now, at its call ``call``."""
        missed = self._entries[self._known.get(agent, 0) :]
        self._known[agent] = len(self._entries)
        news = [self._line(entry, agent) for entry in missed if agent or entry.answer is not None]
        if news:
            self.told(agent, call)
        if len(news) > LINES_TOLD:
            news = ["(What was said before this is left out.)", *news[-LINES_TOLD:]]
        return "\n".join(news)

    def _line(self, entry: Entry, agent: str) -> str:
        said, answer = entry
        lines = [f"User: {said.text}"]
        if answer is not None:
            if note := "" if agent else self._note(said):
                lines.append(f"({note})")
            lines.append(f"Voice assistant: {answer or '(silent)'}")
        return "\n".join(lines)

    def told(self, agent: str, call: str) -> None:
        """``agent`` is told something at this call."""
        self._told_in[agent] = self._message.get(call, "")

    def older(self, agent: str, call: str) -> bool:
        """``agent`` has decided on ``call`` before it could read what it was told last."""
        message = self._message.get(call, "")
        return message != "" and message == self._told_in.get(agent)
