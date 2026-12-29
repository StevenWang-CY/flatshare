"""The minutes: what has been said, and how much of it each agent knows.

Your words for the agent reach it as a message. With a local model this includes what the voice has
answered itself. A hosted agent can miss those words, and subagents get no messages at all. They
learn what they have missed with their next step, or their next action is turned back for it.

A model decides on all the calls of one message at once. A new instruction can reach it directly
or with a tool result. Either way the remaining actions of the old message must be decided again.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

from .line import Said

LINES_TOLD = 40
"""The most that an agent is told at once. Beside a television that is on, there is more."""

type Decision = str | tuple[str, ...]
"""The model's message id, or the calls seen together when the SDK omits that id."""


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
        self._message: dict[str, Decision] = {}
        """The model's message that each call is in."""
        self._recent: set[Decision] = set()
        """Model messages seen since your last direct message."""
        self._older: defaultdict[Decision, set[str]] = defaultdict(set)
        """For each decision, the agents told something since it was made."""
        self.until = 0.0
        """When you had said the last word of it all."""

    def words(self, said: Said) -> None:
        """You have told the agent this."""
        self._keep(Entry(said))
        # A waiting hook can be withdrawn before it wakes. The decision still predates your words.
        for message in self._recent:
            self._older[message].add("")
        self._recent.clear()

    def aside(self, said: Said, answer: str) -> None:
        """You have said this to the voice alone, as far as it takes it."""
        self._keep(Entry(said, answer))

    def _keep(self, entry: Entry) -> None:
        self._entries.append(entry)
        self.until = max(self.until, entry.said.at)

    def decided(self, calls: list[str], message: str | None) -> None:
        """A model has decided on these calls in one message."""
        # A partial message may have already identified a call that now arrives on its own.
        if not message and len(calls) == 1 and calls[0] in self._message:
            return
        if decision := message or tuple(calls):
            for call in calls:
                # A hook can arrive first. What an agent learned then dates the whole message.
                if previous := self._message.get(call):
                    self._older[decision].update(self._older[previous])
                self._message[call] = decision
            self._recent.add(decision)

    def begins(self, call: str) -> None:
        """The stream or the hook may be the first we hear of a call."""
        if call not in self._message:
            self.decided([call], None)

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
        if message := self._message.get(call):
            self._older[message].add(agent)

    def older(self, agent: str, call: str) -> bool:
        """``agent`` has decided on ``call`` before it could read what it was told last."""
        message = self._message.get(call)
        return message is not None and agent in self._older.get(message, ())
