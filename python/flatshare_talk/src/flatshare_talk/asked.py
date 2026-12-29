"""What the agent asks you, from the moment it asks until that is over.

It asks at the end of a message that you hear: the one with which its turn ends, or its answer to a
question of yours. What it wonders about in between is for itself, as in "Why is it empty? Let me look
at the caller." Its question is over when it asks another one, when words of yours reach it as a
message, and when it acts on what the voice had kept, or takes that for a decision. What it reports
meanwhile changes nothing.

What you began to say before its last message was there, or before you had heard the question, may be
about something else. So the agent is told when it reads that, and does not take it for a yes. A message
of yours ends the question all the same, and then it asks again if it still has to know.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from .cues import ASKS, question
from .journal import Journal
from .line import Said

KNOWN_S = 1.0
"""How long a message has been there before what you begin to say can be about it."""
OLDER = (
    "They said this before they had seen your last message. It is about something else, and gives no "
    "approval for what you asked there, whatever it sounds like."
)
UNHEARD = (
    "They said this before they had heard your question, though it had been on their screen for {s} "
    "seconds. It is their approval only if it cannot mean anything else."
)
AGAIN = "If a question of yours is still open when you are done, ask it again."


class Asked:
    """``heard`` tells whether you had heard the question that is open when you began to say something."""

    def __init__(self, journal: Journal, heard: Callable[[Said], bool]) -> None:
        self._journal, self._heard = journal, heard
        self.open = ""
        """The question that waits for you, or nothing."""
        self._came = -math.inf
        """When that came, the first time if it has asked it again. If there is none, its last turn has ended
        then."""
        self._wrote = "", -math.inf
        """What you have seen last of all that the agent writes, and when."""
        self._got = self._did = False
        """Since then it has got words of yours, or has gone on with a step."""

    def writes(self, text: str) -> None:
        """The agent has written that. Its turn may end with it, once your hooks have run."""
        self._wrote, self._got, self._did = (text, self._journal.now()), False, False

    def works(self) -> None:
        """It goes on with a step, so what it has written is not the end of its turn."""
        self._did = True

    def asks(self) -> str:
        """You are to hear what it has written. Gives the question at the end of that, unless it has got
        words of yours since."""
        text, came = self._wrote
        asks = "" if self._got else question(text)
        if asks and asks != self.open:
            self.settle()
            self.open, self._came = asks, came
        return asks

    def ends(self, text: str) -> str:
        """Its turn ends with that."""
        if text != self._wrote[0]:
            self.writes(text)
        asks = self.asks()
        if text and not self.open:
            self._came = self._wrote[1]
        return asks

    def note(self, said: Said, *, typed: bool = False) -> str:
        """What the agent has to know about words of yours that it reads now, if they may not be about its
        question. ``typed``: you had the page before you."""
        came, knew = self._came, not self.open or self._heard(said)
        wrote, at = self._wrote
        new = wrote.endswith(ASKS) and question(wrote) != self.open
        if new and not (self._got or self._did):
            came, knew = at, False  # its turn may end with this one
        if said.since <= came + KNOWN_S:
            return OLDER
        return "" if typed or knew else UNHEARD.format(s=round(said.since - came))

    def hears(self) -> None:
        """The agent gets a message of yours."""
        self._got = True
        self.settle()

    def answers(self, said: Said) -> bool:
        """Whether words that the voice has kept may be your answer: you knew the question, and asked
        nothing yourself."""
        return self.open != "" and not said.text.endswith(ASKS) and not self.note(said)

    def settle(self) -> None:
        """The question is over."""
        if self.open:
            self.open = ""
            self._journal.note("agent.settle")
