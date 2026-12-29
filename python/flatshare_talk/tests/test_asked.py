"""What the agent asks you, and when that is over."""

from __future__ import annotations

import pytest

from flatshare_talk.asked import KNOWN_S, OLDER, UNHEARD, Asked
from flatshare_talk.journal import Journal
from flatshare_talk.line import Said

PUSH, DOCS = "Shall I push it?", "Shall I update the docs too?"


class Scene:
    def __init__(self) -> None:
        self.now = 100.0
        self.heard = True
        """You had heard its question whenever you say something."""
        self.journal = Journal(clock=lambda: self.now)
        self.asked = Asked(self.journal, lambda said: self.heard)

    def writes(self, text: str) -> None:
        self.now += 10
        self.asked.writes(text)

    def asks(self, text: str) -> str:
        """It writes that, and you are to hear it."""
        self.writes(text)
        return self.asked.asks()

    def says(self, *, after: float, text: str = "Go on.") -> Said:
        """You begin to say something, so long after that."""
        self.now += after
        now = self.journal.now()
        return Said(1, text, now, now)

    @property
    def settled(self) -> int:
        return len(self.journal.events)


def test_a_question_is_open_until_the_agent_gets_words_of_yours() -> None:
    s = Scene()
    assert s.asks(f"All pass. {PUSH}") == s.asked.open == PUSH
    assert s.asks("The server has stopped.") == s.asked.ends("The linter is quiet.") == ""
    assert s.asked.open == PUSH and not s.settled, "whatever it reports"
    s.asked.hears()
    assert s.asked.open == "" and s.settled == 1
    s.asked.hears()
    assert s.settled == 1, "it is over once"
    assert s.asks(PUSH) == s.asked.open == PUSH, "it may ask again"


def test_the_next_question_takes_its_place() -> None:
    s = Scene()
    s.asks(PUSH)
    assert s.asks(PUSH) == PUSH and not s.settled, "that is the same one"
    assert s.asks(DOCS) == s.asked.open == DOCS and s.settled == 1


def test_what_it_has_got_an_answer_to_is_not_open_when_its_turn_ends() -> None:
    s = Scene()
    s.writes(PUSH)
    s.asked.hears()  # you have read it on the page, while a hook of yours still runs
    assert s.asked.ends(PUSH) == s.asked.open == ""
    assert s.asks(PUSH) == PUSH


@pytest.mark.parametrize("after", [-3.0, 0.0, KNOWN_S])
@pytest.mark.parametrize("report", [PUSH, "All pass."])
def test_nobody_answers_what_they_cannot_know_yet(after: float, report: str) -> None:
    s = Scene()
    assert s.asked.note(s.says(after=0)) == "", "it has said nothing"
    s.writes(report)
    s.now += 1  # a hook of yours
    s.asked.ends(report)
    said = s.says(after=after - 1)
    assert s.asked.note(said) == s.asked.note(said, typed=True) == OLDER
    s.asked.hears()
    assert s.asked.open == "", "it asks again"
    assert s.asked.note(said) == OLDER, "and so for what comes next"


def test_it_learns_for_how_long_you_could_have_read_what_you_have_not_heard() -> None:
    s = Scene()
    s.asks(PUSH)
    said = s.says(after=7)
    assert s.asked.note(said) == ""
    s.heard = False
    assert s.asked.note(said) == UNHEARD.format(s=7) and s.asked.note(said, typed=True) == ""
    s.asked.hears()
    assert s.asked.note(s.says(after=9)) == "", "that one is over"
    s.asked.ends("All pass.")
    assert s.asked.note(s.says(after=9)) == "", "it has asked nothing"


def test_that_it_has_nothing_to_add_is_no_message() -> None:
    s = Scene()
    s.asked.ends("All pass.")
    said = s.says(after=7)
    s.asked.ends("")
    assert s.asked.note(said) == ""


def test_you_know_a_question_from_the_first_time() -> None:
    s = Scene()
    s.asks(PUSH)
    said = s.says(after=7)
    for report in (f"The server has stopped. {PUSH}", "The linter is quiet."):
        s.writes(report)
        assert s.asked.note(said) == s.asked.note(s.says(after=4)) == ""
        s.asked.ends(report)
        assert s.asked.note(said) == s.asked.note(s.says(after=4)) == ""


def test_an_answer_is_what_you_say_when_you_know_the_question() -> None:
    s = Scene()
    before = s.says(after=9)
    assert not s.asked.answers(before), "it has asked nothing"
    s.asks(PUSH)
    assert not s.asked.answers(before)
    assert not s.asked.answers(s.says(after=0)), "you have not seen it yet"
    assert not s.asked.answers(s.says(after=9, text="Which branch is it on?"))
    assert s.asked.answers(s.says(after=0))
    s.heard = False
    assert not s.asked.answers(s.says(after=0)), "nor heard it"


def test_its_turn_may_end_with_what_it_has_just_written() -> None:
    s = Scene()
    s.writes("Why is it empty? Let me look at the caller.")
    assert s.asked.note(s.says(after=4)) == "", "it asks itself"
    s.writes("Why is it empty?")
    s.asked.works()
    assert s.asked.note(s.says(after=4)) == "", "as it does here"
    s.writes(f"All pass. {PUSH}")
    said = s.says(after=4)  # a hook of yours still runs, and the voice knows of nothing
    assert s.asked.note(said) == UNHEARD.format(s=4)
    assert s.asked.note(said._replace(since=said.since - 4)) == OLDER
    assert s.asked.note(said, typed=True) == ""
    s.asked.hears()
    assert s.asked.note(s.says(after=9)) == "", "it has learned that once"
