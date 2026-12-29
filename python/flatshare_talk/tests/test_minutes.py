"""Who knows what of the things that were said."""

from __future__ import annotations

from flatshare_talk.line import Said
from flatshare_talk.minutes import LINES_TOLD, Minutes


def words(text: str, at: float = 0.0) -> Said:
    return Said(0, text, at, at)


def test_the_agent_learns_what_did_not_reach_it_and_a_subagent_learns_everything() -> None:
    minutes = Minutes()
    minutes.words(words("Run the tests."))
    minutes.aside(words("Don't push anything."), "Okay.")
    assert minutes.news() == "User: Don't push anything.\nVoice assistant: Okay."
    assert minutes.news() == "", "it is told once"
    assert minutes.news("sub-1").startswith("User: Run the tests.\nUser: Don't push anything.")
    minutes.aside(words("Is it slow?"), "")
    assert minutes.news("sub-1") == "User: Is it slow?\nVoice assistant: (silent)"
    assert minutes.news() == minutes.news("sub-2").split("Okay.\n")[1], "each has its own place"
    minutes.words(words("Skip the slow tests."))
    assert minutes.news() == ""


def test_the_agent_learns_what_you_knew_when_it_reads_what_the_voice_has_kept() -> None:
    came = 5.0

    def note(said: Said) -> str:
        return "" if said.since > came else f"Not known at {said.since}."

    minutes = Minutes(note)
    minutes.aside(words("Go on.", 6.0), "Okay.")
    minutes.aside(words("Is it slow?", 6.5), "")
    minutes.words(words("Yes.", 6.0))  # that one has a note of its own
    came = 7.0  # the agent asks something before it reads that
    told = minutes.news()
    assert told.splitlines() == [
        "User: Go on.",
        "(Not known at 6.0.)",
        "Voice assistant: Okay.",
        "User: Is it slow?",
        "(Not known at 6.5.)",
        "Voice assistant: (silent)",
    ]
    assert "Not known" not in minutes.news("sub-1"), "it has asked nothing"
    minutes.aside(words("Good.", 8.0), "Yes.")
    assert minutes.news() == "User: Good.\nVoice assistant: Yes."


def test_the_calls_of_a_message_are_older_than_what_one_of_them_brought() -> None:
    minutes = Minutes()
    minutes.decided(["a", "b"], "m1")
    minutes.decided(["c"], "m2")
    assert not minutes.older("", "a"), "nothing has been said"
    minutes.aside(words("Don't push anything."), "Okay.")
    assert minutes.news("", "a")
    assert minutes.older("", "b") and not minutes.older("", "c")
    assert not minutes.older("sub-1", "b"), "another one has decided on that"
    minutes.told("sub-1", "c")
    assert minutes.older("sub-1", "c")
    minutes.told("", "of an unknown message")
    assert not minutes.older("", "of an unknown message")


def test_a_direct_message_dates_the_decision_even_without_a_hook() -> None:
    minutes = Minutes()
    minutes.decided(["a"], "first")
    minutes.words(words("Wait."))
    minutes.decided(["b"], "first")  # the CLI sends one tool at a time
    minutes.decided(["c"], "second")
    assert minutes.older("", "a") and minutes.older("", "b")
    assert not minutes.older("", "c") and not minutes.older("sub-1", "b")
    minutes.words(words("Read the log first."))
    assert minutes.older("", "b") and minutes.older("", "c")


def test_a_message_without_an_id_still_groups_its_own_tools() -> None:
    minutes = Minutes()
    minutes.decided(["a", "b"], None)
    minutes.told("", "a")
    assert minutes.older("", "b")
    minutes.decided(["c"], None)
    assert not minutes.older("", "c")
    minutes.words(words("Wait."))
    minutes.begins("c")
    assert minutes.older("", "c")
    minutes.begins("d")
    assert not minutes.older("", "d")


def test_a_long_talk_is_not_told_whole() -> None:
    minutes = Minutes()
    for n in range(LINES_TOLD + 5):
        minutes.words(words(f"Number {n}."))
    left_out, *told = minutes.news("sub-1").splitlines()
    assert "left out" in left_out
    assert len(told) == LINES_TOLD and told[-1] == f"User: Number {LINES_TOLD + 4}."


def test_a_late_message_keeps_what_each_agent_learned_at_its_hooks() -> None:
    for message in ("first", None):
        minutes = Minutes()
        minutes.begins("a")
        minutes.words(words("Wait."))
        minutes.begins("b")
        minutes.told("sub-1", "b")
        assert not minutes.older("", "b") and not minutes.older("sub-1", "a")
        minutes.decided(["a", "b"], message)
        minutes.decided(["c"], "second")
        for agent in ("", "sub-1"):
            assert minutes.older(agent, "a") and minutes.older(agent, "b")
            assert not minutes.older(agent, "c")
        assert not minutes.older("sub-2", "a") and not minutes.older("sub-2", "b")
        if message:
            minutes.decided(["d"], message)
            assert minutes.older("", "d") and minutes.older("sub-1", "d")


def test_the_minutes_say_until_when_you_have_spoken() -> None:
    minutes = Minutes()
    minutes.words(words("Push it.", 4.0))
    minutes.aside(words("What does it push?", 3.0), "The branch.")  # handed on after what you typed
    assert minutes.until == 4.0
