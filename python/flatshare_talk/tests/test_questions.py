"""What the agent asks you, and what counts as an answer, in whole talks."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from flatshare_talk import talk
from flatshare_talk.agent import DECIDED, NOTHING
from flatshare_talk.asked import AGAIN, KNOWN_S, OLDER, UNHEARD
from flatshare_talk.ear import STOPS_AFTER
from flatshare_talk.line import WAITS_S, YOURS_S

from .fakes import said, silence, until
from .scene import Scene, play

ASKS = "Two tests fail. Shall I apply the migration?"
ON_SCREEN = f"({UNHEARD}".partition("{s}")[0]
"""How the note begins that you have not heard a question, though it was on the page."""


@pytest.mark.parametrize("word", ["Yes.", "Great.", "Very good."])
def test_a_mere_word_answers_a_question_that_you_have_heard(tmp_path: Path, word: str) -> None:
    async def act(s: Scene) -> None:
        await s.type("Run the tests.")
        await s.say("How is it going?")
        await s.speaks("They run.")
        # The question comes while the voice answers something else, and you mean that answer.
        await s.is_done(ASKS)
        await s.is_heard()
        await until(lambda: "words.aside" in s.names)
        await s.nods(word)
        # Then you hear what has come out, and not yet the question.
        assert "Shall I apply the migration?" in await s.is_told()
        await s.speaks("Two tests fail. Shall it apply the migration?")
        await s.nods(word)
        await s.wait(1)
        await s.is_heard()
        assert not any(word in content for content in s.read)
        # Now you have heard it.
        await s.say(word)
        await s.answers("Sure.")  # the model keeps it to itself
        await until(lambda: s.names.count("words.aside") == 2)
        s.claude.reads()
        s.claude.ends("Nothing to add.")  # to how it is going
        await until(lambda: any(f"User: {word}" in content for content in s.read))

    play(tmp_path, act)


@pytest.mark.parametrize(
    ("language", "asks", "you", "voice", "yes"),
    [
        (
            "en",
            ASKS,
            "What is it waiting for?",
            "It's waiting for your answer: Shall I apply the migration?",
            "Yes.",
        ),
        (
            "zh",
            "两个测试没过。要我跑迁移吗？",
            "它在等什么？",
            "它在等你回答：要我跑迁移吗？",
            "好的。",
        ),
    ],
)
def test_nor_is_it_lost_when_the_voice_repeats_the_question(
    tmp_path: Path, language: str, asks: str, you: str, voice: str, yes: str
) -> None:
    async def act(s: Scene) -> None:
        await s.talk.told({"type": "language", "language": language})
        await s.type("Run the tests.")
        await s.is_done(asks)
        await s.hears_news()
        await s.wait(8)
        await s.say(you)
        assert voice in s.voice.sessions[-1]["instructions"]
        await s.answers(voice)
        await until(lambda: "words.aside" in s.names)
        s.claude.reads()
        s.claude.ends("Nothing to add.")
        await until(lambda: not s.talk.agent._turn)
        await s.say(yes)
        await s.wait(WAITS_S + 1)
        await until(lambda: any(f"User: {yes}" in text for text in s.read))

    play(tmp_path, act)


def test_a_mere_word_that_comes_too_early_brings_the_question_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await s.type("Run the tests.")
        await s.is_done(ASKS)
        asks = await s.is_told()
        await s.speaks("Two tests fail. Shall it apply the migration?")
        s.hear(*said("Okay.") * 7)  # you begin over the report, and it lets you
        await s.is_heard()
        await s.wait(1)
        assert "words.drop" in s.names
        await s.wait(YOURS_S)
        await until(lambda: s.voice.told == [asks, asks])
        await s.answers("Two tests fail. Shall it apply the migration?")
        await s.tell("Yes.")
        assert not s.news

    play(tmp_path, act)


def test_a_mere_word_is_no_click_and_you_hear_that_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await s.type("Push it.")
        await needs_a_permission(s)
        asks = await s.hears_news()
        await s.nods("Yes.")
        await until(lambda: s.news == [asks])
        assert await s.hears_news() == asks
        await s.nods("Okay.")
        await asyncio.sleep(0.02)
        assert not s.news
        # Nor do you hear of one that you have answered.
        await needs_a_permission(s, id="d")
        await s.hears_news()
        for id in "cd":
            await s.talk.told({"type": "click", "id": id, "allowed": True})
        await until(lambda: s.names.count("you.click") == 2)
        await s.nods("Okay.")
        await asyncio.sleep(0.02)
        assert not s.news

    play(tmp_path, act)


async def asks_and_goes_on(s: Scene) -> None:
    await s.claude.before("a", "Bash", command="make test")
    await s.type("Is the migration needed?")
    s.claude.says("Two tests need it. Shall I apply it?")
    await until(lambda: s.news)
    await s.claude.before("b", "Read", file_path="/r/migrations.py")


async def needs_a_permission(s: Scene, agent: str = "", id: str = "c") -> None:
    waiting = len(s.news)
    s.requests[id] = asyncio.create_task(
        s.claude.permit(id, "Bash", agent=agent, command="git push")
    )
    await until(lambda: len(s.news) == waiting + 1)


async def asks_something_else(s: Scene) -> None:
    s.claude.says("The other 18 pass. Shall I push them?")
    await s.is_done("The other 18 pass. Shall I push them?")


@pytest.mark.parametrize("meanwhile", [needs_a_permission, asks_something_else])
@pytest.mark.parametrize("passes", [True, False])
def test_a_yes_is_not_lost_and_answers_only_what_you_had_heard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    meanwhile: Callable[[Scene], Awaitable[None]],
    passes: bool,
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await asks_and_goes_on(s)
        await s.hears_news()
        await s.say("Yes.")
        await s.speaks("Okay, I'll tell it.")
        await meanwhile(s)
        if passes:
            await s.passes("Yes.")
        await s.is_heard()
        await until(lambda: not s.talk.floor.yours)
        assert passes or "words.aside" in s.names
        if meanwhile is asks_something_else:
            assert OLDER in s.read[-1], "it would push them"

    play(tmp_path, act)


def test_a_yes_to_the_voice_s_question_reaches_an_agent_that_works(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await asks_and_goes_on(s)
        await s.is_told()
        await s.speaks("Shall it?")
        s.hear(*said("Yes."))  # you begin before it has finished
        await s.is_heard()
        await s.wait(1)
        await s.passes("Yes.")
        assert s.read[-1] == "Yes."
        s.claude.reads()
        await s.nods("Okay.")
        assert s.read[-1] == "Yes.", "it works again"

    play(tmp_path, act)


async def you_begin_too_early(s: Scene) -> None:
    await s.is_told()
    await s.speaks("Two tests need it. Shall it apply it?")
    s.hear(*said("Okay.") * 7)  # over the report, and on over the question
    await s.is_heard()


async def you_ask_something_else(s: Scene) -> None:
    await s.hears_news()
    await s.say("How is it going?")
    await s.answers("It reads the migrations.")
    await until(lambda: "words.aside" in s.names)


async def its_sound_pauses(s: Scene) -> None:
    await s.is_told()
    await s.speaks("Two tests need it. Shall it apply it?")
    await s.wait(1)
    await s.talk.told({"type": "silent"})  # for a second the page has had nothing to play


async def it_needs_a_permission(s: Scene) -> None:
    await s.is_told()
    await s.speaks("Two tests need it. Shall it apply it?")
    await needs_a_permission(s)
    await s.is_heard()
    assert "to allow this on the screen" in await s.is_told()
    await s.answers("It wants to push. Do you allow that?")


async def only_a_subagent_needs_one(s: Scene) -> None:
    await s.type("Yes, and push it.")
    await s.claude.before("t", "Agent", description="Push the branch")
    await s.claude.after("t", {"status": "async_launched", "agentId": "sub-1"})
    await s.claude.starts("sub-1")
    await s.is_done("A subagent pushes it.")
    await s.hears_news()
    await needs_a_permission(s, "sub-1")


async def a_subagent_needs_a_permission(s: Scene) -> None:
    await s.claude.before("t", "Agent", description="Build the login page")
    await s.claude.after("t", {"status": "async_launched", "agentId": "sub-1"})
    await s.claude.starts("sub-1")
    await s.is_done("A subagent builds it. Shall it use the production config?")
    assert await s.hears_news() == "say\nTwo tests need it."
    await s.hears_news()
    await needs_a_permission(s, "sub-1")
    assert "to allow this on the screen" in await s.hears_news()


@pytest.mark.parametrize(
    "why",
    [
        you_begin_too_early,
        you_ask_something_else,
        its_sound_pauses,
        it_needs_a_permission,
        only_a_subagent_needs_one,
        a_subagent_needs_a_permission,
    ],
)
def test_an_okay_to_something_else_is_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: Callable[[Scene], Awaitable[None]]
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await asks_and_goes_on(s)
        await why(s)
        before = s.names.count("words.aside"), len(s.read)
        await s.nods("Okay.")
        assert (s.names.count("words.aside"), len(s.read)) == before

    play(tmp_path, act)


def test_you_have_time_to_answer_before_there_is_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await asks_and_goes_on(s)
        await needs_a_permission(s)
        await s.hears_news()
        await s.wait(YOURS_S - 0.2)
        assert not s.talk.line.live
        await s.wait(0.4)
        await until(lambda: len(s.voice.told) == 2)

    play(tmp_path, act)


def test_whoever_hears_your_answer_knows_the_question(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await asks_and_goes_on(s)  # it reads a file now
        await s.hears_news()
        await s.say("Yes, please do.")
        assert "Shall I apply it?" in s.voice.sessions[-1]["instructions"]

    play(tmp_path, act)


def test_a_question_that_you_cut_off_is_put_to_you_again(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        async def cut_off() -> None:
            await s.is_told()
            await s.speaks("Two tests fail. Shall")
            s.hear(*said("Wait"))
            await s.voice.send({"type": "yield", "prob": 0.9})
            await until(lambda: not s.talk.line.replying)

        await s.type("Fix the tests.")
        await s.is_done(ASKS)
        await cut_off()
        await s.say("which two?")
        await s.answers("The totals.")
        await until(lambda: "words.aside" in s.names)
        assert "Shall I apply the migration?" in str(s.news)
        await cut_off()
        await s.tell("not now.")
        assert not s.news, "that is an answer"

    play(tmp_path, act)


async def you_begin_over_the_report(s: Scene) -> None:
    await s.is_told()
    await s.speaks("Two tests fail.")
    await s.wait(1)
    s.hear(*said("Great,"))
    await s.voice.send({"type": "yield", "prob": 0.9})
    await until(lambda: not s.talk.line.replying)
    s.hear(*said("also update the readme."), *[silence()] * STOPS_AFTER)


async def you_begin_over_the_question(s: Scene) -> None:
    await s.is_told()
    await s.speaks("Two tests fail. Shall it apply the migration?")
    await s.wait(1)
    s.hear(*said("Great, also update the readme.") * 7)  # and the voice does not stop for that
    await s.is_heard()
    s.hear(*[silence()] * STOPS_AFTER)
    await until(lambda: s.talk.line._socket is not None)  # it hears you now


async def you_begin_before_the_report(s: Scene) -> None:
    await s.is_told()
    assert not s.talk.line.replying, "its first sound is on its way"
    await s.wait(KNOWN_S)
    await s.say("Great, also update the readme.")


async def you_have_had_an_answer_to_something_else(s: Scene) -> None:
    await s.wait(KNOWN_S)
    await s.say("Great, also update the readme.")


async def the_voice_knows_of_it_and_says_nothing(s: Scene) -> None:
    await s.wait(KNOWN_S)
    await s.say("How many tests are there?")
    await s.answers("Twenty.")
    await until(lambda: s.names.count("words.aside") == 2)
    await s.say("Great, also update the readme.")


@pytest.mark.parametrize(
    "you",
    [
        you_begin_over_the_report,
        you_begin_over_the_question,
        you_begin_before_the_report,
        you_have_had_an_answer_to_something_else,
        the_voice_knows_of_it_and_says_nothing,
    ],
)
def test_the_agent_learns_that_you_have_not_heard_its_question(
    tmp_path: Path, you: Callable[[Scene], Awaitable[None]]
) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.say("How is it going?")
        await s.speaks("It runs the tests.")
        await s.is_done(ASKS)
        await s.is_heard()
        await until(lambda: "words.aside" in s.names)
        await you(s)
        await s.passes("Great, also update the readme.")
        assert f"Great, also update the readme.\n{ON_SCREEN}" in s.read[-1], "it would apply it"
        # It asks again if it still has to know, and the voice does not. What came out you hear.
        heard = you in (you_begin_over_the_report, you_begin_over_the_question)
        assert s.news == ([] if heard else ["say\nTwo tests fail."])

    play(tmp_path, act)


@pytest.mark.parametrize("yes", ["Yes, please do.", "Yes."])
@pytest.mark.parametrize("by", ["the news", "the voice"])
def test_a_yes_to_the_question_that_you_have_heard_is_none_to_the_next_one(
    tmp_path: Path, by: str, yes: str
) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.is_done(ASKS)
        await s.hears_news()
        if by == "the voice":
            await s.wait(YOURS_S)
            await s.say("What does it want?")
        await asks_something_else(s)
        if by == "the voice":
            await s.answers("It's waiting for your answer: Shall I apply the migration?")
        await s.wait(KNOWN_S + 0.2)
        await s.tell(yes)
        assert f"{yes}\n{ON_SCREEN}" in s.read[-1], "it would push them"

    play(tmp_path, act)


def test_what_it_asks_itself_leaves_the_question_to_you_open(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.is_done(ASKS)
        # Something in the background ends, and it looks at that.
        s.claude.says("Why did the server stop? Let me look at its log.")
        await s.claude.before("r", "Read", file_path="/r/server.log")
        await s.claude.after("r", {})
        s.claude.says("Its port was taken.")
        await s.is_done("Its port was taken.")
        assert (await s.is_told()).endswith("Shall I apply the migration?")
        assert "waiting for your answer: Shall I apply the migration?" in s.talk.desk.sheet()

    play(tmp_path, act)


def test_a_mere_yes_answers_whatever_the_voice_has_just_asked(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        s.claude.says("Two tests need a column. Shall I apply the migration?")  # and it works on
        await s.claude.before("a", "Bash", command="make lint", description="Lint the code")
        await s.say("What does it want to know?")
        await s.answers("It asks you: Shall I apply the migration?")
        await until(lambda: "words.aside" in s.names)
        await s.tell("Yes.")
        assert s.read[-1].startswith("Yes.")

    play(tmp_path, act)


@pytest.mark.parametrize("keeps", [True, False])
def test_a_question_is_over_when_it_does_what_you_have_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keeps: bool
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.is_done(ASKS)
        await s.hears_news()
        await s.wait(KNOWN_S)
        await s.say("Yes, please apply it.")
        if keeps:
            await s.answers("Okay, I'll tell it.")  # and it does not
            await until(lambda: len(s.read) == 2)
        else:
            await s.passes("Yes, please apply it.")
        s.claude.reads()
        await until(lambda: not (s.talk.floor.unread or keeps) or s.talk.agent._judges)
        await s.claude.before("m", "Bash", command="make migrate", description="Apply it")
        await s.claude.after("m", {"stdout": ""})
        s.claude.says("It is applied.")
        await s.is_done("It is applied.")
        assert not s.talk.desk.question
        assert await s.hears_news() == "say\nIt is applied."
        await s.nods("Great.")
        await asyncio.sleep(0.02)
        assert not s.news, "a second yes would apply it again"

    play(tmp_path, act)


def test_what_you_have_answered_while_a_hook_of_yours_ran_is_not_asked(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        s.claude.says(ASKS)
        await until(lambda: "agent.say" in s.names)
        await s.wait(5)  # you read it on the page
        await s.tell("Yes, apply it.")
        assert ON_SCREEN in s.read[-1], "or that was about something else"
        await s.is_done(ASKS)
        assert s.news == ["say\nTwo tests fail."] and not s.talk.desk.question

    play(tmp_path, act)


@pytest.mark.parametrize("passes", [True, False])
def test_nor_is_what_you_say_while_it_runs_a_yes(tmp_path: Path, passes: bool) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        s.claude.says(ASKS)
        await until(lambda: "agent.say" in s.names)
        await s.wait(2 * KNOWN_S)
        if passes:
            await s.tell("Okay, go on.")
        else:
            await keeps(s, "Okay, go on.", "Okay.")
            await s.is_done(ASKS)  # the voice learns of it only now
            await until(lambda: "User: Okay, go on." in s.read[-1])
        assert ON_SCREEN in s.read[-1], "it would apply the migration"

    play(tmp_path, act)


def test_the_voice_may_be_called_in_the_very_moment_of_the_question(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.is_done(ASKS)
        s.talk.line.hear(silence())  # the next block, within the journal's thousandth of a second
        await until(lambda: s.voice.told)
        await s.answers()
        await s.wait(2)
        await s.tell("Yes.")
        assert s.read[-1] == "Yes.", "you have heard it"

    play(tmp_path, act)


def test_who_has_heard_its_question_from_the_voice_can_answer_it(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.is_done(ASKS)
        await s.say("What is it waiting for?")  # before the voice could tell you
        await s.answers("It's waiting for your answer: Shall I apply the migration?")
        await until(lambda: len(s.read) == 2)
        s.claude.reads()
        s.claude.ends("Nothing to add.")
        await until(lambda: not s.talk.agent._turn)
        await s.wait(KNOWN_S)
        await s.tell("Yes, please do.")
        assert s.read[-1] == "Yes, please do." and not s.talk.desk.question

    play(tmp_path, act)


def test_what_you_have_said_before_a_question_does_not_answer_it_later(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.say("How is it going?")
        await s.speaks("It runs the tests.")
        await s.is_done(ASKS)
        await s.is_heard()
        await until(lambda: len(s.read) == 2)  # the agent is asked about that, and thinks
        s.claude.reads()
        await s.hears_news()
        s.claude.says("The tests are over by now.")
        await s.is_done("The tests are over by now.")  # and only now it takes that on
        await s.tell("Yes.")
        assert "words.drop" not in s.names and s.read[-1] == "Yes."

    play(tmp_path, act)


async def reports_by_itself(s: Scene) -> None:
    """Something in the background ends, and Claude Code begins a turn of its own."""
    s.claude.says("The dev server has stopped.")
    await s.is_done("The dev server has stopped.")


def test_a_question_stays_whatever_the_agent_reports_after_it(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.is_done(ASKS)
        await reports_by_itself(s)
        first = await s.hears_news()
        assert "Two tests fail." in first and first.endswith("Shall I apply the migration?")
        assert "The dev server has stopped." in await s.hears_news()
        await reports_by_itself(s)
        await s.hears_news()
        await s.say("What is it waiting for?")
        sheet = s.voice.sessions[-1]["instructions"]
        assert "waiting for your answer: Shall I apply the migration?" in sheet

    play(tmp_path, act)


@pytest.mark.parametrize("passes", [True, False])
def test_a_question_that_comes_as_you_speak_is_put_to_you_once(
    tmp_path: Path, passes: bool
) -> None:
    async def act(s: Scene) -> None:
        await s.type("Run the tests.")
        await s.is_done(ASKS)
        await s.say("If they need the migration, you can apply it.")  # you begin in that moment
        if passes:
            await s.passes("Apply the migration.")
        else:
            await s.answers("Okay.")
            await until(lambda: len(s.read) == 2)
        assert (f"({OLDER} {AGAIN})" if passes else f"({OLDER})") in s.read[-1]
        s.claude.reads()
        if not passes:
            s.claude.ends("Nothing to add.")
            await until(lambda: not s.talk.agent._turn)
        # The agent asks again if your words leave it open. What the voice keeps does.
        assert ("Shall I apply the migration?" in str(s.news)) is not passes

    play(tmp_path, act)


@pytest.mark.parametrize("passes", [True, False])
def test_a_yes_is_not_lost_if_the_agent_asks_on_before_the_voice_answers(
    tmp_path: Path, passes: bool
) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await asks_and_goes_on(s)
        await s.hears_news()
        await s.say("Yes.")
        await asks_something_else(s)
        read = len(s.read)
        await s.voice.send({"type": "reply.started", "frame": 9})
        if passes:
            await s.passes("Yes.")
        await s.wait(WAITS_S + 1)
        assert len(s.read) > read or "words.aside" in s.names

    play(tmp_path, act)


def test_an_aside_that_the_agent_takes_on_answers_no_question_of_its_own(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Run the tests.")
        await s.is_done(ASKS)
        await s.say("Is anything uncommitted?")
        await s.answers("No.")
        await until(lambda: len(s.claude.messages) == 2)
        s.claude.reads()
        await until(lambda: s.talk.agent._judges)
        await s.claude.before("a", "Bash", command="git status")
        assert "Shall I apply the migration?" in str(s.news)

    play(tmp_path, act)


# What the voice has kept while its question waits


APPLY = "Shall I apply the migration?"


async def keeps(s: Scene, you: str, voice: str) -> None:
    """You say something. The voice answers it, and keeps it to itself."""
    asides = s.names.count("words.aside")
    await s.say(you)
    await s.answers(voice)
    await until(lambda: s.names.count("words.aside") == asides + 1)


async def judges(s: Scene, writes: str = f"{NOTHING}.") -> None:
    """The idle agent reads that, and writes something."""
    await until(lambda: s.talk.agent._doubt is not None)
    s.claude.reads()
    await until(lambda: s.talk.agent._judges is not None)
    s.claude.says(writes)
    s.claude.ends(writes)
    await until(lambda: not s.talk.agent._turn)


async def has_asked(s: Scene) -> None:
    await s.type("Fix the tests.")
    await s.is_done(ASKS)
    assert APPLY in await s.hears_news()
    await s.wait(KNOWN_S)


@pytest.mark.parametrize("passes", [True, False])
@pytest.mark.parametrize(
    ("you", "voice"),
    [
        ("Hold on, I want to look at it first.", "Okay, I'll wait."),
        ("等一下，我先看看。", "好，你慢慢看。"),
    ],
)
def test_it_waits_on_when_you_put_it_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, you: str, voice: str, passes: bool
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await has_asked(s)
        await keeps(s, you, voice)
        await judges(s)
        assert s.talk.desk.question == APPLY
        await keeps(s, "How many tests are there?", "Twenty.")
        await judges(s)
        # An "okay" to that is no yes, whatever the voice makes of it, and brings the question back.
        await s.say("Okay.")
        if passes:
            arguments = {"text": "Okay.", "kind": "task"}
            call = {"type": "tool_call", "frame": 1, "name": "delegate", "arguments": arguments}
            await s.voice.send(call)
        await s.wait(1)
        await until(lambda: "words.drop" in s.names and s.news)
        assert "Okay." not in s.read[-1] and APPLY in await s.hears_news()

    play(tmp_path, act)


@pytest.mark.parametrize("writes", [f"{DECIDED}.", f"They want it as it is.\n\n{DECIDED}"])
def test_a_no_that_the_voice_has_kept_ends_it_without_a_word(tmp_path: Path, writes: str) -> None:
    async def act(s: Scene) -> None:
        await has_asked(s)
        await keeps(s, "No, leave it.", "Okay, I'll leave it.")
        await until(lambda: DECIDED in s.read[-1])
        await judges(s, writes)
        assert not s.talk.desk.question and not s.news
        assert DECIDED not in s.talk.desk.sheet()
        # Of what cannot have decided it, the agent is not asked that.
        await s.type("Is anything uncommitted?")
        s.claude.says("Yes. Shall I commit it?")
        await s.is_done("Yes. Shall I commit it?")
        await s.hears_news()
        await s.wait(KNOWN_S)
        await keeps(s, "What is it?", "The cart.")
        await until(lambda: "User: What is it?" in s.read[-1])
        assert DECIDED not in s.read[-1]

    play(tmp_path, act)


def test_each_mere_yes_that_comes_too_late_brings_it_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await has_asked(s)
        for _ in range(2):
            await keeps(s, "How many tests are there?", "Twenty.")
            await judges(s)
            await s.wait(2)
            await s.nods("Yes.")
            await until(lambda: s.news)
            assert APPLY in await s.hears_news()

    play(tmp_path, act)


def test_it_may_ask_again_in_the_same_words(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        s.claude.says(APPLY)
        await s.is_done(APPLY)
        await s.hears_news()
        await s.wait(KNOWN_S)
        await keeps(s, "Sorry, I missed that.", "No problem.")
        await judges(s, APPLY)
        assert s.talk.desk.question == APPLY and s.news == [f"say\n{APPLY}"]

    play(tmp_path, act)


def test_what_it_writes_once_more_at_the_end_of_its_turn_is_news(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.type("What are you waiting for?")
        s.claude.says(APPLY)
        await until(lambda: s.news)
        assert await s.hears_news() == f"say\n{APPLY}"
        await s.type("Run the linter first.")
        s.claude.says(APPLY)
        await s.is_done(APPLY)
        assert s.talk.desk.question == APPLY and s.news == [f"say\n{APPLY}"]

    play(tmp_path, act)


def test_an_answer_is_not_told_again_when_its_turn_ends_with_it(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.type("How many are there?")
        s.claude.says("Twenty.")
        await until(lambda: s.news)
        assert await s.hears_news() == "say\nTwenty."
        await s.type("Thanks, that is all.")  # while a hook of yours runs
        await s.is_done("Twenty.")
        assert not s.news

    play(tmp_path, act)


async def something_in_the_background_ends(s: Scene) -> None:
    await has_asked(s)
    report = f"The dev server has stopped. {APPLY}"
    s.claude.says(report)
    await s.is_done(report)


async def it_puts_the_voice_right(s: Scene) -> None:
    await has_asked(s)
    await keeps(s, "What does idempotent mean?", "It means a very smart person.")
    await judges(s, f"That doing it twice changes nothing more. {APPLY}")


async def it_had_asked_in_an_answer(s: Scene) -> None:
    await s.type("Fix the tests.")
    await s.type("Is the migration needed?")
    s.claude.says(f"Two tests need it. {APPLY}")
    await until(lambda: s.news)
    await s.claude.before("r", "Read", file_path="/r/orders.py")
    await s.claude.after("r", {})
    await s.hears_news()
    await s.wait(KNOWN_S)
    report = f"The other 18 pass. {APPLY}"
    s.claude.says(report)
    await s.is_done(report)


@pytest.mark.parametrize("when", ["heard again", "cuts it off", "before the voice says it"])
@pytest.mark.parametrize(
    "asks_again",
    [something_in_the_background_ends, it_puts_the_voice_right, it_had_asked_in_an_answer],
)
def test_you_know_a_question_from_the_first_time(
    tmp_path: Path, asks_again: Callable[[Scene], Awaitable[None]], when: str
) -> None:
    yes = "Yes, apply it."

    async def act(s: Scene) -> None:
        await asks_again(s)
        if when == "cuts it off":
            await s.is_told()
            await s.speaks("The dev server has")
            await s.wait(2)
            s.hear(*said(yes))
            await s.voice.send({"type": "yield", "prob": 0.9})
            await until(lambda: not s.talk.line.replying and s.talk.line._socket is not None)
            s.hear(*[silence()] * STOPS_AFTER)
            await s.passes(yes)
        else:
            if when == "heard again":
                assert APPLY in await s.hears_news()
            await s.wait(KNOWN_S)
            await s.tell(yes)
        assert s.read[-1] == yes

    play(tmp_path, act)


@pytest.mark.parametrize("heard", [True, False])
def test_what_it_does_about_an_aside_was_your_answer_if_you_knew_the_question(
    tmp_path: Path, heard: bool
) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.is_done(ASKS)
        if heard:
            await s.hears_news()
        await s.wait(2 * KNOWN_S)
        await keeps(s, "Yes, please do." if heard else "Run the linter too.", "Okay.")
        await until(lambda: s.talk.agent._doubt is not None)
        s.claude.reads()
        await until(lambda: s.talk.agent._judges is not None)
        await s.claude.before("m", "Bash", command="make", description="Do it")
        assert s.talk.desk.question == ("" if heard else APPLY)
        assert (APPLY in str(s.news)) is not heard

    play(tmp_path, act)


@pytest.mark.parametrize(
    ("before", "report"),
    [
        (None, ASKS),
        (None, "Two tests fail. I can apply the migration if you want."),
        (asks_and_goes_on, "The other 18 pass. Shall I push them?"),
    ],
)
def test_what_you_said_before_its_last_message_is_no_yes_to_that(
    tmp_path: Path, before: Callable[[Scene], Awaitable[None]] | None, report: str
) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        if before:
            await before(s)
            await s.hears_news()
        await keeps(s, "Okay, go on.", "Okay.")  # while it writes that
        await s.wait(2)
        await s.is_done(report)
        await until(lambda: "User: Okay, go on." in s.read[-1])
        assert f"({OLDER})" in s.read[-1], "it would do that"

    play(tmp_path, act)
