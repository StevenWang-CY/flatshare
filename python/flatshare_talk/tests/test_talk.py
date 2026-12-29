"""The whole talk, with stand-ins for the voice model, the scribe and Claude Code."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from flatshare_talk import rehearse, talk
from flatshare_talk.asked import AGAIN, KNOWN_S, OLDER
from flatshare_talk.line import BREATH
from flatshare_talk.rehearse import Rehearsal
from flatshare_talk.talk import RESULT_CHARS

from .fakes import FakeVoice, said, silence, until
from .scene import Scene, play


def test_you_talk_while_it_works(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        # You give it something to do.
        await s.tell("Run the tests and fix what fails.")
        s.claude.reads()
        await until(lambda: "words.read" in s.names)
        assert await s.claude.before("a", "Bash", description="Run the tests") == {}

        # You ask how it goes. The voice knows, and the agent is not disturbed.
        s.talk.line._hang_up()
        await s.say("How is it going?")
        sheet = s.voice.sessions[-1]["instructions"]
        assert "User: Run the tests and fix what fails." in sheet
        assert 'you say "It\'s running the tests."' in sheet
        await s.answers("They run.")
        await until(lambda: "words.aside" in s.names)
        assert len(s.claude.messages) == 1

        # You rule something out. It reaches the agent before its next action.
        await s.tell("Don't touch the database yet.")
        assert not s.claude.interrupts, "the tests run on"
        answer = await s.claude.before("b", "Bash", description="Apply the migration")
        assert answer["permissionDecision"] == "deny"
        s.claude.reads()
        await until(lambda: not s.talk.floor.unread)

        # It is done, and the voice is told.
        await s.claude.after("a")
        await s.is_done("Eighteen tests pass. Two need the migration.")
        news = await s.hears_news()
        assert news == "say\nEighteen tests pass. Two need the migration."

    play(tmp_path, act)


def test_stop_and_the_page_reach_the_agent(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        def content() -> str:
            return s.claude.messages[-1]["message"]["content"]

        await s.tell("Stop.")
        assert s.claude.interrupts == 1 and content() == "Stop."
        await s.say("Wait, stop.")
        await s.answers("Okay.")  # that is all that the model does about it
        await until(lambda: s.claude.interrupts == 2)
        await until(lambda: content() == "Wait, stop.")
        # To stop one thing, or to go on, is for the agent to see to.
        await s.tell("Don't stop until all tests pass.")
        await s.say("Stop the tests.")
        await s.answers("Okay, I stop them.")
        await until(lambda: content() == "Stop the tests.")
        for text, answer in (
            ("Make the cancel button red.", "Okay, red it is."),
            ("What happens to the server?", "It will stop by itself."),
        ):
            asides = s.names.count("words.aside")
            await s.say(text)
            await s.answers(answer)
            await until(lambda n=asides: s.names.count("words.aside") == n + 1)
        assert s.claude.interrupts == 2
        await s.talk.told({"type": "stop"})
        assert s.claude.interrupts == 3
        await s.talk.told({"type": "type", "text": "Use the branch v2."})
        assert content().startswith("Use the branch v2.\n\n(Said meanwhile")
        await s.talk.told({"type": "type", "text": "stop"})
        assert s.claude.interrupts == 4 and content() == "stop"
        # You send on what the voice has kept to itself.
        turn = next(e["turn"] for e in s.talk.journal.events if e["event"] == "words.aside")
        text = "Make the cancel button red."
        await s.talk.told({"type": "type", "text": text, "turn": turn})
        [line] = [line for line in s.talk.desk.lines if line.text == text]
        assert line.words == len(s.claude.messages)
        await s.talk.told({"type": "unknown"})

    play(tmp_path, act)


async def a_server_runs(s: Scene) -> None:
    await s.type("Start the server and fix the tests.")
    await s.claude.before("d", "Bash", command="npm run dev", description="Start the server")
    await s.claude.after("d", {"stdout": "", "backgroundTaskId": "t1"})
    s.claude.tasks = ["t1"]


@pytest.mark.parametrize("by", ["voice", "key"])
@pytest.mark.parametrize(
    ("asks", "answer"),
    [
        ("An old server holds port 3000. Shall I stop it, or take another port?", "Stop it."),
        ("Should the second button say Close, or Cancel?", "Cancel."),
        ("端口被旧的服务器占着。要我停掉它，还是换个端口？", "停掉吧。"),
        ("测试都过了。要我顺便把旧分支删掉吗？", "算了吧。"),
    ],
)
def test_a_stop_that_answers_its_question_ends_nothing_else(
    tmp_path: Path, asks: str, answer: str, by: str
) -> None:
    async def act(s: Scene) -> None:
        await a_server_runs(s)
        await s.is_done(asks)
        s.now += 2 * KNOWN_S
        if by == "voice":
            await s.hears_news()
            await s.tell(answer)
        else:  # you read it on the page
            await s.type(answer)
        assert s.read[-1] == answer and not s.claude.interrupts
        await s.is_done("Shall I stop the old one too?")
        await s.tell("Stop.")
        assert s.claude.interrupts == 1, "you have not heard that one"

    play(tmp_path, act)


@pytest.mark.parametrize(
    "asks",
    [
        "Yes, on port 3000. Shall I stop it?",
        "It has two buttons. Should the second one say Close, or Cancel?",
    ],
)
def test_nor_does_such_a_question_take_the_brake_away(tmp_path: Path, asks: str) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.type("Is anything else on that page?")
        s.claude.says(asks)  # it answers you, and works on
        await until(lambda: s.news)
        await s.claude.before("m", "Bash", command="make migrate", description="Apply it")
        await s.hears_news()
        await s.say("How is it going?")
        await s.answers("It is applying the migration.")
        await until(lambda: "words.aside" in s.names)
        await s.tell("Stop!")
        assert s.claude.interrupts == 1

    play(tmp_path, act)


def test_an_error_that_you_type_in_ends_nothing(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await a_server_runs(s)
        await s.type("make: *** No rule to make target 'migrate'.  Stop.")
        assert not s.claude.interrupts
        await s.type("Stop. That is the wrong target.")
        assert s.claude.interrupts == 1

    play(tmp_path, act)


def test_what_the_page_says_of_the_speech(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.voice.send({"type": "reply.started", "frame": 9})
        await s.voice.send({"type": "audio.segment", "id": "1"})
        await until(lambda: s.talk.line._given)
        for message in [
            {"type": "sounds", "id": "1"},
            {"type": "gap", "ms": 120},
            {"type": "silent"},
        ]:
            await s.talk.told(message)
        await s.talk.told({"type": "played", "id": "1"})
        await until(lambda: {"type": "playback.drained", "id": "1"} in s.voice.heard)
        voice = [name for name in s.names if name.startswith("voice")]
        assert voice == ["voice.start", "voice.gap", "voice.stop"]
        await s.talk.told({"type": "left"})
        assert not s.talk.line.live

    play(tmp_path, act)


def test_everything_ends_with_the_talk(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.talk.close()
        assert "talk.close" in s.names and not s.talk.line.live
        assert s.claude._out.get_nowait() is None, "Claude Code has ended too"

    play(tmp_path, act)


def test_the_agent_s_answer_to_a_question_is_said_aloud(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        for text, answer in (
            ("Skip the slow tests.", "Sure."),
            ("Did you touch the database?", "No, I have not."),
        ):
            await s.type(text)
            s.claude.says(answer)
            s.claude.says("I go on.")
        await until(lambda: s.names.count("agent.say") == 4)
        assert await s.hears_news() == "say\nNo, I have not."
        await s.is_done("", terminal_reason="aborted_streaming")
        assert not s.news, "you have said something meanwhile"
        await s.type("Is it still there?")
        s.claude.says("It is.")
        await s.is_done("It is.")
        assert s.news == ["say\nIt is."], "that is one answer"
        await s.type("Look again.")
        await s.is_done("It is.")
        assert s.news[1:] == ["say\nIt is."], "and this is a report"
        await s.talk.told({"type": "type", "text": "And lint it."})
        await s.is_done("It is there.")
        assert s.news[1:] == ["say\nIt is there."], "it has your words to read yet"

    play(tmp_path, act)


def test_what_it_writes_as_it_works_is_not_said_aloud(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("What do you make of it?")
        await s.is_done("")  # nothing, and what it writes later is no answer
        await s.type("Fix the tests.")
        s.claude.says("Why do they fail? Let me look at the migrations.")  # it asks itself
        await s.claude.before("a", "Read", file_path="/r/migrations.py")
        await until(lambda: "agent.say" in s.names)
        assert not (s.talk.desk.question or s.news)
        await s.is_done("They need a column.")
        assert s.news == ["say\nThey need a column."]
        # You answer what you have read on the page, and nothing came out before that.
        await s.hears_news()
        await s.type("Add it, then.")
        await s.is_done("Shall I?")
        s.now += KNOWN_S
        await s.tell("Yes, do.")
        assert not s.news

    play(tmp_path, act)


def test_a_report_does_not_take_the_place_of_an_answer(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        for question, answer in (("Is it slow?", "Yes."), ("Is it safe?", "It is. Shall I?")):
            await s.type(question)
            s.claude.says(answer)
            await until(lambda a=answer: a.split()[-1] in str(s.news))
        assert s.news[0] == "say\nYes.", "nor does the next answer"
        await s.is_done("All pass.")
        assert s.news[1].endswith("Shall I?"), "nor is its question over with that"
        assert s.news[2] == "say\nAll pass."
        await s.is_done("All is clean. Shall I?")
        assert "say\nIt is." in s.news, "nor when it asks the same once more"
        for _ in range(4):
            await s.hears_news()
        await s.type("Is it safe now?")
        s.claude.says("It is.")
        await s.is_done("The linter is quiet too.")
        assert await s.hears_news() == "say\nIt is."
        assert await s.hears_news() == "say\nThe linter is quiet too."

    play(tmp_path, act)


def test_the_agent_s_question_is_put_to_you(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Run the tests.")
        came_out, asks = "Two of 20 tests fail.", "Shall I migrate `shop.db`?"
        await s.is_done(f"{came_out} The code is right.\n\nIt lacks one. {asks} It takes a minute.")
        assert await s.hears_news() == f"say\n{came_out} {asks}"
        await s.is_done("Shall I?")
        assert await s.hears_news() == "say\nShall I?"
        # What is long the voice puts in its own words, and then asks.
        came_out = f"They fail{', and fail' * 30}."
        await s.is_done(f"{came_out}\n\n{asks}")
        [result, first, _, last] = (await s.hears_news()).split("\n")
        assert [result, first, last] == ["result done", came_out, asks]
        # It makes up nothing that came out if the agent has only asked.
        asks = "Shall I open http://localhost:3000 in your browser?"
        await s.is_done(asks)
        assert await s.hears_news() == f"result done\nIt asks the user:\n{asks}"

    play(tmp_path, act)


def test_the_voice_learns_with_a_long_report_whether_the_work_is_over(tmp_path: Path) -> None:
    report = f"The tests pass{', and pass' * 30}."

    async def act(s: Scene) -> None:
        async def ends(kind: str, **more: Any) -> None:
            await s.is_done(report, **more)
            assert s.news == [f"{kind}\n{report}"]

        await s.type("Run the tests.")
        await ends("result failed", ok=False)
        await s.type("Run them again.")
        await ends("result done")
        await s.type("And once more.")
        await s.talk.told({"type": "type", "text": "And lint it."})
        await ends("progress")  # it has yet to read that
        s.claude.reads()
        await s.claude.before("a", "Bash", command="make lint")
        await s.claude.after("a", {"stdout": "", "backgroundTaskId": "t1"})
        await ends("progress")

    play(tmp_path, act)


def test_what_has_nothing_to_say_is_not_said(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        remark = "Two tests fail. I look at the migrations."
        s.claude.says(remark)
        await until(lambda: "agent.say" in s.names)
        # Your words end that turn, and its result is what it was writing.
        await s.talk.told({"type": "type", "text": "Don't touch the database yet."})
        await s.is_done(remark, terminal_reason="aborted_streaming")
        assert not s.news and remark in s.talk.desk.sheet()
        s.claude.reads()
        # Of several tasks that end together, all but the last end a turn without a word.
        await s.is_done("")
        await s.claude.before("a", "Bash", command="make test")
        await s.claude.after("a", {"stdout": "", "backgroundTaskId": "t1"})
        await s.is_done("")
        assert not s.news
        await s.is_done(ok=False, errors=["Reached maximum number of turns"])
        assert s.news == ["say\nReached maximum number of turns"]

    play(tmp_path, act)


def test_news_goes_out_of_date(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        # You have allowed it before the voice could ask.
        await s.type("Push it.")
        await s.claude.before("a", "Bash", command="git push", description="Push the branch")
        asked = asyncio.create_task(s.claude.permit("a", "Bash", command="git push"))
        await until(lambda: s.news)
        await s.talk.told({"type": "click", "id": "a", "allowed": True})
        assert (await asked)["behavior"] == "allow"
        assert not s.news
        # Or when the model has been told of it, and has yet to say so.
        await s.claude.before("b", "Bash", command="git push", description="Push the tag")
        asked = asyncio.create_task(s.claude.permit("b", "Bash", command="git push"))
        await until(lambda: s.news)
        await s.is_told()
        await s.talk.told({"type": "click", "id": "b", "allowed": True})
        assert (await asked)["behavior"] == "allow" and not s.talk.line.live
        # Or you have answered its question. What came out before it is still news.
        await s.is_done("Pushed. Shall I run the migration?")
        s.now += KNOWN_S
        await s.tell("Yes, run the migration now.")
        assert s.news == ["say\nPushed."]
        await s.hears_news()
        # What you were saying when the question came is no answer to it.
        s.claude.reads()
        s.hear(*said("Also update the readme"))
        await s.is_done("It is applied. Shall I push it?")
        await s.tell("please.")
        assert f"({OLDER} {AGAIN})" in s.read[-1]
        assert s.news == ["say\nIt is applied."]
        # You have heard what came out, and cut off the rest.
        await s.hears_news()
        s.claude.reads()
        await s.is_done("It is pushed. Shall I tell the others?")
        await s.is_told()
        await s.speaks("It is pushed. Shall")
        s.hear(*said("No need."))
        await s.voice.send({"type": "yield", "prob": 0.9})
        await until(lambda: s.news)
        s.now += KNOWN_S
        s.hear(*[silence()] * BREATH)
        await s.passes("No need.")
        assert not s.news

    play(tmp_path, act)


@pytest.mark.parametrize("cut_off", [True, False])
def test_the_answer_is_said_aloud_though_you_have_said_more(tmp_path: Path, cut_off: bool) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.claude.before("a", "Bash", command="make test")
        await s.tell("Did you touch the database?")
        if cut_off:  # it has begun to think about that
            s.claude.reads()
            await until(lambda: not s.talk.floor.unread)
        await s.tell("And run the linter too.")
        if cut_off:
            await s.is_done("", terminal_reason="aborted_streaming")
        else:
            s.claude.reads(-2)
        s.claude.reads(-1)
        await until(lambda: not s.talk.floor.unread)
        s.claude.says("No, I have not touched it. I run the linter next.")
        await until(lambda: s.news)

    play(tmp_path, act)


def test_who_hears_you_over_the_news_can_answer(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Fix the tests.")
        await s.claude.before("a", "Bash", command="make test", description="Run the tests")
        await s.claude.after("a", "test_a (tests.A.test_a) ... FAIL\n", failed=True)
        await s.type("Is the code wrong?")
        s.claude.says("No. One test needs the migration.")
        await until(lambda: s.news)
        await s.is_told()
        assert "test_a" in s.voice.sessions[-1]["instructions"], "Which one? you may say"

    play(tmp_path, act)


def test_the_next_exchange_is_in_the_language_you_choose(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.talk.told({"type": "language", "language": "zh"})
        await s.talk.told({"type": "language", "language": "tlh"})
        await s.say("How is it going?")
        opened = s.voice.sessions[-1]
        assert opened["prompt_language"] == "zh"
        assert "正在和用户通话" in opened["instructions"]
        assert s.names.count("talk.language") == 1

    play(tmp_path, act)


def test_a_permission_is_said_word_for_word_and_of_a_long_result_what_came_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.05)

    async def act(s: Scene) -> None:
        async def asks(id: str) -> asyncio.Task[dict[str, Any]]:
            await s.claude.before(id, "Bash", command="git push", description="Push the branch")
            asked = asyncio.create_task(s.claude.permit(id, "Bash", command="git push"))
            await until(lambda: id in s.talk.desk.needs)
            return asked

        await s.type("Push it.")
        s.talk.line.tell("progress", "The branch is new.")
        asked = await asks("a")
        await s.talk.told({"type": "click", "id": "a", "allowed": False})
        assert (await asked)["behavior"] == "deny"
        await asyncio.sleep(0.1)
        assert s.news == ["progress\nThe branch is new."], "you have seen the other on the page"
        asked = await asks("b")
        await until(lambda: len(s.news) == 2)
        assert await s.hears_news() == "progress\nThe branch is new."
        waits = "It's waiting for you to allow this on the screen: git push."
        assert await s.hears_news() == f"say\n{waits}"
        await s.talk.told({"type": "click", "id": "b", "allowed": True})
        assert (await asked)["behavior"] == "allow"
        await s.is_done("It is pushed.\n- The branch is new.")
        assert await s.hears_news() == "result done\nIt is pushed.\n- The branch is new."
        await s.is_done("x" * 9000)
        news = await s.hears_news()
        assert "[middle omitted]" in news and len(news) < RESULT_CHARS + 60

    play(tmp_path, act)


def test_the_agent_has_finished_though_a_server_that_it_has_started_runs_on(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Build the login page and start the server.")
        await s.claude.before("a", "Bash", command="npm run dev", description="Start the server")
        await s.claude.after("a", {"stdout": "", "backgroundTaskId": "t1"})
        await s.is_done("The login page is finished.")
        assert await s.hears_news() == "say\nThe login page is finished."
        sheet = s.talk.desk.work()
        assert "The login page is finished." in sheet and "been starting the server" in sheet
        # What you ask for then is another piece of work.
        await s.type("Now the logout button.")
        assert "finished" not in s.talk.desk.work().split("\n")[0]
        assert "been starting the server" in s.talk.desk.work()

    play(tmp_path, act)


def test_after_an_aside_the_result_is_still_on_the_sheet(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Run the tests.")
        await s.claude.before("t", "Bash", command="make test")
        await s.claude.after("t", {"stdout": ""})
        await s.is_done("All 20 tests pass.")
        for tool in ("Read", "Bash"):  # it looks something up, which may take a command
            judged = len(s.claude.messages) + 1
            await s.say("How is it going?")
            await s.answers("All twenty tests pass.")
            await until(lambda n=judged: len(s.claude.messages) == n)
            s.claude.reads()
            await until(lambda: s.talk.agent._judges)
            await s.claude.before(tool, tool, command="git status")
            await s.claude.after(tool, {})
            s.claude.says("Nothing to add.")
            s.claude.ends("Nothing to add.")
            await until(lambda: not s.talk.agent._turn)
            assert s.names.count("agent.done") == (1 if tool == "Read" else 2), "you see a command"
            assert 'Its last message: "All 20 tests pass."' in s.talk.desk.sheet()
            assert "Nothing to add" not in str(s.news)

    play(tmp_path, act)


def test_its_last_message_stays_while_a_subagent_goes_on(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Build the login page.")
        await s.claude.before("t", "Agent", description="Build the login page")
        await s.claude.after("t", {"status": "async_launched", "agentId": "sub-1"})
        await s.claude.starts("sub-1")
        await s.is_done("A subagent builds it. Shall it use the staging config?")
        await s.claude.before("a", "Read", agent="sub-1", file_path="/r/routes.py")
        assert "Shall it use the staging config?" in s.talk.desk.work()
        assert "reading routes.py" in s.talk.desk.work()

    play(tmp_path, act)


def test_whoever_asks_while_a_subagent_wants_a_click_hears_once_more_for_what(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await s.type("Have a subagent push it.")
        await s.claude.before("a", "Bash", agent="sub-1", command="git push")
        push = s.claude.permit("a", "Bash", agent="sub-1", command="git push")
        asked = asyncio.create_task(push)
        await until(lambda: s.news)
        waits = await s.hears_news()
        await s.tell("Are we there yet?")
        await until(lambda: s.news)
        assert await s.hears_news() == waits, "the agent does not know of that"
        await s.tell("And now?")
        await s.wait(1)
        assert not s.news, "it stands on the page"
        await s.talk.told({"type": "click", "id": "a", "allowed": False})
        assert (await asked)["behavior"] == "deny"

    play(tmp_path, act)


def test_new_words_withdraw_an_action_and_its_reminder_without_a_click(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(talk, "ASKED_S", 0.0)

    async def act(s: Scene) -> None:
        await s.type("Push it.")
        assert await s.claude.before("a", "Bash", command="git push") == {}
        asked = asyncio.create_task(s.claude.permit("a", "Bash", command="git push"))
        await until(lambda: s.news)
        assert "a" in s.talk.desk.needs and "a" in s.talk._waits
        await s.type("Don't push yet.")
        assert not s.talk.desk.needs and "a" not in s.talk._waits
        assert not s.news and not s.talk.agent.preview("a")
        assert (await asked)["behavior"] == "deny"
        assert s.talk.desk.steps["a"].state == "back"
        await s.wait(0.5)
        assert not s.news

    play(tmp_path, act)


def test_what_you_ask_about_a_call_before_you_allow_it_costs_no_second_click(
    tmp_path: Path,
) -> None:
    async def act(s: Scene) -> None:
        await s.type("Push it.")
        await s.claude.before("a", "Bash", command="git push")
        asked = asyncio.create_task(s.claude.permit("a", "Bash", command="git push"))
        await until(lambda: "agent.needs" in s.names)
        await s.say("What does it push?")
        await s.speaks("The branch.")
        await s.talk.told({"type": "click", "id": "a", "allowed": True})
        await until(lambda: "you.click" in s.names)
        await s.is_heard()
        assert (await asked)["behavior"] == "allow"

    play(tmp_path, act)


def test_the_talk_after_claude_code_has_ended(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.type("Run the tests.")
        s.claude._out.put_nowait(None)
        await until(lambda: "agent.done" in s.names)
        assert "has ended" in await s.hears_news()
        assert "working" not in s.talk.desk.work()
        await s.talk.told({"type": "type", "text": "Run them again."})

    play(tmp_path, act)


def test_a_rehearsal_is_a_talk_with_lines_from_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rehearse, "BLOCK_S", 0.004)
    monkeypatch.setattr(rehearse, "spoken", lambda *_: np.full(16000, 0.3, np.float32))
    monkeypatch.setattr(FakeVoice, "write", lambda *_: asyncio.sleep(0, "How is it going?"))
    lines = [
        {"say": "How is it going?", "after": "talk.open"},
        {"after": "voice.stop"},
    ]
    speaker = Rehearsal({"voice": "Samantha", "lines": lines}, echo=-20)
    tone = np.full(4800, 8000, "<i2").tobytes()

    async def act(s: Scene) -> None:
        async def answers() -> None:
            await until(lambda: "you.stop" in s.names)
            await s.voice.send({"type": "reply.started", "frame": 9})
            await s.voice.send({"type": "audio.segment", "id": "1"}, tone, tone)
            await asyncio.sleep(0.05)  # it falls behind
            await s.voice.send(tone, {"type": "audio.end", "id": "1"})
            await until(lambda: {"type": "playback.drained", "id": "1"} in s.voice.heard)
            await s.voice.send({"type": "reply.done", "frame": 40, "reason": "eos", "text": ""})

        s.talk.journal.note("talk.open")
        await asyncio.gather(answers(), speaker.hold(s.talk))

    play(tmp_path, act, speaker)
    speaker.save(tmp_path / "talk.wav")
    with wave.open(str(tmp_path / "talk.wav")) as file:
        assert (file.getnchannels(), file.getframerate()) == (2, 48000)
        both = np.frombuffer(file.readframes(file.getnframes()), "<i2").reshape(-1, 2)
    assert np.abs(both[:, 0]).max() > 9000, "you, on the left"
    sound = np.flatnonzero(both[:, 1] > 7900)
    assert len(sound) == 3 * 4800, "the voice, on the right"
    assert sound[-1] - sound[0] > 3 * 4800, "with the gap where its sound came late"
