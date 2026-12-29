"""Claude Code's events in the journal, and its calls at the floor."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk._errors import CLIConnectionError

from flatshare_talk import agent as module
from flatshare_talk.agent import (
    DOES,
    NOTHING,
    Agent,
    detail,
    runs_tests,
    title,
)
from flatshare_talk.asked import AGAIN, KNOWN_S, OLDER, UNHEARD
from flatshare_talk.desk import Desk
from flatshare_talk.floor import Floor
from flatshare_talk.journal import Journal
from flatshare_talk.line import Said

from .fakes import FakeClaude, until

PUSH = "Don't push until I've looked at it."


class Scene:
    def __init__(self, repo: Path, *, local: bool = False) -> None:
        self.passed = 0.0
        """The time that has gone by without anybody waiting for it."""
        self.journal = Journal(clock=lambda: time.monotonic() + self.passed)
        self.claude, self.floor = FakeClaude(), Floor()
        self.heard = True
        """You had heard its question whenever you say something."""
        self.agent = Agent(
            repo,
            self.journal,
            self.floor,
            heard=lambda said: self.heard,
            local=local,
            transport=self.claude,
            cli_path="/usr/bin/true",
        )

    async def sends(self, text: str, turn: int = 0, *, since: float | None = None) -> None:
        """You have said something for the agent."""
        now = self.journal.now()
        await self.agent.send(Said(turn, text, now if since is None else since, now))

    @property
    def read(self) -> str:
        """What it has got to read last."""
        return self.claude.messages[-1]["message"]["content"]

    async def works(self, text: str = "Run the tests.") -> None:
        """You have given it something to do, and it has read that."""
        await self.sends(text)
        self.claude.reads()
        await until(lambda: not self.floor.unread)

    async def overhears(self, text: str, answer: str = "Okay.") -> None:
        """The voice keeps something to itself."""
        now = self.journal.now()
        await self.agent.overhear(Said(7, text, now, now), answer)

    def prints(self, task: str, text: str) -> Path:
        """A command that has run for three seconds: Claude Code names its task, and keeps what it
        prints in a file."""
        file = self.agent._scratch / f"claude-501/-r/session-1/tasks/{task}.output"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        return file

    async def is_done(self, text: str = "", **more: Any) -> None:
        turns = self.names().count("agent.done")
        self.claude.ends(text, **more)
        await until(lambda: self.names().count("agent.done") == turns + 1)

    def noted(self, *names: str) -> list[dict[str, Any]]:
        """The journal's events of these names, without their times."""
        return [
            {k: v for k, v in e.items() if k not in ("t", "since", "at")}
            for e in self.journal.events
            if e["event"] in names or not names
        ]

    def names(self) -> list[str]:
        return [e["event"] for e in self.journal.events]


@asynccontextmanager
async def scene(repo: Path, *, local: bool = False) -> AsyncIterator[Scene]:
    s = Scene(repo, local=local)
    await s.agent.start()
    try:
        yield s
    finally:
        await s.agent.close()


@pytest.mark.parametrize(("language", "name"), [("en", "English"), ("zh", "Chinese")])
def test_it_is_told_in_which_language_the_talk_begins(
    tmp_path: Path, language: str, name: str
) -> None:
    agent = Agent(tmp_path, Journal(), Floor(), language=language, transport=FakeClaude())
    prompt = agent._client.options.system_prompt
    assert f"by voice while you work, at first in {name}." in prompt["append"]


def play(repo: Path, act: Callable[[Scene], Awaitable[None]], *, local: bool = False) -> None:
    async def whole() -> None:
        async with asyncio.timeout(30), scene(repo, local=local) as s:
            await act(s)

    asyncio.run(whole())


@pytest.mark.parametrize("local", [True, False])
def test_the_local_prompt_limits_tools_but_grants_none(tmp_path: Path, local: bool) -> None:
    agent = Agent(tmp_path, Journal(), Floor(), local=local, transport=FakeClaude())
    options = agent._client.options
    assert options.tools == (["Bash", "Read", "Edit", "Write", "Glob", "Grep"] if local else None)
    assert not options.allowed_tools
    assert bool(options.can_use_tool)
    assert ("documented command" in options.system_prompt["append"]) is local
    assert ("Preserve existing data" in options.system_prompt["append"]) is local
    assert ("note beside a step" in options.system_prompt["append"]) is not local


def test_local_mode_cannot_fall_back_to_the_sdks_unsupervised_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    with pytest.raises(FileNotFoundError, match="supervised Claude Code"):
        Agent(tmp_path, Journal(), Floor(), local=True)


# Your words


@pytest.mark.parametrize(
    "text", ["How's it going? Don't touch the database yet.", "进度怎么样了？先别动数据库。"]
)
def test_the_local_agent_reads_the_whole_turn_even_if_the_voice_answers(
    tmp_path: Path, text: str
) -> None:
    async def act(s: Scene) -> None:
        desk = Desk()
        s.journal.read(desk.read)
        await s.works()
        s.floor.speaks()
        call = asyncio.create_task(s.claude.before("a", "Bash", command="make migrate"))
        await until(lambda: "step.wait" in s.names())
        s.journal.note("voice.start", reply=1, turn=7)
        s.journal.note("voice.text", reply=1, text="Two failed.")
        await s.overhears(text, "Two failed.")
        s.floor.settles()
        assert (await call)["permissionDecision"] == "deny"
        assert s.read == text and s.floor.unread and "words.aside" not in s.names()
        assert s.claude.messages[-1]["message"]["role"] == "user"
        s.claude.reads()
        await until(lambda: not s.floor.unread)
        assert len(s.noted("words.read")) == len(s.noted("words.send")) == 2
        assert desk.task[-1].read and desk.task[-1].text == text
        assert "Two failed." in [line.text for line in desk.lines]
        for news in (True, False):
            assert text in desk.sheet(news) and "Two failed." not in desk.sheet(news)

    play(tmp_path, act, local=True)


def test_words_reach_the_agent_now_and_are_unread_until_it_says_so(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.sends("Don't touch the database yet.", 3, since=-2.0)
        [message] = s.claude.messages
        assert message["message"]["content"] == "Don't touch the database yet."
        # What lets a running command go on in the background while the agent reads.
        assert (message["priority"], message["origin"]) == ("now", {"kind": "human"})
        assert message["uuid"]
        assert s.floor.unread
        s.claude.reads()
        await until(lambda: not s.floor.unread)
        assert s.journal.events[0]["since"] == -2.0 < s.journal.events[0]["at"]
        assert s.noted() == [
            {
                "event": "words.send",
                "id": 1,
                "turn": 3,
                "text": "Don't touch the database yet.",
                "by": "voice",
            },
            {"event": "words.read", "id": 1},
        ]

    play(tmp_path, act)


def test_words_that_it_never_says_it_has_read(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        now = [100.0]
        s.floor._clock = lambda: now[0]
        await s.sends("Run the tests.")
        await s.is_done("They run.", user_message_uuids=[s.claude.messages[0]["uuid"]])
        assert s.names() == ["words.send", "words.read", "agent.done"], "its result names them"
        await s.sends("My key is 1234.")  # a hook of yours drops this, and nobody says so
        await s.is_done("I have started.")
        assert s.noted("agent.done")[-1]["more"], "it may be about to read them"
        now[0] += s.floor.longest_s + 1
        await s.is_done("All is tidy.")
        assert not s.noted("agent.done")[-1]["more"]
        assert [e["id"] for e in s.noted("words.read")] == [1]

    play(tmp_path, act)


@pytest.mark.parametrize(("local", "session"), [(False, "one"), (True, "one"), (True, "")])
def test_words_for_an_agent_that_has_ended(tmp_path: Path, local: bool, session: str) -> None:
    async def act(s: Scene) -> None:
        async def write(_: str) -> None:  # as the SDK's own transport does
            raise CLIConnectionError("Cannot write to terminated process (exit code: 1)")

        s.agent.session = session
        s.claude._out.put_nowait(None)
        await until(lambda: s.noted("agent.done"))
        s.claude.write = write  # type: ignore[method-assign]
        await s.sends("Run the tests.")
        await s.agent.stop()
        done = s.noted("agent.done")
        assert len(done) == 3 and not any(e["ok"] for e in done)
        assert "has ended" in done[1]["text"]
        if local:
            assert "--continue" not in done[1]["text"]
            if session:
                assert "--local --resume one" in done[1]["text"]
                assert "FLATSHARE_NODE" in done[1]["text"]
            else:
                assert "--resume" not in done[1]["text"]
                assert "session" in done[1]["text"]
        else:
            assert "--continue" in done[1]["text"]

    play(tmp_path, act, local=local)


def test_nothing_goes_on_when_it_has_ended(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.is_done("The branch is ready. Shall I push it?")
        await s.claude.before("a", "Bash", command="make test")
        await s.claude.before("b", "Bash", command="git push")
        asked = asyncio.create_task(s.claude.permit("b", "Bash", command="git push"))
        await until(lambda: s.noted("agent.needs"))
        s.claude._out.put_nowait(None)
        await until(lambda: s.noted("step.back"))
        assert s.noted("step.stop") == [{"event": "step.stop", "id": "a", "ok": None}]
        assert s.noted("you.click")[0]["allowed"] is False
        assert s.names().count("agent.settle") == 1, "nor does it wait for an answer"
        asked.cancel()

    play(tmp_path, act)


# Its calls at the floor


def test_a_call_that_acts_is_turned_back_until_the_words_are_read(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.sends("Leave the database alone.")
        answer = await s.claude.before("a", "Bash", command="make migrate")
        assert answer["permissionDecision"] == "deny"
        assert "read them" in answer["permissionDecisionReason"].lower()
        assert await s.claude.before("b", "Read", file_path="/r/orders.py") == {}
        s.claude.reads()
        await until(lambda: not s.floor.unread)
        assert await s.claude.before("c", "Bash", command="make test") == {}
        assert [(e["event"], e["id"]) for e in s.noted("step.start", "step.back")] == [
            ("step.start", "a"),
            ("step.back", "a"),
            ("step.start", "b"),
            ("step.start", "c"),
        ]

    play(tmp_path, act)


@pytest.mark.parametrize(
    ("tool", "acts"),
    [
        ("Edit", True),
        ("Agent", True),
        ("Skill", True),
        ("Grep", False),
        ("ReadMcpResourceTool", False),
    ],
)
def test_a_call_that_acts_waits_while_you_speak(tmp_path: Path, tool: str, acts: bool) -> None:
    async def act(s: Scene) -> None:
        s.floor.speaks()
        call = asyncio.create_task(s.claude.before("a", tool))
        if acts:
            await until(lambda: "step.wait" in s.names())
            assert not call.done()
            s.floor.settles()
        assert await call == {}
        waits = ["step.start", "step.wait"] if acts else []
        assert s.names() == [*waits, "step.start"]

    play(tmp_path, act)


def test_a_call_that_is_withdrawn_while_it_waits(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        s.floor.speaks()  # "Stop."
        call = asyncio.create_task(s.claude.before("a", "Bash", command="make migrate"))
        await until(lambda: "step.wait" in s.names())
        [asked] = s.claude._replies
        s.claude.emit({"type": "control_cancel_request", "request_id": asked})
        await until(lambda: "step.back" in s.names())
        call.cancel()

    play(tmp_path, act)


@pytest.mark.parametrize("waits", [True, False])
def test_a_call_decided_on_without_an_aside_is_turned_back(tmp_path: Path, waits: bool) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        if waits:
            s.floor.speaks()
        else:  # it still thought about the call when you had spoken
            await s.overhears(PUSH)
        call = asyncio.create_task(s.claude.before("a", "Bash", command="git push"))
        if waits:
            await until(lambda: "step.wait" in s.names())
            await s.overhears(PUSH)
            s.floor.settles()
        answer = await call
        assert s.names()[-1] == "step.back"
        assert answer["permissionDecision"] == "deny"
        assert f"User: {PUSH}\nVoice assistant: Okay." in answer["permissionDecisionReason"]
        assert await s.claude.before("b", "Bash", command="git push") == {}, "it has reconsidered"

    play(tmp_path, act)


@pytest.mark.parametrize("how", ["with a call turned back", "with a result", "as a message"])
def test_every_call_of_a_message_is_older_than_the_news(tmp_path: Path, how: str) -> None:
    async def act(s: Scene) -> None:
        async def commits() -> dict[str, Any]:
            return await s.claude.makes("m1", "a", "Bash", command="git commit -am wip")

        await s.works()
        if how == "with a result":
            assert await commits() == {}
            await s.overhears(PUSH)
            assert PUSH in (await s.claude.after("a", {"stdout": ""}))["additionalContext"]
        elif how == "as a message":
            await s.sends(PUSH)
            assert (await commits())["permissionDecision"] == "deny"
            s.claude.reads()
            await until(lambda: not s.floor.unread)
        else:
            await s.overhears(PUSH)
            assert PUSH in (await commits())["permissionDecisionReason"]
        # The model has decided on both at once, and has read nothing in between.
        second = await s.claude.makes("m1", "b", "Bash", command="git push")
        assert second["permissionDecision"] == "deny"
        assert await s.claude.makes("m2", "c", "Bash", command="git status") == {}

    play(tmp_path, act)


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("outcome", ["wait", "withdraw", "cancel"])
def test_speech_after_a_click_turns_back_the_other_actions_of_the_message(
    tmp_path: Path, pending: bool, outcome: str
) -> None:
    async def act(s: Scene) -> None:
        async def ask(id: str, command: str) -> asyncio.Task[dict[str, Any]]:
            task = asyncio.create_task(s.claude.permit(id, "Bash", command=command))
            await until(lambda: id in s.agent._needs)
            return task

        await s.works("Commit and push.")
        assert await s.claude.makes("m1", "a", "Bash", command="git commit -am wip") == {}
        first = await ask("a", "git commit -am wip")
        if pending:
            assert await s.claude.makes("m1", "b", "Bash", command="git push") == {}
            second = await ask("b", "git push")
        s.floor.speaks()
        s.agent.clicked("a", True)
        await until(lambda: s.noted("step.wait"))
        if outcome == "cancel":
            request = next(iter(s.claude._replies))
            s.claude.emit({"type": "control_cancel_request", "request_id": request})
            await until(lambda: s.noted("step.back"))
            first.cancel()
        await s.overhears(PUSH)
        if outcome == "withdraw":
            s.agent._end_all(["a"])  # before the waiting callback wakes
        s.floor.settles()
        if outcome != "cancel":
            assert (await first)["behavior"] == "deny"
        s.claude.reads()
        await until(lambda: not s.floor.unread)

        if pending:
            await until(second.done, within=1)
            assert (await second)["message"] == module.TURNED_BACK
            assert not s.agent.preview("b")
        else:
            late = await s.claude.makes("m1", "b", "Bash", command="git push")
            assert late["permissionDecision"] == "deny"
        assert [step["id"] for step in s.noted("step.back")] == ["a", "b"]
        assert await s.claude.makes("m1", "r", "Read", file_path="README.md") == {}
        read = asyncio.create_task(s.claude.permit("r", "Read", file_path="README.md"))
        await until(lambda: "r" in s.agent._needs)
        s.agent.clicked("r", True)
        assert (await read)["behavior"] == "allow"
        assert await s.claude.makes("m2", "c", "Bash", command="git status") == {}
        fresh = await ask("c", "git status")
        s.agent.clicked("c", True)
        assert (await fresh)["behavior"] == "allow"

    play(tmp_path, act, local=True)


@pytest.mark.parametrize("when", ["before the card", "on the card", "at the click"])
def test_a_command_without_a_message_id_cannot_outlive_an_instruction(
    tmp_path: Path, when: str
) -> None:
    async def act(s: Scene) -> None:
        await s.works("Push.")
        assert await s.claude.makes(None, "a", "Bash", command="git push") == {}
        if when == "before the card":
            await s.works(PUSH)
        task = asyncio.create_task(s.claude.permit("a", "Bash", command="git push"))
        await until(lambda: "a" in s.agent._needs or task.done())
        if when != "before the card":
            assert s.agent.preview("a") == "git push"
            if when == "at the click":
                s.agent.clicked("a", True)
            await s.works(PUSH)
        s.agent.clicked("a", True)  # even a click in flight cannot revive it
        answer = await task
        assert answer["behavior"] == "deny" and answer["message"] == module.TURNED_BACK
        assert len(s.noted("agent.needs")) == int(when != "before the card")
        assert not s.agent._needs and not s.agent._open

    play(tmp_path, act, local=True)


def test_new_words_leave_a_pending_read_and_a_subagents_request_alone(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works("Look at the changes.")
        await s.claude.starts("sub-1")
        assert await s.claude.makes(None, "r", "Read", file_path="README.md") == {}
        assert await s.claude.makes("sub", "s", "Bash", agent="sub-1", command="git diff") == {}
        read = asyncio.create_task(s.claude.permit("r", "Read", file_path="README.md"))
        sub = asyncio.create_task(s.claude.permit("s", "Bash", agent="sub-1", command="git diff"))
        await until(lambda: len(s.agent._needs) == 2)
        await s.works(PUSH)
        assert set(s.agent._needs) == {"r", "s"}
        s.agent.clicked("r", True)
        s.agent.clicked("s", False)
        assert (await read)["behavior"] == "allow"
        assert (await sub)["message"] == "The user does not allow this."

    play(tmp_path, act)


def test_a_late_permission_request_does_not_show_an_obsolete_command(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works("Push.")
        assert await s.claude.makes("m1", "a", "Bash", command="git push") == {}
        await s.works(PUSH)
        request = asyncio.create_task(s.claude.permit("a", "Bash", command="git push"))
        await until(lambda: request.done() or s.noted("agent.needs"))
        assert not s.noted("agent.needs")
        assert (await request)["behavior"] == "deny"
        assert s.noted("step.back") == [{"event": "step.back", "id": "a"}]

    play(tmp_path, act, local=True)


@pytest.mark.parametrize("first", ["message", "tool", "anonymous tool", "tool without reply"])
def test_a_streamed_decision_predates_an_instruction_even_before_the_hook(
    tmp_path: Path, first: str
) -> None:
    async def act(s: Scene) -> None:
        await s.works("Run the migration.")
        if first == "message":
            event = {"type": "message_start", "message": {"id": "m1"}}
        else:
            event = {
                "type": "content_block_start",
                "content_block": {"type": "tool_use", "id": "a", "name": "Bash", "input": {}},
            }
        s.claude.emit(
            {"type": "stream_event", "uuid": "u", "session_id": "session-1", "event": event}
        )
        s.claude.says("Let me check.")
        await until(lambda: s.noted("agent.say"))
        assert not s.agent._open and not s.noted("step.start", "agent.needs")
        await s.works("Leave the database alone.")
        if first == "tool without reply":
            old = await s.claude.before("a", "Bash", command="make migrate")
        else:
            message = None if first == "anonymous tool" else "m1"
            old = await s.claude.makes(message, "a", "Bash", command="make migrate")
        assert old.get("permissionDecision") == "deny"
        assert not s.noted("agent.needs")
        assert await s.claude.makes("m2", "b", "Bash", command="make test") == {}
        fresh = asyncio.create_task(s.claude.permit("b", "Bash", command="make test"))
        await until(lambda: "b" in s.agent._needs)
        s.agent.clicked("b", True)
        assert (await fresh)["behavior"] == "allow"

    play(tmp_path, act, local=True)


def test_streamed_calls_share_only_their_own_model_message(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        def stream(event: dict[str, Any], parent: str | None = None) -> None:
            s.agent._take(module.StreamEvent("u", "session-1", event, parent))

        def tool(id: str, parent: str | None = None) -> None:
            stream(
                {"type": "content_block_start", "content_block": {"type": "tool_use", "id": id}},
                parent,
            )

        await s.works("Commit and push.")
        stream({"type": "message_start", "message": {"id": "m1"}})
        tool("a")
        assert await s.claude.makes(None, "a", "Read", file_path="README.md") == {}
        await s.overhears(PUSH)
        assert PUSH in (await s.claude.after("a", {}))["additionalContext"]
        stream({"type": "message_start", "message": {"id": "m2"}}, "parent")
        tool("b")
        tool("sub", "parent")
        assert s.agent._minutes.older("", "b")
        assert not s.agent._minutes.older("", "sub")
        denied = await s.claude.before("b", "Bash", command="git push")
        assert denied["permissionDecision"] == "deny"

        stream({"type": "message_stop"})
        tool("c")
        assert await s.claude.before("c", "Bash", command="git status") == {}
        stream({"type": "message_start", "message": {"id": "m1"}})
        stream({"type": "message_start", "message": {}})
        tool("d")
        assert await s.claude.before("d", "Bash", command="git diff") == {}

    play(tmp_path, act)


@pytest.mark.parametrize("message", ["first", None])
def test_a_late_message_cannot_revive_an_action_or_leave_its_sibling_on_the_page(
    tmp_path: Path, message: str | None
) -> None:
    async def act(s: Scene) -> None:
        await s.works("Commit and push.")
        assert await s.claude.before("a", "Bash", command="git commit") == {}
        await s.works(PUSH)
        assert await s.claude.before("b", "Bash", command="git push") == {}
        sibling = asyncio.create_task(s.claude.permit("b", "Bash", command="git push"))
        await until(lambda: "b" in s.agent._needs)

        # The control requests got ahead of the model message in the SDK.
        calls = [
            {"type": "tool_use", "id": id, "name": "Bash", "input": {"command": command}}
            for id, command in (("a", "git commit"), ("b", "git push"))
        ]
        reply = {"model": "claude-test", "content": calls}
        if message:
            reply["id"] = message
        s.claude.emit({"type": "assistant", "message": reply, "parent_tool_use_id": None})
        s.claude.says("I proposed both together.")
        await until(lambda: s.noted("agent.say"))
        late = asyncio.create_task(s.claude.permit("a", "Bash", command="git commit"))
        await until(lambda: late.done() or "a" in s.agent._needs)
        s.agent.clicked("a", True)
        decision = await late
        assert decision["behavior"] == "deny" and decision["message"] == module.TURNED_BACK
        await until(sibling.done, within=1)
        assert (await sibling)["message"] == module.TURNED_BACK
        assert [e["id"] for e in s.noted("agent.needs")] == ["b"]
        assert not s.agent._needs and not s.agent._open

    play(tmp_path, act, local=True)


@pytest.mark.parametrize("how", ["result", "proposal"])
def test_news_at_a_tool_closes_the_other_actions_of_its_message(tmp_path: Path, how: str) -> None:
    async def act(s: Scene) -> None:
        await s.works("Commit and push.")
        assert await s.claude.makes("m", "a", "Bash", command="git push") == {}
        pending = asyncio.create_task(s.claude.permit("a", "Bash", command="git push"))
        await until(lambda: "a" in s.agent._needs)
        if how == "result":
            assert await s.claude.makes("m", "b", "Read", file_path="README.md") == {}
        await s.overhears(PUSH)
        if how == "result":
            assert PUSH in (await s.claude.after("b", {}))["additionalContext"]
        else:
            response = await s.claude.makes("m", "b", "Bash", command="git commit")
            assert PUSH in response["permissionDecisionReason"]
        await until(pending.done, within=1)
        assert (await pending)["message"] == module.TURNED_BACK
        assert not s.agent._needs

    play(tmp_path, act)


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("decision", ["allow", "deny", "withdraw"])
def test_an_approved_read_can_continue_while_you_give_an_instruction(
    tmp_path: Path, local: bool, decision: str
) -> None:
    async def act(s: Scene) -> None:
        await s.works("Read the instructions.")
        assert await s.claude.before("r", "Read", file_path="README.md") == {}
        read = asyncio.create_task(s.claude.permit("r", "Read", file_path="README.md"))
        await until(lambda: "r" in s.agent._needs)
        s.floor.speaks()
        s.agent.clicked("r", decision != "deny")
        if decision == "withdraw":
            s.agent._end_all(["r"])
        await until(lambda: s.noted("you.click"))
        await s.works(PUSH)
        s.floor.settles()
        assert (await read)["behavior"] == ("allow" if decision == "allow" else "deny")
        assert not s.noted("step.wait")
        assert bool(s.noted("step.back")) == (decision != "allow")

    play(tmp_path, act, local=local)


def test_a_subagent_learns_what_was_said_by_itself(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        async def calls(message: str, id: str, command: str) -> dict[str, Any]:
            return await s.claude.makes(message, id, "Bash", agent="sub-1", command=command)

        await s.works("Fix the failing tests.")
        assert await s.claude.makes("m1", "t", "Agent", description="Fix the tests") == {}
        assert "User: Fix the failing tests." in await s.claude.starts("sub-1")
        assert await calls("n1", "s1", "make test") == {}
        await s.overhears(PUSH)
        await s.sends("Don't touch the database yet.")
        s.claude.reads()  # the agent has read that, and its subagent has not
        await until(lambda: not s.floor.unread)
        first, second = await calls("n2", "s2", "make migrate"), await calls("n2", "s3", "git push")
        assert PUSH in first["permissionDecisionReason"]
        assert "User: Don't touch the database yet." in first["permissionDecisionReason"]
        assert second["permissionDecision"] == "deny"
        assert await calls("n3", "s4", "git diff") == {}
        await s.overhears("Is it slow?", "I'll ask it.")
        told = await s.claude.after("s4", {"stdout": ""}, agent="sub-1")
        assert "Is it slow?" in told["additionalContext"]
        told = await s.claude.after("t", {"status": "completed"})
        assert "Is it slow?" in told["additionalContext"], "the agent has yet to know"
        assert PUSH not in told["additionalContext"]

    play(tmp_path, act)


def test_a_subagent_waits_for_your_second_sentence_too(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        async def calls(message: str, id: str, command: str) -> dict[str, Any]:
            return await s.claude.makes(message, id, "Bash", agent="sub-1", command=command)

        await s.works("Fix the failing tests.")
        await s.claude.starts("sub-1")
        assert await calls("n1", "s1", "make test") == {}
        s.floor.speaks()
        await s.sends("Skip the slow tests.")  # it is on its way to the agent
        told = await s.claude.after("s1", {"stdout": ""}, agent="sub-1")
        assert "Skip the slow tests." in told["additionalContext"]
        call = asyncio.create_task(calls("n2", "s2", "make migrate"))
        await until(lambda: "step.wait" in s.names())  # you speak on, and nobody knows of what
        await s.overhears("And leave the database alone.")
        s.floor.settles()
        assert "database" in (await call)["permissionDecisionReason"]

    play(tmp_path, act)


# What the voice has kept


def test_an_aside_reaches_the_agent_with_its_next_step(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        await s.claude.before("a", "Bash", command="make test")
        await s.overhears(PUSH, "Sure, I'll keep it quiet.")
        told = await s.claude.after("a", {"stdout": ""})
        assert (
            f"User: {PUSH}\nVoice assistant: Sure, I'll keep it quiet." in told["additionalContext"]
        )
        await s.claude.before("b", "Bash", command="make lint")
        assert not await s.claude.after("b", {"stdout": ""}), "it is told once"
        await s.overhears("What does idempotent mean?", "")
        assert len(s.claude.messages) == 1
        await s.sends("Now the linter.")
        content = s.claude.messages[1]["message"]["content"]
        assert content.startswith("Now the linter.\n\n(Said meanwhile")
        assert "User: What does idempotent mean?\nVoice assistant: (silent)" in content

    play(tmp_path, act)


def test_an_idle_agent_judges_whether_an_aside_leaves_it_something_to_do(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        async def asks(text: str, answer: str) -> None:
            count = len(s.claude.messages)
            await s.overhears(text, answer)
            assert len(s.claude.messages) == count + 1
            s.claude.reads()

        await asks("How's it going?", "All 20 tests pass.")
        s.claude.says("Let me look at the last run.")  # it may think aloud, and look first
        await s.claude.before("r", "Read", file_path="/r/README.md")
        await s.claude.after("r", {})
        s.claude.says(f"{NOTHING}.")
        s.claude.ends(f"{NOTHING}.")
        await until(lambda: not s.agent._turn)
        assert s.names() == ["words.aside"], "the voice was right, and you hear no more of it"

        # A command may be such a look too. Then you see it, and still hear nothing of its judgement.
        await asks("Is anything uncommitted?", "No.")
        await s.claude.before("g", "Bash", command="git status")
        await s.claude.after("g", {"stdout": ""})
        s.claude.says(f"{NOTHING}.")
        await s.is_done(f"{NOTHING}.")
        assert not s.noted("agent.say") and s.noted("agent.done")[0]["text"] == ""
        s.journal.events.clear()

        await asks("Run the tests.", "Okay, whenever you like.")
        await s.claude.before("a", "Bash", command="make test")
        assert s.noted("words.send", "words.read") == [
            {"event": "words.send", "id": 2, "turn": 7, "text": "Run the tests.", "by": "aside"},
            {"event": "words.read", "id": 2},
        ]
        assert s.names()[-1] == "step.start"
        await s.is_done("All 20 tests pass.")
        assert len(s.noted("words.send")) == 1, "it has taken that on once"

        await asks("What does idempotent mean?", "It means a very smart person.")
        s.claude.says("That doing it twice changes nothing more.")
        await s.is_done("That doing it twice changes nothing more.")
        assert s.noted("words.send")[-1]["text"] == "What does idempotent mean?"
        assert not s.noted("agent.say"), "its last message says it"

        await asks("Could somebody look at the migrations?", "Good question.")
        s.claude.says("A subagent can.")
        await s.claude.before("t", "Agent", description="Look at the migrations")
        assert s.names()[-4:] == ["words.send", "words.read", "agent.say", "step.start"]
        await s.is_done()

        await asks("Lint it.", "Okay.")
        count = len(s.noted("words.send"))
        await s.is_done("API Error: 529", ok=False)
        assert len(s.noted("words.send")) == count, "it has not come to judge"

    play(tmp_path, act)


def test_what_is_said_during_its_last_message_is_judged_when_that_has_ended(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        await s.overhears("Then run the linter too.", "Okay, sure.")
        await s.is_done("All 20 tests pass.")
        await until(lambda: len(s.claude.messages) == 2)
        assert "linter" in s.claude.messages[1]["message"]["content"]

    play(tmp_path, act)


def test_what_it_is_asked_during_a_turn_of_its_own_is_not_lost(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.overhears("How's it going?", "All 20 tests pass.")
        # The question crosses with a turn that ends, and you ask on.
        await s.is_done("The server has started.")
        await s.overhears("And the linter?", "It is quiet.")
        assert len(s.claude.messages) == 1, "one at a time"
        s.claude.reads()
        s.claude.ends(f"{NOTHING}.")
        await until(lambda: len(s.claude.messages) == 2)
        assert "linter" in s.claude.messages[1]["message"]["content"]
        assert len(s.noted("agent.done")) == 1

    play(tmp_path, act)


def test_a_turn_of_its_own_is_not_taken_for_its_judgement(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        await s.claude.before("a", "Bash", command="make test")
        await s.claude.after("a", {"stdout": "", "backgroundTaskId": "t1"})
        await s.is_done("They run.")
        await s.overhears("How's it going?", "Eleven have passed.")
        assert len(s.claude.messages) == 2, "it is asked, although a command runs"
        # The tests end in that moment, and it begins a turn about them before it reads the question.
        await s.claude.before("b", "Edit", file_path="/r/orders.py")
        assert len(s.noted("words.send")) == 1
        s.claude.reads()
        s.claude.says(NOTHING)
        s.claude.ends()
        await until(lambda: not s.agent._turn)
        assert not s.noted("agent.say")
        await s.overhears("And now?", "Twelve.")
        s.claude.reads()
        await until(lambda: s.agent._judges)
        await s.sends("Run the linter.")
        s.claude.reads()
        s.claude.says("I run it.")
        await until(lambda: s.noted("agent.say"))
        assert [e["text"] for e in s.noted("words.send")] == ["Run the tests.", "Run the linter."]

    play(tmp_path, act)


@pytest.mark.parametrize("does", ["a step", "a word"])
def test_a_turn_that_you_have_seen_begin_has_an_end(tmp_path: Path, does: str) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        await s.is_done("They run.")
        await s.overhears("How's it going?", "Eleven have passed.")
        # It begins a turn of its own, and reads the question about that in the middle of it.
        if does == "a step":
            await s.claude.before("b", "Edit", file_path="/r/orders.py")
            await s.claude.after("b", {})
        else:
            s.claude.says("The tests have ended.")
            await until(lambda: s.noted("agent.say"))
        s.claude.reads()
        s.claude.says(f"{NOTHING}.")
        await s.is_done(f"{NOTHING}.")
        assert s.noted("agent.done")[-1]["text"] == ""

    play(tmp_path, act)


def test_nobody_hears_that_there_is_nothing_to_add(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        await s.is_done("All 20 tests pass.")
        await s.overhears("How's it going?", "They pass.")
        s.claude.reads()
        await until(lambda: s.agent._judges)
        await s.sends("Run the linter.")  # before that turn has ended
        s.claude.says(f"{NOTHING}.")
        await s.is_done(f"{NOTHING}.")
        assert not s.noted("agent.say") and s.noted("agent.done")[-1]["text"] == ""

    play(tmp_path, act)


def test_what_it_wonders_about_as_it_works_is_for_itself(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        s.claude.says("Why is it empty? Let me look at the caller.")
        await until(lambda: s.noted("agent.say"))
        assert s.noted("agent.say")[0]["asks"] == "" and not s.agent._asked.open
        # Its answer to you may ask you something, and so may the end of its turn.
        await s.sends("Is the migration needed?")
        s.claude.reads()
        s.claude.says("Two tests need it. Shall I apply it?")
        await until(lambda: len(s.noted("agent.say")) == 2)
        answer = s.noted("agent.say")[1]
        assert (answer["to"], answer["asks"]) == (2, "Shall I apply it?")
        s.claude.says("Which file was it? I look.")
        await s.is_done("They need a column.")
        assert s.agent._asked.open == "Shall I apply it?", "whatever it writes then"
        assert [e["to"] for e in s.noted("agent.say")] == [0, 2, 0]
        await s.is_done("They need a column. Shall I add it?")
        assert s.noted("agent.done")[-1]["asks"] == s.agent._asked.open == "Shall I add it?"
        assert s.names().count("agent.settle") == 1

    play(tmp_path, act)


@pytest.mark.parametrize("goes_on", [True, False])
def test_its_last_message_may_ask_you_something_while_a_hook_of_yours_runs(
    tmp_path: Path, goes_on: bool
) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        s.claude.says("Which of them calls it?")
        await until(lambda: s.noted("agent.say"))
        if goes_on:
            await s.claude.before("r", "Read", file_path="/r/cart.py")
        s.passed += 5
        await s.sends("Also run the linter.")
        note = "" if goes_on else f"\n({UNHEARD.format(s=5)} {AGAIN})"
        assert s.read == f"Also run the linter.{note}"

    play(tmp_path, act)


def test_words_from_before_its_last_message_do_not_answer_that(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        before = s.journal.now()
        s.claude.says("Two tests fail.")
        await until(lambda: s.noted("agent.say"))
        await s.sends("Go on.", since=before)
        assert s.read == "Go on.", "that has asked nothing, and it works on"
        s.claude.reads()
        await s.is_done("Two tests need it. Shall I apply it?")
        await s.sends("Yes.", since=before)
        assert s.read == f"Yes.\n({OLDER} {AGAIN})" and "agent.settle" in s.names()
        s.claude.reads()
        s.passed += KNOWN_S
        await s.sends("Yes, apply it.")
        assert s.read == "Yes, apply it."
        s.claude.reads()
        # What the voice has kept waits until its turn has ended, with a question or without.
        now = s.journal.now()
        for report in ("Applied. Shall I push it?", "It is on main."):
            await s.agent.overhear(Said(7, "Go on.", now, now), "Sure.")
            await s.is_done(report)
            await until(lambda: "The voice assistant has kept this to itself" in s.read)
            assert f"User: Go on.\n({OLDER})\nVoice assistant: Sure." in s.read
            s.claude.reads()

    play(tmp_path, act)


def test_it_judges_whether_words_answer_a_question_that_you_have_not_heard(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        async def says(text: str) -> None:
            # At exactly KNOWN_S the message still counts as older (see test_asked).
            # Do not rely on a real millisecond elapsing between the two events.
            s.passed += KNOWN_S + 0.1
            await s.sends(text)
            s.claude.reads()

        s.heard = False
        await s.works()
        await s.is_done("It is done.")
        await says("Great, thank you.")
        assert s.read == "Great, thank you.", "it has asked nothing"
        await s.is_done("Two tests need it. Shall I apply it?")
        await says("Great, update the readme too.")
        assert s.read == f"Great, update the readme too.\n({UNHEARD.format(s=1)} {AGAIN})"
        assert "agent.settle" in s.names(), "it asks again if that was no answer"
        await s.is_done("The readme is up to date. Shall I apply the migration?")
        s.passed += 7
        await s.overhears("Great.", "Sure.")
        assert f"User: Great.\n({UNHEARD.format(s=7)})\nVoice assistant: Sure." in s.read

    play(tmp_path, act)


def test_a_question_is_over_when_the_agent_takes_on_what_the_voice_has_kept(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        await s.is_done("Two tests need it. Shall I apply it?")
        s.passed += KNOWN_S
        await s.overhears("Yes, apply it.", "Okay, I'll tell it.")
        s.claude.reads()
        await until(lambda: s.agent._judges)
        assert "agent.settle" not in s.names(), "that may be about something else"
        await s.claude.before("m", "Bash", command="make migrate")
        assert "agent.settle" in s.names()
        await s.claude.after("m", {"stdout": ""})
        s.claude.says("It is applied. Shall I push it?")
        await s.is_done("It is applied. Shall I push it?")
        assert s.noted("agent.done")[-1]["asks"] == "Shall I push it?"

    play(tmp_path, act)


def test_what_it_learns_beside_a_step_leaves_its_question_open(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        await s.sends("Is the migration needed?")
        s.claude.reads()
        s.claude.says("Two tests need it. Shall I apply it?")  # and it works on
        await until(lambda: s.agent._asked.open)
        s.passed += KNOWN_S
        await s.claude.before("a", "Bash", command="make lint")
        await s.overhears("Hold on, I want to look at it first.", "Okay.")
        told = await s.claude.after("a", {"stdout": ""})
        assert "User: Hold on" in told["additionalContext"]
        await s.is_done("The code is clean.")
        assert s.agent._asked.open == "Shall I apply it?" and "agent.settle" not in s.names()

    play(tmp_path, act)


# Its steps


def test_a_command_goes_from_its_start_through_its_output_to_its_end(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.claude.before("a", "Bash", command="pytest -v", description="Run the tests")
        s.claude.system(
            "task_started",
            task_id="t1",
            tool_use_id="a",
            task_type="local_bash",
            description="Run the tests",
        )
        s.prints("t1", "tests/a.py::test_x PASSED [ 50%]\n")
        await until(lambda: s.noted("step.print"))
        assert s.noted("step.print") == [
            {
                "event": "step.print",
                "id": "a",
                "text": "tests/a.py::test_x PASSED [ 50%]",
                "percent": 50,
                "passed": 1,
                "failed": 0,
                "names": [],
            }
        ]
        await s.claude.after("a", {"stdout": "", "stderr": ""})
        assert s.noted("step.stop") == [{"event": "step.stop", "id": "a", "ok": True}]
        await s.claude.before("b", "Bash", command="false")
        await s.claude.after("b", failed=True)
        assert s.noted("step.stop")[-1] == {"event": "step.stop", "id": "b", "ok": False}

    play(tmp_path, act)


@pytest.mark.parametrize("run", ["short", "in the foreground", "in the background"])
@pytest.mark.parametrize(
    ("last", "counts"), [("PASSED", (20, 0, [])), ("FAILED", (19, 1, ["test_19"]))]
)
def test_a_test_run_counts_to_its_last_line(
    tmp_path: Path, run: str, last: str, counts: tuple
) -> None:
    async def act(s: Scene) -> None:
        first = "".join(f"tests/a.py::test_{n} PASSED\n" for n in range(19))
        whole, failed = f"{first}tests/a.py::test_19 {last}\n", last == "FAILED"
        task = {"task_id": "t1", "tool_use_id": "a"}
        await s.claude.before("a", "Bash", command="pytest -v", description="Run the tests")
        if run != "short":
            s.claude.system("task_started", **task, task_type="local_bash", description="")
            s.prints("t1", first)
            await until(lambda: s.noted("step.print"))
            file = s.prints("t1", whole)
        if run == "in the foreground":
            file.unlink()  # as Claude Code does, before it says so
        if run == "in the background":
            await s.claude.after("a", {"stdout": "", "backgroundTaskId": "t1"})
            how = {"status": "failed" if failed else "completed", "output_file": "", "summary": ""}
            s.claude.system("task_notification", **task, **how)
        elif failed:
            await s.claude.after("a", f"Exit code 1\n{whole}", failed=True)
        else:
            await s.claude.after("a", {"stdout": whole, "stderr": ""})
        await until(lambda: s.noted("step.stop"))
        [*_, prints, stops] = s.noted("step.print", "step.stop")
        assert (prints["passed"], prints["failed"], prints["names"]) == counts
        assert stops["ok"] is not failed
        await asyncio.sleep(0)
        assert "follow" not in [task.get_name() for task in asyncio.all_tasks()]

    play(tmp_path, act)


LONG = [f"tests/a.py::test_{n:04} {'FAILED' if n % 400 == 9 else 'PASSED'}\n" for n in range(2000)]
TOTAL = "== 5 failed, 1995 passed in 41.40s ==\n"


@pytest.mark.parametrize("how", ["runs on", "passes", "fails at once", "says how many"])
def test_all_of_a_long_output_counts(tmp_path: Path, how: str) -> None:
    """Claude Code hands over the first 30,000 characters. Of an error it leaves out the middle too."""

    async def act(s: Scene) -> None:
        whole, kept = "".join(LONG) + TOTAL, "".join(LONG)[:30_000]
        error = (
            f"Exit code 1\n{kept[:5000]}\n\n... [20000 characters truncated] ...\n\n{kept[-5000:]}"
        )
        await s.claude.before("a", "Bash", command="pytest -v", description="Run the tests")
        if how == "runs on":
            task = {"task_id": "t1", "tool_use_id": "a", "task_type": "local_bash"}
            s.claude.system("task_started", **task, description="")
            s.prints("t1", "".join(LONG[:950]))
            await until(lambda: s.noted("step.print"))
            s.prints("t1", "".join(LONG)).unlink()  # and says no total, as `go test -v` does
        if how == "passes":
            file = tmp_path / "bash-1.txt"
            file.write_text(whole)
            await s.claude.after("a", {"stdout": kept, "persistedOutputPath": str(file)})
        elif how == "says how many":
            await s.claude.after("a", f"{error}\n{TOTAL}", failed=True)
        else:
            await s.claude.after("a", error, failed=True)
        counts = [(e["passed"], e["failed"]) for e in s.noted("step.print")][-1:]
        assert counts == ([] if how == "fails at once" else [(1995, 5)])

    play(tmp_path, act)


@pytest.mark.parametrize(
    ("first", "last", "field", "expected"),
    [
        ("...", "No tests collected", "passed", [3, 0]),
        ("collected 10 items\nsxX", "s", "percent", [30, 10]),
    ],
)
def test_a_command_can_erase_a_provisional_count(
    tmp_path: Path, first: str, last: str, field: str, expected: list[int]
) -> None:
    async def act(s: Scene) -> None:
        task = {"task_id": "t1", "tool_use_id": "a", "task_type": "local_bash", "description": ""}
        await s.claude.before("a", "Bash", command="pytest", description="Run the tests")
        s.claude.system("task_started", **task)
        s.prints("t1", first)
        await until(lambda: s.noted("step.print"))
        result = f"{first}\r{last}\n"
        s.prints("t1", result)
        await s.claude.after("a", result, failed=True)
        assert [e[field] for e in s.noted("step.print")] == expected

    play(tmp_path, act)


def test_what_a_command_prints_is_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "PRINT_EVERY_S", 0.01)

    async def act(s: Scene) -> None:
        task = {"task_id": "t1", "tool_use_id": "a", "task_type": "local_bash", "description": ""}
        await s.claude.before("a", "Bash", command="pytest -v", description="Run the tests")
        s.claude.system("task_started", **task)
        printed = ""
        for n in range(3):
            printed += f"tests/a.py::test_{n} FAILED\n"
            s.prints("t1", printed)
            await until(lambda n=n: len(s.noted("step.print")) == n + 1)
        assert [e["failed"] for e in s.noted("step.print")] == [1, 2, 3]
        await s.claude.after("a", printed, failed=True)
        assert s.noted("step.print")[-1]["failed"] == 3

    play(tmp_path, act)


@pytest.mark.parametrize(
    ("title", "command", "does"),
    [
        ("Run the tests", "make check", True),
        ("Check the cart", "uv run pytest -q", True),
        ("Check the cart", "npx vitest run", True),
        ("Check the cart", "bundle exec rspec", True),
        ("跑一下测试", "make", True),
        ("Build the site", "npm run build", False),
        ("Look up the latest version", "npm view react", False),
    ],
)
def test_check_marks_count_where_tests_run(title: str, command: str, does: bool) -> None:
    assert runs_tests({"title": title, "detail": command}) is does


def test_a_build_has_passed_no_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def act(s: Scene) -> None:
        result = {"stdout": "✓ 3 modules transformed.\n✓ built in 32ms\n"}
        await s.claude.before("a", "Bash", command="npm run build", description="Build the site")
        # Nobody reads a log of 16 MB either, while you talk.
        monkeypatch.setattr(module, "_counted", None)
        await s.claude.after("a", {**result, "persistedOutputPath": "/r/bash-1.txt"})
        assert s.noted("step.stop") and not s.noted("step.print")

    play(tmp_path, act)


@pytest.mark.parametrize("stopped", [True, False])
def test_a_command_moved_to_the_background_goes_on(tmp_path: Path, stopped: bool) -> None:
    async def act(s: Scene) -> None:
        await s.claude.before("a", "Bash", command="pytest", description="Run the tests")
        await s.sends("Which test failed?")
        s.claude.gives("a", "It goes on in the background")
        await s.claude.after("a", {"stdout": "", "backgroundTaskId": "t1"})
        s.claude.reads()
        s.claude.system("task_updated", task_id="t1", patch={"status": "running"})
        await s.is_done("test_discount. The rest still run.")
        assert not s.noted("step.stop"), "it runs on, though the turn has ended"
        assert s.noted("step.behind") == [{"event": "step.behind", "id": "a"}]
        if stopped:  # and then the other message may never come
            s.claude.system("task_updated", task_id="t1", patch={"status": "killed"})
        else:
            s.claude.system(
                "task_notification",
                task_id="t1",
                tool_use_id="a",
                status="completed",
                output_file="",
                summary="Run the tests",
            )
        await until(lambda: s.noted("step.stop"))
        assert s.noted("step.stop")[0]["ok"] is (None if stopped else True)
        await s.is_done("Two failed.")
        done = {"event": "agent.done", "ok": True, "text": "Two failed.", "asks": "", "more": False}
        assert s.noted("agent.done")[1] == done

    play(tmp_path, act)


def test_a_subagent_in_the_background_works_on(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works("Have a subagent run the tests.")
        await s.claude.before("t", "Agent", description="Run the tests")
        await s.claude.after("t", {"status": "async_launched", "agentId": "sub-1"})
        await s.claude.starts("sub-1")
        await s.claude.before("s1", "Bash", agent="sub-1", command="make test")
        await s.is_done("A subagent runs them.")
        assert not s.noted("step.stop")
        await s.claude.after("s1", {"stdout": ""}, agent="sub-1")
        s.claude.system(
            "task_notification",
            task_id="another",
            tool_use_id="t",
            status="completed",
            output_file="",
            summary="Run the tests",
        )
        await until(lambda: len(s.noted("step.stop")) == 2)

    play(tmp_path, act)


def test_what_a_subagent_was_at_ends_with_it(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.claude.before("t", "Agent", description="Run the tests")
        for id in ("s1", "s2"):
            await s.claude.before(id, "Bash", agent="sub-1", command="make test")
        await s.claude.after("s2", {"stdout": "", "backgroundTaskId": "t1"}, agent="sub-1")
        await s.agent.stop()
        # Claude Code tells of no result then, and of each task that ends.
        s.claude.system("task_updated", task_id="sub-1", patch={"status": "killed"})
        await until(lambda: s.noted("step.stop"))
        assert [(e["id"], e["ok"]) for e in s.noted("step.stop")] == [("s1", None)]
        s.claude.system("task_updated", task_id="t1", patch={"status": "killed"})
        await until(lambda: len(s.noted("step.stop")) == 2)
        assert {e["id"]: e["by"] for e in s.noted("step.start")} == {
            "t": "",
            "s1": "sub-1",
            "s2": "sub-1",
        }

    play(tmp_path, act)


def test_stop_ends_what_runs(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.claude.before("a", "Bash", command="make migrate")
        await s.agent.stop()
        assert s.claude.interrupts == 1
        await s.is_done(ok=False)  # the hook after an interrupted call never comes
        assert s.noted("step.stop") == [{"event": "step.stop", "id": "a", "ok": None}]

    play(tmp_path, act)


def test_stop_ends_what_runs_on_in_the_background(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        write, asked = s.claude.write, []

        async def writes(data: str) -> None:
            """It is slow, and answers when it has all three."""
            if '"stop_task"' not in data:
                return await write(data)
            asked.append(data)
            if len(asked) == 3:
                for one in asked:
                    await write(one)

        s.claude.write = writes  # type: ignore[method-assign]
        for id in ("t1", "t2", "t3"):
            await s.claude.before(id, "Bash", command="npm run dev")
            await s.claude.after(id, {"stdout": "", "backgroundTaskId": id})
        await s.is_done("They run.")
        s.claude.tasks = ["t1", "t3"]  # the second has ended, and the news of it is on its way
        await s.agent.stop()
        assert not s.claude.tasks
        assert len(s.noted("agent.done")) == 1, "and nobody says that Claude Code has ended"

    play(tmp_path, act)


def test_what_it_wrote_before_your_words_cut_it_off_is_no_result(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        await s.sends("Don't touch the database yet.")
        await s.is_done("I look at the migrations.", terminal_reason="aborted_streaming")
        assert s.noted("agent.done")[0]["text"] == ""

    play(tmp_path, act)


@pytest.mark.parametrize("allowed", [True, False])
def test_what_your_settings_leave_open_is_asked_of_you(tmp_path: Path, allowed: bool) -> None:
    async def act(s: Scene) -> None:
        given = {"command": "git push", "description": "Push the branch"}
        await s.claude.before("a", "Bash", **given)
        asked = asyncio.create_task(s.claude.permit("a", "Bash", **given))
        await until(lambda: s.noted("agent.needs"))
        assert s.noted("agent.needs") == [
            {"event": "agent.needs", "id": "a", "title": "Push the branch", "detail": "git push"}
        ]
        s.agent.clicked("b", True)  # another request's answer changes nothing
        s.agent.clicked("a", allowed)
        s.agent.clicked("a", not allowed)  # nor does a second one
        assert (await asked)["behavior"] == ("allow" if allowed else "deny")
        assert s.noted("you.click") == [{"event": "you.click", "id": "a", "allowed": allowed}]
        assert bool(s.noted("step.back")) is not allowed

    play(tmp_path, act)


@pytest.mark.parametrize(
    ("tool", "given"),
    [
        ("Bash", {"command": "echo " + "x" * 2100 + " && echo final"}),
        ("Bash", {"command": "make test", "description": "Run tests"}),
        ("Bash", {"command": "make test", "run_in_background": True}),
        ("Bash", {"command": "make test", "dangerouslyDisableSandbox": True}),
        ("Bash", {"command": "make test", "timeout": 60_000, "description": "Run tests"}),
        ("Edit", {"file_path": "note", "old_string": "a", "new_string": "a\nfinal"}),
        ("Write", {"file_path": "note", "content": "final"}),
        ("Read", {"file_path": "note", "pages": "2-3"}),
        ("Grep", {"pattern": "token", "path": "../final", "glob": "*.py"}),
        ("Glob", {"pattern": "*.py", "path": "../final"}),
    ],
)
def test_the_local_page_can_show_the_whole_proposal_only_while_it_waits(
    tmp_path: Path, tool: str, given: dict[str, Any]
) -> None:
    async def act(s: Scene) -> None:
        await s.claude.before("a", tool, **given)
        asked = asyncio.create_task(s.claude.permit("a", tool, **given))
        await until(lambda: s.noted("agent.needs"))
        preview = s.agent.preview("a")
        if tool == "Bash" and given.keys() <= {"command", "description"}:
            assert preview == given["command"]
        else:
            assert json.loads(preview) == given
        assert s.agent.preview("another") == ""
        assert "final" not in s.noted("agent.needs")[0]["detail"]
        s.agent.clicked("a", False)
        assert (await asked)["behavior"] == "deny"
        assert s.agent.preview("a") == ""

    play(tmp_path, act, local=True)


@pytest.mark.parametrize("fail_at", ["words.send", "words.read"])
@pytest.mark.parametrize("route", ["voice", "overheard", "key"])
def test_a_missed_log_entry_cannot_let_a_click_overtake_an_instruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str, route: str
) -> None:
    failed = []

    class Once:
        def write(self, line: str) -> None:
            event = json.loads(line)["event"]
            if event == fail_at and not failed:
                failed.append(event)
                raise OSError("out of space")

    async def act(s: Scene) -> None:
        desk = Desk()
        s.journal.read(desk.read)
        await s.works("Run the migration.")
        await s.claude.before("a", "Bash", command="python manage.py migrate")
        asked = asyncio.create_task(
            s.claude.permit("a", "Bash", command="python manage.py migrate")
        )
        await until(lambda: "a" in s.agent._needs)
        s.floor.speaks()
        s.agent.clicked("a", True)
        await until(lambda: s.noted("step.wait"))
        text = "Don't touch the database yet."
        with monkeypatch.context() as patch:
            patch.setattr(s.journal, "_file", Once())
            try:
                if route == "overheard":
                    await s.overhears(text)
                else:
                    now = s.journal.now()
                    await s.agent.send(Said(2, text, now, now), by=route)
            finally:
                s.floor.settles()
            assert s.read == text and s.floor.unread
            assert (await asked)["behavior"] == "deny"
            assert desk.steps["a"].state == "back" and not desk.needs
            assert s.noted("step.back", "step.stop") == [{"event": "step.back", "id": "a"}]
            s.claude.reads()
            await until(lambda: not s.floor.unread)
        assert failed == [fail_at] and s.journal.incomplete
        assert [e["id"] for e in s.noted("words.send")] == [1, 2]
        assert [e["id"] for e in s.noted("words.read")] == [1, 2]
        assert not s.noted("agent.done")

    play(tmp_path, act, local=True)


@pytest.mark.parametrize("fail_at", ["step.start", "step.wait"])
def test_an_unrecorded_start_cannot_leave_a_running_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: str
) -> None:
    class Full:
        def write(self, line: str) -> None:
            event = json.loads(line)["event"]
            if event in (fail_at, "step.back"):
                raise OSError(f"out of space at {event}")

    async def act(s: Scene) -> None:
        desk = Desk()
        s.journal.read(desk.read)
        if fail_at == "step.wait":
            s.floor.speaks()
        with monkeypatch.context() as patch:
            patch.setattr(s.journal, "_file", Full())
            with pytest.raises(OSError, match=f"out of space at {fail_at}"):
                await s.agent._before(
                    {
                        "tool_use_id": "a",
                        "tool_name": "Bash",
                        "tool_input": {"command": "make test"},
                    }
                )
        s.floor.settles()
        assert not s.agent._open and not desk.running
        assert s.noted("step.back", "step.stop") == [{"event": "step.back", "id": "a"}]
        assert desk.steps["a"].state == "back"

    play(tmp_path, act, local=True)


def test_a_failed_journal_write_does_not_leave_a_permission_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Full:
        def write(self, _: str) -> None:
            raise OSError("out of space")

    async def act(s: Scene) -> None:
        given = {"command": "make test"}
        await s.claude.before("a", "Bash", **given)
        with monkeypatch.context() as patch:
            patch.setattr(s.journal, "_file", Full())
            with pytest.raises(OSError, match="out of space"):
                await s.agent._permit("Bash", given, module.ToolPermissionContext(tool_use_id="a"))
        assert not s.agent.preview("a")
        assert not s.agent._open
        cards = s.noted("agent.needs", "you.click")
        assert not cards or cards[-1] == {"event": "you.click", "id": "a", "allowed": False}

    play(tmp_path, act, local=True)


def test_an_unrecorded_approval_closes_its_card_and_abandons_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Full:
        def write(self, _: str) -> None:
            raise OSError("out of space")

    async def act(s: Scene) -> None:
        events = []
        s.journal.read(lambda event: events.append(event["event"]))
        given = {"command": "make test"}
        await s.claude.before("a", "Bash", **given)
        asked = asyncio.create_task(
            s.agent._permit("Bash", given, module.ToolPermissionContext(tool_use_id="a"))
        )
        await until(lambda: "agent.needs" in events)
        with monkeypatch.context() as patch:
            patch.setattr(s.journal, "_file", Full())
            s.agent.clicked("a", True)
            with pytest.raises(OSError, match="out of space"):
                await asked
        assert events[-2:] == ["you.click", "step.back"]
        assert not s.agent._open and not s.agent.preview("a")

    play(tmp_path, act, local=True)


@pytest.mark.parametrize("unread", [False, True])
def test_a_click_does_not_renew_the_same_calls_wait_for_speech(
    tmp_path: Path, unread: bool
) -> None:
    async def act(s: Scene) -> None:
        now = 0.0
        s.floor._clock = lambda: now
        s.floor.speaks()
        action = asyncio.create_task(s.claude.before("a", "Bash", command="git push"))
        await until(lambda: s.noted("step.wait"))
        now += s.floor.longest_s
        s.floor.settles()
        assert await action == {}
        click = asyncio.create_task(s.claude.permit("a", "Bash", command="git push"))
        await until(lambda: "a" in s.agent._needs)
        s.floor.speaks()
        if unread:
            await s.sends(PUSH)
        s.agent.clicked("a", True)
        result = await asyncio.wait_for(click, timeout=2)
        assert result["behavior"] == ("deny" if unread else "allow")

    play(tmp_path, act, local=True)


def test_an_ended_local_call_cannot_be_approved_later(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.works()
        s.floor.speaks()
        action = asyncio.create_task(s.claude.before("a", "Bash", command="make test"))
        await until(lambda: "step.wait" in s.names())
        await s.is_done()
        s.floor.settles()
        assert (await action)["permissionDecision"] == "deny"
        late = asyncio.create_task(s.claude.permit("a", "Bash", command="make test"))
        await until(lambda: late.done() or "a" in s.agent._needs)
        s.agent.clicked("a", True)
        assert (await late)["behavior"] == "deny" and not s.noted("agent.needs")
        assert s.noted("step.back", "step.stop") == [{"event": "step.back", "id": "a"}]

    play(tmp_path, act, local=True)


@pytest.mark.parametrize("outcome", ["run", "reconsider", "withdraw", "ended", "on click"])
def test_an_approved_command_waiting_for_speech_is_not_running(
    tmp_path: Path, outcome: str
) -> None:
    async def act(s: Scene) -> None:
        desk = Desk()
        s.journal.read(desk.read)
        await s.works("Run the tests.")
        await s.claude.before("a", "Bash", command="make test")
        asked = asyncio.create_task(s.claude.permit("a", "Bash", command="make test"))
        await until(lambda: "a" in s.agent._needs)
        s.floor.speaks()
        s.agent.clicked("a", True)
        if outcome == "on click":
            s.agent._end_all(["a"])
            s.floor.settles()
            assert (await asked)["behavior"] == "deny"
            assert s.noted("step.back", "step.stop") == [{"event": "step.back", "id": "a"}]
            return
        await until(lambda: s.noted("you.click"))
        assert not desk.needs and not asked.done()
        assert desk.steps["a"].state == "waits" and not desk._runs
        assert s.names()[-1] == "step.wait"
        if outcome == "reconsider":
            await s.sends("Stop.")
        elif outcome == "withdraw":
            s.agent._end_all(["a"])
        elif outcome == "ended":
            await s.claude.after("a", failed=True)
        s.floor.settles()
        result = await asked
        if outcome == "run":
            assert result["behavior"] == "allow" and desk.steps["a"].state == "runs"
            first, resumed = s.noted("step.start")
            assert resumed == first
            await s.claude.after("a", {})
        else:
            assert result["behavior"] == "deny" and not desk._runs
            assert len(s.noted("step.start")) == 1
            assert s.noted("step.back", "step.stop") == [{"event": "step.back", "id": "a"}]
            assert desk.steps["a"].state == "back"

    play(tmp_path, act, local=True)


@pytest.mark.parametrize("voice", ["passes it on", "keeps it"])
def test_a_permission_does_not_overtake_what_you_say(tmp_path: Path, voice: str) -> None:
    async def act(s: Scene) -> None:
        async def asks(id: str) -> asyncio.Task[dict[str, Any]]:
            await s.claude.before(id, "Bash", command="git push origin main")
            asked = s.claude.permit(id, "Bash", command="git push origin main")
            task = asyncio.create_task(asked)
            await until(lambda: id in s.agent._needs)
            return task

        text = "Not to main, push it to a branch."
        await s.works("Push it.")
        asked = await asks("a")
        s.floor.speaks()
        s.agent.clicked("a", True)
        await until(lambda: s.noted("you.click"))
        assert not asked.done()
        if voice == "passes it on":
            await s.sends(text)
        else:
            await s.overhears(text)
        s.floor.settles()
        answer = await asked
        assert answer["behavior"] == "deny" and s.names()[-1] == "step.back"
        assert voice == "passes it on" or text in answer["message"]
        # What the voice has kept before you allow it does not cost you a second click.
        s.claude.reads()
        await until(lambda: not s.floor.unread)
        asked = await asks("b")
        await s.overhears("What does it push?", "The branch.")
        s.agent.clicked("b", True)
        assert (await asked)["behavior"] == "allow"
        assert "What does it push?" in (await s.claude.after("b", {}))["additionalContext"]

    play(tmp_path, act)


def test_a_look_up_that_is_turned_back_was_no_step(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.overhears("What does idempotent mean?", "I am not sure.")
        s.claude.reads()
        await until(lambda: s.agent._judges)
        assert await s.claude.before("w", "WebSearch", query="idempotent") == {}
        asked = asyncio.create_task(s.claude.permit("w", "WebSearch", query="idempotent"))
        await until(lambda: "w" in s.agent._needs)
        s.floor.speaks()
        s.agent.clicked("w", True)
        await until(lambda: s.noted("you.click"))
        await s.overhears("In mathematics, I mean.")
        s.floor.settles()
        assert (await asked)["behavior"] == "deny"
        assert not [name for name in s.names() if name.startswith("step")]

    play(tmp_path, act)


def test_a_permission_that_the_agent_no_longer_waits_for_is_not_asked_any_more(
    tmp_path: Path,
) -> None:
    async def act(s: Scene) -> None:
        asked = []
        for id, agent in (("a", ""), ("s", "sub-1")):
            await s.claude.before(id, "Bash", agent=agent, command="git push")
            asked.append(asyncio.create_task(s.claude.permit(id, "Bash", agent=agent)))
            await until(lambda id=id: id in s.agent._needs)
        await s.is_done()  # its turn is interrupted, and the subagent goes on in the background
        assert (await asked[0])["behavior"] == "deny"
        assert [e["id"] for e in s.noted("you.click")] == ["a"] and not asked[1].done()
        # You say something else, and Claude Code withdraws the request.
        s.claude.emit({"type": "control_cancel_request", "request_id": [*s.claude._replies][-1]})
        await until(lambda: len(s.noted("you.click")) == 2)
        asked[1].cancel()
        assert [e["id"] for e in s.noted("step.back")] == ["a", "s"] and not s.noted("step.stop")

    play(tmp_path, act)


def test_a_call_that_your_settings_refuse_has_ended(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        await s.claude.before("a", "Bash", command="git push")
        s.claude.gives("a", "Permission denied", ok=False)  # no tool has run, and no hook tells
        await until(lambda: s.noted("step.stop"))

    play(tmp_path, act)


def test_what_it_writes_is_kept_and_a_program_that_dies_is_told(tmp_path: Path) -> None:
    async def act(s: Scene) -> None:
        s.claude.system("init", model="claude-test", tools=[])
        s.claude.system("task_started", task_id="a message with half of its fields")
        s.claude.says("The rounding is wrong in orders.py.")
        await until(lambda: s.noted("agent.say"))
        assert (s.agent.model, s.agent.session) == ("claude-test", "session-1")
        assert s.noted("agent.say")[0]["text"] == "The rounding is wrong in orders.py."
        s.claude._out.put_nowait(None)
        await until(lambda: s.noted("agent.done"))
        assert s.noted("agent.done")[0]["ok"] is False

    play(tmp_path, act)


PROGRAM = """\
#!{python}
import json, sys

def out(**message):
    print(json.dumps(message), flush=True)

for line in sys.stdin:
    message = json.loads(line)
    if message["type"] == "control_request":
        taken = {{"hook_on_failure_supported": True, "hooks_applied": True}}
        answer = {{"subtype": "success", "request_id": message["request_id"], "response": taken}}
        out(type="control_response", response=answer)
    elif message["type"] == "user":
        picture = [{{"type": "tool_result", "tool_use_id": "a", "content": "A" * 3_000_000}}]
        out(type="user", uuid="r", parent_tool_use_id=None, message={{"role": "user", "content": picture}})
        out(type="result", subtype="success", is_error=False, result="I have seen it.", session_id="s",
            duration_ms=1, duration_api_ms=1, num_turns=1)
"""


@pytest.mark.parametrize("local", [False, True])
def test_a_picture_does_not_end_the_talk(tmp_path: Path, local: bool) -> None:
    async def act() -> None:
        program = tmp_path / "claude"  # it gives out a picture that it has read on one line
        program.write_text(PROGRAM.format(python=sys.executable))
        program.chmod(0o700)
        journal = Journal()
        agent = Agent(tmp_path, journal, Floor(), local=local, cli_path=str(program))
        await agent.start()
        await agent.send(Said(0, "Look at the screenshot.", 0.0, 0.0))
        await until(lambda: "agent.done" in [e["event"] for e in journal.events], within=20)
        assert journal.events[-1]["text"] == "I have seen it."
        await agent.close()

    asyncio.run(act())


@pytest.mark.parametrize(
    ("tool", "given", "said"),
    [
        ("Bash", {"command": "make test\nmake lint"}, "make test"),
        ("Bash", {"command": "make test", "description": "Run the tests"}, "Run the tests"),
        ("Edit", {"file_path": "/r/src/orders.py"}, "Edit orders.py"),
        ("Grep", {"pattern": "discount"}, "Search for discount"),
        ("WebFetch", {"url": "https://www.sqlite.org/lang.html"}, "Read sqlite.org"),
        ("TaskStop", {"task_id": "b1"}, "Stop what runs in the background"),
        ("mcp__linear__create_issue", {"title": "x"}, "linear: create issue"),
        ("Bash", {"description": "x" * 200}, "x" * 79 + "…"),
    ],
)
def test_a_call_has_a_title_that_can_be_said(tool: str, given: dict[str, Any], said: str) -> None:
    assert title(tool, given) == said


def test_a_title_is_in_the_language_of_the_talk() -> None:
    assert title("Edit", {"file_path": "/r/src/orders.py"}, "zh") == "修改 orders.py"
    assert DOES["zh"].keys() == DOES["en"].keys()


def test_a_call_has_its_detail() -> None:
    assert detail({"command": "make test", "description": "Run the tests"}) == "make test"
    assert detail({"title": "x"}) == json.dumps({"title": "x"})
    assert detail({}) == ""
