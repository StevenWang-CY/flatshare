"""The agent: Claude Code, working in your repository while you talk.

It is the Claude Code that you have installed and signed in to, started through the Claude Agent SDK
with your settings and the project's. What you say reaches it as a message of yours that it must
read now: a command that runs meanwhile, a test run for one, moves to the background and goes on,
and the agent answers you about a second later. Its events go to the journal, and each call that
acts asks the floor first.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import shlex
import shutil
import tempfile
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    TERMINAL_TASK_STATUSES,
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolPermissionContext,
    ToolResultBlock,
    ToolUseBlock,
    Transport,
    UserMessage,
)
from claude_agent_sdk._errors import MessageParseError

from .asked import AGAIN, Asked
from .cues import ASKS
from .floor import Floor, Verdict, Wait
from .journal import Journal
from .line import Said
from .minutes import Minutes
from .printout import Growing, Printout

logger = logging.getLogger(__name__)

READS = frozenset(
    [
        "Read",
        "Grep",
        "Glob",
        "WebFetch",
        "WebSearch",
        "ToolSearch",
        "TodoWrite",
        "TaskCreate",
        "TaskUpdate",
        "TaskGet",
        "TaskList",
        "ListMcpResourcesTool",
        "ReadMcpResourceTool",
    ]
)
"""The tools that change nothing. Every other one acts: those of MCP servers, and sending off a
subagent, which then asks for each of its own calls."""

PRINT_EVERY_S = 1.0
TITLE_CHARS = 80

TURNED_BACK = (
    "Not run: the user has just spoken, and their words reach you next. Read them, then decide "
    "again whether to make this call."
)
RECONSIDER = """\
Not run: you have decided on this call without knowing what was said meanwhile.

{said}

If that bears on the call, heed it. If it does not, make the call again."""
MEANWHILE = """\
Said meanwhile, between the user and the voice assistant:

{said}

Heed it if it was meant for you. If not, go on without a word about it."""
JUDGE = """\
{said}

(The voice assistant has kept this to itself. If its answer is right and leaves nothing for you to \
do, write only: Nothing to add.{decides})"""
DECIDES = (
    " If they have decided your question, and nothing is left to do, write only: Question decided."
)
NOTHING, DECIDED = "Nothing to add", "Question decided"
ENDED = "Claude Code has ended. Start the talk again with --continue to go on."

ASIDES = """\
What it has answered by itself reaches you as a note beside a step's result. Heed what was meant for you, and \
write nothing about the rest. Its answers are right at that moment and soon out of date, so do not \
correct them."""
DIRECT = """\
You get each turn as a user message, even if the voice has already reported progress. Read the \
whole message. A question and a change of instructions may come together."""
GUIDANCE = """\
The user talks with you by voice while you work, at first in {language}. A voice assistant passes \
their words on to you, tells them what you write, and answers for you how far you are. {delivery}
- Their words come from speech recognition. Read past small mistakes, and ask when a name or a \
number matters.
- What they say while you work applies from then on. If they rule something out, leave it until \
they allow it again. If they ask something, answer it first, in a sentence or two, and go on.
- Between steps, write one short sentence when you have learned something or change course.
- Start your last message with one or two plain sentences that make sense when heard: what came \
out, and what is left to do. Put details below them.
- Ask a question as plain text in the last sentence of your message, and name the choices in it: \
"Shall I push it to main, or open a pull request?", 要我推到 main，还是开一个 PR？ The user hears that \
sentence without the list above it, so "Which one do you want?" and 你选哪一个？ tell them nothing.
- Write to the user in the language in which they speak, whatever your other instructions say \
about that: the assistant reads it to them, and speaks no other in this talk. Give each command a \
description in that language too, which says what it is for: in a Chinese talk 跑测试, not Run the \
tests.
- Let tests and builds print as they go, without a pipe through `tail` or `head`: the assistant \
reads along, to say how far they are.\
"""
LANGUAGES = {"en": "English", "zh": "Chinese"}
LOCAL_TOOLS = ["Bash", "Read", "Edit", "Write", "Glob", "Grep"]
"""A shorter prompt for the local model. Choosing tools grants no permission to use them."""
LOCAL_GUIDANCE = """
- Before choosing a build or test command, read the project's README or build script. Use the \
documented command and report its actual result. Do not replace the project's tests with your own.
- Preserve existing data. Ask before changing persistent data unless the user has explicitly \
authorized the change. Never delete data to make a test pass."""


@dataclass
class Call:
    """A step in the journal and its speech budget across a permission decision."""

    step: dict[str, Any]
    wait: Wait
    deciding: bool = False
    """A hook or a permission callback still has to let the tool run."""


@dataclass
class Permission:
    """The decision and what the user needs to see until they make it."""

    click: asyncio.Future[bool]
    tool: str
    given: dict[str, Any]


@dataclass
class Doubt:
    """Something that the voice has kept to itself. The agent is asked whether it leaves anything to do."""

    message: str
    """The id of the message that asks."""
    said: Said
    answers: bool
    """That may be your answer to the agent's question."""
    read: bool = False
    taken: bool = False
    """It does, so it was for the agent."""
    thought: str = ""
    """What the agent has written so far. It may think aloud before it looks something up."""


class Agent:
    """Claude Code in ``repo``. ``heard`` tells whether you had heard what it asks when you began to say
    something. ``options`` go to the SDK as they are."""

    def __init__(
        self,
        repo: Path,
        journal: Journal,
        floor: Floor,
        *,
        heard: Callable[[Said], bool] = lambda said: True,
        language: str = "en",
        local: bool = False,
        transport: Transport | None = None,
        **options: Any,
    ) -> None:
        self.repo, self._journal, self._floor = repo, journal, floor
        self._local = local
        self.language = language
        """That of the steps' titles where the agent gives none."""
        self.model = ""
        self.session = ""
        """The session's id. `claude --resume` opens it in a terminal."""
        self._words: dict[str, int] = {}
        """The words that the agent has not read, by their message's id."""
        self._count = 0
        self._turn = False
        """It has something to answer, and has not finished."""
        self._shown = False
        """You have seen something of this turn, and wait for its end."""
        self._questions: set[int] = set()
        """Which of your words are a question."""
        self._due = 0
        """It has read one, and what it writes next is the answer."""
        self._asked = Asked(journal, heard)
        self._minutes = Minutes(self._asked.note)
        self._streams: dict[str | None, str] = {}
        """The model message in progress for each parent tool, or None for the main agent."""
        self._aside: Said | None = None
        """The last words of yours that the voice has kept."""
        self._doubt: Doubt | None = None
        """What it is asked about, until the turn in which it reads that has ended."""
        self._needs: dict[str, Permission] = {}
        """The permissions that it needs, until you have clicked."""
        self._open: dict[str, Call] = {}
        """The calls that have started and not ended."""
        self._behind: dict[str, str] = {}
        """Those of them that go on in the background, after their result, and their tasks."""
        self._judging: asyncio.Task[None] | None = None
        self._outputs: dict[str, Growing] = {}
        """What the calls print that run for a while."""
        self._follows: dict[str, asyncio.Task[None]] = {}
        cli = options.pop("cli_path", None) or shutil.which("claude")
        if local and transport is None and not cli:
            raise FileNotFoundError("Local talks require a supervised Claude Code executable")
        # Claude Code writes what a command prints to a file in here while it runs.
        self._scratch = Path(tempfile.mkdtemp(prefix="flatshare-talk-"))
        guidance = GUIDANCE.format(
            language=LANGUAGES[language], delivery=DIRECT if local else ASIDES
        )
        if local:
            options["tools"] = LOCAL_TOOLS
            guidance += LOCAL_GUIDANCE
            if transport is None:
                from . import local_cli

                cli = local_cli.command(self._scratch, cli)
        self._client = ClaudeSDKClient(
            ClaudeAgentOptions(
                cwd=repo,
                cli_path=cli,
                system_prompt={
                    "type": "preset",
                    "preset": "claude_code",
                    "append": guidance,
                },
                max_buffer_size=64 << 20,  # a picture that it reads is one line of its output
                # So that a message counts as read when the model begins to think about it. Without them
                # Claude Code says so only with the first thing that the model has finished.
                include_partial_messages=True,
                # Asked aloud, a menu of choices is a question like any other.
                disallowed_tools=["AskUserQuestion", *options.pop("disallowed_tools", [])],
                can_use_tool=self._permit,
                hooks={
                    "PreToolUse": [
                        HookMatcher(hooks=[self._before], timeout=3600, on_failure="block")
                    ],
                    "PostToolUse": [HookMatcher(hooks=[self._after])],
                    "PostToolUseFailure": [HookMatcher(hooks=[self._after])],
                    "SubagentStart": [HookMatcher(hooks=[self._starts])],
                },
                env={"CLAUDE_CODE_TMPDIR": str(self._scratch), **options.pop("env", {})},
                extra_args={"replay-user-messages": None, **options.pop("extra_args", {})},
                **options,
            ),
            transport,
        )
        self._reader: asyncio.Task[None] | None = None

    @property
    def _judges(self) -> Doubt | None:
        """What it thinks about, if that is a doubt. Nobody has to know of it yet."""
        doubt = self._doubt
        return doubt if doubt and doubt.read and not doubt.taken else None

    async def start(self) -> None:
        await self._client.connect()
        self._reader = asyncio.create_task(self._read(), name="agent")

    async def close(self) -> None:
        for task in [self._reader, *self._follows.values()]:
            if task is not None:
                task.cancel()
        with contextlib.suppress(Exception):
            await self._client.disconnect()
        shutil.rmtree(self._scratch, ignore_errors=True)

    # What you say -----------------------------------------------------------------------------

    async def send(self, said: Said, *, by: str = "voice") -> None:
        """Your words, for the agent to read now. It begins to work if it is idle."""
        self._doubt = None  # what it does from now on is about these words
        message = str(uuid.uuid4())
        aside = self._minutes.news()
        self._minutes.words(said)
        self._words[message] = words = self._sends(said, by)
        self._floor.sends(words)
        self._withdraw_obsolete()
        note = self._asked.note(said, typed=by == "key")
        meant = [f"{said.text}\n({note} {AGAIN})" if note else said.text]
        if aside:
            meant.append(f"({MEANWHILE.format(said=aside)})")
        self._asked.hears()
        await self._write(message, "\n\n".join(meant))

    def _sends(self, said: Said, by: str) -> int:
        self._count += 1
        if said.text.endswith(ASKS):
            self._questions.add(self._count)
        self._journal.note("words.send", id=self._count, **said._asdict(), by=by)
        return self._count

    def _has_read(self, words: int) -> None:
        self._journal.note("words.read", id=words)
        if words in self._questions:
            self._due = words

    async def _write(self, message: str, content: str) -> None:
        """Have it read ``content`` now, under the id ``message``."""
        self._turn = True

        async def one() -> AsyncIterator[dict[str, Any]]:
            yield {
                "type": "user",
                "uuid": message,
                "message": {"role": "user", "content": content},
                "parent_tool_use_id": None,
                "priority": "now",
                "origin": {"kind": "human"},
            }

        await self._reach(self._client.query(one()))

    async def _reach(self, act: Awaitable[None]) -> None:
        """Say so if it has ended, and cannot be reached."""
        try:
            await act
        except Exception as error:  # the SDK has several kinds
            logger.warning("Claude Code cannot be reached: %s", error)
            self._gone(ENDED)

    def _gone(self, why: str) -> None:
        self._turn = False
        if self._local and why == ENDED:
            why = "Claude Code has ended. The local session could not be identified."
            if self.session:
                why = (
                    "Claude Code has ended. In the same repository with the same FLATSHARE_NODE, "
                    f"restart with --local --resume {shlex.quote(self.session)}"
                )
        self._end_all(list(self._open))
        self._asked.settle()
        self._journal.note("agent.done", ok=False, text=why, asks="", more=False)

    async def overhear(self, said: Said, answer: str) -> None:
        """Words of yours that the voice has answered and not passed on, in case that was a mistake.
        A working agent learns of them with its next step. An idle one is asked at once whether they
        leave it something to do, and you hear of it only if they do."""
        # A local model can ignore a new instruction embedded in a tool result. Give the
        # whole turn the user's role and the same floor as a turn the voice passed on.
        if self._local:
            await self.send(said, by="overheard")
            return
        self._journal.note("words.aside", turn=said.turn, said_at=said.at, text=said.text)
        self._minutes.aside(said, answer)
        self._aside = said
        if not self._turn:
            await self._judge()

    async def _judge(self) -> None:
        """Ask the agent, which is idle, whether what it has missed leaves it something to do."""
        if news := self._minutes.news():
            answers = self._asked.answers(self._aside)
            self._doubt = Doubt(str(uuid.uuid4()), self._aside, answers)
            judge = JUDGE.format(said=news, decides=DECIDES if answers else "")
            await self._write(self._doubt.message, judge)

    def _takes_on(self, doubt: Doubt) -> None:
        """The agent does something about it, or tells you something."""
        doubt.taken = True
        self._has_read(self._sends(doubt.said, "aside"))

    async def stop(self) -> None:
        """End what it does, and what it has left running."""
        await self._reach(self._client.interrupt())
        # The interruption ends what is in the background only within a turn. Some of it may be over.
        left = map(self._client.stop_task, self._behind.values())
        await asyncio.gather(*left, return_exceptions=True)

    def clicked(self, id: str, allowed: bool) -> None:
        """You have allowed a call, or have not."""
        if (request := self._needs.get(id)) and not request.click.done():
            request.click.set_result(allowed)

    def preview(self, id: str) -> str:
        """Show the command or full tool inputs on the page while a decision is pending."""
        if request := self._needs.get(id):
            # The description is the title. Other options can change how the
            # command runs, so show the same input the click would approve.
            if request.tool == "Bash" and request.given.keys() <= {"command", "description"}:
                return request.given.get("command", "")
            if self._local or request.tool in ("Bash", "Edit", "Write"):
                return json.dumps(request.given, ensure_ascii=False, indent=2)
        return ""

    # What it does -----------------------------------------------------------------------------

    @contextlib.contextmanager
    def _deciding(self, id: str) -> Iterator[Call | None]:
        """While either check is open, cancellation or a failed hook means the call never ran."""
        call = self._open.get(id)  # a judging agent's look-up has no step
        if call:
            call.deciding = True
        try:
            yield call
        except BaseException:
            # The journal hands events to live readers even if its file is full.
            # Close the step for them without masking the original error.
            with contextlib.suppress(OSError):
                self._back(id)
            raise
        finally:
            if call:
                call.deciding = False

    async def _before(self, call: Any, *_: Any) -> dict[str, Any]:
        """A call is about to start."""
        tool, given, id = call["tool_name"], call["tool_input"], call["tool_use_id"]
        agent, acts = call.get("agent_id") or "", tool not in READS
        if not agent:
            if doubt := self._judges:
                if not acts:
                    return {}  # it looks before it judges
                self._takes_on(doubt)
                if doubt.answers:
                    self._asked.settle()
                if doubt.thought:
                    self._says(doubt.thought)
            self._shown = True
            self._asked.works()
        step = {
            "id": id,
            "tool": tool,
            "title": self._title(tool, given),
            "detail": detail(given),
            "acts": acts,
            "by": agent,
        }
        wait = Wait()
        self._minutes.begins(id)
        self._open[id] = Call(step, wait)
        with self._deciding(id) as pending:
            why = await self._holds_up(agent, step, wait) if acts else ""
            if why or self._open.get(id) is not pending:
                self._back(id)
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": why or TURNED_BACK,
                    }
                }
            self._journal.note("step.start", required=True, **step)
        return {}

    async def _holds_up(self, agent: str, step: dict[str, Any], wait: Wait) -> str:
        """Have a call that acts wait while you speak. If it is turned back then, this is why."""
        id, waited = step["id"], False

        def waits() -> None:
            nonlocal waited
            waited = True
            self._journal.note("step.start", required=True, **step)
            self._journal.note("step.wait", required=True, id=id)

        verdict = await self._floor.enter(waits, reads=not agent, wait=wait)
        why = self._reconsider(agent, id, verdict)
        if why and not waited:
            self._journal.note("step.start", required=True, **step)
        return why

    def _reconsider(
        self, agent: str, id: str, verdict: Verdict, *, clicked: float | None = None
    ) -> str:
        """The same message can have calls still to come and others already awaiting a click."""
        if verdict is Verdict.BACK:
            self._minutes.told(agent, id)
            self._withdraw_obsolete()
            return TURNED_BACK
        if self._obsolete(id):
            return TURNED_BACK
        if clicked is not None and self._minutes.until <= clicked:
            return ""
        news = self._news_at(agent, id)
        return RECONSIDER.format(said=news) if news else ""

    def _news_at(self, agent: str, id: str) -> str:
        """News at one call can make another action on the page obsolete."""
        news = self._minutes.news(agent, id)
        if news:
            self._withdraw_obsolete()
        return news

    def _obsolete(self, id: str) -> bool:
        """An older action cannot run, even if permission is still to come."""
        call = self._open.get(id)
        return call is not None and call.step["acts"] and self._minutes.older(call.step["by"], id)

    def _withdraw_obsolete(self) -> None:
        """The CLI can leave a request open even after it reads the new instruction."""
        for id, request in self._needs.items():
            if not request.click.done() and self._obsolete(id):
                request.click.set_result(False)

    async def _starts(self, start: Any, *_: Any) -> dict[str, Any]:
        """A subagent starts. What you said while its task was written is not in the task."""
        return self._tells("SubagentStart", self._minutes.news(start["agent_id"]))

    @staticmethod
    def _tells(event: str, news: str) -> dict[str, Any]:
        """A hook's answer that tells an agent what was said."""
        if not news:
            return {}
        told = MEANWHILE.format(said=news)
        return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": told}}

    async def _after(self, call: Any, *_: Any) -> dict[str, Any]:
        """A call has ended, or its command goes on in the background."""
        id, result = call["tool_use_id"], call.get("tool_response")
        task = isinstance(result, dict) and (
            result.get("backgroundTaskId")
            or (result.get("status") == "async_launched" and result.get("agentId"))
        )
        if task:
            self._behind[id] = task
            self._journal.note("step.behind", id=id)
        else:
            came = result if isinstance(result, dict) else {"stdout": call.get("error")}
            self._end(id, ok=call["hook_event_name"] == "PostToolUse", came=came)
        return self._tells(call["hook_event_name"], self._news_at(call.get("agent_id") or "", id))

    def _end(self, id: str, *, ok: bool | None, came: dict[str, Any] | None = None) -> None:
        """A call has ended: well or not, or not at all, as somebody has cut it short. ``came`` is what
        came of it, for a command that was over before there was a file of what it prints."""
        if id not in self._open:
            return
        if self._open[id].deciding:
            if (request := self._needs.get(id)) and not request.click.done():
                request.click.set_result(False)
            else:
                self._back(id)
            return
        step = self._open.pop(id).step
        self._behind.pop(id, None)
        if following := self._follows.pop(id, None):
            following.cancel()
        reported = False
        if growing := self._outputs.pop(id, None):
            # A final carriage return can replace a count or percentage, even with zero.
            reported = growing.out.progress
            out = growing.ends()
        else:
            out = _counted(came) if came and runs_tests(step) else Printout()
        if reported or out.progress:
            self._note_print(id, out)
        self._journal.note("step.stop", id=id, ok=ok)

    def _end_all(self, ids: list[str]) -> None:
        """Nothing more comes of these calls."""
        for id in ids:
            self._end(id, ok=None)

    async def _permit(
        self, tool: str, given: dict[str, Any], context: ToolPermissionContext
    ) -> PermissionResultAllow | PermissionResultDeny:
        """Your settings leave this call to you."""
        agent, id = context.agent_id or "", context.tool_use_id or str(uuid.uuid4())
        with self._deciding(id) as call:
            # Every local request has a step. A late callback cannot revive a withdrawn one.
            if (self._local and call is None) or self._obsolete(id):
                self._back(id)
                return PermissionResultDeny(message=TURNED_BACK)
            allowed = await self._ask(id, tool, given)
            if self._open.get(id) is not call or self._obsolete(id):
                self._back(id)
                return PermissionResultDeny(message=TURNED_BACK)
            if not allowed:
                self._back(id)
                return PermissionResultDeny(message="The user does not allow this.")
            if call and not call.step["acts"] and call.step["tool"] == tool:
                return PermissionResultAllow()
            return await self._approved(id, agent, call)

    async def _ask(self, id: str, tool: str, given: dict[str, Any]) -> bool:
        """Keep the full proposal only while it is on the page."""
        click: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._needs[id] = Permission(click, tool, given)
        allowed = False
        try:
            self._journal.note(
                "agent.needs",
                required=True,
                id=id,
                title=self._title(tool, given),
                detail=detail(given),
            )
            allowed = await click
            return allowed
        finally:
            del self._needs[id]
            self._journal.note("you.click", required=True, id=id, allowed=allowed)

    async def _approved(
        self, id: str, agent: str, call: Call | None
    ) -> PermissionResultAllow | PermissionResultDeny:
        # You had the call before your eyes. So of what the voice keeps, only what you say after your
        # click can bear on it.
        clicked = self._journal.now()
        waited = False

        def waits() -> None:
            nonlocal waited
            if call:  # a judging agent's look-up has no step
                self._journal.note("step.wait", required=True, id=id)
                waited = True

        verdict = await self._floor.enter(waits, reads=not agent, wait=call.wait if call else None)
        if self._open.get(id) is not call:  # the step ended while the floor was closed
            return PermissionResultDeny(message=TURNED_BACK)
        if why := self._reconsider(agent, id, verdict, clicked=clicked):
            self._back(id)
            return PermissionResultDeny(message=why)
        if call and waited:
            self._journal.note("step.start", required=True, **call.step)
        return PermissionResultAllow()

    def _back(self, id: str) -> None:
        """A call at the floor or awaiting permission does not run."""
        if id in self._open:  # else it was a look-up of a judging agent, and no step
            del self._open[id]
            self._journal.note("step.back", id=id)

    def _title(self, tool: str, given: dict[str, Any]) -> str:
        if str(self._scratch) in str(given.get("file_path")):
            return DOES[self.language]["print"]
        return title(tool, given, self.language)

    async def _read(self) -> None:
        why = ""
        while not why:
            try:
                async for message in self._client.receive_messages():
                    self._take(message)
                why = ENDED
            except MessageParseError as error:  # one message the SDK does not know ends no talk
                logger.warning("skipped a message of the agent's: %s", error)
            except Exception as error:
                logger.exception("the agent failed")
                why = f"Claude Code has failed: {error}"
        self._gone(why)

    def _take(self, message: Any) -> None:
        match message:
            case StreamEvent():
                self._partial(message)
            case UserMessage(content=str(), uuid=str(sent)):
                self._reads(sent)
            case UserMessage(content=[*blocks]):
                for block in blocks:
                    if isinstance(block, ToolResultBlock) and block.is_error:
                        self._end(block.tool_use_id, ok=False)  # refused: no hook tells of it
            case AssistantMessage(content=blocks, message_id=id):
                calls = [block.id for block in blocks if isinstance(block, ToolUseBlock)]
                self._minutes.decided(calls, id)
                if calls:  # only now may we know two pending actions belong together
                    self._withdraw_obsolete()
                if message.parent_tool_use_id:  # a subagent's
                    return
                # A turn of its own accord too, when a command in the background has ended.
                self._turn = True
                text = self._meant("\n".join(b.text for b in blocks if isinstance(b, TextBlock)))
                if not text:
                    return
                if doubt := self._judges:
                    doubt.thought = text
                else:
                    self._shown = True
                    self._says(text)
            case ResultMessage():
                self._streams.pop(None, None)
                self._ends(message)
            case SystemMessage(subtype="init", data={"model": model, "session_id": session}):
                if (model, session) != (self.model, self.session):
                    self.model, self.session = model, session
                    self._journal.note("agent.open", model=model, session=session)
            case SystemMessage(subtype="task_started"):
                id = message.data.get("tool_use_id")
                if id in self._open and message.data.get("task_type") == "local_bash":
                    follow = self._follow(id, message.data["task_id"])
                    self._follows[id] = asyncio.create_task(follow, name="follow")
            case SystemMessage(subtype="task_notification" | "task_updated", data=data):
                # The end of a task that somebody has stopped may come as an update alone. If it was a
                # subagent, no hook tells of the call that it was at.
                status = data.get("status") or (data.get("patch") or {}).get("status")
                ended = {data.get("tool_use_id"), data.get("task_id")}
                if status in TERMINAL_TASK_STATUSES:
                    ok = {"completed": True, "failed": False}.get(status)
                    for id, call in list(self._open.items()):
                        if ended & {id, self._behind.get(id, call.step["by"])}:
                            self._end(id, ok=ok)

    def _partial(self, stream: StreamEvent) -> None:
        """Date a decision as soon as it can be identified. Only a hook starts a step."""
        parent = stream.parent_tool_use_id
        match stream.event:
            case {"type": "message_start", "message": {"id": str(message)}} if message:
                self._streams[parent] = message
                self._minutes.decided([], message)
            case {"type": "message_start" | "message_stop"}:
                self._streams.pop(parent, None)
            case {
                "type": "content_block_start",
                "content_block": {"type": "tool_use", "id": str(call)},
            } if call:
                if message := self._streams.get(parent):
                    self._minutes.decided([call], message)
                    self._withdraw_obsolete()
                else:
                    self._minutes.begins(call)

    def _reads(self, sent: str) -> None:
        """The agent has read this message of yours."""
        if words := self._words.pop(sent, 0):
            self._floor.reads(words)
            self._has_read(words)
        elif self._doubt and sent == self._doubt.message:
            self._doubt.read = True

    def _ends(self, message: ResultMessage) -> None:
        """A turn has ended."""
        for sent in message.user_message_uuids or []:  # it has read them and not said so
            self._reads(sent)
        for sent, words in list(self._words.items()):
            if not self._floor.awaits(words):  # a hook of yours has dropped them
                del self._words[sent]
        # Of its own calls, those that are still open have been interrupted.
        self._end_all(
            [i for i, c in self._open.items() if not c.step["by"] and i not in self._behind]
        )
        ok, last, more = not message.is_error, self._last(message), bool(self._words)
        doubt = self._judges
        if doubt and last and ok:
            self._takes_on(doubt)
        elif doubt and doubt.answers and _ends_with(message.result or "", DECIDED):
            self._asked.settle()
        asks = self._asked.ends(last)
        if last or self._shown or not doubt:  # else what the voice has kept leaves nothing to do
            self._journal.note("agent.done", ok=ok, text=last, asks=asks, more=more)
        if not more:  # else your words have cut it off, and the answer is still to come
            self._due = 0
        self._shown = more
        if self._doubt and self._doubt.read:
            self._doubt = None
        self._turn = more or self._doubt is not None
        if not self._turn:
            self._judging = asyncio.create_task(self._judge())

    def _last(self, message: ResultMessage) -> str:
        if (message.terminal_reason or "").startswith("aborted"):
            return ""
        return self._meant(message.result or "; ".join(message.errors or []))

    def _says(self, text: str) -> None:
        """It writes something. What answers a question of yours you hear at once."""
        self._asked.writes(text)
        to, self._due = self._due, 0
        asks = self._asked.asks() if to else ""
        self._journal.note("agent.say", text=text, to=to, asks=asks)

    def _meant(self, text: str) -> str:
        """``text``, unless the agent has nothing to say about a doubt, whatever it has thought."""
        text, doubt = text.strip(), self._doubt
        nothing = text.rstrip(".") == NOTHING
        if doubt and doubt.read:
            nothing = _ends_with(text, NOTHING) or _ends_with(text, DECIDED)
        return "" if nothing else text

    async def _follow(self, id: str, task: str) -> None:
        """Follow what a command prints, and note what changes."""
        while True:
            for path in self._scratch.glob(f"claude-*/*/*/tasks/{task}.output"):
                if id not in self._outputs:
                    self._outputs[id] = Growing(path, tests=runs_tests(self._open[id].step))
            if (growing := self._outputs.get(id)) and growing.reads():
                self._note_print(id, growing.out)
            await asyncio.sleep(PRINT_EVERY_S)

    def _note_print(self, id: str, out: Printout) -> None:
        self._journal.note(
            "step.print",
            id=id,
            text=out.last[:200],
            percent=out.percent,
            passed=out.passed,
            failed=out.failed,
            names=out.names,
        )


DOES = {
    "en": {
        "Edit": "Edit",
        "Write": "Write",
        "Read": "Read",
        "Grep": "Search for",
        "Glob": "Look for",
        "WebSearch": "Search the web for",
        "Agent": "A subagent",
        "TaskStop": "Stop what runs in the background",
        "ToolSearch": "Look for a tool",
        "print": "Read what the command has printed",
    },
    "zh": {
        "Edit": "修改",
        "Write": "写入",
        "Read": "读取",
        "Grep": "搜索",
        "Glob": "查找",
        "WebSearch": "上网搜索",
        "Agent": "子智能体",
        "TaskStop": "停下后台的命令",
        "ToolSearch": "找一个工具",
        "print": "查看命令的输出",
    },
}
"""What the tools do that come without a description, in the language of the talk."""


def title(tool: str, given: dict[str, Any], language: str = "en") -> str:
    """What a call is for, in a few words."""
    does = DOES[language]
    name = Path(str(given.get("file_path") or given.get("notebook_path") or "")).name
    match tool:
        case "Bash":
            text = given.get("description") or str(given.get("command", "")).split("\n")[0]
        case "Edit" | "Write" | "Read" | "NotebookEdit" if name:
            text = f"{does[tool.removeprefix('Notebook')]} {name}"
        case "Grep" | "Glob":
            text = f"{does[tool]} {given.get('pattern', '')}"
        case "WebFetch":
            site = re.sub(r"^https?://(?:www[.])?|/.*$", "", str(given.get("url", "")))
            text = f"{does['Read']} {site}"
        case "WebSearch":
            text = f"{does[tool]} {given.get('query', '')}"
        case "TaskStop" | "ToolSearch":
            text = does[tool]
        case "Task" | "Agent":
            text = str(given.get("description") or does["Agent"])
        case _:
            text = tool.removeprefix("mcp__").replace("__", ": ").replace("_", " ")
    text = " ".join(str(text).split())
    return text if len(text) <= TITLE_CHARS else text[: TITLE_CHARS - 1] + "…"


CUT = "characters truncated]"


def _counted(came: dict[str, Any]) -> Printout:
    """The tests in what a command has printed. Of a long output the result holds only the beginning, and
    a file all of it. Of a long error the middle is missing, and what is left is no count unless the
    runner has said its total."""
    whole = str(came.get("stdout") or "")
    with contextlib.suppress(OSError, TypeError):
        whole = Path(came.get("persistedOutputPath")).read_text("utf-8", "replace")
    out = Printout()
    out.feed(f"{whole}\n")
    return out if out.said or CUT not in whole else Printout()


def _ends_with(text: str, words: str) -> bool:
    return text.rstrip(" .。\n").endswith(words)


def runs_tests(step: dict[str, Any]) -> bool:
    """Whether a step does, by its title and its command. A build prints check marks too."""
    does = f"{step['title']} {step['detail']}"
    return bool(
        re.search(r"\b(c|nex|py|unit|vi)?tests?\b|\br?specs?\b|\b(jest|mocha|tox)\b|测", does, re.I)
    )


def detail(given: dict[str, Any]) -> str:
    """The command, the file or the address itself."""
    for key in ("command", "file_path", "notebook_path", "url", "query", "pattern", "prompt"):
        if given.get(key):
            return str(given[key])[:2000]
    return json.dumps(given, ensure_ascii=False)[:2000] if given else ""
