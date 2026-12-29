"""Random whole talks, in simulated time: you, the voice, the page, and a Claude Code that thinks, makes
calls, asks for permission, sends off subagents, leaves commands in the background, and ends with a
report and often with a question. Now and then a hook of yours runs before its turn is over.

Every word of yours is a number, so what each agent knows can be followed: from your messages, from
what the hooks tell it, and from the reason for which a call is turned back. The floor promises that
nothing which acts starts without your words: whoever has decided on it had all that you had begun to
say when it did, or you have allowed the call after that.

One word in seven is a mere "okay", and you say one to many of the voice's replies, while you hear them
or afterwards. It is an answer if the last thing that you have heard is a question. One word in five
ends a question, and you hear what the agent writes about it. What it asks at the end of that, or of its
turn, waits for you, and is often the same as before. Whatever it gets to read of your words, it learns
whether you knew that when you began to say them.

``TALKS=2000 pytest tests/test_talk_random.py`` holds more of them."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import tempfile
from collections import defaultdict
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import pytest

from flatshare_talk import talk as module
from flatshare_talk.agent import DECIDED, NOTHING
from flatshare_talk.asked import AGAIN, KNOWN_S, OLDER, UNHEARD
from flatshare_talk.ear import Ear
from flatshare_talk.journal import Journal
from flatshare_talk.line import BLOCK_S
from flatshare_talk.talk import OVERLAPS_S, Talk

from . import test_line_random as line
from .fakes import FakeClaude, loud, silence, speech

TALKS = int(os.environ.get("TALKS", 25))
TROUBLES = [trouble for trouble in line.TROUBLES if trouble != "closes"]


def words(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\bw(\d+)\b", text)}


class Process(line.Process):
    async def write(self, sound: bytes) -> str:
        said = [*map(int, (await super().write(sound)).split())]
        text = " ".join(f"w{n}" if n % line.NOD else "okay" for n in said)
        return f"{text}?" if said and said[-1] % line.NOD and said[-1] % 5 == 0 else text


class Claude(FakeClaude):
    """It does what chance says, a block at a time, and remembers which words each agent has got."""

    def __init__(self, chance: random.Random) -> None:
        super().__init__()
        self.chance, self.now = chance, 0
        self.unread: list[dict[str, Any]] = []
        self.wakes: list[asyncio.Future[None]] = []
        self.known: dict[str, set[int]] = {"": set()}
        self.said: dict[int, int] = {}
        """Your words, and the block with which each began."""
        self.allowed: dict[str, int] = {}
        """The calls that you have allowed, and in which block."""
        self.out = self.background = 0
        """How much goes on in the background, and how much of it has ended while it does not know yet."""
        self.busy, self.count = False, 0
        self.judges = False
        """It has been asked in this turn about what the voice has kept, and has read nothing else."""
        self.asked = ""
        self.got: list[tuple[int, str]] = []
        """What you have said, as the agent that you talk with has got it, and after how many events."""
        self.events: list[dict[str, Any]] = []
        self.tasks: list[asyncio.Task[None]] = []
        self.wrong: list[str] = []

    async def write(self, data: str) -> None:
        await super().write(data)
        if (message := json.loads(data))["type"] == "user":
            self.unread.append(message)
            self.got.append((len(self.events), message["message"]["content"]))

    def learns(self, agent: str, told: str) -> None:
        """One of them does, beside a step."""
        self.known[agent] |= words(told)
        if not agent:
            self.got.append((len(self.events), told))

    def do(self, act: Coroutine[Any, Any, None]) -> None:
        self.tasks.append(asyncio.create_task(act))

    # Time ----------------------------------------------------------------------------------------

    def passes(self) -> None:
        """A block of it."""
        self.now += 1
        wakes, self.wakes = self.wakes, []
        for wake in wakes:
            wake.set_result(None)

    async def waits(self, least: int, most: int, *, agent: str = "-") -> bool:
        """Some blocks go by. The agent that you talk with stops for words of yours, and then it is
        True."""
        for _ in range(self.chance.randint(least, most)):
            if self.unread and not agent:
                return True
            self.wakes.append(asyncio.get_running_loop().create_future())
            await self.wakes[-1]
        return bool(self.unread) and not agent

    # What it does --------------------------------------------------------------------------------

    async def works(self) -> None:
        while True:
            await self.waits(1, 1)
            if self.unread or self.background:
                self.busy, self.judges = True, not self.background
                await self.turn("")
                self.busy = False

    def number(self) -> int:
        self.count += 1
        return self.count

    def writes(self, kind: str, p: float) -> str:
        """Something new. It asks you something then, or the same as before, if chance says so."""
        text = f"{kind} {self.number()}."
        if self.chance.random() >= p:
            return text
        if not self.asked or self.chance.random() < 0.6:
            self.asked = f"Shall I do {self.number()}?"
        return f"{text} {self.asked}" if self.chance.random() < 0.9 else self.asked

    def reads_all(self) -> None:
        self.background = 0
        while self.unread:
            message = self.unread.pop(0)
            self.emit({**message, "isReplay": True})
            self.known[""] |= words(message["message"]["content"])
            self.judges &= NOTHING in message["message"]["content"]

    async def turn(self, agent: str) -> None:
        acted = False
        while True:
            for _ in range(self.chance.randint(1, 5)):
                if not agent:
                    self.reads_all()
                    if self.judges and self.chance.random() < 0.6:
                        break  # it needs no look for that
                knew = set(self.known[agent])
                if not agent and self.chance.random() < 0.2:
                    self.says(self.writes("Remark", 0.5))
                if await self.waits(3, 25, agent=agent):  # it stops thinking, and reads them
                    if self.chance.random() < 0.5:
                        self.ends(terminal_reason="aborted_streaming")
                    continue
                acted = True
                await self.decides(agent, knew)
            if agent:
                return
            if not await self.waits(2, 10, agent=agent):
                break
        text = self.writes("Report", 0.6)
        if self.judges and self.chance.random() < (0.3 if acted else 0.8):
            text = f"{NOTHING}."
            if DECIDED in self.got[-1][1] and not acted and self.chance.random() < 0.7:
                text = f"{DECIDED}."
        self.says(text)
        if self.chance.random() < 0.3:  # a hook of yours runs
            await self.waits(10, 60)
        if text == f"{DECIDED}.":  # what it says last in a turn counts, and the turn is over now
            self.events.append({"t": self.events[-1]["t"], "event": "test.decides"})
        self.ends(text)

    async def decides(self, agent: str, knew: set[int]) -> None:
        """One message with a call or two."""
        message, tools = f"m{self.number()}", ["Bash", "Bash", "Edit", "Read"]
        if not agent:
            tools.append("Agent")
        calls = {
            f"c{self.number()}": self.chance.choice(tools) for _ in range(self.chance.randint(1, 2))
        }
        content = [
            {"type": "tool_use", "id": id, "name": tool, "input": {}} for id, tool in calls.items()
        ]
        self.emit(
            {
                "type": "assistant",
                "message": {"id": message, "model": "claude-test", "content": content},
                "parent_tool_use_id": "its task" if agent else None,
            }
        )
        for id, tool in calls.items():
            if why := await self.held_up(agent, id, tool):
                self.learns(agent, why)
                self.gives(id, why, ok=False)
            else:
                await self.runs(agent, id, tool, knew)

    async def held_up(self, agent: str, id: str, tool: str) -> str:
        """Why the call may not start."""
        answer = await self.before(id, tool, agent=agent)
        if answer.get("permissionDecision") == "deny":
            return str(answer["permissionDecisionReason"])
        if tool == "Read" or self.chance.random() < 0.7:
            return ""
        answer = await self.permit(id, tool, agent=agent)
        return "" if answer["behavior"] == "allow" else str(answer["message"])

    async def runs(self, agent: str, id: str, tool: str, knew: set[int]) -> None:
        if tool != "Read":
            self.starts_now(agent, id, knew)
        result: dict[str, Any] = {}
        if tool == "Agent":
            sub = f"sub{self.number()}"
            self.known[sub] = words(await self.starts(sub))
            if self.chance.random() < 0.5:
                self.do(self.goes_on(sub, id))
                result = {"status": "async_launched", "agentId": sub}
            else:
                await self.turn(sub)
        elif await self.waits(1, 20, agent=agent) and tool == "Bash":
            result = {"backgroundTaskId": f"t{id}"}
            self.do(self.ends_later(id))
        told = await self.after(id, result, agent=agent)
        self.learns(agent, told.get("additionalContext", ""))

    async def goes_on(self, sub: str, id: str) -> None:
        self.out += 1
        await self.turn(sub)
        self.has_ended(sub, id)

    async def ends_later(self, id: str) -> None:
        self.out += 1
        await self.waits(1, 60)
        self.has_ended(f"t{id}", id)

    def has_ended(self, task: str, id: str) -> None:
        self.out -= 1
        self.background += 1
        end = {"status": "completed", "output_file": "", "summary": ""}
        self.system("task_notification", task_id=task, tool_use_id=id, **end)

    def starts_now(self, agent: str, id: str, knew: set[int]) -> None:
        since = self.allowed.get(id, 0)
        # The ear is sure of a voice at its second block.
        begun = {word for word, at in self.said.items() if since <= at < self.now - 1}
        if missed := {word for word in begun - knew if word % line.NOD}:
            self.wrong.append(
                f"{agent or 'the agent'} acts at {self.now * BLOCK_S:.2f} s without {missed}"
            )


def wrong_steps(events: list[dict[str, Any]]) -> list[str]:
    """The desk and the page know every step that something happens to."""
    begun = {e["id"] for e in events if e["event"] == "step.start"}
    steps = {e["id"] for e in events if e["event"].startswith("step.")}
    return [f"{id} has not begun" for id in steps - begun]


class Moment:
    """What you have heard and what the agent waits for, as the journal's events have it so far."""

    def __init__(self) -> None:
        self.report = ""
        """The agent's last report, until you have heard it."""
        self.asked, self.came = "", -math.inf
        """What it asks you, until it has got words of yours, and when that came. If it asks nothing, its
        last turn has ended then."""
        self.put = True
        """The voice has begun to put that to you."""
        self.answers_it = False
        """The agent has just taken on something that the voice had kept. If it acts on that now, that was
        the answer."""
        self.wrote, self.got, self.did = ("", 0.0), False, False
        """Its last message, and whether it has got words of yours since, or has gone on with a step."""
        self.questions: set[int] = set()
        """Yours to the agent that it has not read."""
        self.due, self.answers = False, set[str]()
        """It has read one, and has yet to write something. What it has written, until you hear it."""
        self.is_answer = False
        """Its last message is one of those."""
        self.works, self.needs = False, 0
        """How many permissions it needs."""
        self.opened = 0.0
        self.knew, self.replies = {0: 0.0}, {0: ""}
        """When the voice last learned how things stand, before each of its replies, and what they say."""
        self.heard: list[tuple[int, float]] = [(0, 0.0)]
        """The replies that you have heard to their end, and when that was."""
        self.answered = self.heard[-1]
        """The last of them when you last said something that the agent has got."""

    def passes(self, event: dict[str, Any]) -> None:
        match event:
            case {"event": "words.send", "id": id, "text": text, "since": since, "by": by}:
                self.works = True
                if since > self.heard[-1][1] - OVERLAPS_S:
                    self.answered = self.heard[-1]
                if by == "aside":
                    self.answers_it = not (text.endswith("?") or self.note(since))
                else:
                    self.asked, self.got = "", True
                if text.endswith("?"):
                    self.questions.add(id)
            case {"event": "words.read", "id": id}:
                self.due |= id in self.questions
            case {"event": "test.decides"}:
                self.asked, self.got = "", True
            case {"event": "step.start", "by": ""}:
                self.works = self.did = True
                if self.answers_it:
                    self.asked, self.answers_it = "", False
            case {"event": "agent.say", "text": text, "t": t}:
                self.works, self.wrote, self.got, self.did = True, (text, t), False, False
                self.is_answer, self.due = self.due, False
                if self.is_answer:
                    self.answers.add(self.asks(text))
            case {"event": "agent.done", "text": text, "more": more, "t": t}:
                self.works = more
                if self.wrote[0] != text:
                    self.wrote, self.got, self.did, self.is_answer = (text, t), False, False, False
                if text:
                    said = self.asks(text)
                    self.report = self.report if self.is_answer else said
                    if not self.asked:
                        self.came = self.wrote[1]
                self.due, self.answers_it = self.due and more, False
            case {"event": "agent.needs"}:
                self.needs += 1
            case {"event": "you.click"}:
                self.needs -= 1
            case {"event": "line.open", "t": t}:
                self.opened = t
            case {"event": "voice.start", "reply": reply}:
                self.knew.setdefault(reply, self.opened)
                if reply == self.heard[-1][0]:
                    self.heard.pop()  # it was a pause
            case {"event": "voice.text", "reply": reply, "text": text}:
                self.replies[reply] = text
                self.put |= self.asked in text
                if self.report and self.report in text:
                    self.report = ""
                self.answers = {answer for answer in self.answers if answer not in text}
            case {"event": "voice.stop", "reply": reply, "cut": False, "t": t}:
                self.heard.append((reply, t))

    def asks(self, text: str) -> str:
        """It waits for you with ``text``. Gives what that says before it asks you something."""
        said, _, asked = text.partition("Shall I ")
        if asked and asked != self.asked and not self.got:
            self.asked, self.came, self.put = asked, self.wrote[1], False
        return said.strip()

    def is_for_nobody(self, since: float) -> bool:
        """Whether a mere "okay" is, which you have begun to say then."""
        reply, at = last = self.heard[-1]
        asks = "Shall I " in self.replies[reply]
        if asks and last != self.answered and since > at - OVERLAPS_S:
            return False
        return bool(self.works or self.needs or self.asked)

    def note(self, since: float) -> str:
        """What the agent has to know about words that you have begun to say then."""
        came, knows = self.came, not self.asked
        for reply, at in self.heard:
            if self.knew[reply] >= came and self.asked in self.replies[reply]:
                knows |= since > at - OVERLAPS_S
        wrote, at = self.wrote
        asks = wrote.partition("Shall I ")[2]
        if asks and asks != self.asked and not (self.got or self.did):
            came, knows = at, False  # its turn may end with that
        if since <= came + KNOWN_S:
            return OLDER
        return "" if knows else UNHEARD.format(s=round(since - came))


ASIDE = re.compile(r"^User: (.*)\n(?:\((.*)\)\n)?Voice assistant: ", re.MULTILINE)


def wrong_notes(events: list[dict[str, Any]], got: list[tuple[int, str]]) -> list[str]:
    """Words that the agent may take for an answer to something that you did not know, or that it is told
    are none though you did."""
    moment, passed = Moment(), 0
    began: dict[str, set[float]] = defaultdict(set)
    wrong: list[str] = []
    for count, text in got:
        said, *note = text.partition("\n\n")[0].split("\n")
        told = ASIDE.findall(text)
        for i in range(passed, count):  # a message has been noted before the agent gets it
            if events[i]["event"] == "words.send" and events[i]["text"] == said:
                count = i
        for e in events[passed:count]:
            if e["event"] == "you.text":
                began[e["text"]].add(e["since"])
            moment.passes(e)
        passed = count
        sent = events[passed] if passed < len(events) else {}
        if sent.get("by") == "voice" and sent["text"] == said:
            told.append((said, "".join(note).removesuffix(f" {AGAIN})").removeprefix("(")))
        for words, note in told:
            if set(words.split()) != {"okay"} and note not in map(moment.note, began[words]):
                wrong.append(f"{began[words]}: {words!r} with {note!r}")
    return wrong


def wrong_words(events: list[dict[str, Any]]) -> list[str]:
    """Mere words of yours that went to the agent though they were for nobody, or did not though they
    answered it. Which they are may be settled whenever the scribe has written them."""
    wrong: list[str] = []
    lines: dict[int, list[dict[str, Any]]] = {}
    sent: set[int] = set()
    for e in events:
        if e["event"] in ("words.send", "words.aside"):
            sent.add(e["turn"])
        elif e["event"] == "you.text" and e["turn"] not in sent:
            lines.setdefault(e["turn"], []).append(e)
    for turn, writings in lines.items():
        if any(set(written["text"].split()) != {"okay"} for written in writings):
            continue
        times, since = {written["t"] for written in writings}, writings[-1]["since"]
        moment, verdicts = Moment(), set()
        for at, e in zip([0.0, *(e["t"] for e in events)], events, strict=False):
            if times & {at, e["t"]}:  # before all that happens then, and after it
                verdicts.add(moment.is_for_nobody(since))
            moment.passes(e)
        if verdicts == {turn in sent}:
            wrong.append(f"okay at {since} went {'' if turn in sent else 'not '}to the agent")
    return wrong


def wrong_news(events: list[dict[str, Any]]) -> list[str]:
    """The agent's last report, its answers to you and its question, if you have never heard them."""
    moment = Moment()
    for e in events:
        moment.passes(e)
    question = [] if moment.put else [moment.asked]
    return [*moment.answers, *([moment.report] if moment.report else []), *question]


async def talk(seed: int) -> None:
    chance = random.Random(seed)
    troubles = {trouble for trouble in TROUBLES if chance.random() < 0.2}
    now = 100.0
    page, claude = line.Page(chance, troubles), Claude(chance)
    process = Process(chance, troubles)

    async def allows(id: str) -> None:
        await claude.waits(1, 40)
        claude.allowed[id] = claude.now
        await held.told({"type": "click", "id": id, "allowed": True})

    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "ASKED_S", 0.0)
        held = Talk(
            Path(folder),
            page,
            process,
            journal=Journal(clock=lambda: now),
            ear=Ear(loud),
            transport=claude,
            cli_path="/usr/bin/true",
        )
        page.line = held.line
        for part in (held.floor, held.line, held.desk):
            part._clock = lambda: now
        okays: dict[int, int] = {}

        def reacts(event: dict[str, Any]) -> None:
            if event["event"] == "agent.needs":
                claude.do(allows(event["id"]))
            if event["event"] in ("voice.start", "voice.stop") and chance.random() < 0.3:
                begins, okay = claude.now + chance.randint(2, 40), line.NOD * (1000 + len(okays))
                okays.update(dict.fromkeys(range(begins, begins + 4), okay))

        held.journal.read(reacts)
        claude.events = held.journal.events
        await held.agent.start()
        claude.do(claude.works())
        await held.told({"type": "type", "text": "Begin."})
        blocks = line.script(chance)
        for _ in range(2):
            most = max(blocks)
            pause = [0] * chance.choice([20, 60, 120])
            blocks += pause + [word and word + most for word in line.script(chance)]
        if "clicks" in troubles:
            blocks = [b or (line.NOISE if chance.random() < 0.05 else 0) for b in blocks]

        def lost() -> set[int]:
            return {word for word in claude.said if word % line.NOD} - claude.known[""]

        def goes_on() -> bool:
            speaks = held.line.live or held.line.replying or held.line._news or page.tells
            works = claude.busy or claude.out or claude.background or claude.unread
            return bool(held.floor.yours or speaks or works or lost())

        for i, word in enumerate(blocks + [0] * 3000):
            if i > len(blocks) and not goes_on():
                break
            now += BLOCK_S
            word = word or okays.get(claude.now, 0)
            if word not in (0, line.NOISE):
                claude.said.setdefault(word, claude.now + 1)
            held.line.hear(speech(word) if word else silence())
            claude.passes()
            page.plays()
            for _ in range(40):  # everybody does what there is to do
                await asyncio.sleep(0)
        for task in claude.tasks:
            if task.done():
                task.result()
            task.cancel()
        assert not claude.wrong
        assert not lost(), "some words never reach the agent"
        assert not goes_on(), "it does not come to an end"
        assert not (held.desk.busy or held.desk.running), "the desk has missed the end of something"
        events = held.journal.events
        assert not wrong_steps(events)
        assert not wrong_words(events)
        assert not wrong_notes(events, claude.got)
        moment = Moment()
        for e in events:
            moment.passes(e)
        assert held.desk.question == (moment.asked and f"Shall I {moment.asked}")
        assert process.mute or not wrong_news(events)
        await held.close()


@pytest.mark.parametrize("seed", range(TALKS))
def test_nobody_acts_without_your_words(seed: int) -> None:
    asyncio.run(talk(seed))
