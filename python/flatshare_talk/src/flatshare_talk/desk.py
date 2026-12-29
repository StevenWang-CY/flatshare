"""The desk: all that the voice knows.

The voice model hears you and speaks to you, and it remembers nothing. Whenever it picks up, it reads
a sheet from the desk (:meth:`Desk.sheet`): what has been said so far, what the agent is doing right
now, and what to pass on to it. The desk writes the sheet from the journal, in the language of the
talk, at the moment you begin to speak. So an answer about the work is as old as your question, and
the voice has nothing to invent it from. :mod:`.phrases` has the words.
"""

from __future__ import annotations

import bisect
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .cues import ASKS, brief, sentences
from .journal import Event
from .phrases import PHRASES, Answers

LINES_TOLD = 6
"""How much of the conversation is on a sheet."""
STEPS_TOLD = 3
"""How many of the steps that the agent has done, and of those that it is at."""
WORDS_TOLD = 3
"""How many of the instructions that you gave it on the way."""
LINE_CHARS, OUTCOME_CHARS, QUESTION_CHARS = 240, 700, 200
"""How much is quoted of one remark, and of the message with which the agent finished. As it may end
with a question to you, so much of it is its end."""
PRINT_CHARS = 120
"""How much of the last line that a command has printed."""


@dataclass
class Step:
    """One thing the agent does: a command, an edit, a search."""

    title: str
    tool: str = ""
    by: str = ""
    """The subagent whose step it is."""
    began: float = 0.0
    ended: float = 0.0
    ok: bool | None = True
    """How it ended. None if it was cut short."""
    state: str = "runs"
    """``runs``, ``waits`` for you to finish, ``back`` (turned back), or ``done``."""
    behind: bool = False
    """It runs in the background."""
    percent: int | None = None
    passed: int = 0
    failed: int = 0
    names: list[str] = field(default_factory=list)
    last: str = ""
    """What it prints: how far it is, how many tests have passed and failed, which have failed, and the
    last line."""

    @property
    def counts(self) -> bool:
        """Whether it has run tests."""
        return bool(self.passed or self.failed)

    @property
    def serves(self) -> bool:
        """Whether it may be a server, which is never done: a command in the background, and no tests."""
        return self.behind and self.tool == "Bash" and not self.counts

    @property
    def tells(self) -> bool:
        """Whether you want to hear what it came to."""
        return self.counts or not self.ok


@dataclass
class Line:
    """Something that you or the voice said."""

    yours: bool
    number: int
    """Of your turn, or of the voice's reply. What you type has none."""
    since: float
    """When it began."""
    text: str = ""
    turn: int = 0
    """Your turn that the voice answers with it. News answers none."""
    words: int = 0
    """The number under which it went to the agent, if it did."""
    read: bool = False
    """Whether the agent has read it."""
    overheard: bool = False
    """The agent got your words even though the voice answered on its own."""


class Desk:
    """The journal's events, as the state of the talk."""

    def __init__(
        self, language: str = "en", *, repo: str = "", clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.say, self.repo = PHRASES[language], repo
        self._clock = clock
        self.lines: list[Line] = []
        """The conversation, in the order in which the lines began."""
        self.busy = False
        """The agent works: from your words to the end of its turn. What it has started may go on after
        that."""
        self.began = self.ended = 0.0
        self.task: list[Line] = []
        """Your words for the present work. The first are the task itself."""
        self.steps: dict[str, Step] = {}
        self.remark, self.wrote = "", 0.0
        """What it has written last, and when."""
        self.question = ""
        """What it asks you, until that is over."""
        self.needs: dict[str, str] = {}
        """The permissions that the agent needs, by id."""
        self.outcome: bool | None = None
        """While it does not work: whether its last turn ended well. None before the first."""

    @property
    def running(self) -> dict[str, Step]:
        return {id: step for id, step in self.steps.items() if step.state in ("runs", "waits")}

    def read(self, event: Event) -> None:
        """Take in one event of the journal."""
        match event["event"]:
            case "you.text":
                self._line(True, event["turn"], event["since"]).text = event["text"]
            case "voice.start":
                self._line(False, event["reply"], event["t"]).turn = event["turn"]
            case "voice.text":
                self._line(False, event["reply"], event["t"]).text = event["text"]
            case "words.send":
                if not self.busy:
                    self._begin()
                    if event["by"] != "aside":  # which may be about its last message
                        self.remark = ""
                words = self._line(True, event["turn"], event["since"])
                words.text, words.words = event["text"], event["id"]
                words.overheard = event["by"] == "overheard"
                self.task.append(words)
            case "words.read":
                for words in self.task:
                    words.read |= words.words == event["id"]
            case "step.start":
                if not (self.busy or event["by"]):  # it goes on by itself
                    self._begin()
                title = event["title"]
                # Turned back once, a call may be made again.
                self.steps = {
                    id: step
                    for id, step in self.steps.items()
                    if (step.state, step.title) != ("back", title)
                }
                step = self.steps.setdefault(event["id"], Step(title, event["tool"], event["by"]))
                step.state, step.began = "runs", self._clock()  # also if it has waited for you
            case "step.wait":
                self.steps[event["id"]].state = "waits"
            case "step.behind":
                self.steps[event["id"]].behind = True
            case "step.back":
                self._ends(event["id"], "back")
            case "step.print":
                step = self.steps[event["id"]]
                step.percent, step.last = event["percent"], _cut(event["text"], PRINT_CHARS)
                step.passed, step.failed, step.names = (
                    event["passed"],
                    event["failed"],
                    event["names"],
                )
            case "step.stop":
                self._ends(event["id"], "done", ok=event["ok"])
            case "agent.say":
                if not self.busy:
                    self._begin()
                self._writes(event)
            case "agent.needs":
                self.needs[event["id"]] = event["title"]
            case "you.click":
                self.needs.pop(event["id"], None)
                if step := self.steps.get(event["id"]):
                    step.began = self._clock()
            case "agent.done":
                self._writes(event)
                self.busy = event["more"]
                self.outcome = None if self.busy else event["ok"]
                self.ended = self._clock()
            case "agent.settle":
                self.question = ""

    def _line(self, yours: bool, number: int, since: float) -> Line:
        """The line of your turn, or of the voice's reply, with this number."""
        for line in reversed(self.lines):
            if number and (line.yours, line.number) == (yours, number):
                return line
        line = Line(yours, number, since)
        bisect.insort(self.lines, line, key=lambda other: other.since)
        return line

    def _writes(self, event: Event) -> None:
        self.question = event["asks"] or self.question
        if event["text"]:
            self.remark, self.wrote = " ".join(event["text"].split()), self._clock()

    def _begin(self) -> None:
        """A new piece of work, with what goes on and what has ended since the last one."""
        self.busy, self.began, self.outcome = True, self._clock(), None
        lasts = self.running
        self.steps = {
            id: step for id, step in self.steps.items() if id in lasts or step.ended > self.ended
        }
        self.task.clear()

    def _ends(self, id: str, state: str, *, ok: bool | None = True) -> None:
        """A step has ended. The steps stand in the order in which they did."""
        step = self.steps[id] = self.steps.pop(id)
        step.state, step.ok, step.ended = state, ok, self._clock()

    def sheet(self, news: bool = False) -> str:
        """What the voice has to know when it picks up, to tell you ``news`` or to hear you. Its
        example is one of passing words on, so news comes without: with it, the voice now and then
        answered the agent's report with "Okay, I'll tell it"."""
        said = [(line.yours, _cut(line.text, LINE_CHARS)) for line in self._agreed()[-LINES_TOLD:]]
        work = self.work() if news else f"{self.work()}\n{self.say.when_asked(self.answers())}"
        sheet = self.say.sheet(self.repo, said, work)
        return sheet if news else f"{sheet}{self.say.example}"

    def _agreed(self) -> list[Line]:
        """What you told the agent, and what the voice answered to that. The rest of the conversation
        is questions about the work, and news of it: with old answers and old news before it, the
        voice repeats them, and not what the sheet says now."""
        told = {
            line.number for line in self.lines if line.words and line.number and not line.overheard
        }
        return [line for line in self.lines if line.text and (line.words or line.turn in told)]

    def work(self) -> str:
        """What the agent is doing, in a few sentences."""
        say = self.say
        does = [say.runs(step, self._ago(step.began)) for step in self._runs[:STEPS_TOLD]]
        does += map(say.held, self.needs.values())
        does += map(say.paused, self._paused)
        if self.question and self.question not in self.remark:
            does.append(say.asked(self.question))
        if not self.busy:
            if self.outcome is None:
                return say.ready()
            ago, text = self._ago(self.ended), _cut(self.remark, OUTCOME_CHARS, end=QUESTION_CHARS)
            return "\n".join([say.finished(self.outcome, ago, text, more=bool(does)), *does])
        told = [say.working(self._ago(self.began)), *map(say.past, self._past), *does]
        if self.remark and (self.question or not self._runs):
            chars = LINE_CHARS + QUESTION_CHARS
            text = _cut(self.remark, chars, end=QUESTION_CHARS)
            told.append(say.remark(self._ago(self.wrote), text))
        for words in self.task[1:][-WORDS_TOLD:]:
            told.append(say.told(_cut(words.text, LINE_CHARS), words.read))
        return "\n".join(told)

    def answers(self) -> Answers:
        """What to say when you ask for the work. Left to find the words itself, the voice took a step
        that had ended for one that ran, and one that waited for your permission for one that was
        done."""
        say, needs, paused = self.say, list(self.needs.values()), self._paused
        waits = bool(needs or paused)
        counted = [step for step in self.steps.values() if step.counts]
        tests = [step for step in counted if step.state == "runs"]
        tests.sort(key=lambda step: step.failed)  # of several, the worst is the news
        tested = (tests or counted)[-1] if counted else None
        runs = [step for step in self._runs if not step.serves]
        now = say.now(runs[:STEPS_TOLD], needs, len(runs) - STEPS_TOLD, paused=paused)
        if self.busy:
            came = self._past[-1] if self._past and self._past[-1].tells and not waits else None
            return say.answers(now, came, tested, waits=waits)
        if self.outcome is None:
            return say.idle()
        if tested and tested.state != "runs" and tested.ended <= self.ended:
            tested = None  # its last message tells of that
        if self.question or not (runs or waits):
            servers = [step for step in self._runs if step.serves]
            behind = say.now(servers[:STEPS_TOLD], []) if servers else ""
            return say.over(self.outcome, self.question, self._came_out, behind, tested)
        return say.answers(now, None, tested, waits=waits)

    @property
    def _came_out(self) -> str:
        """The first sentence of its last message, if that says what came out. It does not if you have
        stopped the agent, if it only asks you something, or if a step has ended since: "The tests run
        in the background" is not true any more then."""
        first = next(iter(sentences(self.remark)), "")
        since = any(step.ended > self.ended for step in self.steps.values())
        says = self.outcome and not since and brief(first) and not first.endswith(ASKS)
        return first if says else ""

    @property
    def _runs(self) -> list[Step]:
        """The steps that go on, the agent's own before its subagents'. One that waits for your
        permission, or for you to finish, has not begun."""
        runs = [
            step for id, step in self.steps.items() if step.state == "runs" and id not in self.needs
        ]
        return sorted(runs, key=lambda step: step.by != "")

    @property
    def _paused(self) -> tuple[str, ...]:
        """Calls held by speech, before or after a permission decision."""
        return tuple(s.title for s in self.steps.values() if s.state == "waits")[:STEPS_TOLD]

    @property
    def _past(self) -> list[Step]:
        """The last steps that have ended."""
        return [s for s in self.steps.values() if s.state in ("done", "back")][-STEPS_TOLD:]

    def _ago(self, since: float) -> str:
        return self.say.time(self._clock() - since)


def _cut(text: str, chars: int, *, end: int = 0) -> str:
    """``text`` on one line. If it is too long it is cut between words, before its last ``end``
    characters."""
    text = " ".join(text.split())
    if len(text) <= chars:
        return text
    head, tail = text[: chars - end], text[len(text) - end :]
    if " " in head[len(head) // 2 :]:
        head = head.rpartition(" ")[0]
    if " " in tail[: end // 2]:
        tail = tail.partition(" ")[2]
    return f"{head}… {tail}" if tail else f"{head}…"
