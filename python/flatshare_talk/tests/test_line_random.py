"""Random talks against the line, in simulated time.

The server keeps to AmphionLive's protocol, and chance decides what its model does: after how long a
pause it answers, whether it passes your words on or keeps them, and whether it falls silent when you
speak over it. Every word of yours is a number that its blocks carry, so each can be followed. One in
seven is a mere "okay", if you say nothing else. In each talk some of the TROUBLES can happen too.

``TALKS=2000 pytest tests/test_line_random.py`` holds more of them."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosedOK

from flatshare_talk.ear import BLOCK, Ear
from flatshare_talk.floor import LONGEST_S, Floor
from flatshare_talk.journal import Journal
from flatshare_talk.line import BLOCK_S, Line, Said

from .fakes import LOUD, loud, silence, speech

TALKS = int(os.environ.get("TALKS", 60))
NOD = 7
NOISE = 9999
"""The number of a block that is loud and no word."""
TROUBLES = (
    "more",  # the model goes on by itself, also before you have heard its answer
    "late",  # the sound of a reply comes some blocks after its text
    "mute",  # a reply has no sound: it is empty, or the server takes it back as a repetition
    "first",  # it passes your words on before it says anything, and is made to speak then
    "garbled",  # it passes them on in a way that nobody can read
    "slow",  # it falls behind by some blocks
    "dies",  # the server ends the session
    "gaps",  # the page runs dry for more than a second
    "clicks",  # single blocks of noise
    "closes",  # the page is closed, and opened again a while later
)


class Session:
    """The model on the line. It does something with each block that it hears."""

    def __init__(self, process: Process) -> None:
        self.process, self.chance = process, process.chance
        self.closed = False
        self.out: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self.waiting: list[int] = []
        """The blocks that it is behind."""
        self.stuck = 0
        self.answered: set[int] = set()
        self.unanswered: list[int] = []
        self.quiet, self.spoken = 0, False
        """For how long you have been silent, and whether you have spoken since its last reply began."""
        self.news = self.sheet = ""
        self.news_in = self.speaks_in = 0
        """In how many blocks it tells the news, or is made to speak."""
        self.reply: str = ""
        """The number of the reply that it is giving."""
        self.taken_back = False
        """Nobody hears that one, so what it goes on to say is the answer."""
        self.steps: list[Callable[[], None]] = []
        """What is left to do of that. Then the page plays it to its end."""
        self.heard: Counter[int] = Counter()
        """How many blocks of each word it has heard."""

    def happens(self, trouble: str, p: float) -> bool:
        return trouble in self.process.troubles and self.chance.random() < p

    # What the line does with it ----------------------------------------------------------------

    async def send(self, data: str | bytes) -> None:
        await asyncio.sleep(0)
        if self.closed:
            raise ConnectionClosedOK(None, None)
        if isinstance(data, bytes):
            return self.hears(int(np.frombuffer(data, "<i2")[0]) - LOUD)
        match json.loads(data):
            case {"type": "session.start"} if (on := self.process.session) and not on.closed:
                self.says(type="error", message="another session is running")
            case {"type": "session.start", "instructions": sheet}:
                self.process.session, self.sheet = self, sheet
                self.says(type="session.ready")
            case {"type": "input.text", "text": text}:
                self.news, self.news_in = text, self.chance.randint(3, 18)
            case {"type": "playback.drained", "id": id} if id == self.reply:
                self.ends("eos")

    async def recv(self) -> str | bytes | None:
        return await self.out.get()

    async def close(self) -> None:
        await asyncio.sleep(0)
        self.closed = True
        self.out.put_nowait(None)

    def __aiter__(self) -> Session:
        return self

    async def __anext__(self) -> str | bytes:
        message = await self.out.get()
        if message is None or self.closed:
            raise StopAsyncIteration
        return message

    # What it does ------------------------------------------------------------------------------

    def says(self, **message: Any) -> None:
        self.out.put_nowait(json.dumps(message))

    def hears(self, word: int) -> None:
        self.waiting.append(word)
        if not self.stuck and self.happens("slow", 0.03):
            self.stuck = self.chance.randint(2, 6)
        if self.stuck:
            self.stuck -= 1
            return
        for _ in range(self.chance.choice([1, 2])):
            if self.waiting and not self.closed:
                self.steps_on(self.waiting.pop(0))

    def steps_on(self, word: int) -> None:
        if self.happens("dies", 0.004):
            self.closed = True
            return self.out.put_nowait(None)
        chance = self.chance.random
        if word > 0:
            self.heard[word] += 1
            self.quiet = self.quiet + 1 if word == NOISE else 0
            self.spoken, self.speaks_in = True, 0
            if word != NOISE and word not in self.answered and word not in self.unanswered:
                self.unanswered.append(word)
            if self.reply and chance() < 0.25:
                self.steps.clear()
                self.says(type="yield", prob=0.9)
                self.ends("yield")
            elif self.reply and chance() < 0.05:
                self.follows(self.unanswered)
        else:
            self.quiet += 1
        nobody_speaks = not any(self.waiting)  # else the line knows better than the model
        if self.speaks_in:
            self.speaks_in -= 1
            if not self.speaks_in and not self.reply and nobody_speaks:
                return self.says_something([], "made up")
        if self.steps:
            self.steps.pop(0)()
        elif self.reply:  # the page plays
            if not self.spoken and nobody_speaks and self.happens("more", 0.1):
                self.follows([], "answer" if self.taken_back else "made up")
        elif self.unanswered and not self.news_in and self.quiet >= self.chance.choice([5, 11, 11]):
            if self.happens("first", 0.3):
                self.answered.update(self.unanswered)
                self.unanswered = []
                self.passes_on()
                self.speaks_in = self.chance.randint(1, 12)
            else:
                self.says_something(self.unanswered)
        elif self.news_in and self.quiet > 6:
            self.news_in -= 1
            if not self.news_in:
                self.says_something([])

    def follows(self, words: list[int], text: str = "news") -> None:
        """Another reply begins before the page has played this one."""
        self.says(type="reply.done", reason="next_reply", text="")
        self.says_something(words, text)

    def says_something(self, words: list[int], text: str = "news") -> None:
        """A reply to ``words``, or to nothing that you have said."""
        text = "answer" if words else text
        self.unanswered, self.spoken = [], False
        self.answered.update(words)
        self.reply = self.process.number(text)
        self.says(type="reply.started")
        said = re.search(r'you say "(It\'s waiting for your answer: .*?)"', self.sheet)
        said = said[1] if words and said and self.chance.random() < 0.7 else text
        self.says(type="reply.text", delta=(text == "news" and self.news) or said)
        id, self.taken_back = self.reply, self.happens("mute", 0.15)
        if self.taken_back:
            self.process.mute.add(text)
            if self.chance.random() < 0.5:
                self.steps = [lambda: self.ends("eos")]
                return
        self.steps = [lambda: self.begins(id)]
        self.steps += [lambda: None] * self.chance.randint(1 - ("more" in self.process.troubles), 8)
        for _ in range(self.chance.choice([0, 1, 1, 2]) if words else 0):
            self.steps.insert(self.chance.randint(0, len(self.steps)), self.passes_on)
        if words and self.happens("garbled", 0.1):
            self.steps.insert(self.chance.randint(0, len(self.steps)), self.garbles)
        if self.happens("late", 0.5):
            self.steps[:0] = [lambda: None] * self.chance.randint(1, 6)
        if self.taken_back:
            self.steps.append(lambda: self.says(type="audio.retract", id=id))
        self.steps.append(lambda: self.says(type="audio.end", id=id))

    def begins(self, id: str) -> None:
        self.says(type="audio.segment", id=id)
        self.out.put_nowait(b"\1\0" * 100)

    def passes_on(self) -> None:
        given = {"text": "what it has understood", "kind": "task"}
        self.says(type="tool_call", name="delegate", arguments=given)

    def garbles(self) -> None:
        self.steps.clear()
        self.ends("tool_rejected")
        self.says(type="tool_call.rejected", reason="control_boundary")

    def ends(self, why: str) -> None:
        self.reply = ""
        self.says(type="reply.done", reason=why, text="")


class Process:
    """The voice's process: the model's server, and a scribe that is a while behind."""

    def __init__(self, chance: random.Random, troubles: set[str]) -> None:
        self.chance, self.troubles = chance, troubles
        self.session: Session | None = None
        self.replies: list[str] = []
        """What each was: an answer, news, or made up."""
        self.mute: set[str] = set()
        self.sessions: list[Session] = []

    def number(self, text: str) -> str:
        self.replies.append(text)
        return str(len(self.replies))

    async def dial(self) -> Any:
        self.sessions.append(Session(self))
        return self.sessions[-1]

    async def write(self, sound: bytes) -> str:
        for _ in range(self.chance.choice([1, 20, 300])):
            await asyncio.sleep(0)
        numbers = (int(n) - LOUD for n in np.frombuffer(sound, "<i2")[::BLOCK])
        return " ".join(str(n) for n in dict.fromkeys(numbers) if n > 0 and n != NOISE)


@dataclass
class Playing:
    id: str
    at: int = 0
    """The block with which it begins to be heard, when there is some of it."""
    left: int = 0
    pause: int = 0
    """How long the page runs dry before its last block."""
    whole: bool = False
    awaited: bool = False


class Page:
    """It plays the replies in their order, each two blocks after it came. What it has to say reaches
    the line a block later, when the line may have cut the reply off."""

    line: Line

    def __init__(self, chance: random.Random, troubles: set[str]) -> None:
        self.chance, self.troubles, self.now = chance, troubles, 0
        self.open = True
        self.replies: list[Playing] = []
        self.sounding, self.dry = False, 0
        self.heard: Counter[str] = Counter()
        """How many blocks you have heard of each reply."""
        self.tells: list[Callable[[], None]] = []

    def sound(self, pcm: bytes) -> None:
        if self.open:
            reply = self.replies[-1]
            reply.at, reply.left = self.now + 2, self.chance.randint(3, 60)
            if "gaps" in self.troubles and self.chance.random() < 0.2:
                reply.pause = self.chance.randint(1, 30)

    def cue(self, type: str, **fields: Any) -> None:
        if not self.open:
            return
        newest = self.replies[-1] if self.replies else None
        if type == "segment":
            if newest:
                newest.whole = True
            self.replies.append(Playing(fields["id"]))
        elif type == "hush":
            self.replies, self.sounding, self.dry = [], False, 0
        elif type == "end" and not (newest and newest.id == fields["id"]):
            self.tells.append(lambda: self.line.played(fields["id"]))
        elif type == "retract":
            if newest and not self.heard[newest.id]:
                newest.left = 0
        elif newest:
            newest.whole, newest.pause = True, 0
            newest.awaited |= type == "end"

    def plays(self) -> None:
        self.now += 1
        tells, self.tells = self.tells, []
        for tell in tells:
            tell()
        while self.replies and self.replies[0].whole and not self.replies[0].left:
            old = self.replies.pop(0)
            if not self.replies:
                self.falls_silent()
            if old.awaited:
                self.tells.append(lambda id=old.id: self.line.played(id))
        if not self.replies:
            return
        reply = self.replies[0]
        if not reply.left or self.now < reply.at or (reply.left == 1 and reply.pause):
            reply.pause -= bool(reply.pause and reply.left == 1)
            self.dry += 1
            if self.dry == 12:
                self.falls_silent()
            return
        starts, self.sounding = not self.sounding, True
        if starts or not self.heard[reply.id]:
            self.tells.append(lambda: self.line.sounds(reply.id))
        self.heard[reply.id] += 1
        self.dry, reply.left = 0, reply.left - 1

    def falls_silent(self) -> None:
        if self.sounding:
            self.tells.append(self.line.silent)
        self.sounding, self.dry = False, 0

    def closes(self) -> None:
        self.open, self.replies, self.sounding, self.tells = False, [], False, []
        self.line.leaves()


def script(chance: random.Random) -> list[int]:
    """What you say, block by block: the number of a word, or 0. You take breaths and pauses."""
    blocks, word = [0] * chance.randint(2, 8), 0
    for _ in range(chance.randint(1, 5)):
        for _ in range(chance.randint(1, 5)):
            word += 1
            blocks += [word] * chance.randint(3, 6) + [0] * chance.choice([0, 0, 1, 2])
        blocks += [0] * chance.choice([6, 9, 10, 12, 14, 16, 20, 25, 40, 70, 120])
    return blocks


def speaks(so_far: bool, event: str) -> bool:
    """Whether you speak after that event."""
    return {"you.start": True, "you.stop": False}.get(event, so_far)


async def talk(seed: int) -> None:
    chance = random.Random(seed)
    troubles = {trouble for trouble in TROUBLES if chance.random() < 0.3}
    now = 100.0
    journal, floor = Journal(clock=lambda: now), Floor(clock=lambda: now)
    process, page = Process(chance, troubles), Page(chance, troubles)
    said: dict[int, float] = {}
    over: dict[int, bool] = {}
    """Whether you heard the voice all the while you said that word."""
    has: list[int] = []
    """The words that the agent has."""
    turns: list[int] = []
    """The numbers of the turns that it has."""

    async def gets(turn: Said, _: str = "") -> None:
        await asyncio.sleep(0)
        has.extend(map(int, turn.text.split()))
        turns.append(turn.turn)

    line = page.line = Line(
        journal,
        floor,
        Ear(loud),
        page,
        process,
        sheet=lambda news: "",
        on_words=gets,
        on_aside=gets,
        nods=lambda said: said.text.isdigit() and int(said.text) % NOD == 0,
        clock=lambda: now,
    )
    blocks = script(chance)
    if "clicks" in troubles:
        blocks = [b or (NOISE if chance.random() < 0.05 else 0) for b in blocks]
    news = {chance.randrange(len(blocks)) for _ in range(chance.randint(0, 2))}
    closes = chance.randrange(len(blocks)) if "closes" in troubles else -1
    away, unheard = 0, 0
    for i, word in enumerate(blocks + [0] * 900):
        under_way = line.live or line.replying or line._news or line._reply or floor.yours
        if i > len(blocks) and not (under_way or page.tells or away):
            break
        now += BLOCK_S
        if i in news:
            line.tell("result done", "It has finished.")
        if i == closes:
            if not line._ear.speaking:  # of a word that has just begun it knows nothing yet
                said = {word: at for word, at in said.items() if now - at > 1.5 * BLOCK_S}
            page.closes()
            away = chance.randint(5, 80)
        if away:
            away, unheard = away - 1, word
            page.open = not away
        else:
            over[word] = line.replying and over.get(word, True)
            line.hear(speech(word) if word else silence())
            if word not in (0, NOISE, unheard):
                said.setdefault(word, now)
            page.plays()
        for _ in range(12):  # everybody does what there is to do
            await asyncio.sleep(0)
        # The ear is sure of a voice at its second block.
        alone = [
            word
            for word, at in said.items()
            if word not in has and word % NOD and 2 * BLOCK_S < now - at < LONGEST_S
        ]
        assert floor.yours or not alone, (
            f"at {now - 100:.2f} s an action may start, without {alone}"
        )
    # A word within which the model began to answer is at the end of one turn and the start of the next,
    # unless you said it over the voice. One that the page has cut in two may be there or not.
    twice = [word for word, next in itertools.pairwise(has) if word == next]
    assert not any(over[word] for word in twice), "it answers a word over which the voice spoke"
    has = [word for word, _ in itertools.groupby(has) if word in said]
    wanted = [word for word in said if word in has or word % NOD]
    assert has == wanted, "a word is lost, or comes twice, or in another order"
    assert not (line.live or line.replying or floor.yours), "it does not come to an end"
    heard = {process.replies[int(id) - 1] for id in page.heard}
    assert "made up" not in heard, "nobody has asked for that"
    assert not news or "news" in heard | process.mute, "news is not told"
    turns += [e["turn"] for e in journal.events if e["event"] == "words.drop"]
    shown = {e["turn"] for e in journal.events if e["event"] == "you.text"}
    assert shown == set(turns) and len(shown) == len(turns), "the page shows a turn that is none"
    names = [e["event"] for e in journal.events]
    assert names.count("voice.start") == names.count("voice.stop")
    yours = itertools.accumulate(names, speaks, initial=False)
    hasty = ("voice.pass", True) in zip(names, yours, strict=False)  # it does not hear you out
    if not (hasty or troubles & {"slow", "dies", "closes", "more"}):
        most = {word: max(session.heard[word] for session in process.sessions) for word in wanted}
        missed = [word for word in wanted if most[word] < blocks.count(word)]
        assert not missed, "no session has heard all of these"
    # That a reply begins to be heard, the page says a block later.
    noted = {e["reply"] for e in journal.events if e["event"] == "voice.text"}
    assert sum(blocks > 2 for blocks in page.heard.values()) <= len(noted) <= len(page.heard)
    await line.close()


@pytest.mark.parametrize("seed", range(TALKS))
def test_every_word_reaches_the_agent_once_and_no_action_comes_before_it(seed: int) -> None:
    asyncio.run(talk(seed))
