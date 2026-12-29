"""The line: your conversation with the voice model.

Every 80 ms a block of the microphone goes to the model, and its speech comes back whenever it has
something to say, over you if need be. It decides when you have finished, when you interrupt, and
whether your words are for the agent. Which words they were is for the scribe to say.

Work is mostly silence, so the model is on the line only while somebody speaks:

- **It picks up** at your first syllable, which it hears from the start, and when there is news of
  the work. Each time it begins a session of its own, and a sheet from the desk is its memory. What
  it says about the work is as old as your question, and its context stays short however long the
  talk is.
- **It hangs up** a second after its answer, and at once after news. The GPU then belongs to others, and
  the ear listens. If you speak over it, another session hears that from your first syllable, whatever
  this one does: a model that speaks, or has been cut off, listens badly.
- **Your words go first.** News waits until you have had your answer and the line is free, and a few
  seconds more if you have been asked something. If you begin to speak before you hear it, it is told
  afterwards, and a question that you cut off is asked once more.

What you say until you hear an answer is a *turn*. It gets one answer, and is handed on once: as words
for the agent if the model passes it on, and otherwise as an aside with the answer you got. What you
say over the answer is the next turn. A mere "okay" is mostly for nobody, and nobody answers it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, WebSocketException

from .ear import BLOCK, Ear
from .floor import Floor
from .journal import Journal

logger = logging.getLogger(__name__)

BLOCK_S = 0.08
SILENCE = bytes(2 * BLOCK)
PREROLL = 6
"""The blocks that a session begins with: the two in which the ear has recognized your voice, and
the silence before them."""
BREATH = 4
"""The blocks without speech between two parts of what you say. The gaps within a word are shorter."""
KEPT = 250
"""The most blocks that wait for a session to open: 20 seconds."""
WAITS_S = 4.0
"""How long the model stays on the line for an answer, or for more of one. It gives one within two
seconds."""
STAYS_S = 1.0
"""How long it stays after its answer, in case you go on. The floor stays yours as long after a mere
"okay", for people begin with one and think: "Okay, so... don't touch the database."""
OPENS_S = 60.0
"""How long a session may take to open. If the voice's process has died, it loads again first."""
RETRY_S = 10.0
"""How long news waits when the voice has failed."""
YOURS_S = 4.0
"""How long it waits when you have been asked something, or have cut the voice off."""
CAPTION = 8
"""The blocks after which the scribe writes down what you have said so far."""
TEXT_EVERY_S = 0.25
BUSY_S = 5.0
"""How long the model's server may take to end the last session. It has one at a time."""


class Voice(Protocol):
    """The process of the voice model and the scribe."""

    async def dial(self) -> ClientConnection:
        """A connection to the model."""

    async def write(self, sound: bytes) -> str:
        """The words in ``sound``, 16-bit PCM at 16 kHz. None if nobody speaks in it."""


class Speaker(Protocol):
    """Where the speech goes: the page. It answers with :meth:`Line.sounds`, :meth:`Line.gap`,
    :meth:`Line.silent` and :meth:`Line.played`."""

    def sound(self, pcm: bytes) -> None:
        """Queue speech, 16-bit PCM at 48 kHz."""

    def cue(self, type: str, **fields: Any) -> None:
        """What to do with it: ``segment`` begins a reply, ``whole`` and ``end`` say that all of it
        has come, ``retract`` and ``hush`` drop it."""


class Block(NamedTuple):
    """80 ms of the microphone, when they ended, and whether there was speech in them."""

    at: float
    voiced: bool
    pcm: bytes


class Said(NamedTuple):
    """Words of yours in writing, and when you said the first of them and the last."""

    turn: int
    """0 if you have typed them."""
    text: str
    since: float
    at: float


@dataclass
class Turn:
    """What you say until the model answers."""

    number: int
    blocks: list[Block] = field(default_factory=list)
    captioned: int = 0
    """How many of them the scribe has written down for you to see."""
    written: str = ""
    """What it has written last."""
    text: asyncio.Task[str | None] | None = None
    """All of it in writing, once it is over. Empty if it is for nobody."""

    def said(self, text: str) -> Said:
        """Its words, which the scribe has written as ``text``."""
        return Said(self.number, text, self.first_word(), self.last_word())

    def first_word(self) -> float:
        return next(block.at for block in self.blocks if block.voiced)

    def last_word(self) -> float:
        """Time of the last voiced block, available even if transcription fails."""
        return next(block.at for block in reversed(self.blocks) if block.voiced)


@dataclass
class News:
    """Something about the work that you are to hear."""

    about: str
    """A name. Later news about the same takes its place."""
    text: str
    wants: bool
    """It wants something of you: an answer, or a click."""
    came: float
    begun: int = 0
    """How often you have heard it begin."""
    heard: bool = False
    """You have heard it to its end."""


@dataclass
class Reply:
    """What the model says at one time."""

    number: int
    turn: Turn | None
    """Your turn that it answers, until that is handed on. News answers none."""
    answers: int
    """That turn's number, or 0."""
    said_at: float | None
    """Its last word. The turn can go to the agent before playback begins."""
    news: News | None
    knew: float
    """When the sheet was written that it knows of the work."""
    text: str = ""
    noted: str = ""
    """As much of it as the journal has."""
    given: bool = False
    """The page has got sound of it."""
    heard: bool = False
    """You have heard some of it."""
    whole: bool = False
    """The model says no more of it."""


class Heard(NamedTuple):
    """Words of the voice that you have heard to their end, and when that was."""

    news: News | None
    """What they told you. None if they answered you."""
    text: str
    knew: float
    at: float


class Line:
    """``sheet`` writes what the model has to know, to tell you news or to hear you. ``on_words`` gets
    the turns that the model passes on, and ``on_aside`` the others, with the answer that you had.
    ``nods`` tells which words are for nobody."""

    def __init__(
        self,
        journal: Journal,
        floor: Floor,
        ear: Ear,
        speaker: Speaker,
        voice: Voice,
        *,
        sheet: Callable[[bool], str],
        on_words: Callable[[Said], Awaitable[None]],
        on_aside: Callable[[Said, str], Awaitable[None]],
        nods: Callable[[Said], bool] = lambda said: False,
        language: str = "en",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._journal, self._floor, self._ear = journal, floor, ear
        self._speaker, self._voice = speaker, voice
        self._sheet, self._on_words, self._on_aside = sheet, on_words, on_aside
        self._nods = nods
        self.language = language
        self._clock = clock
        self._tasks: set[asyncio.Task[Any]] = set()

        # The session.
        self._socket: ClientConnection | None = None
        self._opening: asyncio.Task[None] | None = None
        self._recent: deque[Block] = deque(maxlen=PREROLL)
        self._kept: deque[bytes] = deque(maxlen=KEPT)
        """What this session has yet to hear."""
        self._came = asyncio.Event()
        """There is more of it."""
        self._heard = 0
        """How many blocks it has heard."""
        self._until = 0.0
        """When it ends if nobody speaks."""
        self._knows = 0.0
        """When its sheet was written."""
        self._tells_from = 0.0
        """When news may call again. Not soon after the voice has failed, or when you are expected to
        speak and have not begun."""

        # You.
        self._turn = Turn(1)
        """What you say now."""
        self._yours_until = 0.0
        """Until when the floor stays yours after a mere "okay", as that may have been the beginning."""
        self._passing: str | None = None
        """The model has passed on what you say while you say it, in these words of its own."""
        self._caption: asyncio.Task[None] | None = None
        self._handing: asyncio.Task[None] | None = None
        """The last turn that is being handed on."""

        # The model.
        self._news: list[News] = []
        """What there is to tell when you have had your answer, in its order."""
        self._telling: News | None = None
        """What it has been told to say, and you have not heard."""
        self._reply: Reply | None = None
        """What it says, or has said and you still hear."""
        self._given: dict[str, Reply] = {}
        """The replies that the page has got, by the id of their sound."""
        self._plays: Reply | None = None
        """The one that you hear. The next one may have begun."""
        self.heard = [Heard(None, "", 0.0, 0.0)]
        """All those that you have heard to their end."""
        self._replies = 0
        self._noted_at = 0.0

    @property
    def live(self) -> bool:
        """The model is on the line, or about to be."""
        return self._socket is not None or self._opening is not None

    @property
    def replying(self) -> bool:
        """A reply is heard."""
        return self._plays is not None

    @property
    def _breathes(self) -> bool:
        """You say nothing at this moment, so what you have said can be handed on."""
        return not any(block.voiced for block in [*self._recent][-BREATH:])

    @property
    def _yours(self) -> Turn | None:
        """Your turn that the present reply answers, until it is handed on."""
        return self._reply.turn if self._reply else None

    @property
    def _owes(self) -> bool:
        """The model has something to say: you have spoken since its reply began, and it has not passed
        that on, or the page has yet to get some of the reply, or of the news."""
        if self._turn.blocks and self._passing is None:
            return True
        return not self._reply.given if self._reply else self._telling is not None

    async def start(self) -> None:
        """Have the model load, so that your first word does not wait for it."""
        await (await self._session()).close()

    async def close(self) -> None:
        self._hang_up()
        if self._tasks:
            _, late = await asyncio.wait(self._tasks, timeout=STAYS_S)
            for task in late:
                task.cancel()

    # Picking up and hanging up -------------------------------------------------------------------

    def _pick_up(self, why: str) -> None:
        self._journal.note("line.open", why=why)
        self._kept.clear()
        before = [block for block in self._turn.blocks if block not in self._recent]
        self._kept.extend(block.pcm for block in [*before, *self._recent])
        self._opening = self._do(self._open(news=why == "news"))

    async def _open(self, *, news: bool) -> None:
        began = self._clock()
        try:
            async with asyncio.timeout(OPENS_S):
                socket = await self._session(news=news)
        except (OSError, WebSocketException, RuntimeError) as error:
            why = str(error) or f"nothing came for {OPENS_S:.0f} seconds"
            logger.warning("the voice model does not answer: %s", why)
            self._opening, self._tells_from = None, self._clock() + RETRY_S
            return self._journal.note("line.lost", why=why)
        self._journal.note("line.ready", ms=round((self._clock() - began) * 1000))
        self._opening, self._socket, self._heard = None, socket, 0
        if news and self._news:
            self._telling = self._news.pop(0)
        elif news and not self._turn.blocks:  # it is out of date meanwhile
            return self._hang_up()
        # What has been kept is heard at twice the speed of speech or faster.
        stays = WAITS_S if self._telling or self._turn.blocks else STAYS_S
        self._stays(stays + len(self._kept) * BLOCK_S)
        self._do(self._listen(socket))
        if self._telling:
            await self._send({"type": "input.text", "role": "tool", "text": self._telling.text})
        self._do(self._feed(socket))

    async def _session(self, *, news: bool = False) -> ClientConnection:
        """A session with the model, which knows what is on the sheet."""
        self._knows = self._journal.now()
        start = {
            "type": "session.start",
            "mode": "delegation",
            "prompt_language": self.language,
            "instructions": self._sheet(news),
            "playback_feedback": True,
            "playback_edits": True,
        }
        until = self._clock() + BUSY_S
        while True:
            socket, answer = await self._voice.dial(), {}
            try:
                await socket.send(json.dumps(start))
                answer = json.loads(await socket.recv())
            finally:  # also if the line is hung up meanwhile
                if answer.get("type") != "session.ready":
                    await socket.close()
            if answer["type"] == "session.ready":
                return socket
            if self._clock() > until:
                raise RuntimeError(str(answer.get("message", answer)))
            await asyncio.sleep(0.05)

    def _hang_up(self) -> None:
        if self._opening is not None:
            self._opening.cancel()
            self._opening = None
            self._journal.note("line.close", heard=0)
        if self._socket is not None:
            self._journal.note("line.close", heard=self._heard)
            self._do(self._socket.close())
            self._socket = None
            self._came.set()  # the feeder ends

    def _stays(self, seconds: float) -> None:
        self._until = self._clock() + seconds

    def _gives_up(self) -> None:
        """Nobody says anything any more."""
        self._hang_up()
        if self._telling:  # the model has not come to it
            untold, self._telling = self._telling, None
            self._puts_back(untold)
            self._tells_from = self._clock() + RETRY_S
        self._drops()
        self._keep("")

    def leaves(self) -> None:
        """The page has closed, or lost its microphone. The line's clock stops with it, so what you have
        said is handed on now."""
        if self._ear.speaking:
            while self._ear.speaking:
                self._ear.hear(SILENCE)
            self._journal.note("you.stop")
        self._yours_until = 0.0
        self._recent.clear()
        if self._passing is not None:
            self._pass_on()
        self._break_off()
        self._keep("")
        self._settle()

    def _do(self, act: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(act)
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (error := task.exception()):
            logger.error("the line has failed", exc_info=error)

    # What you say ----------------------------------------------------------------------------------

    def hear(self, pcm: bytes) -> None:
        """One block of the microphone, 80 ms of 16-bit PCM at 16 kHz. It is the line's clock, and it
        waits for nobody: the floor is yours at once, however far behind the model is."""
        begins = self._ear.hear(pcm, replying=self.replying)
        block = Block(self._journal.now(), self._ear.voiced, pcm)
        self._recent.append(block)
        self._kept.append(pcm)
        self._came.set()
        if begins is False:
            self._journal.note("you.stop")
        if begins:
            self._begin()
        elif (self._ear.speaking or begins is False) and self._turn.blocks:
            self._turn.blocks.append(block)
        elif block.voiced and self._ear.speaking:  # you go on after your last turn
            self._turn.blocks.extend([*self._recent][-2:])
            if self._reply and self._reply.whole:  # as when you begin
                self._cut()
            if not self.live:
                self._pick_up("you")
        if self._passing is not None and self._breathes:
            self._pass_on()
        self._write_along()
        self._settle()
        now = self._clock()
        free = not (self.live or self._reply or self._ear.speaking)
        if self._news and free and now >= self._tells_from:
            self._pick_up("news")
        if self._ear.speaking or self._plays:
            self._stays(WAITS_S)
        elif now >= self._until and self._opening is None:
            self._gives_up()

    def _begin(self) -> None:
        """You begin to speak."""
        if self._reply and self._reply.whole:  # the model will not see that you interrupt
            self._cut()
        self._journal.note("you.start")
        self._tells_from = 0.0
        goes_on = bool(self._turn.blocks)
        self._turn.blocks.extend(self._recent)
        self._floor.speaks()
        if self._telling or (self._news and not (self._reply or goes_on)):
            # A model that has read the news talks of nothing else and misses your words, and one that
            # has not would answer from an old sheet. So they get a session of their own.
            self._break_off()
        if not self.live:
            self._pick_up("you")

    async def _feed(self, socket: ClientConnection) -> None:
        """Hand the model what it has not heard."""
        with contextlib.suppress(ConnectionClosed):  # the listener sees it too
            while await self._came.wait() and self._socket is socket:
                self._came.clear()
                while self._kept and self._socket is socket:
                    self._heard += 1
                    await socket.send(self._kept.popleft())

    async def _send(self, message: dict[str, Any]) -> None:
        if self._socket is not None:
            with contextlib.suppress(ConnectionClosed):
                await self._socket.send(json.dumps(message))

    # Where your words go ---------------------------------------------------------------------------

    def _write_along(self) -> None:
        """Have your turn written down as you speak, so that you see that you are heard. Until you hear
        the model's answer, it is not clear whether you go on with the turn before."""
        turn = self._turn
        new = len(turn.blocks) - turn.captioned
        if (self._yours and not self._reply.heard) or not new:
            return
        if self._caption and not self._caption.done():
            return
        if new >= CAPTION or not self._ear.speaking:
            turn.captioned = len(turn.blocks)
            self._caption = self._do(self._see(turn))

    async def _see(self, turn: Turn) -> None:
        text = await self._in_writing(turn)
        whole = turn is self._turn and turn.captioned == len(turn.blocks) and not self._ear.speaking
        if whole and text == "":
            self._turn = Turn(turn.number + 1)
            self._stays(STAYS_S)
            self._lets_go(turn)
        elif whole and text and self._reply and self._reply.heard:  # and the model talks on
            self._cut()

    async def _look_at(self, turn: Turn) -> None:
        """Take back the answer to a turn that was for nobody, which is mostly before it is heard."""
        assert turn.text is not None
        if await turn.text == "" and turn is self._yours and not self._turn.blocks:
            self._reply.turn = None
            self._break_off()
            self._lets_go(turn)

    def _lets_go(self, turn: Turn) -> None:
        """It was for nobody, unless a mere "okay" was only the beginning."""
        self._ignore(turn)
        if turn.written:
            self._yours_until = self._clock() + STAYS_S
        self._settle()

    def _ignore(self, turn: Turn) -> None:
        """Nobody gets it."""
        if turn.written:
            self._journal.note("words.drop", turn=turn.number, text=turn.written)

    async def _in_writing(self, turn: Turn) -> str | None:
        """Your turn so far, or nothing if that is for nobody: you have coughed, or said a mere "okay"."""
        text = await self._write(turn)
        return "" if text and self._nods(turn.said(text)) else text

    async def _write(self, turn: Turn) -> str | None:
        """Your turn so far, as the scribe writes it. None if the scribe does not answer."""
        # The same turn can grow while the scribe works on this recording.
        at = turn.last_word()
        try:
            text = await self._voice.write(b"".join(block.pcm for block in turn.blocks))
        except (OSError, WebSocketException, RuntimeError, TimeoutError) as error:
            logger.warning("the scribe does not answer: %s", error)
            return None
        if text:
            turn.written = text
            self._journal.note(
                "you.text", turn=turn.number, since=turn.first_word(), said_at=at, text=text
            )
        return text

    def _take(self) -> Turn | None:
        """The turn that the model answers, or else the one that you are in. The next one begins."""
        if self._reply and self._reply.turn:
            turn, self._reply.turn = self._reply.turn, None
            return turn
        if not self._turn.blocks:
            return None
        turn, self._turn = self._turn, Turn(self._turn.number + 1)
        return turn

    def _pass_on(self) -> None:
        """Hand on what the model takes for the agent's."""
        heard, self._passing = self._passing or "", None
        if turn := self._take():  # else it says so twice, or has made it up
            self._handing = self._do(self._post(self._handing, turn, self._on_words, heard))

    def _keep(self, answer: str) -> None:
        """The model has kept your words to itself. The agent gets to know them all the same."""
        if turn := self._take():
            act = self._post(self._handing, turn, lambda said: self._on_aside(said, answer))
            self._handing = self._do(act)

    async def _post(
        self,
        before: asyncio.Task[None] | None,
        turn: Turn,
        act: Callable[[Said], Awaitable[None]],
        heard: str = "",
    ) -> None:
        """Hand on a turn in writing, after the one ``before`` it. If the scribe does not answer, what it
        has written so far has to do, or what the model has ``heard``."""
        if before is not None:
            await asyncio.wait([before])
        try:
            text = await (turn.text or self._in_writing(turn))
            if text is None:
                text = turn.written or heard
            if text:
                await act(turn.said(text))
            else:  # the model has waited for more of it already
                self._ignore(turn)
        finally:
            if self._handing is asyncio.current_task():
                self._handing = None
            self._settle()

    def _settle(self) -> None:
        """The floor is free when all that you have said has been handed on."""
        pending = self._turn.blocks or self._yours or self._handing or self._ear.speaking
        if self._floor.yours and not pending and self._clock() >= self._yours_until:
            self._floor.settles()

    # What it is told -------------------------------------------------------------------------------

    def tell(self, kind: str, text: str, about: str = "", *, wants: bool = False) -> News:
        """News of the work: ``progress``, ``result`` and how it ended, or ``say`` for words that are to
        be said as they are. It is told when nobody speaks, in a session of its own, and of all news
        ``about`` the same only the latest."""
        news = News(about, f"{kind}\n{text}", wants, self._journal.now())
        self._news = [*(other for other in self._news if other.about != about), news]
        return news

    def again(self, news: News) -> None:
        """You may not have got that, so you hear it once more, unless you do right now."""
        now = self._plays.news if self._plays else self._telling
        if news is not now:
            self._puts_back(news)

    def _puts_back(self, untold: News) -> None:
        """It is told first when you have had your answer, unless there is later news about the same."""
        if all(news.about != untold.about for news in self._news):
            self._news.insert(0, untold)

    def recall(self, about: str) -> bool:
        """That is over, so you need not hear of it, unless you do already. Whether you have heard
        nothing of it."""
        untold = [news for news in (*self._news, self._telling) if news and news.about == about]
        self._news = [news for news in self._news if news.about != about]
        for reply in (self._plays, self._reply):
            if reply and reply.news and reply.news.about == about:
                reply.news = None  # nor again if you cut it off
        if self._telling and self._telling.about == about:
            self._telling = None
            self._break_off()
        return any(not news.begun for news in untold)

    # What it says ----------------------------------------------------------------------------------

    async def _listen(self, socket: ClientConnection) -> None:
        with contextlib.suppress(ConnectionClosed):
            async for message in socket:
                if self._socket is not socket:
                    return
                if not isinstance(message, bytes):
                    self._read(json.loads(message))
                elif self._reply:  # else it has been cut off
                    self._stays(WAITS_S)
                    self._speaker.sound(message)
        if self._socket is socket:  # nobody has hung up here
            logger.warning("the voice model has ended the session")
            self._tells_from = self._clock() + RETRY_S
            self._break_off()
            if self._ear.speaking:
                self._pick_up("you")

    def _read(self, message: dict[str, Any]) -> None:
        if str(message["type"]).startswith(("reply", "audio")):
            self._stays(WAITS_S)
        match message:
            case {"type": "reply.started"} if self._owes:
                self._answers()
            case {"type": "reply.started"}:  # it would make something up, and nobody hears that
                self._hang_up()
                self._says_no_more()
            case {"type": "reply.text", "delta": delta} if self._reply:
                self._reply.text += delta
                if self._clock() - self._noted_at >= TEXT_EVERY_S:
                    self._note_text()
            case {"type": "tool_call", "name": "delegate", "arguments": {"text": text}}:
                self._passes(str(text).strip())
            case {"type": "tool_call.rejected"}:  # it was one, and badly written
                self._passes("")
            case {"type": "audio.segment", "id": id} if self._reply:
                self._reply.given, self._given[id] = True, self._reply
                self._speaker.cue("segment", id=id)
            case {"type": "audio.end", "id": id}:
                self._speaker.cue("end", id=id)
            case {"type": "audio.retract", "id": id}:  # it has said that already
                self._speaker.cue("retract", id=id)
                if (reply := self._given.get(id)) and not reply.heard:
                    reply.given = False
            case {"type": "yield"}:
                self._cut()
            case {"type": "reply.done", "reason": why} if why != "next_reply":
                self._says_no_more()
            case {"type": "stats"}:
                self._journal.note(
                    "line.pace",
                    p50=message["frame_ms_p50"],
                    p95=message["frame_ms_p95"],
                    max=message["frame_ms_max"],
                    behind=self._heard + len(self._kept) - message["frame"],
                )
            case {"type": "error", "message": why}:
                logger.warning("the voice model: %s", why)

    def _answers(self) -> None:
        """A reply begins, and takes the place of the one before. But if you have heard that one, this
        one answers what you say over it, and you may be in the middle of a word."""
        if self._reply and self._reply.heard:
            return self._cut()
        if self._reply:
            self._reply.whole = True
        self._drops()
        turn = self._take()
        self._replies += 1
        number = turn.number if turn else 0
        self._reply = Reply(
            self._replies,
            turn,
            number,
            turn.last_word() if turn else None,
            self._telling,
            self._knows,
        )
        if self._passing is not None:
            self._pass_on()
        elif turn:
            turn.text = self._do(self._in_writing(turn))
            self._do(self._look_at(turn))

    def _passes(self, heard: str) -> None:
        """The model takes your words for the agent's. If you still speak, they go with your next
        breath."""
        turn = self._yours or self._turn
        self._journal.note(
            "voice.pass",
            turn=turn.number if turn.blocks else 0,
            said_at=turn.last_word() if turn.blocks else None,
            text=heard,
        )
        self._passing = heard
        if self._yours or self._breathes:
            self._pass_on()

    def _says_no_more(self) -> None:
        """The model has said all of its reply, or all that you will hear."""
        self._speaker.cue("whole")
        if self._reply:
            self._reply.whole = True
            self._ends()

    def _ends(self) -> None:
        """A reply is over when it has been said, and you have heard what the page has of it."""
        reply = self._reply
        if reply and reply.whole and (not reply.given or (reply.heard and not self._plays)):
            self._over()

    def _over(self, *, cut: bool = False) -> None:
        """Nothing more comes of the reply."""
        reply = self._reply
        assert reply is not None
        self._drops()
        if self._owes and not reply.heard:
            self._stays(WAITS_S)
        elif self._owes:  # an answer to what you have said over it
            self._hang_up()
            self._pick_up("you")
        elif reply.answers and not cut:
            self._stays(STAYS_S)
        else:
            self._hang_up()
            if cut or (reply.news and reply.news.wants):
                self._tells_from = self._clock() + YOURS_S

    def _drops(self) -> None:
        """There is no reply any more. If you have heard it, it was the answer to your turn. If not, the
        turn goes on."""
        if turn := self._yours:
            if self._reply.heard:
                self._keep(self._reply.text.strip())
            else:
                blocks = turn.blocks + self._turn.blocks
                self._turn = Turn(turn.number, blocks, written=turn.written)
        self._reply = None

    def _cut(self) -> None:
        """You have cut the reply off."""
        self._hush()
        if self._reply:
            if self._reply.heard:
                self._passing = None  # that was half of what you say over it
            self._over(cut=True)

    def _break_off(self) -> None:
        """The reply ends here, and the session."""
        self._hush()
        self._drops()
        self._hang_up()

    def _hush(self) -> None:
        """The page plays nothing more of what it has got. News that you have not heard is still to be
        told, and so is a question that you have not heard to its end, once more."""
        untold, self._telling = self._telling, None
        reply = self._plays or self._reply
        news = reply.news if reply else None
        if news and news.wants and news.begun == 1 and not news.heard:
            untold = news
        if untold:
            self._puts_back(untold)
        self._speaker.cue("hush")
        self._falls_silent(cut=True)
        self._given.clear()

    # What the page plays of it ---------------------------------------------------------------------

    def sounds(self, id: str) -> None:
        """The page begins to play the reply with this sound."""
        if reply := self._given.get(id):  # else it was cut off meanwhile
            if before := self._plays:  # it was followed at once
                self._heard_out(before)
                self._falls_silent(cut=False)
            self._plays, self._telling = reply, None
            if reply.news and not reply.heard:
                reply.news.begun += 1
            reply.given = reply.heard = True  # even if the server has just taken it back
            self._journal.note(
                "voice.start", reply=reply.number, turn=reply.answers, said_at=reply.said_at
            )
            self._note_text()

    def gap(self, ms: int) -> None:
        """The page had nothing to play for so long, in the middle of a reply."""
        self._journal.note("voice.gap", ms=ms)

    def silent(self) -> None:
        """You hear nothing of the voice any more. The page says so just before a reply is played to its
        end, and when it has had nothing to play for a second."""
        if self._plays and self._plays.whole:  # then that was no pause
            self._heard_out(self._plays)
        self._falls_silent(cut=False)
        self._ends()

    def played(self, id: str) -> None:
        """The page has played a reply to its end. The model then declares it done."""
        if (reply := self._given.get(id)) and reply.heard:  # else no sound of it has come
            self._heard_out(reply)
        self._do(self._send({"type": "playback.drained", "id": id}))

    def _heard_out(self, reply: Reply) -> None:
        self.heard.append(Heard(reply.news, reply.text, reply.knew, self._journal.now()))
        if reply.news:
            reply.news.heard = True

    def _falls_silent(self, *, cut: bool) -> None:
        if self._plays:
            self._note_text()
            self._journal.note("voice.stop", reply=self._plays.number, cut=cut)
            self._plays = None

    def _note_text(self) -> None:
        """What it says is noted while you hear it. An answer that is taken back leaves no trace."""
        if self._plays and (text := self._plays.text.strip()) != self._plays.noted:
            self._plays.noted, self._noted_at = text, self._clock()
            self._journal.note("voice.text", reply=self._plays.number, text=text)
