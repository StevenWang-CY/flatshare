"""One talk: you, the voice, the agent, and what they share.

::

    microphone -> Line -> your words, as the scribe writes them -> Agent -> events -> Journal
        speech <- Line <- a sheet: what was said, how the work stands <- Desk <-'

Every part notes what happens in the journal, and learns of the others' doings from it or through
the floor.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from .agent import Agent
from .cues import brief, joined, nods, of_stopping, question, sentences, stops
from .desk import Desk
from .ear import Ear
from .floor import Floor
from .journal import Event, Journal
from .line import Heard, Line, News, Said, Speaker, Voice
from .phrases import PHRASES
from .voice import SAY

logger = logging.getLogger(__name__)

ASKED_S = 3.0
"""How long a request for permission waits before the voice tells you of it, or reminds you. Whoever
looks at the page has answered it by then."""
REPORT, QUESTION = "report", "question"
"""What the news is about when the agent has written it: how its turn has ended, or what it asks you. Its
answer to a question of yours goes by the number of that, and a request for permission by its id."""
OVERLAPS_S = 1.0
"""How long before the end of a question people begin to answer it."""
RESULT_CHARS = 4000
"""The most of the agent's last message that the voice reads, as in its training."""


class Talk:
    def __init__(
        self,
        repo: Path,
        speaker: Speaker,
        voice: Voice,
        *,
        journal: Journal | None = None,
        ear: Ear | None = None,
        language: str = "en",
        **agent: Any,
    ) -> None:
        self.journal = journal or Journal()
        self.floor = Floor()
        self.desk = Desk(language, repo=repo.name)
        self.agent = Agent(
            repo, self.journal, self.floor, heard=self._has_heard, language=language, **agent
        )
        self.line = Line(
            self.journal,
            self.floor,
            ear or Ear(),
            speaker,
            voice,
            sheet=self.desk.sheet,
            on_words=self._words,
            on_aside=self._aside,
            nods=self._nods,
            language=language,
        )
        self._answer = ""
        """What the agent has written last, if that was an answer to you. When its turn ends with it, you
        know it."""
        self._waits: dict[str, News] = {}
        """What the agent waits for you to say or to allow, as you are told of it."""
        self._first = "", ""
        """What came out before its question, and what that is about."""
        self._answered = self.line.heard[-1]
        """The last thing that you had heard when you last said something that the agent has got."""
        self.journal.read(self.desk.read)
        self.journal.read(self._react)

    async def start(self) -> None:
        await asyncio.gather(self.agent.start(), self.line.start())

    async def close(self) -> None:
        self.journal.note("talk.close")
        await asyncio.gather(self.agent.close(), self.line.close())
        self.journal.close()

    def speak(self, language: str) -> None:
        """Go on in another language. Every exchange begins anew, so the next one is in it."""
        self.desk.say = PHRASES[language]
        self.line.language = self.agent.language = language
        self.journal.note("talk.language", language=language)

    async def told(self, message: dict[str, Any]) -> None:
        """What you do on the page."""
        match message:
            case {"type": "language", "language": "en" | "zh" as language}:
                self.speak(language)
            case {"type": "sounds", "id": str(id)}:
                self.line.sounds(id)
            case {"type": "gap", "ms": int(ms)}:
                self.line.gap(ms)
            case {"type": "silent"}:
                self.line.silent()
            case {"type": "left"}:
                self.line.leaves()
            case {"type": "played", "id": str(id)}:
                self.line.played(id)
            case {"type": "type", "text": str(text), **rest}:
                now = self.journal.now()
                await self._words(Said(int(rest.get("turn", 0)), text, now, now), by="key")
            case {"type": "stop"}:
                await self.agent.stop()
            case {"type": "click", "id": id, "allowed": bool(allowed)}:
                self.agent.clicked(id, allowed)

    async def _words(self, said: Said, *, by: str = "voice") -> None:
        # What you type may hold an output, and an error of make's ends with "Stop."
        order = said.text if by == "voice" else "".join(sentences(said.text)[:1])
        answers = by == "key" or self._answers(said)
        if stops(order) and not (answers and of_stopping(self.desk.question)):  # "Shall I stop it?"
            await self.agent.stop()
        # It knows then who has stopped it, and answers.
        await self.agent.send(said, by=by)

    async def _aside(self, said: Said, answer: str) -> None:
        # "Stop" is for the agent, whatever the voice makes of it. Of the tests it may say that they stop,
        # and do nothing about it.
        if stops(said.text) or (of_stopping(said.text) and of_stopping(answer)):
            await self._words(said)
        else:
            await self.agent.overhear(said, answer)

    def _has_heard(self, said: Said) -> bool:
        """Whether you had heard what the agent asks when you began to say that: as news, or from a voice
        that knew of it, when you asked how it goes."""
        asked = self._waits[QUESTION]
        return any(
            _asks(heard)
            and (heard.news is asked or heard.knew > asked.came)
            and said.since > heard.at - OVERLAPS_S
            for heard in self.line.heard
        )

    def _answers(self, said: Said) -> bool:
        """Whether a mere word is an answer: the last thing that you have heard is a question, and you
        have not answered it yet."""
        last = self.line.heard[-1]
        return last is not self._answered and said.since > last.at - OVERLAPS_S and _asks(last)

    def _nods(self, said: Said) -> bool:
        """Whether that is for nobody, as a mere "okay" is while the agent works."""
        if self._answers(said):
            return False
        waits = self.desk.busy or self.desk.needs or self.desk.question
        return nods(said.text, waits=bool(waits))

    def _react(self, event: Event) -> None:
        """What the voice is told, so that it speaks of its own accord: the agent's answer to a question
        of yours, that its work is done, or that it needs you."""
        match event:
            case {"event": "words.send", "since": since}:
                if since > self.line.heard[-1].at - OVERLAPS_S:
                    self._answered = self.line.heard[-1]
                if self.desk.needs:  # of a subagent. The agent's own request is withdrawn then
                    asyncio.get_running_loop().call_later(ASKED_S, self._reminds)
            case {"event": "words.drop"}:
                asyncio.get_running_loop().call_later(ASKED_S, self._reminds)
            case {"event": "agent.say", "text": text, "to": to, "asks": asks}:
                self._answer = text if to else ""
                if to:
                    self._tell(f"answer {to}", "progress", text, asks)
            case {"event": "agent.done", "ok": ok, "text": text, "asks": asks, "more": more}:
                if text != self._answer:
                    result = "result done" if ok else "result failed"
                    kind = "progress" if more or self.desk.running else result
                    self._tell(REPORT, kind, text, asks)
                self._answer = ""
            case {"event": "agent.settle"}:
                self._is_over()
            case {"event": "agent.needs", "id": id}:
                asyncio.get_running_loop().call_later(ASKED_S, self._requests, id)
            case {"event": "you.click", "id": id}:
                self._waits.pop(id, None)
                self.line.recall(id)

    def _requests(self, id: str) -> None:
        """Tell you what the agent needs your permission for, if it still does."""
        if title := self.desk.needs.get(id):
            self._waits[id] = self.line.tell(SAY, self.desk.say.needs(title), id, wants=True)

    def _reminds(self) -> None:
        """If something still waits for you, you hear once more for what. A mere word of yours was for
        nobody: it came too early for an answer, or a click is wanted. And if a subagent wants the click,
        the agent, which has your words, does not know of that."""
        for about, news in self._waits.items():
            if about == QUESTION or news.begun == 1:  # what wants a click stands on the page
                self.line.again(news)

    def _tell(self, about: str, kind: str, text: str, asks: str) -> None:
        """What the agent has written, for the voice to say if it is short, and else to tell you. Of a
        message that ends with a question you hear the first sentence, and the question unless you have
        answered it."""
        if asked := question(text):
            text = sentences(text)[0]
            text = "" if text in asked else text
        if asks:
            before = self._waits.get(QUESTION)  # this very one, and you may have heard it
            self._is_over()
            self._first, said = (text, about), joined(text, asks)
            kind, said = (SAY, said) if brief(said) else (kind, self.desk.say.puts(asks, text))
            self._waits[QUESTION] = news = self.line.tell(kind, said, QUESTION, wants=True)
            if before:
                news.came = before.came
        elif len(text) > RESULT_CHARS:
            half = RESULT_CHARS // 2 - 20
            self.line.tell(kind, f"{text[:half]}\n...[middle omitted]...\n{text[-half:]}", about)
        elif text:
            self.line.tell(SAY if brief(text) else kind, text, about)

    def _is_over(self) -> None:
        """Its question is. What came out before that is news all the same, if you have heard nothing of
        it."""
        self._waits.pop(QUESTION, None)
        first, about = self._first
        if self.line.recall(QUESTION):
            self._tell(f"{about}, before a question", "progress", first, "")


def _asks(heard: Heard) -> bool:
    """Whether the voice has ended with a question. A request for permission wants a click."""
    return heard.news.about == QUESTION if heard.news else question(heard.text) != ""
