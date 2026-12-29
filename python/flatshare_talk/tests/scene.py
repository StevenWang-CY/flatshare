"""A whole talk on a stage: you, the page, and stand-ins for the voice model, the scribe and Claude Code."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from flatshare_talk.ear import STOPS_AFTER, Ear
from flatshare_talk.journal import Journal
from flatshare_talk.line import BLOCK_S, YOURS_S, Speaker
from flatshare_talk.talk import Talk

from .fakes import FakeClaude, FakeSpeaker, FakeVoice, loud, said, silence, until


class Scene:
    def __init__(self, repo: Path, voice: FakeVoice, speaker: Speaker) -> None:
        self.voice, self.claude, self.speaker = voice, FakeClaude(), speaker
        self.requests: dict[str, asyncio.Task[Any]] = {}
        self.now = 100.0
        self.talk = Talk(
            repo,
            speaker,
            voice,
            journal=Journal(clock=lambda: self.now),
            ear=Ear(loud),
            transport=self.claude,
            cli_path="/usr/bin/true",
        )
        for part in (self.talk.floor, self.talk.line, self.talk.desk):
            part._clock = lambda: self.now

    def hear(self, *blocks: bytes) -> None:
        for block in blocks:
            self.now += BLOCK_S
            self.talk.line.hear(block)

    async def wait(self, seconds: float) -> None:
        for _ in range(round(seconds / BLOCK_S)):
            self.hear(silence())
            await asyncio.sleep(0.001)

    async def say(self, text: str) -> None:
        """You say something, and the model is on the line and hears it."""
        self.hear(*said(text), *[silence()] * STOPS_AFTER)
        await until(lambda: self.talk.line._socket is not None)

    async def nods(self, word: str) -> None:
        """You say a mere word, and it is for nobody."""
        dropped = self.names.count("words.drop")
        await self.say(word)
        await self.wait(0.4)
        assert self.names.count("words.drop") == dropped + 1

    async def tell(self, text: str) -> None:
        """You say something for the agent, and the model passes it on."""
        await self.say(text)
        await self.passes(text)

    async def passes(self, text: str) -> None:
        # After barge-in the previous session has closed. Wait for the one that hears this turn.
        await until(lambda: self.talk.line._socket is not None)
        arguments = {"text": text, "kind": "task"}
        call = {"type": "tool_call", "frame": 1, "name": "delegate", "arguments": arguments}
        sent = len(self.claude.messages)
        await self.voice.send(call)
        await until(lambda: len(self.claude.messages) == sent + 1)

    async def type(self, text: str) -> None:
        """You type something, and the agent reads it."""
        await self.talk.told({"type": "type", "text": text})
        self.claude.reads()
        await until(lambda: not self.talk.floor.unread)

    async def speaks(self, text: str) -> None:
        """The model answers, and you begin to hear it."""
        await self.voice.send(
            {"type": "reply.started", "frame": 9},
            {"type": "reply.text", "frame": 9, "delta": text},
            {"type": "audio.segment", "id": "1"},
            text.encode(),
        )
        await until(lambda: self.talk.line._reply and self.talk.line._reply.given)
        await self.talk.told({"type": "sounds", "id": "1"})

    async def is_heard(self) -> None:
        """You hear it to its end."""
        await self.talk.told({"type": "silent"})
        await self.talk.told({"type": "played", "id": "1"})
        await self.voice.send({"type": "reply.done", "frame": 12, "reason": "eos", "text": "..."})
        await until(lambda: self.talk.line._reply is None)

    async def answers(self, text: str = "Okay.") -> None:
        """The model answers, and you hear it, in no time."""
        await self.speaks(text)
        await self.is_heard()

    async def is_done(self, text: str = "", **more: object) -> None:
        """The agent's turn ends."""
        turns = self.names.count("agent.done")
        self.claude.ends(text, **more)
        await until(lambda: self.names.count("agent.done") == turns + 1)

    async def is_told(self) -> str:
        """The line is free, and the model is told what is new."""
        told = len(self.voice.told)
        self.talk.line._hang_up()
        self.now += YOURS_S
        self.hear(silence())
        await until(lambda: len(self.voice.told) == told + 1)
        return self.voice.told[-1]

    async def hears_news(self) -> str:
        """And you hear it."""
        news = await self.is_told()
        await self.answers()
        return news

    @property
    def news(self) -> list[str]:
        """What the voice has yet to tell."""
        return [news.text for news in self.talk.line._news]

    @property
    def read(self) -> list[str]:
        """What the agent has got to read."""
        return [message["message"]["content"] for message in self.claude.messages]

    @property
    def names(self) -> list[str]:
        return [e["event"] for e in self.talk.journal.events]


@asynccontextmanager
async def scene(repo: Path, speaker: Speaker) -> AsyncIterator[Scene]:
    async with FakeVoice() as voice:
        s = Scene(repo, voice, speaker)
        await s.talk.start()
        try:
            yield s
        finally:
            await s.talk.close()


def play(
    repo: Path, act: Callable[[Scene], Awaitable[None]], speaker: Speaker | None = None
) -> None:
    async def whole() -> None:
        async with asyncio.timeout(30), scene(repo, speaker or FakeSpeaker()) as s:
            await act(s)

    asyncio.run(whole())
