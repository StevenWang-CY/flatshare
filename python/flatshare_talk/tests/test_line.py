"""The conversation with the voice model: picking up, hanging up, news, and where your words go."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest
from websockets.asyncio.client import unix_connect

from flatshare_talk import line
from flatshare_talk.ear import STARTS_AFTER, STOPS_AFTER, Ear
from flatshare_talk.floor import Floor
from flatshare_talk.journal import Journal
from flatshare_talk.line import (
    BLOCK_S,
    BREATH,
    KEPT,
    PREROLL,
    RETRY_S,
    STAYS_S,
    WAITS_S,
    YOURS_S,
    Line,
    Said,
)

from .fakes import FakeSpeaker, FakeVoice, loud, said, silence, until, written


class Scene:
    def __init__(self, voice: FakeVoice) -> None:
        self.voice, self.speaker = voice, FakeSpeaker()
        self.now, self.sheet = 100.0, "The agent is ready."
        self.sheets: list[bool] = []
        """For each sheet, whether it was for news."""
        self.words: list[tuple[int, str]] = []
        self.asides: list[tuple[int, str, str]] = []
        self.said: list[Said] = []
        self.journal, self.floor = Journal(clock=lambda: self.now), Floor(clock=lambda: self.now)
        self.line = Line(
            self.journal,
            self.floor,
            Ear(loud),
            self.speaker,
            voice,
            sheet=self._sheet,
            on_words=self._on_words,
            on_aside=self._on_aside,
            nods=lambda said: said.text in ("Mm-hmm.", "Okay."),
            clock=lambda: self.now,
        )

    def _sheet(self, news: bool) -> str:
        self.sheets.append(news)
        return self.sheet

    async def _on_words(self, said: Said) -> None:
        self._gets(said)
        self.words.append((said.turn, said.text))

    async def _on_aside(self, said: Said, answer: str) -> None:
        self._gets(said)
        self.asides.append((said.turn, said.text, answer))

    def _gets(self, said: Said) -> None:
        assert self.floor.yours, "an action that waits is let go when the agent has your words"
        self.said.append(said)

    async def hear(self, *blocks: bytes) -> None:
        for block in blocks:
            self.now += BLOCK_S
            self.line.hear(block)
            await asyncio.sleep(0)

    async def wait(self, seconds: float) -> None:
        await self.hear(*[silence()] * round(seconds / BLOCK_S))

    async def begin(self, text: str) -> None:
        """You speak, and go on speaking. The model is on the line and hears it."""
        await self.hear(*said(text))
        await until(lambda: self.line._socket is not None and not self.line._kept)

    async def say(self, text: str) -> None:
        await self.hear(*said(text), *[silence()] * STOPS_AFTER)
        await until(lambda: self.line._socket is not None and not self.line._kept)

    async def calls(self, text: str) -> None:
        """The model takes what it has heard for words for the agent. ``text`` is its writing."""
        arguments = {"text": text, "kind": "task"}
        await self.model(type="tool_call", name="delegate", arguments=arguments)

    async def answer(self, text: str = "Eleven tests have passed.", id: str = "1") -> None:
        """The model answers, and the page plays it."""
        cues = len(self.speaker.cues)
        await self.voice.send(
            {"type": "reply.started", "frame": 9},
            {"type": "audio.segment", "id": id},
            {"type": "reply.text", "frame": 9, "delta": text},
            b"\1\0" * 480,
            {"type": "audio.end", "id": id},
        )
        await until(lambda: len(self.speaker.cues) == cues + 2)
        self.line.sounds(id)

    async def ends(self) -> None:
        """The answer has been played."""
        self.line.silent()
        await self.voice.send({"type": "reply.done", "frame": 9, "reason": "eos", "text": "..."})
        await until(lambda: not (self.line._reply or self.line._handing))

    async def news(self, text: str = "All 20 tests pass.", about: str = "", **more: bool) -> None:
        """There is news, and the model has been told."""
        told = len(self.voice.told)
        self.line.tell("result done", text, about, **more)
        await self.wait(0.2)
        await until(lambda: len(self.voice.told) == told + 1)

    async def is_followed(self) -> None:
        """The model answers half of what you say, and then all, before the page plays the first."""
        await self.begin("How is it going?")
        await self.voice.send(
            {"type": "reply.started", "frame": 9},
            {"type": "audio.segment", "id": "1"},
            {"type": "reply.text", "frame": 9, "delta": "Eleven tests have passed."},
            b"\1\0" * 480,
        )
        await until(lambda: self.speaker.sounds)
        await self.begin("And the linter?")
        await self.model(type="reply.done", reason="next_reply", text="")

    async def yields(self) -> None:
        """The model hears that you interrupt."""
        reply = self.line._reply
        if reply and reply.heard and self.line._turn.blocks:
            return await self.is_heard_anew(type="yield", prob=0.9)
        await self.voice.send({"type": "yield", "frame": 9, "prob": 0.9})
        await until(lambda: not self.line._reply)

    async def is_heard_anew(self, **message: Any) -> None:
        """With that from the server the reply is over, and another session hears what you say."""
        sessions = len(self.voice.sessions)
        await self.voice.send(message)
        await until(lambda: len(self.voice.sessions) == sessions + 1 and self.voice.words)
        assert self.calls_for()[-1] == "you"

    async def model(self, **message: Any) -> None:
        """The model's server sends this, and the line has read it."""
        await self.voice.send({"frame": 9, **message}, {"type": "stats", **PACE})
        self._paces = getattr(self, "_paces", 0) + 1
        await until(lambda: self.names().count("line.pace") == self._paces)

    def calls_for(self) -> list[str]:
        """Why the model picked up, each time."""
        return [e["why"] for e in self.journal.events if e["event"] == "line.open"]

    def names(self, prefix: str = "") -> list[str]:
        return [e["event"] for e in self.journal.events if e["event"].startswith(prefix)]


PACE = {"frame_ms_p50": 30, "frame_ms_p95": 40, "frame_ms_max": 50, "frame": 0}


def play(act: Callable[[Scene], Awaitable[None]]) -> None:
    @asynccontextmanager
    async def scene() -> AsyncIterator[Scene]:
        async with FakeVoice() as voice:
            s = Scene(voice)
            try:
                yield s
            finally:
                await s.line.close()

    async def whole() -> None:
        async with asyncio.timeout(10), scene() as s:
            await act(s)

    asyncio.run(whole())


# Picking up and hanging up


def test_leaving_before_the_model_picks_up_closes_the_line() -> None:
    async def act(s: Scene) -> None:
        s.voice.loads.clear()
        await s.hear(*said("Don't touch the database yet."))
        assert s.names("line") == ["line.open"]
        s.line.leaves()
        assert s.names("line") == ["line.open", "line.close"]
        s.voice.loads.set()

    play(act)


def test_the_model_picks_up_at_your_first_syllable_and_hears_it_from_the_start() -> None:
    async def act(s: Scene) -> None:
        await s.line.start()
        assert len(s.voice.sessions) == 1, "it has loaded"
        await s.hear(*[silence(n) for n in range(40)])
        assert len(s.voice.sessions) == 1, "nobody speaks"
        s.sheet = "Now: Run the tests, for 32 seconds."
        spoken = said("How is it") + [silence(n) for n in range(6)]
        await s.hear(*spoken)
        # The ear is sure at the second block, and the model hears the silence before the first too.
        heard = [silence(n) for n in range(40)][STARTS_AFTER - PREROLL :] + spoken
        await until(lambda: len(s.voice.blocks) == len(heard))
        assert s.voice.blocks == heard
        [_, session] = s.voice.sessions
        assert session["mode"] == "delegation"
        assert session["instructions"] == "Now: Run the tests, for 32 seconds."
        assert s.names("line") == ["line.open", "line.ready"]

    play(act)


def test_it_hangs_up_after_its_answer_and_knows_nothing_of_it_the_next_time() -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.answer()
        await s.wait(2 * WAITS_S)
        assert s.line.live, "it is still heard"
        s.line.played("1")
        await until(lambda: {"type": "playback.drained", "id": "1"} in s.voice.heard)
        await s.ends()
        assert s.speaker.sounds == [b"\1\0" * 480]
        assert [cue["type"] for cue in s.speaker.cues] == ["segment", "end", "whole"]
        assert s.names("voice") == ["voice.start", "voice.text", "voice.stop"]
        await s.wait(STAYS_S - 0.2)
        assert s.line.live, "you may go on"
        await s.wait(0.4)
        assert not s.line.live
        await s.say("And now?")
        assert len(s.voice.sessions) == 2

    play(act)


def test_a_model_that_says_nothing_is_not_waited_for_and_the_agent_gets_your_words() -> None:
    async def act(s: Scene) -> None:
        await s.say("Don't push anything.")
        await s.wait(WAITS_S - 1)
        assert s.line.live and s.floor.yours
        await s.wait(2.2)
        assert not s.line.live
        await until(lambda: not s.floor.yours)
        assert s.asides == [(1, "Don't push anything.", "")]

    play(act)


def test_you_speak_while_the_last_session_still_ends() -> None:
    async def act(s: Scene) -> None:
        s.voice.refuses = 2
        spoken = said("Use the staging config for now")
        await s.hear(*spoken)
        await until(lambda: s.line._socket is not None)
        await s.hear(silence(7))
        await until(lambda: s.voice.blocks[-1:] == [silence(7)])
        assert s.voice.blocks[-13:] == [*spoken, silence(7)], "nothing is lost meanwhile"

    play(act)


def test_a_reply_that_never_ends_holds_nobody_up() -> None:
    async def act(s: Scene) -> None:
        await s.news()
        await s.model(type="reply.started", forced=True)
        await s.model(type="reply.text", delta="All")
        await s.wait(WAITS_S + 0.2)
        assert not s.line.live and not s.names("voice")
        # The page has all of the next one, and does not play it.
        await s.say("How is it going?")
        await s.voice.send(
            {"type": "reply.started", "frame": 9}, b"Eleven", {"type": "stats", **PACE}
        )
        await until(lambda: s.speaker.sounds)
        await s.wait(WAITS_S + 0.2)
        await until(lambda: not s.floor.yours)
        assert s.asides == [(1, "How is it going?", "")], "you have not heard an answer"
        await s.news("They fail.")

    play(act)


@pytest.mark.parametrize("why", ["eos", "next_reply"])
def test_a_reply_without_a_sound_is_no_answer(why: str) -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.model(type="reply.started")
        await s.model(type="reply.done", reason=why, text="")
        assert s.line.live and s.floor.yours, "it still owes you one"
        await s.answer("Eleven tests have passed.")
        await s.ends()
        assert s.asides == [(1, "How is it going?", "Eleven tests have passed.")]

        await s.wait(STAYS_S + 0.2)
        await s.news()
        await s.model(type="reply.started")
        await s.model(type="reply.done", reason=why, text="")
        await s.wait(STAYS_S + 1)
        assert s.line.live, "it has yet to tell it"
        await s.answer("All 20 tests pass.", id="2")
        await s.ends()
        assert not s.line.live

    play(act)


@pytest.mark.parametrize("heard", [False, True])
def test_a_reply_that_the_server_takes_back_is_an_answer_only_if_you_hear_it(heard: bool) -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.voice.send(
            {"type": "reply.started", "frame": 9},
            {"type": "reply.text", "frame": 9, "delta": "Eleven."},
            {"type": "audio.segment", "id": "1"},
            b"Eleven.",
        )
        await s.model(type="audio.retract", id="1")  # it takes it for a repetition
        assert s.speaker.cues[-1] == {"type": "retract", "id": "1"}
        if heard:  # the page had begun to play it, and goes on
            s.line.sounds("1")
        await s.model(type="reply.done", reason="next_reply", text="...")
        await s.voice.send(
            {"type": "reply.started", "frame": 12},
            {"type": "reply.text", "frame": 12, "delta": "Twelve."},
            {"type": "audio.segment", "id": "2"},
            b"Twelve.",
        )
        await until(lambda: (b"Twelve." in s.speaker.sounds) is s.line.live is not heard)
        if not heard:
            s.line.sounds("2")
            await s.model(type="reply.done", reason="eos", text="...")
        s.line.silent()
        await until(lambda: s.asides)
        assert s.asides == [(1, "How is it going?", "Eleven." if heard else "Twelve.")]

    play(act)


def test_a_model_that_dies_picks_up_again_and_what_you_said_is_not_lost() -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.answer()
        await s.voice.dies()
        await until(lambda: not s.line.live)
        assert s.names("voice")[-1] == "voice.stop" and s.speaker.cues[-1] == {"type": "hush"}
        await s.begin("Leave the")
        await s.voice.dies()
        await until(lambda: len(s.voice.sessions) == 3)
        await s.say("database alone.")
        await s.calls("database alone")
        await until(lambda: s.words)
        assert s.asides == [(1, "How is it going?", "Eleven tests have passed.")]
        assert s.words == [(2, "Leave the database alone.")]

    play(act)


@pytest.mark.parametrize("why", ["it did not start", "it hangs up at once"])
def test_a_model_that_cannot_be_reached_is_told_of(why: str) -> None:
    async def act(s: Scene) -> None:
        async def slam(_: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            writer.close()

        async def dial() -> Any:
            if why == "it did not start":
                raise RuntimeError(why)
            return await unix_connect(f"{s.voice.path}-", "ws://voice/")

        async with await asyncio.start_unix_server(slam, f"{s.voice.path}-"):
            s.voice.dial, s.voice.writes = dial, False  # type: ignore[method-assign]
            s.line.tell("result done", "All 20 tests pass.")
            await s.wait(0.1)
            await until(lambda: "line.lost" in s.names())
            await s.wait(1)
            assert s.names("line") == ["line.open", "line.lost"], "it tries again when you speak"
            await s.wait(RETRY_S)
            await until(lambda: s.names("line").count("line.lost") == 2)
            s.line.recall("")
            await s.hear(*said("Is anybody there?") * KEPT)
            assert s.names("line").count("line.open") == 3
            assert len(s.line._kept) == KEPT, "a talk without a voice does not fill the memory"
            await s.wait(WAITS_S + 1)
            await until(lambda: not s.floor.yours)  # and it does not hold up the agent

    play(act)


def test_a_model_that_hangs_does_not_keep_your_words(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(line, "OPENS_S", 0.05)

    async def act(s: Scene) -> None:
        s.voice.loads.clear()
        await s.hear(*said("Don't touch the database yet."), *[silence()] * STOPS_AFTER)
        await until(lambda: "line.lost" in s.names())
        assert "nothing came" in s.journal.events[-1]["why"]
        await s.wait(WAITS_S)
        await until(lambda: not s.floor.yours)
        assert s.asides == [(1, "Don't touch the database yet.", "")]
        s.voice.loads.set()

    play(act)


@pytest.mark.parametrize("answer", ["", "Okay, I'll"])
def test_when_the_voice_s_process_dies_the_agent_gets_what_you_have_seen(answer: str) -> None:
    async def act(s: Scene) -> None:
        await s.say("Don't touch the database yet.")
        await until(lambda: "you.text" in s.names())
        if answer:
            await s.answer(answer)
        s.voice.writes = False  # the scribe is in the same process
        await s.voice.dies()
        await until(lambda: not s.line.live)
        await s.wait(WAITS_S + 0.2)
        await until(lambda: not s.floor.yours)
        assert s.asides == [(1, "Don't touch the database yet.", answer)]

    play(act)


def test_a_page_that_closes_leaves_nothing_behind() -> None:
    async def act(s: Scene) -> None:
        # You have said something, and the model has not answered.
        await s.say("Leave the database alone.")
        s.line.leaves()
        assert not s.line.live
        await until(lambda: not s.floor.yours)
        assert s.asides == [(1, "Leave the database alone.", "")]
        # It answers. What you have heard of the answer goes with your words.
        await s.say("How is it going?")
        await s.answer("Eleven tests")
        s.line.leaves()
        await until(lambda: not s.floor.yours)
        assert s.asides[1:] == [(2, "How is it going?", "Eleven tests")]
        assert not s.line.replying and s.names("voice")[-1] == "voice.stop"
        # You speak over the answer.
        await s.say("And the linter?")
        await s.answer("It is", id="2")
        await s.begin("Never mind")
        s.line.leaves()
        await until(lambda: not s.floor.yours)
        assert s.asides[2:] == [(3, "And the linter?", "It is"), (4, "Never mind", "")]
        # You are in the middle of a sentence that it has passed on already.
        await s.begin("Skip the slow tests")
        await s.calls("Skip the slow")
        s.line.leaves()
        await until(lambda: not s.floor.yours)
        assert s.words == [(5, "Skip the slow tests")]
        assert s.names("you").count("you.start") == s.names("you").count("you.stop") == 5
        # Nothing is under way.
        s.line.leaves()
        assert not s.floor.yours

    play(act)


def test_a_page_that_closes_while_the_model_picks_up() -> None:
    async def act(s: Scene) -> None:
        s.voice.refuses = 3
        await s.hear(*said("Run the"))
        assert s.line.live
        s.line.leaves()
        assert not s.line.live
        await until(lambda: not s.floor.yours)
        assert s.asides == [(1, "Run the", "")]
        s.voice.loads.clear()
        await s.hear(*said("Run the"))
        await until(lambda: s.voice.lines == 1)
        s.line.leaves()
        await until(lambda: not s.voice.lines)  # it can have one at a time
        s.voice.loads.set()
        await s.news()
        s.line.leaves()
        await s.wait(0.2)
        await until(lambda: len(s.voice.told) == 2)
        assert s.voice.told[0] == s.voice.told[1], "you have not heard it"

    play(act)


# News


def test_it_picks_up_to_tell_you_the_news() -> None:
    async def act(s: Scene) -> None:
        await s.wait(1)
        s.line.tell("result done", "All 20 tests pass.")
        await s.wait(0.2)
        await until(lambda: s.voice.told)
        assert s.voice.told == ["result done\nAll 20 tests pass."]
        await s.answer("All tests pass now.")
        await s.calls("How is it going?")  # nobody has spoken, and it makes that up
        await s.ends()
        assert not s.words and "you.text" not in s.names()
        assert not s.line.live, "what you say to that is heard by one that has the whole sheet"
        await s.say("And the linter?")
        assert s.calls_for() == ["news", "you"]
        assert s.sheets == [True, False]

    play(act)


def test_news_waits_until_you_have_had_your_answer_and_is_told_in_its_order() -> None:
    async def act(s: Scene) -> None:
        await s.begin("How is")
        s.line.tell("progress", "Two tests fail.", "tests")
        s.line.tell("progress", "The linter is quiet.", "linter")
        s.line.tell("result done", "All 20 tests pass.", "tests")
        await s.say("it going?")
        await s.answer()
        await s.ends()
        for n in (1, 2):
            await s.wait(STAYS_S + 1)
            await until(lambda n=n: len(s.voice.told) == n)
            await s.answer(id=str(n + 1))
            await s.ends()
        await s.wait(STAYS_S + 1)
        assert not s.line.live
        assert s.voice.told == ["progress\nThe linter is quiet.", "result done\nAll 20 tests pass."]

    play(act)


def test_news_that_the_model_does_not_tell_comes_once_more() -> None:
    async def act(s: Scene) -> None:
        await s.begin("How is")
        s.line.tell("result done", "All 20 tests pass.")
        await s.say("it going?")
        await s.answer("Wait a moment.")
        await s.wait(0.5)
        await s.ends()
        await s.wait(STAYS_S - 0.2)
        assert not s.voice.told, "you may go on"
        await s.wait(0.4)
        await until(lambda: s.voice.told)
        assert s.voice.told == ["result done\nAll 20 tests pass."]
        assert s.sheets == [False, True], "it is told in a session of its own"
        await s.wait(STAYS_S + 1)
        assert s.line.live, "it has yet to tell it"
        await s.wait(WAITS_S)
        assert not s.line.live
        await s.wait(RETRY_S - 2)
        assert s.calls_for() == ["you", "news"], "it may have trouble"
        await s.wait(2)
        await until(lambda: len(s.voice.told) == 2)
        await s.answer("All 20 tests pass.", id="2")
        await s.ends()
        await s.wait(RETRY_S + 1)
        assert s.calls_for() == ["you", "news", "news"]

    play(act)


def test_your_words_go_first_if_you_speak_before_the_news_is_heard() -> None:
    async def act(s: Scene) -> None:
        s.line.tell("result done", "All 20 tests pass.")
        await s.wait(0.2)
        await until(lambda: s.voice.told)
        # It has read the news and would talk over you, so you get a session of your own.
        await s.say("Hold on a second.")
        assert len(s.voice.sessions) == 2 and len(s.voice.told) == 1
        assert s.speaker.cues == [{"type": "hush"}]
        await s.answer("Okay.")
        await s.ends()
        await s.wait(STAYS_S + 0.2)
        await until(lambda: len(s.voice.told) == 2)
        assert s.voice.told[1] == s.voice.told[0]
        assert s.sheets == [True, False, True]

    play(act)


def test_news_that_is_cut_off_before_it_is_heard_is_told_afterwards() -> None:
    async def act(s: Scene) -> None:
        await s.news()
        await s.model(type="reply.started")
        await s.yields()  # it has heard you before the ear has
        await s.wait(0.2)
        assert not s.line.live, "you are about to speak"
        await s.say("Hold on a second.")
        await s.answer("Okay.")
        await s.ends()
        await s.wait(STAYS_S + 0.2)
        await until(lambda: len(s.voice.told) == 2)
        await s.model(type="reply.started")
        await s.yields()  # and it was no voice
        await s.wait(YOURS_S + 0.2)
        await until(lambda: len(s.voice.told) == 3)

    play(act)


def test_news_that_the_page_has_yet_to_play_is_told_afterwards_if_you_speak() -> None:
    async def act(s: Scene) -> None:
        await s.news()
        await s.voice.send(
            {"type": "reply.started", "frame": 9},
            {"type": "audio.segment", "id": "1"},
            b"All 20 tests pass.",
            {"type": "reply.done", "frame": 12, "reason": "next_reply", "text": "..."},
            {"type": "reply.started", "frame": 12},  # it has heard you before the ear has
        )
        await until(lambda: not s.line.live)
        await s.say("Hold on a second.")
        await s.answer("Okay.", id="2")
        await s.ends()
        await s.wait(STAYS_S + 0.2)
        await until(lambda: len(s.voice.told) == 2)

    play(act)


def test_only_what_has_sounded_is_the_last_thing_that_you_have_heard() -> None:
    async def act(s: Scene) -> None:
        await s.news("Shall I push it?", wants=True)
        await s.model(type="reply.started")
        await s.model(type="audio.segment", id="1")  # and no sound of it comes
        s.line.played("1")
        assert s.line.heard[-1].at == 0.0
        s.line.sounds("1")
        s.line.silent()
        s.line.played("1")
        news = s.line.heard[-1].news
        assert news and news.text.endswith("Shall I push it?")

    play(act)


def test_what_is_followed_at_once_has_been_heard_to_its_end() -> None:
    async def act(s: Scene) -> None:
        await s.is_followed()
        await s.model(type="reply.started")
        s.line.sounds("1")
        await s.model(type="audio.segment", id="2")
        s.line.sounds("2")
        heard = s.line.heard[-1]
        assert heard.text == "Eleven tests have passed." and not heard.news
        assert heard.knew < heard.at == s.journal.events[-1]["t"]

    play(act)


def test_so_has_a_question_after_which_the_model_says_something_of_its_own() -> None:
    async def act(s: Scene) -> None:
        await s.news("Shall I push it?", wants=True)
        await s.answer("Shall it push?")
        await s.voice.send(
            {"type": "reply.done", "frame": 12, "reason": "next_reply", "text": "..."},
            {"type": "reply.started", "frame": 12},
        )
        await until(lambda: not s.line.live)
        assert s.line.replying
        s.line.silent()  # nobody has said that this was the end, so the page does not either
        heard = s.line.heard[-1]
        assert heard.news and heard.news.wants and heard.text == "Shall it push?"

    play(act)


def test_news_that_the_voice_s_process_takes_with_it_is_told_by_the_next_one() -> None:
    async def act(s: Scene) -> None:
        await s.news()
        await s.voice.dies()
        await until(lambda: not s.line.live)
        await s.wait(1)
        assert not s.line.live, "it needs a while"
        await s.wait(RETRY_S)
        await until(lambda: len(s.voice.told) == 2)

    play(act)


def test_you_ask_on_when_there_is_news() -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.answer()
        await s.ends()
        assert s.line.live
        s.line.tell("result done", "All 20 tests pass.")
        s.sheet = "It finished 1 seconds ago."
        await s.say("Is it done?")
        assert [session["instructions"] for session in s.voice.sessions] == [
            "The agent is ready.",
            "It finished 1 seconds ago.",
        ], "the voice would answer from what it knew before"

    play(act)


def test_news_in_a_pause_of_yours_leaves_your_words_whole() -> None:
    async def act(s: Scene) -> None:
        await s.say("Don't touch the database")  # and you take a breath
        s.line.tell("progress", "Eleven tests have passed.")
        await s.say("before Monday.")
        assert len(s.voice.sessions) == 1, "the model has heard both halves"

    play(act)


def test_a_question_that_you_cut_off_is_told_once_more_and_a_report_is_not() -> None:
    async def act(s: Scene) -> None:
        async def cuts_off() -> None:
            """You speak over it, and have an answer to that."""
            await s.begin("Hold on")
            await s.yields()
            await s.say("a second.")
            await s.answer("Okay.", id="2")
            await s.ends()
            await s.wait(STAYS_S + 1)

        await s.news("All 20 tests pass.", "tests")
        await s.answer("They pass.")
        await cuts_off()
        assert not s.line.live

        for over in ("you have answered it by a click, say", "you have cut it off twice"):
            told = len(s.voice.told)
            await s.news("All pass. Shall I push it?", "to push", wants=True)
            await s.answer("Shall it push?")
            await cuts_off()
            await until(lambda n=told: len(s.voice.told) == n + 2)
            assert s.voice.told[-1] == s.voice.told[-2]
            await s.answer("Shall it push?", id="3")
            if "click" in over:
                assert not s.line.recall("to push"), "you hear it already"
                assert s.line.replying
            await cuts_off()
            assert not (s.line.live or s.line._news), over

    play(act)


@pytest.mark.parametrize(
    ("hears", "again"),
    [("its first words", True), ("a pause", True), ("another begin", True), ("it out", False)],
)
def test_a_question_comes_back_unless_you_have_heard_it_out(hears: str, again: bool) -> None:
    async def act(s: Scene) -> None:
        await s.news("Shall I push it?", "to push", wants=True)
        await s.answer("Shall it push?")
        assert not s.line.recall("tests"), "that is something else"
        if hears == "another begin":  # a reply, before this one has been played
            await s.begin("Wait")
            await s.is_heard_anew(type="reply.started")
        elif hears == "a pause":  # its sound comes late, goes on, and stops again
            s.line.silent()
            s.line.sounds("1")
            s.line.silent()
        elif hears == "it out":  # and the model has yet to say that this was all
            s.line.silent()
            s.line.played("1")
        await s.begin("Wait")
        await s.yields()
        assert bool(s.line._news) is again

    play(act)


def test_you_can_have_it_said_once_more() -> None:
    async def act(s: Scene) -> None:
        asks = s.line.tell("progress", "Shall I push it?", "to push", wants=True)
        s.line.again(asks)
        assert s.line._news == [asks], "you have yet to hear it"
        await s.wait(0.2)
        await until(lambda: s.voice.told)
        s.line.again(asks)
        assert not s.line._news, "you are about to"
        await s.answer("Shall it push?")
        s.line.again(asks)
        assert not s.line._news, "you do"
        await s.ends()
        s.line.again(asks)
        s.line.again(asks)
        assert s.line._news == [asks]
        await s.wait(YOURS_S + 0.2)
        await until(lambda: len(s.voice.told) == 2)
        s.line.again(asks)
        assert not s.line._news
        # It is over while the voice begins to say it.
        await s.model(type="reply.started")
        s.line.recall("to push")
        assert not (s.line._news or s.line.live)

    play(act)


def test_news_that_you_have_not_heard_keeps_its_place() -> None:
    async def act(s: Scene) -> None:
        s.line.tell("progress", "Two tests fail. Shall I fix them?", "tests", wants=True)
        s.line.tell("progress", "The linter is quiet.", "linter")
        await s.wait(0.2)
        await until(lambda: s.voice.told)
        await s.say("Hold on a second.")
        await s.answer("Okay.")
        await s.ends()
        await s.wait(STAYS_S + 0.2)
        await until(lambda: len(s.voice.told) == 2)
        assert s.voice.told[0] == s.voice.told[1]
        # If you cut it off and there is something newer about the same, that is enough.
        await s.answer("Two tests fail.", id="2")
        s.line.tell("result done", "All 20 tests pass.", "tests")
        await s.begin("Wait")
        await s.yields()
        waits = ["progress\nThe linter is quiet.", "result done\nAll 20 tests pass."]
        assert [news.text for news in s.line._news] == waits

    play(act)


def test_news_that_waits_takes_no_word_from_the_voice() -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.answer()
        s.line.tell("result done", "All 20 tests pass.")
        await s.say("Mm-hmm.")
        assert s.line.replying and len(s.voice.sessions) == 1

    play(act)


def test_news_waits_if_you_begin_to_speak_while_the_model_picks_up_for_it() -> None:
    async def act(s: Scene) -> None:
        s.voice.refuses = 2
        s.line.tell("result done", "All 20 tests pass.")
        await s.wait(0.2)
        await s.say("How is it going?")
        await s.answer()
        await s.ends()
        assert not s.voice.told
        await s.wait(STAYS_S + 0.2)
        await until(lambda: s.voice.told)

    play(act)


def test_news_that_is_out_of_date_is_not_told() -> None:
    async def act(s: Scene) -> None:
        s.line.tell("progress", "Shall I push it?", "to push")
        assert not s.line.recall("tests")
        assert s.line.recall("to push"), "you have heard nothing of it"
        await s.wait(1)
        assert not s.line.live
        # While the model picks up for it, or when it has been told and has yet to say it.
        s.voice.refuses = 1
        s.line.tell("progress", "Shall I push it?", "to push")
        await s.wait(0.1)
        s.line.recall("to push")
        await until(lambda: not s.line.live)
        assert not s.voice.told
        await s.news("Shall I push it?", "to push")
        s.line.recall("tests")
        assert s.line.live
        s.line.recall("to push")
        assert not s.line.live and s.speaker.cues[-1] == {"type": "hush"}
        await s.say("How is it going?")
        await s.answer()
        await s.ends()
        await s.wait(STAYS_S + 1)
        assert s.calls_for() == ["news", "news", "you"]

    play(act)


# Where your words go


def test_the_model_decides_that_your_words_are_for_the_agent_and_the_scribe_writes_them() -> None:
    async def act(s: Scene) -> None:
        await s.say("Use the staging config, not production.")
        spoken = s.now - STOPS_AFTER * BLOCK_S
        await s.answer("Okay, I'll tell it.")
        await s.calls("Use production.")
        await s.calls("Use the staging config.")  # it says so twice
        await s.ends()
        assert s.words == [(1, "Use the staging config, not production.")]
        assert not s.asides
        assert s.said[0].at == pytest.approx(spoken - 100, abs=1e-3), "your last word"
        # You may say the same again.
        for _ in range(2):
            await s.say("Stop.")
            await s.calls("Stop")
            await until(lambda: not s.line._handing)
        assert s.words[1:] == [(2, "Stop."), (3, "Stop.")]

    play(act)


def test_what_the_voice_keeps_to_itself_is_an_aside() -> None:
    async def act(s: Scene) -> None:
        await s.say("Don't push anything.")
        await s.answer("Sure, I'll keep it quiet.")
        await s.wait(10)
        assert not s.asides and s.floor.yours, "it may still pass it on"
        await s.ends()
        assert s.asides == [(1, "Don't push anything.", "Sure, I'll keep it quiet.")]
        assert not s.floor.yours
        # The next turn is one of its own, in the same session.
        await s.say("Skip the slow tests.")
        await s.answer("On it.", id="2")
        await s.calls("Skip the slow tests")
        await s.ends()
        assert s.words == [(2, "Skip the slow tests.")]
        assert len(s.asides) == 1

    play(act)


def test_you_see_what_you_say_while_you_say_it() -> None:
    async def act(s: Scene) -> None:
        await s.say("Run the tests and then fix what has failed.")
        await s.answer("Okay.")
        await s.ends()
        texts = [e for e in s.journal.events if e["event"] == "you.text"]
        assert len(texts) > 2 and texts[-1]["text"] == "Run the tests and then fix what has failed."
        assert all(texts[-1]["text"].startswith(e["text"]) for e in texts)
        assert {(e["turn"], e["since"]) for e in texts} == {(1, texts[0]["since"])}
        assert texts[0]["said_at"] < texts[-1]["said_at"]
        assert all(e["since"] <= e["said_at"] <= e["t"] for e in texts)
        assert s.names("you")[0] == "you.start" and "you.stop" in s.names()

    play(act)


def test_words_that_are_passed_on_while_you_speak_go_with_your_next_breath() -> None:
    async def act(s: Scene) -> None:
        await s.begin("Run the tests")
        await s.calls("Run the")
        await s.hear(*said("again and"), silence(), *said("lint"), *[silence()] * (BREATH - 1))
        assert not s.words, "you may be in the middle of a word"
        await s.hear(silence())
        await until(lambda: s.words)
        assert s.words == [(1, "Run the tests again and lint")]
        assert s.floor.yours, "you go on"
        await s.say("but leave the database alone.")
        await s.answer("Okay, sure.")  # and the model keeps the rest to itself
        await s.ends()
        assert s.asides == [(2, "but leave the database alone.", "Okay, sure.")]
        assert not s.floor.yours

    play(act)


def test_what_the_model_says_after_it_has_passed_them_on_is_made_up() -> None:
    async def act(s: Scene) -> None:
        await s.begin("Use the staging")
        await s.calls("Use the staging config")
        await s.voice.send({"type": "reply.started", "frame": 9}, b"Okay, stopping.")
        await until(lambda: not s.line.live)
        await s.hear(*said("config,"), *[silence()] * BREATH)
        await until(lambda: s.words)
        assert s.words == [(1, "Use the staging config,")] and not s.speaker.sounds
        await s.say("not production.")
        await s.answer("Okay, I'll tell it.")
        await s.calls("Not production.")
        await until(lambda: len(s.words) == 2)

    play(act)


def test_turns_are_handed_on_in_their_order_however_long_one_takes_to_write() -> None:
    async def act(s: Scene) -> None:
        write, written = s.voice.write, asyncio.Event()

        async def writes(sound: bytes) -> str:
            text = await write(sound)
            if "Skip" in text:
                await written.wait()
            return text

        s.voice.write = writes  # type: ignore[method-assign]
        for text in ("Skip the slow tests.", "Then lint it."):
            await s.say(text)
            await s.calls(text)
        await asyncio.sleep(0.05)
        assert not s.words
        written.set()
        await until(lambda: len(s.words) == 2)
        assert [text for _, text in s.words] == ["Skip the slow tests.", "Then lint it."]

    play(act)


@pytest.mark.parametrize("over", ["news", "an answer"])
@pytest.mark.parametrize(
    "model", ["hears you first", "yields", "answers itself", "talks on", "ends first"]
)
def test_what_you_say_over_the_voice_is_the_next_turn_and_gets_a_session_of_its_own(
    over: str, model: str
) -> None:
    async def act(s: Scene) -> None:
        await (s.news() if over == "news" else s.say("How is it going?"))
        await s.answer("All 20 tests pass. Nothing")
        await s.say("Mm-hmm.")
        await until(lambda: "words.drop" in s.names())
        s.sheet = "It finished 3 seconds ago."
        if model == "hears you first":  # before the ear does
            await s.yields()
        await s.begin("Don't touch")
        if model != "hears you first":
            assert s.line.replying and len(s.voice.sessions) == 1, "that is for the model to judge"
        if model == "yields":
            await s.yields()
        elif model == "answers itself":  # what it has made of the first words
            await s.is_heard_anew(type="reply.started")
        elif model == "ends first":
            s.line.silent()
            await s.is_heard_anew(type="reply.done", reason="eos", text="...")
        await s.hear(*said("the database."), *[silence()] * STOPS_AFTER)
        await until(lambda: s.voice.words == "Don't touch the database.")
        [stop] = [e["cut"] for e in s.journal.events if e["event"] == "voice.stop"]
        assert stop == (model != "ends first")
        if stop:
            s.line.sounds("1")  # that the page plays it was on its way already
        assert not s.line.replying
        await s.wait(WAITS_S - 1)
        assert s.line.live, "it owes you an answer"
        await s.calls("Don't touch the data base.")
        await until(lambda: s.words)
        assert [text for _, text in s.words] == ["Don't touch the database."]
        question = [(1, "How is it going?", "All 20 tests pass. Nothing")]
        assert s.asides == ([] if over == "news" else question)
        [_, session] = s.voice.sessions
        assert session["instructions"] == "It finished 3 seconds ago."

    play(act)


@pytest.mark.parametrize("breath", range(line.CAPTION))
def test_the_voice_falls_silent_when_you_have_said_something_over_it(breath: int) -> None:
    async def act(s: Scene) -> None:
        await s.news()
        await s.answer("All 20 tests pass.")
        await s.hear(*said("Skip"), *[silence()] * breath, *said("it."))
        await s.hear(*[silence()] * (STOPS_AFTER - 1))
        await until(lambda: s.line._caption and s.line._caption.done())
        assert s.line.replying, "you may go on"
        await s.wait(3 * BLOCK_S)
        await until(lambda: not s.line.replying)

    play(act)


def test_a_session_that_begins_within_a_word_hears_all_of_it() -> None:
    async def act(s: Scene) -> None:
        await s.news()
        await s.answer("All 20 tests pass.")
        s.voice.writes = False  # else the line sees by itself that you have said something
        await s.say("Leave the")
        await s.wait(0.2)
        assert s.line.replying, "it may have been a cough"
        await s.hear(*said("database")[:1])
        await s.yields()  # and the ear is not sure yet
        await s.hear(*said("database")[1:], *said("alone."))
        await until(lambda: s.voice.words == "Leave the database alone.")
        heard = [block for block in s.voice.blocks if written(block)]
        assert heard[-8:] == said("Leave the database alone.")

    play(act)


def test_what_comes_all_at_once_is_heard_in_its_order() -> None:
    said("Friday. until database the Leave")  # each word is louder than the one before

    async def act(s: Scene) -> None:
        await s.news()
        await s.answer("All 20 tests pass.")
        for block in said("Leave the database until Friday."):  # the page or the worker was busy
            s.line.hear(block)
        await s.is_heard_anew(type="yield", prob=0.9)
        await until(lambda: "Friday." in s.voice.words)
        assert s.voice.words == "Leave the database until Friday."

    play(act)


def test_you_go_on_over_a_voice_whose_model_has_hung_up() -> None:
    async def act(s: Scene) -> None:
        await s.news()
        await s.answer("All 20 tests pass. Nothing")
        await s.begin("Skip the slow tests")
        await s.calls("Skip the slow tests")
        await s.voice.send({"type": "reply.started", "frame": 9}, b"Okay, stopping.")
        await until(lambda: not s.line.live)
        await s.hear(*[silence()] * BREATH)
        await until(lambda: s.words)
        assert s.line.replying, "that goes on"
        await s.begin("and lint it.")
        assert not s.line.replying and s.calls_for() == ["news", "you"]
        await s.calls("And lint it.")
        await s.hear(*[silence()] * STOPS_AFTER)
        await until(lambda: len(s.words) == 2)
        assert s.words == [(1, "Skip the slow tests"), (2, "and lint it.")]

    play(act)


def test_what_the_model_makes_of_half_a_sentence_over_its_reply_does_not_count() -> None:
    async def act(s: Scene) -> None:
        await s.news()
        await s.answer("All 20 tests pass.")
        await s.begin("Leave the")
        await s.calls("Leave the")
        await s.yields()
        await s.say("database alone.")
        assert s.voice.words == "Leave the database alone." and not s.words
        await s.calls("Leave the database alone.")
        await until(lambda: s.words == [(1, "Leave the database alone.")])

    play(act)


def test_what_it_passes_on_before_you_have_heard_it_counts() -> None:
    async def act(s: Scene) -> None:
        await s.begin("Skip the slow tests")
        await s.model(type="reply.started")
        await s.calls("Skip the slow tests")
        await s.hear(silence())
        await s.begin("and lint")
        await s.calls("And lint it.")
        await s.yields()
        await s.hear(*said("it."), *[silence()] * BREATH)
        await until(lambda: len(s.words) == 2)
        assert s.words == [(1, "Skip the slow tests"), (2, "and lint it.")]
        first, second = [e for e in s.journal.events if e["event"] == "voice.pass"]
        assert (first["turn"], first["said_at"]) == (1, s.said[0].at)
        # The model tried to pass on the second turn before its last word.
        assert second["turn"] == 2 and s.said[1].since <= second["said_at"] < s.said[1].at

    play(act)


def test_an_answer_that_comes_late_is_heard_though_you_have_said_more() -> None:
    async def act(s: Scene) -> None:
        await s.begin("Skip the slow tests")
        await s.model(type="reply.started")
        await s.calls("Skip the slow tests")
        await s.hear(silence())
        await s.say("and lint it.")
        await until(lambda: s.line._caption and s.line._caption.done())
        await s.voice.send({"type": "audio.segment", "id": "1"}, b"Okay.")
        await until(lambda: s.speaker.sounds)
        s.line.sounds("1")
        assert s.line.replying
        s.line.silent()
        await s.is_heard_anew(type="reply.done", reason="eos", text="Okay.")
        assert s.voice.words == "and lint it."

    play(act)


def test_a_reply_answers_what_you_had_said_when_it_began() -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.answer("Eleven tests have passed.")
        await s.say("Skip the slow ones.")  # the model talks on
        await s.ends()
        assert s.asides == [(1, "How is it going?", "Eleven tests have passed.")]
        await s.wait(STAYS_S + 1)
        assert s.floor.yours and s.line.live, "and the rest waits for the next one"
        await s.model(type="reply.started")
        await s.begin("And lint it.")
        await s.model(type="reply.done", reason="next_reply", text="")  # it begins anew, with that
        await s.answer("Okay, I'll tell it.", id="3")
        await s.calls("Skip the slow ones")
        await s.ends()
        assert s.words == [(2, "Skip the slow ones. And lint it.")]
        assert len(s.asides) == 1

    play(act)


def test_you_speak_over_the_end_of_a_reply() -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.answer("Eleven tests have passed.")
        await s.model(type="reply.done", reason="eos", text="...")
        assert s.line.replying, "the page has not played it to its end"
        await s.say("Skip the slow ones.")
        assert s.speaker.cues[-1] == {"type": "hush"}
        assert s.asides == [(1, "How is it going?", "Eleven tests have passed.")]
        assert not s.line.replying

    play(act)


def test_a_reply_that_follows_another_is_heard_after_it() -> None:
    async def act(s: Scene) -> None:
        await s.is_followed()
        await s.model(type="reply.started")
        s.line.sounds("1")
        await s.voice.send({"type": "audio.segment", "id": "2"}, b"It is next.")
        await s.model(type="reply.text", delta="It is next.")
        assert s.names("voice") == ["voice.start", "voice.text"], "the page still plays the first"
        s.line.sounds("2")
        await s.ends()
        voice = [(e["event"], e["reply"]) for e in s.journal.events if e["event"][:5] == "voice"]
        assert voice[2:] == [
            ("voice.stop", 1),
            ("voice.start", 2),
            ("voice.text", 2),
            ("voice.stop", 2),
        ]
        await s.wait(STOPS_AFTER * BLOCK_S)
        assert s.asides == [(1, "How is it going? And the linter?", "It is next.")]

    play(act)


def test_a_reply_without_a_sound_is_over_while_you_still_hear_the_one_before() -> None:
    async def act(s: Scene) -> None:
        await s.is_followed()
        await s.model(type="reply.started")
        s.line.sounds("1")
        await s.model(type="reply.done", reason="eos", text="")
        assert s.line.replying, "the page plays on"
        await s.hear(*[silence()] * BREATH)
        await s.calls("How is the linter?")
        await until(lambda: s.words)
        assert s.words == [(1, "How is it going? And the linter?")]
        s.line.silent()
        assert s.line.heard[-1].text == "Eleven tests have passed."

    play(act)


def test_a_turn_gets_one_answer() -> None:
    async def act(s: Scene) -> None:
        await s.say("How is it going?")
        await s.answer("Eleven tests have passed.")
        # The model goes on by itself, while the page still plays that.
        await s.model(type="reply.done", reason="next_reply", text="...")
        await s.voice.send({"type": "reply.started", "frame": 30}, b"I have stopped it.")
        await until(lambda: not s.line.live)
        assert s.line.replying and s.speaker.cues[-1] == {"type": "whole"}
        assert b"I have stopped it." not in s.speaker.sounds
        s.line.silent()
        await until(lambda: s.asides)
        assert s.asides == [(1, "How is it going?", "Eleven tests have passed.")]
        assert not s.floor.yours
        await s.say("And now?")
        assert len(s.voice.sessions) == 2
        await s.answer("Twelve.", id="2")
        assert [e["text"] for e in s.journal.events if e["event"] == "voice.text"][-1] == "Twelve."

    play(act)


def test_the_first_answer_is_the_one_even_if_the_page_has_yet_to_say_that_it_plays() -> None:
    async def act(s: Scene) -> None:
        await s.say("What does idempotent mean?")
        await s.voice.send(
            {"type": "reply.started", "frame": 9},
            {"type": "reply.text", "frame": 9, "delta": "I'll look that up."},
            {"type": "audio.segment", "id": "1"},
            b"I'll look that up.",
            {"type": "reply.done", "frame": 15, "reason": "next_reply", "text": "..."},
            {"type": "reply.started", "frame": 15},
            {"type": "reply.text", "frame": 15, "delta": "It means a very smart person."},
            {"type": "audio.segment", "id": "2"},
            b"It means a very smart person.",
        )
        await until(lambda: not s.line.live)
        s.line.sounds("1")
        s.line.silent()
        await until(lambda: not s.floor.yours)
        assert s.speaker.sounds == [b"I'll look that up."]
        assert s.asides == [(1, "What does idempotent mean?", "I'll look that up.")]
        assert s.names("voice") == ["voice.start", "voice.text", "voice.stop"]

    play(act)


@pytest.mark.parametrize("first", ["the scribe", "the model"])
def test_what_is_for_nobody_gets_no_answer(first: str) -> None:
    async def act(s: Scene) -> None:
        if first == "the model":  # it begins to answer before anybody knows what you have said
            await s.begin("Okay.")
            await s.hear(silence())
        else:
            await s.say("Okay.")
            await until(lambda: "words.drop" in s.names())
        await s.voice.send({"type": "reply.started", "frame": 9}, b"I'll tell it.")
        await s.voice.send({"type": "reply.text", "frame": 9, "delta": "I'll tell it."})
        await s.wait(STOPS_AFTER * BLOCK_S)
        await until(lambda: not s.line.live)
        assert "words.drop" in s.names() and not s.names("voice")
        assert first == "the scribe" or s.speaker.cues[-1] == {"type": "hush"}
        assert not s.words and not s.asides

    play(act)


def test_an_answer_goes_on_if_you_do() -> None:
    async def act(s: Scene) -> None:
        await s.begin("Okay.")
        await s.hear(silence())
        written = s.voice.write
        ready = asyncio.Event()

        async def slow(sound: bytes) -> str:
            await ready.wait()
            return await written(sound)

        s.voice.write = slow  # type: ignore[method-assign]
        await s.model(type="reply.started")
        await s.hear(*said("run the tests."))
        ready.set()
        await s.wait(0.2)
        assert s.line.live, "you have said more than that"
        await s.yields()
        await s.wait(STOPS_AFTER * BLOCK_S)
        await s.answer("On it.")
        await s.calls("Run the tests")
        await until(lambda: s.words)
        assert s.words == [(1, "Okay. run the tests.")]
        turns = {e["turn"] for e in s.journal.events if e["event"] == "you.text"}
        assert turns == {1}, "you have heard no answer in between"

    play(act)


def test_a_mere_okay_and_a_cough_are_for_nobody() -> None:
    async def act(s: Scene) -> None:
        await s.say("Mm-hmm.")
        await until(lambda: "words.drop" in s.names())  # at once, whatever the model does with it
        await s.calls("You can run the migration now.")  # it says something of long ago again
        await s.wait(WAITS_S - 1)
        assert not s.line.live, "there is no answer to wait for"
        await s.begin("Okay.")
        await s.hear(silence())
        await s.calls("Go ahead.")  # before anybody knows what you have said
        await s.wait(STOPS_AFTER * BLOCK_S)
        await until(lambda: s.names().count("words.drop") == 2)
        await s.wait(STAYS_S + BLOCK_S)
        s.voice.write = nothing  # type: ignore[method-assign]
        await s.say("Hrrm")
        await until(lambda: not s.floor.yours)
        assert not s.words and not s.asides

    async def nothing(_: bytes) -> str:
        return ""

    play(act)


def test_nothing_starts_while_you_think_after_an_okay() -> None:
    async def act(s: Scene) -> None:
        await s.say("Okay.")
        await until(lambda: "words.drop" in s.names())
        await s.wait(STAYS_S - 2 * BLOCK_S)
        assert s.floor.yours
        await s.say("Leave the database alone.")
        await s.wait(STAYS_S)
        assert s.floor.yours
        await s.calls("Leave the database alone.")
        await until(lambda: s.words)
        assert s.words == [(2, "Leave the database alone.")] and not s.floor.yours
        await s.say("Okay.")
        await until(lambda: s.names().count("words.drop") == 2)
        await s.wait(STAYS_S + BLOCK_S)
        assert not s.floor.yours, "that was all"

    play(act)


def test_a_model_that_gets_stuck_does_not_say_that_your_words_are_lost() -> None:
    async def act(s: Scene) -> None:
        stuck = {"type": "tool_call.rejected", "reason": "control_boundary"}
        await s.say("You can migrate it now.")
        await s.answer("Okay, I'll run it.")
        await s.model(**stuck)
        await s.model(**stuck)
        await s.voice.send({"type": "reply.started", "frame": 30}, b"I can't.")
        await until(lambda: not s.line.live)
        assert s.words == [(1, "You can migrate it now.")]
        assert b"I can't." not in s.speaker.sounds

    play(act)


@pytest.mark.parametrize("over", ["news", "an answer"])
def test_nobody_waits_for_a_model_that_says_no_more_while_you_speak_over_it(over: str) -> None:
    async def act(s: Scene) -> None:
        await (s.news() if over == "news" else s.say("How is it going?"))
        await s.answer("All 20")
        s.line.silent()
        await s.say("Push it then.")
        await until(lambda: len(s.voice.sessions) == 2 and s.voice.words == "Push it then.")
        await s.wait(2 * WAITS_S)  # that one says nothing either
        await until(lambda: not s.floor.yours)
        assert s.asides[-1][1:] == ("Push it then.", "") and not s.line.live

    play(act)


def test_without_the_scribe_the_model_s_own_writing_has_to_do() -> None:
    async def act(s: Scene) -> None:
        s.voice.writes = False
        await s.say("Leave the database alone.")
        await s.calls("Leave the data base alone.")
        await until(lambda: s.words)
        assert s.words == [(1, "Leave the data base alone.")]
        await s.say("How is it going?")
        await s.answer()
        await s.ends()
        assert not s.asides and not s.floor.yours
        start = next(e for e in s.journal.events if e["event"] == "voice.start")
        assert start["turn"] == 2
        assert start["said_at"] <= start["t"]

    play(act)


def test_an_agent_that_fails_does_not_leave_the_line_deaf(caplog: pytest.LogCaptureFixture) -> None:
    async def act(s: Scene) -> None:
        async def fails(*_: Any) -> None:
            raise RuntimeError("the agent is gone")

        s.line._on_words = fails
        await s.say("Run the tests.")
        await s.answer("Okay, I'll tell it.")
        await s.calls("Run the tests.")
        await s.ends()
        assert "the agent is gone" in caplog.text
        assert not s.floor.yours
        await s.wait(STAYS_S + 0.2)
        assert not s.line.live

    play(act)
