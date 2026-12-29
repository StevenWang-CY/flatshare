"""The voice's process, from both sides."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosed

from flatshare_talk import models, voice
from flatshare_talk.ear import BLOCK
from flatshare_talk.rehearse import spoken
from flatshare_talk.voice import VoiceProcess


class Engine:
    """AmphionLive's engine, as far as the first word goes."""

    speaks_after = 9

    def __init__(self) -> None:
        self.told: list[tuple[str, str]] = []
        self.blocks = 0

    def open_session(self, id: str, *, mode: str, language: str) -> str:
        assert mode == "delegation"
        return language

    def queue_text_insert(self, session: Any, role: str, text: str) -> None:
        self.told.append((role, text))

    def step_float32_frame(self, session: Any, block: np.ndarray) -> Any:
        assert block.shape == (BLOCK,) and not block.any()
        self.blocks += 1
        return SimpleNamespace(pcm_patches=[b"word"] * (self.blocks == self.speaks_after))


def test_the_model_is_ready_when_it_has_spoken() -> None:
    engine = Engine()
    voice.warm_up(engine, "zh")
    assert engine.told == [("tool", "result done\n准备好了。")]
    assert engine.blocks == engine.speaks_after
    engine.blocks, engine.speaks_after = 0, 10**6
    voice.warm_up(engine, "en")  # one that says nothing holds no talk up
    assert engine.blocks == voice.FIRST_BLOCKS


class Thinker:
    """AmphionLive's thinker, as far as it chooses: at every step the token with the highest score. A
    token is a character here, but for one that is two. With the runtime at hand, ``test_runtime.py``
    asks the real one."""

    SILENT, CALLS, ENDS = range(3)
    WILL = "\ue000"
    """我会 in one token, as the model has it."""
    spec = SimpleNamespace(pad_token_id=SILENT, tool_open_token_id=CALLS, im_end_token_id=ENDS)
    tokenizer = SimpleNamespace(encode=lambda text, **_: [ord(letter) for letter in text])

    def __init__(self) -> None:
        self.told: list[str] = []
        self.yields = False
        voice.teach(self)

    def queue_insert(self, state: Any, role: str, text: str) -> None:
        assert role == "tool"
        self.told.append(text)

    def step_frame(self, state: Any, token: int, **_: Any) -> Any:
        scores = np.zeros(1 << 16)
        scores[token] = 1
        state.chose = int(self._reply_logits(state, scores).argmax())
        if (reply := state.active_reply) and state.chose == self.ENDS:
            reply.text_finished = True
        elif reply:
            reply.token_ids.append(state.chose)
        called = ["delegate"] * (state.chose == self.CALLS)
        ended = bool(reply) and state.chose == self.ENDS
        return SimpleNamespace(
            tool_calls=called, tool_rejection=None, reply_finished=ended, yield_fired=self.yields
        )

    def _reply_logits(self, state: Any, logits: np.ndarray) -> np.ndarray:
        return logits.copy()

    def _decode_text(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens).replace(self.WILL, "我会")


def session() -> Any:
    return SimpleNamespace(active_reply=None, in_header=False)


def test_it_answers_you_once() -> None:
    thinker, state, other = Thinker(), session(), session()

    def step(token: int, *, you: bool = False, state: Any = state) -> int:
        thinker.step_frame(state, token, is_listening_speech=you, is_talking_over_speech=False)
        return state.chose

    def says(state: Any = state) -> None:
        """It has begun to say something, and says it to its end."""
        state.active_reply = SimpleNamespace(token_ids=[], text_finished=False)
        assert [step(speaks, state=state), step(Thinker.ENDS, state=state)] == [
            speaks,
            Thinker.ENDS,
        ]

    speaks, calls, silent = ord("O"), Thinker.CALLS, Thinker.SILENT
    # Once it has passed your words on, it is silent.
    assert [step(speaks, you=True), step(calls)] == [speaks, calls]
    assert [step(speaks), step(calls)] == [silent, silent]
    assert step(speaks, state=other) == speaks, "another session is another matter"
    says()  # as the runtime can make it do
    # After its answer it may still do that, and what it begins to say is that.
    assert step(speaks, you=True) == speaks
    says()
    assert step(silent) == silent
    state.in_header = True
    assert step(speaks) == calls
    state.in_header = False
    assert step(speaks) == silent
    # After news there is nothing to pass on.
    thinker.queue_insert(state, "tool", "progress\nThe tests run.")
    says()
    assert [step(speaks), step(calls)] == [silent, silent]
    assert [step(speaks, you=True), step(calls)] == [speaks, calls]


@pytest.mark.parametrize(
    "news, would_say, says",
    [
        ("Two tests fail.\nShall I?", "Two fail.", "Two fail. Shall I?"),
        ("两个测试没过。\n要我改吗？", "两个没过。", "两个没过。要我改吗？"),
        ("Two tests fail.\nShall I?", "Two fail. Should it?", "Two fail. Should it?"),
        (
            "Two fail.\nShall it fix the cart?",
            "It asks to fix the cart.",
            "It asks to fix the cart.",
        ),
        ("Two tests fail.\nShall I?", "", "Shall I?"),
        ("Two tests fail.", "Two fail.", "Two fail."),
        ("Two tests fail.", f"Test {'1' * 99}", f"Test {'1' * 10}"),
        ("Two tests fail.\nShall I?", f"Test {'1' * 99}", f"Test {'1' * 10} Shall I?"),
        ("Two tests fail.", "They fail. " * 99, ("They fail. " * 99)[:100]),
    ],
)
def test_it_says_its_news_to_the_end_and_asks_what_that_asks(
    news: str, would_say: str, says: str
) -> None:
    thinker, state, wants = Thinker(), session(), iter(would_say)
    thinker.queue_insert(state, "tool", f"result done\n{news}")
    reply = state.active_reply = SimpleNamespace(token_ids=[], text_finished=False)
    while not reply.text_finished:
        thinker.step_frame(state, ord(next(wants, chr(Thinker.ENDS))))
    assert thinker._decode_text(reply.token_ids) == says


def test_it_says_word_for_word_what_is_to_be_said_so() -> None:
    thinker, state, words = Thinker(), session(), "Allow it: `git push`. " + "And wait. " * 20
    thinker.queue_insert(state, "tool", f"say\n{words}")
    assert thinker.told == [f"progress\n{words}"], "a kind that it knows"
    thinker.step_frame(state, Thinker.SILENT)
    assert state.chose == Thinker.SILENT, "it has not begun yet"
    state.in_header = True
    thinker.step_frame(state, ord("O"))
    assert chr(state.chose) == "A", "it would have said Okay"
    state.in_header = False
    reply = state.active_reply = SimpleNamespace(token_ids=[state.chose], text_finished=False)
    while not reply.text_finished:
        thinker.step_frame(state, Thinker.CALLS)
    assert thinker._decode_text(reply.token_ids) == words.replace("`", "")
    state.active_reply, state.in_header = None, True
    thinker.step_frame(state, ord("O"), is_listening_speech=True)
    assert chr(state.chose) == "O", "it does not say that again"
    state.in_header = False
    # You cut it off, and what it says then is its own.
    thinker.queue_insert(state, "tool", "say\nIt waits.")
    state.active_reply = SimpleNamespace(token_ids=[], text_finished=False)
    thinker.yields = True
    thinker.step_frame(state, ord("O"))
    assert chr(state.chose) == "I"
    state.active_reply, state.in_header, thinker.yields = None, True, False
    thinker.step_frame(state, ord("O"), is_listening_speech=True)
    assert chr(state.chose) == "O"


@pytest.mark.parametrize(
    "would_say, says",
    [
        ("好，我让它先跑完那些慢的测试。", "好，我告诉它。"),
        ("好，我", "好，我告诉它。"),
        (f"好，{Thinker.WILL}让它跑。", "好，我告诉它。"),
        ("好，那你先忙。", "好，那你先忙。"),
        ("我问问它。", "我问问它。"),
        ("Okay, stopping.", "Okay, stopping."),
    ],
)
def test_it_does_not_say_in_chinese_what_it_has_misheard(would_say: str, says: str) -> None:
    thinker, state = Thinker(), session()

    def reply() -> str:
        wants = iter(would_say)
        it = state.active_reply = SimpleNamespace(token_ids=[], text_finished=False)
        while not it.text_finished:
            thinker.step_frame(state, ord(next(wants, chr(Thinker.ENDS))))
        return thinker._decode_text(it.token_ids)

    thinker.step_frame(state, Thinker.SILENT, is_listening_speech=True)
    assert reply() == says
    thinker.queue_insert(state, "tool", "result done\n测试过了。")
    assert reply() == would_say.replace(thinker.WILL, "我会"), "news is another matter"


PROGRAM = """
import asyncio, sys
from websockets.asyncio.server import unix_serve

async def serve(socket):
    if socket.request.path == "/scribe":
        return await socket.send(f"{len(await socket.recv())} bytes")
    await socket.wait_closed()

async def main():
    async with unix_serve(serve, sys.argv[1], max_size=None):
        await asyncio.sleep(60)

asyncio.run(main())
"""


class Process(VoiceProcess):
    """The voice's process with another program in it, which loads as fast as Python."""

    starts = 0

    def _command(self) -> list[str]:
        self.starts += 1
        return [sys.executable, "-c", PROGRAM, self.socket]


def test_a_process_that_dies_is_started_again_once_whoever_asks_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "here", lambda: True)

    async def whole() -> None:
        process = Process("ryan", "en", tmp_path / "voice.log")
        try:
            for starts in (1, 2):
                model, text = await asyncio.gather(process.dial(), process.write(bytes(3 << 20)))
                assert text == f"{3 << 20} bytes" and process.starts == starts
                assert process._process is not None
                process._process.kill()
                with pytest.raises(ConnectionClosed):
                    await model.recv()
                # Its socket refuses, and for a moment it may still count as running: for both here.
                as_yet = iter([None, None])
                monkeypatch.setattr(
                    process._process, "poll", lambda as_yet=as_yet: next(as_yet, -9)
                )
        finally:
            process.stop()

    asyncio.run(whole())


def test_a_first_start_has_the_libraries_looked_through_meanwhile_and_says_why_it_takes_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    begun = tmp_path / "begun"
    looks = f"os, time; open({str(begun)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    monkeypatch.setattr(models, "LIBRARIES", looks)
    monkeypatch.setattr(voice, "PATIENCE_S", 0.0)
    monkeypatch.setattr(models, "here", begun.exists)

    def fetch() -> None:
        limit = time.monotonic() + 10
        while not (begun.exists() and begun.read_text()):
            assert time.monotonic() < limit
            time.sleep(0.01)

    async def download() -> None:
        await asyncio.to_thread(models._first_start)

    monkeypatch.setattr(models, "fetch", fetch)
    monkeypatch.setattr(models, "download", download)

    async def whole() -> None:
        process = Process("ryan", "en", tmp_path / "voice.log")
        try:
            await (await process.dial()).close()
            assert "some minutes" in capsys.readouterr().out
            with pytest.raises(ProcessLookupError):
                os.kill(int(begun.read_text()), 0)
            process._explains(process._process)
            assert not capsys.readouterr().out, "it is there"
        finally:
            process.stop()
        process._explains(process._process)
        assert not capsys.readouterr().out, "it has ended"

    began = time.monotonic()
    asyncio.run(whole())
    assert time.monotonic() - began < 30, "nobody waits for the libraries"


def test_one_that_does_not_start_names_its_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "queue.py").write_text("raise ImportError('a file of yours')")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(models, "weights", lambda: dict.fromkeys(models.PARTS, tmp_path))
    monkeypatch.setattr(models, "runtime", lambda: tmp_path)
    log = tmp_path / "voice.log"
    process = VoiceProcess("ryan", "en", log)
    try:
        with pytest.raises(RuntimeError, match=str(log)):
            asyncio.run(process.dial())
        assert "Error" in (why := log.read_text()) and "a file of yours" not in why
    finally:
        process.stop()
    assert not Path(process.socket).parent.exists()


def test_it_ends_with_the_talk_even_if_that_is_killed() -> None:
    waits = "import sys, time; from flatshare_talk.voice import last_with"
    code = f"{waits}; last_with(sys.stdin.buffer); print(flush=True); time.sleep(30)"
    with subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        process.stdout.readline()
        process.stdin.close()
        assert process.wait(5) == 0


@pytest.mark.integration
def test_the_real_one_hears_and_writes(tmp_path: Path) -> None:
    if not models.here():
        pytest.skip("the models are not here")

    async def whole() -> None:
        process = VoiceProcess("ryan", "zh", tmp_path / "voice.log")
        try:
            await (await process.dial()).close()
            sound = (spoken("先别动 database，用 Postgres。", "Tingting") * 32767).astype("<i2")
            text = await process.write(sound.tobytes())
            assert text.startswith("先别动") and "Postgres" in text
            assert await process.write(bytes(2 * len(sound))) == ""
        finally:
            process.stop()

    asyncio.run(whole())
