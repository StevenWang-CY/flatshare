"""The voice's own process: AmphionLive's server for a Mac on a Unix socket, and the scribe beside it.

The voice model hears 80 ms of the microphone at a time and has 80 ms for it, whatever else the Mac
does. It has a process of its own, so that nothing the talk or the agent does can make it wait for
Python's lock, and its thread asks macOS for the priority of what a person is waiting for: a test
suite on every core must not make the voice stutter. The scribe has a second thread, since a turn
takes it a tenth of a second. The socket opens when the model has spoken a first word, to nobody, so
your own does not wait for anything to load.

:class:`VoiceProcess` starts the process and speaks to it. ``main`` is what runs in it.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from websockets.asyncio.client import ClientConnection, unix_connect

from . import models
from .cues import ASKS, joined, puts
from .ear import BLOCK
from .scribe import Scribe
from .speech import tune

MEMORY_GB = models.VOICE_GB + 4
"""Past this MLX refuses, where macOS would begin to swap."""
WRITES_S = 20.0
"""How long the scribe may take for a turn, and to load if the process has died."""
LIBRARIES = "misaki.en, mlx.core, scipy.signal"
"""What brings nine in ten of its compiled libraries. There are 190, and macOS takes a second to look
through each when it is loaded for the first time."""
PATIENCE_S = 30.0
"""After so long you are told why it takes so long."""
TURN_BYTES = 64 << 20
"""More than half an hour of sound."""


class VoiceProcess:
    """The process, started again if it ends. What it prints goes to ``log``. It ends with the pipe
    to it, so also when the talk is killed."""

    def __init__(self, voice: str, language: str, log: Path) -> None:
        self._voice, self._language, self._log = voice, language, log
        # A Unix socket's path may have 104 characters on macOS, so it is a short one.
        self._folder = tempfile.mkdtemp(prefix="flatshare-", dir="/tmp")
        self.socket = f"{self._folder}/voice.sock"
        self._process: subprocess.Popen[bytes] | None = None
        self._starting = asyncio.Lock()

    async def dial(self) -> ClientConnection:
        """A connection to the voice model."""
        return await self._connect("/ws/amphionlive")

    async def write(self, sound: bytes) -> str:
        """The words in ``sound``, as the scribe writes them."""
        async with asyncio.timeout(WRITES_S), await self._connect("/scribe") as scribe:
            await scribe.send(sound)
            return str(await scribe.recv())

    def _command(self) -> list[str]:
        return [
            *models.PYTHON,
            "-m",
            "flatshare_talk.voice",
            f"--uds={self.socket}",
            f"--voice={self._voice}",
            f"--language={self._language}",
            f"--runtime={models.runtime()}",
            *(f"--{part}={folder}" for part, folder in models.weights().items()),
        ]

    async def _start(self) -> None:
        if not models.here():
            nothing = subprocess.DEVNULL
            first = [*models.PYTHON, "-c", f"import {LIBRARIES}"]
            looks = subprocess.Popen(first, stdout=nothing, stderr=nothing)  # meanwhile
            try:
                await models.download()
            finally:
                looks.kill()
                looks.wait()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.socket)
        with self._log.open("ab") as log:
            self._process = subprocess.Popen(
                self._command(),
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=log,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
            )
        asyncio.get_running_loop().call_later(PATIENCE_S, self._explains, self._process)

    def _explains(self, process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None and not os.path.exists(self.socket):
            print("macOS looks through new libraries. That takes some minutes, once.", flush=True)

    async def _connect(self, path: str) -> ClientConnection:
        """A connection to the process once it has loaded. One that has died is started again."""
        started: subprocess.Popen[bytes] | None = None
        while True:
            async with self._starting:
                if self._process is None or self._process.poll() is not None:
                    if self._process is not None and self._process is started:
                        raise RuntimeError(f"the voice model did not start: {self._log}")
                    await self._start()
                started = self._process
            try:
                return await unix_connect(self.socket, f"ws://voice{path}", compression=None)
            except FileNotFoundError:  # it still loads
                pass
            except ConnectionRefusedError:  # it had loaded, and has died: that is no failed start
                started = None
            await asyncio.sleep(0.2)

    def stop(self) -> None:
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        shutil.rmtree(self._folder, ignore_errors=True)


# In the process --------------------------------------------------------------------------------------

USER_INTERACTIVE = 0x21
"""macOS's quality of service for work that a person sees or hears at once."""


def first_in_line() -> None:
    """Give this thread the scheduler's highest class. Elsewhere than on macOS, do nothing."""
    if sys.platform == "darwin":
        ctypes.CDLL(None).pthread_set_qos_class_self_np(USER_INTERACTIVE, 0)


def last_with(pipe: BinaryIO) -> None:
    """End this process when nobody holds the other end of ``pipe`` any more: the talk was killed."""

    def wait() -> None:
        pipe.read()
        os._exit(0)

    threading.Thread(target=wait, name="pipe", daemon=True).start()


SAY = "say"
"""The kind of news that is said word for word. The other kinds are the runtime's own: ``progress``, and
``result`` and how it ended. The model finds its own words for those."""
SPEAK, TELL, CALL, NOTHING = "speak", "tell", "call", ""
"""What the model may do next, beside being silent: answer you, tell the news, or only make a call."""
TELLS = "好，", "我", "我告诉它。"
"""When it goes on from the first with the second, or with a token that begins so, it is about to say in
Chinese that it passes your words on. The third is what it says then."""
LONGEST = 100
"""The tokens that a reply may have: half a minute of speech. Of 1,600 replies the longest had 60."""


def rambles(said: list[int]) -> bool:
    """Whether a reply of these tokens has lost its way: it never ends, or says the same few again and
    again."""
    return len(said) >= LONGEST or (len(said) >= 12 and len({*said[-12:]}) <= 3)


def teach(thinker: Any) -> None:
    """Teach the model five manners, at the place where it chooses its next token.

    - **It answers you once.** After its answer it can still pass your words on, and then, as after
      news, it is silent until you speak again. Left alone it went on after 21 of 372 calls, to
      nobody's question: "Okay, stopping." Or it said the call aloud instead of making it. A reply
      that you cut off is no answer.
    - **It keeps no news to itself**, whatever kind it is: after a second and a half it has to speak,
      as the runtime sees to for a result alone. And it asks what news asks you, which stands on the
      last line. A reply that would end before it has asked goes on with the question, where the
      model had kept 9 of 30 to itself.
    - **It says word for word** what is to be said so. In its own words it told you of 22 permissions
      in 48, and else that the step was under way.
    - **It says no more than "OK, I'll tell it"** when it passes Chinese words on. It hears them badly,
      and what it said back was something else than you had said in 9 of 44: "I'll have it run them" to
      "skip the slow tests". The agent gets what the scribe has heard.
    - **It comes to an end.** One reply in 1,600 went on with "1111" for four minutes.
    """
    insert, step, score = thinker.queue_insert, thinker.step_frame, thinker._reply_logits
    spec = thinker.spec

    def spell(text: str) -> list[int]:
        """The tokens of ``text`` as it is said: nobody hears a backtick."""
        return list(thinker.tokenizer.encode(re.sub(r"[`*]", "", text), add_special_tokens=False))

    def queue_insert(state: Any, role: str, text: str) -> None:
        kind, _, words = text.partition("\n")
        last = words.rpartition("\n")[2]
        state.asks, state.script = "", []
        if kind == SAY:
            text, state.script = f"progress\n{words}", [*spell(words), spec.im_end_token_id]
        elif last.endswith(ASKS):
            state.asks = last
        state.may = TELL
        insert(state, role, text)
        state.result_wait_frames = 0

    def step_frame(state: Any, frame: Any, **block: Any) -> Any:
        if block.get("is_listening_speech") or block.get("is_talking_over_speech"):
            state.may = SPEAK
        result = step(state, frame, **block)
        if result.yield_fired:  # that ends the reply too
            state.asks, state.script = "", []
        elif result.tool_calls or result.tool_rejection:
            state.may = NOTHING
        elif result.reply_finished:
            state.may = NOTHING if getattr(state, "may", SPEAK) == TELL else CALL
        return result

    def reply_logits(state: Any, logits: Any) -> Any:
        scores, reply = score(state, logits), state.active_reply
        speaks, may = reply is not None and not reply.text_finished, getattr(state, "may", SPEAK)
        said = reply.token_ids if speaks else []
        if (
            may == SPEAK
            and thinker._decode_text(said) == TELLS[0]
            and thinker._decode_text([int(scores.argmax())]).startswith(TELLS[1])
        ):
            state.script = [*said, *spell(TELLS[2]), spec.im_end_token_id]
        if (speaks or state.in_header) and getattr(state, "asks", ""):
            ask(state, scores, said)
        if (speaks or state.in_header) and getattr(state, "script", []):
            scores[state.script[len(said)]] = math.inf
            if len(said) + 1 == len(state.script):
                state.script = []
        elif rambles(said):
            scores[spec.im_end_token_id] = math.inf
        elif may in (TELL, NOTHING) and state.in_header:  # news has begun, and is not empty
            scores[spec.im_end_token_id] = -math.inf
        elif not speaks and may == NOTHING:  # a padding token is its silence
            scores[spec.pad_token_id] = math.inf
        elif not speaks and may == CALL and state.in_header:
            scores[spec.tool_open_token_id] = math.inf
        return scores

    def ask(state: Any, scores: Any, said: list[int]) -> None:
        """Have the reply go on with the question if it is about to end without one."""
        if state.in_header:  # where the runtime rules silence out, but only after this
            scores[spec.pad_token_id] = -math.inf
        ends = int(scores.argmax()) in (spec.im_end_token_id, spec.tool_open_token_id)
        if ends or rambles(said):
            text = thinker._decode_text(said)
            if not puts(text, state.asks):
                rest = joined(text, state.asks)[len(text) :]
                state.script = [*said, *spell(rest), spec.im_end_token_id]
            state.asks = ""

    thinker.queue_insert, thinker.step_frame, thinker._reply_logits = (
        queue_insert,
        step_frame,
        reply_logits,
    )


FIRST = {"en": "result done\nReady.", "zh": "result done\n准备好了。"}
"""What it is told, to have it say something."""
FIRST_BLOCKS = 50


def warm_up(engine: Any, language: str) -> None:
    """Have the model say its first word. It loads much on first use: its weights, Metal's kernels,
    the rules of pronunciation."""
    session = engine.open_session("first", mode="delegation", language=language)
    engine.queue_text_insert(session, "tool", FIRST[language])
    for _ in range(FIRST_BLOCKS):
        if engine.step_float32_frame(session, np.zeros(BLOCK, np.float32)).pcm_patches:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--uds", required=True)
    parser.add_argument("--voice", default="ryan")
    parser.add_argument("--language", default="en")
    for folder in ("--runtime", *(f"--{part}" for part in models.PARTS)):
        parser.add_argument(folder, type=Path, required=True)
    options = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    last_with(sys.stdin.buffer)
    sys.path[:0] = [str(options.runtime / "mac"), str(options.runtime / "model_serving")]

    import mlx.core as mx
    import uvicorn
    from amphionlive_mlx.engine import AmphionLiveMLXEngine
    from amphionlive_mlx.server import create_app
    from starlette.routing import WebSocketRoute
    from starlette.websockets import WebSocket

    mx.set_memory_limit(int(MEMORY_GB * 2**30))
    mx.set_cache_limit(1 << 30)
    # MLX's streams belong to the thread that made them, so each of the two has one thread for it all.
    thread, desk = (ThreadPoolExecutor(1, name, first_in_line) for name in ("voice", "scribe"))
    engine = thread.submit(
        AmphionLiveMLXEngine,
        options.model,
        pair_listening=True,
        default_voice=options.voice,
        mlx_audio_model=str(options.speech),
        memory_tool=False,
    ).result()
    teach(engine.thinker)
    thread.submit(tune, engine, options.chinese).result()
    thread.submit(warm_up, engine, options.language).result()
    scribe = desk.submit(Scribe, options.scribe).result()
    app = create_app(engine, gpu_executor=thread)

    async def write(socket: WebSocket) -> None:
        await socket.accept()
        sound = await socket.receive_bytes()
        text = await asyncio.get_running_loop().run_in_executor(desk, scribe.write, sound)
        await socket.send_text(text)
        await socket.close()

    app.routes.append(WebSocketRoute("/scribe", write))
    uvicorn.run(app, uds=options.uds, log_level="warning", ws_max_size=TURN_BYTES)


if __name__ == "__main__":
    main()
