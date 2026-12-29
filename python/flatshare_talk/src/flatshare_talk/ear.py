"""Whether you speak, 12.5 times a second.

The voice model judges for itself when you have finished and when you only say "mm-hmm". The ear
answers a simpler question for the rest of the worker: does the microphone hear speech at all? On its
answer the floor is taken (:mod:`.floor`), and the model picks up (:mod:`.line`).

It is Silero's detector with an energy floor, the rule and the thresholds that AmphionLive's authors
chose on 70 minutes of labelled scenes (``amphionlive1/speech.py``). The floor is higher while a
reply plays, so that what is left of its echo does not count as you.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path

import numpy as np

RATE = 16_000
BLOCK = 1280
"""Samples in one block: 80 ms, the voice model's frame."""
SPEECH_P = 0.5
QUIET_RMS = 0.01
REPLY_RMS = 0.02
STARTS_AFTER = 2
"""The blocks of speech that begin your turn. One alone is a click or a cough."""
STOPS_AFTER = 8
"""The blocks without speech that end it: 640 ms, longer than a pause between words."""

_WINDOW, _CONTEXT = 512, 64

Detector = Callable[[np.ndarray], float]
"""The probability that a block holds speech."""


class Silero:
    """Silero VAD on one CPU thread, without PyTorch: 0.2 ms for a window of 32 ms."""

    def __init__(self) -> None:
        import onnxruntime

        package = importlib.util.find_spec("silero_vad")  # found and not imported: that needs torch
        if package is None or package.origin is None:
            raise RuntimeError("silero-vad is not installed")
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            Path(package.origin).with_name("data") / "silero_vad.onnx",
            options,
            providers=["CPUExecutionProvider"],
        )
        self._state = np.zeros((2, 1, 128), np.float32)
        self._context = np.zeros(_CONTEXT, np.float32)
        self._rest = np.zeros(0, np.float32)

    def __call__(self, block: np.ndarray) -> float:
        self._rest = np.concatenate([self._rest, block])
        highest = 0.0
        while len(self._rest) >= _WINDOW:
            window, self._rest = self._rest[:_WINDOW], self._rest[_WINDOW:]
            heard = np.concatenate([self._context, window])
            self._context = window[-_CONTEXT:]
            p, self._state = self._session.run(
                None,
                {
                    "input": heard[None],
                    "state": self._state,
                    "sr": np.array(RATE, np.int64),
                },
            )
            highest = max(highest, float(p[0, 0]))
        return highest


class Ear:
    def __init__(self, detector: Detector | None = None) -> None:
        self._speech = detector or Silero()
        self.speaking = False
        self.voiced = False
        """There is speech in the last block. Between your words there is none, though you speak."""
        self._run = 0
        """How many blocks in a row speak against ``speaking``."""

    def hear(self, pcm: bytes, *, replying: bool = False) -> bool | None:
        """Listen to one block of 16-bit PCM. True when you begin to speak, False when you stop."""
        block = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        level = float(np.sqrt(np.mean(block**2)))
        self.voiced = self._speech(block) >= SPEECH_P and level >= (
            REPLY_RMS if replying else QUIET_RMS
        )
        self._run = self._run + 1 if self.voiced != self.speaking else 0
        if self._run < (STOPS_AFTER if self.speaking else STARTS_AFTER):
            return None
        self.speaking, self._run = not self.speaking, 0
        return self.speaking
