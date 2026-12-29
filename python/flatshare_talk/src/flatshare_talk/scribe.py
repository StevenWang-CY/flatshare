"""The scribe: what you say, in writing.

The voice model hears well enough to know whom your words are for, and it writes them down badly: a
name comes out as another word or not at all, and now and then it writes what you said before. So the
scribe writes instead. What the agent reads, what the page shows and what the voice remembers of the
conversation is its writing alone.

It is a speech recognizer, Qwen3-ASR with 0.6 billion weights. It gets the sound of a turn and gives
back its words, in English, in Chinese, or in the two mixed, as people speak who work with programs.
For a cough or a slammed door it writes nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .ear import BLOCK, RATE

TRADE = (
    "branch, commit, push, merge, rebase, PR, diff, test, lint, build, config, staging, production, "
    "database, migration, timeout, README, Postgres, SQLite, function, API, module, mock, server, "
    "cache, log, debug, error, Docker"
)
"""Words that it is to expect. With them it writes "Postgres" where it wrote "post girls"."""
TOKENS_A_SECOND = 10
"""Twice what the fastest speaker says. A recognizer that has lost its way would go on without an end."""


class Scribe:
    def __init__(self, folder: Path) -> None:
        from mlx_audio.stt import load

        self._model = load(str(folder))
        self.write(bytes(2 * 12 * BLOCK))  # Metal compiles its kernels on first use

    def write(self, sound: bytes) -> str:
        """The words in ``sound``, 16-bit PCM at 16 kHz."""
        pcm = np.frombuffer(sound, "<i2").astype(np.float32) / 32768
        most = 20 + TOKENS_A_SECOND * len(pcm) // RATE
        return self._model.generate(pcm, system_prompt=TRADE, max_tokens=most).text.strip()
