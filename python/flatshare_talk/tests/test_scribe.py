"""The scribe: from a turn's sound to its words."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from flatshare_talk.scribe import TRADE, Scribe


class Recognizer:
    """It writes how long the sound is, how loud, and how much it may write of it."""

    def __init__(self, folder: str) -> None:
        self.folder, self.sounds = folder, 0

    def generate(self, pcm: np.ndarray, *, system_prompt: str, max_tokens: int) -> Any:
        assert pcm.dtype == np.float32
        assert system_prompt == TRADE
        self.sounds += 1
        return SimpleNamespace(text=f" {len(pcm)} of {pcm.max():.2f}: {max_tokens}.\n")


def test_it_writes_what_is_in_the_sound(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    library = ModuleType("mlx_audio.stt")
    library.load = Recognizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", ModuleType("mlx_audio"))
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", library)
    scribe = Scribe(tmp_path)
    assert scribe._model.sounds == 1, "the first one does not wait for Metal"
    assert scribe.write(np.full(1280, 16384, "<i2").tobytes()) == "1280 of 0.50: 20."
    assert scribe.write(np.full(48000, 16384, "<i2").tobytes()) == "48000 of 0.50: 50."
