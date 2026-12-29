"""How the voice sounds: Kokoro, with three changes to the way in which the server has it speak.

- **Its clauses follow one another as in speech.** The server has Kokoro speak each by itself, and
  Kokoro gives it a third of a second of silence before and up to one second after.
- **It speaks Chinese with English words in it.** The Kokoro that the server knows reads those letter
  by letter, and nobody can make out "migration" or the name of a test. Kokoro has a Chinese edition,
  and there the English words get the sounds of English.
- **Names are said as people say them**: ``cart.py`` is "cart dot P Y".
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

LOUD = 0.003
"""What counts as sound, of 1: 50 dB below a loud word."""
LEAD_S, TAIL_S = 0.02, 0.04
"""What is kept around the sound, for a soft beginning and end."""
PAUSE_S, STOP_S = 0.15, 0.35
"""The silence after a clause, and after a sentence."""

CHINESE = {"zm_yunxi": "zm_010", "zf_xiaoxiao": "zf_001"}
"""Who speaks in the Chinese edition for the voices of the other one: the two of its authors' samples."""
SAID = {
    "README": "read me",
    "JSON": "jason",
    "json": "jason",
    "YAML": "yammel",
    "yaml": "yammel",
    "TODO": "to do",
    "npm": "N P M",
    "py": "P Y",
    "src": "source",
}
"""Names that are not said as they are written."""


def tune(engine: Any, chinese: Path) -> None:
    """Have the server's engine speak like that. ``chinese`` holds the Chinese edition."""
    from misaki.zh import ZHG2P
    from mlx_audio.tts.utils import load_model

    kokoro, other = engine.talker.model, load_model(chinese, model_type="kokoro")
    english = kokoro._get_pipeline("a").g2p
    sounds = ZHG2P(version="1.1", en_callable=lambda words: english(words)[0])
    sounds("你好")  # it loads its dictionary on first use
    other._get_pipeline("z").g2p = sounds
    speak, rate = kokoro.generate, kokoro.sample_rate

    def generate(text: str, voice: str, lang_code: str, **how: Any) -> Any:
        by, text = speak, readable(text, chinese=lang_code == "z")
        if lang_code == "z":
            by, voice = other.generate, CHINESE.get(voice, voice)
        pause = STOP_S if text.rstrip().endswith((".", "!", "?", "。", "！", "？")) else PAUSE_S
        for part in by(text=text, voice=voice, lang_code=lang_code, **how):
            part.audio = closed(np.array(part.audio, np.float32).reshape(-1), rate, pause)
            yield part

    kokoro.generate = generate


def readable(text: str, *, chinese: bool) -> str:
    """``text`` as somebody reads it out: the names of files, and in Chinese those of tests too."""
    dot = " 点 " if chinese else " dot "
    text = re.sub(r"(?<=\w\w)\.(?=[a-z]\w{0,3}\b)", dot, text, flags=re.ASCII | re.IGNORECASE)
    text = re.sub(r"\w+", lambda word: SAID.get(word[0], word[0]), text, flags=re.ASCII)
    if chinese:
        text = re.sub(r"(?<=[a-z])/(?=\w)|[_`]", " ", text, flags=re.ASCII | re.IGNORECASE)
        text = re.sub(r"(?<!\d)2(?= ?[个次条处项份行步轮秒分天种])", "两", text)
    return text


def closed(speech: np.ndarray, rate: int, pause: float) -> np.ndarray:
    """``speech`` from its first sound to its last, and a pause."""
    loud = np.flatnonzero(np.abs(speech) > LOUD)
    if not len(loud):
        return speech[:0]
    begin, end = max(0, loud[0] - int(LEAD_S * rate)), loud[-1] + int(TAIL_S * rate)
    return np.concatenate([speech[begin:end], np.zeros(int(pause * rate), np.float32)])
