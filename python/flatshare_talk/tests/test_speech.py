"""How the voice sounds."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from flatshare_talk.speech import readable, tune

RATE = 1000


class Kokoro:
    """It gives each clause a second of silence, and remembers what it was to say."""

    sample_rate = RATE

    def __init__(self) -> None:
        self.said: list[dict[str, str]] = []
        self.rules = SimpleNamespace(g2p=lambda text: (f"/{text}/", None))

    def _get_pipeline(self, language: str) -> Any:
        return self.rules

    def generate(self, text: str, voice: str, lang_code: str) -> Any:
        self.said.append({"text": text, "voice": voice, "lang_code": lang_code})
        silence, word = np.full(500, 1e-4, np.float32), np.full(200, 0.3, np.float32)
        yield SimpleNamespace(audio=np.concatenate([silence, word * bool(text), silence]))


@pytest.fixture
def editions(monkeypatch: pytest.MonkeyPatch) -> tuple[Kokoro, Kokoro]:
    """The server's Kokoro, tuned, and its Chinese edition."""

    class Rules:
        def __init__(self, *, version: str, en_callable: Any) -> None:
            self.version, self.english = version, en_callable

        def __call__(self, text: str) -> tuple[str, None]:
            return text, None

    kokoro, chinese = Kokoro(), Kokoro()
    modules = {
        "misaki": {},
        "misaki.zh": {"ZHG2P": Rules},
        "mlx_audio": {},
        "mlx_audio.tts": {},
        "mlx_audio.tts.utils": {"load_model": lambda folder, model_type: chinese},
    }
    for name, content in modules.items():
        module = ModuleType(name)
        vars(module).update(content)
        monkeypatch.setitem(sys.modules, name, module)
    tune(SimpleNamespace(talker=SimpleNamespace(model=kokoro)), Path("kokoro-zh"))
    return kokoro, chinese


def test_clauses_follow_one_another_as_in_speech(editions: tuple[Kokoro, Kokoro]) -> None:
    kokoro, _ = editions
    for text, pause in (("Five have passed,", 150), ("two have failed. ", 350)):
        [part] = kokoro.generate(text=text, voice="am_michael", lang_code="a")
        loud = np.flatnonzero(part.audio > 0.1)
        assert (loud[0], len(loud)) == (20, 200)  # it begins at once, and nothing of it is lost
        assert len(part.audio) == 20 + 200 + 39 + pause, text
    [part] = kokoro.generate(text="", voice="am_michael", lang_code="a")
    assert not len(part.audio)


def test_chinese_comes_from_the_chinese_edition(editions: tuple[Kokoro, Kokoro]) -> None:
    kokoro, chinese = editions
    [part] = kokoro.generate(text="2 个失败，test_total。", voice="zm_yunxi", lang_code="z")
    assert chinese.said == [
        {"text": "两 个失败，test total。", "voice": "zm_010", "lang_code": "z"}
    ]
    assert len(part.audio) == 20 + 200 + 39 + 350
    assert not kokoro.said
    assert chinese.rules.g2p.version == "1.1"
    assert chinese.rules.g2p.english("test total") == "/test total/", "in the sounds of English"


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("它在改 `cart.py`，还没做完。", "它在改  cart 点 P Y ，还没做完。"),
        ("改了 src/orders.ts 和 README.md。", "改了 source orders 点 ts 和 read me 点 md。"),
        ("2 个失败，12 个通过，用了 2.5 秒。", "两 个失败，12 个通过，用了 2.5 秒。"),
        ("API 返回 404。", "API 返回 404。"),
    ],
)
def test_names_are_read_out_as_words(text: str, said: str) -> None:
    assert readable(text, chinese=True) == said


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("A TODO is left in src/cart.py.", "A to do is left in source/cart dot P Y."),
        ("Use Node.js 22.4, e.g. here.", "Use Node dot js 22.4, e.g. here."),
    ],
)
def test_english_needs_less_of_that(text: str, said: str) -> None:
    assert readable(text, chinese=False) == said
