"""``voice.teach`` around AmphionLive's own thinker, at the commit that the talk uses. The weights are not
loaded: what the model predicts is written here, and all of it runs on the CPU. Without the runtime on
this machine there is nothing to ask."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from flatshare_talk import models, voice

mx = pytest.importorskip("mlx.core")
if not models.runtime().exists():
    pytest.skip("the runtime is not here", allow_module_level=True)

PAD, IM_START, IM_END, OPEN, CLOSE, WORD, MARK = range(7)
CALL = "<tool_call><function=delegate><parameter=text>run it</parameter></function></tool_call>"
SAYS = [IM_START, WORD, WORD, IM_END]
CALLS = [IM_START, OPEN, WORD, CLOSE]


@pytest.fixture
def thinker(monkeypatch: pytest.MonkeyPatch) -> Any:
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    for folder in ("mac", "model_serving"):
        monkeypatch.syspath_prepend(str(models.runtime() / folder))
    from amphionlive_mlx.spec import AmphionLiveSpec
    from amphionlive_mlx.thinker import MLXThinkerStage, ThinkerSessionState

    spec = AmphionLiveSpec(
        model_dir=models.runtime(),
        pad_token_id=PAD,
        im_start_token_id=IM_START,
        im_end_token_id=IM_END,
        tool_open_token_id=OPEN,
        tool_close_token_id=CLOSE,
        header_frames=0,
        fused_call_after_reply=True,
    )
    heads, tokenizer = Mock(), Mock()
    tokenizer.encode.side_effect = lambda text, **_: [WORD] * (len(text.split()) - 1) + [MARK]
    tokenizer.decode.side_effect = lambda ids, **_: (
        CALL if OPEN in ids else " ".join({WORD: "word", MARK: "word?"}[token] for token in ids)
    )
    heads.audio_proj.norm.weight = mx.zeros((1,))
    heads.yield_control_embedding.return_value = mx.zeros((1,))
    heads.project_user.side_effect = lambda frame: frame
    heads.fusion.side_effect = lambda text, user, mask, history: (text, user)
    heads.readout_yield_logits.side_effect = lambda *_, **__: SimpleNamespace(
        selected_logits=mx.array(20.0 if stage.yields else -20.0), audio_history=None
    )
    layout = SimpleNamespace(
        header_ids=[IM_START, WORD],
        message_token_ids=Mock(return_value=[WORD]),
        native_layout=SimpleNamespace(memory_disabled=True),
    )
    stage = MLXThinkerStage(spec, Mock(), tokenizer, heads, layout)
    stage._embed_ids = Mock(return_value=mx.zeros((1, 1, 1)))
    stage.wants, stage.yields = [], False
    """What the model predicts, pass by pass, and after that silence. Whether it lets you interrupt."""

    def forward(*_: Any) -> Any:
        return None, mx.eye(7)[stage.wants.pop(0) if stage.wants else PAD]

    stage._forward_last = Mock(side_effect=forward)
    stage.state = ThinkerSessionState(
        mode="delegation",
        decode_preset=spec.decode_preset,
        system_ids=[],
        system_tools=[{"function": {"name": "delegate"}}],
        prev_token_id=PAD,
        kv_cache=[],
        position_count=1,
        force_reply_frames=20,
        force_result_frames=19,
    )
    voice.teach(stage)
    yield stage
    mx.set_default_device(device)


def hears(stage: Any, blocks: int, *, you: bool = False) -> list[str]:
    """What the model does in so many blocks, in which you speak or not. A reply ends with its text."""
    seen = []
    for _ in range(blocks):
        step = stage.step_frame(
            stage.state,
            mx.zeros((1,)),
            block_rms=0.05 if you else 0.0,
            speech_probability=float(you),
            is_listening_speech=you,
            is_talking_over_speech=you,
            has_talker=True,
        )
        seen += ["calls"] * len(step.tool_calls)
        seen += ["begins"] * step.reply_started
        seen += [step.reply_text] * step.reply_finished
    return seen


def test_after_a_call_it_waits_for_you(thinker: Any) -> None:
    hears(thinker, 6, you=True)
    thinker.wants = [PAD] * 4 + SAYS + CALLS
    assert hears(thinker, 12) == ["begins", "word word", "calls"]
    thinker.finish_spoken_reply(thinker.state)  # the page has played it
    thinker.wants = SAYS * 4
    assert hears(thinker, 20) == []
    thinker.wants = []
    hears(thinker, 6, you=True)
    thinker.wants = [PAD] * 4 + SAYS
    assert hears(thinker, 12) == ["begins", "word word"]


def test_after_its_answer_it_calls_or_is_silent(thinker: Any) -> None:
    hears(thinker, 6, you=True)
    thinker.wants = [PAD] * 4 + SAYS + [IM_START, WORD, WORD, CLOSE]  # it would say the call aloud
    assert hears(thinker, 12) == ["begins", "word word", "calls"]
    # Nor does it add anything to news.
    thinker.finish_spoken_reply(thinker.state)
    thinker.queue_insert(thinker.state, "tool", "result done\nAll 20 tests pass.")
    thinker.wants = [PAD] * 3 + SAYS * 3
    assert hears(thinker, 20) == ["begins", "word word"]


def test_it_answers_what_the_runtime_takes_for_noise(thinker: Any) -> None:
    thinker.wants = [PAD] * 4 + SAYS + SAYS
    assert hears(thinker, 12) == ["begins", "word word"]


@pytest.mark.parametrize("later", [0, 1, 2, 3])
def test_a_short_interruption_gets_an_answer(thinker: Any, later: int) -> None:
    """The model yields with your last block, or up to three later, as the runtime allows."""
    hears(thinker, 6, you=True)
    thinker.wants = [PAD] * 4 + [IM_START] + [WORD] * 9
    assert hears(thinker, 8) == ["begins"]
    hears(thinker, 5 if later else 4, you=True)
    hears(thinker, max(0, later - 1))
    thinker.yields = True
    [cut] = hears(thinker, 1, you=not later)
    assert cut.startswith("word"), "it falls silent"
    thinker.wants, thinker.yields = [PAD] * 4 + SAYS, False
    assert hears(thinker, 30) == ["begins", "word word"]


def test_so_does_one_of_its_news(thinker: Any) -> None:
    thinker.queue_insert(thinker.state, "tool", "result done\nAll 20 tests pass.")
    thinker.wants = [PAD] * 3 + [IM_START] + [WORD] * 9
    assert hears(thinker, 8) == ["begins"]
    hears(thinker, 4, you=True)
    thinker.yields = True
    hears(thinker, 1, you=True)
    thinker.wants, thinker.yields = [PAD] * 4 + SAYS, False
    assert hears(thinker, 30) == ["begins", "word word"]


def test_a_reply_that_goes_round_in_circles_ends(thinker: Any) -> None:
    hears(thinker, 6, you=True)
    thinker.wants = [PAD] * 4 + [IM_START] + [WORD] * 99
    assert hears(thinker, 40) == ["begins", " ".join(["word"] * 12)]


def test_news_that_it_takes_for_yours_is_told_all_the_same(thinker: Any) -> None:
    thinker.queue_insert(thinker.state, "tool", "result done\nAll 20 tests pass.")
    thinker.wants = [PAD] * 3 + CALLS
    assert hears(thinker, 8) == ["calls"]
    thinker.wants = [PAD] * 12 + SAYS[1:]  # the runtime makes it speak, and it says all of it
    assert hears(thinker, 40) == ["begins", "word word"]


ASKS = "result done\nTwo tests fail.\nShall I?"  # the question is "word word?" here


@pytest.mark.parametrize(
    "wants, says",
    [
        (SAYS, "word word word word?"),  # it would have kept the question to itself
        ([IM_START, IM_END], "word word?"),
        (CALLS, "word word?"),  # it would have taken the question for yours
        ([IM_START, WORD, OPEN, WORD, CLOSE], "word word word?"),
        ([IM_START, WORD, MARK, WORD, IM_END], "word word? word"),  # it has asked one
    ],
)
def test_a_question_is_put_to_you(thinker: Any, wants: list[int], says: str) -> None:
    thinker.queue_insert(thinker.state, "tool", ASKS)
    thinker.wants = [PAD] * 3 + wants
    assert hears(thinker, 20) == ["begins", says]
    thinker.finish_spoken_reply(thinker.state)
    hears(thinker, 6, you=True)
    thinker.wants = [PAD] * 4 + SAYS
    assert hears(thinker, 12) == ["begins", "word word"], "and once is enough"


def test_it_says_no_more_than_that_it_passes_your_words_on(
    thinker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(voice, "TELLS", ("word", "word", "word?"))
    hears(thinker, 6, you=True)
    thinker.wants = [PAD] * 4 + [IM_START, *[WORD] * 3, *CALLS]
    assert hears(thinker, 14) == ["begins", "word word?", "calls"]


SCRIPT = "say\nIt waits for you to allow this."  # "word word word word word word word?"


@pytest.mark.parametrize(
    "wants",
    [
        SAYS,
        CALLS,
        [IM_START, IM_END],
        [IM_START, WORD, OPEN, WORD],
        [IM_START, *[WORD] * 40],
        [PAD] * 40,
        [IM_START, *[PAD] * 40],
    ],
)
def test_it_says_word_for_word_what_is_to_be_said_so(thinker: Any, wants: list[int]) -> None:
    """Whatever it would say, or do, by itself."""
    thinker.queue_insert(thinker.state, "tool", SCRIPT)
    thinker.wants = [PAD] * 3 + wants
    assert hears(thinker, 60) == ["begins", f"{'word ' * 6}word?"]
    thinker.finish_spoken_reply(thinker.state)
    hears(thinker, 6, you=True)
    thinker.wants = [PAD] * 4 + SAYS
    assert hears(thinker, 12) == ["begins", "word word"], "and once is enough"


@pytest.mark.parametrize("kind", ["result done", "progress"])
@pytest.mark.parametrize("then, says", [(WORD, []), (IM_END, ["word word?"])])
def test_no_news_is_kept(thinker: Any, kind: str, then: int, says: list[str]) -> None:
    """The model would rather be silent, and has a word, or none, if it is made to speak."""
    thinker.queue_insert(thinker.state, "tool", f"{kind}\nTwo tests fail.\nShall I?")
    rather = mx.array([{PAD: 1.0, then: 0.5}.get(token, 0.0) for token in range(7)])
    thinker._forward_last.side_effect = lambda *_: (None, rather)
    assert hears(thinker, 22) == ["begins", *says]


def test_news_is_never_empty(thinker: Any) -> None:
    """Made to speak, the model would rather end at once, and has a word only after that."""

    def rather(*_: Any) -> Any:
        reply = thinker.state.active_reply
        ends = 2.0 if reply and WORD in reply.token_ids else 0.5
        return None, mx.array([{PAD: 1.0, IM_END: ends, WORD: 0.4}.get(n, 0.0) for n in range(7)])

    thinker.queue_insert(thinker.state, "tool", "result done\nAll 20 tests pass.")
    thinker._forward_last.side_effect = rather
    assert hears(thinker, 60) == ["begins", "word"]


@pytest.mark.parametrize("after", range(4, 11))
@pytest.mark.parametrize("news", [ASKS, SCRIPT])
def test_what_you_have_cut_off_is_no_part_of_its_answer(
    thinker: Any, news: str, after: int
) -> None:
    thinker.queue_insert(thinker.state, "tool", news)
    thinker.wants = [PAD] * 3 + [IM_START] + [WORD] * 30
    assert hears(thinker, after) == ["begins"]
    thinker.yields = True
    hears(thinker, 6, you=True)
    thinker.wants, thinker.yields = [PAD] * 4 + SAYS, False
    assert hears(thinker, 12) == ["begins", "word word"]
