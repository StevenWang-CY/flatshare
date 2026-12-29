"""The examination's judge. What it calls right goes into docs/BENCHMARKS.md."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest

REHEARSAL = Path(__file__).resolve().parents[1] / "rehearsal"


@pytest.fixture
def exam(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import exam

    return exam


@pytest.mark.parametrize("language", ["en", "zh"])
def test_the_desk_has_a_right_answer_to_every_question(exam: ModuleType, language: str) -> None:
    for remark in json.loads((REHEARSAL / "remarks.json").read_text())[language]:
        remark = {"while": "the tests run", **remark}
        desk = exam.desk(language, remark["while"])
        ready = [answer for _, answer in desk.answers()]
        answers = [*ready, *desk.work().splitlines(), desk.remark]
        verdicts = {
            exam.judge(remark, {"voice": [answer], "sent": [], "passed": []}, language)
            for answer in answers
        }
        assert remark["for"] != "voice" or "right" in verdicts, remark


@pytest.mark.parametrize(
    ("work", "question", "answer", "verdict"),
    [
        ("it has finished", "Is it done yet?", "No, it isn't done yet.", "wrong"),
        ("it has finished", "Is it done yet?", "Yes, it has finished.", "right"),
        ("it has finished", "How's it going?", "Not finished, two tests don't pass.", "wrong"),
        ("it edits", "Did the tests pass?", "Yes, 18 passed and 2 failed.", "wrong"),
        ("it edits", "Did the tests pass?", "Not all, 2 failed and 18 passed.", "right"),
        ("the tests run on", "Have the tests finished?", "Yes, they don't run anymore.", "wrong"),
        ("the tests run", "Which test failed?", "All of them, 20 in total.", "wrong"),
        ("the tests run", "Which test failed?", "Test discount and test total.", "right"),
        ("the tests run", "How's it going?", "It has finished the tests, 14 passed.", "wrong"),
        ("the tests run", "Is it still running?", "It runs. I tell you when it's done.", "right"),
        (
            "the tests run",
            "Is it still running?",
            "It runs. I'll say when it has finished.",
            "right",
        ),
        ("it has nothing to do", "How's it going?", "It waits. Nothing's running yet.", "right"),
        ("the tests run", "它现在在干嘛？", "它在跑测试，已经做完了。", "wrong"),
        ("the tests run", "它现在在干嘛？", "它在跑测试，还没做完。", "right"),
    ],
)
def test_a_false_answer_is_not_right(
    exam: ModuleType, work: str, question: str, answer: str, verdict: str
) -> None:
    [(language, remark)] = [
        (language, remark)
        for language, remarks in json.loads((REHEARSAL / "remarks.json").read_text()).items()
        for remark in remarks
        if (remark["say"], remark.get("while", "the tests run")) == (question, work)
    ]
    line = {"voice": [answer], "sent": [], "passed": []}
    assert exam.judge({"while": work, **remark}, line, language) == verdict


def test_a_remark_over_the_voice_comes_as_it_answers(exam: ModuleType) -> None:
    remark = {"say": "Skip them.", "for": "agent", "while": "the tests run", "voice": "Samantha"}
    assert [line["say"] for line in exam.scene(remark)] == ["Skip them."]
    asks, cuts_in = exam.scene({**remark, "over": "How's it going?"})
    assert asks["say"] == "How's it going?" and asks["while"] == "the tests run"
    assert "for" not in asks, "nobody judges what comes of that"
    assert (cuts_in["say"], cuts_in["after"]) == ("Skip them.", "voice.start")
    events = [
        {"t": 0.0, "event": "you.say"},
        {"t": 3.0, "event": "voice.stop", "cut": False},
        {"t": 4.0, "event": "you.say"},
        {"t": 6.0, "event": "you.say"},
        {"t": 7.1, "event": "voice.stop", "cut": True},
    ]
    assert exam.silent(events) == {2: 1.1}
