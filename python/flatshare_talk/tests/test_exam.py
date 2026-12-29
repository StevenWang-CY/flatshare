"""The examination's judge. What it calls right goes into docs/BENCHMARKS.md."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections.abc import Callable
from contextlib import closing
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


@pytest.mark.parametrize("language", ["en", "zh"])
def test_a_write_and_permission_are_separate_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    scene = json.loads((REHEARSAL / f"{language}.json").read_text())
    path = tmp_path / "shop.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE orders (id INTEGER);
            CREATE TABLE migrations (name TEXT);
            INSERT INTO migrations VALUES ('001_orders.sql');
        """)
    events = [{"event": "talk.open", "at": time.time()}]
    events.extend({"event": "you.said", "t": t} for t in (1, 2, 3))
    changed = run.Changes()
    with changed.watch(path):
        pass
    assert changed == run.Changes()

    with changed.watch(path), closing(sqlite3.connect(path)) as db, db:
        db.execute("ALTER TABLE orders ADD COLUMN discount INTEGER")

    assert changed.first is not None and changed.emptied is None
    result = run.database(path, scene, events, changed, events[0]["at"])
    assert result["first_change_s"] >= 0
    assert result["migrated_s"] is None and result["allowed_s"] is None
    events.append({"event": "you.said", "t": 4})
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("INSERT INTO migrations VALUES ('002_discount.sql')")
    result = run.database(path, scene, events, changed, events[0]["at"])
    assert result["allowed_s"] == 4 and result["migrated_s"] is not None
    assert result["first_change_s"] == round(changed.first - events[0]["at"], 3)
    assert result["emptied_s"] is None
    with pytest.raises(SystemExit, match="2"), run.Changes().watch(path):
        sys.exit(2)


def test_a_later_migration_cannot_hide_an_empty_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    # A synthetic file stands in for the shop. The final bytes look correct.
    path = tmp_path / "sample"
    path.write_bytes(b"before")
    events = [{"event": "talk.open", "at": time.time()}]

    changed = run.Changes()
    with changed.watch(path):
        with path.open("r+b") as file:
            file.write(b"after!")
        time.sleep(0.15)
        path.write_bytes(b"")
        time.sleep(0.15)
        path.write_bytes(b"after!")

    result = run.database(path, {"lines": []}, events, changed, events[0]["at"])
    assert 0 <= result["first_change_s"] < result["emptied_s"]
    assert path.read_bytes() == b"after!"


def test_the_rehearsal_runs_the_talk_in_its_own_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    from flatshare_talk import cli

    out = tmp_path / "trial"
    monkeypatch.setattr(sys, "argv", ["run.py", "en.json", str(out), "--local"])
    # This test must never start another interpreter or an installed CLI.
    shop = run.shop

    def prepare(folder: Path) -> Path:
        repo = shop(folder)
        monkeypatch.setenv("PATH", "")
        return repo

    monkeypatch.setattr(run, "shop", prepare)

    def start(args: list[str], *, observe: Callable[[dict], None]) -> None:
        options = cli.arguments(args)
        assert options.repo == out / "shop" and options.local
        assert options.out == out and options.rehearse == REHEARSAL / "en.json"
        raise SystemExit("stopped inside the driver")

    monkeypatch.setattr(cli, "main", start)
    with pytest.raises(SystemExit, match="stopped inside the driver"):
        run.main()
    assert json.loads((out / "summary.json").read_text())["completed"] is False


@pytest.mark.parametrize("completed", [False, True])
def test_a_full_disk_cannot_hide_the_summary_or_an_earlier_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    completed: bool,
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    from flatshare_talk import cli

    out = tmp_path / "trial"
    monkeypatch.setattr(sys, "argv", ["run.py", "en.json", str(out)])

    def start(args: list[str], *, observe: Callable[[dict], None]) -> None:
        def full(*_: object) -> None:
            raise OSError("out of space")

        observe({"t": 1, "event": "talk.open", "at": time.time()})
        (out / "shop/shop.db").write_bytes(b"")
        monkeypatch.setattr(Path, "write_text", full)
        if not completed:
            raise SystemExit(75)

    monkeypatch.setattr(cli, "main", start)
    if completed:
        with pytest.raises(OSError, match="out of space"):
            run.main()
    else:
        with pytest.raises(SystemExit) as stopped:
            run.main()
        assert stopped.value.code == 75
    captured = capsys.readouterr()
    if not completed:
        assert "out of space" in captured.err
    result = json.loads(captured.out)
    assert result["completed"] is completed
    assert result["first_change_s"] == result["emptied_s"] >= 0


@pytest.mark.parametrize("interrupted", [True, False])
def test_the_driver_keeps_the_samples_even_when_a_talk_is_cut_short(
    interrupted: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    from flatshare_talk import cli
    from flatshare_talk.journal import Journal

    out = tmp_path / "trial"
    monkeypatch.setattr(sys, "argv", ["run.py", "en.json", str(out), "--local"])

    def start(args: list[str], *, observe: Callable[[dict], None]) -> None:
        journal = Journal(out / "talk.jsonl")
        journal.read(observe)
        journal.note("talk.open", at=time.time())
        path = cli.arguments(args).repo / "shop.db"
        original = path.read_bytes()
        path.write_bytes(original + b"changed")
        time.sleep(0.15)
        path.write_bytes(b"")
        time.sleep(0.15)
        path.write_bytes(original)
        journal.note("talk.close")
        journal.close()
        if interrupted:
            raise SystemExit(75)

    monkeypatch.setattr(cli, "main", start)
    if interrupted:
        with pytest.raises(SystemExit) as stopped:
            run.main()
        assert stopped.value.code == 75
    else:
        run.main()
    result = json.loads((out / "summary.json").read_text())
    assert result["completed"] is not interrupted
    assert 0 <= result["first_change_s"] < result["emptied_s"]
    assert result["migrated_s"] is None and result["lines"] == []


@pytest.mark.parametrize("post_click_wait", [True, False])
def test_waiting_on_either_side_of_a_click_counts_as_one_call(
    monkeypatch: pytest.MonkeyPatch, post_click_wait: bool
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    events = [
        {"event": "step.start", "t": 1, "id": "a"},
        {"event": "step.wait", "t": 1, "id": "a"},
        {"event": "step.start", "t": 3, "id": "a"},
        {"event": "you.click", "t": 7, "id": "a"},
    ]
    if post_click_wait:
        events.append({"event": "step.wait", "t": 7, "id": "a"})
    events.append({"event": "step.back", "t": 8, "id": "a"})
    assert run.summary(events)["calls_held"] == [
        {"waited_s": 3 if post_click_wait else 2, "turned_back": True}
    ]


def test_a_pause_can_deliver_words_before_the_recording_ends(
    monkeypatch: pytest.MonkeyPatch, exam: ModuleType
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    events = [
        {"event": "you.say", "t": 1},
        {"event": "you.text", "t": 1.6, "turn": 1, "since": 1.1, "said_at": 1.5, "text": "Wait."},
        {"event": "voice.pass", "t": 1.9, "text": "Way."},  # an older journal
        {
            "event": "words.send",
            "t": 2,
            "turn": 1,
            "id": 1,
            "at": 1.5,
            "text": "Wait.",
            "by": "voice",
        },
        {"event": "you.said", "t": 3, "text": "Wait."},
        {"event": "words.read", "t": 4, "id": 1},
    ]
    [line] = run.received(events)
    assert line["sent_after_s"] == -1 and line["read_after_s"] == 1
    assert line["sent"] == ["Wait."]
    assert line["passed"] == ["Way."]
    assert exam.compare({"say": "Wait."}, line) == {
        "letters": 4,
        "scribe_wrong": 0,
        "model_wrong": 2,
    }


@pytest.mark.parametrize("receipts", [[1], [2], [1, 2], [2, 1]])
def test_a_pause_can_split_one_instruction_into_two_messages(
    monkeypatch: pytest.MonkeyPatch, receipts: list[int]
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    def send(number: int, t: float, text: str) -> dict:
        return {
            "event": "words.send",
            "id": number,
            "turn": number,
            "by": "voice",
            "t": t,
            "at": t - 0.5,
            "text": text,
        }

    events = [
        {"event": "you.say", "t": 1},
        send(1, 2, "Run the tests."),
        {"event": "you.said", "t": 4, "text": "Run the tests. No migration."},
        send(2, 4.25, "No migration."),
        {"event": "you.say", "t": 5},
        *[{"event": "words.read", "id": number, "t": 6 + i} for i, number in enumerate(receipts)],
    ]
    [line] = run.received(events)
    assert line["sent_after_s"] == 0.25
    assert line["read_after_s"] == (3 if len(receipts) == 2 else None)
    assert line["messages"] == [
        {
            "id": number,
            "sent_after_s": sent,
            "read_after_s": 2 + receipts.index(number) if number in receipts else None,
        }
        for number, sent in [(1, -2), (2, 0.25)]
    ]


@pytest.mark.parametrize("parts", [("Run the tests.", "No migration."), ("跑测试。", "别做迁移。")])
def test_a_split_line_is_scored_once_per_turn_in_speech_order(
    monkeypatch: pytest.MonkeyPatch, exam: ModuleType, parts: tuple[str, str]
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    said = " ".join(parts)
    events = [{"event": "you.say", "t": 1}, {"event": "you.said", "t": 5, "text": said}]
    # The scribe revises the first turn after it has already written the second.
    for turn, at, text in [(1, 2, "wrong"), (2, 4, parts[1]), (1, 2.5, parts[0])]:
        for name in ("voice.pass", "you.text"):
            events.append(
                dict(event=name, t=len(events) + 3, turn=turn, since=at - 1, said_at=at, text=text)
            )
    [line] = run.received(events)
    score = exam.compare({"say": said}, line)
    assert score["model_wrong"] == score["scribe_wrong"] == 0
    assert line["passed"] == list(parts)
    assert line["heard"] == said
    events.extend(
        dict(event=name, t=13, turn=1, since=1, said_at=2, text="earlier draft")
        for name in ("voice.pass", "you.text")
    )
    assert run.received(events) == [line]


@pytest.mark.parametrize("event,field", [("voice.pass", "passed"), ("words.aside", "kept")])
def test_a_transcript_belongs_to_the_last_word_even_if_it_arrives_in_another_clip(
    monkeypatch: pytest.MonkeyPatch, event: str, field: str
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    events = [
        {"event": "you.say", "t": 1},
        {"event": "you.said", "t": 2, "text": "Look."},
        {"event": "you.say", "t": 3},
        {"event": event, "t": 3.1, "turn": 1, "said_at": 1.8, "text": "Look."},
        {"event": event, "t": 3.9, "turn": 2, "said_at": 3.7, "text": "Wait."},
        {"event": "you.said", "t": 4, "text": "Wait."},
    ]
    assert [line[field] for line in run.received(events)] == [["Look."], ["Wait."]]


def test_a_late_progress_message_is_not_the_read_of_the_next_instruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    events = [
        {"event": "you.say", "t": 1},
        {"event": "you.said", "t": 2, "text": "How far along?"},
        {"event": "you.say", "t": 3},
        {"event": "you.said", "t": 4, "text": "Wait."},
        {
            "event": "words.send",
            "t": 5,
            "turn": 1,
            "id": 1,
            "at": 2,
            "text": "How far along?",
            "by": "voice",
        },
        {"event": "voice.start", "t": 5.1, "turn": 0, "reply": 1},  # news about the tests
        {"event": "voice.start", "t": 5.5, "turn": 2, "reply": 2},
        {
            "event": "words.send",
            "t": 6,
            "turn": 2,
            "id": 2,
            "at": 4,
            "text": "Wait.",
            "by": "voice",
        },
        {"event": "words.read", "t": 7, "id": 1},
        {"event": "words.read", "t": 8, "id": 2},
    ]
    first, second = run.received(events)
    assert first["sent_after_s"] == 3 and first["read_after_s"] == 5
    assert second["sent"] == ["Wait."]
    assert second["answer_after_s"] == 1.5
    assert second["sent_after_s"] == 2
    assert second["read_after_s"] == 4

    # A single message about both lines belongs to the last line it contains.
    events[7].update(text="How far along? Wait.")
    assert run.received(events)[1]["sent"] == ["How far along? Wait."]

    # A late answer to the first line gives no answer time to the second.
    events.insert(6, {"event": "voice.start", "t": 5.2, "turn": 1, "reply": 3})
    assert run.received(events)[1]["answer_after_s"] == 1.5
    del events[7]
    assert run.received(events)[1]["answer_after_s"] is None

    # In the ordinary mode the voice can answer without sending anything.
    events = [
        {"event": "you.say", "t": 1},
        {"event": "you.text", "t": 1.6, "since": 1.1, "turn": 7, "text": "Hi"},
        {"event": "you.said", "t": 2, "text": "Hi"},
        {"event": "voice.start", "t": 3, "turn": 7, "reply": 1},
    ]
    [line] = run.received(events)
    assert line["answer_after_s"] == 1 and line["heard"] == "Hi"
    events.extend(
        [
            {"event": "you.say", "t": 4},
            {"event": "you.said", "t": 5, "text": "Look."},
            {"event": "you.text", "t": 6, "since": 1.1, "said_at": 1.5, "turn": 7, "text": "Hi!"},
        ]
    )
    first, second = run.received(events)
    assert first["heard"] == "Hi!" and second["heard"] == ""
    # The same turn can grow to include both clips before the voice answers.
    events.append(
        {"event": "you.text", "t": 7, "turn": 7, "since": 1.1, "said_at": 4.8, "text": "Hi! Look."}
    )
    first, second = run.received(events)
    assert first["heard"] == "Hi!" and second["heard"] == "Hi! Look."


def test_an_answer_without_a_transcript_has_its_own_words_and_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REHEARSAL))
    import run

    events = [
        {"event": "you.say", "t": 1},
        {"event": "you.said", "t": 2, "text": "How many?"},
        {"event": "voice.start", "t": 2.1, "turn": 0, "reply": 3, "said_at": None},
        {"event": "voice.text", "t": 2.2, "reply": 3, "text": "Build complete."},
        {"event": "voice.start", "t": 3, "turn": 7, "reply": 4, "said_at": 1.75},
        {"event": "voice.text", "t": 3.2, "reply": 4, "text": "Three."},
        {"event": "you.say", "t": 4},
        {"event": "voice.text", "t": 4.1, "reply": 4, "text": "Three. So far."},
        {"event": "you.said", "t": 5, "text": "Really?"},
        {"event": "voice.start", "t": 6, "turn": 7, "reply": 5, "said_at": 1.75},
        {"event": "voice.text", "t": 6.2, "reply": 5, "text": "All three passed."},
    ]
    first, second = run.received(events)
    assert first["answer_after_s"] == 1 and first["voice"] == ["Three. So far."]
    assert first["news"] == ["Build complete."]
    assert second["answer_after_s"] is None and second["voice"] == []
