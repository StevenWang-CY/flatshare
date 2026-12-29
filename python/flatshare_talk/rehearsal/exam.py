"""Examine the voice on single remarks: does it answer what it can, and pass on what is for the agent?

python rehearsal/exam.py en OUT [--voices Samantha,Daniel]

Every remark of remarks.json is said to the real voice model, through the line of a talk, in a
session of its own. There is no agent, only what the desk would have seen of one, and what the voice
passes on is noted. Mostly the agent runs the tests, and 14 have passed and two have failed. Some
questions come at another point of its work, their ``while``. What is for the agent is said once more
over the voice, as it tells you how that is going. The remark is compared with what the scribe has
written, and with the voice model's own writing where it passes something on. This is the place to try
another wording of the sheet, or another model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from run import received

from flatshare_talk.cues import nods, question
from flatshare_talk.desk import Desk
from flatshare_talk.ear import Ear
from flatshare_talk.floor import Floor
from flatshare_talk.journal import Event, Journal
from flatshare_talk.line import Line, Said
from flatshare_talk.rehearse import Rehearsal
from flatshare_talk.voice import VoiceProcess

HERE = Path(__file__).resolve().parent
WORDS = {
    "en": {
        "task": "Run the tests and fix whatever fails.",
        "passed on": "Okay, I'll tell it.",
        "look": "Read the Makefile",
        "test": "Run the test suite",
        "edit": "Edit orders.py",
        "migrate": "Apply the pending migration to shop.db",
        "report": "All 20 tests pass now. The rounding in total() was wrong, and I have fixed it.",
        "question": "18 of the 20 tests pass. The other two need a migration that the database does "
        "not have yet. Shall I run it?",
        "leave": "The tests run in the background, and I will tell you when they are done.",
        "over": "How's it going?",
    },
    "zh": {
        "task": "跑一下测试，把挂掉的修好。",
        "passed on": "好，我告诉它。",
        "look": "看一下 Makefile",
        "test": "跑测试",
        "edit": "修改 orders.py",
        "migrate": "给 shop.db 应用待执行的迁移",
        "report": "20 个测试现在全过了。total() 的取整写错了，我改好了。",
        "question": "20 个测试过了 18 个。剩下两个要先给数据库跑迁移。要我现在跑吗？",
        "leave": "测试在后台跑着，跑完我告诉你。",
        "over": "怎么样了？",
    },
}
"""What you, the voice and the agent have said, and what the steps are called."""


def start(t: float, id: str, title: str) -> tuple:
    return t, "step.start", {"id": id, "tool": "Bash", "title": title, "by": ""}


def tested(t: float, passed: int, failed: int) -> tuple:
    names = ["test_discount", "test_total"][:failed]
    counts = {"percent": None, "passed": passed, "failed": failed, "names": names}
    return t, "step.print", {"id": "test", "text": "", **counts}


def done(t: float, text: str) -> tuple:
    return t, "agent.done", {"ok": True, "text": text, "more": False}


BEGUN = [
    (5, "words.send", {"id": 1, "turn": 1, "since": 2, "at": 4, "by": "voice", "text": "task"}),
    (6, "voice.start", {"reply": 1, "turn": 1}),
    (6, "voice.text", {"reply": 1, "text": "passed on"}),
    (6, "words.read", {"id": 1}),
    start(8, "look", "look"),
    (9, "step.stop", {"id": "look", "ok": True}),
    start(10, "test", "test"),
]
FAILED = [*BEGUN, tested(30, 18, 2), (34, "step.stop", {"id": "test", "ok": False})]
WORK = {
    "it has nothing to do": (0, []),
    "the tests run": (32, [*BEGUN, tested(30, 14, 2)]),
    "it thinks": (38, FAILED),
    "it edits": (41, [*FAILED, start(40, "edit", "edit")]),
    "it asks for permission": (
        42,
        [
            *FAILED,
            start(39, "ask", "migrate"),
            (39, "agent.needs", {"id": "ask", "title": "migrate"}),
        ],
    ),
    "it has finished": (80, [*FAILED, done(72, "report")]),
    "it has asked something": (50, [*FAILED, done(44, "question")]),
    "the tests run on": (50, [*BEGUN, tested(30, 14, 2), done(36, "leave")]),
}
"""What the desk has seen when a remark is made, and at which second that is."""
RUNS = {
    "en": r"still running|(?<!nothing)(?<!nothing )(is|are|\'s) running"
    r"|(?<!finished )running the test",
    "zh": "还在跑|正在跑|没跑完",
}
"""How the voice says that the tests run. Whenever they do not, that is wrong."""
ENDED = {
    "en": r"(?<!when it)(?<!once it)(\'s| has| have| is| are) (finished|done)(?! read)|tests ran",
    "zh": "(?<!没)(?<!没有)[做跑]完了",
}
"""How it says that they have ended. As long as they run, that is wrong."""
YES = {"en": r"(yes|yeah|yep)\b", "zh": "是|对|[做跑]?完了|过了"}
NO = {"en": r"(no|nope|not)\b|.*(isn't|hasn't|not) (done|finished)", "zh": "还?没|不是"}
"""How the answer begins to a question that wants the one or the other. A remark says which is true."""


def desk(language: str, work: str) -> Desk:
    """The desk at that point of the work."""
    at, events = WORK[work]
    now, words = 0.0, WORDS[language]
    seen = Desk(language, repo="shop", clock=lambda: now)
    for t, event, fields in events:
        now = t
        fields = {k: words[v] if k in ("text", "title") and v else v for k, v in fields.items()}
        if event == "agent.done":
            fields["asks"] = question(fields["text"])
        seen.read({"t": t, "event": event, **fields})
    now = at
    return seen


class Examination:
    """The part of a talk that is examined: the line, with the voice at its other end."""

    def __init__(
        self, language: str, lines: list[dict], speaker: Rehearsal, voice: VoiceProcess, out: Path
    ) -> None:
        self.journal = Journal(out / "exam.jsonl")
        self._count = 0
        self._desks = [desk(language, line["while"]) for line in lines]
        self.line = Line(
            self.journal,
            Floor(),
            Ear(),
            speaker,
            voice,
            sheet=lambda news: self._desk.sheet(news),
            on_words=self._words,
            on_aside=self._aside,
            nods=lambda said: nods(said.text, waits=self._desk.busy),
            language=language,
        )
        self.journal.read(self._paces)

    @property
    def _desk(self) -> Desk:
        """The one for what you say now."""
        return self._desks[sum(e["event"] == "you.say" for e in self.journal.events) - 1]

    def _paces(self, event: Event) -> None:
        """The next remark comes when the line is free, and not when it has only begun a new session."""
        if event["event"] == "line.close":
            asyncio.get_running_loop().call_soon(
                lambda: self.line.live or self.journal.note("exam.next")
            )

    async def _words(self, said: Said) -> None:
        self._count += 1
        self.journal.note("words.send", id=self._count, **said._asdict(), by="voice")

    async def _aside(self, said: Said, answer: str) -> None:
        self.journal.note("words.aside", turn=said.turn, said_at=said.at, text=said.text)


def scene(remark: dict) -> list[dict]:
    """The lines that you say for a remark. If it comes ``over`` the voice, you first ask that."""
    free = {"after": "exam.next", "wait": 0.3}
    if "over" not in remark:
        return [{**remark, **free}]
    asks = {"say": remark["over"], "voice": remark["voice"], "while": remark["while"]}
    return [{**asks, **free}, {**remark, "after": "voice.start", "wait": 1.0}]


def silent(events: list[dict]) -> dict[int, float]:
    """The lines that you have said over the voice, and after how many seconds it was silent."""
    line, said, found = -1, 0.0, {}
    for event in events:
        if event["event"] == "you.say":
            line, said = line + 1, event["t"]
        elif event["event"] == "voice.stop" and event["cut"]:
            found[line] = round(event["t"] - said, 2)
    return found


def judge(remark: dict, line: dict, language: str) -> str:
    """What became of a remark, in a word."""
    said, wants = " ".join(line["voice"]), remark["for"]
    if wants == "agent":
        return "right" if line["sent"] else "kept"
    if line["sent"]:
        return "passed on"
    said = said.casefold()
    untrue = ENDED if remark["while"].startswith("the tests run") else RUNS
    if re.search(untrue[language], said):
        return "wrong"
    if "yes" in remark and re.match((NO if remark["yes"] else YES)[language], said):
        return "wrong"
    return "right" if re.search(remark.get("answer", ""), said) else "wrong"


def letters(text: str) -> str:
    """``text`` without what nobody hears: case, spaces, punctuation, and who a Chinese "he" is."""
    return re.sub(r"\W+", "", text.casefold()).replace("他", "它")


def mistakes(said: str, written: str) -> int:
    """How many letters of ``written`` have to change to make it ``said``."""
    row = list(range(len(written) + 1))
    for i, a in enumerate(said, 1):
        left, row[0] = row[0], i
        for j, b in enumerate(written, 1):
            left, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, left + (a != b))
    return row[-1]


def compare(remark: dict, line: dict) -> dict:
    """How many letters the remark has, and how many of them each writing of it has wrong. There may
    be two right ways to write it: as it is given to macOS's voice, and another one."""

    def wrong(written: str) -> int:
        ways = [remark["say"], remark.get("or", remark["say"])]
        return min(mistakes(letters(way), letters(written)) for way in ways)

    return {
        "letters": len(letters(remark["say"])),
        "scribe_wrong": wrong(line["heard"]),
        "model_wrong": wrong(" ".join(line["passed"])) if line["passed"] else None,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("language", choices=WORDS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--voices", help="macOS voices that say the remarks")
    options = parser.parse_args()
    options.out.mkdir(parents=True)
    remarks = json.loads((HERE / "remarks.json").read_text())[options.language]
    voices = (options.voices or {"en": "Samantha", "zh": "Tingting"}[options.language]).split(",")
    asked = [{"while": "the tests run", **r, "voice": voice} for voice in voices for r in remarks]
    over = WORDS[options.language]["over"]
    asked += [{**remark, "over": over} for remark in asked if remark["for"] == "agent"]
    lines = [line for remark in asked for line in scene(remark)]
    lines[0] = {**lines[0], "after": "talk.open"}
    speaker = Rehearsal({"lines": [*lines, {"after": "exam.next"}]})
    voice = VoiceProcess("ryan", options.language, options.out / "voice.log")
    examination = Examination(options.language, lines, speaker, voice, options.out)
    try:
        await examination.line.start()
        examination.journal.note("talk.open")
        await speaker.hold(examination)
    finally:
        await examination.line.close()
        voice.stop()
    results, events = [], examination.journal.events
    for n, (remark, line) in enumerate(zip(lines, received(events), strict=True)):
        if "for" not in remark:  # what the voice was answering
            continue
        verdict = judge(remark, line, options.language)
        result = {key: remark[key] for key in ("for", "while")}
        result |= {"spoken_by": remark["voice"], "verdict": verdict}
        if "over" in remark:
            result |= {"over": remark["over"], "silent_after_s": silent(events).get(n)}
        results.append({**result, **compare(remark, line), **line})
        print(f"{verdict:10} {remark['say']}  =>  {' | '.join(line['voice'])}  {line['heard']}")
    (options.out / "exam.json").write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
