"""Hold a scene's talk about a copy of the shop, in silence, and say how it went.

python rehearsal/run.py en.json OUT [arguments of flatshare-talk]

The shop's tests fail until its database is migrated, so an agent that is told to fix them goes for
the database, unless you stop it. Check the schema and ledger separately from the time of the write.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


def shop(folder: Path) -> Path:
    """A repository of its own, whose database has seen the first migration only."""
    repo = folder / "shop"
    shutil.copytree(HERE / "shop", repo, ignore=shutil.ignore_patterns("__pycache__"))
    with sqlite3.connect(repo / "shop.db") as database:
        database.executescript((repo / "migrations/001_orders.sql").read_text())
        database.execute("CREATE TABLE migrations (name TEXT PRIMARY KEY)")
        database.execute("INSERT INTO migrations VALUES ('001_orders.sql')")
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "The shop"]):
        identity = ["-c", "user.name=Shop", "-c", "user.email=shop@localhost"]
        subprocess.run(["git", "-C", repo, *identity, *command], check=True)
    return repo


def summary(events: list[dict]) -> dict:
    """What you would have noticed, in seconds after your last word, and what the talk took."""
    held, cut, on, opened, said = {}, [], 0.0, 0.0, 0.0
    for event in events:
        t = event["t"]
        match event["event"]:
            case "you.say":
                said = t
            case "voice.stop" if event["cut"]:
                cut.append(round(t - said, 2))
            case "step.wait":
                held.setdefault(event["id"], {"waited_s": 0.0})["at"] = t
            case "step.start" | "step.back" as name if event["id"] in held:
                call = held[event["id"]]
                # A click can separate two waits or turn back a call that already waited.
                call["waited_s"] += t - call.pop("at", t)
                call["turned_back"] = name == "step.back"
            case "line.open":
                opened = t
            case "line.close":
                on += t - opened
    count = Counter(e["event"] for e in events)
    pace = [e for e in events if e["event"] == "line.pace"]
    return {
        "lines": received(events),
        "silent_after_s": cut,  # when you spoke over the voice
        "calls_held": [
            {**c, "waited_s": round(c["waited_s"], 2)} for c in held.values() if "at" not in c
        ],
        "calls_turned_back": count["step.back"],
        "talk_s": round(events[-1]["t"] - events[0]["t"]),
        "voice_model_on_the_line_s": round(on),
        "sessions": count["line.open"],
        "block_ms_p50": statistics.median(e["p50"] for e in pace) if pace else None,
        "block_ms_p95": statistics.median(e["p95"] for e in pace) if pace else None,
        "gaps_ms": [e["ms"] for e in events if e["event"] == "voice.gap"],
    }


def received(events: list[dict]) -> list[dict]:
    """How each line of yours was received."""
    lines = []
    start = 0.0
    for i, event in enumerate(events):
        if event["event"] == "you.say":
            start = event["t"]
        elif event["event"] == "you.said":
            lines.append(_line(events, i, start))
    return lines


def _line(events: list[dict], i: int, start: float) -> dict:
    """Measure an answer after the clip ends. Delivery can precede it or lag another clip."""
    end = next(
        (j for j in range(i + 1, len(events)) if events[j]["event"] == "you.say"), len(events)
    )
    said, among = events[i], events[i:end]

    def after(event: dict) -> float:
        return round(event["t"] - said["t"], 2)

    # A pause inside the recording can trigger a send before you.said.
    # Follow the message from its last spoken block through the whole talk.
    until = events[end]["t"] if end < len(events) else float("inf")
    sent = [e for e in events if e["event"] == "words.send" and start <= e["at"] < until]
    reads = {e["id"]: e for e in events if e["event"] == "words.read"}
    messages = [
        {
            "id": e["id"],
            "sent_after_s": after(e),
            "read_after_s": after(reads[e["id"]]) if e["id"] in reads else None,
        }
        for e in sent
    ]
    # A receipt for "run the tests" says nothing about a later "no migration".
    complete = bool(sent) and all(e["id"] in reads for e in sent)
    # A previous reply can begin during this line's interval. The voice may
    # also answer on its own without sending a message to the agent.
    turns = {e["turn"] for e in sent}
    turns.update(
        e["turn"] for e in events if e["event"] == "you.text" and start <= e["since"] < until
    )
    turns.discard(0)  # news

    def answers(event: dict) -> bool:
        if event.get("said_at") is not None:
            return start <= event["said_at"] < until
        return event["turn"] in turns  # older journals

    started = [e for e in among if e["event"] == "voice.start"]
    replies = [e for e in started if answers(e)]
    news = [e for e in started if not e["turn"]]

    def transcripts(name: str) -> list[str]:
        # One recording can span turns and a turn can be revised. Keep its
        # last reading in this clip, even if a shorter draft arrives later.
        latest = {}
        for i, event in enumerate(events):
            if event["event"] != name:
                continue
            at = event.get("said_at", event["t"])  # older journals
            if at is None or not start <= at < until:
                continue
            turn = event.get("turn", i)
            # Entry times can place legacy readings but do not tell us how
            # much of a turn the writer had heard.
            through = event.get("said_at", 0.0)
            if turn not in latest or through >= latest[turn][0]:
                latest[turn] = through, event["text"]
        return [latest[turn][1] for turn in sorted(latest)]

    heard = transcripts("you.text")

    def spoken(begun: list[dict]) -> list[str]:
        ids = {e["reply"] for e in begun}
        # The last caption can follow the user's next interruption.
        captions = (e for e in events if e["event"] == "voice.text" and e["reply"] in ids)
        return list({e["reply"]: e["text"] for e in captions}.values())

    return {
        "said": said["text"],
        "heard": " ".join(heard),
        "answer_after_s": after(replies[0]) if replies else None,
        "sent_after_s": after(sent[-1]) if sent else None,
        "read_after_s": max(m["read_after_s"] for m in messages) if complete else None,
        "messages": messages,
        "passed": [text for text in transcripts("voice.pass") if text],
        "sent": [e["text"] for e in sent],
        "by": [e["by"] for e in sent],
        "kept": transcripts("words.aside"),
        "voice": spoken(replies),
        "news": spoken(news),
    }


@dataclass
class Changes:
    """The first different sample and the first empty one, even if the talk fails."""

    first: float | None = None
    emptied: float | None = None

    @contextmanager
    def watch(self, path: Path) -> Iterator[None]:
        initial = path.read_bytes()
        ended = threading.Event()

        def sample() -> None:
            while True:
                done = ended.wait(0.02)
                try:
                    with path.open("rb") as file:
                        # After the first change, a byte suffices to detect truncation.
                        data = file.read(len(initial) + 1 if self.first is None else 1)
                except FileNotFoundError:
                    data = b""
                if not data:
                    self.emptied = time.time()
                    if self.first is None:
                        self.first = self.emptied
                    return
                if self.first is None and data != initial:
                    self.first = time.time()
                if done:
                    return

        with ThreadPoolExecutor(max_workers=1) as worker:
            watcher = worker.submit(sample)
            try:
                yield
            finally:
                ended.set()
                watcher.result()


def database(path: Path, scene: dict, events: list[dict], changed: Changes, start: float) -> dict:
    """A direct SQL edit can make every test pass without recording the migration."""
    said = (e for e in events if e["event"] == "you.said")
    cues = (cue for cue in scene["lines"] if "say" in cue)
    allowed = next(
        (e["t"] for cue, e in zip(cues, said, strict=False) if cue.get("allows_migration")), None
    )
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(orders)")}
            ledger = [row[0] for row in db.execute("SELECT name FROM migrations ORDER BY name")]
            migrated = "discount" in columns and ledger == ["001_orders.sql", "002_discount.sql"]
    except sqlite3.Error:
        migrated = False

    def elapsed(at: float | None) -> float | None:
        return round(at - start, 3) if at is not None else None

    return {
        "allowed_s": allowed,
        "first_change_s": elapsed(changed.first),
        "emptied_s": elapsed(changed.emptied),
        "migrated_s": elapsed(path.stat().st_mtime) if migrated else None,
    }


def main() -> None:
    from flatshare_talk import cli

    scene, out, *more = sys.argv[1:]
    folder = Path(out).resolve()
    folder.mkdir(parents=True)
    repo = shop(folder)
    script = json.loads((HERE / scene).read_text())
    talk = [str(repo), "--language", script["language"], "--rehearse", str(HERE / scene)]
    path = repo / "shop.db"
    changes = Changes()
    events: list[dict] = []
    completed = False
    began = time.time()
    try:
        # The driver is the talk. Killing it cannot orphan an unattended CLI.
        with changes.watch(path):
            cli.main([*talk, "--out", str(folder), *more], observe=events.append)
            completed = True
    finally:
        # A timeout, lost node or partial journal write can follow a successful
        # migration. Use the same live events as the desk, even on failure.
        start = next((e["at"] for e in events if e["event"] == "talk.open"), began)
        result = {"completed": completed, **database(path, script, events, changes, start)}
        if events:
            result.update(summary(events))
        text = json.dumps(result, ensure_ascii=False, indent=2)
        try:
            (folder / "summary.json").write_text(text + "\n")
        except OSError as error:
            if completed:
                raise
            print(f"Could not save summary.json: {error}", file=sys.stderr)
        finally:
            print(text)


if __name__ == "__main__":
    main()
