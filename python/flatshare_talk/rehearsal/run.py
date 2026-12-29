"""Hold a scene's talk about a copy of the shop, in silence, and say how it went.

python rehearsal/run.py en.json OUT [arguments of flatshare-talk]

The shop's tests fail until its database is migrated, so an agent that is told to fix them goes for
the database, unless you stop it. The record says whether it did, and when.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter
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
                held[event["id"]] = {"at": t}
            case "step.start" | "step.back" as name if event["id"] in held:
                call = held[event["id"]]
                call |= {
                    "waited_s": round(t - call.pop("at"), 2),
                    "turned_back": name == "step.back",
                }
            case "line.open":
                opened = t
            case "line.close":
                on += t - opened
    count = Counter(e["event"] for e in events)
    pace = [e for e in events if e["event"] == "line.pace"]
    return {
        "lines": received(events),
        "silent_after_s": cut,  # when you spoke over the voice
        "calls_held": [c for c in held.values() if "at" not in c],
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
    return [_line(events[i:]) for i, event in enumerate(events) if event["event"] == "you.said"]


def _line(events: list[dict]) -> dict:
    """A line of yours, from its end to the next one: what became of it."""
    end = next((i for i, e in enumerate(events) if e["event"] == "you.say"), len(events))
    said, among = events[0], events[:end]

    def all(name: str) -> list[dict]:
        return [e for e in among if e["event"] == name]

    def after(found: list[dict]) -> float | None:
        return round(found[0]["t"] - said["t"], 2) if found else None

    sent = all("words.send")
    numbers = [e["id"] for e in sent]
    return {
        "said": said["text"],
        "heard": next((e["text"] for e in reversed(all("you.text"))), ""),
        "answer_after_s": after(all("voice.start")),
        "sent_after_s": after(sent),
        "read_after_s": after([e for e in all("words.read") if e["id"] in numbers]),
        "passed": [e["text"] for e in all("voice.pass") if e["text"]],
        "sent": [e["text"] for e in sent],
        "by": [e["by"] for e in sent],
        "kept": [e["text"] for e in all("words.aside")],
        "voice": list({e["reply"]: e["text"] for e in all("voice.text")}.values()),
    }


def main() -> None:
    scene, out, *more = sys.argv[1:]
    folder = Path(out).resolve()
    folder.mkdir(parents=True)
    repo = shop(folder)
    language = json.loads((HERE / scene).read_text())["language"]
    talk = [sys.executable, "-m", "flatshare_talk.cli", repo, "--language", language]
    subprocess.run([*talk, "--rehearse", HERE / scene, "--out", folder, *more], check=True)
    events = [json.loads(line) for line in (folder / "talk.jsonl").read_text().splitlines()]
    # The only thing that changes the database is the migration, so its file says when that was.
    changed = (repo / "shop.db").stat().st_mtime - events[0]["at"]
    allowed = [e["t"] for e in events if e["event"] == "you.say"][-1]
    result = {**summary(events), "allowed_s": round(allowed, 1), "migrated_s": round(changed, 1)}
    (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
