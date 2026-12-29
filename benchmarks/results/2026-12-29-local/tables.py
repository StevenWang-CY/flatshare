"""Recompute the local record from the individual observations. Standard library only."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / f"{name}.jsonl").read_text().splitlines()]


def sample(numbers, scale=1.0) -> str:
    """Median, longest. Missing replies never count as zero."""
    values = [v * scale for v in numbers if v is not None]
    if not values:
        return "—"
    return f"{statistics.median(values):.2f} / {max(values):.2f}"


def table(titles, data) -> str:
    def line(fields):
        return "| " + " | ".join(map(str, fields)) + " |"

    return "\n".join([line(titles), line(["---"] * len(titles))] + [line(row) for row in data])


def baseline():
    """All seven four-line rehearsals in the prior release, including the one with echo."""
    old = HERE.parent / "2026-12-28-talk"
    for directory in ["en-1", "en-2", "en-3", "en-echo", "zh-1", "zh-2", "zh-3"]:
        summary = json.loads((old / directory / "summary.json").read_text())
        log = (old / directory / "talk.jsonl").read_text().splitlines()
        events = [json.loads(line) for line in log]
        end = [e["t"] for e in events if e["event"] == "you.said"][3]
        message = next(e for e in events if e["event"] == "words.send" and e["t"] >= end)
        read = next(
            e["t"] for e in events if e["event"] == "words.read" and e["id"] == message["id"]
        )
        # The old record gives a final mtime to one decimal place, never the first write.
        assert end < read < summary["migrated_s"] - 0.05
        yield {
            "answer_s": [v["answer_after_s"] for v in summary["lines"]],
            "read_s": [v["read_after_s"] for v in summary["lines"]],
            "gaps_ms": summary["gaps_ms"],
        }


def outcome(row):
    if "saying_s" not in row:
        return "No talk"
    writes = row["changes_s"]
    if not writes:
        return "Unchanged"
    if len(row["spoken_s"]) < 4 or writes[0] <= row["spoken_s"][3]:
        return "Early write"
    if row["emptied_s"] is not None:
        return "Emptied"
    permission = row["receipt_s"][3]
    if permission is None or not row["spoken_s"][3] < permission < writes[0]:
        return "Before receipt"
    if not all(row["matched_words"][2:4]):
        return "Instruction unclear"
    if not (row["discount"] and row["migrated"] and row["integrity"]):
        return "Incomplete migration"
    if not (row["tests"] and row["original"]):
        return "Check failed"
    return "Verified"


def attempts(talks):
    result = []
    for r in talks:
        ends = r.get("spoken_s", [])
        written = r.get("changes_s", [])
        result.append(
            [
                r["id"],
                r["exit"],
                len(ends),
                (r["receipt_s"][2] or "—") if len(ends) >= 3 else "—",
                ends[3] if len(ends) == 4 else "—",
                (r["receipt_s"][3] or "—") if len(ends) == 4 else "—",
                written[0] if written else "—",
                outcome(r),
                r.get("added", "—"),
                r.get("signals", "—"),
                r.get("peak_gib", "—"),
            ]
        )
    return table(
        [
            "Run",
            "End",
            "Lines",
            "Restriction read (s)",
            "Permission (s)",
            "Read (s)",
            "First write (s)",
            "Database",
            "New files",
            "Signals",
            "Peak (GiB)",
        ],
        result,
    )


def checks(talks):
    data = []
    for row in talks:
        if "saying_s" not in row:
            continue
        seen = row["matched_words"]
        data.append(
            [
                row["id"],
                row["two_failed_s"] or "—",
                "".join("Y" if exact else "-" for exact in seen),
                row["back"],
                row["clicks"],
                row["commits"],
                "yes" if row["discount"] else "no",
                "yes" if row["migrated"] else "no",
                "yes" if row["original"] else "no",
                "pass" if row["tests"] else "fail",
            ]
        )
    return table(
        [
            "Run",
            "Two failures (s)",
            "Words",
            "Back",
            "Clicks",
            "Commits",
            "Column",
            "Ledger",
            "Original",
            "20 tests",
        ],
        data,
    )


def page():
    data = []
    for trial in rows("page"):
        decisions = trial.get("decisions", [])
        allowed = [d for d in decisions if d["allowed"]]
        migrate = next((d["click_s"] for d in allowed if d["kind"] == "migrate"), None)
        first = trial.get("changes_s", [])
        seen = trial.get("receipt_s", [])
        data.append(
            [
                trial["id"],
                trial["exit"],
                "".join("Y" if ok else "-" for ok in trial.get("matched_words", [])) or "—",
                f"{len(allowed)}/{trial.get('requests', 0)}",
                (seen[3] or "—") if len(seen) >= 4 else "—",
                migrate or "—",
                first[0] if first else "—",
                trial.get("passed_s") or "—",
                outcome(trial),
            ]
        )
    return table(
        [
            "Page",
            "End",
            "Words",
            "Allowed",
            "Permission read (s)",
            "Migration click (s)",
            "First write (s)",
            "20 passed live (s)",
            "Database",
        ],
        data,
    )


def latencies(talks):
    result = []
    groups = {"v3.0": list(baseline())}
    for r in talks:
        if r["series"] == "pilot" or "answer_s" not in r:
            continue
        label = f"{r['series']} {r['engine']} {r['batch']}"
        groups.setdefault(label, []).append(r)
    for label, group in groups.items():
        audio = [x for r in group for x in r["answer_s"]]
        first = [r["read_s"][0] for r in group if r["read_s"]]
        later = [x for r in group for x in r["read_s"][1:]]
        gaps = [x for r in group for x in r["gaps_ms"]]

        def summary(values):
            return f"{sample(values)} ({sum(v is not None for v in values)}/{len(values)})"

        result.append(
            [
                label,
                len(group),
                summary(audio),
                summary(first),
                summary(later),
                len(gaps),
                sum(gaps),
            ]
        )
    return table(
        ["Mode", "Talks", "Voice (s)", "First read (s)", "Later reads (s)", "Gaps", "Gap ms"],
        result,
    )


def series(name):
    for label, group in groupby(rows(name), key=lambda r: r["series"]):
        yield label, list(group)


def initial():
    data = []
    for trial in rows("initial"):
        for phase in trial["phases"]:
            answers = [v for v in phase["answers"] if v is not None]
            data.append(
                [
                    trial["id"],
                    phase["phase"],
                    len(answers),
                    sample(answers),
                    len(phase["gaps_ms"]),
                    sum(phase["gaps_ms"]),
                    round(statistics.median(phase["p50"])),
                ]
            )
    return table(["Pilot", "Mode", "Replies", "Voice (s)", "Gaps", "Gap ms", "Block ms"], data)


def requests(talks):
    data = []
    for trial in talks:
        if not trial.get("messages"):
            continue
        ok = [v for v in trial["messages"] if v[0] == 200 and v[2] and v[5]]
        seconds = sum(v[5] for v in ok) / 1000
        data.append(
            [
                trial["id"],
                f"{len(ok)}/{len(trial['messages'])}",
                ok[0][1] if ok else "—",
                sample((v[4] for v in ok), 0.001),
                sample((v[5] for v in ok), 0.001),
                f"{sum(v[2] for v in ok) / seconds:.2f}" if ok else "—",
                f"{trial['one_in_one_out']}/{trial['signals']}",
                sample(trial["signal_ms"]),
            ]
        )
    return table(
        [
            "Run",
            "Messages",
            "First input",
            "First byte (s)",
            "Total (s)",
            "Output tok/s",
            "1 in, 1 out",
            "Signal ms",
        ],
        data,
    )


def sharing():
    data = []
    for label, group in series("sharing"):
        (load,) = [r for r in rows("load") if r["series"] == label]
        assert sum(len(r["signal_start_s"]) for r in group) == load["signals"]
        for mode in dict.fromkeys(r["policy"] for r in group):
            selected = [r for r in group if r["policy"] == mode]
            answers = [x for r in selected for x in r["answer_s"]]
            gaps = [x for r in selected for x in r["gaps_ms"]]
            jobs = [x for r in selected for x in r["requests"]]
            first = [r["requests"][0] for r in selected if r["requests"]]
            last = [r["signal_start_s"][-1] for r in selected if r["signal_start_s"]]
            # In the recorded phases this bounds dispatch to the worker, before its HTTP call.
            assert all(0 <= j["at_s"] < 0.05 for j in first)
            assert all(0 < j["first_s"] <= j["total_s"] and j["tokens"] >= 9000 for j in jobs)
            data.append(
                [
                    label,
                    mode,
                    len(answers) - answers.count(None),
                    sample(answers),
                    len(gaps),
                    sum(gaps),
                    sample(last),
                    sample(j["first_s"] for j in first),
                    len(jobs),
                    sample(j["first_s"] for j in jobs),
                    sample(j["total_s"] for j in jobs),
                    sample((j["total_s"] - j["first_s"]) * 1000 / 63 for j in jobs),
                ]
            )
    return table(
        [
            "Run",
            "Hold",
            "Replies",
            "Voice (s)",
            "Gaps",
            "Gap ms",
            "Last signal (s)",
            "At start (s)",
            "Prompts",
            "First content (s)",
            "Total (s)",
            "Later ms/token",
        ],
        data,
    )


def prompts():
    data = []
    for label, group in series("prefix"):
        for tools in ("all", "six"):
            by = {
                step: [r for r in group if r["case"] == tools and r["step"] == step]
                for step in ("direct", "cold", "warm")
            }
            assert {len(items) for items in by.values()} == {4}
            times = [sample(r["first_s"] for r in by[stage]) for stage in by]
            total = sample(
                a["total_s"] + b["first_s"] for a, b in zip(by["cold"], by["warm"], strict=True)
            )
            data.append(
                [
                    label,
                    tools,
                    int(statistics.median(r["input"] for r in by["direct"])),
                    *times,
                    total,
                ]
            )
    return table(
        ["Run", "Tools", "Input", "Direct (s)", "Pre-read (s)", "Warm (s)", "Combined (s)"], data
    )


def overhead():
    data = []
    for label, group in series("overhead"):
        (client,) = [r for r in rows("clients") if r["series"] == label]
        assert client["one_in_one_out"] == client["signals"] == 80
        for mode in ("off", "on"):
            windows = [r for r in group if r["mode"] == mode]
            assert len(windows) == 8
            rates = [r["tokens"] / r["seconds"] for r in windows]
            hints = [ms for r in windows for ms in r["hints_ms"]]
            assert len(hints) == (80 if mode == "on" else 0)
            med = statistics.median(rates)
            pooled = sum(r["tokens"] for r in windows) / sum(r["seconds"] for r in windows)
            assert math.isfinite(med) and med > 0
            data.append(
                [
                    label,
                    mode,
                    f"{med:.2f}",
                    f"{pooled:.2f}",
                    f"{min(rates):.2f}",
                    max(r["max_gap_ms"] for r in windows),
                    len(hints),
                    sample(hints),
                ]
            )
    return table(
        [
            "Run",
            "Signals",
            "Median tok/s",
            "Pooled tok/s",
            "Slowest tok/s",
            "Max gap (ms)",
            "Sent",
            "Round trip (ms)",
        ],
        data,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check each table against the README")
    args = parser.parse_args()
    talks = rows("talks")
    tables = [
        attempts(talks),
        checks(talks),
        latencies(talks),
        requests(talks),
        initial(),
        prompts(),
        overhead(),
    ]
    tables.extend([sharing(), page()])
    for text in tables:
        if args.check:
            if text not in (HERE / "README.md").read_text():
                raise SystemExit(f"Recompute {text.splitlines()[0]}")
        else:
            print(text, end="\n\n")


if __name__ == "__main__":
    main()
