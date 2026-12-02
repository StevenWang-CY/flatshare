"""Recompute the M5 Max comparison from the original probe and tail output."""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "a100"))
sys.path.insert(0, str(HERE.parents[2] / "python/flatshare_stats/src"))
from probe_results import THROUGHPUT, parse_probe, parse_tail  # noqa: E402

from flatshare_stats import percentiles, v2v_samples  # noqa: E402


def block(number, arm):
    raw = (HERE / "runs" / f"{number}-{arm}.txt").read_text()
    probes, tail = raw.split("# tail\n")
    cases = {"kv": [], "prefill": []}
    for match in re.finditer(r"^# (kv|prefill) trial (\d+) seed (\d+)\n([^#]+)", probes, re.M):
        case, trial, seed, line = match.groups()
        assert int(seed) == number * 100 + int(trial) + (50 if case == "kv" else 0)
        result = parse_probe(line)
        assert case == result.case and result.marks[48] is not None
        if int(trial) > 0:
            cases[case].append(result)
    assert all(len(results) == 3 for results in cases.values())
    steady = parse_tail(tail)
    return [
        median(p.ttft_ms for p in cases["kv"]),
        median(p.marks[48] for p in cases["prefill"]),
        steady.ttft["p95"][0],
        steady.replies[48]["p95"][0],
        steady.requests_per_s,
        steady.turns,
        steady.failed,
        steady.stopped,
    ]


def row(label, values):
    return "| " + label + " | " + " | ".join(f"{value:g}" for value in values) + " |"


def scheduler_table():
    print(
        "| Round / scheduler | KV first token (ms) | Prefill 48 tokens (ms) | "
        "Tail first token p95 (ms) | Tail 48 tokens p95 (ms) | Agent req/s | Turns | Failed | Agents stopped |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    results = {arm: [] for arm in ("stock", "room")}
    for number in range(1, 5):
        for arm in ("stock", "room") if number % 2 else ("room", "stock"):
            values = block(number, arm)
            results[arm].append(values)
            print(row(f"{number} {arm}", values))
    for arm, blocks in results.items():
        columns = list(zip(*blocks, strict=True))
        print(row(arm, [median(col) for col in columns[:5]] + [sum(col) for col in columns[5:]]))


def prefill_table():
    raw = (HERE / "runs/prefill-dispatch.txt").read_text()
    trials = {}
    for record in raw.split("# round ")[1:]:
        header, result, counts = record.splitlines()
        number, arm, _, trial, _, seed = header.split()
        assert int(seed) == 100 * int(number) + int(trial)
        probe = parse_probe(result)
        streams = re.fullmatch(
            r"probe: background streams with a first token: (\d+)/3 at dispatch, (\d+)/3 at reply end",
            counts,
        )
        assert streams and probe.running == 3 and probe.marks[48] is not None
        before, after = map(int, streams.groups())
        assert 0 <= before < 3 and before <= after <= 3
        key = (int(number), arm, int(trial))
        assert key not in trials
        trials[key] = before, probe.marks[48]
    assert len(trials) == 32
    measured = [before for (_, _, trial), (before, _) in trials.items() if trial > 0]
    print(
        f"In {measured.count(2)} of {len(measured)} measured trials, two of the three background "
        "streams had delivered a first token at dispatch."
    )
    print()
    print("| Round | Stock 48 tokens (ms) | Make-room 48 tokens (ms) |")
    print("|---|---:|---:|")
    for number in range(1, 5):
        times = [median(trials[number, arm, i][1] for i in (1, 2, 3)) for arm in ("stock", "room")]
        print(row(str(number), times))


def voice_table():
    print(
        "| Restaurant calls | Turns | Interruptions | Audio replies expected | Missing | "
        "First audio p50 (ms) | First audio p95 (ms) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in ("alone", "loaded"):
        lines = (HERE / "runs" / f"restaurant-{name}.jsonl").read_text().splitlines()
        turns = (json.loads(line) for line in lines)
        measured = [turn for turn in turns if not turn.get("warmup")]
        samples, missing = v2v_samples(measured, 30_000)
        times = percentiles(samples, missing)
        print(
            row(
                name,
                [
                    len(measured),
                    sum(bool(t.get("barge_in")) for t in measured),
                    len(samples),
                    missing,
                    times["p50"],
                    times["p95"],
                ],
            )
        )


def arrivals_table():
    attempts = [
        json.loads(line)
        for line in (HERE / "runs/arrivals-attempts.jsonl").read_text().splitlines()
    ]
    turns = [
        json.loads(line) for line in (HERE / "runs/arrivals-turns.jsonl").read_text().splitlines()
    ]
    measured = [turn for turn in turns if not turn.get("warmup")]
    samples, missing = v2v_samples(measured, 30_000)
    times = percentiles(samples, missing)
    print(
        "| Attempts | Calls completed | Refused at capacity | Other outcomes | Measured turns | "
        "Audio replies expected | Missing | First audio p95 (ms) |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    completed = sum(a.get("ended") == "completed" for a in attempts)
    full = sum(a["outcome"] == "refused" and a["reason"] == "capacity" for a in attempts)
    print(
        row(
            str(len(attempts)),
            [
                completed,
                full,
                len(attempts) - completed - full,
                len(measured),
                len(samples),
                missing,
                times["p95"],
            ],
        )
    )


def step_table():
    print(
        "| Round | Step cap | Turns | Failed | First token p95 (ms) | 48 tokens p95 (ms) | "
        "Completed agent requests | Agent prompt tokens/s |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for number, caps in ((1, (128, 256, 512)), (2, (512, 256, 128))):
        for cap in caps:
            log = (HERE / "runs" / f"step-{number}-{cap}.txt").read_text()
            tail = parse_tail(log)
            work = next(
                THROUGHPUT.fullmatch(line)
                for line in log.splitlines()
                if line.startswith("agents:")
            )
            print(
                row(
                    str(number),
                    [
                        cap,
                        tail.turns,
                        tail.failed,
                        tail.ttft["p95"][0],
                        tail.replies[48]["p95"][0],
                        int(work["requests"]),
                        int(work["prompt"].replace(",", "")),
                    ],
                )
            )


if __name__ == "__main__":
    tables = {
        "scheduler": scheduler_table,
        "prefill": prefill_table,
        "voice": voice_table,
        "steps": step_table,
        "arrivals": arrivals_table,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", choices=tables, default="scheduler")
    tables[parser.parse_args().table]()
