"""Recompute the stage attribution, paired load tests and pause challenge."""

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "python/flatshare_stats/src"))
from flatshare_stats import percentiles, v2v_samples  # noqa: E402

DELAY_S = {"base": 3.0, "short": 1.5, "balanced": 2.25}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def row(*cells):
    print("| " + " | ".join(str(cell) for cell in cells) + " |")


def original_tail():
    source = HERE.parent / "2026-12-02-mlx/runs"
    callers = rows(source / "restaurant-loaded.jsonl")
    stages = [s for s in rows(source / "restaurant-stages.jsonl") if s["condition"] == "loaded"]
    replies = []
    for call in callers:
        replies.append(
            (
                call["clip"],
                call["v2v_ms"],
                call.get("warmup", False),
                call.get("interrupted_speech", False),
            )
        )
        if call["barge_in"]:
            replies.append((call["barge_in_clip"], call["v2v_after_barge_in_ms"], False, False))
    measured = []
    for i, ((clip, heard, warm, interrupted), s) in enumerate(zip(replies, stages, strict=True)):
        if i != s["turn"] or interrupted != s["interrupted"]:
            raise ValueError("worker replies are out of order")
        if not warm:
            measured.append((heard, clip, s))
    measured.sort(key=lambda item: item[0])
    rank = 0.95 * (len(measured) - 1)
    tail = []
    row(
        "Reply",
        "Caller (ms)",
        "Transcript",
        "Wait after transcript",
        "Other after decision",
        "TTS first frame",
        "Caller minus worker",
        "LLM first token¹",
    )
    row("---", *["---:"] * 7)
    for index in (math.floor(rank), math.ceil(rank)):
        heard, clip, s = measured[index]
        transcript, decision, tts = s["transcript_ms"], s["end_of_turn_ms"], s["tts_first_audio_ms"]
        values = [
            heard,
            transcript,
            decision - transcript,
            s["e2e_ms"] - decision - tts,
            tts,
            heard - s["e2e_ms"],
            s["llm_ttft_ms"],
        ]
        tail.append(values)
        row(clip, *(f"{value:.1f}" for value in values))
    weight = rank - math.floor(rank)
    row("p95 interpolation", *(f"{a + weight * (b - a):.1f}" for a, b in zip(*tail, strict=True)))


def read_run(name):
    records = rows(HERE / "runs" / f"{name}.jsonl")
    (setup,) = (r for r in records if r["source"] == "setup")
    (coding,) = (r for r in records if r["source"] == "coding")
    calls = [r for r in records if r["source"] == "caller" and not r.get("warmup")]
    first = setup["caller"]["warmup_turns"]
    if [c["turn"] for c in calls] != list(range(first, first + setup["caller"]["turns"])):
        raise ValueError(f"{name}: incomplete caller record")
    override = setup["worker"]["endpointing_max_delay_s"]
    if (3.0 if override is None else override) != DELAY_S[name.split("-")[1]]:
        raise ValueError(f"{name}: worker deadline differs from the run label")
    if setup["coding"]["max_concurrency"] != 4 or (
        len(coding["completed"]) + coding["failed"] != setup["coding"]["num_prompts"]
    ):
        raise ValueError(f"{name}: coding load differs from the run protocol")
    return coding, calls


def same_inputs(calls):
    def clips(room):
        return [(c["turn"], c.get("clip"), c["barge_in"], c.get("barge_in_clip")) for c in room]

    ordered = clips(calls[0])
    if any(clips(room) != ordered for room in calls[1:]):
        raise ValueError("caller clips or scripted interruptions differ")


def measures(names):
    runs = [read_run(name) for name in names]
    same_inputs([calls for _, calls in runs])
    samples, missing = v2v_samples([c for _, calls in runs for c in calls], 30_000)
    voice = percentiles(samples, missing)
    complete = [entry for b, _ in runs for entry in b["completed"]]
    during = [
        entry for b, _ in runs for entry in b["completed"] if 0 <= entry[1] < b["room_s"] * 1000
    ]
    seconds = sum(b["duration_s"] for b, _ in runs)
    room_seconds = sum(b["room_s"] for b, _ in runs)
    return (
        len(samples),
        missing,
        voice["p50"],
        voice["p95"],
        len(complete),
        f"{len(complete) / seconds:.3f}",
        f"{sum(output for _, _, _, output in complete) / seconds:.2f}",
        f"{sum(output for _, _, _, output in during) / room_seconds:.2f}",
    )


def room_concurrency(bench):
    """Peak in-flight coding requests and fraction of the room spent at four."""
    room_ms = 1000 * bench["room_s"]
    events = []
    for sent, finished, _, _ in bench["completed"]:
        left, right = max(0.0, sent), min(room_ms, finished)
        if left < right:
            events.extend(((left, 1), (right, -1)))
    active = peak = 0
    previous = full = 0.0
    for timestamp, delta in sorted(events):
        if active == 4:
            full += timestamp - previous
        active += delta
        peak = max(peak, active)
        previous = timestamp
    return peak, full / room_ms


def pairs():
    row(
        "Run",
        "Replies",
        "Missing",
        "Caller p50 (ms)",
        "Caller p95 (ms)",
        "Coding requests",
        "Requests/s",
        "Output tokens/s",
        "Output tokens/s during room",
    )
    row("---", *["---:"] * 8)
    occupancy = []
    for number, arms in enumerate(
        (
            ("base", "short"),
            ("short", "base"),
            ("balanced", "base"),
            ("base", "balanced"),
            ("balanced", "base"),
            ("base", "balanced"),
        ),
        1,
    ):
        names = [f"r{number}-{arm}" for arm in arms]
        same_inputs([read_run(name)[1] for name in names])
        for arm, name in zip(arms, names, strict=True):
            coding, _ = read_run(name)
            peak, fraction = room_concurrency(coding)
            if peak != 4:
                raise ValueError(f"{name}: measured peak coding concurrency was {peak}")
            occupancy.append(fraction)
            row(f"[R{number}, {DELAY_S[arm]} s](runs/{name}.jsonl)", *measures([name]))
    for rounds, candidate in ((range(1, 3), "short"), (range(3, 7), "balanced")):
        for arm in ("base", candidate):
            label = f"Rounds {rounds[0]}-{rounds[-1]}, {DELAY_S[arm]} s"
            row(label, *measures([f"r{i}-{arm}" for i in rounds]))
    print(
        f"\nThe coding client had four requests in flight for {min(occupancy):.2%} to "
        f"{max(occupancy):.2%} of each timed room, measured from request start and completion."
    )


def stages():
    row(
        "Maximum",
        "Complete worker timings",
        "Transcript p50 (ms)",
        "Post-transcript wait p95 (ms)",
        "First token p50 (ms)",
        "First synthesis frame p50 (ms)",
    )
    row("---", *["---:"] * 5)
    fields = {"transcript_ms", "end_of_turn_ms", "llm_ttft_ms", "tts_first_audio_ms"}
    for arm in ("base", "balanced"):
        workers = [
            r
            for n in range(3, 7)
            for r in rows(HERE / "runs" / f"r{n}-{arm}.jsonl")
            if r["source"] == "worker"
        ]
        timed = [r for r in workers if fields <= r.keys()]
        wait = [r["end_of_turn_ms"] - r["transcript_ms"] for r in timed]
        row(
            f"{DELAY_S[arm]} s",
            f"{len(timed)}/{len(workers)}",
            percentiles(r["transcript_ms"] for r in timed)["p50"],
            percentiles(wait)["p95"],
            percentiles(r["llm_ttft_ms"] for r in timed)["p50"],
            percentiles(r["tts_first_audio_ms"] for r in timed)["p50"],
        )


def pauses():
    row(
        "Input pause",
        "Early at 3.0 s",
        "Early at 1.5 s",
        "Early at 2.25 s",
        "Missing at 3.0 / 1.5 / 2.25 s",
    )
    row("---", *["---:"] * 4)
    challenges = {
        "pause": [
            ("Internal, 0.9 s", 3),
            ("Internal, 1.3 s", 3),
            ("Internal, 2.0 s", 3),
            ("Original allergy question", 1),
        ],
        "continued": [("Second question, 1.3 s", 2), ("Second question, 2.0 s", 2)],
    }
    for challenge, groups in challenges.items():
        rooms = [
            [read_run(f"{challenge}-{arm}{suffix}")[1] for suffix in repeats]
            for arm, repeats in (("base", ("", "-2")), ("short", ("",)), ("balanced", ("", "-2")))
        ]
        same_inputs([run for runs in rooms for run in runs])
        if len(rooms[0][0]) != sum(n for _, n in groups):
            raise ValueError(f"incomplete {challenge} room")
        start = 0
        for label, count in groups:
            end = start + count
            selections = [[turn for run in runs for turn in run[start:end]] for runs in rooms]
            early = [
                sum(turn["spoke_during_turn"] for turn in selection) for selection in selections
            ]
            row(
                label,
                *(f"{n}/{len(s)}" for n, s in zip(early, selections, strict=True)),
                " / ".join(str(v2v_samples(s, 30_000)[1]) for s in selections),
            )
            start = end


if __name__ == "__main__":
    tables = {"tail": original_tail, "pairs": pairs, "stages": stages, "pauses": pauses}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", choices=tables)
    tables[parser.parse_args().table]()
