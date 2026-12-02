"""Export the caller, worker stage times and completed coding requests for one room."""

import argparse
import json
from pathlib import Path

WORKER_FIELDS = (
    "turn",
    "interrupted",
    "transcript_ms",
    "end_of_turn_ms",
    "llm_ttft_ms",
    "llm_first_sentence_ms",
    "turn_to_first_sentence_ms",
    "tts_first_audio_ms",
    "e2e_ms",
)


def observations(caller, worker_log, coding, clocks, status):
    run = json.loads((caller / "run.json").read_text())
    room = f"flatshare-bot-{run['run_id']}-0"
    if run["config"]["callers"] != 1:
        raise ValueError("expected one caller on the coding client's host")
    (p0, w0), (p1, w1) = json.loads(clocks.read_text())
    if not (p0 < p1 and w0 <= run["started"] < run["finished"] <= w1):
        raise ValueError("clock readings must bracket the room")
    scale = (p1 - p0) / (w1 - w0)
    start = p0 + (run["started"] - w0) * scale
    duration = (run["finished"] - run["started"]) * scale

    bench = json.loads(coding.read_text())
    settings = json.loads(status.read_text())
    yield {
        "source": "setup",
        "caller": {
            k: run["config"][k]
            for k in ("callers", "turns", "warmup_turns", "barge_in", "in_order", "seed")
        },
        "worker": {
            k: settings.get(k)
            for k in (
                "audio",
                "turn_detection",
                "max_calls",
                "endpointing_min_delay",
                "endpointing_max_delay_s",
                "vad_min_silence",
            )
        },
        "coding": {k: bench[k] for k in ("model_id", "num_prompts", "max_concurrency")},
    }
    completed = sorted(
        [round((sent - start) * 1000, 3), round((sent + latency - start) * 1000, 3), prompt, output]
        for sent, latency, prompt, output, error in zip(
            bench["start_times"],
            bench["latencies"],
            bench["input_lens"],
            bench["output_lens"],
            bench["errors"],
            strict=True,
        )
        if not error
    )
    counts = len(completed), sum(r[2] for r in completed), sum(r[3] for r in completed)
    if counts != (bench["completed"], bench["total_input_tokens"], bench["total_output_tokens"]):
        raise ValueError("per-request counts disagree with the vLLM benchmark totals")
    yield {
        "source": "coding",
        "duration_s": bench["duration"],
        "room_s": duration,
        "failed": bench["failed"],
        "completed": completed,
    }
    for line in (caller / "turns.jsonl").read_text().splitlines():
        yield {"source": "caller", **json.loads(line)}
    with worker_log.open() as stream:
        for line in stream:
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            if row.get("name") == "flatshare_voice.turns" and row.get("room") == room:
                yield {"source": "worker", **{key: row[key] for key in WORKER_FIELDS if key in row}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("caller", "worker_log", "coding", "clocks", "status"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for row in observations(args.caller, args.worker_log, args.coding, args.clocks, args.status):
        print(json.dumps(row, separators=(",", ":")))
