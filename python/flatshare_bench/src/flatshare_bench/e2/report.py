"""The comparison of several runs (``flatshare-bench e2 report``): a row for each (:func:`load_points`), which
:mod:`.frontier` writes as frontier.csv and frontier.md.

Runs are compared only within a workload: the agents' corpus and the number of callers, and the GPU, the model and the
warm-up turns where they are not the usual ones. Runs of one configuration in several campaigns are repeats, and count
once, at their medians. Within an arm and a workload, a configuration is on the frontier when no other one serves the
agents as many tokens at a voice-to-voice p95 as low.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import orjson

import flatshare_stats
from flatshare_bench.e2.record import compact, point_engine
from flatshare_bench.e2.summary import WATERFALL
from flatshare_stats import percentiles, summarize

Row = Mapping[str, Any]

REPLY_TIMEOUT_MS = 30_000.0
"""How long a caller waits for a reply. One that never came counts as this long in every percentile."""
SLO_MARGIN_MS = 250.0
"""What agents may add to the calls' p95 without them."""

COLUMNS = (
    "arm",
    "workload",
    "point",
    "campaign",
    "label",
    "frontier",
    "callers",
    "sessions",
    "preemptive_generation",
    "engine",
    "router",
    "background_tokens_per_s",
    "background_requests_per_s",
    "v2v_p50_ms",
    "v2v_p95_ms",
    "v2v_p99_ms",
    "voice_turns",
    "voice_errors",
    "barge_in_to_silence_p95_ms",
    "agent_ttft_p50_ms",
    "agent_ttft_p99_ms",
    "realtime_first_byte_p95_ms",
    "realtime_first_byte_source",
    "engine_preemptions",
    "shed",
    "refused",
    "resubmitted",
    "gateway_background_tokens_per_s",
)
"""frontier.csv's columns. ``campaign`` is the directory that holds the run's, ``refused`` adds up the gateway's
admission point and the engine's queue limits, and the last column is the gateway's own count of the agents' tokens."""
WORKER_COLUMNS = (
    *(f"{stage.removesuffix('_ms')}_{q}_ms" for stage in WATERFALL for q in ("p50", "p95")),
    "events_sent",
    "events_dropped",
    "events_failed",
)
GPU_COLUMNS = ("gpu_sm_clock_p50_mhz", "gpu_temperature_max_c")
ADMISSION_COLUMNS = (
    "deferred_headroom",
    "deferred_critical",
    "degraded_replies",
    "realtime_replies",
    "degraded_share",
)
FIRST_SCHEDULE = {
    "local_compute": "first_schedule_computed_tokens",
    "local_cache_hit": "first_schedule_gpu_hit_tokens",
    "external_kv_transfer": "first_schedule_cpu_hit_tokens",
}
"""Where vLLM found a prompt's tokens the first time it scheduled the request, and their columns."""
CPU_TIER_COLUMNS = (
    *FIRST_SCHEDULE.values(),
    "cpu_tier_loaded_tokens",
    "cpu_tier_stored_tokens",
    "kv_bytes_per_token",
)
WINDOW_COLUMNS = ("fixed_window_tokens_per_s", "fixed_window_s")
NODE_COLUMNS = ("node",)
OPTIONAL = (
    WORKER_COLUMNS,
    GPU_COLUMNS,
    ADMISSION_COLUMNS,
    CPU_TIER_COLUMNS,
    WINDOW_COLUMNS,
    NODE_COLUMNS,
)
"""The groups of columns that only some runs have. A group is written when one of the runs has it."""
REPEATED = (
    "background_tokens_per_s",
    "fixed_window_tokens_per_s",
    "v2v_p50_ms",
    "v2v_p95_ms",
    "v2v_p99_ms",
    "agent_ttft_p50_ms",
    "agent_ttft_p99_ms",
    "realtime_first_byte_p95_ms",
    "voice_errors",
)
"""The columns that a configuration has the median of over its runs."""

ABLATIONS = {
    "disc-a9-no-headroom-s24": "9-no-headroom",
    "disc-a9-no-throttle-s24": "9-no-throttle",
    "disc-a9-budget0-s24": "9-budget0",
    "disc-a9-budget500-s24": "9-budget500",
    "disc-a9-no-degrade-s24": "9-no-degrade",
    "disc-a9-window48-s24": "9-window48",
    "disc-a9-no-events-s24": "9-no-events",
    "disc-a9-trigger-request-s24": "9-trigger-request",
    "disc-a9-engine-only-s24": "9-engine-only",
    "disc-a9-gateway-only-s24": "9-gateway-only",
    "disc-a9-no-kv-makeroom-s24": "9-no-kv-makeroom",
    "disc-a9-no-reserve-s24": "9-no-reserve",
    "disc-a9-no-budget-cap-s24": "9-no-budget-cap",
    "disc-pr-a-s24": "9-pr-a",
    "disc-pr-ab-s24": "9-pr-ab",
    "disc-pr-ab48-s24": "9-pr-ab48",
}
"""Configurations whose files say ``arm = 9`` and which leave out a part of it or change it: each is an arm of its own
here, and never on arm 9's frontier."""
LABELS = (
    ("vLLM PRs A and B", "vLLM #63350 and #63351"),
    ("vLLM PR A", "vLLM #63350"),
    ("Leaseholder", "Arm 9"),
)
"""Names in the records' labels, and what the report writes for them. The last is the project's former name."""
LIFECYCLE_POLICY = ("lifecycle", "leaseholder")
"""The gateway's ``[admission] policy`` that follows each call, by its name and its former one."""
USUAL_GPU = "NVIDIA GeForce RTX 5060 Ti"
USUAL_MODEL = "Qwen/Qwen3-4B-Instruct-2507-FP8"
USUAL_WORKLOAD = ("weka-x32", 2)
"""The corpus and the callers of a file that names neither."""
STACKED = ("end_of_turn_ms", "turn_to_first_sentence_ms", "tts_first_audio_ms")
"""The worker's stages that follow one another from the end of the caller's speech. What is left of the callers'
latency is transport and playout."""


# A run's row


def load_points(run_dirs: Iterable[Path]) -> tuple[list[dict[str, Any]], list[Path]]:
    """A row for each complete run, by workload and arm, and the directories of the runs that did not complete."""
    rows, incomplete = [], []
    for run_dir in run_dirs:
        if (found := compact(run_dir)) is None:
            incomplete.append(run_dir)
        else:
            rows.append(_row(run_dir, *found))
    several = len({row["warmup_turns"] for row in rows}) > 1  # else no workload names them
    for row in rows:
        row["workload"] = _workload(row, several)
    groups = configurations(rows)
    mark_frontier(groups)
    placed = {configuration(group): group for group in groups}
    for row in rows:
        row["frontier"] = placed[configuration(row)]["frontier"]

    def order(row: Row) -> tuple[Any, ...]:
        return (
            row["hardware"],
            row["warmup_turns"],
            (row["data"], row["callers"]) != USUAL_WORKLOAD,
            row["data"] != USUAL_WORKLOAD[0],
            row["data"],
            row["callers"],
            arm_order(row["arm"]),
            placed[configuration(row)]["background_tokens_per_s"],
            row["point"],
            row["campaign"],
        )

    return sorted(rows, key=order), incomplete


def _row(run_dir: Path, run: Row, summary: Row) -> dict[str, Any]:
    """A run's columns but for its workload and its place on the frontier, which depend on the others."""
    arm = run["arm"]
    # A run without calls has no voice.
    voice = summary["voice"] or {"turns": 0, "errors": 0, "barge_in_to_silence_ms": {}}
    background = summary["background"] or {}
    gateway, engine = summary["gateway"], summary["engine"]
    worker = summary.get("worker") or {}
    waterfall, events = worker.get("waterfall") or {}, worker.get("events") or {}
    samples = v2v_samples(run_dir / "bots" / "turns.jsonl") if summary["voice"] else []
    v2v = percentiles(samples)
    settings = point_engine(run_dir)
    clocks = summary.get("gpu") or {}
    fixed = background.get("fixed_window") or {}
    label = arm["label"]
    for recorded, shown in LABELS:
        label = label.replace(recorded, shown)
    row = {
        "arm": ABLATIONS.get(run["name"], str(arm["arm"])),
        "point": run["name"],
        "campaign": run_dir.absolute().parent.name,
        "label": label,
        "callers": arm["voice"]["callers"],
        "sessions": arm["agents"]["sessions"],
        "preemptive_generation": arm["voice"]["preemptive_generation"],
        "engine": " ".join([arm["engine"]["variant"], *arm["engine"]["flags"]]),
        "router": arm["router"] or "",
        "background_tokens_per_s": background.get("tokens_per_s", 0.0),
        "background_requests_per_s": background.get("requests_per_s", 0.0),
        "v2v_p50_ms": v2v.get("p50"),
        "v2v_p95_ms": v2v.get("p95"),
        "v2v_p99_ms": v2v.get("p99"),
        "voice_turns": voice["turns"],
        "voice_errors": voice["errors"],
        "barge_in_to_silence_p95_ms": voice["barge_in_to_silence_ms"].get("p95"),
        "agent_ttft_p50_ms": background.get("ttft_ms", {}).get("p50"),
        "agent_ttft_p99_ms": background.get("ttft_ms", {}).get("p99"),
        "realtime_first_byte_p95_ms": gateway["realtime_first_byte_ms"].get("p95"),
        "realtime_first_byte_source": gateway["realtime_first_byte_ms"]["source"],
        "engine_preemptions": engine["preemptions"],
        "shed": gateway["shed"],
        "refused": _sum(gateway["refused"], *(engine["refused"] or {}).values()),
        "resubmitted": gateway["resubmitted"],
        "gateway_background_tokens_per_s": gateway["background_tokens_per_s"],
        "fixed_window_tokens_per_s": fixed.get("tokens_per_s"),
        "fixed_window_s": fixed.get("seconds"),
        "node": run.get("node"),
    }
    row |= {
        f"{stage.removesuffix('_ms')}_{q}_ms": waterfall.get(stage, {}).get(q)
        for stage in WATERFALL
        for q in ("p50", "p95")
    }
    row |= {f"events_{kind}": events.get(kind) for kind in ("sent", "dropped", "failed")}
    row |= {column: clocks.get(column.removeprefix("gpu_")) for column in GPU_COLUMNS}
    policy = ((arm.get("gateway") or {}).get("admission") or {}).get("policy")
    row |= (
        lifecycle_counts(gateway.get("counters") or {})
        if policy in LIFECYCLE_POLICY
        else dict.fromkeys(ADMISSION_COLUMNS)
    )
    row |= cpu_tier(engine, settings)
    # What no column holds: what names the workload, and what the stage waterfall is made from.
    return row | {
        "data": arm["agents"]["data"],
        "hardware": _hardware(clocks.get("name"), engine_model(settings)),
        "warmup_turns": arm["voice"].get("warmup_turns", 0),
        "stage_means": {s: (c["n"], c["mean"]) for s, c in waterfall.items() if "mean" in c},
        "v2v_samples": samples,
    }


def v2v_samples(turns: Path) -> list[float]:
    """The voice-to-voice latencies of the callers' turns.jsonl, a failed turn's at REPLY_TIMEOUT_MS and the warm-up
    turns left out."""
    lines = [orjson.loads(line) for line in turns.read_text().splitlines() if line.strip()]
    measured = [turn for turn in lines if not turn.get("warmup")]
    return flatshare_stats.v2v_samples(measured, REPLY_TIMEOUT_MS)[0]


def _sum(*counts: int | None) -> int | None:
    """The sum of the counts that were measured; None when none was."""
    measured = [count for count in counts if count is not None]
    return sum(measured) if measured else None


def lifecycle_counts(counters: Mapping[str, int]) -> dict[str, int | float | None]:
    """What the gateway's lifecycle policy did, from its counters: the agents' requests it held back, by what for, and
    the calls' replies it capped for want of free KV. A counter that did not move is not among them, and the first
    records give them the prefix ``lh_``."""
    current = {re.sub(r"^lh_", "flatshare_", name): value for name, value in counters.items()}
    admission = "flatshare_gateway_admission"
    degraded = current.get(f"{admission}_degraded_total", 0)
    realtime = current.get(f'{admission}_admitted_total{{class="realtime"}}', 0)
    return {
        "deferred_headroom": current.get(f'{admission}_deferred_total{{reason="headroom"}}', 0),
        "deferred_critical": current.get(f'{admission}_deferred_total{{reason="critical"}}', 0),
        "degraded_replies": degraded,
        "realtime_replies": realtime,
        "degraded_share": round(degraded / realtime, 3) if realtime else None,
    }


def cpu_tier(engine: Row, settings: Row | None) -> dict[str, int | float | None]:
    """Where the prompts' tokens came from the first time each request was scheduled, and what the CPU tier loaded and
    stored, which it counts in bytes, in tokens."""
    sources = engine.get("prompt_tokens_by_source")
    per_token = kv_token_bytes(settings)

    def tokens(key: str) -> int | None:
        count = engine.get(key)
        return None if count is None or per_token is None else round(count / per_token)

    return {
        column: None if sources is None else sources.get(source)
        for source, column in FIRST_SCHEDULE.items()
    } | {
        "cpu_tier_loaded_tokens": tokens("kv_offload_load_bytes"),
        "cpu_tier_stored_tokens": tokens("kv_offload_store_bytes"),
        "kv_bytes_per_token": None if per_token is None else round(per_token, 1),
    }


def kv_token_bytes(engine: Row | None) -> float | None:
    """The bytes of KV cache that a token takes: vLLM's pool in bytes over its tokens. None for SGLang."""
    cache = (engine or {}).get("cache_config") or {}
    try:
        return cache["kv_cache_memory_bytes"] / (cache["num_gpu_blocks"] * cache["block_size"])
    except (KeyError, TypeError, ZeroDivisionError):
        return None


def engine_model(engine: Row | None) -> str | None:
    """The model of a record's engine, vLLM's or SGLang's."""
    if not engine:
        return None
    if "model_config" in engine:
        return (engine["model_config"] or {}).get("model")
    return engine.get("model_path")


# The workloads and their configurations


def _hardware(gpu: str | None, model: str | None) -> str:
    """The GPU and the model where they are not the usual ones, for the workload's name."""
    unusual = ((gpu, USUAL_GPU), (model, USUAL_MODEL))
    return ", ".join(name for name, usual in unusual if name and name != usual)


def _workload(row: Row, name_warmup: bool) -> str:
    callers, turns = row["callers"], row["warmup_turns"]
    parts = [
        row["data"],
        f"{callers} caller{'' if callers == 1 else 's'}" if callers else "no calls",
    ]
    if row["hardware"]:
        parts.append(row["hardware"])
    if name_warmup and turns:
        parts.append(f"{turns} warm-up turn{'' if turns == 1 else 's'}")
    return ", ".join(parts)


def arm_order(arm: str) -> tuple[int, str]:
    """Arms by their number, then their letter or suffix: 2 before 10, 7a before 7b."""
    number = re.match(r"\d+", arm)
    return (int(number[0]) if number else 1000, arm)


def configuration(row: Row) -> tuple[str, str, str]:
    """What makes two runs repeats of one another."""
    return row["workload"], row["arm"], row["point"]


def configurations(rows: Sequence[Row]) -> list[dict[str, Any]]:
    """The configurations of the rows, in the order of their first runs: the runs of each, the median over them of
    each REPEATED column, and their failed turns."""
    runs: dict[tuple[str, str, str], list[Row]] = {}
    for row in rows:
        runs.setdefault(configuration(row), []).append(row)

    def median(measured: list[Row], column: str) -> float | None:
        values = [r[column] for r in measured if r[column] is not None]
        return statistics.median(values) if values else None

    return [
        {"workload": workload, "arm": arm, "point": point, "runs": measured}
        | {"frontier": all(r.get("frontier") for r in measured)}
        | {column: median(measured, column) for column in REPEATED}
        | {"failed_turns": sum(r["voice_errors"] for r in measured)}
        for (workload, arm, point), measured in runs.items()
    ]


def mark_frontier(groups: Sequence[dict[str, Any]]) -> None:
    """Mark the configurations that no other one of their arm and workload beats. One with failed turns is left out:
    its latency is censored, so it neither takes a place nor keeps another out."""

    def beats(a: Row, b: Row) -> bool:
        ax, ay = a["background_tokens_per_s"], a["v2v_p95_ms"]
        bx, by = b["background_tokens_per_s"], b["v2v_p95_ms"]
        return ax >= bx and ay <= by and (ax > bx or ay < by)

    placed = [g for g in groups if g["v2v_p95_ms"] is not None and not g["failed_turns"]]
    for group in placed:
        group["frontier"] = not any(
            beats(other, group)
            for other in placed
            if (other["arm"], other["workload"]) == (group["arm"], group["workload"])
        )


def voice_slo(groups: Iterable[Row], like: Row) -> tuple[float, list[str]] | None:
    """The latency objective of the calls like the run ``like``'s, and the configurations it comes from: the p95 of
    calls without agents, as many, on the same hardware and with as many warm-up turns, plus SLO_MARGIN_MS.
    None without such a configuration."""
    same = ("callers", "hardware", "warmup_turns")
    alone = [
        group
        for group in groups
        if group["runs"][0]["callers"]
        and not group["runs"][0]["sessions"]
        and all(group["runs"][0][key] == like[key] for key in same)
        and group["v2v_p95_ms"] is not None
    ]
    if not alone:
        return None
    p95 = statistics.median(group["v2v_p95_ms"] for group in alone)
    return p95 + SLO_MARGIN_MS, [group["point"] for group in alone]


def stage_waterfall(rows: Sequence[Row]) -> list[dict[str, Any]]:
    """Each configuration's voice turn as stages that add up to its mean latency (STACKED, then ``transport_ms``),
    over its runs that have the worker's turn lines and no failed turn, whose reply no stage covers."""
    cells = []
    for group in configurations(rows):
        runs = [
            r
            for r in group["runs"]
            if r["stage_means"] and r["v2v_samples"] and not r["voice_errors"]
        ]
        stages = {stage: _pooled(runs, stage) for stage in STACKED}
        if not runs or None in stages.values():
            continue
        v2v = summarize(sample for r in runs for sample in r["v2v_samples"])
        cells.append(
            {
                "point": group["point"],
                "label": runs[0]["label"],
                "runs": len(runs),
                "replies": v2v["n"],
                **stages,
                "transport_ms": v2v["mean"] - sum(stages.values()),
                "llm_ttft_ms": _pooled(runs, "llm_ttft_ms"),
                "v2v_mean_ms": v2v["mean"],
                "v2v_p50_ms": v2v["p50"],
                "v2v_p95_ms": v2v["p95"],
            }
        )
    return cells


def _pooled(runs: Iterable[Row], stage: str) -> float | None:
    """A stage's mean over the turns of several runs."""
    counted = [r["stage_means"][stage] for r in runs if stage in r["stage_means"]]
    turns = sum(n for n, _ in counted)
    return sum(n * mean for n, mean in counted) / turns if turns else None
