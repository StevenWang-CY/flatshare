"""What a run measured, from its directory (:func:`summarize_point`), for summary.json.

Every number covers one window, the calls, or a fixed time in a run without calls: the callers' own summary, the
worker's account of each turn from its journal, AIPerf's record of each agent request, the gateway's request lines, and
how much the gateway's and the engine's counters grew. A metric that nobody exports is null, never zero, and a counter
that went down, because its process restarted, voids the run.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import orjson

from flatshare_stats import metric_samples, summarize

OUTCOMES = "flatshare_gateway_request_outcomes_total"
"""Requests that ended, by class and outcome; ``shed`` is one given up for a stricter class."""
REFUSED = "flatshare_gateway_admission_refused_total"
RESUBMITS = "flatshare_gateway_admission_resubmits_total"
DISCARDED = "flatshare_gateway_admission_discarded_tokens_total"
USAGE = "flatshare_gateway_usage_tokens_total"
"""Tokens served, by class and kind."""
CPU_TIER = {
    "kv_offload_load_bytes": "vllm:kv_offload_load_bytes_total",
    "kv_offload_store_bytes": "vllm:kv_offload_store_bytes_total",
}
"""Every load from the CPU tier and store to it, a preempted request's resume among them."""
KV_GAUGES = ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting")
"""What a run samples from the engine during its calls, in the order of metrics/engine-kv.csv."""

TURNS_LOGGER = "flatshare_voice.turns"
SESSIONS_LOGGER = "flatshare_voice.events"
"""The voice worker's loggers: a line for each turn, and one for each session as it ends."""
WATERFALL = (
    "transcript_ms",
    "end_of_turn_ms",
    "llm_ttft_ms",
    "llm_first_sentence_ms",
    "turn_to_first_sentence_ms",
    "tts_first_audio_ms",
    "e2e_ms",
)
"""The times on the worker's turn lines, in the order of a turn."""
GOODPUT_WINDOW_S = 240.0
"""The agents' tokens are also given over the first 240 s of the calls, the same span for every run: calls differ in
length between configurations, and the agents' rate drifts over a run."""
REALTIME_TIER_TOKENS = 2 * 1024
"""Two calls of 1,024 tokens: with less KV free than this, a call may not find room."""

Labels = tuple[tuple[str, str], ...]
"""A series' labels, sorted by name."""


def summarize_point(
    run_dir: Path,
    start: float,
    end: float,
    *,
    agents: bool,
    calls: bool = True,
    warmup_turns: int = 0,
) -> dict[str, Any]:
    """The metrics of the window from ``start`` to ``end``, in seconds since the epoch. A ValueError when the run
    measured nothing to compare. ``agents`` and ``calls`` say what it had, and the ``warmup_turns`` that open each call
    count nowhere."""
    voice = None
    if calls:
        bots = orjson.loads((run_dir / "bots" / "summary.json").read_bytes())
        if bots["v2v_ms"].get("n", 0) <= bots["v2v_ms"].get("censored", 0):
            raise ValueError(
                f"the calls measured no voice-to-voice latency ({bots['errors']} failed)"
            )
        keys = ("turns", "errors", "v2v_ms", "barge_in_to_silence_ms", "barge_ins", "replies")
        voice = {key: bots[key] for key in keys if key in bots}
    log = run_dir / "gateway.jsonl"
    logged = logged_requests(log.read_text(errors="replace")) if log.exists() else []
    if not logged:
        raise ValueError(
            "the gateway logged no request line for the calls (gateway.jsonl): the first bytes come "
            'from them, with its log_format = "json"'
        )
    requests = [request for ended, request in logged if start <= ended <= end]
    metrics = run_dir / "metrics"
    exports = run_dir / "aiperf" / "profile_export.jsonl"
    return {
        "window_s": round(end - start, 1),
        "voice": voice,
        "worker": worker(run_dir / "voice-worker.log", warmup_turns) if calls else None,
        "background": background(exports, start, end) if agents else None,
        "gateway": gateway_counts(*_snapshots(metrics, "gateway"), end - start, requests),
        "engine": engine_counts(*_snapshots(metrics, "engine")),
        "kv": kv_samples(metrics / "engine-kv.csv", start, end, _cache_config(run_dir)),
    }


def _snapshots(metrics: Path, name: str) -> tuple[str, str]:
    """The ``/metrics`` of the gateway or the engine as the window started and ended."""
    start, end = ((metrics / f"{name}-{when}.prom").read_text() for when in ("start", "end"))
    return start, end


# The voice worker's journal


def _json_lines(text: str) -> Iterator[dict[str, Any]]:
    """The JSON objects among the lines of a log."""
    for line in text.splitlines():
        try:
            record = orjson.loads(line)
        except orjson.JSONDecodeError:
            continue
        if isinstance(record, dict):
            yield record


def worker_lines(journal: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The worker's turn lines and the lines of the sessions that ended."""
    turns, sessions = [], []
    for record in _json_lines(journal):
        if record.get("name") == TURNS_LOGGER:
            turns.append(record)
        elif record.get("name") == SESSIONS_LOGGER and record.get("message") == "session ended":
            sessions.append(record)
    return turns, sessions


def worker(journal: Path, warmup_turns: int = 0) -> dict[str, Any] | None:
    """The worker's own account of the calls: each stage of a turn, the replies' playout, and the events its sessions
    sent to the gateway, dropped and failed to deliver (None when it sent none). None without a line of either kind.
    The first ``warmup_turns`` lines of each session are left out."""
    if not journal.exists():
        return None
    turns, sessions = worker_lines(journal.read_text(errors="replace"))
    if not turns and not sessions:
        return None
    turns = [t for t in turns if t.get("turn", warmup_turns) >= warmup_turns]
    counted = [s for s in sessions if "events_sent" in s]
    events = {
        kind: sum(s[f"events_{kind}"] for s in counted) for kind in ("sent", "dropped", "failed")
    }
    return {
        "sessions": len(sessions),
        "turns": len(turns),
        "waterfall": {
            stage: summarize(t[stage] for t in turns if stage in t) for stage in WATERFALL
        },
        "events": events if counted else None,
        "playout": playout(turns),
    }


def playout(turns: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """How the replies played: those that ran out of audio before their end and for how long, and those whose synthesis
    fell behind their playback with the least audio each then had ready. None when no turn line times its playout."""
    measured = [t for t in turns if "stalls_ms" in t]
    if not measured:
        return None
    lows = [t["inventory_low_ms"] for t in measured if "inventory_low_ms" in t]
    return {
        "replies": len(measured),
        "stalled": sum(1 for t in measured if t["stalls_ms"]),
        "stalls_ms": summarize(stall for t in measured for stall in t["stalls_ms"]),
        "fell_behind": len(lows),
        "inventory_low_ms": summarize(lows),
        "audio_s": round(sum(t.get("audio_ms", 0.0) for t in measured) / 1000, 1),
        "played_s": round(sum(t.get("played_ms", 0.0) for t in measured) / 1000, 1),
    }


# The agents, from AIPerf's records


def background(records: Path, start: float, end: float) -> dict[str, Any]:
    """The agent requests that ended in the window: how many completed, their tokens a second, and their latency.
    Failed and cancelled requests count as lost. ``fixed_window`` has the rates over GOODPUT_WINDOW_S."""
    ended = profiling_requests(records, start, end)
    ok = [r for r in ended if not r.get("error") and not r["metadata"].get("was_cancelled")]
    if not ok:
        raise ValueError(f"AIPerf completed no request during the calls ({len(ended)} failed)")
    usage = [r["metrics"] for r in ok if "usage_prompt_tokens" in r["metrics"]]
    prompt = sum(m["usage_prompt_tokens"]["value"] for m in usage)
    completion = sum(m.get("usage_completion_tokens", {}).get("value", 0) for m in usage)
    seconds = end - start

    def latency(metric: str) -> dict[str, float | int]:
        return summarize(r["metrics"][metric]["value"] for r in ok if metric in r["metrics"])

    return {
        "requests": len(ok),
        "errors": len(ended) - len(ok),
        "without_usage": len(ok) - len(usage),
        "requests_per_s": round(len(ok) / seconds, 3),
        "prompt_tokens_per_s": round(prompt / seconds, 1),
        "completion_tokens_per_s": round(completion / seconds, 1),
        "tokens_per_s": round((prompt + completion) / seconds, 1),
        "ttft_ms": latency("time_to_first_token"),
        "itl_ms": latency("inter_token_latency"),
        "fixed_window": fixed_window(ok, start, end),
    }


def profiling_requests(records: Path, start: float, end: float) -> list[dict[str, Any]]:
    """AIPerf's records (profile_export.jsonl) of the replay's requests that ended in the window."""
    if not records.exists():
        raise ValueError(f"AIPerf wrote no per-request records ({records})")
    found = map(orjson.loads, records.read_bytes().splitlines())
    return [
        record
        for record in found
        if record["metadata"].get("benchmark_phase") == "profiling"
        and start <= record["metadata"]["request_end_ns"] / 1e9 <= end
    ]


def fixed_window(
    ok: Iterable[Mapping[str, Any]], start: float, end: float
) -> dict[str, float | int]:
    """The rates of the completed requests that ended in the window's first GOODPUT_WINDOW_S, or in all of it when it
    was shorter (``seconds``)."""
    seconds = min(GOODPUT_WINDOW_S, round(end - start, 3))
    within = [r for r in ok if r["metadata"]["request_end_ns"] / 1e9 <= start + seconds]
    tokens = sum(
        r["metrics"].get(kind, {}).get("value", 0)
        for r in within
        for kind in ("usage_prompt_tokens", "usage_completion_tokens")
    )
    return {
        "seconds": seconds,
        "requests": len(within),
        "requests_per_s": round(len(within) / seconds, 3),
        "tokens_per_s": round(tokens / seconds, 1),
    }


# The gateway's request lines


def logged_requests(journal: str) -> list[tuple[float, dict[str, Any]]]:
    """The gateway's "request" lines, one for each request that ended, each with when it ended."""
    return [request for request in map(_request, journal.splitlines()) if request is not None]


def gateway_request_lines(journal: str) -> list[str]:
    """The same lines as they are in the journal."""
    return [line for line in journal.splitlines() if _request(line) is not None]


def _request(line: str) -> tuple[float, dict[str, Any]] | None:
    try:
        record = orjson.loads(line)
    except orjson.JSONDecodeError:
        return None
    if not isinstance(record, dict) or record.get("message") != "request":
        return None
    try:
        return datetime.fromisoformat(record["timestamp"]).timestamp(), record
    except (KeyError, TypeError, ValueError):
        return None


def first_byte(requests: Iterable[Mapping[str, Any]], slo_class: str) -> dict[str, Any]:
    """A class's time to the first byte at the gateway, over its requests that got one from the engine."""
    cell = summarize(
        r["first_byte_ms"]
        for r in requests
        if r.get("class") == slo_class and "outcome" in r and "first_byte_ms" in r
    )
    kept = {key: cell[key] for key in ("n", "mean", "p50", "p95", "p99") if key in cell}
    return kept | {"source": "log"}


# The counters of the gateway and the engine


def metric_series(exposition: str) -> dict[str, dict[Labels, float]]:
    """Every metric's samples in a ``/metrics`` exposition, by name and labels."""
    by_name: dict[str, dict[Labels, float]] = {}
    for name, labels, value in metric_samples(exposition):
        by_name.setdefault(name, {})[tuple(sorted(labels.items()))] = value
    return by_name


def deltas(
    before: Mapping[str, Mapping[Labels, float]],
    after: Mapping[str, Mapping[Labels, float]],
    name: str,
    source: str,
) -> dict[Labels, float] | None:
    """How much each series of counter ``name`` grew between two expositions; None when ``after`` has no such counter.
    One that went down means that ``source`` restarted, a ValueError."""
    now = after.get(name)
    if not now:
        return None
    then = before.get(name, {})
    grown = {labels: value - then.get(labels, 0.0) for labels, value in now.items()}
    if any(value < 0 for value in grown.values()):
        raise ValueError(f"{name} went down during the calls: the {source} restarted")
    return grown


def gateway_counts(
    before: str, after: str, seconds: float, requests: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The gateway's first bytes, from ``requests``, the lines of its log, and what its counters say it did in the
    window of ``seconds``: requests given up, refused and sent again, and the agents' tokens it served. Every counter
    that moved is under ``counters``."""
    then, now = metric_series(before), metric_series(after)
    counters = {
        name: deltas(then, now, name, "gateway") or {}
        for name in sorted(now)
        if name.startswith("flatshare_gateway_") and name.endswith("_total")
    }

    def total(name: str, **match: str) -> int | None:
        if name not in counters:
            return None
        return round(sum(v for k, v in counters[name].items() if dict(k).items() >= match.items()))

    # A gateway without an admission point exports none of its counters, and its shed count, from a family that every
    # gateway has, would read zero.
    admission = REFUSED in counters
    prompt = total(USAGE, **{"class": "background", "kind": "prompt"})
    completion = total(USAGE, **{"class": "background", "kind": "completion"})
    served = None if prompt is None or completion is None else prompt + completion
    return {
        "realtime_first_byte_ms": first_byte(requests, "realtime"),
        "background_first_byte_ms": first_byte(requests, "background"),
        "shed": total(OUTCOMES, outcome="shed") if admission else None,
        "refused": total(REFUSED),
        "resubmitted": total(RESUBMITS),
        "discarded_tokens": total(DISCARDED),
        "background_tokens_per_s": None if served is None else round(served / seconds, 1),
        "counters": {
            _series(name, labels): round(value)
            for name, series in counters.items()
            for labels, value in series.items()
            if value
        },
    }


def _series(name: str, labels: Labels) -> str:
    return name + ("{" + ",".join(f'{k}="{v}"' for k, v in labels) + "}" if labels else "")


def engine_counts(before: str, after: str) -> dict[str, Any]:
    """vLLM's preemptions, prompt tokens by source, refused requests, and the bytes its CPU tier loaded and stored.
    vLLM counts a prompt's tokens by source only the first time the request is scheduled, so the resume of a preempted
    request is in none of them."""
    then, now = metric_series(before), metric_series(after)

    def by(label: str, name: str) -> dict[str, int] | None:
        series = deltas(then, now, name, "engine")
        if series is None:
            return None
        totals: dict[str, int] = {}
        for labels, value in series.items():
            key = dict(labels).get(label, "")
            totals[key] = totals.get(key, 0) + round(value)
        return totals

    def total(name: str) -> int | None:
        series = deltas(then, now, name, "engine")
        return None if series is None else round(sum(series.values()))

    return {
        "preemptions": total("vllm:num_preemptions_total"),
        "prompt_tokens_by_source": by("source", "vllm:prompt_tokens_by_source_total"),
        "refused": by("reason", "vllm:admission_rejections_total"),
        **{key: total(name) for key, name in CPU_TIER.items()},
    }


# The engine's KV cache


def kv_values(exposition: str) -> tuple[float, float, float] | None:
    """The engine's KV cache use (0 to 1) and its running and waiting requests, from its ``/metrics``; None when it
    lacks one (SGLang)."""
    found: dict[str, list[float]] = {name: [] for name in KV_GAUGES}
    for name, _, value in metric_samples(exposition, KV_GAUGES):
        found[name].append(value)
    if not all(found.values()):
        return None
    usage, running, waiting = (found[name] for name in KV_GAUGES)
    return statistics.fmean(usage), sum(running), sum(waiting)


def _cache_config(run_dir: Path) -> Mapping[str, Any]:
    """vLLM's account of its KV pool in engine.json; empty for SGLang."""
    path = run_dir / "engine.json"
    engine = orjson.loads(path.read_bytes()) if path.exists() else {}
    return engine.get("cache_config") or {}


def kv_samples(
    path: Path, start: float, end: float, cache: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The samples of engine-kv.csv in the window, for the pool that ``cache`` describes: the free blocks, the running
    and waiting requests, and ``running_share``, the share of samples in which running requests left less than
    REALTIME_TIER_TOKENS free. vLLM counts a block that only a finished request used as free. None without samples."""
    blocks, block_size = cache.get("num_gpu_blocks"), cache.get("block_size")
    if not path.exists() or not blocks or not block_size:
        return None
    pool = blocks - 1  # vLLM's usage leaves out its null block
    rows = []
    for line in path.read_text(errors="replace").splitlines()[1:]:
        try:
            at, usage, running, waiting = (float(field) for field in line.split(","))
        except ValueError:
            continue  # a line cut short when the sampling stopped
        if start <= at <= end:
            rows.append(((1 - usage) * pool, running, waiting))
    if not rows:
        return None
    free, running, waiting = (sorted(column) for column in zip(*rows, strict=True))
    short = REALTIME_TIER_TOKENS / block_size
    return {
        "samples": len(rows),
        "running_share": round(sum(f < short for f in free) / len(rows), 4),
        "free_blocks": {"p50": round(statistics.median(free)), "min": round(free[0])},
        "running": {"p50": statistics.median(running), "max": running[-1]},
        "waiting": {"p50": statistics.median(waiting), "max": waiting[-1]},
    }


def render(summary: Mapping[str, Any]) -> str:
    """A run's headline numbers in one line."""
    voice = summary["voice"]
    if voice is None:
        line = f"{summary['name']}: no calls, the agents alone for {summary['window_s']:g} s"
    else:
        v2v = "/".join(str(voice["v2v_ms"].get(p)) for p in ("p50", "p95", "p99"))
        line = f"{summary['name']}: V2V p50/p95/p99 {v2v} ms"
        line += f", {voice['errors']} of {voice['turns']} turns failed"
    if background := summary["background"]:
        ttft = "/".join(str(background["ttft_ms"].get(p)) for p in ("p50", "p99"))
        line += f"; background {background['requests_per_s']} requests/s"
        line += f", {background['tokens_per_s']:,.0f} tokens/s, agent TTFT p50/p99 {ttft} ms"
    return line
