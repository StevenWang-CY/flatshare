"""What a run's summary.json says of the logs, exports and counters in its directory, all over one window, and that the
names it reads are those the voice worker and the gateway write."""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hosts import REPO

from flatshare_bench.e2 import summary
from flatshare_bench.e2.report import lifecycle_counts
from flatshare_bench.e2.run import BUSY
from flatshare_bench.e2.summary import (
    background,
    engine_counts,
    first_byte,
    gateway_counts,
    kv_samples,
    kv_values,
    logged_requests,
    summarize_point,
    worker,
)
from flatshare_stats import metric_samples

T0 = 1_800_000_000.0  # the calls run from T0 to T0 + 100 s
VOICE_EVENTS = REPO / "python" / "flatshare_voice" / "src" / "flatshare_voice" / "events.py"
GATEWAY_METRICS = REPO / "crates" / "flatshare-gateway" / "metrics.txt"
"""Every metric the gateway exports; its own tests keep the file current."""


# The agents


def agent_request(end: float, *, phase: str = "profiling", **extra: Any) -> dict[str, Any]:
    """A line of AIPerf's profile_export.jsonl, for a request of 1,020 tokens that ended at ``end``."""
    metrics = {
        "time_to_first_token": {"value": extra.pop("ttft", 100.0)},
        "usage_prompt_tokens": {"value": extra.pop("prompt", 1000)},
        "usage_completion_tokens": {"value": 20},
    }
    meta = {"benchmark_phase": phase, "request_end_ns": int(end * 1e9)} | extra.pop("meta", {})
    return {"metadata": meta, "metrics": metrics} | extra


def exported(path: Path, *requests: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in requests))
    return path


def test_the_agents_requests_count_when_they_completed_during_the_calls(tmp_path: Path) -> None:
    path = exported(
        tmp_path / "profile_export.jsonl",
        agent_request(T0 - 1),
        agent_request(T0 + 1, phase="warmup"),
        *(agent_request(T0 + i, ttft=100.0 + i) for i in range(1, 101)),
        agent_request(T0 + 50, error={"code": 503, "message": "queue full"}),
        agent_request(T0 + 60, meta={"was_cancelled": True}),
        agent_request(T0 + 101),
    )
    cell = background(path, T0, T0 + 100)
    assert (cell["requests"], cell["errors"], cell["without_usage"]) == (100, 2, 0)
    assert cell["requests_per_s"] == 1.0
    assert (cell["prompt_tokens_per_s"], cell["completion_tokens_per_s"]) == (1000.0, 20.0)
    assert cell["tokens_per_s"] == 1020.0
    assert cell["ttft_ms"]["n"] == 100 and cell["ttft_ms"]["p50"] == 150.5
    assert cell["itl_ms"] == {"n": 0}  # these requests streamed one token each
    with pytest.raises(ValueError, match="completed no request"):
        background(path, T0 + 200, T0 + 300)
    with pytest.raises(ValueError, match="no per-request records"):
        background(tmp_path / "missing.jsonl", T0, T0 + 100)


def test_the_fixed_window_is_the_calls_first_240_s(tmp_path: Path) -> None:
    # A request a second for 300 s: 2,020 tokens each for the first 100 s, 1,020 after.
    path = exported(
        tmp_path / "profile_export.jsonl",
        *(agent_request(T0 + i, prompt=2000 if i <= 100 else 1000) for i in range(1, 301)),
        agent_request(T0 + 120, error={"code": 500}),
    )
    cell = background(path, T0, T0 + 300)
    assert (cell["requests"], cell["errors"], cell["tokens_per_s"]) == (300, 1, 1353.3)
    window = {"seconds": 240.0, "requests": 240, "requests_per_s": 1.0, "tokens_per_s": 1436.7}
    assert cell["fixed_window"] == window
    # Shorter calls give all of theirs, over their own seconds.
    window = {"seconds": 200.0, "requests": 200, "requests_per_s": 1.0, "tokens_per_s": 1520.0}
    assert background(path, T0, T0 + 200.0004)["fixed_window"] == window


# The gateway


def logged(at: float, slo_class: str | None, first_byte_ms: float | None, **fields: Any) -> str:
    """One of the gateway's request lines, for a request that ended at ``at``."""
    stamp = datetime.fromtimestamp(at, UTC).isoformat(timespec="microseconds")
    line = {
        "timestamp": stamp.replace("+00:00", "Z"),
        "message": "request",
        "class": slo_class,
        "outcome": "completed",
        "first_byte_ms": first_byte_ms,
    }
    return json.dumps({k: v for k, v in (line | fields).items() if v is not None})


# The calls' requests had their first byte at 100, 200, ... 1000 ms.
REQUESTS = "\n".join(
    [
        "flatshare-gateway serving",
        logged(T0 - 1, "realtime", 9999.0),  # before the calls
        *(logged(T0 + n, "realtime", 100.0 * n) for n in range(1, 11)),
        logged(T0 + 50, "realtime", None, outcome="cancelled"),  # left before its first byte
        logged(T0 + 60, "realtime", 5.0, outcome=None),  # never went to the engine
        logged(T0 + 70, "background", 2500.0),
        '{"timestamp": "2027-01-15T08:00:00.000000Z", "message": "lifecycle event"}\n',
    ]
)
GATEWAY_BEFORE = """\
flatshare_gateway_request_outcomes_total{class="background",outcome="completed"} 40
flatshare_gateway_request_outcomes_total{class="background",outcome="shed"} 0
flatshare_gateway_usage_tokens_total{class="background",kind="prompt"} 1000
flatshare_gateway_usage_tokens_total{class="background",kind="completion"} 10
flatshare_gateway_usage_tokens_total{class="background",kind="cached"} 0
flatshare_gateway_usage_tokens_total{class="realtime",kind="prompt"} 5
flatshare_gateway_admission_refused_total{class="background",reason="queue_full"} 1
flatshare_gateway_admission_refused_total{class="background",reason="timeout"} 0
flatshare_gateway_admission_resubmits_total{class="background"} 0
flatshare_gateway_admission_discarded_tokens_total{class="background"} 0
"""
GATEWAY_AFTER = """\
flatshare_gateway_request_outcomes_total{class="background",outcome="completed"} 140
flatshare_gateway_request_outcomes_total{class="background",outcome="shed"} 3
flatshare_gateway_usage_tokens_total{class="background",kind="prompt"} 101000
flatshare_gateway_usage_tokens_total{class="background",kind="completion"} 2010
flatshare_gateway_usage_tokens_total{class="background",kind="cached"} 50000
flatshare_gateway_usage_tokens_total{class="realtime",kind="prompt"} 505
flatshare_gateway_admission_refused_total{class="background",reason="queue_full"} 3
flatshare_gateway_admission_refused_total{class="background",reason="timeout"} 4
flatshare_gateway_admission_resubmits_total{class="background"} 5
flatshare_gateway_admission_discarded_tokens_total{class="background"} 2500
"""


def test_the_first_bytes_are_those_of_the_request_log() -> None:
    lines = logged_requests(REQUESTS)
    assert len(lines) == 14 and lines[0][0] == T0 - 1
    requests = [request for at, request in lines if at >= T0]
    assert first_byte(requests, "realtime") == {
        "n": 10,
        "mean": 550.0,
        "p50": 550.0,
        "p95": 955.0,
        "p99": 991.0,
        "source": "log",
    }
    assert first_byte(requests, "background")["p50"] == 2500.0
    assert first_byte([], "realtime") == {"n": 0, "source": "log"}


def test_the_gateways_counters_count_what_they_grew_by() -> None:
    cell = gateway_counts(GATEWAY_BEFORE, GATEWAY_AFTER, 100.0, [])
    assert (cell["shed"], cell["refused"], cell["resubmitted"]) == (3, 6, 5)
    assert cell["discarded_tokens"] == 2500
    assert cell["background_tokens_per_s"] == 1020.0  # prompt and completion, of the agents alone
    assert len(cell["counters"]) == 10  # every series that moved
    outcomes = "flatshare_gateway_request_outcomes_total"
    assert cell["counters"][f'{outcomes}{{class="background",outcome="shed"}}'] == 3
    restarted = GATEWAY_AFTER.replace('completed"} 140', 'completed"} 2')
    with pytest.raises(ValueError, match="went down during the calls: the gateway restarted"):
        gateway_counts(GATEWAY_BEFORE, restarted, 100.0, [])


def test_a_gateway_without_an_admission_point_has_none_of_its_counts() -> None:
    before, after = (
        "\n".join(x for x in text.splitlines() if "admission" not in x and "shed" not in x)
        for text in (GATEWAY_BEFORE, GATEWAY_AFTER)
    )
    cell = gateway_counts(before, after, 100.0, [])
    assert [cell[k] for k in ("shed", "refused", "resubmitted", "discarded_tokens")] == [None] * 4
    assert cell["background_tokens_per_s"] == 1020.0
    assert gateway_counts("", "", 100.0, [])["background_tokens_per_s"] is None


# The engine


def test_the_engines_counters_count_what_they_grew_by() -> None:
    before = """\
vllm:num_preemptions_total{engine="0"} 2
vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 100
vllm:prompt_tokens_by_source_total{engine="0",source="local_cache_hit"} 1000
vllm:admission_rejections_total{reason="max_num_queued_tokens"} 0
vllm:kv_offload_load_bytes_total{engine="0"} 1.47456e+08
vllm:kv_offload_store_bytes_total{engine="0"} 0
"""
    after = """\
vllm:num_preemptions_total{engine="0"} 5
vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"} 400
vllm:prompt_tokens_by_source_total{engine="0",source="local_cache_hit"} 9000
vllm:admission_rejections_total{reason="max_num_queued_tokens"} 7
vllm:kv_offload_load_bytes_total{engine="0"} 4.42368e+08
vllm:kv_offload_store_bytes_total{engine="0"} 2.9491e+09
"""
    grown = {
        "preemptions": 3,
        "prompt_tokens_by_source": {"local_compute": 300, "local_cache_hit": 8000},
        "refused": {"max_num_queued_tokens": 7},
        "kv_offload_load_bytes": 294_912_000,
        "kv_offload_store_bytes": 2_949_100_000,
    }
    assert engine_counts(before, after) == grown
    sglang = "sglang:num_running_reqs 3\n"  # SGLang exports none of vLLM's counters
    assert engine_counts(sglang, sglang) == dict.fromkeys(grown)
    with pytest.raises(ValueError, match="the engine restarted"):
        engine_counts(after, before)


def test_the_kv_samples_say_how_often_running_requests_left_too_little_for_two_calls(
    tmp_path: Path,
) -> None:
    exposition = (
        'vllm:kv_cache_usage_perc{engine="0"} 0.9\n'
        'vllm:num_requests_running{engine="0"} 3\n'
        'vllm:num_requests_waiting{engine="0"} 1\n'
        'vllm:num_requests_waiting{engine="1"} 2\n'
    )
    assert kv_values(exposition) == (0.9, 3.0, 3.0)
    assert kv_values("vllm:num_requests_running 3\n") is None
    path = tmp_path / "engine-kv.csv"
    rows = [
        (T0 - 1, 1.0, 9, 9),  # before the calls
        *((T0 + i, 0.97, 4, 2) for i in range(1, 4)),  # 68 of 2,274 blocks free: short of 128
        *((T0 + i, 0.5, 2, 0) for i in range(4, 8)),
    ]
    lines = ["time,kv_cache_usage,running,waiting", *(",".join(map(str, row)) for row in rows)]
    path.write_text("\n".join([*lines, f"{T0 + 9},0.4"]) + "\n")  # the last is cut short
    cache = {"block_size": 16, "num_gpu_blocks": 2275}
    assert kv_samples(path, T0, T0 + 100, cache) == {
        "samples": 7,
        "running_share": 0.4286,
        "free_blocks": {"p50": 1137, "min": 68},
        "running": {"p50": 2.0, "max": 4.0},
        "waiting": {"p50": 0.0, "max": 2.0},
    }
    assert kv_samples(path, T0 + 50, T0 + 100, cache) is None  # no sample
    assert kv_samples(path, T0, T0 + 100, {}) is None  # no account of the pool: SGLang
    assert kv_samples(tmp_path / "none.csv", T0, T0 + 100, cache) is None


# The voice worker


def test_the_workers_journal_gives_the_stages_the_playout_and_the_events(tmp_path: Path) -> None:
    turn = {"name": summary.TURNS_LOGGER, "message": "turn"}
    ended = {"name": summary.SESSIONS_LOGGER, "message": "session ended"}
    lines = [
        turn | {"turn": 0, "e2e_ms": 9000.0, "stalls_ms": [400.0], "audio_ms": 900.0},  # warm-up
        turn | {"turn": 1, "e2e_ms": 900.0, "stalls_ms": [], "audio_ms": 2000, "played_ms": 2000},
        turn
        | {"turn": 2, "e2e_ms": 1100.0, "stalls_ms": [30.0, 250.0], "inventory_low_ms": 80.0}
        | {"audio_ms": 3000, "played_ms": 3200},
        turn | {"turn": 3, "e2e_ms": 1000.0, "audio_ms": 500},  # its playout was not timed
        {"name": summary.SESSIONS_LOGGER, "message": "session started"},
        ended | {"events_sent": 4, "events_dropped": 1, "events_failed": 0},
        ended | {"events_sent": 2, "events_dropped": 0, "events_failed": 1},
    ]
    journal = tmp_path / "voice-worker.log"
    journal.write_text("registered worker\n" + "\n".join(map(json.dumps, lines)) + "\n")
    cell = worker(journal, warmup_turns=1)
    assert cell is not None and (cell["sessions"], cell["turns"]) == (2, 3)
    assert cell["waterfall"]["e2e_ms"]["mean"] == 1000.0
    assert cell["waterfall"]["llm_ttft_ms"] == {"n": 0}
    assert cell["events"] == {"sent": 6, "dropped": 1, "failed": 1}
    playout = cell["playout"]
    assert (playout["replies"], playout["stalled"], playout["fell_behind"]) == (2, 1, 1)
    assert (playout["stalls_ms"]["n"], playout["stalls_ms"]["mean"]) == (2, 140.0)
    assert (playout["inventory_low_ms"]["p50"], playout["audio_s"]) == (80.0, 5.0)
    assert playout["played_s"] == 5.2
    journal.write_text(json.dumps(lines[3]) + "\n")
    assert worker(journal)["playout"] is None  # type: ignore[index]
    journal.write_text("registered worker\n")
    assert worker(journal) is None and worker(tmp_path / "none.log") is None


# The whole


def test_a_runs_summary_reads_its_directory(tmp_path: Path) -> None:
    for name in ("bots", "metrics"):
        (tmp_path / name).mkdir()
    bots = {
        "turns": 50,
        "errors": 1,
        "v2v_ms": {"n": 59, "censored": 1, "p50": 1600.0, "p95": 1760.0, "p99": 1890.0},
        "barge_in_to_silence_ms": {"n": 9, "p50": 630.0, "p95": 690.0, "p99": 700.0},
        "barge_ins": 9,
        "caller_max_lateness_ms": 0.0,
    }
    (tmp_path / "bots" / "summary.json").write_text(json.dumps(bots))
    for when, text in (("start", GATEWAY_BEFORE), ("end", GATEWAY_AFTER)):
        (tmp_path / "metrics" / f"gateway-{when}.prom").write_text(text)
        (tmp_path / "metrics" / f"engine-{when}.prom").write_text("")

    def summarized() -> dict[str, Any]:
        return summarize_point(tmp_path, T0, T0 + 321.04, agents=False)

    # The first bytes come from the gateway's request lines alone: a run without them has none, and fails.
    log = tmp_path / "gateway.jsonl"
    with pytest.raises(ValueError, match="the gateway logged no request line for the calls"):
        summarized()
    log.write_text("flatshare-gateway serving\n")
    with pytest.raises(ValueError, match="the gateway logged no request line for the calls"):
        summarized()
    log.write_text(REQUESTS)
    found = summarized()
    assert found["window_s"] == 321.0 and found["background"] is None and found["worker"] is None
    assert found["gateway"]["realtime_first_byte_ms"]["p95"] == 955.0
    assert found["gateway"]["background_tokens_per_s"] == 317.7  # 102,000 tokens over the window
    assert found["voice"] == {k: v for k, v in bots.items() if k != "caller_max_lateness_ms"}
    assert found["engine"]["preemptions"] is None
    # A run whose every turn failed measured nothing.
    (tmp_path / "bots" / "summary.json").write_text(
        json.dumps(bots | {"v2v_ms": {"n": 50, "censored": 50, "p50": 30000.0}})
    )
    with pytest.raises(ValueError, match="measured no voice-to-voice latency"):
        summarized()


# The names it reads


def test_the_summary_reads_the_lines_the_voice_worker_writes() -> None:
    source = VOICE_EVENTS.read_text()
    [stages] = [
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "STAGES" for t in node.targets)
    ]
    assert stages == summary.WATERFALL
    assert f'logging.getLogger("{summary.TURNS_LOGGER}")' in source
    # The sessions' lines come from the module's own logger.
    assert summary.SESSIONS_LOGGER == "flatshare_voice.events"
    assert "logging.getLogger(__name__)" in source and '"session ended"' in source


def test_every_count_of_the_gateway_is_the_sum_of_series_it_exports() -> None:
    # Each series moves by a number of its own, so that a family or a label under another name leaves a count short.
    before = GATEWAY_METRICS.read_text()
    moves: dict[tuple[str, frozenset[tuple[str, str]]], int] = {}
    after = []
    for line in before.splitlines():
        for name, labels, _ in metric_samples(line):
            if name.endswith("_total"):
                moves[name, frozenset(labels.items())] = len(moves) + 1
                line = f"{line.rsplit(' ', 1)[0]} {len(moves)}"
        after.append(line)

    def moved(name: str, labels: Mapping[str, str] | None = None) -> int:
        wanted = (labels or {}).items()
        return sum(n for (series, held), n in moves.items() if series == name and wanted <= held)

    cell = gateway_counts(before, "\n".join(after) + "\n", 1.0, [])
    assert cell["shed"] == moved(summary.OUTCOMES, {"outcome": "shed"}) > 0
    assert cell["refused"] == moved(summary.REFUSED) > 0
    assert cell["resubmitted"] == moved(summary.RESUBMITS) > 0
    assert cell["discarded_tokens"] == moved(summary.DISCARDED) > 0
    usage = [
        moved(summary.USAGE, {"class": "background", "kind": kind})
        for kind in ("prompt", "completion")
    ]
    assert cell["background_tokens_per_s"] == sum(usage) and all(usage)
    counts = lifecycle_counts(cell["counters"])
    admission = "flatshare_gateway_admission"
    deferred = f"{admission}_deferred_total"
    assert counts["deferred_headroom"] == moved(deferred, {"reason": "headroom"}) > 0
    assert counts["deferred_critical"] == moved(deferred, {"reason": "critical"}) > 0
    assert counts["degraded_replies"] == moved(f"{admission}_degraded_total") > 0
    realtime = moved(f"{admission}_admitted_total", {"class": "realtime"})
    assert counts["realtime_replies"] == realtime > 0


def test_a_run_waits_for_the_gateway_by_gauges_it_exports() -> None:
    # One read under another name would be read as idle at once.
    assert set(BUSY) <= {name for name, _, _ in metric_samples(GATEWAY_METRICS.read_text())}
