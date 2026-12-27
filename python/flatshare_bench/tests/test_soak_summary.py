"""A soak's summary, on two synthetic hours whose numbers are known, and the compact record that gives it back."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

from flatshare_bench.cli import main
from flatshare_bench.soak.data import (
    load,
    read_series_csv,
    read_turns_csv,
    write_series_csv,
    write_turns_csv,
)
from flatshare_bench.soak.record import cleaner, export, logins
from flatshare_bench.soak.scrape import parse_key, series_key
from flatshare_bench.soak.summary import Counts, increase, paused, render_hour, summarize

START = 1_800_000_000.0
"""When the synthetic soak's window starts."""


def minute(n: int) -> float:
    return START + 60 * n


def jsonl(path: Path, entries: Iterable[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))


def gateway_at(n: int) -> dict[str, float]:
    """The gateway's series at minute ``n``: each counter grows by its step a minute, and starts again from zero as
    the gateway restarts in minute 90."""
    grown = n - 89 if n >= 90 else n
    agents = 'tenant="agents",route="/v1/chat/completions",class="background"'
    steps = {
        f"requests_offered_total{{{agents}}}": 60,
        f'requests_admitted_total{{{agents},admission="none"}}': 58,
        f'requests_terminal_total{{{agents},outcome="completed"}}': 55,
        f'requests_terminal_total{{{agents},outcome="cancelled"}}': 1,
        f'requests_terminal_total{{{agents},outcome="timeout_total"}}': 2,
        'usage_tokens_total{class="background",kind="prompt"}': 60_000,
        'usage_tokens_total{class="background",kind="completion"}': 600,
        'sli_valid_total{class="realtime"}': 10,
        'sli_good_total{class="realtime"}': 9,
        'upstream_errors_total{kind="timeout"}': 2,
    }
    counters = {
        series_key(*parse_key(f"flatshare_gateway_{key}")): float(step * grown)
        for key, step in steps.items()
    }
    return counters | {
        'flatshare_gateway_engine_state{state="serving"}': 1.0,
        'flatshare_gateway_engine_state{state="warming"}': 0.0,
        'flatshare_gateway_in_flight{class="background"}': 10.0 if n % 2 else 20.0,
    }


def engine_at(n: int) -> dict[str, float]:
    return {
        'vllm:num_preemptions_total{engine="0"}': 2.0 * n,
        'vllm:kv_cache_usage_perc{engine="0"}': 0.7 if n % 2 else 0.5,
        'vllm:num_requests_running{engine="0"}': 6.0,
        'vllm:num_requests_waiting{engine="0"}': 1.0 if n % 2 else 3.0,
        'vllm:prompt_tokens_total{engine="0"}': 60_000.0 * n,
        'vllm:generation_tokens_total{engine="0"}': 600.0 * n,
        'vllm:prefix_cache_queries_total{engine="0"}': 60.0 * n,
        'vllm:prefix_cache_hits_total{engine="0"}': 30.0 * n,
    }


def turn(caller: int, number: int, at: float, v2v: float | None, **extra: Any) -> dict[str, Any]:
    """A callers' line of a turn: answered after ``v2v`` ms, or failed (``error``) without it."""
    row: dict[str, Any] = {"run": 0, "caller": caller, "turn": number, "clip": f"turn-{number:02d}"}
    row |= {"barge_in": False, "at": at}
    if v2v is not None:
        row |= {"v2v_ms": v2v, "end_by": "state", "reply_audio_ms": 2000.0, "reply_pauses_ms": []}
    return row | extra


def synthetic_soak(directory: Path, **options: Any) -> Path:
    """The directory of a soak of two hours, scraped once a minute. The gateway restarts in minute 90, and the scrape
    of the engine fails in minute 100."""
    calls = directory / "calls" / "run-000"
    calls.mkdir(parents=True)
    record = {
        "kind": "soak",
        "status": "complete",
        "ended_by": "hours",
        "started": START - 120,
        "finished": START + 7300,
        "window": {"start": START, "end": START + 7200, "hours": 2.0},
        "options": {"slo_reference_ms": 1784.0, "turns": 3} | options,
        "serving": {
            "nodes": ["phastform"],
            "worker": {"FLATSHARE_SERVING_PROFILE": "/home/alice/flatshare/src/serving.json"},
        },
        "pauses": [],
    }
    (directory / "soak.json").write_text(json.dumps(record))
    accepted, refused = {"outcome": "accepted", "ended": "completed"}, {"outcome": "refused"}
    attempts = [
        {"due": minute(1)} | accepted,
        {"due": minute(5), "reason": "capacity"} | refused,
        {"due": minute(9)} | accepted,
        {"due": minute(20), "outcome": "failed", "reason": "connect", "detail": "/home/alice/x"},
        {"due": minute(30), "reason": "engine"} | refused,
        {"due": minute(40), "outcome": "skipped", "reason": "max_open"},
        {"due": minute(65)} | accepted | {"ended": "dropped", "reason": "agent_left"},
        {"due": minute(70), "reason": "capacity"} | refused,
        {"due": minute(119)} | accepted,
    ]
    jsonl(calls / "attempts.jsonl", ({"run": 0, "call": n} | a for n, a in enumerate(attempts)))
    heard = {"samples": 48_000, "concealed": 960, "silent_concealed": 480}
    turns = [
        turn(0, 0, minute(2), 9000.0, warmup=True),
        turn(0, 1, minute(2) + 10, 1800.0),
        turn(0, 2, minute(2) + 20, 2100.0, barge_in=True, v2v_after_barge_in_ms=1900.0),
        turn(0, 3, minute(2) + 30, 2200.0),
        turn(2, 1, minute(10), 1700.0),
        turn(2, 2, minute(10) + 10, None, error="the agent did not start speaking"),
        turn(2, 3, minute(10) + 20, 2500.0, reply_pauses_ms=[320.0, 650.0], received=heard),
        turn(6, 1, minute(66), 2000.0),
        # The last call goes on after the window's end: its turns belong to the last hour.
        turn(8, 1, minute(120) + 20, 1600.0, reply_pauses_ms=[300.0, 400.0]),
    ]
    jsonl(calls / "turns.jsonl", turns)
    worker = {"max_calls": 2.0, "admitting": 1.0}
    scrapes = [
        {"at": minute(n), "scrape": n}
        | ({"label": "window"} if n == 0 else {})
        | {"gateway": gateway_at(n), "engines": {"phastform": engine_at(n)}, "errors": {}}
        | {"worker": worker | {"active_calls": float(n % 3), "refused": n // 30}}
        for n in range(121)
    ]
    scrapes[100] |= {"engines": {"phastform": None}, "errors": {"engine/phastform": "HTTP 502"}}
    jsonl(directory / "series.jsonl", scrapes)
    events = [
        {"at": minute(90), "event": "counter_reset", "source": "gateway", "series": 10},
        {"at": minute(100), "event": "scrape_failed", "source": "engine/phastform"},
        {"at": minute(101), "event": "scrape_answered", "source": "engine/phastform"},
    ]
    jsonl(directory / "events.jsonl", events)
    unit = "flatshare-gateway.service"
    said = [
        f"{unit}: Main process exited, code=killed, status=9/KILL",
        f"{unit}: Failed with result 'signal'.",
        f"{unit}: Scheduled restart job, restart counter is at 1.",
        f"Started {unit} - Flatshare gateway.",
        f"{unit}: a unit of alice's",
    ]
    units = [{"at": minute(89) + 30 + n, "unit": unit, "message": m} for n, m in enumerate(said)]
    units[0]["own_lines"] = ["thread 'main' panicked at /home/alice/src/main.rs"]
    jsonl(directory / "units.jsonl", units)
    checks = [{"node": "phastform", "verdict": "clear", "at": minute(n) + 1} for n in range(120)]
    jsonl(directory / "guard.jsonl", checks)
    return directory


# The summary


def test_each_hour_has_its_calls_and_its_replies(tmp_path: Path) -> None:
    summary = summarize(load(synthetic_soak(tmp_path / "soak")))
    assert (summary["status"], summary["ended_by"]) == ("complete", "hours")
    assert summary["window"]["hours"] == 2.0 and len(summary["hours"]) == 2
    slo = {"reference_p95_ms": 1784.0, "margin_ms": 250.0, "threshold_ms": 2034.0}
    assert summary["slo"] == slo
    first, second = summary["hours"]
    # Calls by when they were due. A skipped one was never made.
    assert first["calls"] == {
        "attempted": 5,
        "accepted": 2,
        "refused": 2,
        "refused_by": {"capacity": 1, "engine": 1},
        "failed": 1,
        "failed_by": {"connect": 1},
        "skipped": 1,
        "abandoned": 0,
        "ended": {"completed": 2, "dropped": 0, "cut": 0},
        "refused_share": 0.4,
    }
    assert (second["calls"]["attempted"], second["calls"]["ended"]["dropped"]) == (3, 1)
    # The replies to each turn and to its interruption, without the warm-up turn's: 1,700, 1,800, 1,900, 2,100,
    # 2,200, 2,500, and 30,000 for the turn that failed.
    turns = first["turns"]
    assert (turns["measured"], turns["failed"], turns["warmup"]) == (6, 1, 1)
    late = {"over_slo": 4, "over_slo_share": round(4 / 7, 4)}
    replies = {"n": 7, "censored": 1, "p50": 2100.0, "p95": 21750.0, "p99": 28350.0} | late
    assert turns["replies"] == replies
    heard = turns["heard"]
    assert (heard["n"], heard["with_a_pause_over_500_ms"]) == (5, 1)
    assert heard["pause_over_500_ms_share"] == 0.2
    assert heard["concealed_share"] == round(480 / 48_000, 5)
    late = {"over_slo": 0, "over_slo_share": 0.0}
    replies = {"n": 2, "p50": 1800.0, "p95": 1980.0, "p99": 1996.0} | late
    assert second["turns"]["replies"] == replies
    overall = summary["overall"]
    assert overall["calls"]["attempted"] == 8 and overall["turns"]["replies"]["n"] == 9
    assert "replies p95 21,750 ms, 57.1% over the SLO" in render_hour(first)


def test_each_hour_has_what_the_service_counted_and_what_happened_to_it(tmp_path: Path) -> None:
    summary = summarize(load(synthetic_soak(tmp_path / "soak")))
    first, second = summary["hours"]
    for hour in (first, second):
        gateway = hour["gateway"]
        # Sixty times a minute's counts, the restart in minute 90 included.
        assert gateway["span_s"] == 3600.0
        assert gateway["realtime_sli"] == {"valid": 600, "good": 540, "good_share": 0.9}
        assert gateway["background"] == {
            "offered": 3600,
            "admitted": 3480,
            "ended": 3480,
            "completed": 3300,
            "cancelled": 60,
            "failed": 120,
            "outcomes": {"cancelled": 60, "completed": 3300, "timeout_total": 120},
            "prompt_tokens_per_s": 1000.0,
            "completion_tokens_per_s": 10.0,
            "tokens_per_s": 1010.0,
        }
        assert gateway["upstream_errors"] == {"timeout": 120}
        assert gateway["engine_state"] == {"phastform": {"serving": 60}}
        assert gateway["in_flight"]["background"] == {"n": 60, "mean": 15.0, "max": 20.0}
        engine = hour["engines"]["phastform"]
        assert (engine["preemptions"], engine["prefix_cache_hit_share"]) == (120, 0.5)
        assert (engine["prompt_tokens_per_s"], engine["generation_tokens_per_s"]) == (1000.0, 10.0)
    assert first["engines"]["phastform"]["kv_cache_usage"] == {"n": 60, "mean": 0.6, "max": 0.7}
    # The scrape after the one that failed counts both minutes, and the hour has one gauge fewer.
    assert second["engines"]["phastform"]["scrapes"] == 59
    assert second["scrapes"] == {"n": 60, "failed": {"engine/phastform": 1}}
    happened = {"exited": 1, "failed": 1, "restart_scheduled": 1, "started": 1}
    assert second["restarts"]["units"] == {"flatshare-gateway.service": happened}
    assert second["restarts"]["counter_resets"] == {"gateway": 1}
    assert second["restarts"]["scrapes_failed"] == {"engine/phastform": 1}
    assert first["restarts"]["units"] == {} and first["guard"]["checks"] == {"clear": 60}
    assert first["worker"] == {"active_calls": {"n": 60, "mean": 1.0, "max": 2.0}, "refused": 2}
    overall = summary["overall"]["gateway"]
    assert overall["realtime_sli"] == {"valid": 1200, "good": 1080, "good_share": 0.9}
    assert overall["background"]["tokens_per_s"] == 1010.0


def test_the_nodes_behind_one_gateway_are_told_apart(tmp_path: Path) -> None:
    def gateway(n: int) -> dict[str, float]:
        """Gray is down in minutes 2 to 4, and phastform covers for it in the last two of them."""
        down = 2 <= n <= 4
        series = {
            'node_covering{node="phastform"}': 3 <= n <= 4,
            'node_retries_total{node="phastform"}': n >= 3,
            'placements_total{class="realtime",node="phastform",reason="moved"}': 2 * (n >= 3),
            'placements_refused_total{class="realtime",reason="no_call_slot"}': n // 3,
        }
        for node, lost in (("phastform", False), ("gray", down)):
            series |= {
                f'engine_state{{node="{node}",state="serving"}}': not lost,
                f'engine_state{{node="{node}",state="degraded"}}': lost,
                f'node_healthy{{node="{node}"}}': not lost,
                f'placements_total{{class="realtime",node="{node}",reason="new"}}': n,
            }
        return {f"flatshare_gateway_{key}": float(value) for key, value in series.items()}

    record = {
        "window": {"start": START, "end": START + 360},
        "serving": {"nodes": ["phastform", "gray"]},
    }
    (tmp_path / "soak.json").write_text(json.dumps(record))
    scrapes = [
        {"at": minute(n), "gateway": gateway(n), "worker": None, "errors": {}}
        | {"engines": {node: engine_at(n) for node in ("phastform", "gray")}}
        for n in range(7)
    ]
    jsonl(tmp_path / "series.jsonl", scrapes)
    overall = summarize(load(tmp_path))["overall"]
    found = overall["gateway"]
    serving, degraded = {"serving": 6}, {"degraded": 3, "serving": 3}
    assert found["engine_state"] == {"phastform": serving, "gray": degraded}
    assert found["nodes"] == {
        "phastform": {
            "healthy_scrapes": 6,
            "covering_scrapes": 2,
            "placements": {"moved": 2, "new": 6},
            "retries": 1,
        },
        "gray": {
            "healthy_scrapes": 3,
            "covering_scrapes": 0,
            "placements": {"new": 6},
            "retries": 0,
        },
    }
    assert found["placements_refused"] == {"no_call_slot": 2}
    assert {node: e["preemptions"] for node, e in overall["engines"].items()} == {
        "phastform": 12,
        "gray": 12,
    }


def test_a_restarted_counter_starts_from_zero_and_a_step_counts_where_it_ends() -> None:
    before, after = {"a_total": 10.0, "g": 5.0}, {"a_total": 12.0, "g": 1.0, "new_total": 3.0}
    assert increase(before, after) == {"a_total": 2.0, "new_total": 3.0}
    assert increase({"a_total": 10.0}, {"a_total": 4.0}) == {"a_total": 4.0}
    counts = Counts(
        {"at": at, "gateway": {"a_total": value}, "engines": {}, "worker": None}
        for at, value in ((0.0, 0.0), (60.0, 5.0), (120.0, 9.0), (150.0, 2.0))
    )
    assert counts.grown("gateway", 0.0, 60.0) == ({"a_total": 5.0}, 60.0)
    assert counts.grown("gateway", 60.0, math.inf) == ({"a_total": 6.0}, 90.0)


def test_a_pause_counts_for_its_time_in_the_period() -> None:
    ended, open_ = {"start": 50.0, "end": 130.0}, {"start": 200.0, "end": None}
    assert paused([ended, open_], 0.0, 100.0, 1000.0) == 50.0
    assert paused([ended, open_], 0.0, math.inf, 260.0) == 140.0


# The commands and the record


def test_the_report_is_against_the_objective_given_or_the_soaks_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    soak = synthetic_soak(tmp_path / "soak", slo_margin_ms=400.0)

    def reported(*options: str) -> str:
        assert main(["soak", "report", str(soak), *options]) == 0
        return capsys.readouterr().out

    own = "the SLO 2,184 ms (voice alone's p95 1,784 ms + 400 ms)"
    assert own in reported() and "| 0 | 5 | 2 | 2 | 1 | 6 | 1 | 21,750 | 42.9% |" in reported()
    assert "the SLO 2,350 ms (voice alone's p95 1,950 ms + 400 ms)" in reported(
        "--slo-reference", "1950"
    )
    assert "the SLO 1,884 ms" in reported("--slo-margin", "100")
    assert not (soak / "summary.md").exists()
    written = reported("--write")
    assert (soak / "summary.md").read_text() == written
    assert main(["soak", "export", str(soak), "--out", str(tmp_path / "record")]) == 0
    assert (tmp_path / "record" / "summary.md").read_text() == written
    unmeasured = synthetic_soak(tmp_path / "other", slo_reference_ms=None)
    summary = summarize(load(unmeasured))
    assert summary["slo"] is None and "over_slo" not in summary["overall"]["turns"]["replies"]


def test_a_record_gives_the_same_summary_and_names_no_home(tmp_path: Path) -> None:
    soak = synthetic_soak(tmp_path / "soak")
    record = export(soak, tmp_path / "record")
    assert {p.name for p in record.iterdir()} == {
        *("soak.json", "summary.json", "summary.md", "attempts.jsonl", "events.jsonl"),
        *("turns.csv", "series.csv", "units.jsonl", "guard.csv"),
    }
    raw, compact = load(soak), load(record)
    assert compact.turns == raw.turns and compact.scrapes == raw.scrapes
    assert json.loads((record / "summary.json").read_text()) == summarize(raw)
    assert summarize(compact) == summarize(raw)
    for path in record.iterdir():
        text = path.read_text()
        assert "/home/" not in text and "alice" not in text, path.name
    # The login that the paths gave away goes wherever else it appears.
    assert "a unit of USER's" in (record / "units.jsonl").read_text()
    assert "~/flatshare/src/serving.json" in (record / "soak.json").read_text()


def test_a_login_that_a_home_path_names_is_replaced_where_it_is_a_word() -> None:
    names = logins([{"profile": "/home/alice/serving.json"}, ["/Users/bob/x", "/root/y"]])
    assert names == {"alice", "bob"}
    said = "alice's unit, alice@gray, bob. Not malice, alice-ci or /home/carol/z"
    clean = "USER's unit, USER@gray, USER. Not malice, alice-ci or ~/z"
    assert cleaner(names)(said) == clean
    assert cleaner(())(said) == said.replace("/home/carol", "~")


def test_the_records_tables_give_their_rows_back() -> None:
    row = {"run": 1, "caller": 7}
    turns = [
        row | {"turn": 0, "at": 1.25, "warmup": True, "v2v_ms": 9000.0},
        row
        | {"turn": 1, "at": 2.5, "v2v_ms": 1712.3, "barge_in": True, "interrupted_speech": False}
        | {"v2v_after_barge_in_ms": 1500.0, "reply_pauses_ms": []}
        | {"interrupted_reply_pauses_ms": [412.5], "end_by": "state", "clip": "turn-03"}
        | {"received": {"samples": 9, "concealed": 1, "silent_concealed": 0}}
        | {"barge_in_clip": "barge_in-41", "new_key": {"x": [1, 2]}},
        row | {"turn": 2, "at": 3.0, "error": 'it did not "start", speaking', "end_by": None},
    ]
    assert read_turns_csv(write_turns_csv(turns)) == turns
    scrapes = [
        {"at": 10.0, "scrape": 0, "label": "window", "errors": {}, "worker": {"active_calls": 1.0}}
        | {"gateway": {"a_total": 1.0, 'b{x="1,2"}': 0.25}}
        | {"engines": {"phastform": {"vllm:x_total": 3.0}}},
        {"at": 70.5, "scrape": 1, "gateway": None, "worker": None}
        | {"engines": {"phastform": {"vllm:x_total": 4e12 + 0.5}}}
        | {"errors": {"gateway": "ConnectError: refused"}},
    ]
    assert read_series_csv(write_series_csv(scrapes)) == scrapes
