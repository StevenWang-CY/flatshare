"""The comparison of runs (frontier.csv and frontier.md) and the compact records it is made from: how runs are grouped,
placed and written, what a record keeps, and that every committed record and report is what this code makes of it."""

from __future__ import annotations

import csv
import json
import re
import tomllib
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hosts import REPO

from flatshare_bench.cli import main
from flatshare_bench.e2.arm import Agents, Voice, flag_values
from flatshare_bench.e2.engine import SCHEDULER, variant_flags
from flatshare_bench.e2.frontier import write_report
from flatshare_bench.e2.host import SECRETS
from flatshare_bench.e2.record import (
    COPIED,
    SGLANG_ENGINE,
    engine_settings,
    export_point,
    gpu,
)
from flatshare_bench.e2.report import (
    ABLATIONS,
    ADMISSION_COLUMNS,
    COLUMNS,
    CPU_TIER_COLUMNS,
    GPU_COLUMNS,
    STACKED,
    USUAL_GPU,
    USUAL_MODEL,
    USUAL_WORKLOAD,
    WORKER_COLUMNS,
    configurations,
    load_points,
    mark_frontier,
    stage_waterfall,
    v2v_samples,
    voice_slo,
)
from flatshare_bench.e2.summary import WATERFALL
from flatshare_stats import percentiles

T0 = 1_800_000_000.0  # the runs' calls are from T0 to T0 + 100 s
A100 = "NVIDIA A100-SXM4-40GB"


# Runs, as flatshare-bench e2 run leaves them


def point(
    root: Path,
    name: str,
    arm: str,
    tokens_per_s: float | None,
    p95: float,
    status: str = "complete",
    *,
    callers: int = 2,
    data: str = "weka-x32",
    warmup_turns: int | None = None,
    node: str | None = None,
) -> Path:
    """A run with ``tokens_per_s`` of agents (None without them) and calls at a voice-to-voice p95 of ``p95`` (none
    without ``callers``). As in the first records, it names no warm-up turns and no node unless it is given them."""
    run_dir = root / name
    run_dir.mkdir(parents=True)
    voice = {"callers": callers, "preemptive_generation": True}
    if warmup_turns is not None:
        voice["warmup_turns"] = warmup_turns
    settings = {
        "arm": arm,
        "label": f"{name} label",
        "router": None,
        "voice": voice,
        "agents": {"sessions": 0 if tokens_per_s is None else 16, "data": data},
        "engine": {"variant": "frozen", "flags": ["--max-num-seqs", "12"]},
    }
    run = {"kind": "e2-point", "name": name, "status": status, "arm": settings}
    run |= {"window": {"start": T0, "end": T0 + 100}} | ({"node": node} if node else {})
    (run_dir / "run.json").write_text(json.dumps(run))
    if status != "complete":
        return run_dir
    background = {"tokens_per_s": tokens_per_s, "ttft_ms": {"p50": 140.0, "p99": 8000.0}}
    summary: dict[str, Any] = {
        "voice": {"turns": 50, "errors": 0, "barge_in_to_silence_ms": {"n": 9, "p95": 650.0}},
        "background": None,
        "gateway": {
            "realtime_first_byte_ms": {"n": 60, "p95": 120.0, "source": "log"},
            "shed": None,
            "refused": 2,
            "resubmitted": None,
            "background_tokens_per_s": tokens_per_s,
        },
        "engine": {"preemptions": 4, "refused": {"max_num_queued_tokens": 1}},
    }
    if tokens_per_s is not None:
        summary["background"] = background | {"requests_per_s": tokens_per_s / 1000}
    if callers:
        # Of 101 samples, the percentiles are the 51st, the 96th and the 100th.
        turns(run_dir, answered(*[1600.0] * 51, *[p95] * 45, *[p95 + 500] * 5))
    else:
        summary["voice"] = None
        summary["gateway"]["realtime_first_byte_ms"] = {"n": 0, "source": "log"}
    (run_dir / "summary.json").write_text(json.dumps(summary))
    return run_dir


def answered(*v2v_ms: float) -> list[dict[str, Any]]:
    """The callers' lines of turns that the agent answered."""
    return [
        {"caller": 0, "turn": n, "v2v_ms": ms, "barge_in": False} for n, ms in enumerate(v2v_ms)
    ]


def turns(run_dir: Path, lines: Iterable[dict[str, Any]]) -> None:
    (run_dir / "bots").mkdir(exist_ok=True)
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (run_dir / "bots" / "turns.jsonl").write_text(text)


def change(
    run_dir: Path, edit: Callable[[dict[str, Any]], Any], file: str = "summary.json"
) -> None:
    found = json.loads((run_dir / file).read_text())
    edit(found)
    (run_dir / file).write_text(json.dumps(found))


def staged(run_dir: Path, count: int, *means: float) -> None:
    """Give a run the worker's stages over ``count`` turns: the mean of each of STAGES."""
    waterfall = {s: {"n": count, "mean": m} for s, m in zip(STAGES, means, strict=True)}
    change(run_dir, lambda s: s.update(worker={"turns": count, "waterfall": waterfall}))


STAGES = (
    "end_of_turn_ms",
    "llm_ttft_ms",
    "turn_to_first_sentence_ms",
    "tts_first_audio_ms",
)


def smi(at: float, clock: str, temperature: str, *gpu: str) -> str:
    """One of campaign.sh's samples of nvidia-smi, which end in the GPU's name and its UUID (``gpu``)."""
    stamp = datetime.fromtimestamp(at, UTC).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
    row = (stamp, clock, "13801 MHz", temperature, "150.21 W", "0x0000000000000000", *gpu)
    return ", ".join(row)


def lines(path: Path, *text: str) -> Path:
    path.write_text("\n".join(text) + "\n")
    return path


def report(rows: Sequence[dict[str, Any]], out: Path) -> tuple[list[dict[str, str]], str]:
    """The rows of the frontier.csv and the text of the frontier.md that ``rows`` give."""
    table, text = write_report(rows, out)
    with table.open() as f:
        return list(csv.DictReader(f)), text.read_text()


def spread(median: str, low: str, high: str) -> str:
    """A repeated configuration's cell: its median, then its runs' range."""
    return f"{median} ({low}\N{EN DASH}{high})"


# The frontier


def test_each_arm_has_its_own_frontier_in_each_workload(tmp_path: Path) -> None:
    dirs = [
        point(tmp_path, "a1-voice", "1", None, 1760),
        point(tmp_path, "a2-s8", "2", 3000, 2000),
        point(tmp_path, "a2-s16", "2", 5000, 2600),
        point(tmp_path, "a2-s24", "2", 4500, 3000),  # fewer tokens at a worse p95
        point(tmp_path, "a10-mps", "10", 2000, 3100),  # beaten by arm 2, but on its own frontier
        point(tmp_path, "a7a-seqs12", "7a", 4000, 3100),
        point(tmp_path, "a2-failed", "2", None, 0, status="failed"),
        # Arm 2 again, each beating every run above, but with another workload.
        point(tmp_path, "disc-a2", "2", 6000, 1900, data="weka-x32-long"),
        point(tmp_path, "calls4-a2", "2", 5500, 1950, callers=4),
    ]
    rows, incomplete = load_points(dirs)
    assert incomplete == [tmp_path / "a2-failed"]
    assert [(r["point"], r["workload"], r["frontier"]) for r in rows] == [
        ("a1-voice", "weka-x32, 2 callers", True),
        ("a2-s8", "weka-x32, 2 callers", True),
        ("a2-s24", "weka-x32, 2 callers", False),
        ("a2-s16", "weka-x32, 2 callers", True),
        ("a7a-seqs12", "weka-x32, 2 callers", True),
        ("a10-mps", "weka-x32, 2 callers", True),
        ("calls4-a2", "weka-x32, 4 callers", True),  # the usual corpus first
        ("disc-a2", "weka-x32-long, 2 callers", True),
    ]
    assert rows[0]["background_tokens_per_s"] == 0.0 and rows[0]["agent_ttft_p50_ms"] is None
    assert rows[1]["engine"] == "frozen --max-num-seqs 12"
    assert (Agents.data, Voice.callers) == USUAL_WORKLOAD  # an arm file that names neither


def test_ties_are_both_on_the_frontier() -> None:
    tied = {"arm": "4", "workload": "w", "failed_turns": 0, "background_tokens_per_s": 100.0}
    groups = [tied | {"v2v_p95_ms": p95} for p95 in (2000.0, 2000.0, None)]
    mark_frontier(groups)
    assert [g.get("frontier") for g in groups] == [True, True, None]


def test_the_repeats_of_a_configuration_count_once_at_their_medians(tmp_path: Path) -> None:
    # One of disc-frozen's three runs would beat disc-wide. Their medians do not.
    dirs = [
        point(tmp_path / "w2c", "disc-frozen", "4", 5000, 2000),
        point(tmp_path / "r1", "disc-frozen", "4", 3000, 4000),
        point(tmp_path / "r2", "disc-frozen", "4", 4000, 3000),
        point(tmp_path / "w2c", "disc-wide", "4", 4500, 2500),
        point(tmp_path / "w2c", "disc-cap2", "6", 2000, 2200),
    ]
    change(dirs[1], lambda s: s["voice"].update(errors=3))
    change(dirs[2], lambda s: s["voice"].update(errors=2))
    rows, _ = load_points(dirs)
    assert [(r["point"], r["campaign"], r["frontier"]) for r in rows] == [
        ("disc-frozen", "r1", False),  # its runs together, at its median tokens
        ("disc-frozen", "r2", False),
        ("disc-frozen", "w2c", False),
        ("disc-wide", "w2c", True),
        ("disc-cap2", "w2c", True),
    ]
    [frozen, wide, cap2] = configurations(rows)
    medians = ("background_tokens_per_s", "v2v_p95_ms", "voice_errors")
    assert [frozen[column] for column in medians] == [4000, 3000, 2]
    assert (len(wide["runs"]), wide["v2v_p95_ms"], cap2["frontier"]) == (1, 2500, True)
    written, table = report(rows, tmp_path / "report")
    assert [r["campaign"] for r in written] == ["r1", "r2", "w2c", "w2c", "w2c"]
    assert "lists each run by its campaign, then the median and range" in table
    assert "| disc-frozen (r1) |  | 16 | 3,000 | 3.00 | 1,600 | 4,000 | 4,500 | 3 of 50 |" in table
    medians = (
        f"| disc-frozen: disc-frozen label; median (range) of 3 runs |  | 16 "
        f"| {spread('4,000', '3,000', '5,000')} | | {spread('1,600', '1,600', '1,600')} "
        f"| {spread('3,000', '2,000', '4,000')} | {spread('3,500', '2,500', '4,500')} "
        f"| {spread('2', '0', '3')} | {spread('140', '140', '140')} "
        f"/ {spread('8,000', '8,000', '8,000')} | {spread('120', '120', '120')} | | |"
    )
    printed = table.splitlines()
    assert printed[printed.index(medians) - 1].startswith("| disc-frozen (w2c) |")
    assert "| disc-wide: disc-wide label | • | 16 | 4,500 |" in table  # measured once
    # The median of an even number of runs may lie between two counts.
    change(dirs[2], lambda s: s["voice"].update(errors=0))
    half, _ = load_points(dirs[1:3])
    assert f"| {spread('1.5', '0', '3')} |" in report(half, tmp_path / "half")[1]


def test_a_failed_turn_counts_at_the_timeout_and_keeps_its_run_off_the_frontier(
    tmp_path: Path,
) -> None:
    dirs = [
        point(tmp_path, "a1-voice", "1", None, 1760),
        point(tmp_path, "a5-ok-s24", "5", 4000, 2000),
        point(tmp_path, "a5-queued-s24", "5", 5600, 2013),
    ]
    failed = [
        {"caller": 0, "turn": n, "error": "the agent did not start speaking"} for n in range(48)
    ]
    turns(dirs[2], [*answered(1797, 2013), *failed])
    change(dirs[2], lambda s: s["voice"].update(errors=48))
    for run_dir in dirs[1:]:
        staged(run_dir, 2, 800, 250, 300, 200)
    rows, _ = load_points(dirs)
    by = {r["point"]: r for r in rows}
    refusing = by["a5-queued-s24"]
    assert (refusing["v2v_p50_ms"], refusing["v2v_p95_ms"]) == (30_000, 30_000)
    # It neither takes a place nor keeps the other run off, and no stage covers a reply that never came.
    assert not refusing["frontier"] and by["a5-ok-s24"]["frontier"]
    assert [c["point"] for c in stage_waterfall(rows)] == ["a5-ok-s24"]
    _, table = report(rows, tmp_path / "report")
    assert "| a5-queued-s24: a5-queued-s24 label |  | 16 | 5,600 |" in table
    assert "| ≥30,000 | ≥30,000 | ≥30,000 | 48 of 50 |" in table


def test_the_warm_up_turns_are_in_no_voice_to_voice_sample(tmp_path: Path) -> None:
    run_dir = point(tmp_path, "a9-warm", "9", 3400, 2000)
    staged(run_dir, 4, 800, 250, 400, 200)
    warm = [answer | {"warmup": True} for answer in answered(9000.0, 9000.0)]
    turns(run_dir, [*warm, *answered(1700, 1800, 1900, 2000)])
    [row], _ = load_points([run_dir])
    assert row["v2v_samples"] == [1700, 1800, 1900, 2000] and row["v2v_p95_ms"] == 1985.0
    [cell] = stage_waterfall([row])
    assert (cell["replies"], cell["v2v_mean_ms"]) == (4, 1850)


# The workloads


def test_each_workload_has_its_section_and_its_latency_objective(tmp_path: Path) -> None:
    dirs = [
        point(tmp_path / "r1", "a1-voice", "1", None, 1760),
        point(tmp_path / "r1", "a2-s16", "2", 5000, 2600),
        point(tmp_path / "r1", "calls4-s16", "4-calls", 5000, 2700, callers=4),
        point(tmp_path / "r1", "disc-a4", "4", 4000, 9000, data="weka-x32-long"),
        # The agents alone: no latency, so no objective and no frontier.
        point(tmp_path / "r1", "agents-s16", "2", 9000, 0, callers=0),
        point(tmp_path / "r2", "agents-s16", "2", 9400, 0, callers=0),
    ]
    rows, _ = load_points(dirs)
    written, table = report(rows, tmp_path / "report")
    workloads = [
        "weka-x32, 2 callers",
        "weka-x32, no calls",
        "weka-x32, 4 callers",
        "weka-x32-long, 2 callers",
    ]
    assert list(dict.fromkeys(r["workload"] for r in written)) == workloads
    assert re.findall(r"^## Workload: (.*)$", table, re.M) == workloads
    assert "\n### Arm 4-calls\n" in table and "\n### Arm 2\n" in table
    # Calls without agents replay no corpus: they set the objective of every corpus with as many callers.
    slo = (
        "The voice SLO allows a V2V p95 of 2,010 ms, 250 ms above voice alone with as many callers"
    )
    assert table.count(f"{slo} (a1-voice: 1,760 ms).\n") == 2
    assert "No point of voice alone with 4 callers sets a voice SLO." in table
    alone = [r for r in written if r["callers"] == "0"]
    assert [(r["background_tokens_per_s"], r["v2v_p95_ms"], r["frontier"]) for r in alone] == [
        ("9000", "", "False"),
        ("9400", "", "False"),
    ]
    assert "Points without calls: the agents alone on the card" in table
    [medians] = [line for line in table.splitlines() if "median (range) of 2 runs" in line]
    assert f"| {spread('9,200', '9,000', '9,400')} |" in medians and "| — | — | — | — |" in medians


def test_another_gpu_or_model_is_a_workload_of_its_own(tmp_path: Path) -> None:
    dirs = {
        "a1-voice": point(tmp_path / "usual", "a1-voice", "1", None, 2000),
        "a2-s16": point(tmp_path / "usual", "a2-s16", "2", 5000, 2600),
        "a100-voice": point(tmp_path / "a100", "a1-voice", "1", None, 1700),
        "a100-a2": point(tmp_path / "a100", "a2-s16", "2", 9000, 1900),
        "14b-a2": point(tmp_path / "14b", "a2-s16", "2", 7000, 2100),
    }
    gpus = {"a2-s16": USUAL_GPU} | dict.fromkeys(("a100-voice", "a100-a2", "14b-a2"), A100)
    for name, card in gpus.items():
        lines(dirs[name] / "gpu.csv", *(smi(T0 + s, "1410 MHz", "60", card) for s in (10, 20)))
    for name, model in (("a2-s16", USUAL_MODEL), ("14b-a2", "Qwen/Qwen3-14B-FP8")):
        settings = {"model_config": {"model": model, "revision": "abc"}}
        (dirs[name] / "engine.json").write_text(json.dumps(settings))
    rows, _ = load_points(list(dirs.values()))
    assert [(r["campaign"], r["point"], r["workload"]) for r in rows] == [
        ("usual", "a1-voice", "weka-x32, 2 callers"),
        ("usual", "a2-s16", "weka-x32, 2 callers"),
        ("a100", "a1-voice", f"weka-x32, 2 callers, {A100}"),
        ("a100", "a2-s16", f"weka-x32, 2 callers, {A100}"),
        ("14b", "a2-s16", f"weka-x32, 2 callers, {A100}, Qwen/Qwen3-14B-FP8"),
    ]
    # Each reads its objective against its own calls alone.
    groups = configurations(rows)
    objectives = [voice_slo(groups, row) for row in rows]
    usual, other = (2250.0, ["a1-voice"]), (1950.0, ["a1-voice"])
    assert objectives == [usual, usual, other, other, None]


def test_warm_up_turns_make_a_workload_only_beside_runs_without_them(tmp_path: Path) -> None:
    dirs = [
        point(tmp_path / "w4", "a1-voice", "1", None, 1760),
        point(tmp_path / "w4", "a2-s16", "2", 5000, 2600),
        point(tmp_path / "w5", "w5-a1-voice", "1", None, 1700, warmup_turns=1),
        point(tmp_path / "w5", "w5-a2-s16", "2", 5500, 1950, warmup_turns=1),  # beats w4's
    ]
    rows, _ = load_points(dirs)
    warm = "weka-x32, 2 callers, 1 warm-up turn"
    assert [(r["point"], r["workload"], r["frontier"]) for r in rows] == [
        ("a1-voice", "weka-x32, 2 callers", True),
        ("a2-s16", "weka-x32, 2 callers", True),
        ("w5-a1-voice", warm, True),
        ("w5-a2-s16", warm, True),
    ]
    groups = configurations(rows)
    assert voice_slo(groups, rows[0]) == (2010.0, ["a1-voice"])
    assert voice_slo(groups, rows[2]) == (1950.0, ["w5-a1-voice"])
    alone, _ = load_points(dirs[2:])
    assert [r["workload"] for r in alone] == ["weka-x32, 2 callers"] * 2
    assert voice_slo(configurations(alone), alone[0]) == (1950.0, ["w5-a1-voice"])


# The columns and the tables


def test_the_report_writes_the_table_and_the_csv(tmp_path: Path, capsys) -> None:
    dirs = [
        point(tmp_path / "runs", "a2-s8", "2", 3000, 2000),
        point(tmp_path / "runs", "a10-mps", "10", 2000, 2100),
        point(tmp_path / "runs", "a2-failed", "2", None, 0, status="failed"),
    ]
    out = tmp_path / "report"
    assert main(["e2", "report", *map(str, dirs), "--out", str(out)]) == 0
    printed = capsys.readouterr()
    assert "a2-failed: the point did not complete" in printed.err
    assert str(out / "frontier.md") in printed.out
    with (out / "frontier.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == list(COLUMNS)  # no run has the optional columns
    assert [r["point"] for r in rows] == ["a2-s8", "a10-mps"]
    expected = {
        "v2v_p95_ms": "2000.0",
        "frontier": "True",
        "refused": "3",  # 2 by the gateway, 1 by the engine
        "gateway_background_tokens_per_s": "3000",
        "realtime_first_byte_p95_ms": "120.0",
        "realtime_first_byte_source": "log",
    }
    assert {column: rows[0][column] for column in expected} == expected
    table = (out / "frontier.md").read_text()
    # One configuration an arm, on its own frontier: no mark says so.
    assert "| a2-s8: a2-s8 label |  | 16 | 3,000 | 3.00 | 1,600 | 2,000 | 2,500 |" in table
    assert "| 0 of 50 | 140 / 8,000 | 120 | 4 | — / 3 / — |" in table
    assert "•" not in table.split("## Workload")[1]
    assert "Voice turn stages" not in table and "SM clock" not in table
    assert main(["e2", "report", str(dirs[2]), "--out", str(out)]) == 1


def test_the_stages_and_the_clock_are_shown_for_the_runs_that_have_them(tmp_path: Path) -> None:
    dirs = [point(tmp_path, "a2-s8", "2", 3000, 2000), point(tmp_path, "a2-s16", "2", 5000, 2600)]
    stages = {s: {"n": 50, "p50": 100.0 * n, "p95": 150.0 * n} for n, s in enumerate(WATERFALL, 1)}
    events = {"sent": 300, "dropped": 0, "failed": 1}
    change(dirs[1], lambda s: s.update(worker={"waterfall": stages, "events": events}))
    lines(
        dirs[1] / "gpu.csv",
        smi(T0 - 10, "1530 MHz", "40"),  # before the calls
        smi(T0 + 10, "2805 MHz", "61"),
        smi(T0 + 20, "2745 MHz", "70"),
        smi(T0 + 30, "2685 MHz", "71"),
        smi(T0 + 40, "[N/A]", "[N/A]"),
        "2027/01/15 08:0",  # cut short when the sampling stopped
    )
    rows, _ = load_points(dirs)
    written, table = report(rows, tmp_path / "report")
    eight, sixteen = written
    assert list(eight) == [*COLUMNS, *WORKER_COLUMNS, *GPU_COLUMNS]
    assert {eight[column] for column in (*WORKER_COLUMNS, *GPU_COLUMNS)} == {""}
    columns = ("transcript_p50_ms", "e2e_p95_ms", "events_failed", *GPU_COLUMNS)
    assert [sixteen[column] for column in columns] == ["100.0", "1050.0", "1", "2745", "71"]
    assert "| SM clock p50 | Max temp |" in table and "| — / 3 / — | 2,745 | 71 |" in table
    assert "| — / 3 / — | — | — |" in table  # a2-s8's
    assert "| a2-s16 | 100 / 150 | 200 / 300 | 300 / 450 |" in table
    assert "| 700 / 1,050 | 300 / 0 / 1 |" in table
    timed = table.split("## Voice turn stages")[1].split("\n## ")[0]
    assert "| a2-s8 |" not in timed and "1 point without the worker's turn lines" in timed


def test_the_tokens_of_the_first_240_s_are_beside_the_whole_calls(tmp_path: Path) -> None:
    dirs = [
        point(tmp_path / "r1", "disc-frozen", "4", 3710, 10000),
        point(tmp_path / "r2", "disc-frozen", "4", 3726, 9000),
        point(tmp_path / "r1", "disc-pr", "9-pr-ab48", 3430, 2200),
        point(tmp_path / "r1", "a1-voice", "1", None, 1767),
    ]
    for run_dir, tokens, seconds in zip(
        dirs, (3580, 3600, 3400), (240.0, 240.0, 230.0), strict=False
    ):
        window = {"seconds": seconds, "tokens_per_s": tokens}
        change(run_dir, lambda s, window=window: s["background"].update(fixed_window=window))
    rows, _ = load_points(dirs)
    written, table = report(rows, tmp_path / "report")
    assert "goodput over their first 240 s, the same span for every point; † marks one" in table
    assert "| Background tokens/s | First 240 s | Requests/s |" in table
    assert "| disc-frozen (r1) |  | 16 | 3,710 | 3,580 | 3.71 |" in table
    assert "| disc-pr: disc-pr label |  | 16 | 3,430 | 3,400 † | 3.43 |" in table
    assert "| a1-voice: a1-voice label |  | 0 | 0 | — | 0.00 |" in table
    medians = f"| {spread('3,718', '3,710', '3,726')} | {spread('3,590', '3,580', '3,600')} | |"
    assert medians in table
    [pr] = [r for r in written if r["point"] == "disc-pr"]
    assert (pr["fixed_window_tokens_per_s"], pr["fixed_window_s"]) == ("3400", "230.0")


def test_each_run_names_its_node_where_they_ran_on_several(tmp_path: Path) -> None:
    dirs = [
        point(tmp_path / "rg-r1", "a2-s16", "2", 5000, 2600, node="phastform"),
        point(tmp_path / "rg-r2", "a2-s16", "2", 5200, 2500, node="gray"),
    ]
    written, table = report(load_points(dirs)[0], tmp_path / "report")
    assert "| a2-s16 (rg-r1, phastform) |" in table and "| a2-s16 (rg-r2, gray) |" in table
    assert "each run names its node" in table
    assert [r["node"] for r in written] == ["phastform", "gray"]
    assert "gray" not in report(load_points(dirs[1:])[0], tmp_path / "one")[1]


# The first records are from before the project's rename: the policy, its counters and arm 9's label.
@pytest.mark.parametrize(
    ("policy", "prefix", "label"),
    [("leaseholder", "lh_gateway_", "Leaseholder"), ("lifecycle", "flatshare_gateway_", "Arm 9")],
)
def test_the_lifecycle_policy_shows_what_it_deferred_and_what_it_capped(
    tmp_path: Path, policy: str, prefix: str, label: str
) -> None:
    a9 = point(tmp_path, "disc-a9-s24", "9", 3400, 2057)
    gateway = {"admission": {"policy": policy, "headroom_tokens": 1024}}
    settings = {"gateway": gateway, "label": f"{label}: timed headroom; make-room"}
    change(a9, lambda r: r["arm"].update(settings), "run.json")
    counters = {
        f'{prefix}admission_admitted_total{{class="realtime"}}': 60,
        f'{prefix}admission_deferred_total{{reason="headroom"}}': 41,
        f"{prefix}admission_degraded_total": 45,
    }  # the critical window deferred nothing, so its counter is not here
    change(a9, lambda s: s["gateway"].update(counters=counters))
    rows, _ = load_points([a9, point(tmp_path, "disc-frozen-s24", "4", 3700, 10138)])
    by = {r["point"]: r for r in rows}
    assert by["disc-a9-s24"]["label"] == "Arm 9: timed headroom; make-room"
    assert [by["disc-a9-s24"][column] for column in ADMISSION_COLUMNS] == [41, 0, 45, 60, 0.75]
    assert all(by["disc-frozen-s24"][column] is None for column in ADMISSION_COLUMNS)
    section = report(rows, tmp_path / "report")[1].split("## The lifecycle policy")[1]
    assert "| disc-a9-s24 | 41 | 0 | 45 of 60 (75%) |" in section
    assert "disc-frozen-s24" not in section


def test_the_variants_of_arm_9_are_arms_of_their_own_and_the_prs_have_numbers(
    tmp_path: Path,
) -> None:
    labels = {
        "disc-a9-s24": "Arm 9",
        "disc-a9-gateway-only-s24": "the gateway alone",
        "disc-pr-a-s24": "vLLM PR A: make-room's KV preemption alone",
        "disc-pr-ab48-s24": "vLLM PRs A and B with a 48-token window",
    }
    dirs = [point(tmp_path, name, "9", 3000 + n, 2000 + n) for n, name in enumerate(labels)]
    for run_dir, label in zip(dirs, labels.values(), strict=True):
        change(run_dir, lambda r, label=label: r["arm"].update(label=label), "run.json")
    rows, _ = load_points(dirs)
    assert {r["point"]: (r["arm"], r["label"], r["frontier"]) for r in rows} == {
        "disc-a9-s24": ("9", "Arm 9", True),
        "disc-a9-gateway-only-s24": ("9-gateway-only", "the gateway alone", True),
        "disc-pr-a-s24": ("9-pr-a", "vLLM #63350: make-room's KV preemption alone", True),
        "disc-pr-ab48-s24": (
            "9-pr-ab48",
            "vLLM #63350 and #63351 with a 48-token window",
            True,
        ),
    }
    assert all(arm.startswith("9-") for arm in ABLATIONS.values())


def test_the_stage_waterfall_stacks_a_configurations_stages_to_its_mean_latency(
    tmp_path: Path,
) -> None:
    frozen = [point(tmp_path / c, "disc-frozen", "4", 3700, 10800) for c in ("w2c", "r1")]
    barged = {"caller": 1, "turn": 0, "v2v_ms": 5000.0, "barge_in": True}
    turns(frozen[0], [*answered(4000, 4400), barged | {"v2v_after_barge_in_ms": 4600}])
    staged(frozen[0], 4, 800, 2500, 3000, 300)
    turns(frozen[1], answered(3800, 4200, 4100, 4300))
    staged(frozen[1], 4, 820, 2100, 2600, 280)
    untimed = point(tmp_path / "w2", "a1-voice", "1", None, 1760)
    rows, _ = load_points([*frozen, untimed])
    [cell] = stage_waterfall(rows)
    # Each stage's mean over both runs' turns, and the callers' samples pooled.
    assert [cell[k] for k in ("runs", "replies", *STACKED)] == [2, 8, 810, 2800, 290]
    assert [cell[f"v2v_{q}_ms"] for q in ("mean", "p50", "p95")] == [4300, 4250, 4860]
    assert (cell["transport_ms"], cell["llm_ttft_ms"]) == (400, 2300)  # the rest of the mean
    _, table = report(rows, tmp_path / "report")
    assert (
        "| disc-frozen: disc-frozen label | 2 | 8 | 810 | 2,800 | 290 | 400 | 4,300 | 4,250 | 4,860 "
        "| 2,300 |"
    ) in table
    assert "a1-voice: a1-voice label | 1 |" not in table


def test_the_cpu_tiers_loads_and_stores_are_given_in_tokens(tmp_path: Path) -> None:
    a9 = point(tmp_path / "r1", "disc-a9-s24", "9", 3400, 2057)
    (a9 / "engine.json").write_text(json.dumps(VLLM_CONFIG))
    per_token = 5368709120 / (2275 * 16)  # that engine's pool: 147,492.0 bytes a token
    sources = {"local_compute": 931_816, "local_cache_hit": 17_776, "external_kv_transfer": 44_432}
    engine = {
        "preemptions": 38,
        "prompt_tokens_by_source": sources,
        "kv_offload_load_bytes": round(100_000 * per_token),
        "kv_offload_store_bytes": round(1_000_000 * per_token),
    }
    change(a9, lambda s: s["engine"].update(engine))
    sglang = point(tmp_path / "r1", "disc-a7b-sglang-s24", "7b", 4700, 9000)
    rows, _ = load_points([a9, sglang])
    [row] = [r for r in rows if r["point"] == "disc-a9-s24"]
    assert [row[column] for column in CPU_TIER_COLUMNS] == [
        *(931_816, 17_776, 44_432),
        *(100_000, 1_000_000, 147_492.0),
    ]
    written, table = report(rows, tmp_path / "report")
    assert list(written[0]) == [*COLUMNS, *CPU_TIER_COLUMNS]
    section = table.split("## The engine's prompt tokens and its CPU tier")[1]
    # 100,000 tokens loaded, 44,432 of them at first scheduling: 55,568 as preempted requests resumed.
    counts = "38 | 931,816 | 17,776 | 44,432 | 100,000 | 55,568 | 1,000,000"
    assert f"| disc-a9-s24 | {counts} |" in section
    assert "disc-a7b-sglang-s24" not in section


# A record


SNAPSHOT = (
    "/home/alice/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-FP8/snapshots/859180"
)
VLLM_CONFIG = {
    "model_config": {"model": SNAPSHOT, "tokenizer": SNAPSHOT, "revision": None, "hf_token": None}
    | {"max_model_len": 32768, "dtype": "torch.bfloat16", "quantization": "fp8"},
    "cache_config": {"block_size": 16, "enable_prefix_caching": True, "cache_dtype": "auto"}
    | {"kv_cache_memory_bytes": 5368709120, "num_gpu_blocks": 2275, "gpu_memory_utilization": 0.7},
    "scheduler_config": {"policy": "priority", "max_num_batched_tokens": 512, "max_num_seqs": 256}
    | {"scheduler_cls": "flatshare_make_room_scheduler.AsyncScheduler"}
    | {"long_prefill_token_threshold": 256, "async_scheduling": True, "watermark": 0.1}
    | {"max_num_queued_tokens": None, "enable_chunked_prefill": True},
    "kv_transfer_config": {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"}
    | {"kv_connector_extra_config": {"cpu_bytes_to_use": 21474836480, "spill": "/home/alice/kv"}},
    "kernel_config": {"linear_backend": "marlin", "moe_backend": "auto"},
    "additional_config": {"make_room": {"max_preemptions_per_step": 2}},
    "compilation_config": {"cache_dir": "/home/alice/.cache/vllm/torch_compile_cache"},
    "lora_config": None,
}
"""A vLLM engine's configuration as /server_info gives it, in a few of its 30-odd sections."""


def test_a_records_engine_json_says_what_the_run_ran_on() -> None:
    kept = engine_settings(VLLM_CONFIG)
    assert kept == {
        "model_config": {"model": USUAL_MODEL, "revision": "859180"}
        | {"max_model_len": 32768, "dtype": "torch.bfloat16", "quantization": "fp8"}
        | {"tokenizer": USUAL_MODEL, "tokenizer_revision": "859180"},
        "cache_config": {"block_size": 16, "enable_prefix_caching": True, "cache_dtype": "auto"}
        | {"kv_cache_memory_bytes": 5368709120, "num_gpu_blocks": 2275},
        "scheduler_config": {"policy": "priority", "max_num_batched_tokens": 512}
        | {"long_prefill_token_threshold": 256, "max_num_seqs": 256, "async_scheduling": True}
        | {"watermark": 0.1, "max_num_queued_tokens": None}
        | {"scheduler_cls": "flatshare_make_room_scheduler.AsyncScheduler"},
        "kv_transfer_config": {"kv_connector": "OffloadingConnector"}
        | {"kv_connector_extra_config": {"cpu_bytes_to_use": 21474836480, "spill": "~/kv"}},
        "kernel_config": {"linear_backend": "marlin"},
        "additional_config": {"make_room": {"max_preemptions_per_step": 2}},
    }
    assert engine_settings(kept) == kept
    # The first records name neither the tokenizer nor the kernels, and are given neither.
    bare = engine_settings({"model_config": {"model": "Qwen/Qwen3-4B"}, "kv_transfer_config": None})
    assert bare["model_config"]["model"] == "Qwen/Qwen3-4B" and bare["kv_transfer_config"] is None
    assert "tokenizer" not in bare["model_config"] and "kernel_config" not in bare
    named = {"model": "m", "tokenizer": "Qwen/Qwen3-4B", "tokenizer_revision": "abc123"}
    settings = engine_settings({"model_config": named})["model_config"]
    assert (settings["tokenizer"], settings["tokenizer_revision"]) == ("Qwen/Qwen3-4B", "abc123")
    sglang = {"model_path": "/Users/bob/models/qwen", "context_length": 32768, "api_key": None}
    settings = engine_settings(sglang | {"chunked_prefill_size": 512, "port": 8000})
    assert list(settings) == list(SGLANG_ENGINE) and settings["model_path"] == "~/models/qwen"
    assert (settings["chunked_prefill_size"], settings["page_size"]) == (512, None)


def test_the_gpu_samples_count_the_runs_own_gpu_alone(tmp_path: Path) -> None:
    clocks = (("1410 MHz", "61"), ("210 MHz", "34"), ("210 MHz", "35"))
    rows = [
        smi(T0 + second, clock, temperature, A100, f"GPU-{index}")
        for second in range(3)
        for index, (clock, temperature) in enumerate(clocks)
    ]
    window = {"start": T0, "end": T0 + 60}
    own = {"sm_clock_p50_mhz": 1410, "temperature_max_c": 61, "name": A100}
    assert gpu(lines(tmp_path / "named.csv", "# gpu GPU-0", *rows), window) == own
    # Several GPUs and no word on which: none of them counts.
    none = {"sm_clock_p50_mhz": None, "temperature_max_c": None}
    assert gpu(lines(tmp_path / "unnamed.csv", *rows), window) == none
    assert gpu(lines(tmp_path / "one.csv", *rows[::3]), window) == own


def whole(run_dir: Path) -> Path:
    """A run with every file that flatshare-bench e2 run and campaign.sh leave in its directory."""
    staged(run_dir, 2, 800, 2500, 3000, 300)
    (run_dir / "engine.json").write_text(json.dumps(VLLM_CONFIG))
    lines(run_dir / "gpu.csv", smi(T0 + 10, "2805 MHz", "61"), smi(T0 + 20, "2745 MHz", "71"))
    (run_dir / "arm.toml").write_text('arm = 4\nlabel = "x"\n')
    (run_dir / "bots" / "summary.json").write_text(json.dumps({"turns": 2, "errors": 0}))
    callers = {"config": {"api_key": "APIexample000000", "api_secret": "<redacted>"}}
    (run_dir / "bots" / "run.json").write_text(json.dumps(callers))
    raw = ("gateway.jsonl", "voice-worker.log", "bots.log")
    for name in (*raw, "metrics/gateway-end.prom", "aiperf/profile_export.jsonl"):
        (run_dir / name).parent.mkdir(exist_ok=True)
        (run_dir / name).write_text("raw\n")
    # The gateway's configuration in run.json names a file under the account's home directory.
    gateway = {"cache_salt_secret_file": "/home/someone/.config/flatshare/salt"}
    change(run_dir, lambda r: r.update(cyan={"gateway": {"config": gateway}}), "run.json")
    return run_dir


def test_a_record_gives_the_report_of_its_run_directory(tmp_path: Path, capsys) -> None:
    runs = tmp_path / "runs"
    dirs = [
        whole(point(runs / "w2c", "disc-frozen", "4", 3700, 10800)),
        whole(point(runs / "r1", "disc-frozen", "4", 3500, 9800)),
        point(runs / "w2c", "agents", "4", 3400, 0, callers=0),
        point(runs / "w2c", "disc-cap8", "6", None, 0, status="failed"),
    ]
    out = tmp_path / "records"
    assert main(["e2", "export", *map(str, dirs), "--out", str(out)]) == 0
    records = [out / d.relative_to(runs) for d in dirs[:3]]
    printed = capsys.readouterr()
    assert printed.out.split() == [str(record) for record in records]  # CAMPAIGN/RUN
    assert "disc-cap8: the point did not complete" in printed.err
    kept = {str(p.relative_to(records[0])) for p in records[0].rglob("*") if p.is_file()}
    assert kept == {*COPIED, "run.json", "summary.json", "engine.json"}
    written = [p.read_text() for p in out.rglob("*") if p.is_file()]
    assert not any("APIexample000000" in text or "/home/" in text for text in written)
    run, recorded = (json.loads((d / "run.json").read_text()) for d in (dirs[0], records[0]))
    run["cyan"]["gateway"]["config"]["cache_salt_secret_file"] = "~/.config/flatshare/salt"
    assert recorded == run
    assert json.loads((records[0] / "engine.json").read_text()) == engine_settings(VLLM_CONFIG)
    summary = json.loads((records[0] / "summary.json").read_text())
    assert summary["gpu"] == {"sm_clock_p50_mhz": 2775, "temperature_max_c": 71}
    full, compact = load_points(dirs[:3])[0], load_points(records)[0]
    assert compact == full
    assert report(compact, tmp_path / "a") == report(full, tmp_path / "b")
    assert main(["e2", "export", str(dirs[3]), "--out", str(out)]) == 1
    assert "no complete point to export" in capsys.readouterr().err


# The committed records


RESULTS = REPO / "benchmarks" / "results"
WHOLE_ENGINE = "2026-10-26-a100-rehearsal/e2/a100-r1/w5-disc-pr-ab48-s24"
"""The run whose record keeps the engine's whole configuration, not reduced."""
UNCENSORED = ("2026-10-23-e2/w2b/a5-queued8192-s16", "2026-10-23-e2/w2c/disc-a5-queued8192-s24")
"""The runs from before a failed turn counted at the reply timeout, whose summaries leave theirs out."""


def committed_runs() -> list[tuple[Path, dict[str, Any]]]:
    """Every run under benchmarks/results, with its run.json."""
    found = [(p.parent, json.loads(p.read_text())) for p in sorted(RESULTS.rglob("run.json"))]
    return [(run_dir, run) for run_dir, run in found if run.get("kind") == "e2-point"]


def unredacted(data: Any) -> list[str]:
    """The settings of a JSON document that hold a credential, with anything but a redaction as their value."""
    if isinstance(data, list):
        return [key for item in data for key in unredacted(item)]
    if not isinstance(data, dict):
        return []
    found = [
        key
        for key, value in data.items()
        if key in SECRETS and value and value not in ("<redacted>", ["<redacted>"] * len(value))
    ]
    return found + [key for value in data.values() for key in unredacted(value)]


def test_every_committed_run_exports_to_itself_and_holds_no_credential(tmp_path: Path) -> None:
    assert unredacted({"tenants": {"a": {"keys_sha256": ["<sha256>"]}}}) == ["keys_sha256"]
    runs = committed_runs()
    complete = [run_dir for run_dir, run in runs if run["status"] == "complete"]
    assert len(complete) >= 460
    for record, _ in runs:
        for path in record.rglob("*.json"):
            assert not unredacted(json.loads(path.read_text())), path
    for n, record in enumerate(complete):
        again = export_point(record, tmp_path / str(n))
        assert again is not None and again.parts[-2:] == record.parts[-2:]
        files = {p.relative_to(record) for p in record.rglob("*") if p.is_file()}
        assert {p.relative_to(again) for p in again.rglob("*") if p.is_file()} == files, record
        for name in files:
            same = (again / name).read_bytes() == (record / name).read_bytes()
            whole_engine = f"{record.relative_to(RESULTS)}/{name}" == f"{WHOLE_ENGINE}/engine.json"
            assert same != whole_engine, record / name


def test_every_committed_report_is_what_its_records_give(tmp_path: Path) -> None:
    reports = sorted(p for p in RESULTS.rglob("report") if (p / "frontier.csv").exists())
    assert len(reports) >= 21
    for n, committed in enumerate(reports):
        record = committed.parent
        runs = record.rglob("run.json")
        if record.name == "2026-10-26-a100":  # as make reproduce-e2-a100 names them
            rounds = ("a100-r", "a100-tuned-r", "a100-prtuned-r")
            runs = [p for c in rounds for p in record.glob(f"e2/{c}[0-9]/*/run.json")]
        rows, _ = load_points(sorted(p.parent for p in runs if p.parent.name != "bots"))
        written = write_report(rows, tmp_path / str(n))
        assert {p.name for p in written} == {p.name for p in committed.iterdir()}
        if record in (RESULTS / WHOLE_ENGINE).parents:
            continue  # it has the GPU's clock from samples that its record leaves out
        for path in written:
            assert path.read_bytes() == (committed / path.name).read_bytes(), committed / path.name


def test_a_committed_runs_v2v_is_what_the_report_makes_of_its_turns() -> None:
    differ = []
    for run_dir, run in committed_runs():
        if run["status"] != "complete":
            continue
        voice = json.loads((run_dir / "summary.json").read_text())["voice"]
        if voice and voice["v2v_ms"] != percentiles(v2v_samples(run_dir / "bots" / "turns.jsonl")):
            differ.append(run_dir.relative_to(RESULTS).as_posix())
    assert differ == list(UNCENSORED)
    readme = (RESULTS / "2026-10-23-e2" / "README.md").read_text()
    assert all(f"`{name.split('/', 1)[1]}`" in readme for name in UNCENSORED)


@pytest.mark.parametrize(
    ("record", "count"),
    [
        ("2026-10-24-e2-w5", 72),
        ("2026-10-25-e2-fb", 15),
        ("2026-10-26-e2-rs", 10),
        ("2026-10-25-marlin-dry", 1),
    ],
)
def test_each_run_had_the_scheduler_its_variant_loads_from_the_revision_it_names(
    record: str, count: int
) -> None:
    runs = [(d, run) for d, run in committed_runs() if d.is_relative_to(RESULTS / record)]
    assert len(runs) == count
    for run_dir, run in runs:
        arm = tomllib.loads((run_dir / "arm.toml").read_text())
        variant = arm.get("engine", {}).get("variant", "frozen")
        if variant == "make-room-v03":  # the module as v0.3 built it, no variant any more
            loads = "flatshare_make_room_v03_scheduler.AsyncScheduler"
        else:
            loads = flag_values(variant_flags(variant)).get(SCHEDULER)
        engine = json.loads((run_dir / "engine.json").read_text())
        scheduler = engine["scheduler_config"]["scheduler_cls"]
        # The module's name before the project's rename.
        assert (scheduler and re.sub("^(lh|leaseholder)_", "flatshare_", scheduler)) == loads
        assert (SCHEDULER in run["engine"]["flags"]["checked"]) == (loads is not None), run_dir
        assert run["versions"]["gpu_source"] == {"phastform": run["versions"]["source"]}, run_dir
