"""The simulator against measured runs: the numbers of the flatshare-sim README's section "How close it is".

    uv run --no-project python crates/flatshare-sim/scripts/calibration.py report EXPORTS CORPUS FLATSHARE_SIM OUT

EXPORTS holds one directory per measured run (`RUNS`), each with AIPerf's `aiperf/profile_export.jsonl` and the
engine's /metrics before and after the run, `before.prom` and `after.prom`. CORPUS is the 32x corpus and FLATSHARE_SIM
the release binary. The simulator's outputs go to OUT, and `OUT/calibration.md` holds the table and the figures the
section quotes. `make reproduce-calibration` runs it.

    uv run --no-project python crates/flatshare-sim/scripts/calibration.py export RUNS_DIR EXPORTS

copies those files of each run from the harness's run directories under RUNS_DIR to EXPORTS, with the engine's local
path to the model in the snapshots replaced by the model's name, for publishing.

Percentiles interpolate between ranks, as numpy's and flatshare-sim's do. Shares of prompt tokens over a run's profiling
phase are the engine's counters less what its warm-up requests counted.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

# flatshare-stats (python/flatshare_stats), the repository's one reader of Prometheus text, from this source tree:
# the script runs with no project.
_STATS = importlib.util.spec_from_file_location(
    "flatshare_stats",
    Path(__file__).resolve().parents[3] / "python/flatshare_stats/src/flatshare_stats/__init__.py",
)
stats = importlib.util.module_from_spec(_STATS)
_STATS.loader.exec_module(stats)

# The operating points the step times are fitted on, each on a freshly started engine: agent sessions and run.
POINTS = ((8, "w2-point-s8"), (16, "w2-point-s16-fresh"), (24, "w2-point-s24-fresh"))
# Runs outside the fit, on engines that had already served others: two at 16 sessions and one at 24.
REPEATS_16 = ("w2-point-s16", "w0-s16")
REPEAT_24 = "w2-point-s24"
RUNS = (*(run for _, run in POINTS), *REPEATS_16, REPEAT_24)
# The runs whose timelines go through the cache model: the points and a repeat.
TIMELINES = (*POINTS, (16, REPEATS_16[1]))
FILES = ("aiperf/profile_export.jsonl", "before.prom", "after.prom")
FIT = Path(__file__).with_name("fit_step_cost.py")
# A model path in the engine's labels, as vLLM serves a Hugging Face snapshot.
SNAPSHOT = re.compile(r'"[^"]*/models--(?P<org>[^/"]+?)--(?P<name>[^/"]+)/snapshots/[0-9a-f]+/?"')
# The README's minus sign and range dash.
MINUS, DASH = "\u2212", "\u2013"


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    v = sorted(values)
    rank = p / 100 * (len(v) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (rank - lo) * (v[hi] - v[lo])


def p3(values: list[float]) -> list[float]:
    return [pct(values, p) for p in (50, 90, 99)]


def counters(path: Path) -> dict[str, float]:
    """vLLM's counters in a /metrics snapshot, summed over labels but the prompt tokens' source."""
    out: dict[str, float] = {}
    for name, labels, value in stats.metric_samples(path.read_text()):
        if name.startswith("vllm:"):
            key = name + (f"[{labels['source']}]" if "source" in labels else "")
            out[key] = out.get(key, 0.0) + value
    return out


def records(path: Path) -> list[dict[str, Any]]:
    """AIPerf's records, one row each."""
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        meta, metrics = r["metadata"], r["metrics"]

        def value(name: str, default: Any = 0.0, metrics: dict[str, Any] = metrics) -> Any:
            return metrics[name]["value"] if name in metrics else default

        rows.append(
            {
                "warmup": meta["benchmark_phase"] == "warmup",
                "turn": meta["turn_index"],
                "start_ms": meta["request_start_ns"] / 1e6,
                "ttft": value("time_to_first_token", None),
                "prompt": value("usage_prompt_tokens"),
                "cached": value("usage_prompt_cache_read_tokens"),
            }
        )
    return rows


def measured(run: Path) -> dict[str, Any]:
    """A measured run: its profiling requests' latencies and the engine's prompt-token split."""
    rows = records(run / FILES[0])
    prof = [r for r in rows if not r["warmup"]]
    warm = [r for r in rows if r["warmup"]]
    before, after = counters(run / FILES[1]), counters(run / FILES[2])

    def delta(key: str) -> float:
        return after.get(key, 0.0) - before.get(key, 0.0)

    # The few tokens a warm-up request finds cached count as the GPU pool's.
    prompt = delta("vllm:prompt_tokens_total") - sum(r["prompt"] for r in warm)
    gpu = delta("vllm:prompt_tokens_cached_by_source_total[device]") - sum(
        r["cached"] for r in warm
    )
    cpu = delta("vllm:prompt_tokens_cached_by_source_total[host]")
    return {
        "requests": len(prof),
        "resume": p3([r["ttft"] for r in prof if r["ttft"] is not None and r["turn"] > 0]),
        "prompt": prompt,
        "shares": [100 * x / prompt for x in (gpu, cpu, prompt - gpu - cpu)],
        "preemptions": round(delta("vllm:num_preemptions_total")),
    }


class Sim:
    """The release binary on the corpus, its outputs in `out`."""

    def __init__(self, binary: Path, corpus: Path, out: Path) -> None:
        self.binary, self.corpus, self.out = binary, corpus, out

    def run(self, name: str, *options: str) -> tuple[int, list[float], list[float]]:
        """`flatshare-sim run`: its requests, resume TTFT percentiles and shares of prompt tokens."""
        summary = self.out / f"{name}.json"
        cmd = [self.binary, "run", self.corpus, *options, "--json", summary]
        subprocess.run(list(map(str, cmd)), check=True, stdout=subprocess.DEVNULL)
        s = json.loads(summary.read_text())["results"][0]
        return (
            s["requests"],
            [s["resume_ttft_ms"][k] for k in ("p50", "p90", "p99")],
            [100 * s["shares"][k] for k in ("gpu", "cpu", "computed")],
        )

    def replay_log(self, name: str, export: Path, *options: str) -> list[dict[str, str]]:
        """`flatshare-sim replay-log` of a measured run: one row per record."""
        path = self.out / f"{name}.csv"
        cmd = [self.binary, "replay-log", self.corpus, export / FILES[0], *options, "--csv", path]
        subprocess.run(list(map(str, cmd)), check=True, stdout=subprocess.DEVNULL)
        return list(csv.DictReader(path.open()))


def fit(runs: list[tuple[Path, Path]], out: Path) -> tuple[Path, str]:
    """fit_step_cost.py on `runs` (each an export and its replay-log CSV): the fit's path and its report."""
    args = [str(p) for run in runs for p in run]
    done = subprocess.run(
        [sys.executable, str(FIT), *args], check=True, capture_output=True, text=True
    )
    out.write_text(done.stdout)
    return out, done.stderr


def n(x: float) -> str:
    """A whole number with thousands separators."""
    return f"{x:,.0f}"


def signed(x: float, digits: int = 0) -> str:
    return f"{x:+.{digits}f}".replace("-", MINUS)


def errors(sim: list[float], meas: list[float]) -> str:
    return " / ".join(signed(100 * (s / m - 1)) for s, m in zip(sim, meas, strict=True))


def shares(values: list[float]) -> str:
    return " / ".join(f"{v:.1f}" for v in values)


def resume_kind(row: dict[str, str]) -> str:
    """How the engine model found a request's prompt: restored, a GPU hit, or computed (more than a step's 512)."""
    if int(row["cpu_tokens"]):
        return "restore"
    return "hit" if int(row["computed_tokens"]) <= 512 else "computed"


def profiling(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in rows if r["warmup"] == "false"]


def cache_model(rows: list[dict[str, str]]) -> tuple[int, float, float, float]:
    """The engine model on a run's own timeline: the profiling requests' prompt tokens in the corpus, the GPU and CPU
    shares of them, and the mean absolute difference between its cached share and the engine's, per request, in points."""
    prof = profiling(rows)
    prompt = sum(int(r["prompt_tokens"]) for r in prof)
    gpu, cpu = (100 * sum(int(r[k]) for r in prof) / prompt for k in ("gpu_tokens", "cpu_tokens"))
    error = statistics.mean(
        abs(
            (int(r["gpu_tokens"]) + int(r["cpu_tokens"])) / max(int(r["prompt_tokens"]), 1)
            - int(r["measured_cached_tokens"]) / max(int(r["measured_prompt_tokens"]), 1)
        )
        for r in prof
    )
    return prompt, gpu, cpu, 100 * error


def overlapping_restores(export: Path, rows: list[dict[str, str]]) -> dict[int, list[float]]:
    """A timed replay's restores of resumed turns, by how many other restores overlapped their measured wait for the
    first token (6 for six or more): the residuals, simulated less measured, in ms."""
    reqs = []
    for rec, row in zip(records(export / FILES[0]), rows, strict=True):
        if not row["ttft_ms"]:
            continue
        start = rec["start_ms"]
        reqs.append(
            (
                start,
                start + float(row["measured_ttft_ms"]),
                int(row["cpu_tokens"]),
                float(row["ttft_ms"]) - float(row["measured_ttft_ms"]),
                row["warmup"] == "false" and int(row["turn"]) > 0,
            )
        )
    out: dict[int, list[float]] = {}
    for start, end, cpu, residual, resumed in reqs:
        if not (resumed and cpu):
            continue
        others = sum(1 for s, e, c, _, _ in reqs if c and s < end and e > start) - 1
        out.setdefault(min(others, 6), []).append(residual)
    return out


def report(exports: Path, corpus: Path, binary: Path, out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    sim = Sim(binary, corpus, out)
    meas = {run: measured(exports / run) for run in RUNS}
    logs = {run: sim.replay_log(f"{run}-replay-log", exports / run) for _, run in TIMELINES}

    # The step times fitted on the three points, and with each point left out in turn.
    pairs = {run: (exports / run / FILES[0], out / f"{run}-replay-log.csv") for _, run in POINTS}
    steps, fitted = fit(list(pairs.values()), out / "steps.json")
    left_out = {
        run: fit([pairs[o] for o in pairs if o != run], out / f"steps-without-{run}.json")[0]
        for run in pairs
    }

    lines = [
        "# The simulator against measured runs",
        "",
        "| Sessions | Run | Requests | First token of resumed turns,<br>p50 / p90 / p99 (ms) | Prompts from GPU / CPU /<br>computed (%) |",
        "|---:|---|---:|---:|---:|",
    ]
    simulated = {}
    for sessions, run in POINTS:
        m = meas[run]
        lines.append(
            f"| {sessions} | measured | {n(m['requests'])} | {' / '.join(map(n, m['resume']))} | {shares(m['shares'])} |"
        )
        concurrency = ("--concurrency", str(sessions))
        requests, resume, split = sim.run(f"{run}-simulated", *concurrency)
        simulated[sessions] = resume
        lines.append(
            f"| | simulated | {n(requests)} ({signed(100 * (requests / m['requests'] - 1), 1)}%) | "
            f"{' / '.join(map(n, resume))} ({errors(resume, m['resume'])}%) | {shares(split)} |"
        )
        requests, resume, split = sim.run(
            f"{run}-leave-one-out", *concurrency, "--step-costs", str(left_out[run])
        )
        lines.append(
            f"| | held out | {n(requests)} | {' / '.join(map(n, resume))} ({errors(resume, m['resume'])}%) | {shares(split)} |"
        )
    lines.append("")

    # The repeats, against each other and the simulation.
    s16 = [meas[run]["resume"] for run in (POINTS[1][1], *REPEATS_16)]
    ranges = [(min(v[i] for v in s16), max(v[i] for v in s16)) for i in range(3)]
    s24 = meas[REPEAT_24]["resume"]
    lines += [
        "**Repeats.** Three 16-session runs, one on a fresh engine and two on engines that had served others: "
        + ", ".join(f"{n(lo)}{DASH}{n(hi)} ms" for lo, hi in ranges)
        + " at p50 / p90 / p99; the simulation is "
        + ", ".join(
            f"{signed(100 * (simulated[16][i] / lo - 1))} to {signed(100 * (simulated[16][i] / hi - 1))}%"
            for i, (lo, hi) in enumerate(ranges)
        )
        + f". The 24-session run after the 16-session one: {' / '.join(map(n, s24))} ms "
        f"({errors(simulated[24], s24)}%).",
        "",
        "**Preemptions** in the six runs: "
        + ", ".join(f"{run} {meas[run]['preemptions']}" for run in RUNS)
        + ".",
        "",
        "**The cache model** on each run's own timeline (`replay-log`), against the engine's counters:",
    ]
    for sessions, run in TIMELINES:
        prompt, gpu, cpu, error = cache_model(logs[run])
        lines.append(
            f"- {sessions} sessions ({run}): "
            + ", ".join(
                f"{name} share {model:.2f}% against {engine:.2f}% ({signed(model - engine, 2)} points)"
                for name, model, engine in zip(
                    ("GPU", "CPU"), (gpu, cpu), meas[run]["shares"][:2], strict=True
                )
            )
            + f", per-request cached share within {error:.2f} points on average; the engine counted "
            f"{100 * (meas[run]['prompt'] / prompt - 1):.1f}% more prompt tokens than the corpus holds"
        )
    lines.append("")

    lines.append(
        "**Open loop** (`replay-log --timed`), resume TTFT p50 / p90 / p99 against the measured, and the median "
        "residual (simulated less measured) by how the engine model found the prompt:"
    )
    timed = {}
    for sessions, run in POINTS:
        timed[run] = sim.replay_log(f"{run}-timed", exports / run, "--timed")
        resumed = [r for r in profiling(timed[run]) if int(r["turn"]) > 0 and r["ttft_ms"]]
        model, engine = (
            p3([float(r[k]) for r in resumed]) for k in ("ttft_ms", "measured_ttft_ms")
        )
        residuals = {
            kind: pct(
                [
                    float(r["ttft_ms"]) - float(r["measured_ttft_ms"])
                    for r in resumed
                    if resume_kind(r) == kind
                ],
                50,
            )
            for kind in ("hit", "computed", "restore")
        }
        lines.append(
            f"- {sessions} sessions: {errors(model, engine)}%; hits {signed(residuals['hit'])}, computed "
            f"{signed(residuals['computed'])}, restores {signed(residuals['restore'])} ms"
        )
    sessions, run = POINTS[2]
    lines += [
        f"- {sessions} sessions, restores by the other restores overlapping their measured wait: "
        + ", ".join(
            f"{k}{'+' if k == 6 else ''}: {signed(pct(v, 50))} ms ({len(v)})"
            for k, v in sorted(overlapping_restores(exports / run, timed[run]).items())
        ),
        "",
        "**The fit** on the three points (`fit_step_cost.py`), which `StepCost::rtx_5060_ti()` holds:",
        "",
        "```",
        steps.read_text().strip(),
        fitted.strip(),
        "```",
    ]
    text = "\n".join(lines) + "\n"
    (out / "calibration.md").write_text(text)
    return text


def export(runs_dir: Path, exports: Path) -> None:
    for run in RUNS:
        for name in FILES:
            source, target = runs_dir / run / name, exports / run / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".prom"):
                target.write_text(
                    SNAPSHOT.sub(lambda m: f'"{m["org"]}/{m["name"]}"', source.read_text())
                )
            else:
                shutil.copyfile(source, target)
        print(exports / run)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("report", help="the section's table and figures from the exports")
    r.add_argument("exports", type=Path)
    r.add_argument("corpus", type=Path)
    r.add_argument("flatshare_sim", type=Path)
    r.add_argument("out", type=Path)
    e = commands.add_parser("export", help="the runs' exports, for publishing")
    e.add_argument("runs_dir", type=Path)
    e.add_argument("exports", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        print(report(args.exports, args.corpus, args.flatshare_sim, args.out), end="")
    else:
        export(args.runs_dir, args.exports)


if __name__ == "__main__":
    main()
