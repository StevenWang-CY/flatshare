"""What the patches cost a scheduling call: ``Scheduler.schedule()`` timed on a CPU for vLLM's own scheduler, for the
patched one with its switches off, and with them as the service sets them (``make perf-make-room``).

    python tests/perf_schedule.py BASELINE [--write] [--rounds 3] [--states A16,B64] [--module MODULE]

Each state is one in which every step does the same work, but for ``fire``, which is the one step that preempts:

  A      R agents decode, and the next one waits for KV cache.
  B      The same, but a call waits, too large for two victims to make room: the scheduler tries at every step.
  C      Every slot is taken, and a small call waits for one.
  idle   The service's configuration: agents decode in a cache that is 97% full, and 20 more wait.
  hold   A call's first tokens, with an agent waiting whose prefill is held.
  nofit  As idle, with a call waiting that two victims cannot make room for.
  fire   As idle, when a call arrives and one agent is preempted.

One process times one state. Its schedulers, two of each configuration, take turns of five steps, so that other work on
the machine slows them alike, and a configuration's cost is the 10th-percentile step of its faster scheduler. A state's
result is the median over the rounds. What is compared with BASELINE are the ratios, off over vLLM and on over off,
which hold for one kind of CPU. A state whose ratio is over the baseline's by more than 10% is timed again with twice the
rounds, and fails if it still is. ``--write`` measures a new baseline instead. The exit status is 1 for a failure and 2
when nothing could be measured.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVING = json.loads((HERE.parents[2] / "deploy/phastform/serving.json").read_text())["engine"]
SCHEDULER, POOL = SERVING["scheduler"], SERVING["cache"]["num_gpu_blocks"]
CONFIGS: dict[str, dict | None] = {"stock": None, "off": None, "on": SERVING["make_room"]}
WARMUP, STEPS, TURN, TRIALS = 5, 40, 5, 12
MAX_MODEL_LEN = 32768
AGENT_TOKENS, TURN_TOKENS = 12_000, 1_504
TOLERANCE = 0.10


class CannotMeasure(Exception):
    """The environment, the baseline or a measuring process failed, or a state changed while it was timed."""


@dataclass(frozen=True)
class State:
    scenario: str
    running: int
    hit_blocks: int = 127
    """How many blocks the first waiting request shares with a running one."""
    waiting: int = 1000
    free: int = 900
    """Blocks free as the measured steps begin."""


STATES = {
    "A16": State("A", 16),
    "A64": State("A", 64),
    "A256": State("A", 256),
    "A64-hit999": State("A", 64, 999, 100, 500),
    "A64-nohit": State("A", 64, 0, 100),
    "B16": State("B", 16),
    "B64": State("B", 64),
    "B256": State("B", 256),
    "B64-hit999": State("B", 64, 999, 100, 500),
    "C16": State("C", 16, free=400),
    "C64": State("C", 64, free=400),
    "C256": State("C", 256, free=400),
    "idle-R2": State("idle", 2),
    "hold-R2": State("hold", 2),
    "nofit-R16": State("nofit", 16),
    "fire-R2": State("fire", 2),
}


def suite():
    """tests/test_make_room.py, which builds schedulers and requests. It needs torch and vLLM."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import test_make_room

    return test_make_room


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


class Timed:
    """A scheduler in a state. ``step`` takes one step and returns the time of its ``schedule()`` call in µs."""

    def __init__(self, module, config: str, model: str, key: str):
        self.T, self.key, self.state = suite(), key, STATES[key]
        self.switches, self.token = CONFIGS[config], 1000
        self.serving = self.state.scenario not in "ABC"
        if self.serving:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler

            cls = AsyncScheduler if config == "stock" else module.AsyncScheduler
            self.pipe = self.T.Pipelined(
                self.T.scheduler(
                    cls,
                    model,
                    POOL,
                    self.switches,
                    max_num_batched_tokens=SCHEDULER["max_num_batched_tokens"],
                    long_prefill_token_threshold=SCHEDULER["long_prefill_token_threshold"],
                    max_num_seqs=SCHEDULER["max_num_seqs"],
                    max_model_len=MAX_MODEL_LEN,
                    prefix_caching=True,
                )
            )
            self.sched = self.pipe.sched
            getattr(self, self.state.scenario)()
        else:
            self.table(self.T.StockScheduler if config == "stock" else module.Scheduler, model)

    def add(self, name: str, tokens: int, priority: int, arrival: float, prefix=(), reply=100_000):
        """Queue a request of ``tokens`` new prompt tokens after ``prefix``."""
        prompt = [*prefix, *range(self.token, self.token + tokens)]
        self.token += tokens
        request = self.T.request(name, 0, priority, arrival, max_tokens=reply, prompt=prompt)
        self.sched.add_request(request)
        return request

    def until(self, reached, what: str, steps: int = 5000) -> None:
        for _ in range(steps):
            if reached():
                return
            self.pipe.step() if self.serving else self.T.step(self.sched)
        raise CannotMeasure(f"{self.key}: {what}")

    def decoding(self, requests) -> bool:
        running = self.T.RequestStatus.RUNNING
        return all(r.status == running and not r.is_prefill_chunk for r in requests)

    # The states of the pull requests' tables: synchronous steps, a cache that only just holds what runs.

    def table(self, cls, model: str) -> None:
        block, R = self.T.BLOCK, self.state.running
        first = max(2048, block * (self.state.hit_blocks + 1))
        blocks = sum(-(-(n + 64) // block) for n in [first, *[2048] * (R - 1)])
        spare = max(self.state.free, 4 * R + 64)
        self.sched = self.T.scheduler(
            cls,
            model,
            blocks + spare + 1,
            self.switches,
            max_num_batched_tokens=8192,
            max_model_len=MAX_MODEL_LEN,
            prefix_caching=True,
            max_num_seqs=R if self.state.scenario == "C" else 1024,
        )
        running = [self.add(f"run{i}", first if i == 0 else 2048, 2, float(i)) for i in range(R)]
        self.until(lambda: self.decoding(running), "the running requests never all decoded")
        shared = running[0].prompt_token_ids[: block * self.state.hit_blocks]
        head = (1024 if self.state.scenario == "C" else 32000) - len(shared)
        self.add("head", head, 2 if self.state.scenario == "A" else 0, 1e6, shared, reply=64)
        for i in range(self.state.waiting - 1):
            self.add(f"w{i}", 64, 2, 1e6 + 1 + i, reply=64)

    # The service's states: a step in flight while the next is planned, as its engine runs.

    def agents(self, fill: float, growth: int = 60) -> list:
        """The running agents, decoding, with ``fill`` of the cache between them, and 20 more that wait."""
        R, block, pool = self.state.running, self.T.BLOCK, POOL - 1
        per = int(pool * fill / R - pool / 256)
        running = [
            self.add(f"a{i}", per * block - 40 - i * 7 % block, 2, float(i)) for i in range(R)
        ]
        spare = max(int(pool * (1 - fill)), R * growth // block + 8)
        self.until(
            lambda: self.decoding(running) and self.T.free_blocks(self.sched) <= spare,
            "the agents never filled the cache",
        )
        return running

    def waiting(self) -> None:
        for i in range(20):
            self.add(f"w{i}", AGENT_TOKENS, 2, 1000.0 + i, reply=512)

    def idle(self) -> None:
        self.agents(0.97)
        self.waiting()

    def hold(self) -> None:
        self.agents(0.60)
        self.call = self.add("call", TURN_TOKENS, 0, 2000.0, reply=200)
        self.until(lambda: self.decoding([self.call]), "the call never decoded", 40)
        self.add("agent", AGENT_TOKENS, 2, 500.0, reply=512)
        self.waiting()

    def nofit(self) -> None:
        running = self.agents(0.98)
        self.waiting()
        held = self.sched.kv_cache_manager.get_blocks
        largest = max(len(held(a.request_id).blocks[0]) for a in running)
        blocks = self.T.free_blocks(self.sched) + 2 * largest + 40
        self.add("call", blocks * self.T.BLOCK - 8, 0, 2000.0, reply=64)

    def fire(self) -> None:
        self.agents(0.995, growth=8)
        self.waiting()
        for _ in range(3):
            self.pipe.step()
        self.add("call", TURN_TOKENS, 0, 2000.0, reply=64)

    def step(self) -> float:
        start = time.perf_counter_ns()
        out = self.sched.schedule()
        took = (time.perf_counter_ns() - start) / 1e3
        if self.serving:
            self.pipe.in_flight.append((out, self.T.output(self.sched, out)))
            if len(self.pipe.in_flight) > 1:
                self.pipe.process()
        else:
            self.sched.update_from_output(out, self.T.output(self.sched, out))
        scheduled, preempted = set(out.num_scheduled_tokens), len(out.preempted_req_ids or ())
        if self.state.scenario == "fire":
            kept = bool(preempted) == bool(self.switches)
        elif self.state.scenario == "hold":
            window = CONFIGS["on"]["budget_cap_tokens"] - 1
            first = self.call.num_output_tokens + self.call.num_output_placeholders < window
            held = "agent" not in scheduled
            kept = (
                not preempted and "call" in scheduled and (held == bool(self.switches) or not first)
            )
        else:
            kept = not preempted and not scheduled & {"head", "call"}
            kept &= self.state.scenario == "nofit" or len(scheduled) == self.state.running
        if not kept:
            raise CannotMeasure(f"{self.key}: {len(scheduled)} scheduled, {preempted} preempted")
        return took


def rotated(items: list, k: int) -> list:
    return items[k % len(items) :] + items[: k % len(items)]


def measure(module, model: str, key: str) -> dict[str, float]:
    """Each configuration's cost in ``key``, in µs."""

    def cost(times: list[float]) -> float:
        return statistics.quantiles(times, n=10, method="inclusive")[0]

    if STATES[key].scenario == "fire":
        fired: dict[str, list[float]] = {config: [] for config in CONFIGS}
        for trial in range(TRIALS):
            for config in rotated(list(CONFIGS), trial):
                scheduler = Timed(module, config, model, key)
                gc.collect()
                gc.disable()
                fired[config].append(scheduler.step())
                gc.enable()
        return {config: cost(times) for config, times in fired.items()}
    order = [(config, twin) for twin in range(2) for config in CONFIGS]
    schedulers = {name: Timed(module, name[0], model, key) for name in order}
    times: dict[tuple[str, int], list[float]] = {name: [] for name in order}
    gc.collect()
    gc.freeze()
    for turn in range((WARMUP + STEPS) // TURN):
        for name in rotated(order, turn):
            took = [schedulers[name].step() for _ in range(TURN)]
            times[name] += took if turn * TURN >= WARMUP else []
    gc.unfreeze()
    return {config: min(cost(times[config, twin]) for twin in range(2)) for config in CONFIGS}


def run(module: Path, model: Path, keys: list[str], rounds: int) -> dict[str, dict[str, float]]:
    """The costs of the states ``keys``, each state in a process of its own in every round."""
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"}
    found: dict[str, list[dict[str, float]]] = {key: [] for key in keys}
    for k in range(rounds):
        for key in rotated(keys, k):
            command = [sys.executable, __file__, "--measure", key, str(module), str(model)]
            process = subprocess.run(command, env=env, capture_output=True, text=True)
            if process.returncode:
                raise CannotMeasure(f"{key}:\n{process.stderr[-2000:]}")
            found[key].append(json.loads(process.stdout))
            print(f"  {k + 1}/{rounds} {key}", file=sys.stderr, flush=True)
    return {key: cell(costs) for key, costs in found.items()}


def cell(costs: list[dict[str, float]]) -> dict[str, float]:
    """The median cost with the switches off, and the others by their median ratios to it."""
    off = statistics.median(cost["off"] for cost in costs)
    return {
        "stock_us": round(off * statistics.median(c["stock"] / c["off"] for c in costs), 1),
        "off_us": round(off, 1),
        "on_us": round(off * statistics.median(c["on"] / c["off"] for c in costs), 1),
    }


def costlier(measured: dict[str, dict], baseline: dict[str, dict]) -> dict[str, str]:
    """The states whose ratio is over the baseline's by more than TOLERANCE, with what grew."""
    found = {}
    for key, now in measured.items():
        for what, top, below in (("off", "off_us", "stock_us"), ("on", "on_us", "off_us")):
            ratio, before = now[top] / now[below], baseline[key][top] / baseline[key][below]
            if ratio > before * (1 + TOLERANCE):
                found[key] = f"{what} is {ratio:.2f} of the step below it, {before:.2f} before"
    return found


def table(measured: dict[str, dict]) -> str:
    rows = ["| State | vLLM | Switches off | On |", "|---|---:|---:|---:|"]
    for key, now in measured.items():
        cells = " | ".join(f"{now[f'{c}_us']:,.0f} µs" for c in CONFIGS)
        rows.append(f"| {key} | {cells} |")
    return "\n".join(rows)


def machine() -> dict[str, str]:
    import torch

    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next(
            line.split(": ")[1] for line in info.read_text().splitlines() if "model name" in line
        )
    elif sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        cpu = subprocess.run(command, capture_output=True, text=True).stdout.strip()
    return {"cpu": cpu, "python": platform.python_version(), "torch": torch.__version__}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("--write", action="store_true", help="measure a new baseline")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--states", default=",".join(STATES))
    parser.add_argument("--module", type=Path, help="a scheduler module that build.py wrote")
    parser.add_argument("--measure", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        key, module, model = args.measure
        print(json.dumps(measure(load(Path(module)), model, key)))
        return 0
    if args.baseline is None:
        parser.error("name the baseline")
    keys = args.states.split(",")
    here = machine()
    before = None if args.write else json.loads(args.baseline.read_text())
    if before and before["machine"] != here:
        raise CannotMeasure(
            f"the baseline is of {before['machine']} and this is {here}: the ratios hold for one kind of CPU, so "
            "measure a baseline here with --write"
        )
    from conftest import write_model

    with tempfile.TemporaryDirectory() as scratch:
        module, model = args.module, Path(scratch) / "model"
        if module is None:
            build = load(HERE.parent / "src/flatshare_vllm/build.py")
            module = build.build("make-room", Path(scratch), source_tree=True)
        model.mkdir()
        write_model(model, max_position_embeddings=MAX_MODEL_LEN)
        measured = run(module, model, keys, args.rounds)
        if before and (again := costlier(measured, before["cells"])):
            measured |= run(module, model, list(again), 2 * args.rounds)
    print(table(measured))
    if args.write:
        date = datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
        record = {"machine": here, "date": date, "cells": measured}
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(record, indent=1) + "\n")
        return 0
    worse = costlier(measured, before["cells"])
    for key, what in worse.items():
        print(f"{key} costs more: {what}")
    return 1 if worse else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (CannotMeasure, OSError, ImportError) as error:
        print(f"perf_schedule.py: {error}", file=sys.stderr)
        sys.exit(2)
