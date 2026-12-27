"""The rental kit's own scripts (benchmarks/a100): probe_results.py reads what probe.py and tail.py print and picks the
best step cap for vLLM, and the run's scripts parse."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
A100 = REPO / "benchmarks" / "a100"
DEPLOY = REPO / "deploy"
FAKES = Path(__file__).parent / "fakes"


def _module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


results = _module("flatshare_a100_probe_results", A100 / "probe_results.py")
PROBE_LINE = (
    "kv: priority-0 TTFT {ttft} ms, 16 tokens {t16} ms, 40 tokens {t40}, for 761 prompt tokens, sent with 2 "
    "priority-2 requests of 17999 tokens running and 24 of 2274 blocks free; after it, 2 running and 0 waiting"
)
TAIL = """tail: 12 agents with fresh prompts of 6,000-30,000 tokens beside 2 calls with 40-token replies, for 240 s
replies: 40 turns, 16 tokens p50 {r16} p90 400 p95 420 max 500 ms, 40 tokens p50 {r40} p90 917 p95 2372 max ≥30000 ms
agents: 100 requests in 240 s, 0.42 a second, with 7,000 prompt and 20 output tokens a second
calls: 40 turns, {failed} failed (counted at 30,000 ms), TTFT p50 110 p90 300 p95 {p95} max 900 ms; agents: 0 of 12 stopped early
"""


def write_runs(root: Path, p95s: dict[str, list[str]]) -> None:
    for prefix, values in p95s.items():
        block = root / ("block1" if prefix == "frozen" else "block2")
        block.mkdir(parents=True, exist_ok=True)
        for i, p95 in enumerate(values, 1):
            text = TAIL.format(r16=300, r40=900, failed=int(p95.startswith("≥")), p95=p95)
            (block / f"{prefix}-tail-{i}.txt").write_text(text)


def test_the_probes_outputs_read_back() -> None:
    probe = results.parse_probe(
        "probe: ...\n" + PROBE_LINE.format(ttft=1650, t16="1800", t40="2400 ms")
    )
    assert (probe.case, probe.ttft_ms, probe.marks) == ("kv", 1650, {16: 1800, 40: 2400})
    assert (probe.running, probe.prompt_tokens, probe.free, probe.blocks) == (2, 17999, 24, 2274)
    ended = results.parse_probe(PROBE_LINE.format(ttft=120, t16="140", t40="—"))
    assert ended.marks == {16: 140, 40: None}
    tail = results.parse_tail(TAIL.format(r16=310, r40=910, failed=1, p95="≥30000"))
    assert (tail.turns, tail.failed, tail.stopped, tail.agents) == (40, 1, 0, 12)
    assert tail.ttft["p95"] == (30000, True) and tail.ttft["p50"] == (110, False)
    assert tail.replies[40]["max"] == (30000, True) and tail.replies[16]["p50"] == (310, False)
    assert tail.requests_per_s == pytest.approx(0.42)
    with pytest.raises(ValueError):
        results.parse_tail("tail: nothing measured\n")


def test_the_best_stock_step_cap_is_the_lowest_median_first_token_p95(
    tmp_path: Path, capsys
) -> None:
    write_runs(
        tmp_path,
        {
            "frozen": ["2400", "2600"],
            "stock2048": ["1900", "≥30000"],
            "stock1536-768": [
                "2000",
                "2100",
            ],  # the time-equivalent cap's runs: its cap and threshold
        },
    )
    name, flags, table = results.pick_stock(tmp_path, 1536)
    # 2,048/0's median is (1,900 + 30,000)/2: a failed turn counts at the timeout.
    assert name == "1536" and flags == (
        "--max-num-batched-tokens",
        "1536",
        "--long-prefill-token-threshold",
        "768",
    )
    assert [row[2] for row in table] == [2500, 15950, 2050]
    assert results.main(["pick-stock", str(tmp_path), "--cap", "1536"]) == 0
    assert (
        capsys.readouterr().out
        == "1536 --max-num-batched-tokens 1536 --long-prefill-token-threshold 768\n"
    )
    write_runs(tmp_path, {"frozen": ["1000", "1100"]})
    assert results.pick_stock(tmp_path, 1536)[:2] == ("frozen", ())
    # A setting without its tail runs is an error, not a silent pick of the others.
    assert results.main(["pick-stock", str(tmp_path), "--cap", "1280"]) == 2
    table = results.markdown(tmp_path)
    assert "| block1/frozen-tail-1 | tail (p50) | 110 | 300 | 900 | 1000 |" in table
    # At the forecast's low value, 2,048, the cap's own runs (2,048/1,024) stand beside vLLM's default (2,048/0).
    write_runs(tmp_path, {"frozen": ["2400", "2600"], "stock2048-1024": ["900", "1000"]})
    name, flags, table = results.pick_stock(tmp_path, 2048)
    assert name == "2048" and flags[-1] == "1024"
    assert [row[2] for row in table] == [2500, 15950, 950]


SCRIPTS = sorted(
    [
        *A100.glob("*.sh"),
        *(DEPLOY / "a100").glob("*.sh"),
        DEPLOY / "a100" / "requirements" / "compile.sh",
    ]
)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_the_run_scripts_parse_and_refuse_a_wrong_argument(script: Path, tmp_path: Path) -> None:
    # Their runs are the CPU dry run's (test_a100_dry_run.py); here bash parses each, and each that takes arguments
    # stops at a wrong one before it touches the host.
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    if script.name in {"compile.sh", "pull.sh", "push.sh"}:
        return
    done = subprocess.run(
        ["bash", str(script), "--no-such-option"],
        capture_output=True,
        text=True,
        timeout=30,
        env=os.environ | {"HOME": str(tmp_path)},
    )
    assert done.returncode == 2 and "usage" in done.stderr, (done.returncode, done.stderr)
    assert not any(tmp_path.iterdir()), sorted(tmp_path.rglob("*"))  # nothing written first
