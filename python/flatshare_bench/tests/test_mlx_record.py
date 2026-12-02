"""Rebuild the published M5 Max tables from the engine and caller records."""

import subprocess
import sys
from pathlib import Path

import pytest

RECORD = Path(__file__).resolve().parents[3] / "benchmarks/results/2026-12-02-mlx"


@pytest.mark.parametrize("table", ["scheduler", "prefill", "steps", "voice", "arrivals"])
def test_published_table_matches_the_run_logs(table):
    result = subprocess.check_output([sys.executable, RECORD / "table.py", table], text=True)
    assert result.strip() in (RECORD / "README.md").read_text()
