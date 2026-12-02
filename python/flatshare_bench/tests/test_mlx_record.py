"""Rebuild the published M5 Max tables from the engine and caller records."""

import subprocess
import sys
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[3] / "benchmarks/results"


def assert_published_table(script, table):
    result = subprocess.check_output([sys.executable, script, table], text=True)
    assert result.strip() in (script.parent / "README.md").read_text()


@pytest.mark.parametrize("table", ["scheduler", "prefill", "steps", "voice", "arrivals"])
def test_published_table_matches_the_run_logs(table):
    assert_published_table(RESULTS / "2026-12-02-mlx/table.py", table)


@pytest.mark.parametrize("table", ["tail", "pairs", "stages", "pauses"])
def test_voice_endpointing_tables_match_the_caller_and_worker_observations(table):
    assert_published_table(RESULTS / "2026-12-02-voice-endpointing/report.py", table)
