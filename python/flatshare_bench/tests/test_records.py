"""The records under benchmarks/results: the index names each one, none names an account, and each page's tables are what
its script makes of its data."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from flatshare_bench.soak.data import load
from flatshare_bench.soak.summary import render_markdown, summarize

RESULTS = Path(__file__).resolve().parents[3] / "benchmarks" / "results"
SCRIPTS = {
    "2026-10-27-sweep/table.py": [""],
    "2026-10-28-endpointing/table.py": [""],
    "2026-10-28-rounds/gate.py": [""],
    "2026-10-28-soak/table.py": [""],
    "2026-10-28-two-node-smoke/table.py": [""],
    "2026-10-29-gateway-window/table.py": [""],
    "2026-10-29-quick-start/table.py": [""],
    "2026-10-29-status-send/table.py": [""],
    "2026-11-01-engine-points/table.py": [
        *(
            "adopted",
            "alternatives",
            "hold",
            "controls",
            "fresh",
            "stages",
            "speculation",
            "restore",
        )
    ],
    "2026-11-02-opt-rounds/table.py": [
        *("slo", "voice", "agents", "stages", "follow", "follow-agents")
    ],
    "2026-11-02-port-v0.33.0/table.py": [""],
    "2026-11-02-quick-start/table.py": [""],
    "2026-11-08-envelope/table.py": [""],
    "2026-12-02-mlx/table.py": ["scheduler", "prefill", "steps", "voice", "arrivals"],
    "2026-12-02-voice-endpointing/report.py": ["tail", "pairs", "stages", "pauses"],
}
"""Each record's script, and the tables it takes by name ("" prints them all)."""


def plain(text: str) -> str:
    """A table as its script prints it: some pages set a range under its median, in small type."""
    for old, new in (("<br><sub>", " ("), ("</sub>", ")"), ("\u2060", ""), ("\u00a0", " ")):
        text = text.replace(old, new)
    return text


@pytest.mark.parametrize("script", SCRIPTS)
def test_a_pages_tables_are_what_its_script_prints(script: str) -> None:
    path = RESULTS / script
    page = plain((path.parent / "README.md").read_text())
    for name in SCRIPTS[script]:
        printed = subprocess.run(
            [sys.executable, path.name, *filter(None, [name])],
            cwd=path.parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        tables = re.findall(r"(?:^\|.*(?:\n|\Z))+", printed, re.M)
        assert tables, name
        for table in tables:
            assert plain(table.strip()) in page, name


@pytest.mark.parametrize(
    "run",
    [
        "2026-10-28-soak/voice-alone",
        "2026-10-28-soak/serving-24h",
        "2026-10-28-two-node-smoke/idle-300",
        "2026-10-28-two-node-smoke/idle-150",
        "2026-10-29-status-send/before",
        "2026-10-29-status-send/after",
    ],
)
def test_a_soaks_summary_is_what_the_soak_tool_makes_of_it(run: str) -> None:
    data = load(RESULTS / run)
    reference = (data.record.get("options") or {}).get("slo_reference_ms")
    made = render_markdown(summarize(data, reference, 250.0))
    assert made == (RESULTS / run / "summary.md").read_text()


def test_the_index_names_every_record_once() -> None:
    rows = re.findall(r"\[`([^`]+)`\]\(([^)]+)\)", (RESULTS / "README.md").read_text())
    assert sorted(name for name, _ in rows) == sorted(
        path.name for path in RESULTS.iterdir() if path.is_dir()
    )
    assert all(target == f"{name}/README.md" for name, target in rows)


def test_no_record_names_a_home_directory() -> None:
    """The records are copied from shared hosts. A home directory is written as ~, or /home/USER."""
    home = re.compile(rb"/(?:home|Users)/(?!USER\b)[^/\s\"'`]+")
    named = [
        f"{path.relative_to(RESULTS)}: {match.group().decode(errors='replace')}"
        for path in sorted(RESULTS.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and (match := home.search(path.read_bytes()))
    ]
    assert not named
