"""What a soak recorded (:class:`SoakData`), read alike from its directory and from its compact record, whose tables
(turns.csv, series.csv, guard.csv) give back what they were written from."""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SoakData:
    record: dict[str, Any]
    """soak.json."""
    attempts: list[dict[str, Any]] = field(default_factory=list)
    """Every call that was due, and what became of it."""
    turns: list[dict[str, Any]] = field(default_factory=list)
    scrapes: list[dict[str, Any]] = field(default_factory=list)
    """Each scrape: when, the series of the gateway, of each engine and of the worker, null where one failed, and the
    errors."""
    events: list[dict[str, Any]] = field(default_factory=list)
    units: list[dict[str, Any]] = field(default_factory=list)
    """The journals' lines about the services' starts, stops and failures."""
    checks: list[dict[str, Any]] = field(default_factory=list)
    """The guard's checks of the GPUs."""


def load(path: Path) -> SoakData:
    """A soak from its directory (``soak run``) or its compact record (``soak export``)."""
    record = json.loads((path / "soak.json").read_text())
    events, units = _jsonl(path / "events.jsonl"), _jsonl(path / "units.jsonl")
    if (path / "series.csv").exists():
        return SoakData(
            record,
            _jsonl(path / "attempts.jsonl"),
            read_turns_csv((path / "turns.csv").read_text()),
            read_series_csv((path / "series.csv").read_text()),
            events,
            units,
            read_guard_csv((path / "guard.csv").read_text()),
        )
    runs = sorted((path / "calls").glob("run-*"))
    return SoakData(
        record,
        [attempt for run in runs for attempt in _jsonl(run / "attempts.jsonl")],
        [turn for run in runs for turn in _jsonl(run / "turns.jsonl")],
        _jsonl(path / "series.jsonl"),
        events,
        units,
        _jsonl(path / "guard.jsonl"),
    )


def _jsonl(path: Path) -> list[dict[str, Any]]:
    """The objects of a JSON-lines file, without a line that a soak that died cut short."""
    found = []
    for line in path.read_text(errors="replace").splitlines() if path.exists() else []:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            found.append(entry)
    return found


def _csv(rows: Iterable[Sequence[str]]) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def _number(value: float) -> str:
    """A number that reads back exactly, a whole one without a point."""
    if isinstance(value, int) or (value.is_integer() and abs(value) < 1e15):
        return str(int(value))
    return repr(value)


# The turns


def _is_true(cell: str) -> bool:
    return cell == "true"


TURN_COLUMNS: dict[str, Callable[[str], Any]] = {
    "run": int,
    "caller": int,
    "turn": int,
    "at": float,
    "warmup": _is_true,
    "clip": str,
    "v2v_ms": float,
    "spoke_during_turn": _is_true,
    "barge_in": _is_true,
    "barge_in_clip": str,
    "interrupted_speech": _is_true,
    "barge_in_to_silence_ms": float,
    "v2v_after_barge_in_ms": float,
    "end_by": str,
    "reply_audio_ms": float,
    "reply_pauses_ms": json.loads,
    "interrupted_reply_pauses_ms": json.loads,
    "received": json.loads,
    "error": str,
    "extra": json.loads,
}
"""The columns of turns.csv, the keys of a turn's line, and how each is read back. ``extra`` holds any other key."""


def _turn_cell(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _number(value)
    return value if isinstance(value, str) else json.dumps(value)


def write_turns_csv(turns: Iterable[Mapping[str, Any]]) -> str:
    rows = [list(TURN_COLUMNS)]
    for turn in turns:
        extra = {key: value for key, value in turn.items() if key not in TURN_COLUMNS}
        line = {**turn, "extra": extra} if extra else turn
        rows.append([_turn_cell(line[c]) if c in line else "" for c in TURN_COLUMNS])
    return _csv(rows)


def read_turns_csv(text: str) -> list[dict[str, Any]]:
    turns = []
    for row in csv.DictReader(io.StringIO(text)):
        turn: dict[str, Any] = {}
        for column, read in TURN_COLUMNS.items():
            cell = row.get(column, "")
            if cell == "":
                continue  # the line had no such key
            value = None if cell == "null" else read(cell)
            turn |= value if column == "extra" else {column: value}
        turns.append(turn)
    return turns


# The scrapes


def sources(scrape: Mapping[str, Any]) -> dict[str, Mapping[str, float] | None]:
    """A scrape's series by source: ``gateway``, ``engine/NODE`` and ``worker``."""
    engines = {f"engine/{node}": series for node, series in (scrape.get("engines") or {}).items()}
    return {"gateway": scrape.get("gateway"), **engines, "worker": scrape.get("worker")}


def write_series_csv(scrapes: Sequence[Mapping[str, Any]]) -> str:
    """A row a scrape: when, its number, its label, its nodes and its errors, then a column for each series that any
    scrape had, ``SOURCE|SERIES``, empty where this one had none."""
    columns: dict[str, None] = {}
    for scrape in scrapes:
        for source, series in sources(scrape).items():
            columns |= dict.fromkeys(f"{source}|{key}" for key in series or {})
    rows = [["at", "scrape", "label", "nodes", "errors", *columns]]
    for scrape in scrapes:
        values = {
            f"{source}|{key}": _number(value)
            for source, series in sources(scrape).items()
            for key, value in (series or {}).items()
        }
        rows.append(
            [
                _number(scrape["at"]),
                str(scrape.get("scrape", "")),
                scrape.get("label") or "",
                json.dumps(sorted(scrape.get("engines") or {})),
                json.dumps(scrape["errors"]) if scrape.get("errors") else "",
                *(values.get(column, "") for column in columns),
            ]
        )
    return _csv(rows)


def read_series_csv(text: str) -> list[dict[str, Any]]:
    scrapes = []
    reader = csv.reader(io.StringIO(text))
    columns = next(reader)[5:]
    for at, number, label, nodes, errors, *cells in reader:
        failed = json.loads(errors) if errors else {}
        found: dict[str, dict[str, float]] = defaultdict(dict)
        for column, cell in zip(columns, cells, strict=True):
            if cell != "":
                source, _, key = column.partition("|")
                found[source][key] = float(cell)
        scrape: dict[str, Any] = {"at": float(at), "scrape": int(number)}
        if label:
            scrape["label"] = label
        scrapes.append(
            scrape
            | {
                "gateway": None if "gateway" in failed else found.get("gateway", {}),
                "engines": {
                    node: None if f"engine/{node}" in failed else found.get(f"engine/{node}", {})
                    for node in json.loads(nodes)
                },
                "worker": found.get("worker"),
                "errors": failed,
            }
        )
    return scrapes


# The guard's checks


def write_guard_csv(checks: Iterable[Mapping[str, Any]]) -> str:
    """A row a check: when, the node, the verdict and how many other users' processes it found."""
    rows = [["at", "node", "verdict", "others"]]
    for check in checks:
        others = sum(1 for p in check.get("processes") or [] if p.get("whose") == "other")
        rows.append([_number(check["at"]), check["node"], check["verdict"], str(others)])
    return _csv(rows)


def read_guard_csv(text: str) -> list[dict[str, Any]]:
    return [
        row | {"at": float(row["at"]), "others": int(row["others"])}
        for row in csv.DictReader(io.StringIO(text))
    ]
