"""A soak's compact record, to commit (:func:`export`): what its summary is made from, as small files, and the summary
again. It keeps no raw scrape, export, request log or credential, no path under a home directory, and no login that
such a path names."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from flatshare_bench.e2.record import HOME, from_home, rewrite
from flatshare_bench.soak.data import load, write_guard_csv, write_series_csv, write_turns_csv
from flatshare_bench.soak.summary import summarize, write_summary


def export(
    soak: Path,
    out: Path,
    slo_reference_ms: float | None = None,
    slo_margin_ms: float | None = None,
) -> Path:
    """Write the record of the soak in ``soak`` into ``out``, its summary against the objective given or else its own
    (:func:`~.summary.summarize`). A ValueError when the record would still give away a login."""
    data = load(soak)
    names = logins([data.record, data.attempts, data.turns, data.events, data.units])
    clean = cleaner(names)

    def lines(entries: Iterable[Mapping[str, Any]]) -> str:
        return "".join(json.dumps(rewrite(entry, clean)) + "\n" for entry in entries)

    out.mkdir(parents=True, exist_ok=True)
    for name, text in {
        "soak.json": json.dumps(rewrite(data.record, clean), indent=1) + "\n",
        "attempts.jsonl": lines(data.attempts),
        "turns.csv": write_turns_csv(rewrite(data.turns, clean)),
        "series.csv": write_series_csv(data.scrapes),
        "events.jsonl": lines(data.events),
        "units.jsonl": lines(data.units),
        "guard.csv": write_guard_csv(data.checks),
    }.items():
        (out / name).write_text(text)
    write_summary(out, summarize(load(out), slo_reference_ms, slo_margin_ms))
    for path in sorted(out.iterdir()):
        text = path.read_text()
        if clean(text) != text:
            raise ValueError(
                f"{path} names a path under a home directory, or its login: the record is not one to commit"
            )
    return out


def logins(value: Any) -> set[str]:
    """The logins that the home directories named anywhere in ``value`` give away."""
    found: set[str] = set()

    def note(text: str) -> str:
        found.update(match[1] for match in HOME.finditer(text) if match[1])
        return text

    rewrite(value, note)
    return found


def cleaner(names: Iterable[str]) -> Callable[[str], str]:
    """What cleans a text of a record: every path under a home directory from ``~``, and each login of ``names``, where
    it is a word of its own, as ``USER``."""
    ordered = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    login = re.compile(rf"(?<![\w.-])(?:{ordered})(?![\w-])") if ordered else None

    def clean(text: str) -> str:
        text = from_home(text)
        return login.sub("USER", text) if login else text

    return clean
