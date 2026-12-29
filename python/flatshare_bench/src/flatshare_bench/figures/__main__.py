"""``python -m flatshare_bench.figures DOCS [NAME ...]`` draws the figures of DOCS/figures and the card of DOCS/brand."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from . import card, method, report, system

FIGURES = {
    "turn": partial(method.turn, playing=True),
    "method": method.turn,
    "talk": system.talk,
    "architecture": system.architecture,
    "report-stages": report.stages,
    "report-waits": report.waits,
    "report-window": report.window,
    "report-configurations": report.configurations,
    "report-sessions": report.sessions,
    "report-queue": report.queue,
}


def draw(docs: Path, names: Iterable[str] = FIGURES) -> list[Path]:
    """Draw figures for a page and for a phone, and the card when all are drawn. Returns the files."""
    names = list(names)
    files = [
        FIGURES[name](narrow).save(docs / "figures" / f"{name}{'-narrow' if narrow else ''}.svg")
        for name in names
        for narrow in (False, True)
    ]
    if names == list(FIGURES):
        files.append(card.card().save(docs / "brand" / "social-preview.svg"))
    return files


def main() -> None:
    print(*draw(Path(sys.argv[1]), sys.argv[2:] or FIGURES), sep="\n")


if __name__ == "__main__":
    main()
