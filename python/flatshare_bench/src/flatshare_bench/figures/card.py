"""The link card of the repository, ``docs/brand/social-preview.svg``: the name, what it is, and its main result.

It is drawn like every other figure and shown 2.4 times as large, 1280 by 640 pixels.
"""

from __future__ import annotations

import re
import statistics

from . import data
from .canvas import LABEL, TITLE, Canvas, measure
from .report import RELEASE, TUNED

WIDTH, HEIGHT = 1280 / 2.4, 640 / 2.4
LEFT = 40.0


def card() -> Canvas:
    canvas = Canvas(
        True,
        "Flatshare: voice calls and coding agents on one GPU",
        "The time to the agent's first sound at the 95th percentile, beside 24 coding agents: 1.8 s for the calls "
        "alone, 10.5 s on vLLM and 1.9 s on Flatshare.",
    )
    canvas.width, canvas.height = WIDTH, HEIGHT
    logo = (data.REPO / "docs" / "brand" / "logo.svg").read_text()
    shapes = re.search(r"</title>(.*)</svg>", logo, re.DOTALL)[1]
    canvas.items.append(f'<g transform="translate({LEFT - 2} 36) scale(0.46)">{shapes}</g>')
    canvas.text(LEFT, 96, "Voice calls and coding agents on one GPU", size=TITLE)
    canvas.text(LEFT, 138, "Time to the first sound of a reply, p95, beside 24 coding agents")
    bars = (
        ("Calls alone", "dark", data.runs(data.MAIN, data.VOICE[2])),
        ("vLLM", "gray", data.runs(data.MAIN, TUNED)),
        ("Flatshare", "blue", data.runs(data.RELEASE, RELEASE, "env-r*")),
    )
    start = LEFT + max(measure(name, LABEL) for name, _, _ in bars) + 14
    values = [statistics.median(run.p95 for run in runs) / 1000 for _, _, runs in bars]
    scale = (WIDTH - LEFT - 44 - start) / max(values)
    for k, ((name, cls, _), value) in enumerate(zip(bars, values, strict=True)):
        y = 156 + 27 * k
        canvas.text(LEFT, y + 13, name)
        canvas.rect(start, y, value * scale, 17, cls)
        canvas.text(start + value * scale + 8, y + 13, f"{value:.1f} s")
    return canvas
