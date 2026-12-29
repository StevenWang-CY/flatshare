"""The link card of the repository, ``docs/brand/social-preview.svg``: the name, what it is, and a moment of a real talk.

It is drawn like every other figure and shown 2.4 times as large, 1280 by 640 pixels.
"""

from __future__ import annotations

import re
import textwrap

from . import data
from .canvas import TITLE, Canvas

WIDTH, HEIGHT = 1280 / 2.4, 640 / 2.4
LEFT = 40.0
COLORS = {"You": "dark", "Voice": "green", "Agent": "gray"}


def card() -> Canvas:
    canvas = Canvas(
        True,
        "Flatshare: talk with your coding agent while it works",
        "A moment of a talk. " + " ".join(f"{who}: {text}" for who, text in data.moment("en-1")),
    )
    canvas.width, canvas.height = WIDTH, HEIGHT
    said = [(who, textwrap.wrap(text, 60)) for who, text in data.moment("en-1")]
    top = round((HEIGHT - 78 - sum(17 * len(lines) + 10 for _, lines in said)) / 2)
    logo = (data.REPO / "docs" / "brand" / "logo.svg").read_text()
    shapes = re.search(r"</title>(.*)</svg>", logo, re.DOTALL)[1]
    canvas.items.append(f'<g transform="translate({LEFT - 2} {top}) scale(0.46)">{shapes}</g>')
    canvas.text(LEFT, top + 60, "Talk with your coding agent while it works", size=TITLE)
    y = top + 101
    for who, lines in said:
        canvas.rect(LEFT, y - 13, 4, 17 * len(lines), COLORS[who], rx=2)
        canvas.text(LEFT + 14, y, who)
        for k, line in enumerate(lines):
            canvas.text(LEFT + 68, y + 17 * k, line)
        y += 17 * len(lines) + 10
    return canvas
