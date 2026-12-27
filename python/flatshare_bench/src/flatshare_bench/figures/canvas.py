"""One canvas for every figure of the documentation: its type, its colors, its marks and its checks.

A figure is a self-contained SVG. It is drawn at the size it is shown (880 units wide on a desktop page, 380 on a phone),
its text stays text, and it carries the few glyphs it uses, so it looks the same on every machine. Light and dark come
from the reader's theme. The rules every figure keeps:

- One typeface in one weight, Latin Modern Sans: 16 units for a title, 15 for every other word. Words are ink; color
  belongs to the marks.
- A color means one thing. Blue is Flatshare, gray is what it is compared with, green is the call, and red is the
  latency objective and the time a call loses.
- A plot has its axes at the left and the foot, ticks outside, its quantity named above the axis, and its key above all.
- Text touches neither text nor a line: :meth:`Canvas.save` refuses a figure where it does, or where it leaves the page.
"""

from __future__ import annotations

import base64
import io
import itertools
import math
from dataclasses import dataclass
from functools import cache
from html import escape
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

WIDE = 880
NARROW = 380
TITLE = 16
LABEL = 15

FONTS = Path(__file__).resolve().parent / "fonts"
FACES = {TITLE: ("title", "lmsans9-regular.otf"), LABEL: ("label", "lmsans8-regular.otf")}

LIGHT = {
    "page": "#ffffff",
    "ink": "#1f2328",
    "rule": "#dfe2e6",
    "blue": "#2563c8",
    "blue-soft": "#a5c3f3",
    "blue-pale": "#e6eefc",
    "gray": "#878e98",
    "gray-soft": "#c5cad1",
    "gray-pale": "#eceef1",
    "dark": "#3d434b",
    "green": "#138159",
    "green-soft": "#9ac7af",
    "green-pale": "#e3f1ea",
    "red": "#c8342f",
    "red-soft": "#eda9a3",
    "red-pale": "#fbe7e5",
}
DARK = {
    "page": "#0d1117",
    "ink": "#e6edf3",
    "rule": "#2b3138",
    "blue": "#6ea5ff",
    "blue-soft": "#355a94",
    "blue-pale": "#17243a",
    "gray": "#8b939d",
    "gray-soft": "#4d545d",
    "gray-pale": "#1f242a",
    "dark": "#c3c9d0",
    "green": "#4fbf8b",
    "green-soft": "#2f6b51",
    "green-pale": "#142a21",
    "red": "#f47069",
    "red-soft": "#8c403c",
    "red-pale": "#331a19",
}


def _css() -> str:
    def variables(palette: dict[str, str]) -> str:
        return "".join(f"--{name}:{color};" for name, color in palette.items())

    fills = "".join(
        f".{name}{{fill:var(--{name})}}.{name}-line{{fill:none;stroke:var(--{name})}}"
        for name in LIGHT
    )
    return (
        f"svg{{{variables(LIGHT)}}}@media(prefers-color-scheme:dark){{svg{{{variables(DARK)}}}}}"
        f"text{{font-family:label,sans-serif;font-size:{LABEL}px;fill:var(--ink)}}"
        f".title{{font-family:title,sans-serif;font-size:{TITLE}px}}"
        "path,circle,rect{stroke-linejoin:round;stroke-linecap:butt}" + fills
    )


@cache
def _advances(size: int) -> dict[int, float]:
    font = TTFont(FONTS / FACES[size][1], lazy=True)
    scale, widths = 1 / font["head"].unitsPerEm, font["hmtx"].metrics
    return {code: widths[name][0] * scale for code, name in font.getBestCmap().items()}


def measure(text: str, size: int = LABEL) -> float:
    """The width of ``text`` at ``size``, from the font the figure carries."""
    advances = _advances(size)
    try:
        return sum(advances[ord(char)] for char in text) * size
    except KeyError as exc:
        raise ValueError(f"no glyph for {chr(exc.args[0])!r} in {text!r}") from None


def number(value: float) -> str:
    """A coordinate as the file writes it."""
    return f"{value:.1f}".rstrip("0").rstrip(".") if value else "0"


@dataclass(frozen=True)
class Box:
    """Where a piece of text stands."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    def overlaps(self, other: Box) -> bool:
        return (
            self.x0 < other.x1 - 0.5
            and other.x0 < self.x1 - 0.5
            and self.y0 < other.y1 - 0.5
            and other.y0 < self.y1 - 0.5
        )

    def crossed(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        """Whether the line from ``a`` to ``b`` runs through the text."""
        enter, leave = 0.0, 1.0
        for start, end, low, high in (
            (a[0], b[0], self.x0 + 0.5, self.x1 - 0.5),
            (a[1], b[1], self.y0 + 0.5, self.y1 - 0.5),
        ):
            if start == end:
                if not low < start < high:
                    return False
                continue
            near, far = sorted(((low - start) / (end - start), (high - start) / (end - start)))
            enter, leave = max(enter, near), min(leave, far)
        return enter < leave


class Canvas:
    """An SVG page, as tall as what is drawn on it. ``title`` and ``description`` are what a screen reader says."""

    def __init__(self, narrow: bool, title: str, description: str):
        self.width, self.height = NARROW if narrow else WIDE, 0.0
        self.title, self.description = title, description
        self.items: list[str] = []
        self.texts: list[Box] = []
        self.segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
        self.glyphs: dict[int, set[str]] = {size: set() for size in FACES}
        self.styles: list[str] = []

    def text(
        self, x: float, y: float, text: str, *, size: int = LABEL, anchor: str = "start"
    ) -> Box:
        """``text`` with its baseline at ``y``, from, around or up to ``x`` (``anchor``)."""
        width = measure(text, size)
        self.glyphs[size].update(text)
        left = x - {"start": 0.0, "middle": width / 2, "end": width}[anchor]
        cls = ' class="title"' if size == TITLE else ""
        at = "" if anchor == "start" else f' text-anchor="{anchor}"'
        self.items.append(
            f'<text x="{number(x)}" y="{number(y)}"{at}{cls}>{escape(text, quote=False)}</text>'
        )
        box = Box(left, y - 0.72 * size, left + width, y + 0.2 * size, text)
        self.texts.append(box)
        return box

    def upright(self, x: float, y: float, text: str) -> None:
        """``text`` turned to read upward, centred on ``y`` with its baseline at ``x``: a vertical axis's name."""
        half = measure(text) / 2
        self.glyphs[LABEL].update(text)
        self.items.append(
            f'<text transform="translate({number(x)} {number(y)}) rotate(-90)" text-anchor="middle">'
            f"{escape(text, quote=False)}</text>"
        )
        self.texts.append(Box(x - 0.72 * LABEL, y - half, x + 0.2 * LABEL, y + half, text))

    def rect(self, x: float, y: float, w: float, h: float, cls: str, rx: float = 0) -> None:
        corner = f' rx="{number(rx)}"' if rx else ""
        self.items.append(
            f'<rect x="{number(x)}" y="{number(y)}" width="{number(w)}" height="{number(h)}"{corner} class="{cls}"/>'
        )

    def circle(self, x: float, y: float, r: float, cls: str, extra: str = "") -> None:
        self.items.append(
            f'<circle cx="{number(x)}" cy="{number(y)}" r="{number(r)}" class="{cls}"{extra}/>'
        )

    def path(self, d: str, cls: str, *, width: float = 0, dash: str = "", extra: str = "") -> None:
        """A path; with ``width`` it is a line in the color of ``cls``."""
        stroke = f' stroke-width="{number(width)}"' if width else ""
        dashes = f' stroke-dasharray="{dash}"' if dash else ""
        name = f"{cls}-line" if width else cls
        self.items.append(f'<path d="{d}" class="{name}"{stroke}{dashes}{extra}/>')

    def line(
        self,
        points: list[tuple[float, float]],
        cls: str = "ink",
        *,
        width: float = 1,
        dash: str = "",
    ) -> None:
        self.segments += itertools.pairwise(points)
        d = "M" + "L".join(f"{number(x)} {number(y)}" for x, y in points)
        self.path(d, cls, width=width, dash=dash)

    def moment(self, x: float, top: float, foot: float) -> None:
        """A dotted line down the figure at one moment, open where text already stands."""
        for box in sorted(self.texts, key=lambda box: box.y0):
            if box.crossed((x, top), (x, foot)):
                self.line([(x, top), (x, box.y0 - 2)], dash="2 3")
                top = box.y1 + 2
        self.line([(x, top), (x, foot)], dash="2 3")

    def arrow(
        self, points: list[tuple[float, float]], cls: str = "ink", *, width: float = 1.4
    ) -> None:
        """A line that ends in a small solid head at its last point."""
        (ax, ay), (bx, by) = points[-2], points[-1]
        length = math.hypot(bx - ax, by - ay)
        ux, uy, head, half = (bx - ax) / length, (by - ay) / length, 7.0, 3.1
        base = (bx - ux * head, by - uy * head)
        self.line([*points[:-1], (bx - ux * head * 0.6, by - uy * head * 0.6)], cls, width=width)
        corners = [
            (bx, by),
            (base[0] - uy * half, base[1] + ux * half),
            (base[0] + uy * half, base[1] - ux * half),
        ]
        self.path("M" + "L".join(f"{number(x)} {number(y)}" for x, y in corners) + "Z", cls)

    def disc(self, x: float, y: float, step: int) -> None:
        """A step's number, white on a small ink disc."""
        self.circle(x, y, 9.5, "ink")
        self.glyphs[LABEL].add(str(step))
        self.items.append(
            f'<text x="{number(x)}" y="{number(y + 5.2)}" text-anchor="middle" style="fill:var(--page)">{step}</text>'
        )

    def check(self) -> None:
        """Refuse text that leaves the page, touches other text or has a line through it."""
        for box in self.texts:
            if box.x0 < 0 or box.y0 < 0 or box.x1 > self.width or box.y1 > self.height:
                raise ValueError(f"{self.title}: {box.text!r} leaves the page: {box}")
        for one, other in itertools.combinations(self.texts, 2):
            if one.overlaps(other):
                raise ValueError(f"{self.title}: {one.text!r} touches {other.text!r}")
        for box, (a, b) in itertools.product(self.texts, self.segments):
            if box.crossed(a, b):
                raise ValueError(f"{self.title}: a line from {a} to {b} runs through {box.text!r}")

    def svg(self) -> str:
        self.height = max(self.height, *(box.y1 + 6 for box in self.texts))
        self.check()
        width, height = number(self.width), number(self.height)
        faces = "".join(
            _face(size, "".join(sorted(used))) for size, used in self.glyphs.items() if used
        )
        return "\n".join(
            [
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
                f'<title id="t">{escape(self.title, quote=False)}</title>',
                f'<desc id="d">{escape(self.description, quote=False)}</desc>',
                f"<style>{faces}{_css()}{''.join(self.styles)}</style>",
                f'<rect class="page" width="{width}" height="{height}"/>',
                *self.items,
                "</svg>\n",
            ]
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.svg())
        return path


def _face(size: int, chars: str) -> str:
    """The font's glyphs for ``chars`` as a style rule."""
    name, file = FACES[size]
    options = subset.Options()
    options.flavor, options.hinting, options.recalc_timestamp = "woff", False, False
    options.layout_features, options.name_IDs = [], [0, 13]
    font = TTFont(FONTS / file, recalcTimestamp=False)
    subsetter = subset.Subsetter(options)
    subsetter.populate(text=chars)
    subsetter.subset(font)
    font.flavor = "woff"
    buffer = io.BytesIO()
    font.save(buffer)
    data = base64.b64encode(buffer.getvalue()).decode()
    return f"@font-face{{font-family:{name};src:url(data:font/woff;base64,{data})}}"
