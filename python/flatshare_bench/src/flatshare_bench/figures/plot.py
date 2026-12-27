"""A plot on a :class:`~.canvas.Canvas`: two scales, two axes, and the marks drawn between them."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from .canvas import LABEL, NARROW, TITLE, WIDE, Canvas, measure, number

TICK = 4
MARKERS = ("circle", "square", "diamond", "triangle")


@dataclass(frozen=True)
class Scale:
    """Values onto a stretch of the page, with the ticks that name some of them."""

    low: float
    high: float
    ticks: Sequence[float] = ()
    log: bool = False
    names: Callable[[float], str] = lambda value: f"{value:g}"

    def at(self, value: float) -> float:
        """Where ``value`` stands between the ends, from 0 to 1."""
        if self.log:
            low, high, value = math.log(self.low), math.log(self.high), math.log(value)
        else:
            low, high = self.low, self.high
        return (value - low) / (high - low)


@dataclass
class Plot:
    """The area of a plot: ``x`` and ``y`` are its upper left corner, without its ticks and names.

    ``title`` stands above it, ``side`` names the vertical axis and ``foot`` the horizontal one.
    """

    canvas: Canvas
    x: float
    y: float
    width: float
    height: float
    across: Scale
    up: Scale
    title: str = ""
    side: str = ""
    foot: str = ""
    guides: bool = True
    left: float = field(init=False, default=0)

    def __post_init__(self) -> None:
        canvas, bottom, right = self.canvas, self.y + self.height, self.x + self.width
        names = [self.up.names(tick) for tick in self.up.ticks]
        self.left = self.x - max((measure(name) for name in names), default=0) - TICK - 5
        for tick, name in zip(self.up.ticks, names, strict=True):
            y = self.py(tick)
            if self.guides and tick != self.up.low:
                canvas.line([(self.x, y), (right, y)], "rule")
            canvas.line([(self.x - TICK, y), (self.x, y)])
            canvas.text(self.x - TICK - 5, y + 5, name, anchor="end")
        for tick in self.across.ticks:
            x = self.px(tick)
            canvas.line([(x, bottom), (x, bottom + TICK)])
            canvas.text(x, bottom + TICK + 15, self.across.names(tick), anchor="middle")
        canvas.line([(self.x, self.y), (self.x, bottom), (right, bottom)])
        if self.title:
            canvas.text(
                self.x + self.width / 2, self.y - 13, self.title, size=TITLE, anchor="middle"
            )
        if self.side:
            canvas.upright(self.left - 9, self.y + self.height / 2, self.side)
        if self.foot:
            canvas.text(self.x + self.width / 2, bottom + 41, self.foot, anchor="middle")

    def px(self, value: float) -> float:
        return self.x + self.across.at(value) * self.width

    def py(self, value: float) -> float:
        return self.y + self.height - self.up.at(value) * self.height

    def line(
        self, points: Iterable[tuple[float, float]], cls: str, *, width: float = 2, dash: str = ""
    ) -> None:
        self.canvas.line([(self.px(x), self.py(y)) for x, y in points], cls, width=width, dash=dash)

    def rise(self, values: Iterable[float], cls: str, *, width: float = 2, dash: str = "") -> None:
        """The share of ``values`` at or below each value, as a staircase from 0 to 1."""
        ordered, points = sorted(values), []
        for k, value in enumerate(ordered):
            points += [(value, k / len(ordered)), (value, (k + 1) / len(ordered))]
        low, high = self.across.low, self.across.high
        inside = [(min(max(x, low), high), y) for x, y in [(low, 0.0), *points, (high, 1.0)]]
        self.line(inside, cls, width=width, dash=dash)

    def dot(
        self,
        x: float,
        y: float,
        cls: str,
        *,
        r: float = 4.5,
        marker: str = "circle",
        hollow: bool = False,
    ) -> None:
        mark(self.canvas, self.px(x), self.py(y), cls, r=r, marker=marker, hollow=hollow)

    def bar(self, x0: float, x1: float, low: float, high: float, cls: str) -> None:
        """A bar over the horizontal pixels from ``x0`` to ``x1``, from ``low`` to ``high`` on the vertical axis."""
        top, foot = self.py(high), self.py(low)
        self.canvas.rect(x0, top, x1 - x0, foot - top, cls)

    def limit(self, value: float, *, vertical: bool = True) -> None:
        """The latency objective: a red line across the plot."""
        if vertical:
            ends = [(self.px(value), self.y), (self.px(value), self.y + self.height)]
        else:
            ends = [(self.x, self.py(value)), (self.x + self.width, self.py(value))]
        self.canvas.line(ends, "red", width=1.5)


def mark(
    canvas: Canvas,
    x: float,
    y: float,
    cls: str,
    *,
    r: float = 4.5,
    marker: str = "circle",
    hollow: bool = False,
) -> None:
    """A point: filled with a thin edge of the page's color, or ``hollow``, an outline on the page."""
    edge = (
        f' style="fill:var(--page);stroke:var(--{cls});stroke-width:1.6"'
        if hollow
        else ' style="stroke:var(--page);stroke-width:1"'
    )
    if marker == "circle":
        canvas.circle(x, y, r, cls, edge)
        return
    reach = {"square": 0.88, "diamond": 1.25, "triangle": 1.2}[marker] * r
    corners = {
        "square": [(-reach, -reach), (reach, -reach), (reach, reach), (-reach, reach)],
        "diamond": [(0, -reach), (reach, 0), (0, reach), (-reach, 0)],
        "triangle": [(0, -reach), (reach * 0.95, reach * 0.72), (-reach * 0.95, reach * 0.72)],
    }[marker]
    d = "M" + "L".join(f"{number(x + dx)} {number(y + dy)}" for dx, dy in corners) + "Z"
    canvas.path(d, cls, extra=edge)


@dataclass(frozen=True)
class Entry:
    """A key's entry: what is drawn, and its name."""

    name: str
    cls: str
    kind: str = "line"
    """``line``, ``dash``, ``block``, ``limit`` or one of MARKERS; ``hollow-`` before a marker leaves it open."""


def key(canvas: Canvas, x: float, y: float, entries: Sequence[Entry], *, right: float = 0) -> float:
    """A row of ``entries`` from ``x`` with their baseline at ``y``, wrapped before ``right``; returns the last baseline."""
    start, right = x, right or canvas.width - 4
    lines = {"line", "dash", "limit"}
    marker_width = 22 if any(entry.kind in lines for entry in entries) else 14
    for entry in entries:
        sample = 22 if entry.kind in lines else 14 if entry.kind == "block" else marker_width
        width = sample + 7 + measure(entry.name)
        if x > start and x + width > right:
            x, y = start, y + 22
        middle = y - 5
        if entry.kind == "block":
            canvas.rect(x, y - 11, 14, 12, entry.cls)
        elif entry.kind in lines:
            width_of = 1.5 if entry.kind == "limit" else 2.2
            dash = "5 3" if entry.kind == "dash" else ""
            canvas.line([(x, middle), (x + sample, middle)], entry.cls, width=width_of, dash=dash)
        else:
            hollow = entry.kind.startswith("hollow-")
            marker = entry.kind.removeprefix("hollow-")
            mark(canvas, x + sample / 2, middle, entry.cls, marker=marker, hollow=hollow)
        canvas.text(x + sample + 7, y, entry.name)
        x += width + 22
    return y


def places(
    narrow: bool,
    count: int,
    *,
    top: float,
    height: float,
    left: float = 62,
    gap: float = 40,
    pitch: float = 0,
) -> list[tuple[float, float, float, float]]:
    """Where ``count`` plots stand, each as its left, top, width and height: side by side on a page, ``gap`` apart, and
    one under the other on a phone, ``pitch`` apart."""
    if narrow:
        pitch = pitch or height + 92
        return [(left, top + k * pitch, NARROW - left - 12, height) for k in range(count)]
    width = (WIDE - left - 12 - gap * (count - 1)) / count
    return [(left + k * (width + gap), top, width, height) for k in range(count)]


__all__ = ["LABEL", "MARKERS", "Entry", "Plot", "Scale", "key", "mark", "places"]
