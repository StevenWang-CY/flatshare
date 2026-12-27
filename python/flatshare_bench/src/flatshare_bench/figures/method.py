"""The method's figure: one voice turn beside coding agents, on vLLM and on Flatshare.

Both halves draw the same moment on one time axis: the call as the caller hears it, the KV cache as a map of who holds
which of its blocks, the CPU tier's copies, and the engine's steps, each as long as it takes. Nothing in it is measured.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .canvas import Canvas, number
from .plot import Entry, key

SPAN = 24.0
"""The figure's length, in units of its own time."""
SPOKEN, ARRIVES = 3.0, 3.6
"""When the caller stops, and when the turn reaches the engine."""
LONG, SHORT = 1.6, 0.5
"""A step with agents' prefill in it, and one without."""
SENTENCE = 4
"""The steps that the reply's first sentence takes, on either engine."""
BLOCK, SEAM = 5.4, 1.4
"""A KV block's height, a row of the map with the seam under it, and the seam."""
HOLDERS = {"A": (0, 6), "B": (6, 5), "C": (11, 5)}
"""The agents' first block and their count, of the map's sixteen."""
POOL = 16 * BLOCK + 2 * 3


@dataclass(frozen=True)
class Page:
    """Where time runs on the page, and where the rows' names stand (none on a phone)."""

    canvas: Canvas
    x: float
    scale: float
    names: list[str] = field(default_factory=list)
    """The rows' names as they are drawn: the playing figure shows them from its start."""

    def at(self, time: float) -> float:
        return self.x + time * self.scale

    def name(self, x: float, y: float, text: str, *, size: int = 15, anchor: str = "start") -> None:
        self.canvas.text(x, y, text, size=size, anchor=anchor)
        self.names.append(self.canvas.items[-1])

    def speech(self, start: float, end: float, y: float, cls: str, seed: int) -> None:
        """Speech from ``start`` to ``end``: the bars of a recording around ``y``."""
        first, pitch = self.at(start), 3.4
        count = int((self.at(end) - first) / pitch)
        for k in range(count):
            place = k / count
            loud = abs(math.sin(place * math.pi * (3.2 + seed % 2))) ** 0.7
            grain = 0.45 + 0.55 * abs(math.sin(k * 12.9898 + seed * 78.233))
            half = max(1.1, 13 * loud * grain * min(1, 6 * place, 6 * (1 - place)))
            self.canvas.rect(first + k * pitch, y - half, 2, 2 * half, cls, rx=1)

    def blocks(self, start: float, end: float, y: float, first: int, count: int, cls: str) -> None:
        """``count`` blocks from row ``first`` of the map at ``y``, held from ``start`` to ``end``."""
        x0, x1 = self.at(start) + 0.6, self.at(end) - 0.6
        rows = [
            y + row * BLOCK + 3 * ((row >= 6) + (row >= 11)) for row in range(first, first + count)
        ]
        self.canvas.path(
            "".join(
                f"M{number(x0)} {number(row)}H{number(x1)}v{number(BLOCK - SEAM)}H{number(x0)}Z"
                for row in rows
            ),
            cls,
        )

    def step(self, start: float, y: float, height: float, pieces: list[tuple[float, str]]) -> float:
        """An engine step, as long as its ``pieces``, each a length and what it computes; returns its end."""
        x0, x1 = self.at(start) + 0.6, self.at(start + sum(length for length, _ in pieces)) - 0.6
        for length, cls in pieces:
            edge = min(x1, x0 + length * self.scale)
            self.canvas.rect(x0, y, edge - x0, height, cls)
            x0 = edge
        return start + sum(length for length, _ in pieces)


PLAY = 14
"""How long the playing figure takes from start to start, in s: under half of it moving, then still."""


def turn(narrow: bool, *, playing: bool = False) -> Canvas:
    """The two timelines, one above the other. ``playing``, time runs over them once every PLAY seconds."""
    canvas = Canvas(
        narrow,
        "One voice turn beside coding agents, on vLLM and on Flatshare",
        "Two timelines of the same voice turn. On vLLM the KV cache is full of three agents' blocks when the turn "
        "arrives, so the turn waits until agent C ends, and then every step of its reply also carries agents' prefill: "
        "the caller hears the reply after a long silence. On Flatshare the turn takes agent C's place at the next step "
        "(1), the steps of the reply's first sentence carry no agents' prefill and are short (2), and agent C's blocks "
        "come back from their copies in the CPU tier: the silence is a quarter as long.",
    )
    left = 24.0 if narrow else 104.0
    page = Page(canvas, left, (canvas.width - left - 6) / SPAN)
    last = key(
        canvas,
        6 if narrow else left,
        16,
        [
            Entry("caller", "dark", "block"),
            Entry("silence", "red", "limit"),
            Entry("the turn and its reply", "green", "block"),
            Entry("the agents' KV blocks", "gray-soft", "block"),
            Entry("agents' prefill", "gray", "block"),
        ],
    )
    foot = half(page, last + 22, ours=False, narrow=narrow)
    foot = half(page, foot + 30, ours=True, narrow=narrow)
    x = page.at(ARRIVES)
    canvas.moment(x, last + 14, foot + 14)
    canvas.arrow([(page.at(0), foot + 14), (page.at(SPAN), foot + 14)])
    canvas.text(page.at(SPAN), foot + 33, "time", anchor="end")
    canvas.text(max(x, 62), foot + 33, "the turn arrives", anchor="middle")
    if playing:
        top, width = last + 12, page.at(SPAN) - page.at(0)
        canvas.styles.append(
            ".cover,.now{opacity:0;transform-box:fill-box;transform-origin:100% 0}"
            f".cover{{animation:cover {PLAY}s linear infinite}}.now{{animation:now {PLAY}s linear infinite}}"
            "@keyframes cover{0%{opacity:1;transform:scaleX(1)}45%{opacity:1;transform:scaleX(0)}46%{opacity:0}}"
            f"@keyframes now{{0%{{opacity:1;transform:translateX(0)}}45%{{opacity:1;transform:translateX({number(width)}px)}}"
            "46%{opacity:0}}"
            "@media(prefers-reduced-motion:reduce){.cover,.now{animation:none}}"
        )
        for name in page.names:
            canvas.items.remove(name)
        canvas.rect(page.at(0) - 1, top, width + 2, foot + 8 - top, "page cover")
        canvas.rect(page.at(0) - 0.6, top, 1.2, foot + 8 - top, "ink now")
        canvas.items += page.names
    return canvas


def half(page: Page, y: float, *, ours: bool, narrow: bool) -> float:
    """One engine's timeline from ``y`` down; returns its foot."""
    canvas = page.canvas
    page.name(6, y + (10 if narrow else 19), "Flatshare" if ours else "vLLM", size=16)
    y += 18 if narrow else 0
    admitted, step, back = (4.0, SHORT, 8.4) if ours else (11.2, LONG, SPAN)
    spoken = admitted + SENTENCE * step
    reply, middle = spoken + 0.9, y + 14
    page.speech(0, SPOKEN, middle, "dark", 3)
    canvas.line(
        [(page.at(SPOKEN + 0.15), middle), (page.at(reply - 0.15), middle)], "red", width=1.5
    )
    page.speech(reply, reply + 5.2, middle, "green", 4)

    pool = y + (50 if narrow else 38)
    tier = pool + POOL + (28 if narrow else 24)
    steps, tall = tier + 3 * BLOCK + (24 if narrow else 12), 18.0
    for top, height, name in (
        (pool, POOL, "KV cache"),
        (tier, 3 * BLOCK - SEAM, "CPU tier"),
        (steps, tall, "Steps"),
    ):
        page.name(page.x if narrow else 6, top - 7 if narrow else top + height / 2 + 5, name)
    for k, (name, (first, count)) in enumerate(HOLDERS.items()):
        middle = pool + (first + count / 2) * BLOCK + 3 * k
        page.name(page.x - 7, middle + 4.5, name, anchor="end")
        page.blocks(0, admitted if name == "C" else SPAN, pool, first, count, "gray-soft")
    page.blocks(admitted, back, pool, 11, 2, "green")
    if ours:
        page.blocks(back, SPAN, pool, 11, 5, "gray-soft")
    else:
        page.blocks(admitted + 0.8, SPAN, pool, 13, 3, "gray-soft")
        canvas.text(page.at(admitted), pool + POOL + 13, "C ends, D starts")
    page.blocks(0, SPAN, tier, 0, 3, "gray-soft")

    at = (admitted % LONG) - LONG
    while at < SPAN - 0.05:
        if admitted - 0.01 < at < spoken - 0.01:
            pieces = [(SHORT, "green")] if ours else [(LONG - 0.3, "gray"), (0.3, "green")]
            at = page.step(at, steps, tall, pieces)
        else:
            start, end = max(at, 0), min(at + LONG, SPAN)
            page.step(start, steps, tall, [(end - start, "gray")])
            at += LONG
    if not ours:
        return steps + tall
    x = page.at(back) + 9
    canvas.arrow([(x, tier - 2), (x, pool + POOL + 1)])
    canvas.disc(page.at(admitted) + 14, pool + POOL - 7.5, 1)
    canvas.disc((page.at(admitted) + page.at(spoken)) / 2, steps + tall + 14, 2)
    canvas.text(x + 9, tier - 8, "C loads back")
    return steps + tall + 16
