"""The architecture's figure: who talks to whom, on which host, and where the scheduler sits.

Every part carries a small picture in the method figure's own terms: speech as a recording, KV cache as rows of blocks,
the engine's work as steps.
"""

from __future__ import annotations

import math

from .canvas import Canvas
from .plot import Entry, key


def outline(
    canvas: Canvas, x: float, y: float, w: float, h: float, fill: str, edge: str, rx: float
) -> None:
    canvas.rect(x, y, w, h, fill, rx=rx)
    canvas.items[-1] = canvas.items[-1].replace(
        "/>", f' style="stroke:var(--{edge});stroke-width:1.2"/>'
    )


def speech(canvas: Canvas, x: float, y: float, count: int, cls: str) -> None:
    """A recording of ``count`` bars from ``x``, around ``y``."""
    for k in range(count):
        half = 1.2 + 9 * abs(math.sin(k * 0.62 + 0.4)) * min(1, (k + 1) / 4, (count - k) / 4)
        canvas.rect(x + 3.6 * k, y - half, 2.1, 2 * half, cls, rx=1)


def rows(canvas: Canvas, x: float, y: float, w: float, colors: str) -> None:
    """Rows of KV blocks around ``y``, one for each letter: ``a`` an agent's, ``c`` a call's."""
    for k, owner in enumerate(colors):
        top = y + 5.4 * (k - len(colors) / 2) + 0.7
        canvas.rect(x - w / 2, top, w, 4, "green" if owner == "c" else "gray-soft")


def picture(canvas: Canvas, name: str, x: float, y: float) -> None:
    """The picture of the part ``name``, centred on ``x`` and ``y``."""
    if name == "Callers":
        speech(canvas, x - 32, y, 18, "dark")
    elif name == "Voice worker":
        speech(canvas, x - 42, y, 10, "dark")
        speech(canvas, x + 6, y, 10, "green")
    elif name == "Speech models":
        speech(canvas, x - 42, y, 10, "dark")
        for k, width in enumerate((34, 26, 30)):
            canvas.rect(x + 8, y - 7.5 + 6 * k, width, 3, "gray")
    elif name == "Coding agents":
        outline(canvas, x - 22, y - 12, 44, 24, "page", "gray", 3)
        canvas.line([(x - 15, y - 5), (x - 10, y), (x - 15, y + 5)], "dark", width=1.5)
        canvas.line([(x - 5, y + 5), (x + 5, y + 5)], "dark", width=1.5)
    elif name == "Gateway":
        canvas.rect(x - 34, y - 10, 24, 6, "green", rx=1)
        for k in range(3):
            canvas.rect(x - 34 + 25 * k, y + 3, 22, 6, "gray", rx=1)
        canvas.rect(x + 42, y - 12, 2, 24, "dark")
    elif name == "Scheduler":
        at = x - 45
        for width, cls in ((24, "gray"), *[(7, "green")] * 5, (30, "gray")):
            canvas.rect(at, y - 8, width - 1.2, 16, cls)
            at += width
    elif name == "KV cache":
        rows(canvas, x, y, 84, "aacaa")
    elif name == "CPU tier":
        rows(canvas, x, y, 84, "aaaaa")


def part(canvas: Canvas, name: str, x: float, y: float, w: float, cls: str = "gray") -> None:
    """A program: a pale box in its color's outline, with its picture above its name."""
    outline(canvas, x, y, w, 72, f"{cls}-pale", cls, 5)
    picture(canvas, name, x + w / 2, y + 25)
    canvas.text(x + w / 2, y + 60, name, anchor="middle")


def host(canvas: Canvas, x: float, y: float, w: float, h: float, name: str = "") -> None:
    """A machine: a hairline frame with its name inside its upper left corner."""
    outline(canvas, x, y, w, h, "page", "gray-soft", 8)
    if name:
        canvas.text(x + 14, y + 23, name)


def architecture(narrow: bool) -> Canvas:
    canvas = Canvas(
        narrow,
        "The parts of Flatshare and how a request travels",
        "Callers talk to the voice worker over LiveKit. The worker sends speech to the speech models and the turn to the "
        "gateway, and the coding agents send their requests to the gateway. The gateway gives each request its priority "
        "and sends it to the engine on a GPU node, whose scheduler is Flatshare's. The engine holds the KV cache on the "
        "GPU and its copies in the CPU tier. A second GPU node is the warm spare.",
    )
    last = key(canvas, 6, 16, [Entry("a call", "green"), Entry("an agent's request", "gray")])
    if narrow:
        top = last + 18
        node = top + 262
        host(canvas, 6, top + 98, 368, 128)
        canvas.text(108, top + 213, "Control host")
        host(canvas, 18, node + 12, 356, 300)
        host(canvas, 6, node, 356, 300)
        canvas.text(20, node + 266, "GPU node,")
        canvas.text(20, node + 286, "with a warm spare")
        part(canvas, "Callers", 18, top, 156, "green")
        part(canvas, "Coding agents", 206, top, 156)
        part(canvas, "Voice worker", 18, top + 116, 156, "green")
        part(canvas, "Gateway", 206, top + 116, 156)
        part(canvas, "Speech models", 18, node + 18, 150, "green")
        part(canvas, "Scheduler", 200, node + 18, 150, "blue")
        part(canvas, "KV cache", 200, node + 116, 150)
        part(canvas, "CPU tier", 200, node + 214, 150)
        canvas.arrow([(96, top + 73), (96, top + 115)], "green", width=1.8)
        canvas.arrow([(284, top + 73), (284, top + 115)], "gray", width=1.8)
        canvas.arrow([(175, top + 152), (205, top + 152)], "green", width=1.8)
        canvas.arrow([(93, top + 189), (93, node + 17)], "green", width=1.8)
        canvas.arrow([(262, top + 189), (262, node + 17)], "green", width=1.8)
        canvas.arrow([(288, top + 189), (288, node + 17)], "gray", width=1.8)
        canvas.arrow([(275, node + 91), (275, node + 115)], "ink")
        canvas.arrow([(262, node + 189), (262, node + 213)], "ink")
        canvas.arrow([(288, node + 213), (288, node + 189)], "ink")
        canvas.height = node + 318
        return canvas
    top = last + 20
    upper, lower = top + 36, top + 146
    host(canvas, 196, top, 200, 236, "Control host")
    host(canvas, 480, top + 12, 394, 236)
    host(canvas, 468, top, 394, 236, "GPU node, with a warm spare")
    part(canvas, "Callers", 6, upper, 132, "green")
    part(canvas, "Coding agents", 6, lower, 132)
    part(canvas, "Voice worker", 214, upper, 164, "green")
    part(canvas, "Gateway", 214, lower, 164)
    part(canvas, "Speech models", 486, upper, 158, "green")
    part(canvas, "Scheduler", 486, lower, 158, "blue")
    part(canvas, "CPU tier", 706, upper, 138)
    part(canvas, "KV cache", 706, lower, 138)
    canvas.arrow([(139, upper + 36), (213, upper + 36)], "green", width=1.8)
    canvas.arrow([(379, upper + 36), (485, upper + 36)], "green", width=1.8)
    canvas.arrow([(296, upper + 73), (296, lower - 1)], "green", width=1.8)
    canvas.arrow([(139, lower + 36), (213, lower + 36)], "gray", width=1.8)
    canvas.arrow([(379, lower + 27), (485, lower + 27)], "green", width=1.8)
    canvas.arrow([(379, lower + 45), (485, lower + 45)], "gray", width=1.8)
    canvas.arrow([(645, lower + 36), (705, lower + 36)], "ink")
    canvas.arrow([(763, lower - 1), (763, upper + 73)], "ink")
    canvas.arrow([(787, upper + 73), (787, lower - 1)], "ink")
    canvas.height = top + 254
    return canvas
