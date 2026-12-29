"""The architecture's two figures: the parts of a talk on a Mac, and the service with its hosts.

Every part carries a small picture in the method figure's own terms: speech as a recording, KV cache as rows of blocks,
work as steps.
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


def speech(canvas: Canvas, x: float, y: float, count: int, cls: str, tall: float = 9) -> None:
    """A recording of ``count`` bars from ``x``, around ``y``."""
    for k in range(count):
        half = 1.2 + tall * abs(math.sin(k * 0.62 + 0.4)) * min(1, (k + 1) / 4, (count - k) / 4)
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
    elif name == "Qwen3.5-9B":
        for k, width in enumerate((74, 56, 66, 32)):
            canvas.rect(x - 37, y - 11 + 6 * k, width, 3, "gray", rx=1)
        canvas.rect(x - 1, y + 6, 7, 5, "dark")
    elif name == "KV cache":
        rows(canvas, x, y, 84, "aacaa")
    elif name == "CPU tier":
        rows(canvas, x, y, 84, "aaaaa")
    elif name == "You":
        speech(canvas, x - 32, y, 18, "dark")
    elif name == "Page":
        outline(canvas, x - 34, y - 14, 68, 28, "page", "blue", 3)
        speech(canvas, x - 26, y, 6, "dark")
        speech(canvas, x + 4, y, 6, "green")
    elif name == "Line":  # both at once
        speech(canvas, x - 40, y - 8, 17, "dark", 6)
        speech(canvas, x - 20, y + 8, 17, "green", 6)
    elif name == "Voice model":
        speech(canvas, x - 32, y, 18, "green")
    elif name == "Desk":
        outline(canvas, x - 17, y - 15, 34, 30, "page", "blue", 2)
        for k, width in enumerate((22, 16, 22, 12)):
            canvas.rect(x - 11, y - 9 + 6 * k, width, 2, "gray")
    elif name == "Claude Code":
        outline(canvas, x - 22, y - 12, 44, 24, "page", "gray", 3)
        canvas.line([(x - 15, y - 5), (x - 10, y), (x - 15, y + 5)], "dark", width=1.5)
        canvas.line([(x - 5, y + 5), (x + 5, y + 5)], "dark", width=1.5)
    elif name == "Floor":  # what has started goes on, and what has not waits
        canvas.rect(x - 1, y - 14, 2.4, 28, "blue")
        for k in range(2):
            canvas.rect(x + 8 + 20 * k, y - 4, 17, 8, "gray", rx=1)
        canvas.rect(x - 40, y - 4, 32, 8, "gray-soft", rx=1)
    elif name == "Repository":
        for k, (indent, width) in enumerate(((0, 30), (9, 34), (9, 24), (0, 26))):
            canvas.rect(x - 24 + indent, y - 11 + 7 * k, width, 2.6, "gray")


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


TALK = (
    ("You", "Page", "Line", "Voice model"),
    ("Repository", "Floor", "Claude Code", "Desk"),
)
"""The conversation, and under each of its parts the one of the work that answers to it."""
OURS = ("Page", "Line", "Floor", "Desk")


def talk(narrow: bool) -> Canvas:
    """The talk's parts as a grid of two by four, on its side for a phone."""
    canvas = Canvas(
        narrow,
        "The parts of a talk",
        "Your voice goes from the page over the line to the voice model, and the model's voice comes back the same way "
        "while you speak. The line hands your words on to Claude Code, written down. What Claude Code does is noted on "
        "the desk, whose sheet tells the voice model how the work stands. Between Claude Code and the repository "
        "stands the floor, where an action waits while you speak. With --local, the line and Claude Code both "
        "reach the gateway. Its scheduler pauses prompt processing for speech on the Mac's GPU.",
    )
    entries = [Entry("your words", "dark"), Entry("the voice", "green"), Entry("the work", "gray")]
    last = key(canvas, 6, 16, entries)
    w, h = (140.0, 72.0) if narrow else (148.0, 72.0)
    top = last + 18
    along, across = (
        (h + 46, 374 - 2 * w - 6 + w) if narrow else ((canvas.width - 12 - w) / 3, h + 56)
    )

    def corner(row: int, column: int) -> tuple[float, float]:
        if narrow:
            return 6 + row * across, top + column * along
        return 6 + column * along, top + row * across

    for row, names in enumerate(TALK):
        for column, name in enumerate(names):
            cls = "blue" if name in OURS else "green" if name == "Voice model" else "gray"
            part(canvas, name, *corner(row, column), w, cls)

    def arrow(
        a: tuple[int, int], b: tuple[int, int], cls: str, off: float = 0, text: str = ""
    ) -> None:
        """From one part of the grid to its neighbour, ``off`` the line between their middles."""
        (ax, ay), (bx, by) = corner(*a), corner(*b)
        if ax == bx:  # one above the other
            x, down = ax + w / 2 + off, by > ay
            canvas.arrow(
                [(x, ay + (h + 2 if down else -2)), (x, by + (-2 if down else h + 2))],
                cls,
                width=1.8,
            )
            if text:
                canvas.text(x + 9, (ay + by + h) / 2 + 5, text)
        else:
            y, right = ay + h / 2 + off, bx > ax
            canvas.arrow(
                [(ax + (w + 2 if right else -2), y), (bx + (-2 if right else w + 2), y)],
                cls,
                width=1.8,
            )
            if text:
                canvas.text((ax + bx + w) / 2, y - 8, text, anchor="middle")

    for column in range(3):
        arrow((0, column), (0, column + 1), "dark", -9)
        arrow((0, column + 1), (0, column), "green", 9)
    arrow((0, 2), (1, 2), "dark", 0, "" if narrow else "written down")
    arrow((1, 2), (1, 3), "gray")
    arrow((1, 3), (0, 3), "gray", 0, "" if narrow else "the sheet")
    arrow((1, 2), (1, 1), "gray")
    arrow((1, 1), (1, 0), "gray")
    # The two inputs have the same destinations as in the service figure below.
    node = corner(1, 3)[1] + h + 24
    depth = 232 if narrow else 126
    host(canvas, 6, node, canvas.width - 12, depth, "With --local, both models share the Mac's GPU")
    y = node + 38
    gateway = 216 if narrow else 246
    part(canvas, "Gateway", gateway, y, w)
    for label, at, cls in [
        ("Speech on the line", y + 21, "green"),
        ("Agent prompt", y + 51, "gray"),
    ]:
        canvas.text(22, at + 5, label)
        canvas.arrow([(156, at), (gateway - 2, at)], cls, width=1.8)
    if narrow:
        part(canvas, "Scheduler", gateway, y + 106, w, "blue")
        part(canvas, "Qwen3.5-9B", 24, y + 106, w)
        for x, cls in [(276, "green"), (296, "gray")]:
            canvas.arrow([(x, y + h + 2), (x, y + 104)], cls, width=1.8)
        canvas.arrow([(gateway - 2, y + 142), (24 + w + 2, y + 142)], "gray", width=1.8)
    else:
        part(canvas, "Scheduler", 486, y, w, "blue")
        part(canvas, "Qwen3.5-9B", 712, y, w)
        for at, cls in [(y + 21, "green"), (y + 51, "gray")]:
            canvas.arrow([(gateway + w + 2, at), (484, at)], cls, width=1.8)
        canvas.arrow([(488 + w, y + 36), (710, y + 36)], "gray", width=1.8)
    canvas.height = node + depth + 8
    return canvas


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
