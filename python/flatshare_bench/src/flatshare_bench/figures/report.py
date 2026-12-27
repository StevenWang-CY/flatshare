"""The technical report's data figures, each drawn for a page and for a phone.

``python -m flatshare_bench.figures DIR`` writes them; :mod:`.data` reads what they plot.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

from . import data
from .canvas import Canvas
from .plot import Entry, Plot, Scale, key, places

TUNED = "w5-disc-frozen-s24"
RESUBMIT = "w5-disc-a8c-resubmit-s24"
KV_ONLY = "w5-disc-pr-a-s24"
RULES = "w5-disc-pr-ab48-s24"
SHORT_STEPS = "sweep-disc-pr-ab48-b256-t0-s24"
EARLY_START = "opt-disc-ret-s24"
HELD_DECODES = "opt-disc-hold-s24"
RELEASE = "queue-disc-s24"
"""The configurations by the names of their arm files, beside 24 agent sessions."""

SHARE = Scale(0, 1, (0, 0.25, 0.5, 0.75, 1), names=lambda share: f"{100 * share:g}")


def thousands(value: float) -> str:
    return f"{value / 1000:g}"


OTHERS = {
    (data.MAIN, RESUBMIT): "triangle",
    (data.CAPS, "sweep-disc-frozen-cap1-s24"): "triangle",
    (data.SCREEN, "disc-a6-cap2-s24"): "triangle",
    (data.SCREEN, "disc-a6-cap8-s24"): "triangle",
    (data.SCREEN, "disc-a6-reserve2048-s24"): "triangle",
    (data.SCREEN, "disc-a8a-flow-s24"): "triangle",
    (data.SCREEN, "disc-a8b-smg-s24"): "triangle",
    (data.SCREEN, "disc-a9-gateway-only-s24"): "triangle",
    (data.SCREEN, "disc-a4-b1024-t0-s24"): "circle",
    (data.SCREEN, "disc-a5-watermark10-s24"): "circle",
    (data.SCREEN, "disc-a7a-pr54530-s24"): "circle",
    (data.SCREEN, "disc-a7b-sglang-s24"): "square",
    (data.SCREEN, "disc-a7b-sglang-hicache-s24"): "square",
}
NAMED = {RESUBMIT: "abort and resubmit", "sweep-disc-frozen-cap1-s24": "one at a time"}
"""The two that come nearest to the calls' objective."""
"""What else an operator could deploy, marked by where it acts: vLLM's own settings (a circle), SGLang (a square), or a
gateway in front of vLLM (a triangle)."""

VERSIONS = (
    ("KV preemption", data.MAIN, KV_ONLY, "*"),
    ("held prefill", data.MAIN, RULES, "*"),
    ("short steps", data.STEPS, SHORT_STEPS, "*"),
    ("early start", data.EARLY_START, EARLY_START, "opt-r*"),
    ("every part", data.RELEASE, RELEASE, "env-r*"),
)
"""Flatshare as its parts were added."""


def _stand(record: str, found: Sequence[data.Run]) -> tuple[float, float]:
    """Where a configuration stands over its runs: the late share of all its replies, and its median rate."""
    replies = [len(run.replies) for run in found]
    shares = data.late_shares(record, found)
    late = sum(n * share for n, share in zip(replies, shares, strict=True)) / sum(replies)
    return late, statistics.median(run.tokens for run in found)


def configurations(narrow: bool) -> Canvas:
    """Every configuration's late replies against its agents' work, with Flatshare's own path."""
    canvas = Canvas(
        narrow,
        "Late replies and agent throughput of every configuration",
        "A scatter of configurations beside 24 agent sessions: the share of voice replies later than the latency "
        "objective, from 0 to 100%, against the agents' tokens a second, from 0 to 9,000. Tuned vLLM, its other "
        "settings, SGLang and most gateways lie at 85 to 98% late and 3,300 to 4,300 tokens a second. A gateway that "
        "admits one agents' request at a time lies at 69% late, and one that aborts them at 44%. Flatshare's versions "
        "run from 89% to 32, 15, 5 and at last 2% late, and the last one serves the agents 7,250 tokens a second.",
    )
    last = key(
        canvas,
        62,
        16,
        [
            Entry("vLLM (tuned)", "dark", "circle"),
            Entry("its other settings", "gray", "circle"),
            Entry("SGLang", "gray", "square"),
            Entry("a gateway", "gray", "triangle"),
            Entry("Flatshare", "blue", "circle"),
            Entry("at most 5% late", "red", "limit"),
        ],
    )
    [(x, y, width, height)] = places(narrow, 1, top=last + 16, height=300)
    plot = Plot(
        canvas,
        x,
        y,
        width,
        height,
        Scale(-0.012, 1.012, (0, 0.2, 0.4, 0.6, 0.8, 1), names=lambda share: f"{100 * share:g}"),
        Scale(0, 9000, range(0, 9001, 3000), names=thousands),
        "",
        "Agents' tokens/s, thousands",
        "Late replies, %",
    )
    plot.limit(0.05)
    for (record, point), shape in OTHERS.items():
        late, rate = _stand(record, data.runs(record, point))
        plot.dot(late, rate, "gray", r=5.5, marker=shape)
        if (name := NAMED.get(point)) and (point == RESUBMIT or not narrow):
            canvas.text(plot.px(late), plot.py(rate) - 14, name, anchor="middle")
    for k, (name, record, point, rounds) in enumerate(VERSIONS, 1):
        late, rate = _stand(record, data.runs(record, point, rounds))
        plot.dot(late, rate, "blue", r=5.5)
        x, y = plot.px(late), plot.py(rate)
        label = f"{k}" if narrow else f"{k} {name}"
        if k == len(VERSIONS):
            canvas.text(plot.px(0.05) + 9, y + 5, label)
        elif name == "early start":  # above its mark, clear of the limit and of the next label
            canvas.text(x + 6, y - 12, label)
        else:
            canvas.text(x, plot.py(2150), label, anchor="middle")
    plot.dot(*_stand(data.MAIN, data.runs(data.MAIN, TUNED)), "dark", r=5.5)
    return canvas


SESSIONS = (
    (
        "gray",
        data.STEPS,
        "rg-r[1-3]",
        {
            2: "rg-disc-frozen-s2",
            4: "rg-disc-frozen-s4",
            8: "rg-disc-frozen-s8",
            12: "rg-disc-frozen-s12",
            24: TUNED,
        },
    ),
    (
        "blue",
        data.RELEASE,
        "env-r*",
        {4: "opt-disc-hold-s4", 12: "queue-disc-s12", 24: RELEASE},
    ),
)
"""Tuned vLLM and Flatshare by the number of agent sessions, on the same three samples of the agents."""


def sessions(narrow: bool) -> Canvas:
    """How many agent sessions a card carries beside the calls."""
    canvas = Canvas(
        narrow,
        "Late replies and agent throughput by the number of agent sessions",
        "Two plots against the number of agent sessions beside two calls. With tuned vLLM the late replies grow from 2% "
        "at 2 sessions to 10% at 4, 39% at 8, 54% at 12 and 92% at 24, and the agents' tokens a second rise from 2,200 "
        "to 6,300 at 12 sessions and fall back to 3,400 at 24. With Flatshare 2% of the replies are late at 4, 12 and "
        "24 sessions, and the agents are served 3,300, 6,900 and 7,300 tokens a second.",
    )
    last = key(
        canvas,
        62,
        16,
        [
            Entry("vLLM (tuned)", "gray", "circle"),
            Entry("Flatshare", "blue", "circle"),
            Entry("at most 5% late", "red", "limit"),
        ],
    )
    spots = places(narrow, 2, top=last + 16, height=200, gap=74)
    across = Scale(0, 26, (2, 4, 8, 12, 24))
    # The axis starts below 0, so that the runs without a late reply stand clear of it.
    share = Scale(-0.04, 1, SHARE.ticks, names=SHARE.names)
    late = Plot(canvas, *spots[0], across, share, "", "Late replies, %", "Agent sessions")
    rate = Plot(
        canvas,
        *spots[1],
        across,
        Scale(0, 9000, range(0, 9001, 3000), names=thousands),
        "",
        "Agents' tokens/s, thousands",
        "Agent sessions",
    )
    late.limit(0.05, vertical=False)
    for cls, record, rounds, points in SESSIONS:
        path = []
        for count, point in points.items():
            found = data.runs(record, point, rounds)
            for run, share_late in zip(found, data.late_shares(record, found), strict=True):
                late.dot(count, share_late, f"{cls}-soft", r=3)
                rate.dot(count, run.tokens, f"{cls}-soft", r=3)
            path.append((count, *_stand(record, found)))
        # Flatshare's first point ran without the agents' queue: an open mark, and a dashed line from it.
        early = points[path[0][0]] == HELD_DECODES.replace("s24", "s4")
        for plot, line in (
            (late, [(count, part) for count, part, _ in path]),
            (rate, [(count, tokens) for count, _, tokens in path]),
        ):
            if early:
                plot.line(line[:2], cls, dash="5 4")
            plot.line(line[early:], cls)
            for k, spot in enumerate(line):
                plot.dot(*spot, cls, hollow=early and k == 0)
    return canvas


STAGES = (
    ("end of speech, transcript", "gray-soft", data.STAGES[:1]),
    ("wait for the first token", "red", data.STAGES[1:2]),
    ("rest of the first sentence", "red-soft", data.STAGES[2:3]),
    ("speech synthesis, transport", "gray", data.STAGES[3:]),
)
"""A turn's parts as the figures draw them: the two inside the language model in red, the rest in gray."""


def _bars(
    canvas: Canvas,
    last: float,
    left: float,
    seconds: float,
    foot: str,
    rows: Sequence[tuple[str, Sequence[data.Run]]],
    parts: Sequence[tuple[str, str, Sequence[str]]],
) -> None:
    """The mean turn of each of ``rows``, as a bar of its ``parts`` on an axis up to ``seconds``."""
    narrow = canvas.width < 500
    left, pitch = 12 if narrow else left, 50 if narrow else 36
    plot = Plot(
        canvas,
        left,
        last + 14,
        canvas.width - left - 14,
        pitch * len(rows),
        Scale(0, seconds, range(math.floor(seconds) + 1)),
        Scale(0, 1),
        "",
        "",
        foot,
        guides=False,
    )
    for k, (name, found) in enumerate(rows):
        top, at = plot.y + k * pitch + (22 if narrow else 7), 0.0
        if narrow:
            canvas.text(left + 6, top - 5, name)
        else:
            canvas.text(left - 10, top + (pitch - 14) / 2 + 5, name, anchor="end")
        spent = data.stages(found)
        times = [sum(spent[stage] for stage in stages) / 1000 for _, _, stages in parts]
        total = " + ".join(f"{t:.2f}" for t in times) if len(parts) == 2 else f"{sum(times):.2f}"
        canvas.text(
            plot.px(sum(times)) + 9, top + (pitch - (26 if narrow else 14)) / 2 + 5, f"{total} s"
        )
        for _, cls, stages in parts:
            x0 = plot.px(at)
            at += sum(spent[stage] for stage in stages) / 1000
            edge = 0.8 if x0 > plot.x else 0.5
            canvas.rect(x0 + edge, top, plot.px(at) - x0 - 0.8, pitch - (26 if narrow else 14), cls)


def stages(narrow: bool) -> Canvas:
    """Where the mean voice turn spends its time, from the end of the caller's speech to the reply's first sound."""
    canvas = Canvas(
        narrow,
        "Where a voice turn spends its time",
        "Three stacked bars of the mean voice turn, on an axis of seconds since the caller stopped speaking. The calls "
        "alone take 1.62 s, tuned vLLM 5.30 s and Flatshare 1.70 s. On vLLM the wait for the first token takes 2.81 s "
        "and the rest of the first sentence 1.07 s. The calls alone need 0.09 s and 0.22 s, and Flatshare 0.11 s and "
        "0.20 s. The other stages differ little.",
    )
    last = key(
        canvas, 6 if narrow else 14, 16, [Entry(name, cls, "block") for name, cls, _ in STAGES]
    )
    _bars(
        canvas,
        last,
        112,
        6.5 if narrow else 6,
        "Time since the caller stopped speaking, s",
        [
            ("Calls alone", data.runs(data.MAIN, data.VOICE[2])),
            ("vLLM (tuned)", data.runs(data.MAIN, TUNED)),
            ("Flatshare", data.runs(data.RELEASE, RELEASE, "env-r*")),
        ],
        STAGES,
    )
    return canvas


def waits(narrow: bool) -> Canvas:
    """What each of the first two rules takes off a turn's time inside the language model."""
    canvas = Canvas(
        narrow,
        "The two waits, and the rule that removes each",
        "Three stacked bars of a mean voice turn's time inside the language model. On tuned vLLM the first token takes "
        "2.81 s and the first sentence another 1.07 s. With KV preemption they take 0.78 and 1.21 s, and with held "
        "prefill as well 0.29 and 0.26 s.",
    )
    last = key(
        canvas,
        6 if narrow else 176,
        16,
        [Entry(name, cls, "block") for name, cls, _ in STAGES[1:3]],
    )
    _bars(
        canvas,
        last,
        176,
        5.7 if narrow else 4.6,
        "Time inside the language model, s",
        [
            ("vLLM (tuned)", data.runs(data.MAIN, TUNED)),
            ("with KV preemption", data.runs(data.MAIN, KV_ONLY)),
            ("with held prefill as well", data.runs(data.MAIN, RULES)),
        ],
        STAGES[1:3],
    )
    return canvas


def window(narrow: bool) -> Canvas:
    """How long the hold has to last: when a reply's tokens come, and the agents' work, by window."""
    canvas = Canvas(
        narrow,
        "How long the agents' prefill is held",
        "Two plots by the length of the window. The 95th percentile "
        "of the time to a reply's 40th token falls from 3.8 s with a window of 16 tokens to 1.0 s with 48, and stays "
        "there with 64, while the first token stays at 0.4 s. The agents' prompt tokens a second fall by 8% from a "
        "window of 16 to one of 48 and no further.",
    )
    found = data.windows()
    spots = places(narrow, 2, top=30, height=180, gap=74)
    second = Plot(
        canvas,
        *spots[0],
        Scale(8, 72, (16, 24, 32, 48, 64)),
        Scale(0, 4, (0, 1, 2, 3, 4)),
        "When a reply's tokens come",
        "Time, 95th percentile, s",
        "Window, tokens",
    )
    third = Plot(
        canvas,
        *spots[1],
        Scale(8, 72, (16, 24, 32, 48, 64)),
        Scale(0, 4000, (0, 1000, 2000, 3000, 4000), names=thousands),
        "What the agents are served",
        "Prompt tokens/s, thousands",
        "Window, tokens",
    )
    sizes = sorted({run.tokens for run in found})
    for plot, name, cls, scale in (
        (second, "fortieth_ms", "blue", 1000),
        (second, "first_ms", "blue-soft", 1000),
        (third, "agents", "gray", 1),
    ):
        middles = [
            (
                size,
                statistics.fmean(getattr(run, name) for run in found if run.tokens == size) / scale,
            )
            for size in sizes
        ]
        plot.line(middles, cls)
        for run in found:
            plot.dot(run.tokens, getattr(run, name) / scale, cls, r=3.5)
    canvas.text(second.px(27), second.py(3.1), "40th token")
    canvas.text(second.px(48), second.py(0.58), "first token", anchor="middle")
    return canvas


ORDERS = (("arrival", "gray"), ("deadline:120", "blue-soft"), ("share:0.25", "blue"))


def queue(narrow: bool) -> Canvas:
    """The agents' queue under more sessions: simulated on the evaluation's card, and measured on an M5 Max."""
    canvas = Canvas(
        narrow,
        "What the agents are served as sessions are added",
        "Three plots against the number of agent sessions. In arrival order the simulated card serves 6,500 prompt "
        "tokens a second at 16 sessions, 3,700 at 24 and 3,600 beyond, and the mean wait grows to 135 s at 40. The "
        "agents' queue with its earlier rule serves 9,000 at 24 sessions and falls back to 4,700 at 40. With its "
        "present one it serves 8,500 to 10,400 at every load, with a mean wait of 21 s at most. On an M5 Max arrival "
        "order and the queue serve alike at 6 agents, and from 10 to 20 the queue serves a third to a half more.",
    )
    last = key(
        canvas,
        62,
        16,
        [
            Entry("arrival order", "gray"),
            Entry("agents' queue, earlier rule", "blue-soft"),
            Entry("agents' queue", "blue"),
            Entry("on the card", "ink", "hollow-circle"),
        ],
    )
    spots = places(narrow, 3, top=last + 38, height=180, gap=72)
    sessions = Scale(14, 42, (16, 24, 32, 40))
    served = Plot(
        canvas,
        *spots[0],
        sessions,
        Scale(0, 12000, range(0, 12001, 3000), names=thousands),
        "Served, simulated",
        "Prompt tokens/s, thousands",
        "Agent sessions",
    )
    waited = Plot(
        canvas,
        *spots[1],
        sessions,
        Scale(0, 150, range(0, 151, 50)),
        "Waited, simulated",
        "Mean wait, s",
        "Agent sessions",
    )
    for order, cls in ORDERS:
        found = data.simulated(order)
        served.line([(o.sessions, statistics.fmean(o.served)) for o in found], cls)
        waited.line([(o.sessions, statistics.fmean(o.waited)) for o in found], cls)
        for o in found:
            served.dot(o.sessions, statistics.fmean(o.served), cls, r=3.5)
            waited.dot(o.sessions, statistics.fmean(o.waited), cls, r=3.5)
    for point, cls in (("opt-disc-hold-s24", "gray"), ("opt2-disc-srpfsm-s24", "blue-soft")):
        for run in data.queue_trial(point):
            served.dot(24, run.tokens * run.prompt_share, cls, r=5, hollow=True)
    engine = Plot(
        canvas,
        *spots[2],
        Scale(4, 22, (6, 10, 14, 20)),
        Scale(0, 12000, range(0, 12001, 3000), names=thousands),
        "Served, on an M5 Max",
        "Prompt tokens/s, thousands",
        "Agents",
    )
    for order, cls in (("arrival", "gray"), ("share:0.25", "blue")):
        found = data.measured(order)
        engine.line([(o.sessions, statistics.fmean(o.served)) for o in found], cls)
        for o in found:
            for value in o.served:
                engine.dot(o.sessions, value, cls, r=3.5)
    return canvas
