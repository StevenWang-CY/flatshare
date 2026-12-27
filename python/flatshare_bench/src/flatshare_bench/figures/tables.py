"""The documentation's tables, computed from the records: ``python -m flatshare_bench.figures.tables`` prints them.

A test holds the documents to them, so a number in a table is always the record's.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from . import data
from .report import (
    EARLY_START,
    HELD_DECODES,
    RELEASE,
    RESUBMIT,
    RULES,
    SESSIONS,
    SHORT_STEPS,
    TUNED,
)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A Markdown table: its first column to the left and the others to the right."""
    rule = "|---" + "|---:" * (len(head) - 1) + "|"
    first, *others = (
        "|" + "|".join(f" {cell} " if cell else " " for cell in line) + "|"
        for line in (head, *rows)
    )
    return "\n".join([first, rule, *others])


def _seconds(ms: float) -> str:
    return f"{ms / 1000:.2f}"


def _rate(tokens: float) -> str:
    return f"{tokens:,.0f}"


def _late(count: int, replies: int) -> str:
    share = 100 * count / replies
    return f"{share:.1f}%" if share < 10 else f"{share:.0f}%"


COMPARED = (
    ("Calls alone", data.MAIN, data.VOICE[2], "*"),
    ("vLLM (tuned)", data.MAIN, TUNED, "*"),
    ("Abort and resubmit", data.MAIN, RESUBMIT, "*"),
    ("vLLM (tuned), Flatshare's samples", data.STEPS, TUNED, "rg-r[1-3]"),
    ("**Flatshare**", data.RELEASE, RELEASE, "env-r*"),
)


def _compared() -> list[list[str]]:
    """Two calls beside 24 agent sessions, a row for each configuration: its name and its runs; the calls' p50 and p95
    in s and their late replies; the agents' tokens a second, finished requests, and p50 and p99 to a first token."""
    rows = []
    for name, record, point, rounds in COMPARED:
        found = data.runs(record, point, rounds)
        replies = data.pooled(found)
        late = sum(
            round(share * len(run.replies))
            for share, run in zip(data.late_shares(record, found), found, strict=True)
        )
        agents = [
            _rate(statistics.median(run.tokens for run in found)),
            f"{statistics.median(run.finished for run in found):.0f}",
            _wait(statistics.median(run.agents_first[0] for run in found)),
            f"{statistics.median(run.agents_first[1] for run in found):.0f}",
        ]
        rows.append(
            [
                name,
                str(len(found)),
                _seconds(data.percentile(replies, 50)),
                _seconds(statistics.median(run.p95 for run in found)),
                _late(late, len(replies)),
                *(agents if point != data.VOICE[2] else [""] * 4),
            ]
        )
    return rows


def _strong(row: list[str], cells: slice) -> list[str]:
    """``row`` with ``cells`` set in bold where its name is."""
    if row[0].startswith("**"):
        row[cells] = [f"**{cell}**" for cell in row[cells]]
    return row


def main() -> str:
    """The report's Table 1: two calls beside 24 agent sessions."""
    rows = [
        _strong(
            [
                name,
                runs,
                f"{p50} / {p95}",
                late,
                *([tokens, requests, f"{first} / {last}"] if tokens else ["none"] * 3),
            ],
            slice(2, 6),
        )
        for name, runs, p50, p95, late, tokens, requests, first, last in _compared()
    ]
    return _table(
        [
            "Configuration",
            "Runs",
            "Voice-to-voice<br>p50 / p95 (s)",
            "Late<br>replies",
            "Agents'<br>tokens/s",
            "Agents'<br>requests",
            "Agents' wait<br>p50 / p99 (s)",
        ],
        rows,
    )


def headline() -> str:
    """The README's table: the calls alone, tuned vLLM and Flatshare."""
    calls, vllm, _, _, flatshare = _compared()
    return _table(
        ["", "Voice-to-voice latency, p95", "Late replies", "Agents' tokens/s"],
        [
            _strong([name, f"{p95} s", late, tokens or "none"], slice(1, 4))
            for name, _, _, p95, late, tokens, *_ in (calls, vllm, flatshare)
        ],
    )


def _wait(seconds: float) -> str:
    return f"{seconds:.1f}" if seconds < 10 else f"{seconds:.0f}"


def _step(name: str, found: Sequence[data.Pair], rounds: int) -> list[str]:
    replies = sum(pair.replies for pair in found)
    late = [100 * sum(pair.replies * pair.late[k] for pair in found) / replies for k in (0, 1)]
    tokens = [statistics.median(pair.tokens[k] for pair in found) for k in (0, 1)]
    return [
        name,
        str(rounds),
        f"{late[0]:.1f}% → {late[1]:.1f}%",
        f"{_rate(tokens[0])} → {_rate(tokens[1])}",
    ]


def parts() -> str:
    """The report's Table 2: each part against the configuration before it."""
    held = [
        pair
        for callers, name in ((2, ""), (4, "-c4"), (6, "-c6"))
        for pair in data.pairs(
            data.EARLY_START,
            "opt-s*",
            EARLY_START.replace("-s24", f"{name}-s24"),
            HELD_DECODES.replace("-s24", f"{name}-s24"),
            callers,
        )
    ]
    queue = [data.queue_trial(point) for point in (HELD_DECODES, "opt2-disc-srpfsm-s24")]
    allowed = data.trial_objective()
    late = [100 * sum(run.late(allowed) for run in runs) / len(data.pooled(runs)) for runs in queue]
    tokens = [statistics.median(run.tokens for run in runs) for runs in queue]
    return _table(
        ["Part added", "Rounds", "Late replies", "Agents' tokens/s"],
        [
            _step(
                "KV preemption and held prefill", data.pairs(data.STEPS, "rg-r*", TUNED, RULES), 5
            ),
            _step("Short steps", data.pairs(data.STEPS, "rg-r*", RULES, SHORT_STEPS), 5),
            _step(
                "Early start", data.pairs(data.EARLY_START, "opt-r*", SHORT_STEPS, EARLY_START), 5
            ),
            _step("Held decodes, with 2, 4 and 6 callers", held, 2),
            [
                "The agents' queue, with faster loads",
                str(len(queue[0])),
                f"{late[0]:.1f}% → {late[1]:.1f}%",
                f"{_rate(tokens[0])} → {_rate(tokens[1])}",
            ],
        ],
    )


def settings() -> str:
    """The report's Table 3: KV preemption and held prefill in other settings."""
    rows = []
    for name, record, tuned, rules, rounds in (
        (
            "RTX 5060 Ti, 16 sessions with shorter contexts",
            data.MAIN,
            "w5-std-frozen-s16",
            "w5-std-pr-ab48-s16",
            "*",
        ),
        ("A100, 24 sessions", data.A100, TUNED, RULES, "a100-r*"),
        (
            "A100, 24 sessions, 2,048-token steps",
            data.A100,
            "a100-tuned-s24",
            "a100-pr-ab48-2048-s24",
            "a100-*",
        ),
    ):
        both = [data.runs(record, point, rounds) for point in (tuned, rules)]
        late = [100 * statistics.fmean(data.late_shares(record, runs)) for runs in both]
        p95 = [_seconds(statistics.median(run.p95 for run in runs)) for runs in both]
        tokens = [_rate(statistics.median(run.tokens for run in runs)) for runs in both]
        rows.append(
            [
                name,
                f"{late[0]:.0f}% → {late[1]:.0f}%",
                f"{p95[0]} → {p95[1]}",
                f"{tokens[0]} → {tokens[1]}",
            ]
        )
    return _table(
        ["Setting", "Late replies", "Voice-to-voice latency<br>p95 (s)", "Agents' tokens/s"], rows
    )


ALTERNATIVES = {
    (
        data.SCREEN,
        "disc-frozen-s24",
    ): "vLLM, tuned: 512-token steps, at most 256 tokens of one prompt",
    (data.SCREEN, "disc-a4-b1024-t0-s24"): "vLLM, 1,024-token steps",
    (data.SCREEN, "disc-a5-watermark10-s24"): "vLLM, a tenth of the KV cache kept free",
    (data.SCREEN, "disc-a5-queued8192-s24"): "vLLM, at most 8,192 queued tokens",
    (data.SCREEN, "disc-a7a-pr54530-s24"): "vLLM with #54530, 12 running requests",
    (data.SCREEN, "disc-a7b-sglang-s24"): "SGLang, priority preemption",
    (data.SCREEN, "disc-a7b-sglang-hicache-s24"): "SGLang, with its host tier",
    (data.CAPS, "sweep-disc-frozen-cap1-s24"): "Gateway: one agents' request at a time",
    (data.SCREEN, "disc-a6-cap2-s24"): "Gateway: at most 2",
    (data.SCREEN, "disc-a6-cap8-s24"): "Gateway: at most 8",
    (data.SCREEN, "disc-a6-reserve2048-s24"): "Gateway: 2,048 tokens of KV cache reserved",
    (data.SCREEN, "disc-a8a-flow-s24"): "Gateway: llm-d's flow control",
    (data.SCREEN, "disc-a8b-smg-s24"): "Gateway: SMG",
    (data.SCREEN, "disc-a9-gateway-only-s24"): "Gateway: agents deferred by the course of the call",
    (data.SCREEN, "disc-a8c-resubmit-s24"): "Gateway: agents' requests aborted and resubmitted",
}


def alternatives() -> str:
    """What an operator can deploy without Flatshare, on one sample of the agents."""
    rows = []
    for (record, point), name in ALTERNATIVES.items():
        found = data.runs(record, point)
        shares = data.late_shares(record, found)
        rows.append(
            [
                name,
                str(len(found)),
                _seconds(statistics.median(run.p95 for run in found)),
                f"{100 * statistics.fmean(shares):.0f}%",
                _rate(statistics.median(run.tokens for run in found)),
            ]
        )
    head = ["Configuration", "Runs", "p95 (s)", "Late<br>replies", "Agents'<br>tokens/s"]
    return _table(head, rows)


def sessions() -> str:
    """The report's Figure 6: tuned vLLM and Flatshare by the number of agent sessions, on the same three samples."""
    cells: dict[int, list[str]] = {}
    for column, (_, record, rounds, points) in enumerate(SESSIONS):
        for count, point in points.items():
            found = data.runs(record, point, rounds)
            replies = [len(run.replies) for run in found]
            shares = data.late_shares(record, found)
            late = sum(round(n * share) for n, share in zip(replies, shares, strict=True))
            row = cells.setdefault(count, [""] * 4)
            row[2 * column : 2 * column + 2] = [
                _late(late, sum(replies)),
                _rate(statistics.median(run.tokens for run in found)),
            ]
    head = ["Agent sessions", "vLLM (tuned): late", "Agents' tokens/s"]
    return _table(
        [*head, "Flatshare: late", "Agents' tokens/s"],
        [
            [str(count), *(cell or "not run" for cell in row)]
            for count, row in sorted(cells.items())
        ],
    )


ORDERS = {
    "arrival": "Arrival order",
    "deadline:120": "Least left first, at most 120 s",
    "deadline:inf": "Least left first, no bound",
    "share:0.25": "Least left first, a quarter to the oldest",
}


def _queue(found: dict[str, list[data.Order]], sessions: str) -> str:
    """The orders of the agents' queue, in blocks of one number of sessions."""
    beside_calls = any(order.calls for orders in found.values() for order in orders)
    rows = []
    for at in zip(*found.values(), strict=True):
        for name, order in zip(found, at, strict=True):
            rows.append(
                [
                    ORDERS[name],
                    str(order.sessions),
                    _rate(statistics.fmean(order.served)),
                    f"{100 * statistics.fmean(order.computed):.0f}%",
                    f"{_wait(statistics.fmean(order.waited))} s",
                    f"{max(order.longest):,.0f} s",
                    *([f"{statistics.fmean(order.calls):.0f} ms"] if beside_calls else []),
                ]
            )
    head = [
        "The agents' queue",
        sessions,
        "Prompt<br>tokens/s",
        "Prompt<br>computed",
        "Mean<br>wait",
        "Longest<br>wait",
    ]
    return _table([*head, *(["Calls' first<br>token p95"] if beside_calls else [])], rows)


def queue_simulated() -> str:
    """The agents' queue on the simulated RTX 5060 Ti, over three samples of the agents."""
    return _queue({order: data.simulated(order) for order in ORDERS}, "Sessions")


def queue_measured() -> str:
    """The agents' queue on an M5 Max beside two calls, over two runs."""
    return _queue({order: data.measured(order) for order in ("arrival", "share:0.25")}, "Agents")


SHOWN = {
    headline: ("README.md",),
    main: ("docs/REPORT.md", "docs/BENCHMARKS.md"),
    parts: ("docs/REPORT.md", "docs/BENCHMARKS.md"),
    settings: ("docs/REPORT.md", "docs/BENCHMARKS.md"),
    sessions: ("docs/BENCHMARKS.md",),
    alternatives: ("docs/BENCHMARKS.md",),
    queue_simulated: ("docs/BENCHMARKS.md",),
    queue_measured: ("docs/BENCHMARKS.md",),
}
"""Each table and the documents that show it."""


if __name__ == "__main__":
    for table in SHOWN:
        print(table(), end="\n\n")
