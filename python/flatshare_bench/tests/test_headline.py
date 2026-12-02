"""The headline tables against the committed records: every number of README.md's table, as printed, from the medians
of the W5 runs its row reports, pooled over the campaigns that ran it as benchmarks/results/2026-10-24-e2-w5/compare.py
pools them, and docs/PRODUCTION.md's line of the same and its row of the two cards; the headline numbers of the
README's opening and of docs/REPORT.md's abstract, from the W5, A100 and two-card records, and the one date both give
the pull requests' state; the report's Tables 6 and 7 and §6.9's comparison, from the two-card record's own gate.py;
its Table 8 and §6.10's sums, from the engine points' table.py; and BENCHMARKS.md's FB, RS, transport and window-sweep
tables, from those records' own compare.py, running_share.py, ab.py and table.py. New records, or a table edited by
hand, cannot leave a stale headline: the commit that changes either fails here."""

from __future__ import annotations

import functools
import importlib.util
import json
import re
import statistics
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from flatshare_bench.report import data

REPO = Path(__file__).resolve().parents[3]
REPORT = REPO / "docs" / "REPORT.md"
W5_RESULTS = REPO / "benchmarks" / "results" / "2026-10-24-e2-w5"
_spec = importlib.util.spec_from_file_location("w5_compare", W5_RESULTS / "compare.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
ROUNDS_GATE = data.two_cards_gate()
"""The two-card record's own gate.py (benchmarks/results/2026-10-28-rounds), whose functions count the rounds behind
§6.8 and §6.9."""

ALONE = ("w5:w5-a1-voice",)
FROZEN = ("w5:w5-disc-frozen-s24", "w5-pr:w5-disc-frozen-s24")
RESUBMIT = ("w5-ext:w5-disc-a8c-resubmit-s24",)
AB48 = ("w5:w5-disc-pr-ab48-s24", "w5-pr:w5-disc-pr-ab48-s24", "w5-ext:w5-disc-pr-ab48-s24")
ROWS = {
    "Voice alone": ALONE,
    "vLLM 0.32, tuned": FROZEN,
    "Shared, tuned vLLM 0.32": FROZEN,
    "Tuned, with preempt-resubmit": RESUBMIT,
    "Shared, preempt-resubmit": RESUBMIT,
    "+ #63350: a waiting request": ("w5-pr:w5-disc-pr-a-s24",),
    "+ #63351: agent prefill": ("w5-pr:w5-disc-pr-ab-s24",),
    "+ #63351 with a 48-token window": AB48,
    "Shared, the configuration to deploy": AB48,
}
"""Each headline row, by the start of its first cell, and the points (campaign:point) whose runs it reports."""
REPORT_NONE = "\u2014"  # an empty cell's dash in the report's tables, as everywhere
GOODPUT = "agents' tokens/s, first 240 s"
MINUS = "\u2212"  # a negative difference's sign, as the docs print it
STEP_CAPS = {
    "Tuned vLLM, 512-token steps": "w5-disc-frozen-s24",
    "The configuration to deploy, 512-token steps": "w5-disc-pr-ab48-s24",
    "The configuration to deploy, 256-token steps": "sweep-disc-pr-ab48-b256-t0-s24",
}
"""Table 7's rows (§6.9), by their first cell, and the point of the two-card record each reports (gate.py's SWEEP)."""
VOICE_CARD = ("w5-a1-voice", 1)  # the calls alone on a card
AGENTS_CARD = ("rg-disc-agents-only-s14", 1)  # the agents alone, the best practical dedicated card
TWO_CARDS = {
    # Table 6's rows (§6.8), by their first two cells, and the cards each arrangement runs as gate.py counts them:
    # the card with the calls first; a pooled arrangement runs its one point on both cards. The rounds' stock engine
    # ran the frozen box's flags, tuned vLLM in GLOSSARY's terms, as Figure 14 names it.
    ("Dedicated roles, controlled", "0 + 12"): (VOICE_CARD, ("rg-disc-agents-frozen-s12", 1)),
    ("Dedicated roles, best practical", "0 + 14"): (VOICE_CARD, AGENTS_CARD),
    ("Pooling, tuned vLLM", "12 + 12"): (("rg-disc-frozen-c1-s12", 2),),
    ("Pooling, the configuration to deploy", "12 + 12"): (("rg-disc-pr-ab48-b256-c1-s12", 2),),
    ("Consolidation, tuned vLLM", "4 + 14"): (("rg-disc-frozen-s4", 1), AGENTS_CARD),
    ("Consolidation, tuned vLLM", "2 + 14"): (("rg-disc-frozen-s2", 1), AGENTS_CARD),
    ("Consolidation, the configuration to deploy", "8 + 14"): (
        ("rg-disc-pr-ab48-b256-s8", 1),
        AGENTS_CARD,
    ),
    ("Consolidation, the configuration to deploy", "4 + 14"): (
        ("rg-disc-pr-ab48-b256-s4", 1),
        AGENTS_CARD,
    ),
    ("Consolidation, the configuration to deploy, with a warm spare", "4 + 12"): (
        ("rg-disc-pr-ab48-b256-s4", 1),
        ("rg-disc-agents-pr-ab48-b256-s12", 1),
    ),
}
WORDS = {2: "two", 4: "four", 5: "five"}
"""The counts the openings spell out."""


def summaries(points: Sequence[str]) -> list[dict]:
    out: list[dict] = []
    for point in points:
        campaign, name = point.split(":")
        found = compare.runs(campaign).get(name)
        assert found, f"{point}: not in the records"
        out += [summary for _, summary in found]
    return out


def median(runs: Sequence[dict], metric: str) -> float:
    return statistics.median(compare.value(s, compare.METRICS[metric]) for s in runs)


def rows_of(path: Path, header: str) -> list[list[str]]:
    """The body rows of the Markdown table whose header row starts with ``header``, each cell stripped and without
    bold."""
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    body = []
    for line in lines[start + 2 :]:  # past the header and its rule
        if not line.startswith("|"):
            break
        body.append([cell.strip().replace("**", "") for cell in line.strip().strip("|").split("|")])
    assert body, f"{path}: no rows under {header!r}"
    return body


def passage(path: Path, start: str, end: str) -> str:
    """The text of ``path`` from the line that starts with ``start`` to the next line that starts with ``end``, its
    lines joined with single spaces."""
    lines = path.read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith(start))
    last = next(i for i in range(first + 1, len(lines)) if lines[i].startswith(end))
    return " ".join(" ".join(lines[first:last]).split())


def points_of(label: str) -> tuple[str, ...]:
    found = [points for start, points in ROWS.items() if label.startswith(start)]
    assert len(found) == 1, f"no single headline configuration for the row {label!r}"
    return found[0]


def slo() -> float:
    return median(summaries(ALONE), "V2V p95") + 250


def over_slo(label: str) -> tuple[int, int]:
    """How many of the row's replies took longer than the SLO, and of how many: every measured turn of its runs, as
    :meth:`flatshare_bench.report.data.Configuration.over` counts them over the same campaigns."""
    points = points_of(label)
    [name] = {point.split(":")[1] for point in points}
    c = data.configuration(data.w5_rows(), name)
    assert sorted(f"{run.campaign.rsplit('-r', 1)[0]}:{name}" for run in c.runs) == sorted(
        point for point in points for _ in range(5)
    ), label
    return c.over(data.slo_ms(data.w5_rows())), len(c.samples())


def share(over: int, replies: int) -> str:
    """A share of replies as the docs print it: to a tenth of a percent under 1%, else to the percent."""
    percent = 100 * over / replies
    return f"{percent:.1f}%" if percent < 1 else f"{percent:.0f}%"


def tenths(over: int, replies: int) -> str:
    """A share of replies to a tenth of a percent, as §6.9 prints it."""
    return f"{100 * over / replies:.1f}%"


@functools.cache
def rounds(campaigns: tuple[str, ...]) -> tuple[dict, dict]:
    """The two-card record's points over ``campaigns``, by (campaign, point), and each round's SLO by its callers, as
    its gate.py reads them."""
    points = ROUNDS_GATE.rows(data.TWO_CARDS, campaigns)
    return points, ROUNDS_GATE.slos(points, campaigns)


@functools.cache
def step_caps() -> dict[str, dict]:
    """§6.9's three configurations beside 24 sessions, over the sweep's five rounds, as the two-card record's gate.py
    counts them: the replies over each round's SLO, pooled and by round, the median and the pooled p95 V2V in ms, and
    the agents' median tokens a second and TTFT p50 and p99 in s."""
    gate, campaigns = ROUNDS_GATE, ROUNDS_GATE.SWEEP_ROUNDS
    points, slo = rounds(campaigns)
    found = {}
    for point in gate.SWEEP:
        runs, cards = [points[c, point] for c in campaigns], ((point, 1),)
        found[point] = {
            "replies": gate.foreground(points, slo, cards, campaigns),
            "by round": [gate.foreground(points, slo, cards, (c,))[0] for c in campaigns],
            "p95": statistics.median(run["v2v_p95_ms"] for run in runs),
            "pooled": gate.quantiles(sorted(s for run in runs for s in run["v2v_samples"]))[94],
            "tokens": statistics.median(run["fixed_window_tokens_per_s"] for run in runs),
            "ttft": tuple(
                statistics.median(run[f"agent_ttft_{q}_ms"] for run in runs) / 1000
                for q in ("p50", "p99")
            ),
        }
    assert sorted(found) == sorted(STEP_CAPS.values())
    return found


def test_the_readmes_headline_figure_and_its_text_are_the_records() -> None:
    # The README shows the report's Figure 8, drawn from W5's records, with the report's alt text, and its caption and
    # the paragraph under it give the voice tail over the SLO and the agents' token rate and first tokens from the same
    # medians. The replies over the SLO are the opening's (the test below).
    image = re.compile(r'figures/report-headline\.svg" width="100%"\s+alt="([^"]*)"')
    readme, report = (
        image.search(path.read_text()).group(1) for path in (REPO / "README.md", REPORT)
    )
    assert readme == report
    tuned, change = (median(summaries(points), "V2V p95") for points in (FROZEN, AB48))
    kept = median(summaries(AB48), GOODPUT) / median(summaries(FROZEN), GOODPUT)
    text = passage(REPO / "README.md", "## Results", "The card serves")
    for phrase in [
        f"to {(change - slo()) / 1000:.2f} s over the SLO",
        f"where tuned vLLM is {(tuned - slo()) / 1000:.1f} s over",
        f"keep {kept:.0%} of their token rate",
        f"waited {median(summaries(AB48), 'agent TTFT p50') / 1000:.0f} s for their first token",
        f"against tuned vLLM's {median(summaries(FROZEN), 'agent TTFT p50') / 1000:.0f} s",
    ]:
        assert phrase in text, phrase


def test_the_readmes_opening_and_the_reports_abstract_are_the_records() -> None:
    # The headline numbers both openings state, each from its record: W5's medians and replies over the SLO, the step
    # cap's five rounds (§6.9), the A100's (§6.7) and the two cards' (§6.8). The README's opening runs through its
    # Results, which give the step cap's and the A100's rounds under the headline table.
    alone, tuned, router, change = (
        median(summaries(points), "V2V p95") / 1000 for points in (ALONE, FROZEN, RESUBMIT, AB48)
    )
    tuned_over = over_slo("vLLM 0.32, tuned")
    change_over = over_slo("+ #63351 with a 48-token window")
    kept = median(summaries(AB48), GOODPUT) / median(summaries(FROZEN), GOODPUT)
    caps = {label: "{} of {}".format(*step_caps()[p]["replies"]) for label, p in STEP_CAPS.items()}
    a100_tuned, a100_change = data.a100()[512]
    a100_slo = data.slo_ms(data.a100_rows())
    assert all(run.p95 < a100_slo for run in a100_change.runs)
    cards = data.two_cards()
    gains = {
        a.engine: a.tokens / cards.best.tokens - 1
        for a in cards.arrangements
        if a.kind == "consolidation" and not a.spare and a.sessions[0] == cards.envelopes[a.engine]
    }
    both = [
        f"{alone:.2f} s",
        f"{change:.2f} s",
        f"{slo() / 1000:.2f} s",
        share(*tuned_over),
        share(*change_over),
        "{} of {}".format(*change_over),
        f"{kept:.0%} of their token rate",
        caps["The configuration to deploy, 256-token steps"],
        caps["The configuration to deploy, 512-token steps"],
        f"from {a100_tuned.p95 / 1000:.2f} s to {a100_change.p95 / 1000:.2f} s, under that card's SLO in each of "
        f"{WORDS[len(a100_change.runs)]} rounds",
    ]
    readme = passage(REPO / "README.md", "Flatshare runs a self-hosted", "## How it works")
    replies = f"The replies over the SLO fall from {share(*tuned_over)} to {share(*change_over)}"
    window = data.configuration(data.w5_rows(), "w5-disc-pr-ab48-s24")
    pooled = statistics.quantiles(window.samples(), n=100, method="inclusive")[94] / 1000
    for phrase in [
        *both,
        replies,
        f"to {tuned:.1f} s",
        caps["Tuned vLLM, 512-token steps"],
        f"{change:.2f} s is the median of {len(window.runs)} run-level p95s",
        f"Pooling all {len(window.samples())} replies gives a p95 of {pooled:.2f} s",
    ]:
        assert phrase in readme, phrase
    abstract = passage(REPORT, "## Abstract", "## Contents")
    for phrase in [
        *both,
        f"to {tuned:.2f} s",
        f"{router:.2f} s at a {median(summaries(RESUBMIT), 'agent TTFT p99') / 1000:.0f} s agent p99",
        f"{WORDS[cards.envelopes['change']]} agent sessions",
        f"{gains['change']:.0%} more",
        f"consolidated at {WORDS[cards.envelopes['stock']]} sessions, does {gains['stock']:.0%} more",
    ]:
        assert phrase in abstract, phrase
    # The live PRs remain accessible from both accounts. The report dates its historical status.
    text = REPORT.read_text()
    for number in (65282, 65283):
        link = f"https://github.com/vllm-project/vllm/pull/{number}"
        assert link in readme and link in text
    state = r"open, with no maintainer review as of (\d{4}-\d{2}-\d{2})"
    [date] = re.findall(rf"(?m)^> .*\b{state}\.", text)
    listed = re.findall(rf"pull request #6528[23]\. .*?, {state}; it succeeds #6335[01],", text)
    assert listed == [date, date]


def test_productions_headline_and_two_card_row_are_the_records() -> None:
    # PRODUCTION.md's line of what the two rules buy beside 24 sessions, from W5's medians: tuned vLLM's p95 and the
    # configuration to deploy's, the SLO, the agents' token rate kept and the replies still over the SLO.
    path = REPO / "docs" / "PRODUCTION.md"
    text = " ".join(path.read_text().split())
    tuned, change = (median(summaries(points), "V2V p95") for points in (FROZEN, AB48))
    kept = median(summaries(AB48), GOODPUT) / median(summaries(FROZEN), GOODPUT)
    for phrase in (
        f"from {tuned:,.0f} ms on tuned vLLM to {change:,.0f} ms",
        f"the SLO is voice alone plus 250 ms at p95, {slo():,.0f} ms",
        f"keep {kept:.0%} of their token rate",
        f"{share(*over_slo('+ #63351 with a 48-token window'))} of the replies are still over it",
    ):
        assert phrase in text, phrase
    # Its row of the arrangement to deploy, as the two-card record's gate.py counts Table 6's row (§6.8).
    gate, campaigns = ROUNDS_GATE, ROUNDS_GATE.ROUNDS
    points, slos = rounds(campaigns)
    cards = TWO_CARDS["Consolidation, the configuration to deploy, with a warm spare", "4 + 12"]
    over, replies = gate.foreground(points, slos, cards, campaigns)
    work, _ = gate.background(points, cards, campaigns)
    row = (
        "| **Two cards, consolidation with a warm spare**, three rounds | 4 + 12 | "
        f"{over} / {replies} ({100 * over / replies:.1f}%) | {work:,.0f} | "
        f"{gate.ttft(points, cards, campaigns).replace('/', ' / ')} s |"
    )
    assert row in path.read_text(), row


def test_the_reports_two_card_table_is_the_rounds_records() -> None:
    # Table 6 (§6.8), cell by cell, as the two-card record's gate.py counts each arrangement over its three rounds.
    gate, campaigns = ROUNDS_GATE, ROUNDS_GATE.ROUNDS
    points, slo = rounds(campaigns)
    rows = rows_of(REPORT, "| Arrangement | Agent sessions |")
    assert [(label, sessions) for label, sessions, *_ in rows] == list(TWO_CARDS)

    def qualifies(cards: tuple[tuple[str, int], ...]) -> bool:
        over, replies = gate.foreground(points, slo, cards, campaigns)
        return over <= gate.REQUIREMENT * replies

    best = max(
        gate.background(points, cards, campaigns)[0]
        for (label, _), cards in TWO_CARDS.items()
        if label.startswith("Dedicated") and qualifies(cards)
    )
    for label, sessions, replies, tokens, gain, ttft in rows:
        cards = TWO_CARDS[label, sessions]
        work, _ = gate.background(points, cards, campaigns)
        each = [str(points[campaigns[0], p]["sessions"]) for p, n in cards for _ in range(n)]
        assert sessions == " + ".join(each), label
        assert replies == "{} / {}".format(*gate.foreground(points, slo, cards, campaigns)), label
        assert tokens == f"{work:,.0f}", label
        if label.startswith("Dedicated"):
            assert gain == REPORT_NONE, label
        elif qualifies(cards):
            assert gain == f"{work / best - 1:+.1%}", label
        else:
            assert gain == "does not qualify", label
        assert ttft == gate.ttft(points, cards, campaigns).replace("/", " / ") + " s", label


def test_the_reports_step_cap_table_and_its_comparison_are_the_rounds_records() -> None:
    # Table 7 (§6.9), cell by cell, and §6.9's comparison of the step caps, as the two-card record's gate.py counts
    # the sweep's five rounds.
    rows = rows_of(REPORT, "| Configuration | Median p95 V2V |")
    assert [label for label, *_ in rows] == list(STEP_CAPS)
    for label, p95, pooled, replies, by_round, tokens, ttft in rows:
        cap = step_caps()[STEP_CAPS[label]]
        assert (p95, pooled) == (f"{cap['p95']:,.0f} ms", f"{cap['pooled']:,.0f} ms"), label
        assert replies == "{} / {}".format(*cap["replies"]), label
        assert by_round == ", ".join(map(str, cap["by round"])), label
        assert tokens == f"{cap['tokens']:,.0f}", label
        assert ttft == "{:.0f} / {:.0f} s".format(*cap["ttft"]), label
    tuned, at512, at256 = (step_caps()[point] for point in STEP_CAPS.values())
    # Fewer replies over the SLO at 256 than at 512 in each of the five rounds.
    assert all(a < b for a, b in zip(at256["by round"], at512["by round"], strict=True))
    prose = passage(REPORT, "### 6.9", "**Table 7.")
    for phrase in (
        "{} of {} against {}".format(*at256["replies"], at512["replies"][0]),
        f"({tenths(*at256['replies'])} against {tenths(*at512['replies'])})",
        f"pooled p95 of {at256['pooled'] / 1000:.2f} s against {at512['pooled'] / 1000:.2f} s",
        "tuned vLLM had {} of {} over".format(*tuned["replies"]),
        f"{1 - at256['tokens'] / at512['tokens']:.0%} of their token rate",
        f"{at256['tokens']:,.0f} tokens a second against {at512['tokens']:,.0f}",
        f"from {at512['ttft'][0]:.0f} s to {at256['ttft'][0]:.0f} s",
    ):
        assert phrase in prose, phrase


ENGINE_POINTS = REPO / "benchmarks" / "results" / "2026-11-01-engine-points"
_spec = importlib.util.spec_from_file_location("engine_points_table", ENGINE_POINTS / "table.py")
engine_points = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine_points)
ENGINE_ROWS = {
    "v1.14's serving profile": "a0-grow",
    "+ the calls' prefixes kept on the GPU": "r0-grow",
    "+ the next batch just in time": "r0j-grow",
    "or each turn announced": "r0h-grow",
    "+ both": "r0hj-grow",
    "+ the agents' reservations taken": "r0hjt-grow",
    "+ their decodes held for 16 tokens": "r0hjtd-grow",
    "+ held for 48 tokens: the profile": "r0hjtd48-grow",
}
"""Table 8's rows (§6.10), by their first cell, and the engine points' arm each reports, on Phastform."""


def engine_row(arm: str) -> dict[str, float]:
    """An arm's Phastform runs as the engine points' table.py reads them: the medians over its runs of the calls'
    first token and 16th token (p50 and p95), their 48th token's p95, and the agents' computed tokens a second."""
    runs = engine_points.points()[("phastform", arm)]
    seen = [engine_points.client(run) for run in runs]
    replies = [
        engine_points.REPLY.search((run / "tail.txt").read_text().split("\nreplies: ", 1)[1])
        for run in runs
    ]
    tokens = [json.loads((run / "stages.json").read_text())["agent_tokens_per_s"] for run in runs]
    return {
        "first p50": statistics.median(s[0] for s in seen),
        "first p95": statistics.median(s[1] for s in seen),
        "16th p50": statistics.median(s[2] for s in seen),
        "16th p95": statistics.median(s[3] for s in seen),
        "48th p95": statistics.median(float(r[3]) for r in replies),
        "agents": statistics.median(tokens),
    }


def test_the_reports_engine_table_and_its_sums_are_the_engine_points_record() -> None:
    # Table 8 (§6.10), cell by cell, from the engine points' runs on Phastform, its first row with the unit; and the
    # sums §6.10 draws from its first row, the profile's (the last) and the one before the decode hold.
    rows = rows_of(REPORT, "| Configuration | First token p50 / p95 |")
    assert [label for label, *_ in rows] == list(ENGINE_ROWS)
    for k, (label, first, sixteenth, last, agents) in enumerate(rows):
        m, unit = engine_row(ENGINE_ROWS[label]), " ms" if k == 0 else ""
        assert first == f"{m['first p50']:,.0f} / {m['first p95']:,.0f}{unit}", label
        assert sixteenth == f"{m['16th p50']:,.0f} / {m['16th p95']:,.0f}{unit}", label
        assert last == f"{m['48th p95']:,.0f}{unit}", label
        assert agents == f"{m['agents']:,.0f}", label
    before, after = engine_row("a0-grow"), engine_row("r0hjtd48-grow")
    unheld = engine_row("r0hjt-grow")
    prose = passage(REPORT, "Table 8 gives the engine points", "**Table 8.")
    for phrase in (
        f"from {before['first p95']:,.0f} to {after['first p95']:,.0f} ms at p95",
        f"from {before['48th p95']:,.0f} to {after['48th p95']:,.0f} ms",
        f"give up {1 - after['agents'] / before['agents']:.0%} of their token rate",
        f"({after['agents']:,.0f} against {before['agents']:,.0f} tokens a second)",
        f"Without the decode hold the 48th token is {unheld['48th p95']:,.0f} ms",
    ):
        assert phrase in prose, phrase


OPT_ROUNDS = data.opt_rounds_table()
"""The optimization rounds' own table.py (benchmarks/results/2026-11-02-opt-rounds), whose functions count §6.10's
rounds."""
OPT_CONFIGURATIONS = {
    "v1.14's configuration to deploy": 0,
    "+ the first four additions": 1,
}
"""Table 9's configurations (§6.10), by their cell, and their place in each of the record's scenarios."""


def test_the_reports_rounds_table_is_the_opt_rounds_record() -> None:
    # Table 9 (§6.10), cell by cell, as the optimization rounds' table.py counts each scenario's five rounds: the
    # replies over each round's SLO pooled and by round, and the medians over the rounds of the V2V p95, the LLM's first
    # token at p95 and the agents' tokens a second.
    rows = rows_of(REPORT, "| Scenario | Configuration | Replies over the SLO |")
    points = OPT_ROUNDS.points()
    expected = []
    for scenario, *pair in OPT_ROUNDS.SCENARIOS:
        for configuration, k in OPT_CONFIGURATIONS.items():
            point = pair[k]
            rounds = OPT_ROUNDS.by_round(point, points)
            over, replies = sum(r[1] for r in rounds), sum(r[2] for r in rounds)
            got = [
                points[name, point] for name in OPT_ROUNDS.ran(points) if (name, point) in points
            ]
            expected.append(
                [
                    scenario,
                    configuration,
                    f"{over} / {replies} ({tenths(over, replies)})",
                    ", ".join(str(r[1]) for r in rounds),
                    f"{statistics.median(r['v2v_p95_ms'] for r in got):,.0f} ms",
                    f"{statistics.median(r['llm_ttft_p95_ms'] for r in got):,.0f} ms",
                    f"{statistics.median(r['background_tokens_per_s'] for r in got):,.0f}",
                ]
            )
    assert rows == expected


KNEE = REPO / "benchmarks" / "results" / "2026-10-25-window-knee"


def test_the_window_knees_tables_are_its_records_medians() -> None:
    # The window sweep's table in BENCHMARKS.md and in its records' README, row by row, from its runs' outputs
    # through the records' own table.py.
    spec = importlib.util.spec_from_file_location("knee_table", KNEE / "table.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    medians = table.medians(KNEE)
    assert sorted(medians) == [16, 24, 32, 48, 64]
    for doc in (REPO / "docs" / "BENCHMARKS.md", KNEE / "README.md"):
        text = doc.read_text()
        for window, m in medians.items():
            row = (
                f"| {window} | {m['ttft_p95']:,.0f} | {m['t16_p95']:,.0f} | {m['t40_p95']:,.0f} "
                f"| {m['prompt_tps']:,.0f} |"
            )
            assert row in text, (doc.name, row)


FB = REPO / "benchmarks" / "results" / "2026-10-25-e2-fb"


GLOSSARY_NAMES = {
    "| The frozen box |": "| Tuned vLLM |",
    "| #63350 + #63351, a 48-token window |": "| The configuration to deploy |",
}
"""The configurations as the records' scripts label their rows, and as BENCHMARKS.md names them (docs/GLOSSARY.md)."""


def glossary_names(table: str) -> str:
    """A table a record's script printed, its rows' labels as BENCHMARKS.md gives them, each label once."""
    for label, name in GLOSSARY_NAMES.items():
        assert table.count(label) == 1, label
        table = table.replace(label, name)
    return table


def test_fbs_table_is_its_records_against_w5s() -> None:
    # BENCHMARKS.md's FB table is what FB's records' compare.py prints first, from FB's records and W5's, row for row
    # under GLOSSARY's names.
    printed = subprocess.run(
        [sys.executable, str(FB / "compare.py")], capture_output=True, text=True, check=True
    ).stdout
    first = printed.split("\n\n")[0].strip()
    assert first.count("\n") == 4  # the header, its rule and three configurations
    assert glossary_names(first) in (REPO / "docs" / "BENCHMARKS.md").read_text()


RS = REPO / "benchmarks" / "results" / "2026-10-26-e2-rs"


def test_rss_table_is_its_records_beside_the_a100s() -> None:
    # BENCHMARKS.md's RS table is what RS's records' running_share.py prints first, from RS's records and the A100
    # core's, every round of both counted, row for row under GLOSSARY's names.
    printed = subprocess.run(
        [sys.executable, str(RS / "running_share.py")], capture_output=True, text=True, check=True
    ).stdout
    first = printed.split("\n\n")[0].strip()
    assert first.count("\n") == 3  # the header, its rule and two configurations
    # Each configuration's five rounds on the box.
    assert all(row.split(" | ")[1] == "5" for row in first.splitlines()[2:])
    assert glossary_names(first) in (REPO / "docs" / "BENCHMARKS.md").read_text()


TRANSPORT = REPO / "benchmarks" / "results" / "2026-10-25-w6-transport"


def test_the_transport_ab_table_is_its_records() -> None:
    # BENCHMARKS.md's transport A/B table is what the records' ab.py prints first, from both sides' summaries.
    printed = subprocess.run(
        [sys.executable, str(TRANSPORT / "ab.py")], capture_output=True, text=True, check=True
    ).stdout
    first = printed.split("\n\n")[0].strip()
    assert first.count("\n") == 7  # the header, its rule and six stages
    assert first in (REPO / "docs" / "BENCHMARKS.md").read_text()
