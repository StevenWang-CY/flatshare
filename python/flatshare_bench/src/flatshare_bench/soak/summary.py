"""A soak's summary (:func:`summarize`), for each hour of its window and for all of it.

A period has its calls and how they ended; its turns and the replies' latency, with the share over the latency
objective; what the gateway counted, from how much its counters grew between scrapes; each engine's load; and what
restarted, failed or paused the soak. A call belongs to the period it was due in, a turn to the one it ended in, and a
counter's growth to the one its later scrape is in. The last hour also has what came after the window's end: the turns
of the calls still open, and the last scrape.
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from flatshare_bench.e2.report import REPLY_TIMEOUT_MS, SLO_MARGIN_MS
from flatshare_bench.e2.rundir import replace_text
from flatshare_bench.soak.data import SoakData, sources
from flatshare_bench.soak.scrape import is_counter, is_failure, parse_key
from flatshare_stats import percentiles, replies, v2v_samples

HOUR_S = 3600.0
"""The length of a period."""
Series = Mapping[str, float]
"""One source's series at one scrape, or how much each of its counters grew, by series key."""


def summarize(
    data: SoakData, slo_reference_ms: float | None = None, slo_margin_ms: float | None = None
) -> dict[str, Any]:
    """The summary: ``overall`` and ``hours``. A reply is late past ``slo_reference_ms``, the p95 of the same calls
    without agents, plus ``slo_margin_ms``: by default those that the soak was run with, if it was."""
    record = data.record
    options = record.get("options") or {}
    reference = slo_reference_ms or options.get("slo_reference_ms")
    margin = slo_margin_ms or options.get("slo_margin_ms") or SLO_MARGIN_MS
    threshold = None if reference is None else reference + margin
    summary: dict[str, Any] = {
        "kind": "soak-summary",
        "status": record.get("status"),
        "ended_by": record.get("ended_by"),
        "slo": None,
        "window": None,
        "overall": None,
        "hours": [],
    }
    if threshold is not None:
        summary["slo"] = {
            "reference_p95_ms": reference,
            "margin_ms": margin,
            "threshold_ms": threshold,
        }
    if not (window := record.get("window")):
        return summary
    start, planned = window["start"], window["end"]
    end = max(start, _ended_at(data, planned))
    summary["window"] = {
        "start": start,
        "end": round(end, 3),
        "planned_end": planned,
        "hours": round((end - start) / 3600, 3),
        "last_scrape": round(max((s["at"] for s in data.scrapes), default=start), 3),
    }
    period = _Periods(data, threshold, end)
    hours = max(1, math.ceil((end - start) / HOUR_S - 1e-9))
    for hour in range(hours):
        a = start + HOUR_S * hour
        b = math.inf if hour == hours - 1 else a + HOUR_S
        summary["hours"].append({"hour": hour} | period(a, b))
    summary["overall"] = period(start, math.inf)
    return summary


def _ended_at(data: SoakData, planned: float) -> float:
    """When the window ended: when the soak said so, or, for one that runs or died, its last scrape or its end."""
    for event in data.events:
        if event.get("event") == "window_ended":
            return min(planned, float(event["at"]))
    seen = [scrape["at"] for scrape in data.scrapes]
    if (finished := data.record.get("finished")) is not None:
        seen.append(float(finished))
    return min(planned, max(seen, default=planned))


class _Periods:
    """The summary of any period of a soak. ``end`` is when its window ended."""

    def __init__(self, data: SoakData, threshold: float | None, end: float) -> None:
        self.data = data
        self.threshold = threshold
        self.end = end
        self.counts = Counts(data.scrapes)
        self.nodes = (data.record.get("serving") or {}).get("nodes") or sorted(
            {node for scrape in data.scrapes for node in (scrape.get("engines") or {})}
        )

    def __call__(self, a: float, b: float) -> dict[str, Any]:
        """The period [a, b)."""
        data = self.data

        def within(entries: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
            return [entry for entry in entries if a <= entry.get("at", -math.inf) < b]

        paused_s = paused(data.record.get("pauses") or [], a, min(b, self.end), self.end)
        due = [x for x in data.attempts if a <= x.get("due", x.get("started", -math.inf)) < b]
        scrapes = [s for s in data.scrapes if a < s["at"] <= b]
        calls, turns = _calls(due), _turns(within(data.turns), self.threshold)
        events = within(data.events)
        return {
            "start": round(a, 3),
            "seconds": round(max(0.0, min(b, self.end) - a), 1),
            "calls": calls,
            "turns": turns,
            "gateway": _gateway(self.counts, a, b, paused_s, self.nodes),
            "engines": {node: _engine(self.counts, a, b, paused_s, node) for node in self.nodes},
            "worker": _worker(self.counts, a, b),
            "errors": {
                "turns_failed": turns["failed"],
                "calls_failed": calls["failed"],
                "calls_dropped": calls["ended"]["dropped"],
            },
            "restarts": _restarts(within(data.units), events),
            "guard": _guard(within(data.checks), events, paused_s),
            "scrapes": {
                "n": len(scrapes),
                "failed": _counted(src for s in scrapes for src in (s.get("errors") or {})),
            },
        }


def paused(pauses: Iterable[Mapping[str, Any]], a: float, b: float, end: float) -> float:
    """The seconds of the guard's pauses within [a, b); a pause that did not end lasts until ``end``."""
    return sum(
        (max(0.0, min(pause.get("end") or end, b) - max(pause["start"], a)) for pause in pauses),
        0.0,
    )


def _counted(values: Iterable[Any]) -> dict[str, int]:
    """How often each value occurs, by its text."""
    return dict(sorted(Counter(map(str, values)).items()))


def _rate(count: float, seconds: float) -> float | None:
    return round(count / seconds, 1) if seconds > 0 else None


def _share(part: float, whole: float) -> float | None:
    return round(part / whole, 4) if whole else None


# The calls and their turns


def _calls(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What became of the calls that were due. The service was offered those it accepted, refused and failed; the
    others are the callers' own: skipped, since too many were open, or abandoned."""
    n = Counter(attempt.get("outcome") for attempt in attempts)

    def reasons(outcome: str) -> dict[str, int]:
        return _counted(a.get("reason") for a in attempts if a.get("outcome") == outcome)

    ends = Counter(a.get("ended") for a in attempts if a.get("outcome") == "accepted")
    attempted = n["accepted"] + n["refused"] + n["failed"]
    return {
        "attempted": attempted,
        "accepted": n["accepted"],
        "refused": n["refused"],
        "refused_by": reasons("refused"),
        "failed": n["failed"],
        "failed_by": reasons("failed"),
        "skipped": n["skipped"],
        "abandoned": n["abandoned"],
        "ended": {end: ends[end] for end in ("completed", "dropped", "cut")},
        "refused_share": _share(n["refused"], attempted),
    }


def _turns(turns: Sequence[Mapping[str, Any]], threshold: float | None) -> dict[str, Any]:
    """The measured turns: their replies' latency, one that never came at the callers' timeout, and how many were past
    ``threshold``; and the replies heard to their end, with their pauses."""
    measured = [turn for turn in turns if not turn.get("warmup")]
    samples, censored = v2v_samples(measured, REPLY_TIMEOUT_MS)
    latency = percentiles(samples, censored)
    if threshold is not None:
        over = sum(1 for sample in samples if sample > threshold)
        latency |= {"over_slo": over, "over_slo_share": _share(over, len(samples))}
    heard = replies(measured)
    keys = ("n", "ended_by_state", "with_a_pause", "with_a_pause_over_500_ms", "longest_pause_ms")
    if "concealed_share" in heard:
        keys += ("concealed_share",)
    return {
        "measured": len(measured),
        "failed": sum(1 for turn in measured if "error" in turn),
        "warmup": len(turns) - len(measured),
        "replies": latency,
        "heard": {key: heard[key] for key in keys}
        | {"pause_over_500_ms_share": _share(heard["with_a_pause_over_500_ms"], heard["n"])},
    }


# The services' own counts


class Counts:
    """How much each counter grew between two scrapes of its source in a row, and the gauges at each scrape."""

    def __init__(self, scrapes: Iterable[Mapping[str, Any]]) -> None:
        self.steps: dict[str, list[tuple[float, float, dict[str, float]]]] = defaultdict(list)
        """By source: the times of the two scrapes, and the growth between them."""
        self.values: dict[str, list[tuple[float, Series]]] = defaultdict(list)
        for scrape in sorted(scrapes, key=lambda s: s["at"]):
            for source, series in sources(scrape).items():
                if series is None:
                    continue
                if before := self.values[source]:
                    then_at, then = before[-1]
                    self.steps[source].append((then_at, scrape["at"], increase(then, series)))
                before.append((scrape["at"], series))

    def grown(self, source: str, a: float, b: float) -> tuple[dict[str, float], float]:
        """How much each counter grew over the steps that end in (a, b], and the seconds that they span."""
        total: dict[str, float] = defaultdict(float)
        span = 0.0
        for start, end, step in self.steps[source]:
            if a < end <= b:
                span += end - start
                for key, value in step.items():
                    total[key] += value
        return dict(total), span

    def gauges(self, source: str, a: float, b: float) -> list[Series]:
        return [series for at, series in self.values[source] if a < at <= b]


def increase(before: Series, after: Series) -> dict[str, float]:
    """How much each counter grew. One that went down started again from zero with its process, as one that is new
    did."""
    grown = {}
    for key, value in after.items():
        if is_counter(key):
            then = before.get(key, 0.0)
            grown[key] = value - then if value >= then else value
    return grown


def _matching(series: Series, metric: str, **match: str) -> Iterator[tuple[dict[str, str], float]]:
    """The labels and the value of each series of ``metric`` whose labels hold ``match``."""
    for key, value in series.items():
        name, labels = parse_key(key)
        if name == metric and match.items() <= labels.items():
            yield labels, value


def _sum(series: Series, metric: str, **match: str) -> float:
    return sum(value for _, value in _matching(series, metric, **match))


def _by(series: Series, metric: str, label: str, **match: str) -> dict[str, int]:
    """The sum of a metric for each value of ``label``, without those that are zero."""
    found: dict[str, float] = defaultdict(float)
    for labels, value in _matching(series, metric, **match):
        found[labels.get(label, "")] += value
    return {key: round(value) for key, value in sorted(found.items()) if round(value)}


def _gauge(
    rows: Iterable[Series], metric: str, over: Any = sum, **match: str
) -> dict[str, float | int]:
    """A gauge's mean and its highest value over a period's scrapes; ``over`` joins its series within a scrape."""
    found = [[value for _, value in _matching(series, metric, **match)] for series in rows]
    values = [over(row) for row in found if row]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 4),
        "max": round(max(values), 4),
    }


def _gateway(
    counts: Counts, a: float, b: float, paused_s: float, nodes: Sequence[str]
) -> dict[str, Any]:
    """What the gateway counted: the calls' service level, the requests of each class, the agents' tokens a second
    while the soak was not paused, and the state of each engine."""
    grown, span = counts.grown("gateway", a, b)
    rows = counts.gauges("gateway", a, b)
    active = max(0.0, span - paused_s)
    realtime, agents = {"class": "realtime"}, {"class": "background"}
    valid = _sum(grown, "flatshare_gateway_sli_valid_total", **realtime)
    good = _sum(grown, "flatshare_gateway_sli_good_total", **realtime)
    tokens = "flatshare_gateway_usage_tokens_total"
    prompt = _sum(grown, tokens, kind="prompt", **agents)
    completion = _sum(grown, tokens, kind="completion", **agents)
    state = "flatshare_gateway_engine_state"
    several = any(labels.get("node") for row in rows for labels, _ in _matching(row, state))
    found: dict[str, Any] = {
        "span_s": round(span, 1),
        "realtime_sli": {
            "valid": round(valid),
            "good": round(good),
            "good_share": _share(good, valid),
        },
        "realtime": _requests(grown, **realtime),
        "background": _requests(grown, **agents)
        | {
            "prompt_tokens_per_s": _rate(prompt, active),
            "completion_tokens_per_s": _rate(completion, active),
            "tokens_per_s": _rate(prompt + completion, active),
        },
        "in_flight": {
            slo_class: _gauge(rows, "flatshare_gateway_in_flight", **{"class": slo_class})
            for slo_class in ("realtime", "background")
        },
        "upstream_errors": _by(grown, "flatshare_gateway_upstream_errors_total", "kind"),
        "error_events": _by(grown, "flatshare_gateway_error_events_total", "type"),
        "engine_state": {
            node: _counted(
                labels.get("state", "")
                for row in rows
                for labels, value in _matching(row, state, **({"node": node} if several else {}))
                if value == 1
            )
            for node in nodes
        },
    }
    if several:
        found["nodes"] = {node: _node(grown, rows, node) for node in nodes}
        refused = "flatshare_gateway_placements_refused_total"
        found["placements_refused"] = _by(grown, refused, "reason")
    return found


def _requests(grown: Series, **slo_class: str) -> dict[str, Any]:
    """The requests of a class: offered, admitted, and ended by outcome, where any but a completed or a cancelled one
    failed."""
    outcomes = _by(grown, "flatshare_gateway_requests_terminal_total", "outcome", **slo_class)
    ended = sum(outcomes.values())
    completed, cancelled = outcomes.get("completed", 0), outcomes.get("cancelled", 0)
    return {
        "offered": round(_sum(grown, "flatshare_gateway_requests_offered_total", **slo_class)),
        "admitted": round(_sum(grown, "flatshare_gateway_requests_admitted_total", **slo_class)),
        "ended": ended,
        "completed": completed,
        "cancelled": cancelled,
        "failed": ended - completed - cancelled,
        "outcomes": outcomes,
    }


def _node(grown: Series, rows: Sequence[Series], node: str) -> dict[str, Any]:
    """How a gateway with several GPU nodes used one of them."""

    def scrapes(gauge: str) -> int:
        return sum(1 for row in rows if row.get(f'{gauge}{{node="{node}"}}') == 1)

    return {
        "healthy_scrapes": scrapes("flatshare_gateway_node_healthy"),
        "covering_scrapes": scrapes("flatshare_gateway_node_covering"),
        "placements": _by(grown, "flatshare_gateway_placements_total", "reason", node=node),
        "retries": round(_sum(grown, "flatshare_gateway_node_retries_total", node=node)),
    }


def _engine(counts: Counts, a: float, b: float, paused_s: float, node: str) -> dict[str, Any]:
    grown, span = counts.grown(f"engine/{node}", a, b)
    rows = counts.gauges(f"engine/{node}", a, b)
    active = max(0.0, span - paused_s)
    queries = _sum(grown, "vllm:prefix_cache_queries_total")
    return {
        "scrapes": len(rows),
        "preemptions": round(_sum(grown, "vllm:num_preemptions_total")),
        "kv_cache_usage": _gauge(rows, "vllm:kv_cache_usage_perc", statistics.fmean),
        "running": _gauge(rows, "vllm:num_requests_running"),
        "waiting": _gauge(rows, "vllm:num_requests_waiting"),
        "prompt_tokens_per_s": _rate(_sum(grown, "vllm:prompt_tokens_total"), active),
        "generation_tokens_per_s": _rate(_sum(grown, "vllm:generation_tokens_total"), active),
        "prefix_cache_hit_share": _share(_sum(grown, "vllm:prefix_cache_hits_total"), queries),
        "finished": _by(grown, "vllm:request_success_total", "finished_reason"),
    }


def _worker(counts: Counts, a: float, b: float) -> dict[str, Any]:
    """The calls that the voice worker carried at each scrape, and those it refused, which it counts from its start."""
    refused = 0.0
    values = [(at, row.get("refused")) for at, row in counts.values["worker"]]
    for (_, then), (at, now) in itertools.pairwise(values):
        if a < at <= b and then is not None and now is not None:
            refused += now - then if now >= then else now
    rows = counts.gauges("worker", a, b)
    return {"active_calls": _gauge(rows, "active_calls"), "refused": round(refused)}


# What went wrong


def _restarts(
    units: Iterable[Mapping[str, Any]], events: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """What the journals say of each unit, the processes that restarted, the scrapes that failed, and the soak's own
    programs that ended early."""
    by_unit: dict[str, Counter[str]] = defaultdict(Counter)
    for line in units:
        message, unit = str(line.get("message", "")), str(line.get("unit"))
        for verb in ("Started", "Stopped", "Reloaded"):
            if message.startswith(f"{verb} "):
                by_unit[unit][verb.lower()] += 1
        if "Failed with result" in message:
            by_unit[unit]["failed"] += 1
        elif is_failure(message):
            by_unit[unit]["exited"] += 1
        if "Scheduled restart job" in message:
            by_unit[unit]["restart_scheduled"] += 1
    kinds = Counter(event.get("event") for event in events)

    def by_source(kind: str) -> dict[str, int]:
        return _counted(event.get("source") for event in events if event.get("event") == kind)

    return {
        "units": {unit: dict(sorted(counts.items())) for unit, counts in sorted(by_unit.items())},
        "unit_changes": kinds["unit_changed"],
        "counter_resets": by_source("counter_reset"),
        "scrapes_failed": by_source("scrape_failed"),
        "calls_runs_ended": kinds["calls_ended"],
        "agents_runs_ended": kinds["agents_ended"],
    }


def _guard(
    checks: Iterable[Mapping[str, Any]], events: Iterable[Mapping[str, Any]], paused_s: float
) -> dict[str, Any]:
    kinds = Counter(event.get("event") for event in events)
    return {
        "checks": _counted(check.get("verdict") for check in checks),
        "taken": kinds["guard_taken"],
        "blind": kinds["guard_blind"],
        "pauses": kinds["load_paused"],
        "paused_s": round(paused_s, 1),
    }


# As text


def _number(value: float | None, form: str = ",.0f") -> str:
    return "-" if value is None else format(value, form)


def render_hour(period: Mapping[str, Any]) -> str:
    """A period's headline numbers in one line."""
    calls, turns, gateway = period["calls"], period["turns"], period["gateway"]
    refused = ", ".join(f"{reason} {n}" for reason, n in calls["refused_by"].items())
    parts = [
        f"calls {calls['attempted']} (accepted {calls['accepted']}, refused {calls['refused']}"
        f"{': ' + refused if refused else ''}, failed {calls['failed']})",
        f"turns {turns['measured']} ({turns['failed']} failed)",
        f"replies p95 {_number(turns['replies'].get('p95'))} ms",
    ]
    if (late := turns["replies"].get("over_slo_share")) is not None:
        parts[-1] += f", {late:.1%} over the SLO"
    background = gateway["background"]
    parts += [
        f"pauses over 500 ms {turns['heard']['with_a_pause_over_500_ms']}",
        f"realtime SLI {_number(gateway['realtime_sli']['good_share'], '.3f')}",
        f"background {_number(background['tokens_per_s'])} tok/s "
        f"({background['completed']} completed, {background['failed']} failed)",
    ]
    if period["guard"]["paused_s"]:
        parts.append(f"paused {period['guard']['paused_s']:.0f} s")
    return "; ".join(parts)


def render_markdown(summary: Mapping[str, Any]) -> str:
    """summary.md: a row for each hour, and one for the whole window."""
    lines = ["# Soak summary", ""]
    if not (window := summary.get("window")):
        return "\n".join([*lines, "The soak's window never started.", ""])
    slo = summary.get("slo")
    started = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(window["start"]))
    objective = "no SLO reference given."
    if slo:
        objective = (
            f"the SLO {slo['threshold_ms']:,.0f} ms (voice alone's p95 {slo['reference_p95_ms']:,.0f} ms + "
            f"{slo['margin_ms']:g} ms)."
        )
    lines += [
        f"{window['hours']:g} h from {started}, ended by {summary.get('ended_by')}; {objective}",
        "",
        "| Hour | Calls | Accepted | Refused | Failed | Turns | Failed turns | p95 (ms) | Over the SLO | Pauses > 500 ms "
        "| Realtime SLI | Background tok/s | Background done / failed | Restarts | Paused (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    hours = [(str(hour["hour"]), hour) for hour in summary["hours"]]
    for label, period in [*hours, ("all", summary["overall"])]:
        calls, turns, gateway = period["calls"], period["turns"], period["gateway"]
        background = gateway["background"]
        cells = (
            label,
            calls["attempted"],
            calls["accepted"],
            calls["refused"],
            calls["failed"],
            turns["measured"],
            turns["failed"],
            _number(turns["replies"].get("p95")),
            _number(turns["replies"].get("over_slo_share"), ".1%"),
            turns["heard"]["with_a_pause_over_500_ms"],
            _number(gateway["realtime_sli"]["good_share"], ".3f"),
            _number(background["tokens_per_s"]),
            f"{background['completed']} / {background['failed']}",
            sum(
                counts.get("failed", 0) + counts.get("restart_scheduled", 0)
                for counts in period["restarts"]["units"].values()
            ),
            f"{period['guard']['paused_s']:.0f}",
        )
        lines.append(f"| {' | '.join(map(str, cells))} |")
    return "\n".join([*lines, ""])


def write_summary(out: Path, summary: Mapping[str, Any]) -> None:
    """Write summary.json and summary.md into ``out``."""
    replace_text(out / "summary.json", json.dumps(summary, indent=1) + "\n")
    replace_text(out / "summary.md", render_markdown(summary))
