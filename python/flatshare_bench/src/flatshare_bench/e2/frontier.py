"""The two files of a report: frontier.csv, a row a run, and frontier.md, the same as tables (:class:`Tables`)."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flatshare_bench.e2.report import (
    ADMISSION_COLUMNS,
    COLUMNS,
    CPU_TIER_COLUMNS,
    FIRST_SCHEDULE,
    GPU_COLUMNS,
    OPTIONAL,
    REPLY_TIMEOUT_MS,
    SLO_MARGIN_MS,
    STACKED,
    WINDOW_COLUMNS,
    WORKER_COLUMNS,
    Row,
    arm_order,
    configuration,
    configurations,
    stage_waterfall,
    voice_slo,
)
from flatshare_bench.e2.summary import GOODPUT_WINDOW_S, WATERFALL


def write_report(rows: Sequence[Row], out_dir: Path) -> list[Path]:
    """Write frontier.csv and frontier.md into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table, text = out_dir / "frontier.csv", out_dir / "frontier.md"
    with table.open("w", newline="") as f:
        columns = [*COLUMNS, *(column for group in _measured(rows) for column in group)]
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    text.write_text(Tables(rows).markdown())
    return [table, text]


def _measured(rows: Sequence[Row]) -> list[tuple[str, ...]]:
    """The groups of OPTIONAL columns that some run has."""
    return [group for group in OPTIONAL if any(r[c] is not None for r in rows for c in group)]


class Tables:
    """frontier.md: a section for each workload with its latency objective and a table for each arm, then a table for
    each group of columns that the runs have."""

    def __init__(self, rows: Sequence[Row]) -> None:
        self.rows = rows
        self.groups = {configuration(g): g for g in configurations(rows)}
        self.columns = _measured(rows)
        self.gpu = GPU_COLUMNS in self.columns
        self.window = WINDOW_COLUMNS in self.columns
        self.nodes = len({r["node"] for r in rows if r["node"]}) > 1
        """Whether the runs were on several GPU nodes, and each is named with its own."""

    def markdown(self) -> str:
        lines = ["# E2 frontier", "", self._intro()]
        workloads: dict[str, list[Row]] = {}
        for row in self.rows:
            workloads.setdefault(row["workload"], []).append(row)
        for workload, members in workloads.items():
            lines += ["", f"## Workload: {workload}", "", self._objective(members[0])]
            for arm in sorted({r["arm"] for r in members}, key=arm_order):
                lines += ["", f"### Arm {arm}" if arm else "### Configurations", ""]
                lines += self._arm([r for r in members if r["arm"] == arm])
        if WORKER_COLUMNS in self.columns:
            lines += self._stages()
        if ADMISSION_COLUMNS in self.columns:
            lines += self._admission()
        if CPU_TIER_COLUMNS in self.columns:
            lines += self._cpu_tier()
        if cells := stage_waterfall(self.rows):
            lines += _waterfall(cells)
        return "\n".join(lines) + "\n"

    def _intro(self) -> str:
        text = (
            "Background goodput (prompt and completion tokens per second of the agent requests that "
            "completed during the calls) against voice-to-voice latency in ms, by workload: the agents' "
            "corpus (`[agents] data`) and the number of callers, since points of different workloads "
            "are not compared. • marks the points on their arm's frontier in their workload, where "
            "the arm has more than one configuration. The realtime first byte is the gateway's, from "
            "its request log. Refused counts the gateway's "
            "admission point and the engine's queue limits; — is a count the point's gateway or engine "
            "does not keep. A failed turn, one the agent did not answer within the callers' reply "
            f"timeout, counts as a V2V sample censored at {REPLY_TIMEOUT_MS:,.0f} ms, so that ≥ marks a "
            "percentile it sets; a configuration with failed turns is not placed on the frontier."
        )
        if any(len(g["runs"]) > 1 for g in self.groups.values()):
            text += (
                " A point measured in several campaigns lists each run by its campaign, then the median "
                "and range (min\N{EN DASH}max) over its runs, where the frontier places it."
            )
        if self.window:
            text += (
                f" Beside the goodput over each point's whole calls, whose length differs by "
                f"configuration, is its goodput over their first {GOODPUT_WINDOW_S:.0f} s, the same span "
                f"for every point; † marks one over a point's whole calls, which lasted less."
            )
        if self.gpu:
            text += " SM clock (MHz) and temperature (°C) are the GPU's during the calls."
        if self.nodes:
            text += (
                " The points ran on more than one GPU node of the same card: each run names its node, and the runs "
                "of one arm file on several nodes are repeats of one configuration."
            )
        return text

    def _objective(self, row: Row) -> str:
        """The latency objective of ``row``'s workload, in a sentence."""
        if not row["callers"]:
            return (
                "Points without calls: the agents alone on the card, each over a fixed window (`[agents] window_s`) "
                "where a point with calls is measured over its calls. No voice SLO applies and nothing is placed on a "
                "frontier; the background goodput is the measure."
            )
        slo = voice_slo(self.groups.values(), row)
        if slo is None:
            return f"No point of voice alone with {row['callers']} callers sets a voice SLO."
        allowed, alone = slo
        return (
            f"The voice SLO allows a V2V p95 of {allowed:,.0f} ms, {SLO_MARGIN_MS:.0f} ms above voice "
            f"alone with as many callers ({', '.join(alone)}: {allowed - SLO_MARGIN_MS:,.0f} ms)."
        )

    def _name(self, row: Row) -> str:
        """A run's name: its point, with its campaign where the configuration has several runs, and its node."""
        within = [row["campaign"]] if len(self.groups[configuration(row)]["runs"]) > 1 else []
        if self.nodes and row["node"]:
            within.append(row["node"])
        return f"{row['point']} ({', '.join(within)})" if within else row["point"]

    # An arm's table

    def _arm(self, rows: Sequence[Row]) -> list[str]:
        """A line for each run, and for a repeated configuration another with its medians. An arm of one configuration
        marks no frontier: it is its own."""
        window = f" First {GOODPUT_WINDOW_S:.0f} s |" if self.window else ""
        header = (
            f"| Point | | Sessions | Background tokens/s |{window} Requests/s | V2V p50 | V2V p95 "
            "| V2V p99 | Failed turns | Agent TTFT p50 / p99 | Realtime first byte p95 | Preemptions "
            "| Shed / refused / resubmitted |"
        )
        align = "|---|---|---:|---:|" + ("---:|" if self.window else "")
        align += "---:|---:|---:|---:|---:|---:|---:|---:|---|"
        if self.gpu:
            header += " SM clock p50 | Max temp |"
            align += "---:|---:|"
        lines = [header, align]
        several = len({configuration(r) for r in rows}) > 1
        for row in rows:
            group = self.groups[configuration(row)]
            repeated = len(group["runs"]) > 1
            lines.append(self._run(row, repeated, several))
            if repeated and row is group["runs"][-1]:
                lines.append(self._medians(group, several))
        return lines

    def _run(self, r: Row, repeated: bool, several: bool) -> str:
        name = self._name(r) if repeated else f"{self._name(r)}: {r['label']}"
        mark = "•" if r["frontier"] and several and not repeated else ""
        window = ""
        if self.window:
            goodput = _cell(r["fixed_window_tokens_per_s"])
            window = f" {goodput}{' †' if _short(r) and goodput != '—' else ''} |"
        failed = f"{r['voice_errors']} of {r['voice_turns']}" if r["callers"] else "—"
        line = (
            f"| {name} | {mark} | {r['sessions']} "
            f"| {_cell(r['background_tokens_per_s'])} |{window} "
            f"{_cell(r['background_requests_per_s'], 2)} "
            f"| {_v2v(r['v2v_p50_ms'])} | {_v2v(r['v2v_p95_ms'])} | {_v2v(r['v2v_p99_ms'])} "
            f"| {failed} | {_cell(r['agent_ttft_p50_ms'])} / {_cell(r['agent_ttft_p99_ms'])} "
            f"| {_cell(r['realtime_first_byte_p95_ms'])} | {_cell(r['engine_preemptions'])} "
            f"| {' / '.join(_cell(r[k]) for k in ('shed', 'refused', 'resubmitted'))} |"
        )
        if self.gpu:
            line += f" {_cell(r['gpu_sm_clock_p50_mhz'])} | {_cell(r['gpu_temperature_max_c'])} |"
        return line

    def _medians(self, group: Row, several: bool) -> str:
        """The median and the range of each column over a configuration's runs."""
        runs, first = group["runs"], group["runs"][0]

        def spread(column: str) -> str:
            values = [r[column] for r in runs if r[column] is not None]
            if not values:
                return "—"
            median = group[column]
            if column.startswith("v2v_"):
                return f"{_v2v(median)} ({_v2v(min(values))}\N{EN DASH}{_v2v(max(values))})"
            # A median between two counts of failed turns keeps its half.
            digits = 1 if column == "voice_errors" and not float(median).is_integer() else 0
            return f"{_cell(median, digits)} ({_cell(min(values))}\N{EN DASH}{_cell(max(values))})"

        window = ""
        if self.window:
            window = (
                f" {spread('fixed_window_tokens_per_s')}{' †' if any(map(_short, runs)) else ''} |"
            )
        line = (
            f"| {first['point']}: {first['label']}; median (range) of {len(runs)} runs "
            f"| {'•' if group['frontier'] and several else ''} | {first['sessions']} "
            f"| {spread('background_tokens_per_s')} |{window} | {spread('v2v_p50_ms')} "
            f"| {spread('v2v_p95_ms')} | {spread('v2v_p99_ms')} "
            f"| {spread('voice_errors') if first['callers'] else '—'} "
            f"| {spread('agent_ttft_p50_ms')} / {spread('agent_ttft_p99_ms')} "
            f"| {spread('realtime_first_byte_p95_ms')} | | |"
        )
        return line + (" | |" if self.gpu else "")

    # The tables of the columns that only some runs have

    def _stages(self) -> list[str]:
        timed = [r for r in self.rows if any(r[column] is not None for column in WORKER_COLUMNS)]
        intro = (
            "The voice worker's own timing of each turn, p50 / p95 in ms: from the end of the caller's "
            "speech (VAD) to the final transcript and to the end-of-turn decision; from the LLM request "
            "to its first token and to the first sentence handed to TTS; from the end-of-turn decision "
            "to that sentence; from that sentence to its first audio; and from the end of speech to the "
            "reply's first audio frame on the track. Events are those the worker sent the gateway, "
            "dropped from its queue and failed to deliver."
        )
        if untimed := len(self.rows) - len(timed):
            intro += (
                f" {untimed} point{'' if untimed == 1 else 's'} without the worker's turn lines "
                f"{'is' if untimed == 1 else 'are'} left out."
            )
        lines = [
            "",
            "## Voice turn stages",
            "",
            intro,
            "",
            "| Point | Transcript | End of turn | LLM first token | LLM first sentence "
            "| Turn to first sentence | TTS first audio | End to end | Events sent / dropped / failed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in timed:
            stages = [
                " / ".join(_cell(r[f"{stage.removesuffix('_ms')}_{q}_ms"]) for q in ("p50", "p95"))
                for stage in WATERFALL
            ]
            events = " / ".join(_cell(r[f"events_{k}"]) for k in ("sent", "dropped", "failed"))
            lines.append(f"| {self._name(r)} | {' | '.join(stages)} | {events} |")
        return lines

    def _admission(self) -> list[str]:
        lines = [
            "",
            "## The lifecycle policy",
            "",
            'What the gateway\'s lifecycle policy (`policy = "lifecycle"`; `leaseholder` in the records '
            "from before the project's rename) did in each point that ran it: the background requests "
            "its admission point deferred, by what held them back when they arrived (the KV headroom "
            "first, then the critical window's prefill budget), and the realtime replies it capped at "
            "`degrade_max_tokens` because the headroom was not there, of the realtime requests it "
            "admitted. A mechanism that deferred or capped nothing did not act in that point.",
            "",
            "| Point | Deferred by the headroom | Deferred by the critical window | Degraded replies |",
            "|---|---:|---:|---:|",
        ]
        for r in self.rows:
            if r["deferred_headroom"] is None:
                continue
            degraded = f"{_cell(r['degraded_replies'])} of {_cell(r['realtime_replies'])}"
            if r["degraded_share"] is not None:
                degraded += f" ({r['degraded_share']:.0%})"
            lines.append(
                f"| {self._name(r)} | {_cell(r['deferred_headroom'])} | {_cell(r['deferred_critical'])} "
                f"| {degraded} |"
            )
        return lines

    def _cpu_tier(self) -> list[str]:
        lines = [
            "",
            "## The engine's prompt tokens and its CPU tier",
            "",
            "vLLM's own counts over the calls, in tokens. vLLM 0.32 counts a request's prompt tokens by "
            "where they came from only at its first scheduling: computed, hit in the GPU pool, or loaded "
            "from the CPU tier; a preempted request's resume is in none of them. The CPU tier counts "
            "every load into the GPU pool and every store from it, resumes included, in bytes, given "
            "here in tokens at the bytes of KV a token takes in the engine's pool (its KV cache's bytes "
            "over its tokens; `kv_bytes_per_token` in frontier.csv). Loaded beyond first scheduling is "
            "the CPU tier's loads less its hits at first scheduling: the loads of requests resumed after "
            "a preemption, give or take those of requests whose load and first scheduling are not both "
            "within the calls (one falls before or after them, or the request is aborted in between). "
            "How much of a resumed request's prompt was computed again, no counter shows.",
            "",
            "| Point | Preemptions | Computed at first scheduling | GPU-pool hits at first scheduling "
            "| CPU-tier hits at first scheduling | Loaded from the CPU tier "
            "| Loaded beyond first scheduling | Stored to the CPU tier |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in self.rows:
            if all(r[column] is None for column in CPU_TIER_COLUMNS):
                continue
            loaded, hits = r["cpu_tier_loaded_tokens"], r["first_schedule_cpu_hit_tokens"]
            counts = (
                r["engine_preemptions"],
                *(r[column] for column in FIRST_SCHEDULE.values()),
                loaded,
                None if loaded is None or hits is None else loaded - hits,
                r["cpu_tier_stored_tokens"],
            )
            lines.append(f"| {self._name(r)} | {' | '.join(map(_cell, counts))} |")
        return lines


def _waterfall(cells: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "",
        "## Stage waterfall",
        "",
        "Each configuration's voice turn as stages that follow one another, in ms, the mean over the "
        "replies of its runs: the end-of-turn decision after the end of speech (endpointing), the "
        "reply's first sentence after that decision and its first audio from TTS, as the voice "
        "worker times them, then the rest of the callers' V2V, transport and playout. The four add "
        "up to the mean V2V. The LLM's own first token is timed from its request, which under "
        "preemptive generation starts at the final transcript, before the end of the turn, so it is "
        "not a stage of its own. Its V2V p50 and p95 pool the replies of the configuration's runs, "
        "where the tables above give the median of the runs' own.",
        "",
        "| Configuration | Runs | Replies | Endpointing | Reply to first sentence "
        "| TTS first audio | Transport and playout | Mean V2V | Pooled V2V p50 | Pooled V2V p95 "
        "| LLM first token |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    columns = (*STACKED, "transport_ms", "v2v_mean_ms", "v2v_p50_ms", "v2v_p95_ms", "llm_ttft_ms")
    for c in cells:
        times = " | ".join(_cell(c[column]) for column in columns)
        lines.append(f"| {c['point']}: {c['label']} | {c['runs']} | {c['replies']} | {times} |")
    return lines


def _short(row: Row) -> bool:
    """Whether a run's calls lasted less than the fixed window."""
    return row["fixed_window_s"] is not None and row["fixed_window_s"] < GOODPUT_WINDOW_S


def _cell(value: Any, digits: int = 0) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _v2v(value: float | None) -> str:
    """A latency's cell; ≥ marks one that a failed turn sets."""
    return ("≥" if value is not None and value >= REPLY_TIMEOUT_MS else "") + _cell(value)
