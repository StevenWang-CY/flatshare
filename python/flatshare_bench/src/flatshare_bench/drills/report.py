"""A drill's record as text (:func:`report`), and the phases of a server's start, from its journal
(:func:`start_phases`)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from flatshare_bench.protocol import SloClass
from flatshare_stats import summarize

Rows = Sequence[Mapping[str, Any]]
CLASSES = tuple(slo_class.value for slo_class in SloClass)


def report(record: Mapping[str, Any], event: float | None = None, label: str = "the event") -> str:
    """How each class's streams ended, what each plane's probe got, and when the engine was empty, with times from
    ``event``, by default the record's own. ``label`` names it."""
    event = record.get("event") if event is None else event
    lines = []
    for slo_class in CLASSES:
        if mine := [s for s in record["streams"] if s["slo_class"] == slo_class]:
            lines.append(f"{slo_class}: {len(mine)} streams: {_counts(s['end'] for s in mine)}")
            ends = [s["ended"] for s in mine if s["ended"] is not None and event is not None]
            if after := [1000 * (at - event) for at in ends if at >= event]:
                median = summarize(after)["p50"]
                lines.append(
                    f"  ended {median:,.0f} ms after {label} at the median, {max(after):,.0f} ms at most"
                )
            errors = sorted({s["error"] for s in mine if s["error"]})
            lines += [f"  error: {error}" for error in errors]
    lines += _probe_lines(record["probe"], event, label)
    lines += _engine_lines(record.get("engine", []), event, label)
    return "\n".join(lines)


def _counts(outcomes: Iterable[str]) -> str:
    return ", ".join(f"{n} {outcome}" for outcome, n in sorted(Counter(outcomes).items()))


def _probe_lines(probe: Mapping[str, Any], event: float | None, label: str) -> list[str]:
    attempts = probe["attempts"]
    if attempts and not isinstance(attempts[0], Mapping):
        return [_first_probe_line(probe, event, label)]
    if not attempts:
        return ["probe: none (the record has no event)"]
    lines = []
    for slo_class in CLASSES:
        if not (mine := [a for a in attempts if a["slo_class"] == slo_class]):
            continue
        failed = [a for a in mine if a["outcome"] != "ok"]
        answered = [a["answered"] for a in mine if a["outcome"] == "ok"]
        line = f"probe, {slo_class}: {len(mine)} attempts"
        line += f" ({_counts(a['outcome'] for a in failed)})" if failed else ", none failed"
        if not answered:
            line += "; no success before its deadline"
        elif event is not None:
            line += f"; the first success answered {min(answered) - event:,.1f} s after {label}"
            if failed:
                last = max(a["sent"] for a in failed)
                line += f", the last failure sent {last - event:,.1f} s after it"
        if took := [a["answered"] - a["sent"] for a in mine if a["answered"] is not None]:
            line += f"; the slowest took {max(took):,.2f} s"
        lines.append(line)
    return lines


def _first_probe_line(probe: Mapping[str, Any], event: float | None, label: str) -> str:
    """The probe of the first records, which ran after the streams: (sent, outcome) pairs."""
    failed = [outcome for _, outcome in probe["attempts"] if outcome != "ok"]
    line = f"probe: {len(probe['attempts'])} attempts" + (f" ({_counts(failed)})" if failed else "")
    if probe.get("recovered") is None:
        return line + "; no success before its deadline"
    if event is None:
        return line
    return line + f"; the first success {probe['recovered'] - event:,.1f} s after {label}"


def _engine_lines(samples: Rows, event: float | None, label: str) -> list[str]:
    if not samples or event is None:
        return [f"engine: {len(samples)} samples"] if samples else []
    before = [s for s in samples if s["at"] < event and s["running"] is not None]
    after = [s for s in samples if s["at"] >= event]
    parts = []
    if before:
        last = before[-1]
        parts.append(
            f"{last['running']:.0f} running and {last['waiting']:.0f} waiting before {label}"
        )
    if unanswered := [s for s in after if s["error"]]:
        since, until = unanswered[0]["at"] - event, unanswered[-1]["at"] - event
        parts.append(
            f"no answer from {since:,.1f} to {until:,.1f} s after it ({unanswered[0]['error']})"
        )
    if idle := [s["at"] - event for s in after if s["running"] == 0]:
        parts.append(f"none running from {idle[0]:,.1f} s after it")
    elif after and (running := after[-1]["running"]) is not None:
        at = after[-1]["at"] - event
        parts.append(f"{running:.0f} still running at the last sample, {at:,.1f} s after it")
    return [f"engine: {'; '.join(parts)}"] if parts else []


START_PHASES = (
    ("the unit starts", r"systemd\[\d+\]: Starting "),
    ("the API server is up", r"\(APIServer pid=\d+\) INFO .*\bversion \d+\.\d+"),
    ("the engine process is up", r"Initializing a V1 LLM engine"),
    ("the weights are loaded", r"Model loading took"),
    ("the KV cache is allocated", r"GPU KV cache size:"),
    ("the CUDA graphs are captured", r"Graph capturing finished in"),
    ("the engine is initialized", r"init engine \(profile, create kv cache, warmup model\) took"),
    (
        "the server listens",
        r"Starting vLLM server on|Uvicorn running on|Application startup complete",
    ),
    ("the unit is ready (its health check)", r"systemd\[\d+\]: Started "),
)
"""The phases of a server's start, and the line of its journal that marks each: vLLM's, uvicorn's, and systemd's, which
says "Started" once the unit's health check has passed."""
AT_LAST = frozenset({"the CUDA graphs are captured"})
"""The phases timed at their last line. A vLLM that sizes its own KV cache captures the graphs twice, first to measure
what they take."""


def start_phases(journal: str) -> list[tuple[str, float]]:
    """The phases that the journal (``journalctl -o short-unix``) shows of the last start, each with the seconds since
    it began."""
    stamped = []
    for line in journal.splitlines():
        at, _, rest = line.partition(" ")
        if at.replace(".", "", 1).isdigit():
            stamped.append((float(at), rest))
    starts = [i for i, (_, rest) in enumerate(stamped) if re.search(START_PHASES[0][1], rest)]
    if not starts:
        return []
    last = stamped[starts[-1] :]
    phases = []
    for name, pattern in START_PHASES:
        if marked := [at for at, rest in last if re.search(pattern, rest)]:
            at = marked[-1] if name in AT_LAST else marked[0]
            phases.append((name, round(at - last[0][0], 1)))
    return phases
