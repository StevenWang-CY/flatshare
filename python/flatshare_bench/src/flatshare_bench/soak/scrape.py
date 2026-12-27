"""What the service says of itself, asked once a minute (:class:`Scraper`), as a production scraper asks it:

- the gateway's ``/metrics``, and ``/nodes`` when it has several GPU nodes;
- each engine's ``/metrics``, through the gateway;
- the voice worker's status file;
- the state of the control host's Flatshare units, and what its journal says of them since the last scrape: starts,
  stops and failures, a failure with the unit's own last lines.

Every scrape is kept whole in ``scrapes/HOUR.gz``, and the series that the summary reads go to ``series.jsonl``, a line
a scrape. A counter that went down, because its process restarted, is an event.
"""

from __future__ import annotations

import functools
import gzip
import json
import math
import re
import subprocess
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.host import Systemd
from flatshare_bench.transport import client
from flatshare_stats import metric_samples

GATEWAY_KEPT = (
    "flatshare_gateway_requests_total",
    "flatshare_gateway_requests_offered_total",
    "flatshare_gateway_requests_admitted_total",
    "flatshare_gateway_requests_terminal_total",
    "flatshare_gateway_request_outcomes_total",
    "flatshare_gateway_sli_valid_total",
    "flatshare_gateway_sli_good_total",
    "flatshare_gateway_usage_tokens_total",
    "flatshare_gateway_in_flight",
    "flatshare_gateway_streams_active",
    "flatshare_gateway_buffered_body_bytes",
    "flatshare_gateway_predecessor_in_flight",
    "flatshare_gateway_upstream_errors_total",
    "flatshare_gateway_error_events_total",
    "flatshare_gateway_first_byte_seconds_sum",
    "flatshare_gateway_first_byte_seconds_count",
    "flatshare_gateway_engine_state",
    "flatshare_gateway_node_ready",
    "flatshare_gateway_canary_probes_total",
    "flatshare_gateway_admission_admitted_total",
    "flatshare_gateway_admission_waiting",
    "flatshare_gateway_admission_refused_total",
    "flatshare_gateway_admission_resubmits_total",
    "flatshare_gateway_admission_deferred_total",
    "flatshare_gateway_admission_degraded_total",
    "flatshare_gateway_events_total",
    "flatshare_gateway_node_healthy",
    "flatshare_gateway_node_component_healthy",
    "flatshare_gateway_node_sessions",
    "flatshare_gateway_node_in_flight",
    "flatshare_gateway_node_covering",
    "flatshare_gateway_node_failover_waiting",
    "flatshare_gateway_placements_total",
    "flatshare_gateway_placements_refused_total",
    "flatshare_gateway_node_retries_total",
)
"""The gateway's series that a soak keeps. The raw scrapes have the others."""
ENGINE_KEPT = (
    "vllm:num_preemptions_total",
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:prompt_tokens_by_source_total",
    "vllm:request_success_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:kv_offload_load_bytes_total",
    "vllm:kv_offload_store_bytes_total",
)
"""vLLM's series that a soak keeps of each engine."""
DROPPED_LABELS = frozenset({"model_name"})
"""vLLM names its model by its path in the cache, under the home directory."""
WORKER_KEPT = ("active_calls", "max_calls", "admitting", "refused")
"""What a soak keeps of the voice worker's status."""
SCRAPE_TIMEOUT_S = 10.0
FAILURE_LINES = 20
"""How many of its own last lines are kept when a unit fails."""
_REQUEST_LINE = re.compile(r'"message": ?"request"')


def series_key(name: str, labels: Mapping[str, str]) -> str:
    """A series as the record names it: its metric, then its labels by name, their values escaped as Prometheus
    escapes them."""
    kept = sorted((k, v) for k, v in labels.items() if k not in DROPPED_LABELS)
    if not kept:
        return name
    escaped = (v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") for _, v in kept)
    pairs = (f'{k}="{v}"' for (k, _), v in zip(kept, escaped, strict=True))
    return f"{name}{{{','.join(pairs)}}}"


@functools.cache
def parse_key(key: str) -> tuple[str, dict[str, str]]:
    """The metric and the labels of a :func:`series_key`."""
    name, brace, _ = key.partition("{")
    labels = next((labels for _, labels, _ in metric_samples(f"{key} 0")), {}) if brace else {}
    return name, labels


def kept_series(exposition: str, names: Collection[str]) -> dict[str, float]:
    """The samples of the metrics ``names``, by series key. Two that differ only in a dropped label are added up."""
    found: dict[str, float] = {}
    for name, labels, value in metric_samples(exposition, names):
        if math.isfinite(value):
            key = series_key(name, labels)
            found[key] = found.get(key, 0.0) + value
    return found


def worker_series(status: Mapping[str, Any] | None) -> dict[str, float] | None:
    """The worker's status as series, a flag as 1 or 0; None without a status."""
    if status is None:
        return None
    return {
        key: float(status[key])
        for key in WORKER_KEPT
        if isinstance(status.get(key), (bool, int, float))
    }


class SoakSystemd(Systemd):
    """The host's user units, as a soak reads them: the state of every Flatshare unit, and the journal about them."""

    def units(self) -> dict[str, dict[str, str]]:
        """Each Flatshare unit that the user manager knows, with its state."""
        listing = self("list-units", "flatshare-*", "--all", "--plain", "--no-legend", "--no-pager")
        names = [line.split()[0] for line in listing.splitlines() if line.strip()]
        if not names:
            return {}
        shown = self("show", *names, "--property=Id,ActiveState,SubState,NRestarts,MainPID,Result")
        return parse_show(shown)

    def manager_journal(self, units: Sequence[str], since: float, until: float) -> str:
        """The user manager's own lines about ``units``, as JSON: its field USER_UNIT names the unit that a line is
        about."""
        if not units:
            return ""
        command = ["journalctl", "--user", "--since", f"@{since:.6f}", "--until", f"@{until:.6f}"]
        command += ["-o", "json", "--no-pager", *(f"USER_UNIT={unit}" for unit in units)]
        return subprocess.run(command, capture_output=True, text=True).stdout

    def unit_tail(self, unit: str, since: float, until: float, lines: int = FAILURE_LINES) -> str:
        """The last lines that a unit's processes wrote, more than ``lines`` of them, since some are left out."""
        command = ["journalctl", "--user", f"_SYSTEMD_USER_UNIT={unit}", "--since", f"@{since:.6f}"]
        command += ["--until", f"@{until:.6f}", "-o", "cat", "-n", str(lines * 5), "--no-pager"]
        return subprocess.run(command, capture_output=True, text=True).stdout


def parse_show(text: str) -> dict[str, dict[str, str]]:
    """The blocks of ``systemctl show UNIT...``, by unit."""
    found: dict[str, dict[str, str]] = {}
    for block in text.strip().split("\n\n"):
        fields = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if unit := fields.pop("Id", None):
            found[unit] = fields
    return found


def manager_lines(text: str, hidden: Sequence[str] = ()) -> list[dict[str, Any]]:
    """The user manager's journal lines about Flatshare units: when, which unit and what it said."""
    found = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
            at = int(entry["__REALTIME_TIMESTAMP"]) / 1e6
        except (ValueError, KeyError, TypeError):
            continue
        unit, message = entry.get("USER_UNIT") or entry.get("UNIT"), entry.get("MESSAGE")
        if isinstance(message, str) and str(unit).startswith("flatshare-"):
            found.append({"at": round(at, 6), "unit": unit, "message": hide(message, hidden)})
    return found


def is_failure(message: str) -> bool:
    """Whether a manager's line says that its unit failed, or that its main process exited with an error."""
    if "Failed with result" in message:
        return True
    return "Main process exited" in message and "status=0/SUCCESS" not in message


def own_lines(text: str, hidden: Sequence[str] = (), keep: int = FAILURE_LINES) -> list[str]:
    """The last ``keep`` lines of a unit's output, without the gateway's line for each request."""
    lines = [line.strip() for line in text.splitlines() if not _REQUEST_LINE.search(line)]
    return [hide(line, hidden) for line in filter(None, lines)][-keep:]


def hide(text: str, hidden: Sequence[str]) -> str:
    """``text`` with each string of ``hidden`` written as ``<hidden>``."""
    for secret in filter(None, hidden):
        text = text.replace(secret, "<hidden>")
    return text


@dataclass(frozen=True)
class Source:
    """One thing that a scrape asks the gateway: its name in the record, and the path."""

    name: str
    path: str
    params: Mapping[str, str] | None = None


class RawScrapes:
    """Every scrape whole, in a file for each hour from ``start``: each source's text after a line ``# soak-scrape AT
    SOURCE STATUS``. Each scrape is a gzip member of its own, so a soak that dies leaves those before it whole."""

    HEADER = "# soak-scrape "

    def __init__(self, directory: Path, start: float) -> None:
        self.directory = directory
        self.start = start
        directory.mkdir(parents=True, exist_ok=True)

    def write(self, at: float, texts: Mapping[str, tuple[str, str]]) -> None:
        """Append one scrape: the status of each source (``ok``, or its error) and its text."""
        hour = max(0, math.floor((at - self.start) / 3600))
        with gzip.open(self.directory / f"{hour:03d}.gz", "at", encoding="utf-8") as out:
            for source, (status, text) in texts.items():
                out.write(f"{self.HEADER}{at:.3f} {source} {status.split()[0]}\n")
                out.write(text if text.endswith("\n") or not text else text + "\n")


class Scraper:
    """A soak's scrapes into ``out``, of the gateway at ``gateway`` and what is behind it: the engines of ``nodes``,
    asked for by name when the gateway has several (``with_nodes``). No journal line that is kept carries a string of
    ``hidden``."""

    def __init__(
        self,
        out: Path,
        gateway: str,
        nodes: Sequence[str],
        with_nodes: bool,
        read_worker: Callable[[], Mapping[str, Any] | None],
        systemd: SoakSystemd,
        start: float,
        hidden: Sequence[str] = (),
    ) -> None:
        self.out = out
        self.gateway = gateway
        self.nodes = list(nodes)
        self.with_nodes = with_nodes
        self.read_worker = read_worker
        self.systemd = systemd
        self.hidden = tuple(hidden)
        self.raw = RawScrapes(out / "scrapes", start)
        self.count = 0
        self.last: dict[str, dict[str, float]] = {}
        """The last series of each source, against which a counter that went down is told."""
        self.units: dict[str, list[Any]] = {}
        """The last state of each unit: ActiveState, SubState, NRestarts, MainPID."""
        self.journal_until = start
        self.failing: set[str] = set()

    def sources(self) -> list[Source]:
        engines = [
            Source(f"engine/{node}", "/metrics/engine", {"node": node} if self.with_nodes else None)
            for node in self.nodes
        ]
        nodes = [Source("nodes", "/nodes")] if self.with_nodes else []
        return [Source("gateway", "/metrics"), *engines, *nodes]

    def scrape(
        self, at: float, label: str | None = None
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """One scrape at ``at``: its line of series.jsonl, which it writes, and the events it found."""
        texts: dict[str, tuple[str, str]] = {}
        events: list[dict[str, Any]] = []
        line: dict[str, Any] = {"at": round(at, 3), "scrape": self.count}
        if label:
            line["label"] = label
        line |= {"gateway": None, "engines": {}, "nodes": None, "worker": None, "errors": {}}
        for source in self.sources():
            status, text = texts[source.name] = self._get(source)
            answered = status == "ok"
            if not answered:
                line["errors"][source.name] = status
            events += self._answered(source.name, status)
            if source.name == "nodes":
                line["nodes"] = _nodes_view(text) if answered else None
                continue
            series = None
            if answered:
                kept = GATEWAY_KEPT if source.name == "gateway" else ENGINE_KEPT
                series = kept_series(text, kept)
                events += self._resets(source.name, series)
            if source.name == "gateway":
                line["gateway"] = series
            else:
                line["engines"][source.name.removeprefix("engine/")] = series
        worker = self.read_worker()
        line["worker"] = worker_series(worker)
        texts["worker"] = ("ok", json.dumps(worker) if worker is not None else "")
        line["units"], changes = self._units(at)
        self.raw.write(at, texts)
        with (self.out / "series.jsonl").open("a") as series_file:
            series_file.write(json.dumps(line) + "\n")
        self.count += 1
        return line, events + changes

    def _get(self, source: Source) -> tuple[str, str]:
        """A source's status and text."""
        try:
            with client(self.gateway, timeout=SCRAPE_TIMEOUT_S) as http:
                response = http.get(source.path, params=source.params)
        except httpx.HTTPError as exc:
            return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__, ""
        if response.status_code != 200:
            return f"HTTP {response.status_code}: {response.text.strip()[:120]}", response.text
        return "ok", response.text

    def _answered(self, source: str, status: str) -> list[dict[str, Any]]:
        """The event of a source that fails after it had answered, or answers after it had failed."""
        if status == "ok" and source in self.failing:
            self.failing.discard(source)
            return [{"event": "scrape_answered", "source": source}]
        if status != "ok" and source not in self.failing:
            self.failing.add(source)
            return [{"event": "scrape_failed", "source": source, "error": status}]
        return []

    def _resets(self, source: str, series: dict[str, float]) -> list[dict[str, Any]]:
        """The event of counters that went down since the source's last series."""
        before = self.last.get(source, {})
        down = sorted(
            key
            for key, value in series.items()
            if is_counter(key) and value < before.get(key, -math.inf)
        )
        self.last[source] = series
        if not down:
            return []
        return [{"event": "counter_reset", "source": source, "series": len(down), "first": down[0]}]

    def _units(self, at: float) -> tuple[dict[str, list[Any]], list[dict[str, Any]]]:
        """The units' states now and the events of those that changed; what the manager's journal says of them since
        the last scrape goes to units.jsonl."""
        try:
            units = self.systemd.units()
        except E2Error as exc:
            return {}, [{"event": "units_unread", "error": str(exc)}]
        states = {
            unit: [
                state.get("ActiveState"),
                state.get("SubState"),
                _int(state.get("NRestarts")),
                _int(state.get("MainPID")),
            ]
            for unit, state in sorted(units.items())
        }
        events = [
            {"event": "unit_changed", "unit": unit, "from": self.units[unit], "to": state}
            for unit, state in states.items()
            if unit in self.units and self.units[unit] != state
        ]
        self.units = states
        since, self.journal_until = self.journal_until, at
        lines = manager_lines(self.systemd.manager_journal(sorted(units), since, at), self.hidden)
        for line in lines:
            if is_failure(line["message"]):
                tail = self.systemd.unit_tail(line["unit"], line["at"] - 120, line["at"] + 1)
                line["own_lines"] = own_lines(tail, self.hidden)
        if lines:
            with (self.out / "units.jsonl").open("a") as journal:
                journal.writelines(json.dumps(line) + "\n" for line in lines)
        return states, events


def is_counter(key: str) -> bool:
    return "_total" in key.partition("{")[0]


def _int(text: str | None) -> int | None:
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _nodes_view(text: str) -> dict[str, Any] | None:
    """What a scrape keeps of the gateway's ``/nodes``, by node."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    keys = ("verdict", "available", "covering", "sessions", "in_flight")
    return {
        node["name"]: {key: node.get(key) for key in keys}
        for node in (data.get("nodes", []) if isinstance(data, dict) else [])
        if isinstance(node, dict) and isinstance(node.get("name"), str)
    }
