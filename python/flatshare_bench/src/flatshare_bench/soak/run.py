"""``flatshare-bench soak run``: load the deployed service for hours (:func:`run_soak`).

:mod:`.preflight` checks that the host serves as it would for real callers. Then the agents' replay starts and warms
up, and the window opens (:meth:`Soak._measure`): the calls arrive over it, and beside the load (:mod:`.load`) the
service is scraped (:mod:`.scrape`) and the GPUs are checked (:mod:`.guard`), each once a minute. While another's
process holds a GPU the load is stopped, and it starts again once every GPU has stayed clear.

At the window's end the calls in progress play to their end, the replay stops, and a last scrape follows. SIGINT or
SIGTERM ends a soak early in the same way, but each call ends with its current turn. The summary (:mod:`.summary`) is
written then and at the end of each hour, so a soak that dies keeps the hours before.
"""

from __future__ import annotations

import contextlib
import math
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.host import Host, exclusive
from flatshare_bench.e2.replay import PROFILING_TIMEOUT_S
from flatshare_bench.e2.rundir import fresh
from flatshare_bench.e2.tools import NEEDS_WAITID, pause
from flatshare_bench.soak.data import load
from flatshare_bench.soak.guard import Runner
from flatshare_bench.soak.load import HURRIED_S, Agents, Calls, Load, Signals
from flatshare_bench.soak.options import SoakOptions
from flatshare_bench.soak.preflight import check_service, read_worker_status
from flatshare_bench.soak.rundir import SoakRecord, versions
from flatshare_bench.soak.scrape import Scraper, SoakSystemd
from flatshare_bench.soak.summary import HOUR_S, render_hour, summarize, write_summary

SAID = frozenset({"scrape_failed", "counter_reset", "unit_changed", "units_unread"})
"""The events of a scrape that soak.log has too."""


def run_soak(
    options: SoakOptions,
    out: Path,
    host: Host | None = None,
    systemd: SoakSystemd | None = None,
    guard_runner: Runner = subprocess.run,
) -> dict[str, Any]:
    """Run a soak into ``out`` and return its summary. It holds the host's lock, as a run of the evaluation does."""
    if not hasattr(os, "waitid"):
        raise E2Error(NEEDS_WAITID)
    host = host or Host.load()
    with exclusive(host):
        fresh(out, "soak.json", "soak")
        return Soak(options, out, host, systemd or SoakSystemd(), guard_runner).run()


class Soak:
    """One soak, into ``out``."""

    def __init__(
        self,
        options: SoakOptions,
        out: Path,
        host: Host,
        systemd: SoakSystemd,
        guard_runner: Runner,
    ) -> None:
        self.options = options
        self.out = out
        self.host = host
        self.systemd = systemd
        self.guard_runner = guard_runner
        self.signals = Signals()
        self.loads: list[Load] = []
        self.record = SoakRecord(
            out / "soak.json",
            {
                "kind": "soak",
                "status": "running",
                "host": platform.node().split(".")[0],
                "started": time.time(),
                "options": asdict(options),
                "versions": versions(host, options.gpu_source),
                "calls_runs": [],
                "agents_runs": [],
                "pauses": [],
            },
        )

    def run(self) -> dict[str, Any]:
        record = self.record
        with self.signals:
            try:
                record.end_leftovers(self.host)
                self._prepare()
                try:
                    ended_by = self._measure()
                except BaseException:
                    self.signals.hurry = True  # a soak that failed has nothing to wait for
                    raise
                finally:
                    self._stop_load()
                record.finish(ended_by=ended_by)
                summary = self._summarize()
            except BaseException as exc:
                record.fail(exc)
                with contextlib.suppress(Exception):
                    self._summarize()
                raise
        record.say(f"soak complete ({ended_by}): {self.out}")
        return summary

    def _prepare(self) -> None:
        """Check the service, and make ready what loads, scrapes and guards it."""
        options, host, record = self.options, self.host, self.record
        service = check_service(
            options, host, self.systemd, self.out, record.say, self.guard_runner
        )
        record["serving"] = service.record
        self.guard = service.guard
        self.scraper = Scraper(
            self.out,
            host.gateway_socket,
            service.nodes,
            service.with_nodes,
            lambda: read_worker_status(service.status_file),
            self.systemd,
            time.time(),
            service.hidden,
        )
        common = (options, host, record, self.signals)
        self.calls = Calls(*common, status_file=service.status_file)
        self.agents = Agents(*common, model=service.model) if options.agents_sessions else None
        self.loads = [self.calls] if self.agents is None else [self.calls, self.agents]

    def _measure(self) -> str:
        """Load the service for the window; returns what ended it, ``hours`` or a signal's name."""
        options, record = self.options, self.record
        self._scrape(time.time(), "before")
        if self.agents is not None:
            self.agents.start(options.hours * 3600 + PROFILING_TIMEOUT_S)
            self.agents.warm_up()
        if self.signals.first is not None:
            return self.signals.first
        # Rounded as series.jsonl rounds the time of the scrape taken here, so that the window begins exactly at it,
        # and what the counters counted before, as the agents started, stays out.
        start = round(time.time(), 3)
        end = start + options.hours * 3600
        record["window"] = {"start": start, "end": end, "hours": options.hours}
        record.event({"event": "window_started", "hours": options.hours})
        record.say(f"the window starts: {options.hours:g} h of calls and agents")
        self._scrape(start, "window")
        self.calls.start(end - time.time())
        ended_by = self._watch(start, end)
        record.event({"event": "window_ended", "by": ended_by})
        self.calls.finish()
        if self.agents is not None:
            self.agents.stop()
        self._end_pause()
        self._scrape(time.time(), "after")
        return ended_by

    def _watch(self, start: float, end: float) -> str:
        """Scrape, guard and tend the load until the window ends or a signal ends it; returns which."""
        options, record = self.options, self.record
        scrape_at, guard_at = start + options.scrape_s, start + options.guard_s
        hour = 0
        while True:
            now = time.time()
            if (signal := self.signals.first) is not None:
                record.say(f"{signal}: the soak ends; each call ends with its current turn")
                return signal
            if now >= end:
                return "hours"
            if now >= scrape_at:
                self._scrape(now)
                # The scrapes keep their times: one that was missed is left out.
                missed = math.floor((now - scrape_at) / options.scrape_s)
                scrape_at += options.scrape_s * (missed + 1)
            if now >= guard_at:
                self._check_gpus(now)
                guard_at = now + options.guard_s
            if now >= start + HOUR_S * (hour + 1):
                hours = self._summarize()["hours"]
                if hour < len(hours):
                    record.say(f"hour {hour}: {render_hour(hours[hour])}")
                hour += 1
            if not self._paused:
                for tool in self.loads:
                    tool.tend(end)
            pause(max(0.0, min(scrape_at, guard_at, end) - time.time()))

    def _scrape(self, at: float, label: str | None = None) -> None:
        _, events = self.scraper.scrape(at, label)
        for event in events:
            self.record.event(event, at)
            if (kind := event["event"]) in SAID:
                rest = ", ".join(f"{k} {v}" for k, v in event.items() if k != "event")
                self.record.say(f"{kind}: {rest}")

    def _check_gpus(self, now: float) -> None:
        """Check the GPUs, and pause or resume the load as the guard says."""
        for event in self.guard.observe(self.guard.check(now)):
            self.record.event(event, now)
            error = f" ({event['error']})" if event.get("error") else ""
            self.record.say(f"{event['event']}: {event['node']}{error}")
        if self.guard.paused and not self._paused:
            self._pause(self.guard.why())
        elif self._paused and not self.guard.paused:
            self._end_pause()
            self.record.event({"event": "load_resumed"})
            self.record.say("every GPU is clear again: the load resumes")
            for tool in self.loads:
                tool.resume()

    @property
    def _paused(self) -> bool:
        pauses = self.record["pauses"]
        return bool(pauses) and pauses[-1]["end"] is None

    def _pause(self, why: str) -> None:
        self.record.say(f"the load pauses: {why}")
        self.calls.stop(HURRIED_S)
        if self.agents is not None:
            self.agents.stop()
        begun = {"start": time.time(), "end": None, "why": why}
        self.record["pauses"] = [*self.record["pauses"], begun]
        self.record.event({"event": "load_paused", "why": why})

    def _end_pause(self) -> None:
        if self._paused:
            self.record["pauses"][-1]["end"] = time.time()
            self.record.write()

    def _stop_load(self) -> None:
        """Stop what a soak that ended early or failed left of its load."""
        for tool in self.loads:
            with contextlib.suppress(Exception):
                tool.stop()
        self._end_pause()

    def _summarize(self) -> dict[str, Any]:
        summary = summarize(load(self.out))
        write_summary(self.out, summary)
        return summary
