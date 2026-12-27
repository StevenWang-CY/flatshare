"""What a soak runs (:class:`SoakOptions`): the options of ``flatshare-bench soak run``, which its record keeps."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.report import SLO_MARGIN_MS
from flatshare_bench.soak.guard import BLIND_AFTER, CLEAR_S


@dataclass(frozen=True)
class SoakOptions:
    hours: float
    slo_reference_ms: float | None = None
    """The p95 of the voice-to-voice latency with the same calls and no agents."""
    slo_margin_ms: float = SLO_MARGIN_MS
    """How far past the reference a reply may come before it counts as late."""
    calls_per_hour: float = 20.0
    turns: int = 10
    warmup_turns: int = 1
    barge_in: float = 0.25
    caller_seed: int = 0
    dispatch_timeout_s: float = 15.0
    max_open: int = 8
    agents_sessions: int = 16
    agents_data: str = "weka-x32"
    agents_seed: int = 11
    think_cap_s: float = 120.0
    agents_warmup_s: float = 60.0
    agents_run_hours: float = 0.0
    """How long a run of AIPerf lasts before the next one; 0 for one run over the whole window."""
    scrape_s: float = 60.0
    guard_s: float = 60.0
    guards: Mapping[str, str] = field(default_factory=dict)
    """How each GPU node is checked (:mod:`.guard`), where not as usual."""
    guard_clear_s: float = CLEAR_S
    guard_blind_after: int = BLIND_AFTER
    drain_s: float = 600.0
    model: str | None = None
    """The model the agents ask for, where not the one of the serving profile."""
    gpu_source: Mapping[str, str | None] | None = None
    """The revision deployed on each GPU node, where given."""

    def __post_init__(self) -> None:
        for holds, rule in (
            (0 < self.hours <= 24 * 14, "hours must be above 0 and at most two weeks"),
            (self.turns >= 1, "a call needs a measured turn"),
            (0 <= self.barge_in <= 1, "barge_in is a share of the turns, 0 to 1"),
            (self.max_open >= 1, "max_open must be 1 or more"),
            (min(self.scrape_s, self.guard_s) >= 1, "scrape_s and guard_s are 1 s or more"),
        ):
            if not holds:
                raise E2Error(rule)
