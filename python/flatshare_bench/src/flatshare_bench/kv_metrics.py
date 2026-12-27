"""How long KV blocks live and wait, from vLLM's own histograms across a run (``flatshare-bench kv-metrics``).

With ``--kv-cache-metrics`` vLLM samples the blocks of its GPU pool: the time between two uses of a block, how long an
evicted block had been idle, and its whole life. Evicted blocks that were idle for less time than blocks usually wait
between two uses are KV that would have been used again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from flatshare_stats import metric_samples

REUSE_GAP = "vllm:kv_block_reuse_gap_seconds"
IDLE_BEFORE_EVICT = "vllm:kv_block_idle_before_evict_seconds"
LIFETIME = "vllm:kv_block_lifetime_seconds"


@dataclass(frozen=True)
class Histogram:
    """Cumulative bucket counts, ordered by upper bound; the last bound is +Inf."""

    bounds: tuple[float, ...]
    counts: tuple[float, ...]

    @classmethod
    def parse(cls, text: str, name: str) -> Histogram:
        """One histogram of a ``/metrics`` exposition, its label sets added up."""
        totals: dict[float, float] = {}
        for _, labels, value in metric_samples(text, (f"{name}_bucket",)):
            if "le" in labels:
                bound = float(labels["le"])  # "+Inf" parses as math.inf
                totals[bound] = totals.get(bound, 0.0) + value
        bounds = tuple(sorted(totals))
        return cls(bounds, tuple(totals[b] for b in bounds))

    def __sub__(self, earlier: Histogram) -> Histogram:
        before = dict(zip(earlier.bounds, earlier.counts, strict=True))
        return Histogram(
            self.bounds,
            tuple(c - before.get(b, 0.0) for b, c in zip(self.bounds, self.counts, strict=True)),
        )

    @property
    def total(self) -> float:
        return self.counts[-1] if self.counts else 0.0

    def quantile(self, q: float) -> float | None:
        """Quantile ``q``, linear inside its bucket; past the largest finite bound, that bound."""
        if self.total <= 0:
            return None
        target = q * self.total
        lower, below = 0.0, 0.0
        for bound, count in zip(self.bounds, self.counts, strict=True):
            if count >= target:
                if math.isinf(bound):
                    return lower
                return lower + (bound - lower) * (target - below) / max(count - below, 1e-12)
            lower, below = bound, count
        return lower

    def share_at_most(self, x: float) -> float | None:
        """The share of observations at or below ``x``, linear inside its bucket."""
        if self.total <= 0:
            return None
        lower, below = 0.0, 0.0
        for bound, count in zip(self.bounds, self.counts, strict=True):
            if x <= bound:
                if math.isinf(bound):
                    return below / self.total
                share = below + (count - below) * (x - lower) / max(bound - lower, 1e-12)
                return share / self.total
            lower, below = bound, count
        return 1.0


def compare(before: str, after: str) -> str:
    """The three histograms over the interval between two expositions, as text."""
    hists = {
        name: Histogram.parse(after, name) - Histogram.parse(before, name)
        for name in (REUSE_GAP, IDLE_BEFORE_EVICT, LIFETIME)
    }
    lines = []
    for name, hist in hists.items():
        qs = [(q, hist.quantile(q)) for q in (0.1, 0.5, 0.9)]
        rendered = " ".join(f"p{round(q * 100)}={v:.3g}s" for q, v in qs if v is not None)
        lines.append(f"{name}: n={hist.total:.0f} {rendered}".rstrip())
    reuse, idle = hists[REUSE_GAP], hists[IDLE_BEFORE_EVICT]
    for q in (0.5, 0.9):
        gap = reuse.quantile(q)
        share = idle.share_at_most(gap) if gap is not None else None
        if share is not None:
            lines.append(
                f"evicted blocks idle no longer than the reuse-gap p{round(q * 100)} "
                f"({gap:.3g}s): {share:.1%}"
            )
    return "\n".join(lines)
