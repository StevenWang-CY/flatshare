"""flatshare_jit: plan the next step just before the one in flight ends.

With asynchronous scheduling vLLM plans step k+1 as soon as step k is launched. A request that arrives while k runs is
then planned into k+2 and waits for the whole of k+1, on the reference card often a chunk of an agent's long prompt: 65
ms at the median and 108 at the 95th percentile, most of a call's wait for its first token.

Installed, the engine core plans k+1 when k is due to end less a margin and takes in requests meanwhile, so one that
arrives during k joins k+1. The margin covers the planning and the launch of a step. When k ends early the next is
planned at once, and a step shorter than the margin is never waited for. How long a step takes is computed from what it
carries and the profile's step times (``StepCost``), which crates/flatshare-sim/scripts/fit_step_cost.py fits for a
card.

A step launched while another runs starts on the GPU when that one ends, which is when its output reaches the
scheduler. ``install`` has the scheduler note that time.
"""

from __future__ import annotations

import logging
import queue
import time
from dataclasses import dataclass
from typing import Any

# Under vLLM's own logger names: its logging config covers those alone.
logger = logging.getLogger("vllm.flatshare_jit")
POLL_S = 0.002
"""How long the wait blocks on the input queue at a time, between looks at the step in flight."""
STEP_COST = ("step_ms", "us_per_token", "ns_per_pair", "ns_per_context", "mixed_ms")
"""The step times, by name, as ``flatshare_jit.step_cost`` gives them."""


@dataclass(frozen=True)
class StepCost:
    """A step's fixed ms, the µs of each token it computes, the ns of each attention pair and of each token of context
    it reads, and the ms that a step with both prefill and decodes adds (crates/flatshare-core/src/step.rs)."""

    step_ms: float
    us_per_token: float
    ns_per_pair: float
    ns_per_context: float
    mixed_ms: float

    def seconds(self, scheduler_output: Any) -> float:
        """How long the step that ``scheduler_output`` schedules takes, in seconds."""
        computed = {r.req_id: r.num_computed_tokens for r in scheduler_output.scheduled_new_reqs}
        cached = scheduler_output.scheduled_cached_reqs
        # Parallel lists in vLLM 0.32; a mismatch must not raise inside the engine core's loop.
        computed.update(zip(cached.req_ids, cached.num_computed_tokens, strict=False))
        tokens = pairs = context = prefills = decodes = 0
        for req_id, n in scheduler_output.num_scheduled_tokens.items():
            before = computed.get(req_id, 0)
            tokens += n
            pairs += n * before + n * (n + 1) // 2
            context += before + n
            if n > 1:
                prefills += 1
            else:
                decodes += 1
        mixed = self.mixed_ms if prefills and decodes else 0.0
        ms = (
            self.step_ms
            + mixed
            + self.us_per_token * tokens / 1e3
            + self.ns_per_pair * pairs / 1e6
            + self.ns_per_context * context / 1e6
        )
        return ms / 1e3


def finished(future: Any) -> bool:
    """Whether the step behind ``future`` is done, without waiting for it. The in-process executor completes a future
    only when it is read, so the CUDA event of its output's copy is asked instead.

    Model Runner V2 has another name for that event, ``copy_event``. It is not read, so with that runner the core waits
    for the deadline, as in every measurement of the serving profile. Reading it changed nothing beside 24 agents, where
    the deadline is close to the step's real end (benchmarks/results/2026-11-08-envelope)."""
    if future.done():
        return True
    output = getattr(future, "async_output", None)
    event = getattr(output, "async_copy_ready_event", None)
    return event is not None and event.query()


def install(core_cls: type, margin_s: float, cost: StepCost) -> None:
    """Have ``core_cls.step_with_batch_queue`` plan just in time. Installing again replaces the settings, not the
    wrapper."""
    original = getattr(core_cls.step_with_batch_queue, "flatshare_jit_original", None)
    original = original or core_cls.step_with_batch_queue

    def step_with_batch_queue(self: Any) -> Any:
        scheduler = self.scheduler
        if not hasattr(scheduler, "flatshare_output_t"):
            update = scheduler.update_from_output

            def stamped(*args: Any, **kwargs: Any) -> Any:
                scheduler.flatshare_output_t = time.monotonic()
                return update(*args, **kwargs)

            scheduler.flatshare_output_t = None
            scheduler.update_from_output = stamped
        batch_queue = self.batch_queue
        started = getattr(self, "flatshare_jit_started", None)
        if len(batch_queue) == 1 and started is not None and scheduler.has_requests():
            future, scheduler_output, _ = batch_queue[0]
            deadline = started + cost.seconds(scheduler_output) - margin_s
            while not finished(future):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    request = self.input_queue.get(timeout=min(remaining, POLL_S))
                except queue.Empty:
                    continue
                self._handle_client_request(*request)
        before = len(batch_queue)
        outputs = original(self)
        if len(batch_queue) == 1:
            if before == 0:
                # Launched with nothing in flight: it started at once.
                self.flatshare_jit_started = time.monotonic()
            elif before == 1:
                # Launched beside the one before, it started as that one's output reached the scheduler.
                self.flatshare_jit_started = scheduler.flatshare_output_t or time.monotonic()
        elif not batch_queue:
            self.flatshare_jit_started = None
        return outputs

    step_with_batch_queue.flatshare_jit_original = original
    step_with_batch_queue.flatshare_jit = (margin_s, cost)
    core_cls.step_with_batch_queue = step_with_batch_queue
    logger.info(
        "flatshare_jit: the next batch is scheduled %.0f ms before the step in flight is due, by %s",
        margin_s * 1e3,
        cost,
    )
