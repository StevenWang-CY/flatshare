"""flatshare_queue: which waiting agent request the engine admits next.

In arrival order an LRU cache tier serves agents worst once their contexts together exceed it. Each session's next turn
waits longer than the tier keeps its prefix, so it computes the whole context again, and the queue grows. On the card
89.5% of the prompt tokens beside 24 sessions were computed again (benchmarks/results/2026-11-08-envelope).

Two rules, applied within each priority below the calls':

- **Least prefill left first**, counting what the GPU pool and the CPU tier hold now. The sessions whose prefix is still
  cached keep running, which keeps it cached, and a session that lost its prefix waits for room.
- **A share for the longest wait.** ``oldest_share`` of the prefill goes to whoever has waited longest, so every session
  gets in. Each admission credits that share of its tokens to an account. While the account is not in debt the oldest
  request goes next, and pays with its own tokens.

A share bounds what fairness costs. A deadline does not: the more sessions wait, the more of the prefill goes to overdue
ones, until the queue is close to arrival order (benchmarks/results/2026-12-26-queue). A share of 1 is arrival order,
vLLM's own queue, which is then left in place.

The serve module installs the queue and calls ``begin_step`` before each step. Priorities stay strict, and the calls
(priority 0) keep their arrival order.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterable, Iterator
from typing import Any

from vllm.v1.core.sched.request_queue import RequestQueue
from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.request import Request

FROM_PRIORITY = 1
"""The first priority ordered this way: the agents'. Below it are the calls."""
COUNT_S = 0.25
"""How long a count of cached tokens stands."""
COUNTS_PER_STEP = 2
"""The counts a step may take. One costs the host 1.0-2.5 ms at 20-30k tokens (count-cost.out in the envelope's record),
so counting every waiting request would hold a call's next decode back."""
SKIPS_TIER = (
    "skip_reading_external_kv"
    if hasattr(Request, "skip_reading_external_kv")
    else "skip_reading_prefix_cache"
)
"""A request's flag that it loads nothing from the tier, as vLLM 0.36 names it or the releases before."""


def oldest_share(config: Any) -> float:
    """The share the engine's additional config asks for; 1, vLLM's own queue, where it asks for none."""
    table = (config.additional_config or {}).get("flatshare_queue") or {}
    if unknown := sorted(set(table) - {"oldest_share"}):
        raise ValueError(
            f"flatshare_queue has no key {', '.join(unknown)}: its one key is oldest_share"
        )
    share = float(table.get("oldest_share", 1))
    if not 0 < share <= 1:
        raise ValueError(f"flatshare_queue.oldest_share must be above 0 and at most 1, not {share}")
    return share


def tier_tokens(scheduler: Any, request: Any, local: int = 0) -> int:
    """The tokens of ``request``'s prefix that the GPU pool and the CPU tier hold together, 0 where the tier adds none.

    As vLLM's own lookup (OffloadingConnectorScheduler._maximal_prefix_lookup), it walks the tier's chunks from the one
    the GPU's hit of ``local`` tokens ends in and stops at the first miss. A bisection would be wrong: an LRU tier can
    lose the middle of a prefix and keep its end. A lookup still pending counts as held, because vLLM defers the request
    until it knows."""
    if getattr(request, SKIPS_TIER):
        return 0
    connector = getattr(getattr(scheduler, "connector", None), "connector_scheduler", None)
    status = getattr(connector, "_req_status", {}).get(request.request_id) if connector else None
    if status is None:
        return 0
    if hasattr(status, "make_req_context"):  # vLLM 0.36, whose keys follow the request's blocks
        context = status.make_req_context()
    else:
        status.update_offload_keys()  # vLLM fills the keys only when it first tries the request
        context = status.req_context
    keys = status.group_states[0].offload_keys
    chunk = connector.config.kv_group_configs[0].tokens_per_chunk
    start = (local - local % scheduler.block_size) // chunk
    hits = 0
    # From vLLM 0.33 on the manager has a lock that every caller holds.
    with getattr(connector.manager, "lock", contextlib.nullcontext()):
        for key in keys[start:]:
            if connector.manager.lookup(key, context) is LookupResult.MISS:
                break
            hits += 1
    return (start + hits) * chunk if hits else 0


def cached_tokens(scheduler: Any, request: Any) -> int:
    """The tokens a waiting ``request`` would not compute if it were admitted now."""
    if request.num_computed_tokens:
        return request.num_computed_tokens
    hit = scheduler._local_prefix_hit(request)
    local = hit[1] if hit is not None else 0
    return max(local, tier_tokens(scheduler, request, local))


def arrival(request: Any) -> tuple[float, str]:
    return request.arrival_time, request.request_id


class CacheAwareQueue(RequestQueue):
    """vLLM's waiting queue in the order above. The head holds from ``peek`` to ``pop``, whatever joins in between."""

    def __init__(self, scheduler: Any, share: float) -> None:
        self.scheduler = scheduler
        self.oldest_share = share
        self._requests: dict[str, Any] = {}
        self._counted: dict[str, tuple[float, int]] = {}
        """When each request's cached tokens were counted, and how many there were."""
        self._credit: dict[int, float] = {}
        """By priority, the tokens the oldest request is owed. It never exceeds one request's tokens either way."""
        self._taken: dict[str, float] = {}
        """What this step's admissions changed the credit by, for a request the scheduler puts back."""
        self._head: Any = None
        self._tally = getattr(scheduler, "queued_workload_tally", None)
        """vLLM 0.36's count of the waiting requests, where the engine logs its iterations' details. Its own queues
        report to it what enters and leaves them."""

    def begin_step(self) -> None:
        """Fix the step's order: forget the requests that left, and count a few again."""
        self._head = None
        self._taken.clear()
        self._counted = {key: at for key, at in self._counted.items() if key in self._requests}
        if self._requests and not self._calls_present():
            now = time.monotonic()
            due = [
                (self._counted.get(key, (float("-inf"), 0))[0], request)
                for key, request in self._requests.items()
                if request.priority >= FROM_PRIORITY
            ]
            due = sorted((d for d in due if now - d[0] >= COUNT_S), key=lambda d: d[0])
            for _, request in due[:COUNTS_PER_STEP]:
                self._counted[request.request_id] = now, cached_tokens(self.scheduler, request)

    def _calls_present(self) -> bool:
        """Whether a call waits, runs, or has announced a turn: a count would then delay its next step."""
        scheduler = self.scheduler
        if scheduler._hint_until and time.monotonic() < scheduler._hint_until:
            return True
        groups = (self._requests.values(), scheduler.running, scheduler.kv_holding_waiting)
        return any(request.priority < FROM_PRIORITY for group in groups for request in group)

    def _left(self, request: Any) -> int:
        """The prefill ``request`` has left, its whole prompt until it is first counted."""
        return request.num_tokens - self._counted.get(request.request_id, (0, 0))[1]

    def _oldest_next(self, priority: int) -> bool:
        return priority < FROM_PRIORITY or self._credit.get(priority, 0.0) >= 0

    def _first(self, priority: int) -> Any:
        """The next request of ``priority``."""
        peers = (r for r in self._requests.values() if r.priority == priority)
        if self._oldest_next(priority):
            return min(peers, key=arrival)
        return min(peers, key=lambda r: (self._left(r), arrival(r)))

    def peek_request(self) -> Any:
        if not self._requests:
            raise IndexError("peek from an empty queue")
        if self._head is None:
            self._head = self._first(min(r.priority for r in self._requests.values()))
        return self._head

    def pop_request(self) -> Any:
        request = self.peek_request()
        self.remove_request(request)
        if (priority := request.priority) >= FROM_PRIORITY:
            left = self._left(request)
            taken = self.oldest_share * left - (left if self._oldest_next(priority) else 0)
            self._credit[priority] = self._credit.get(priority, 0.0) + taken
            self._taken[request.request_id] = taken
        return request

    def add_request(self, request: Any) -> None:
        self._requests[request.request_id] = request
        if (taken := self._taken.pop(request.request_id, None)) is not None:
            self._credit[request.priority] -= taken  # popped this step to be skipped, not admitted
        if self._tally is not None:
            self._tally.add(self, request)

    def prepend_request(self, request: Any) -> None:
        self.add_request(request)

    def prepend_requests(self, requests: Iterable[Any]) -> None:
        for request in requests:
            self.add_request(request)

    def remove_request(self, request: Any) -> None:
        del self._requests[request.request_id]
        if self._head is request:
            self._head = None
        if self._tally is not None:
            self._tally.discard(self, request)

    def remove_requests(self, requests: Iterable[Any]) -> None:
        for request in requests:
            if request.request_id in self._requests:
                self.remove_request(request)

    def __bool__(self) -> bool:
        return bool(self._requests)

    def __len__(self) -> int:
        return len(self._requests)

    def __iter__(self) -> Iterator[Any]:
        """Each priority in turn: the request it admits next, then the rest by what they have left."""
        for priority in sorted({r.priority for r in self._requests.values()}):
            first = self._first(priority)
            yield first
            rest = [r for r in self._requests.values() if r.priority == priority and r is not first]
            calls = priority < FROM_PRIORITY
            yield from sorted(rest, key=lambda r: (0 if calls else self._left(r), arrival(r)))
