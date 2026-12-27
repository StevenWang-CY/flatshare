"""flatshare_queue, as the serve module installs it, on vLLM's real scheduler on CPU: the least prefill left goes first, net
of what the GPU pool and the CPU tier hold, a stand-in or vLLM's own; the longest wait gets its share; the calls keep
arrival order; a step counts little, and nothing beside a call; and the controls: a share of 1 installs nothing, and
schedules as vLLM's queue."""

import importlib
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm.v1.core.sched.scheduler")

from test_make_room import module, request, scheduler, step  # noqa: F401
from vllm.config import KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.request_queue import PriorityRequestQueue
from vllm.v1.kv_offload.base import LookupResult, make_offload_key
from vllm.v1.request import Request

SERVE = Path(__file__).resolve().parents[1] / "src/flatshare_vllm/serve"
SWITCHES = {"max_preemptions_per_step": 2, "budget_cap": True, "budget_cap_tokens": 48}
SERVED = ("flatshare_copy", "flatshare_jit", "flatshare_queue", "flatshare_make_room_serve")


@pytest.fixture
def serve(module, monkeypatch):  # noqa: F811
    """The serve module over make-room's, imported fresh with the modules it installs from."""
    monkeypatch.syspath_prepend(str(SERVE))
    monkeypatch.setitem(sys.modules, "flatshare_make_room_scheduler", module)
    for name in SERVED:
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("flatshare_make_room_serve")


def make(serve, model, share=0.25, **kwargs):
    return scheduler(
        serve.AsyncScheduler,
        model,
        512,
        dict(SWITCHES),
        max_num_batched_tokens=64,
        max_model_len=4096,
        prefix_caching=True,
        additional={"flatshare_queue": {"oldest_share": share}},
        **kwargs,
    )


def in_debt(sched):
    """The account in debt, so that the order is by what is left until it is paid."""
    sched.waiting._credit = {1: -1e9, 2: -1e9}


def names(queue) -> list[str]:
    return [r.request_id for r in queue]


@pytest.mark.parametrize("additional", [None, {"flatshare_queue": {"oldest_share": 1}}])
def test_a_share_of_one_is_vllms_queue(serve, model, additional):
    """The control: no table, or a share of 1, leaves make-room's queue in place."""
    sched = scheduler(
        serve.AsyncScheduler, model, 512, dict(SWITCHES), max_model_len=4096, additional=additional
    )
    assert type(sched.waiting) is PriorityRequestQueue
    assert serve.effective(sched)["queue"]["oldest_share"] == 1


@pytest.mark.parametrize("share", [0, -0.5, 1.5])
def test_a_share_that_starves_or_exceeds_the_whole_is_refused(serve, model, share):
    with pytest.raises(ValueError, match="oldest_share"):
        make(serve, model, share=share)


def test_a_key_the_queue_does_not_have_is_refused(serve, model):
    """A profile that still sets v1's ``max_wait_s`` fails at the start instead of serving in arrival order."""
    additional = {"flatshare_queue": {"max_wait_s": 120}}
    with pytest.raises(ValueError, match="no key max_wait_s"):
        scheduler(
            serve.AsyncScheduler,
            model,
            512,
            dict(SWITCHES),
            max_model_len=4096,
            additional=additional,
        )


def test_the_least_left_goes_first_and_priorities_stay_strict(serve, model):
    sched = make(serve, model)
    assert type(sched.waiting) is serve.flatshare_queue.CacheAwareQueue
    in_debt(sched)
    sched.add_request(request("long", 800, 2, 1.0, token=1))
    sched.add_request(request("short", 64, 2, 2.0, token=2))
    sched.add_request(request("call", 400, 0, 3.0, token=3))
    sched.waiting.begin_step()
    assert names(sched.waiting) == ["call", "short", "long"]
    assert [sched.waiting.pop_request().request_id for _ in range(3)] == ["call", "short", "long"]


def test_the_calls_keep_their_arrival_order(serve, model):
    sched = make(serve, model)
    sched.add_request(request("call-long", 800, 0, 1.0, token=1))
    sched.add_request(request("call-short", 64, 0, 2.0, token=2))
    sched.waiting.begin_step()
    assert names(sched.waiting) == ["call-long", "call-short"]


def test_the_longest_wait_gets_its_share_and_no_more(serve, model):
    """Two long prompts wait ahead of many short ones. The first goes at once and leaves the account 0.75 x 1,000 tokens
    in debt, which 30 admissions of 100 tokens pay at a quarter each; then the second goes. Without the share, the
    negative control, it goes last."""
    sched = make(serve, model)
    queue = sched.waiting
    for i in range(2):
        queue.add_request(request(f"long-{i}", 1000, 2, float(i), token=1))
    for i in range(60):
        queue.add_request(request(f"short-{i}", 100, 2, 10.0 + i, token=2))
    order = [queue.pop_request().request_id for _ in range(62)]
    assert (order.index("long-0"), order.index("long-1")) == (0, 31)
    for i in range(2):
        queue.add_request(request(f"long-{i}", 1000, 2, float(i), token=1))
    queue.add_request(request("short", 100, 2, 90.0, token=2))
    in_debt(sched)
    assert [queue.pop_request().request_id for _ in range(3)] == ["short", "long-0", "long-1"]


def test_each_priority_keeps_its_own_account(serve, model):
    sched = make(serve, model)
    for name, priority in (("background", 2), ("interactive", 1)):
        sched.waiting.add_request(request(name, 400, priority, 1.0, token=1))
    assert sched.waiting.pop_request().request_id == "interactive"
    assert sched.waiting._credit == {1: -300.0}


def test_a_request_the_scheduler_puts_back_pays_nothing(serve, model):
    """The waiting loop pops a request it cannot place this step and returns it at the end of the step."""
    sched = make(serve, model)
    queue = sched.waiting
    skipped, other = request("old", 400, 2, 1.0, token=1), request("new", 80, 2, 2.0, token=2)
    queue.add_request(skipped)
    queue.add_request(other)
    queue.begin_step()
    assert queue.pop_request() is skipped and queue.pop_request() is other
    queue.prepend_requests([skipped])
    assert queue._credit == {2: 20.0}  # the one admission: a quarter of 80
    queue.begin_step()
    assert queue.pop_request() is skipped  # an admission now, so it is charged
    assert queue._credit == {2: -280.0}


def test_what_the_gpu_holds_is_not_left_to_compute(serve, model):
    sched = make(serve, model)
    first = request("first", 320, 2, 1.0, token=1, max_tokens=1)
    sched.add_request(first)
    for _ in range(12):
        step(sched)
    assert first.is_finished()
    # 320 tokens of the same prefix against 200 new ones: the longer prompt has less left.
    sched.add_request(request("fresh", 200, 2, 2.0, token=2))
    sched.add_request(request("again", 336, 2, 3.0, token=1))
    in_debt(sched)
    sched.waiting.begin_step()
    assert names(sched.waiting) == ["again", "fresh"]


def tier(sched, held, chunks=50):
    """A stand-in CPU tier on ``sched`` that holds, of a request's ``chunks`` 16-token chunks, those numbered in ``held``
    (an int: the first that many)."""
    present = set(range(held)) if isinstance(held, int) else set(held)
    # As in vLLM 0.32.0, a waiting request's keys are empty until update_offload_keys() fills them from its blocks.
    keys: list[str] = []
    status = SimpleNamespace(
        update_offload_keys=lambda: keys.extend(f"k{i}" for i in range(len(keys), chunks)),
        group_states=[SimpleNamespace(offload_keys=keys)],
        req_context=None,
    )
    manager = SimpleNamespace(
        lookup=lambda key, context: (
            LookupResult.HIT if int(key[1:]) in present else LookupResult.MISS
        )
    )
    sched.connector = SimpleNamespace(
        connector_scheduler=SimpleNamespace(
            _req_status={"loaded": status},
            manager=manager,
            config=SimpleNamespace(kv_group_configs=[SimpleNamespace(tokens_per_chunk=16)]),
        ),
        on_new_request=lambda request: None,
    )


@pytest.mark.parametrize(
    "held, local, want",
    [
        (0, 0, 0),
        (1, 0, 16),
        (40, 0, 640),
        (50, 0, 800),
        # A hole in the prefix's middle with its tail held, as the LRU leaves it when a turn found the head on the GPU:
        # vLLM loads the chunks before the hole only, and a bisection would have counted to the tail's end (800).
        ([*range(10), *range(20, 50)], 0, 160),
        # The head evicted from the tier but on the GPU: the count goes on from the GPU hit's chunk.
        (range(20, 50), 320, 800),
        (range(20, 50), 160, 0),  # the tier misses at the GPU hit's end: nothing beyond it
        (range(20, 30), 320, 480),
    ],
)
def test_what_the_tier_holds_is_counted_as_vllm_loads_it(serve, model, held, local, want):
    sched = make(serve, model)
    tier(sched, held)
    loaded = request("loaded", 800, 2, 1.0, token=1)
    assert serve.flatshare_queue.tier_tokens(sched, loaded, local) == want
    # A request the tier has no status for: nothing.
    assert (
        serve.flatshare_queue.tier_tokens(sched, request("other", 400, 2, 2.0, token=2), local) == 0
    )


@pytest.mark.parametrize(
    "held, local",
    [
        (range(40), 0),
        (range(50), 0),
        ([*range(10), *range(20, 50)], 0),
        (range(20, 50), 320),
        (range(20, 50), 160),
        (range(20, 30), 330),
    ],
)
def test_the_count_is_what_vllms_own_connector_loads(serve, model, monkeypatch, held, local):
    """The same against vLLM's CPU tier itself, its keys, its walk and, from vLLM 0.33 on, its manager's lock, given
    only which chunks the manager holds."""
    transfer = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 24, "offload_prompt_only": False},
    )
    sched = make(serve, model, kv_transfer=transfer)
    loaded = request("loaded", 810, 2, 1.0, token=1)
    sched.add_request(loaded)
    present = {make_offload_key(loaded.block_hashes[i], 0) for i in held}
    connector = sched.connector.connector_scheduler
    lock = threading.Lock()
    if locks := hasattr(connector.manager, "lock"):
        monkeypatch.setattr(type(connector.manager), "lock", lock)

    def lookup(key, context):
        assert lock.locked() == locks
        return LookupResult.HIT if key in present else LookupResult.MISS

    monkeypatch.setattr(connector.manager, "lookup", lookup)
    counted = serve.flatshare_queue.tier_tokens(sched, loaded, local)
    loads, _ = connector.get_num_new_matched_tokens(loaded, local)
    assert counted == (local + loads if loads else 0)


def test_cached_tokens_are_the_gpu_hit_extended_by_the_tier(serve, model, monkeypatch):
    sched = make(serve, model)
    tier(sched, range(20, 30))
    loaded = request("loaded", 800, 2, 1.0, token=1)
    monkeypatch.setattr(sched, "_local_prefix_hit", lambda request: ((), 320))
    assert serve.flatshare_queue.cached_tokens(sched, loaded) == 480
    monkeypatch.setattr(sched, "_local_prefix_hit", lambda request: ((), 640))
    assert (
        serve.flatshare_queue.cached_tokens(sched, loaded) == 640
    )  # the tier misses at 640: the GPU's hit
    monkeypatch.setattr(sched, "_local_prefix_hit", lambda request: None)
    assert serve.flatshare_queue.cached_tokens(sched, loaded) == 0


def test_a_request_that_skips_the_prefix_cache_has_nothing_cached(serve, model):
    sched = make(serve, model)
    tier(sched, 50)
    for skips, want in ((True, 0), (False, 800)):  # the second is the negative control
        params = SamplingParams(skip_reading_prefix_cache=skips)
        loaded = Request("loaded", [1] * 800, params, pooling_params=None)
        assert serve.flatshare_queue.tier_tokens(sched, loaded) == want


def test_what_the_tier_holds_is_not_left_to_compute(serve, model):
    sched = make(serve, model)
    tier(sched, 40)
    loaded = request("loaded", 800, 2, 1.0, token=1)
    other = request("other", 400, 2, 2.0, token=2)
    sched.waiting.add_request(loaded)
    sched.waiting.add_request(other)
    in_debt(sched)
    sched.waiting.begin_step()
    # 800 - 640 = 160 left against 400; without the tier's count, the negative control, 800 against 400.
    assert sched.waiting.peek_request().request_id == "loaded"
    tier(sched, 0)
    sched.waiting._counted.clear()
    sched.waiting.begin_step()
    assert sched.waiting.peek_request().request_id == "other"


def test_a_step_counts_little_and_nothing_beside_a_call(serve, model, monkeypatch):
    """A step counts at most COUNTS_PER_STEP requests, the never counted first, and none while a call waits."""
    sched = make(serve, model)
    calls = []
    monkeypatch.setattr(
        serve.flatshare_queue,
        "cached_tokens",
        lambda s, request: calls.append(request.request_id) or 0,
    )
    now = time.time()
    for i in range(6):
        sched.waiting.add_request(request(f"a{i}", 64, 2, now - i, token=i + 1))
    sched.waiting.begin_step()
    assert len(calls) == 2
    sched.waiting.begin_step()
    sched.waiting.begin_step()
    assert len(calls) == 6 and len(set(calls)) == 6  # each counted once before any is counted again
    calls.clear()
    sched.waiting.add_request(request("call", 64, 0, now, token=9))
    sched.waiting.begin_step()
    assert calls == []
    # The order still stands: the call first, then the agents by their (stale) counts.
    assert sched.waiting.peek_request().request_id == "call"


def test_a_running_call_or_an_announced_turn_stops_the_counts(serve, model, monkeypatch):
    sched = make(serve, model)
    calls = []
    monkeypatch.setattr(
        serve.flatshare_queue,
        "cached_tokens",
        lambda s, request: calls.append(request.request_id) or 0,
    )
    sched.waiting.add_request(request("agent", 64, 2, time.time(), token=1))
    sched.running.append(SimpleNamespace(priority=0))
    sched.waiting.begin_step()
    assert calls == []
    sched.running.clear()
    sched._hint_until = time.monotonic() + 60
    sched.waiting.begin_step()
    assert calls == []
    sched._hint_until = 0.0
    sched.waiting.begin_step()
    assert calls == ["agent"]


def test_the_head_holds_until_it_is_popped(serve, model):
    """The waiting loop peeks a request and pops it later: a request preempted in between does not take its place."""
    sched = make(serve, model)
    in_debt(sched)
    sched.waiting.add_request(request("b", 400, 2, 1.0, token=2))
    sched.waiting.begin_step()
    peeked = sched.waiting.peek_request()
    sched.waiting.prepend_request(request("a", 64, 2, 2.0, token=1))
    assert sched.waiting.peek_request() is peeked and sched.waiting.pop_request() is peeked
    assert sched.waiting.peek_request().request_id == "a"


def test_schedule_fixes_the_order_each_step(serve, model, monkeypatch):
    sched = make(serve, model)
    begun = []
    monkeypatch.setattr(sched.waiting, "begin_step", lambda: begun.append(True))
    step(sched)
    step(sched)
    assert len(begun) == 2


def test_make_room_sees_a_lower_priority_anywhere_in_the_queue(serve, model):
    """make-room reads a PriorityRequestQueue's heap for a lower priority, its leaves alone: this queue is not one."""
    sched = make(serve, model)
    sched.add_request(request("agent", 64, 2, 1.0, token=1))
    sched.add_request(request("call-1", 64, 0, 2.0, token=2))
    sched.add_request(request("call-2", 64, 0, 3.0, token=3))
    sched.add_request(request("call-3", 64, 0, 4.0, token=4))
    sched.waiting.begin_step()
    assert sched._has_lower_priority_than(sched.waiting, 0)
    assert not sched._has_lower_priority_than(sched.waiting, 2)


@pytest.mark.parametrize("share", [0.05, 0.5])
def test_it_runs_as_a_queue_in_the_scheduler(serve, model, share):
    """Every request ends, whatever the share, and one removed while waiting leaves no state behind."""
    sched = make(serve, model, share=share)
    reqs = [
        request(f"r{i}", 64 * (1 + i % 5), 2 + i % 2, float(i), token=i + 1, max_tokens=2)
        for i in range(12)
    ]
    for req in reqs:
        sched.add_request(req)
    gone = reqs[-1]
    sched.finish_requests(gone.request_id, type(gone.status).FINISHED_ABORTED)
    for _ in range(200):
        if all(r.is_finished() for r in reqs):
            break
        step(sched)
    assert all(r.is_finished() for r in reqs)
    step(sched)
    assert not sched.waiting and not sched.waiting._counted and not sched.waiting._taken


def test_it_runs_beside_make_rooms_preemption(serve, model):
    """test_trace.py's pressure workload: background decodes fill a pool of 48 blocks, and interactive requests and
    voice turns preempt them, which puts them back in the waiting queue: every request ends, preemptions happened, and
    the queue keeps no state after."""
    import test_trace as TR

    sched = scheduler(
        serve.AsyncScheduler,
        model,
        48,
        dict(SWITCHES),
        max_num_batched_tokens=128,
        long_prefill_token_threshold=64,
        prefix_caching=True,
        additional={"flatshare_queue": {"oldest_share": 0.25}},
    )
    pending = TR.pressure_workload()
    reqs = [req for _, req in pending]
    preempted = 0
    for n in range(8 * TR.STEPS):
        while pending and pending[0][0] == n:
            sched.add_request(pending.pop(0)[1])
        preempted += len(step(sched).preempted_req_ids or ())
        if not pending and all(req.is_finished() for req in reqs):
            break
    assert all(req.is_finished() for req in reqs)
    assert preempted > 0
    step(sched)
    assert not sched.waiting and not sched.waiting._counted


@pytest.mark.parametrize("workload", ["suite", "pressure"])
def test_at_a_share_of_one_it_schedules_as_vllms_queue(serve, model, workload):
    """With the whole prefill going to the longest wait the order is arrival within a priority, vLLM's own: the queue
    then schedules as vLLM's, step for step, preemptions and skips included, so its contract with the scheduler (peek,
    pop, prepend, removal) is vLLM's queue's. The negative control: at a quarter the schedule differs."""
    import test_trace as TR

    def trace(share):
        sched = scheduler(
            serve.AsyncScheduler,
            model,
            48,
            dict(SWITCHES),
            max_num_batched_tokens=128,
            long_prefill_token_threshold=64,
            prefix_caching=True,
        )
        if share is not None:
            sched.waiting = serve.flatshare_queue.CacheAwareQueue(sched, share)
        return TR.trace(sched, requests(), sync=True)

    requests = {"suite": TR.T.workload, "pressure": TR.pressure_workload}[workload]
    vllms, whole = trace(None), trace(1.0)
    first = next((i for i, (a, b) in enumerate(zip(vllms, whole, strict=True)) if a != b), None)
    assert first is None, f"first divergence at step {first}: {vllms[first]} against {whole[first]}"
    if workload == "suite":  # the pressure workload's waiting agents of one priority do not compete
        assert trace(0.25) != vllms


def test_it_reports_what_waits_to_vllms_tally(serve, model):
    """vLLM 0.36 counts the waiting requests by what its queues report, where the engine logs its iterations' details:
    each request that enters the queue and each that leaves it, by whatever way."""
    sched = make(serve, model)
    counted = {}
    sched.queued_workload_tally = SimpleNamespace(
        add=lambda queue, request: counted.update({request: queue}),
        discard=lambda queue, request: counted.pop(request),
    )
    queue = serve.flatshare_queue.CacheAwareQueue(sched, 0.25)
    reqs = [request(f"r{i}", 64, 2, float(i), token=i + 1) for i in range(6)]
    queue.add_request(reqs[0])
    queue.prepend_request(reqs[1])
    queue.prepend_requests(reqs[2:])
    assert counted == dict.fromkeys(reqs, queue)
    popped = queue.pop_request()
    assert counted.keys() == set(reqs) - {popped}
    queue.prepend_requests([popped])  # skipped, not admitted
    queue.remove_request(reqs[1])
    queue.remove_requests(reqs[1:4])
    assert counted.keys() == set(queue) == {reqs[0], reqs[4], reqs[5]}


def test_the_effective_file_records_the_queue_installed(serve, model, tmp_path, monkeypatch):
    """The file serving-check reads is written once the queue is installed, so it says what runs."""
    import json

    path = tmp_path / "engine-effective.json"
    monkeypatch.setenv("FLATSHARE_ENGINE_EFFECTIVE", str(path))
    make(serve, model)
    written = json.loads(path.read_text())
    assert written["queue"] == {
        "oldest_share": 0.25,
        "waiting_queue": "flatshare_queue.CacheAwareQueue",
    }
    # The negative control: without the table, vLLM's queue, written as a share of 1.
    scheduler(serve.AsyncScheduler, model, 512, dict(SWITCHES), max_model_len=4096)
    assert json.loads(path.read_text())["queue"]["oldest_share"] == 1


def test_a_call_holding_kv_stops_the_counts(serve, model, monkeypatch):
    """A call whose KV load is done waits in kv_holding_waiting, not in the queue: it stops the counts as well."""
    sched = make(serve, model)
    calls = []
    monkeypatch.setattr(
        serve.flatshare_queue,
        "cached_tokens",
        lambda s, request: calls.append(request.request_id) or 0,
    )
    sched.waiting.add_request(request("agent", 64, 2, time.time(), token=1))
    call = request("call", 64, 0, time.time(), token=2)
    sched.kv_holding_waiting.add_request(call)
    sched.waiting.begin_step()
    assert calls == []
    sched.kv_holding_waiting.remove_request(call)
    sched.waiting.begin_step()
    assert calls == ["agent"]
