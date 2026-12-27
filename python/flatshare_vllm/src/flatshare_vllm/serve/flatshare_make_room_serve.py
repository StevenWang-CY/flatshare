"""The scheduler a node serves with: make-room's, plus what the profile installs, plus an account of what it runs.

``--scheduler-cls flatshare_make_room_serve.AsyncScheduler`` (or ``Scheduler``, for engines without asynchronous steps)
extends the module build.py writes from the patches. Each piece below is off unless the engine's additional config asks
for it:

- ``flatshare_jit.margin_ms`` above 0: the next batch is scheduled just before the step in flight ends (flatshare_jit).
- ``flatshare_queue.oldest_share`` below 1: the agents wait in the cache-aware order (flatshare_queue).
- ``flatshare_copy.sm_load_programs`` above 0: loads from the CPU tier use vLLM's SM copy kernel (flatshare_copy).

Where FLATSHARE_ENGINE_EFFECTIVE names a file, the scheduler writes there the configuration it was built with, from
inside the engine core's process, and deploy/bin/serving-check holds it to the profile's serving.json. A write that
fails fails the engine's start.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import flatshare_copy
import flatshare_jit
import flatshare_make_room_scheduler as make_room
import flatshare_queue
import vllm

HELPERS = (flatshare_copy, flatshare_jit, flatshare_queue)
"""The modules this one installs from, whose SHA-256 the effective configuration gives beside this file's."""

SCHEMA = 1
"""The effective configuration's format; deploy/bin/serving-check refuses another."""
ENV = "FLATSHARE_ENGINE_EFFECTIVE"


def sha256(path: str | os.PathLike[str]) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plain(value: Any) -> Any:
    """``value`` as JSON holds it: enums by their value, other objects (a torch dtype) by their text."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return _plain(value.value) if hasattr(value, "value") else str(value)


def jit_settings(config: Any) -> dict[str, Any] | None:
    """The just-in-time scheduling the engine's additional config asks for, as numbers (a margin in ms and the step
    model's coefficients), or None where it asks for none or for a margin of 0."""
    jit = (config.additional_config or {}).get("flatshare_jit")
    if not jit or not jit.get("margin_ms"):
        return None
    if getattr(config.scheduler_config, "async_scheduling_depth", 2) > 2:  # an option of vLLM 0.36
        raise ValueError(
            "flatshare_jit waits for one step in flight: it needs --async-scheduling-depth 2"
        )
    return {
        "margin_ms": int(jit["margin_ms"]),
        "step_cost": {key: float(jit["step_cost"][key]) for key in flatshare_jit.STEP_COST},
    }


def effective(scheduler: Any) -> dict[str, Any]:
    """What ``scheduler``, a make-room scheduler just built, runs with."""
    config = scheduler.vllm_config
    model, sched, cache = config.model_config, config.scheduler_config, config.cache_config
    switches = scheduler._make_room_switches(config.additional_config.get("make_room", {}))
    transfer = config.kv_transfer_config
    return {
        "schema": SCHEMA,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "written_at": time.time(),
        "vllm_version": vllm.__version__,
        "scheduler_cls": f"{type(scheduler).__module__}.{type(scheduler).__qualname__}",
        "scheduler_module": {"name": make_room.__name__, "sha256": sha256(make_room.__file__)},
        "serve_module_sha256": sha256(__file__),
        "serve_modules_sha256": {
            Path(module.__file__).name: sha256(module.__file__) for module in HELPERS
        },
        "model": {
            "model": model.model,
            "revision": model.revision,
            "tokenizer": model.tokenizer,
            "tokenizer_revision": model.tokenizer_revision,
            "max_model_len": model.max_model_len,
            "dtype": _plain(model.dtype),
            "quantization": _plain(model.quantization),
        },
        "scheduler": {
            "policy": _plain(scheduler.policy),
            "max_num_batched_tokens": sched.max_num_batched_tokens,
            "max_num_scheduled_tokens": scheduler.max_num_scheduled_tokens,
            "long_prefill_token_threshold": sched.long_prefill_token_threshold,
            "max_num_seqs": sched.max_num_seqs,
            "async_scheduling": sched.async_scheduling,
            "enable_chunked_prefill": sched.enable_chunked_prefill,
        },
        "cache": {
            "block_size": scheduler.block_size,
            "num_gpu_blocks": cache.num_gpu_blocks,
            "pool_tokens": cache.num_gpu_blocks * scheduler.block_size,
            "kv_cache_memory_bytes": cache.kv_cache_memory_bytes,
            "gpu_memory_utilization": cache.gpu_memory_utilization,
            "enable_prefix_caching": cache.enable_prefix_caching,
            "cache_dtype": _plain(cache.cache_dtype),
        },
        "kv_transfer": None
        if transfer is None
        else {
            "kv_connector": transfer.kv_connector,
            "kv_role": _plain(transfer.kv_role),
            "kv_connector_extra_config": _plain(transfer.kv_connector_extra_config),
        },
        # What the scheduler holds, and the reserve and the retention as the table gave them (it holds both in blocks).
        "make_room": {
            "max_preemptions_per_step": scheduler.max_priority_preemptions_per_step,
            "budget_cap": scheduler.priority_prefill_budget_cap,
            "budget_cap_tokens": scheduler.priority_prefill_budget_cap_tokens,
            "reserve_tokens": switches["reserve_tokens"],
            "reserve_blocks": scheduler.reserve_blocks,
            "take_reservations": scheduler.take_reservations,
            "decode_hold_tokens": scheduler.decode_hold_tokens,
            "retain_tokens": switches["retain_tokens"],
            "retain_blocks": scheduler.retain_blocks,
            "retain_s": scheduler.retain_s,
            "hint_hold_ms": switches["hint_hold_ms"],
        },
        # What the constructor installed on the engine core: off is a margin of 0, the profile's own way to say it.
        "jit": jit_settings(config) or {"margin_ms": 0, "step_cost": None},
        # As installed, not as asked: vLLM's own queue is a share of 1, and its own load path 0 programs.
        "queue": {
            "oldest_share": scheduler.waiting.oldest_share
            if isinstance(scheduler.waiting, flatshare_queue.CacheAwareQueue)
            else 1,
            "waiting_queue": f"{type(scheduler.waiting).__module__}.{type(scheduler.waiting).__qualname__}",
        },
        "copy": scheduler.flatshare_copy or {"sm_load_programs": 0},
        "additional_config": _plain(dict(config.additional_config)),
    }


def write(path: str, report: dict[str, Any]) -> None:
    """``report`` to ``path``, whole: a reader finds the previous file or this one."""
    target = Path(path)
    staged = target.with_name(f".{target.name}.{os.getpid()}")
    try:
        staged.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        staged.replace(target)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


class _Serving:
    """What the profile installs, over either of make-room's schedulers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if jit := jit_settings(self.vllm_config):
            from vllm.v1.engine import core

            cost = flatshare_jit.StepCost(**jit["step_cost"])
            flatshare_jit.install(core.EngineCore, jit["margin_ms"] / 1e3, cost)
        if (share := flatshare_queue.oldest_share(self.vllm_config)) < 1:
            # No request has arrived: the queue it replaces is empty.
            self.waiting = flatshare_queue.CacheAwareQueue(self, share)
        self.flatshare_copy = None
        if programs := flatshare_copy.programs(self.vllm_config):
            self.flatshare_copy = flatshare_copy.install(programs)
        if path := os.environ.get(ENV):
            write(path, effective(self))

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        if isinstance(self.waiting, flatshare_queue.CacheAwareQueue):
            self.waiting.begin_step()
        return super().schedule(*args, **kwargs)


class Scheduler(_Serving, make_room.Scheduler):
    """For engines that run one step at a time, vLLM-Metal's among them."""


class AsyncScheduler(_Serving, make_room.AsyncScheduler):
    """For engines that schedule a step while the one before it runs."""
