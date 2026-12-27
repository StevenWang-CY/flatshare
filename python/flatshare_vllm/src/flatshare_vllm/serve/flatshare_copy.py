"""flatshare_copy: loads from the CPU tier go through vLLM's compute kernel for small pages, not the copy engine.

The GPU's copy engine runs one copy after another, so the few kilobytes a step needs wait behind a load of a gigabyte.
On the reference card (PCIe 3.0 x8) a step beside a load of 1.46 GB took up to 209 ms. vLLM 0.32 also has a Triton
kernel that copies with the GPU's compute units (SMs) and uses it for pages under 28 KiB. With 4 programs it moves the
same load at 6.1 GB/s, and the step beside it takes 6.1 ms, against 5.7 alone (benchmarks/results/2026-11-08-envelope).

The serve module installs it where ``flatshare_copy.sm_load_programs`` is above 0. The load handler gets the function
that vLLM's own selection returns with its size threshold lifted, so its other conditions stand: pinned host memory,
Triton, the platform, pages of whole 8-byte words. The kernel is compiled and checked before the first load. Copies to
the CPU tier keep the copy engine.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
from collections.abc import Iterator
from typing import Any

import torch

logger = logging.getLogger("vllm.flatshare_copy")


def programs(config: Any) -> int:
    """The SM copy kernel's programs the engine's additional config asks for; 0 where it asks for vLLM's choice."""
    copy = (config.additional_config or {}).get("flatshare_copy") or {}
    count = int(copy.get("sm_load_programs", 0))
    if count < 0:
        raise ValueError(f"flatshare_copy.sm_load_programs must be 0 (off) or more, not {count}")
    tier = config.kv_transfer_config
    if count and tier and int(tier.get_from_extra_config("sync_load_budget_bytes", 0)):
        # From vLLM 0.33 on these loads, which the step waits for, have a handler of their own.
        raise ValueError(
            "flatshare_copy.sm_load_programs cannot take the loads of sync_load_budget_bytes: set one of them to 0"
        )
    return count


def load_handler() -> tuple[Any, Any]:
    """This process's CPU-tier worker and its load handler, from the worker-side connector, or Nones."""
    from vllm.distributed.kv_transfer import kv_transfer_state

    agent = kv_transfer_state._KV_CONNECTOR_AGENT
    worker = getattr(getattr(agent, "connector_worker", None), "worker", None)
    return worker, getattr(worker, "_load_handler", None)


@contextlib.contextmanager
def any_page_size(module: Any) -> Iterator[None]:
    """vLLM's selection in ``module`` without its size threshold."""
    threshold = module.THRESHOLD_BYTES
    module.THRESHOLD_BYTES = math.inf
    try:
        yield
    finally:
        module.THRESHOLD_BYTES = threshold


def select(worker: Any, handler: Any) -> tuple[Any, Any, tuple[str, Any]]:
    """What vLLM's own selection gives the loads for pages of any size: the kernel's module, the copy function, and the
    attribute of ``handler`` that holds it, with its new value."""
    if hasattr(worker, "_endpoint"):
        # vLLM 0.36: a copy engine for each direction holds the function.
        from vllm.v1.kv_offload.cpu.platforms import cuda

        with any_page_size(cuda):
            engine = worker._endpoint.create_engine(device_to_cpu=False)
        return cuda, engine.config.copy_fn, ("_engine", engine)
    from vllm.v1.kv_offload.cpu import gpu_worker, swap_blocks_triton

    region = getattr(worker, "_mmap_region", None)
    pinned = gpu_worker.PIN_MEMORY and (region is None or region.is_pinned)
    with any_page_size(gpu_worker):
        copy = gpu_worker._select_swap_blocks_fn(handler.layer_refs_per_group, False, pinned)
    return swap_blocks_triton, copy, ("_swap_blocks_batch", copy)


def install(programs: int) -> dict[str, Any]:
    """Route the CPU tier's loads through ``programs`` programs of the SM copy kernel; what was installed, for the
    effective configuration."""
    worker, handler = load_handler()
    if handler is None:
        raise RuntimeError(
            "flatshare_copy: no CPU-tier load handler in this process: it needs the CPU tier and the uni executor"
        )
    kernel, copy, (attribute, value) = select(worker, handler)
    if not isinstance(copy, functools.partial):
        raise RuntimeError(
            "flatshare_copy: vLLM's selection keeps the copy engine here (host memory not pinned, no Triton, or pages "
            "not of whole words)"
        )
    kernel.NUM_SMS = programs
    pages = sorted({ref.page_size_bytes for group in handler.layer_refs_per_group for ref in group})
    warm(copy, pages[-1], kernel.MIN_N)
    setattr(handler, attribute, value)
    report = {
        "sm_load_programs": programs,
        "bytes_per_chunk": copy.keywords["bytes_per_chunk"],
        "page_bytes": pages,
    }
    logger.info("flatshare_copy: the CPU tier's loads copy through the SM kernel: %s", report)
    return report


WARM_JOBS = (0, 1)
"""What warm() adds to the kernel's least job count, MIN_N (16): Triton specializes the job count on its divisibility by
16, so a load of a count that is not a multiple of 16 would otherwise compile a second kernel during its step."""


def warm(copy: Any, page: int, least: int) -> None:
    """Compile the kernel before the first load, both of its specializations on enough pages to take its path (``least``
    and more), and check what each copied."""
    for extra in WARM_JOBS:
        n = least + extra
        host = torch.randint(0, 256, (n * page,), dtype=torch.uint8).pin_memory()
        device = torch.zeros(n * page, dtype=torch.uint8, device="cuda")
        offsets = torch.arange(n, dtype=torch.int64) * page
        copy(
            host.data_ptr() + offsets,
            device.data_ptr() + offsets.flip(0),
            torch.full((n,), page, dtype=torch.int64),
            is_src_access_order_any=True,
        )
        torch.cuda.synchronize()
        if not torch.equal(device.view(n, page).flip(0).cpu(), host.view(n, page)):
            raise RuntimeError(f"flatshare_copy: the SM copy kernel's check failed on {n} pages")
