"""flatshare_copy (src/flatshare_vllm/serve/flatshare_copy.py) on CPU, on vLLM's own CPU-tier worker: it takes vLLM's
copy selection with only the size threshold lifted, so the box's 64 KiB pages, which vLLM sends to the copy engine, go
to the SM kernel; it refuses where vLLM's other conditions fail; and the serve module installs it only when asked and
records what it installed. The kernel itself runs on the card only (the install checks it there before the first
load)."""

import functools
import importlib
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm.v1.kv_offload.cpu.spec")

import torch
from test_make_room import module, scheduler  # noqa: F401
from test_queue import SERVE, SWITCHES, serve  # noqa: F401
from vllm import _custom_ops as ops
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer import kv_transfer_state
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalKVCaches, CanonicalKVCacheTensor

# Where vLLM selects the copy, where its SM kernel is, and where the tier's memory is allocated.
try:
    from vllm.v1.kv_offload.cpu import gpu_worker, swap_blocks_triton

    selection, kernel, memory = gpu_worker, swap_blocks_triton, gpu_worker
except ImportError:  # vLLM 0.36
    from vllm.v1.kv_offload.cpu.endpoints import local
    from vllm.v1.kv_offload.cpu.platforms import cuda
    from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

    selection, kernel, memory = cuda, cuda, local

PAGE = 64 * 1024
"""The box's page, as the install reported it there: 16 tokens of one layer's K and V, 8 KV heads of 128 in bf16."""


@pytest.fixture
def flatshare_copy(monkeypatch):
    monkeypatch.syspath_prepend(str(SERVE))
    monkeypatch.delitem(sys.modules, "flatshare_copy", raising=False)
    copy = importlib.import_module("flatshare_copy")
    # The CPU test box has no usable Triton and pins no memory: stand in for what vLLM's worker asks of both.
    monkeypatch.setattr(selection, "HAS_TRITON", True)
    monkeypatch.setattr(
        selection, "triton", SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length())
    )
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, pin_memory=False, **k: zeros(*a, **k))
    monkeypatch.setattr(kernel, "NUM_SMS", kernel.NUM_SMS)
    warmed = []
    monkeypatch.setattr(copy, "warm", lambda fn, page, least: warmed.append((page, least)))
    copy.warmed = warmed
    return copy


class OnGPU(torch.Tensor):
    """A KV tensor that says it is on the GPU, as vLLM's worker checks before 0.36."""

    is_cuda = True


def connect(monkeypatch, pinned=True, pages=(PAGE,)):
    """vLLM's own CPU-tier worker behind this process's connector, over a layer of KV for each of ``pages``."""
    monkeypatch.setattr(memory, "PIN_MEMORY", pinned)
    layers = [torch.zeros(2, page, dtype=torch.int8).as_subclass(OnGPU) for page in pages]
    caches = CanonicalKVCaches(
        [CanonicalKVCacheTensor(*layer) for layer in zip(layers, pages, strict=True)],
        [[CanonicalKVCacheRef(i, page) for i, page in enumerate(pages)]],
    )
    if memory is selection:
        worker = gpu_worker.CPUOffloadingWorker(caches, blocks_per_chunk=1, num_cpu_chunks=2)
    else:
        worker = CPUOffloadingWorker(
            local.LocalCPUEndpoint(caches, 1, num_cpu_chunks=2, runtime=cuda.CudaRuntime())
        )
    agent = SimpleNamespace(connector_worker=SimpleNamespace(worker=worker))
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", agent)
    return worker


def copies_with(handler):
    """The function a direction of the worker copies with."""
    return handler._swap_blocks_batch if memory is selection else handler._engine.config.copy_fn


def test_vllm_sends_the_boxs_pages_to_the_copy_engine(flatshare_copy, monkeypatch):
    """The negative control: without the install, vLLM's selection for these pages is the copy engine, and for pages
    under its threshold the SM kernel."""
    loads = connect(monkeypatch)._load_handler
    assert copies_with(loads) is ops.swap_blocks_batch
    loads = connect(monkeypatch, pages=(16 * 1024,))._load_handler
    assert copies_with(loads).func is kernel.swap_blocks_batch


def test_loads_go_to_the_sm_kernel(flatshare_copy, monkeypatch):
    worker = connect(monkeypatch)
    report = flatshare_copy.install(4)
    copy = copies_with(worker._load_handler)
    assert isinstance(copy, functools.partial) and copy.func is kernel.swap_blocks_batch
    assert copy.keywords == {"bytes_per_chunk": 8192}
    assert copies_with(worker._store_handler) is ops.swap_blocks_batch
    assert kernel.NUM_SMS == 4
    assert selection.THRESHOLD_BYTES == kernel.THRESHOLD_BYTES == 28 * 1024
    assert flatshare_copy.warmed == [(PAGE, 16)]
    assert report == {"sm_load_programs": 4, "bytes_per_chunk": 8192, "page_bytes": [PAGE]}


@pytest.mark.parametrize("case", ["no connector", "unpinned", "odd pages"])
def test_it_refuses_where_vllms_conditions_fail(flatshare_copy, monkeypatch, case):
    pages = (PAGE, 36) if case == "odd pages" else (PAGE,)
    worker = connect(monkeypatch, pinned=case != "unpinned", pages=pages)
    if case == "no connector":
        monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", None)
    with pytest.raises(RuntimeError, match="flatshare_copy"):
        flatshare_copy.install(4)
    assert copies_with(worker._load_handler) is ops.swap_blocks_batch
    assert selection.THRESHOLD_BYTES == 28 * 1024
    assert flatshare_copy.warmed == []


@pytest.mark.parametrize(
    "table, want",
    [({"sm_load_programs": 4}, 4), ({"sm_load_programs": 0}, 0), (None, 0)],
)
def test_the_serve_module_installs_it_only_when_asked(serve, model, monkeypatch, table, want):  # noqa: F811
    calls = []
    monkeypatch.setattr(
        serve.flatshare_copy,
        "install",
        lambda programs: (
            calls.append(programs) or {"sm_load_programs": programs, "page_bytes": [PAGE]}
        ),
    )
    additional = {"flatshare_copy": table} if table is not None else None
    sched = scheduler(
        serve.AsyncScheduler, model, 512, dict(SWITCHES), max_model_len=4096, additional=additional
    )
    assert calls == ([want] if want else [])
    assert serve.effective(sched)["copy"]["sm_load_programs"] == want


def test_a_negative_count_is_refused(serve, model):  # noqa: F811
    with pytest.raises(ValueError, match="sm_load_programs"):
        scheduler(
            serve.AsyncScheduler,
            model,
            512,
            dict(SWITCHES),
            max_model_len=4096,
            additional={"flatshare_copy": {"sm_load_programs": -1}},
        )


def test_a_budget_for_loads_within_the_step_is_refused(serve, model, monkeypatch):  # noqa: F811
    """From vLLM 0.33 on ``sync_load_budget_bytes`` loads within the step, through a handler that install() leaves on
    the copy engine: the engine does not start with both."""
    monkeypatch.setattr(serve.flatshare_copy, "install", lambda programs: {"page_bytes": [PAGE]})

    def start(budget, programs):
        extra = {"cpu_bytes_to_use": 1 << 24, "sync_load_budget_bytes": budget}
        scheduler(
            serve.AsyncScheduler,
            model,
            512,
            dict(SWITCHES),
            max_model_len=4096,
            additional={"flatshare_copy": {"sm_load_programs": programs}},
            kv_transfer=KVTransferConfig(
                kv_connector="OffloadingConnector",
                kv_role="kv_both",
                kv_connector_extra_config=extra,
            ),
        )

    with pytest.raises(ValueError, match="sync_load_budget_bytes"):
        start(1 << 20, 4)
    start(0, 4)  # the negative controls: either of the two alone
    start(1 << 20, 0)


def test_the_effective_file_records_the_copy_installed(serve, model, tmp_path, monkeypatch):  # noqa: F811
    """The file serving-check reads is written once the copy is installed, so it says what runs."""
    import json

    path = tmp_path / "engine-effective.json"
    monkeypatch.setenv("FLATSHARE_ENGINE_EFFECTIVE", str(path))
    monkeypatch.setattr(
        serve.flatshare_copy,
        "install",
        lambda programs: {"sm_load_programs": programs, "page_bytes": [PAGE]},
    )
    scheduler(
        serve.AsyncScheduler,
        model,
        512,
        dict(SWITCHES),
        max_model_len=4096,
        additional={"flatshare_copy": {"sm_load_programs": 4}},
    )
    assert json.loads(path.read_text())["copy"] == {"sm_load_programs": 4, "page_bytes": [PAGE]}
