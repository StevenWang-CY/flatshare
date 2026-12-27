"""A control host and a GPU node's engine as the tests stand them up: a home directory with the host's configuration,
stand-ins for AIPerf and the callers that run as real processes (fakes/), and an engine that answers as vLLM does."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from servers import UnixService

from flatshare_bench.e2 import tools
from flatshare_bench.e2.host import Host

REPO = Path(__file__).resolve().parents[3]
FAKES = Path(__file__).parent / "fakes"
EXAMPLE = REPO / "deploy" / "cyan" / "gateway.example.toml"
MODEL = "Qwen/Qwen3-4B-Instruct-2507-FP8"
REVISION = "8591804019c8b22094c3b5b4454e0edc05dffc98"
"""The reference GPU node's model (deploy/profiles/rtx-5060-ti.toml)."""
FROZEN_SCHEDULER = {
    "policy": "priority",
    "max_num_batched_tokens": 512,
    "long_prefill_token_threshold": 256,
    "scheduler_cls": None,  # vLLM's own
}
STOCK_SCHEDULER = {
    "policy": "fcfs",
    "max_num_batched_tokens": 2048,
    "long_prefill_token_threshold": 0,
}
needs_waitid = pytest.mark.skipif(not hasattr(os, "waitid"), reason=tools.NEEDS_WAITID)
PROC = pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="reads /proc (Linux)")


@dataclass(frozen=True)
class FakeHost(Host):
    """A control host whose programs are the stand-ins."""

    def aiperf(self) -> list[str]:
        return [sys.executable, str(FAKES / "fake_aiperf.py")]

    def callers(self, command: str) -> list[str]:
        return [sys.executable, str(FAKES / f"fake_{command}.py")]


def make_home(home: Path, corpus: str) -> Path:
    """A control host's home directory: the gateway's configuration, the keys, and an empty ``corpus``."""
    config = home / ".config" / "flatshare"
    config.mkdir(parents=True)
    (config / "gateway.toml").write_text(EXAMPLE.read_text())
    (config / "gateway-keys.env").write_text("FLATSHARE_GATEWAY_AGENTS_KEY=agents-key\n")
    (config / "livekit.env").write_text("LIVEKIT_API_KEY=k\nLIVEKIT_API_SECRET=s\n")
    (home / "flatshare" / "data" / corpus).mkdir(parents=True)
    return home


def engine_metrics(n: int) -> tuple[int, str]:
    return 200, (
        f'vllm:num_preemptions_total{{engine="0"}} {n}\n'
        f'vllm:prompt_tokens_by_source_total{{engine="0",source="local_compute"}} {100 * n}\n'
        'vllm:cache_config_info{block_size="16",num_gpu_blocks="2275"} 1\n'
    )


def fake_engine(scheduler: dict[str, Any]) -> UnixService:
    """vLLM on a GPU node, through its tunnel's socket: ``scheduler`` is what its /server_info reports,
    as variant.sh use would leave it."""
    vllm_config = {
        "scheduler_config": scheduler,
        # The model as vLLM's offline mode names it: by its path in the Hugging Face cache.
        "model_config": {
            "model": f"/home/alice/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507-FP8/snapshots/{REVISION}",
            "revision": REVISION,
            "max_model_len": 32768,
            "hf_token": "hf_secret",
        },
        "kernel_config": {"linear_backend": "auto", "moe_backend": "auto"},
        "additional_config": {},
    }
    return UnixService(
        {
            "/health": lambda n: (200, ""),
            "/metrics": engine_metrics,
            "/server_info": lambda n: (200, {"vllm_config": vllm_config}),
            "/version": lambda n: (200, {"version": "0.32.0"}),
            # Busy at first, as vLLM is while KV transfers finish.
            "/reset_prefix_cache": lambda n: (200, {"success": n > 1}),
        }
    )


def write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text)
    return path


def wait_for(path: Path, timeout: float = 10.0) -> Path:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.02)
    return path


def gone(pid: int, timeout: float = 5.0) -> bool:
    """Whether ``pid`` exits within ``timeout``: a killed orphan lasts until init reaps it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def titled(pid: int) -> None:
    """Wait for process ``pid`` to set its title, which blanks its environment and the mark in it."""
    deadline = time.monotonic() + 10
    while tools.TOOL_MARK.encode() in Path(f"/proc/{pid}/environ").read_bytes():
        assert time.monotonic() < deadline, f"{pid} never set its title"
        time.sleep(0.05)


def marked(mark: str) -> subprocess.Popen:
    """A process that lasts a minute, marked as a tool of e2 run with ``mark``."""
    env = os.environ | {tools.TOOL_MARK: mark}
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], env=env)
