"""A run's compact record, to commit (``flatshare-bench e2 export``): the few small files that a report reads.

:func:`compact` gives run.json and summary.json from a run directory or from a record alike, so the report of either is
the same. A record keeps no log, no export, no credential and no path under a home directory.
"""

from __future__ import annotations

import re
import shutil
import statistics
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson

from flatshare_bench.e2.rundir import write_json

COPIED = ("arm.toml", "bots/summary.json", "bots/turns.jsonl")
"""The files a record copies as they are, beside its run.json, its summary.json and a reduced engine.json."""
VLLM_ENGINE = {
    "model_config": ("model", "revision", "max_model_len", "dtype", "quantization"),
    "cache_config": (
        "block_size",
        "enable_prefix_caching",
        "cache_dtype",
        "kv_cache_memory_bytes",
        "num_gpu_blocks",
    ),
    "scheduler_config": (
        "policy",
        "max_num_batched_tokens",
        "long_prefill_token_threshold",
        "max_num_seqs",
        "async_scheduling",
        "watermark",
        "max_num_queued_tokens",
        "scheduler_cls",
    ),
    "kv_transfer_config": ("kv_connector", "kv_connector_extra_config"),
}
"""What a record keeps of vLLM's configuration, beside its tokenizer, its linear kernels and all of its
``additional_config``: what a run checks, and what it takes to serve the same engine again."""
SGLANG_ENGINE = (
    "model_path",
    "revision",
    "context_length",
    "dtype",
    "quantization",
    "kv_cache_dtype",
    "page_size",
    "disable_radix_cache",
    "mem_fraction_static",
    "max_total_tokens",
    "max_total_num_tokens",
    "schedule_policy",
    "chunked_prefill_size",
    "max_running_requests",
    "enable_priority_scheduling",
    "schedule_low_priority_values_first",
    "priority_scheduling_preemption_threshold",
    "enable_hierarchical_cache",
    "hicache_ratio",
    "hicache_write_policy",
)
"""The same of SGLang's server arguments."""
HOME = re.compile(r"/(?:home|Users)/([^/\s\"']+)|/root(?=/)")
"""A home directory; the group is the login that it gives away."""
_CACHED_MODEL = re.compile(r"models--(?P<name>[^/]+)/snapshots/(?P<revision>[0-9a-f]+)")
GPU_TIME = "%Y/%m/%d %H:%M:%S.%f"
"""nvidia-smi's timestamp, which campaign.sh has it write in UTC."""


def compact(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """The run.json and summary.json of the run in ``run_dir``, a run directory or a record; None for a run that did
    not complete. A run directory's summary gains ``gpu``, from the samples that campaign.sh took beside the run."""
    path = run_dir / "run.json"
    run = orjson.loads(path.read_bytes()) if path.exists() else {}
    if run.get("status") != "complete":
        return None
    summary = orjson.loads((run_dir / "summary.json").read_bytes())
    if (samples := run_dir / "gpu.csv").exists():
        summary["gpu"] = gpu(samples, run["window"])
    return run, summary


def export_point(run_dir: Path, out: Path) -> Path | None:
    """Write the record of the run in ``run_dir`` into ``out``, at CAMPAIGN/RUN as the run directory sits in its
    campaign, and return its directory; None for a run that did not complete."""
    if (found := compact(run_dir)) is None:
        return None
    run, summary = found
    record = out / run_dir.absolute().parent.name / run_dir.absolute().name
    record.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        if (run_dir / name).exists():  # a run without calls has none of the callers' files
            (record / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(run_dir / name, record / name)
    write_json(record / "run.json", rewrite(run, from_home))
    write_json(record / "summary.json", summary)
    if (engine := point_engine(run_dir)) is not None:
        write_json(record / "engine.json", engine)
    return record


def rewrite(value: Any, change: Callable[[str], str]) -> Any:
    """``value`` with ``change`` applied to every string in it."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, Mapping):
        return {key: rewrite(item, change) for key, item in value.items()}
    if isinstance(value, list):
        return [rewrite(item, change) for item in value]
    return value


def from_home(text: str) -> str:
    """``text`` with every path under a home directory written from ``~``."""
    return HOME.sub("~", text)


# The engine


def point_engine(run_dir: Path) -> dict[str, Any] | None:
    """The engine of a run as its record keeps it, from a run directory or a record; None without one."""
    path = run_dir / "engine.json"
    return engine_settings(orjson.loads(path.read_bytes())) if path.exists() else None


def engine_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """An engine's own configuration (engine.json, from its ``/server_info``) reduced to what a record keeps, its
    model and tokenizer named by their ids rather than by paths. Reducing it again changes nothing."""
    if "model_config" not in config:
        return rewrite({key: config.get(key) for key in SGLANG_ENGINE}, from_home)
    settings: dict[str, Any] = {
        section: None if config.get(section) is None else {k: config[section].get(k) for k in keys}
        for section, keys in VLLM_ENGINE.items()
    }
    # The first records name neither the kernels nor the tokenizer.
    if (kernels := config.get("kernel_config")) is not None:
        settings["kernel_config"] = {"linear_backend": kernels.get("linear_backend")}
    settings["additional_config"] = config.get("additional_config")
    if model := settings["model_config"]:
        model["model"], model["revision"] = model_id(model["model"], model["revision"])
        source = config["model_config"]
        if "tokenizer" in source:
            model["tokenizer"], model["tokenizer_revision"] = model_id(
                source["tokenizer"], source.get("tokenizer_revision")
            )
    return rewrite(settings, from_home)


def model_id(name: Any, revision: Any) -> tuple[Any, Any]:
    """A model's Hugging Face id and revision, where vLLM names it by its path in the cache
    (``models--ORG--NAME/snapshots/REVISION``), as it does offline; any other name as it is."""
    if cached := _CACHED_MODEL.search(str(name)):
        return cached["name"].replace("--", "/", 1), cached["revision"]
    return name, revision


# The GPU


def gpu(path: Path, window: Mapping[str, float]) -> dict[str, Any]:
    """The GPU's median clock and highest temperature during the window, and its name, from gpu.csv: nvidia-smi's
    samples, one a second. Where the samples are of several GPUs, only those of the one that the file's ``# gpu UUID``
    line names count, and none without that line."""
    rows, named = [], None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("# gpu "):
            named = line.split()[2]
        fields = [field.strip() for field in line.split(",")]
        try:
            at = datetime.strptime(fields[0], GPU_TIME).replace(tzinfo=UTC).timestamp()
        except ValueError:
            continue  # a comment, or a line cut short when the sampling stopped
        if window["start"] <= at <= window["end"]:
            rows.append(fields)
    if len({row[7] for row in rows if len(row) > 7}) > 1:
        rows = [row for row in rows if len(row) > 7 and row[7] == named]

    def numbers(column: int) -> list[float]:
        """A column without its unit ("2805 MHz"), and without the samples that have none ("[N/A]")."""
        found = []
        for row in rows:
            try:
                found.append(float(row[column].split()[0]))
            except (IndexError, ValueError):
                continue
        return found

    clocks, temperatures = numbers(1), numbers(3)
    kept: dict[str, Any] = {
        "sm_clock_p50_mhz": round(statistics.median(clocks)) if clocks else None,
        "temperature_max_c": round(max(temperatures)) if temperatures else None,
    }
    if names := [row[6] for row in rows if len(row) > 6 and row[6]]:
        kept["name"] = statistics.mode(names)
    return kept
