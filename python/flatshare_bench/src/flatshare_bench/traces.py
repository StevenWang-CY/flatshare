"""Recorded coding-agent sessions, scaled to a small context (``flatshare-bench scale-traces``).

A session of the corpus (Weka's format) lists each request as the hashes of its 64-token blocks, and the main agents'
median prompt is 254,000 tokens. Dividing the tokens of a block by ``factor`` divides every request by it and leaves the hashes, and
with them which requests share a prefix, exactly as recorded:

    block_size  ->  block_size / factor
    in          ->  len(hash_ids) * the new block_size
    out         ->  ceil(out / factor)

AIPerf splits each new turn into the assistant's blocks and the user's by ``ceil(out / block_size)``, which this leaves
unchanged. Sessions, subagents and times are copied as they are.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

Trace = dict[str, Any]

_TRACE_ID = re.compile(r"[A-Za-z0-9._-]+")


def common_prefix_len(a: Sequence[Any], b: Sequence[Any]) -> int:
    """The length of the longest common prefix of two lists or strings, by a binary search over slices, which Python
    compares much faster than elements one by one."""
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n  # a[:lo] == b[:lo] and a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def iter_traces(src: Path) -> Iterator[Trace]:
    """The traces of a JSONL file, one a line, or of a directory of ``*.json``."""
    if src.is_dir():
        for path in sorted(src.glob("*.json")):
            yield orjson.loads(path.read_bytes())
        return
    with src.open("rb") as fh:
        for line in fh:
            if line.strip():
                yield orjson.loads(line)


def model_requests(trace: Trace) -> Iterator[dict[str, Any]]:
    """Every request of a trace, its subagents' among them."""
    for entry in trace["requests"]:
        if entry["type"] == "subagent":
            yield from entry["requests"]
        else:
            yield entry


def scale_trace(trace: Trace, factor: int) -> Trace:
    """Shrink ``trace`` in place by ``factor`` tokens per hash block and return it."""
    block_size = trace["block_size"]
    if factor < 1 or block_size % factor:
        raise ValueError(
            f"trace {trace['id']}: block_size {block_size} is not divisible by factor {factor}"
        )
    new_block_size = block_size // factor
    trace["block_size"] = new_block_size
    for entry in trace["requests"]:
        kind = entry["type"]
        if kind in ("n", "s"):
            _scale_request(entry, factor, new_block_size)
        elif kind == "subagent":
            for request in entry["requests"]:
                _scale_request(request, factor, new_block_size)
            if entry.get("total_tokens") is not None:
                entry["total_tokens"] = sum(r["in"] + r["out"] for r in entry["requests"])
            _scale_prefix_tokens(entry, factor)
        else:
            raise ValueError(f"trace {trace['id']}: unknown request type {kind!r}")
    _scale_prefix_tokens(trace, factor)
    trace.pop("totals", None)  # an optional summary, whose token counts would be stale
    return trace


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _scale_request(request: dict[str, Any], factor: int, block_size: int) -> None:
    hash_ids = request.get("hash_ids")
    if hash_ids:
        request["in"] = len(hash_ids) * block_size
    else:
        request["in"] = _ceil_div(request["in"], factor)
    request["out"] = _ceil_div(request["out"], factor)


def _scale_prefix_tokens(obj: dict[str, Any], factor: int) -> None:
    for key in ("tool_tokens", "system_tokens"):
        if obj.get(key):
            obj[key] = _ceil_div(obj[key], factor)


@dataclass
class ScaleSummary:
    traces: int = 0
    requests: int = 0
    peak_tokens: int = 0
    """The largest ``in + out`` of a request: the context the scaled corpus needs."""


def scale_corpus(src: Path, out_dir: Path, factor: int) -> ScaleSummary:
    """Scale every trace of ``src`` into ``out_dir``, a ``<trace id>.json`` each."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = ScaleSummary()
    for trace in iter_traces(src):
        if not _TRACE_ID.fullmatch(trace["id"]):
            raise ValueError(f"trace id {trace['id']!r} is not usable as a file name")
        scale_trace(trace, factor)
        sizes = [r["in"] + r["out"] for r in model_requests(trace)]
        summary.traces += 1
        summary.requests += len(sizes)
        summary.peak_tokens = max(summary.peak_tokens, *sizes, 0)
        (out_dir / f"{trace['id']}.json").write_bytes(orjson.dumps(trace))
    return summary
