"""What the engine's CPU tier holds once it has been filled past its capacity (:func:`fill_cpu_tier`)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import httpx
import orjson

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.engine import MEASURE
from flatshare_bench.protocol import DEFAULT_MODEL
from flatshare_bench.tiers import TierProbe, TiersConfig, pool_tokens, random_prompt
from flatshare_stats import metric_samples, summarize

STORES = "vllm:kv_offload_store_bytes_total"
FILL_TOKENS = 16_384


async def fill_cpu_tier(
    client: httpx.AsyncClient, out: Path, *, factor: float = 2.0, tokens: int = 8192
) -> dict[str, Any]:
    """Store ``factor`` times what the tier holds, and check that it dropped the oldest prompt, which is then computed
    again, and kept the latest, which loads back once the GPU pool has been flushed. Nothing else may use the engine
    meanwhile. Writes the record to ``out``."""
    config = TiersConfig(url=str(client.base_url), model=DEFAULT_MODEL, lengths=(), priority=None)
    async with client:
        probe = TierProbe(client, config)
        answer = await client.get("/server_info", params={"config_format": "json"})
        if answer.status_code == 404:
            raise E2Error(f"the engine has no /server_info. {MEASURE}")
        connector = answer.json()["vllm_config"]["kv_transfer_config"]
        capacity = int(connector["kv_connector_extra_config"]["cpu_bytes_to_use"])

        async def stored() -> float:
            return sum(v for _, _, v in metric_samples(await probe.metrics(), (STORES,)))

        probe.pool = pool_tokens(await probe.metrics()) or 0
        first = random_prompt(probe.rng, tokens)
        rows = [await probe.measure(0, "recompute", first)]
        start, target = await stored(), factor * capacity
        fill_ms: list[float] = []
        failure, limit = None, math.inf
        while (gained := await stored() - start) < target:
            fills = len(fill_ms)
            if fills == 3:
                if gained <= 0:
                    failure = f"the CPU tier's store counter did not move in {fills} fills"
                    break
                limit = 2 * math.ceil(target / (gained / fills)) + 2  # twice what it should take
            if fills >= limit:
                failure = (
                    f"the CPU tier stored {gained:,.0f} of {target:,.0f} bytes in {fills} fills"
                )
                break
            began = time.perf_counter()
            await probe.complete(random_prompt(probe.rng, FILL_TOKENS))
            fill_ms.append((time.perf_counter() - began) * 1000)
        if failure is None:
            last = random_prompt(probe.rng, tokens)
            rows.append(await probe.measure(0, "recompute", last))
            await probe.flush()
            rows.append(await probe.measure(0, "cpu", last))
            rows.append(await probe.measure(0, "recompute", first))
        healthy = (await client.get("/health")).status_code == 200
    record = {
        "kind": "drill-cpu-tier",
        "capacity_bytes": capacity,
        "stored_bytes": gained,
        "fill_requests": len(fill_ms),
        "fill_ms": summarize(fill_ms),
        "samples": [sample.record() for sample in rows],
        "healthy": healthy,
        "failure": failure,
        "passed": healthy and failure is None and all(sample.valid for sample in rows),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(orjson.dumps(record, option=orjson.OPT_INDENT_2) + b"\n")
    return record
