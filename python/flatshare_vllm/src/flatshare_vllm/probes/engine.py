"""Single-engine discovery and transport shared by the scheduler probes."""

from __future__ import annotations

import json
import string
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

import aiohttp

import flatshare_stats as stats

BOX_MODEL = "Qwen/Qwen3-4B-Instruct-2507-FP8"
BOX_TOKEN_IDS = range(1000, 100_000)
CACHE_CONFIG = "vllm:cache_config_info"


@dataclass(frozen=True)
class Engine:
    url: str
    model: str
    max_model_len: int
    num_gpu_blocks: int
    block_size: int
    token_ids: Sequence[int]

    @property
    def pool_tokens(self) -> int:
        return self.num_gpu_blocks * self.block_size


async def chunks(
    response: aiohttp.ClientResponse, *, require_done: bool = False
) -> AsyncIterator[dict]:
    """Read the JSON events vLLM emits, ending at its stream terminator."""
    async for line in response.content:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        chunk = json.loads(data)
        if not isinstance(chunk, dict) or "error" in chunk:
            raise ValueError(f"engine stream error: {chunk}")
        yield chunk
    if require_done:
        raise ValueError("stream ended before [DONE]")


def token_count(usage: dict, field: str) -> int:
    value = usage.get(field) if isinstance(usage, dict) else None
    if type(value) is not int or value < 0:
        raise ValueError(f"engine usage has no valid {field}")
    return value


async def metrics(session: aiohttp.ClientSession, url: str) -> str:
    async with session.get(f"{url}/metrics") as response:
        response.raise_for_status()
        return await response.text()


async def read_engine(session: aiohttp.ClientSession, url: str) -> Engine:
    async with session.get(f"{url}/v1/models") as response:
        response.raise_for_status()
        card = (await response.json())["data"][0]
    pools = list(stats.metric_samples(await metrics(session, url), (CACHE_CONFIG,)))
    if len(pools) != 1:
        raise ValueError(f"one engine is required; {url}/metrics reports {len(pools)} KV pools")
    labels = pools[0][1]
    block_size, blocks = int(labels["block_size"]), int(labels["num_gpu_blocks"])
    if block_size < 1 or blocks < 2:
        raise ValueError(f"unusable KV pool: {blocks} blocks of {block_size} tokens")
    model = card["id"]
    ids = BOX_TOKEN_IDS
    if model != BOX_MODEL:
        # Token IDs are model-specific. Draw distinct, ordinary tokens from
        # this tokenizer; keep the original corpus for the published runs.
        text = " ".join(string.ascii_letters + string.digits + string.punctuation)
        body = {"model": model, "prompt": text, "add_special_tokens": False}
        async with session.post(f"{url}/tokenize", json=body) as response:
            response.raise_for_status()
            ids = tuple(dict.fromkeys((await response.json())["tokens"]))
        if len(ids) < 2:
            raise ValueError(f"{model} returned too few distinct prompt tokens")
    return Engine(url, model, int(card["max_model_len"]), blocks, block_size, ids)


def connect(address: str) -> tuple[aiohttp.ClientSession, str]:
    """A session to the engine at ``address``, and the base of its requests' URLs: on the engine's socket, they
    reach it whatever their host."""
    socket = address.removeprefix("unix:") if address.startswith("unix:") else None
    # Each background decode holds its stream while a separate connection
    # reads metrics and submits the timed request, including on large pools.
    connector = (
        aiohttp.UnixConnector(path=socket, limit=0) if socket else aiohttp.TCPConnector(limit=0)
    )
    session = aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=180))
    return session, "http://localhost" if socket else address
