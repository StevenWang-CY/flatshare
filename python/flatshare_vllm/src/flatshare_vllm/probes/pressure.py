"""Measure a realtime request under KV or prefill pressure on a vLLM engine.

The KV case fills the pool with decoding requests and submits a voice prompt larger than the
remaining 384 tokens of headroom. Disable make_room.reserve_tokens for this case so the last
background request can enter the pool. The prefill case submits the voice prompt while all agents
are running and at least one stream has yet to deliver its first token.

The engine supplies the model, context, block size and pool size. A 2,275-block pool with
16-token blocks and a 32,768-token context gives the reference workloads of two 17,999-token
prompts for KV and three 10,000-token prompts for prefill. Smaller contexts can require more
requests to fill the same pool. The output records the time to the first and 16th tokens, or
through the last token as well when --reply is set.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import time

import aiohttp

import flatshare_stats as stats

from .engine import Engine, chunks, connect, metrics, read_engine, token_count

RUNTIME = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
ENGINE = f"unix:{RUNTIME}/flatshare/engine.sock"  # the GPU node's engine socket
FREE_TOKENS = 384  # headroom for the background decodes, 24 blocks on the frozen box
# prefill: each priority-2 prompt takes 625 blocks for every 2,275 of the pool, 10,000 tokens on the frozen box.
PREFILL_BLOCKS, BOX_BLOCKS = 625, 2275
BACKGROUND = {"kv": 2, "prefill": 3}  # the fewest priority-2 requests of each case
# The priority-2 requests decode until the probe ends. With a short reply the first would finish while the second
# still prefills, and the voice turn would find half the pool free.
DECODE_TOKENS = 4096
FIRST_TOKENS = 16  # the voice turn is timed to its first token and to its 16th
CALL = (
    "the call is about a late order and the customer wants it moved to friday so check the address"
    " then confirm the time window and read back the total with tax before you say goodbye"
)


def decode_tokens(max_model_len: int) -> int:
    """Keep at least half of a short context available for prefill."""
    return min(DECODE_TOKENS, max_model_len // 2)


def background(
    case: str, num_gpu_blocks: int, block_size: int, max_model_len: int
) -> tuple[int, int]:
    """The priority-2 requests' count and prompt tokens, for a pool of ``num_gpu_blocks`` blocks as vLLM reports it
    (its null block included) and a context of ``max_model_len`` tokens. A prompt leaves room in the context for its
    decoded tokens; where the fewest requests could not, more of them share the same blocks."""
    decode = decode_tokens(max_model_len)
    longest = (max_model_len - decode) // block_size
    if longest < 1:
        raise ValueError(
            f"a context of {max_model_len} tokens leaves no room for {decode} decoded tokens"
        )
    if case == "kv":
        fill = num_gpu_blocks - 1 - FREE_TOKENS // block_size  # less vLLM's null block
        count = max(BACKGROUND["kv"], -(-fill // longest))
        # A prompt one token short of k blocks fills them with its first decoded token.
        if fill // count < 1:
            raise ValueError("the KV pool is too small for the voice turn and background prompts")
        return count, fill // count * block_size - 1
    blocks = BACKGROUND["prefill"] * (num_gpu_blocks * PREFILL_BLOCKS // BOX_BLOCKS)
    if blocks < BACKGROUND["prefill"]:
        raise ValueError("the KV pool is too small for the prefill case")
    count = max(BACKGROUND["prefill"], -(-blocks // longest))
    return count, blocks // count * block_size


async def engine_state(session: aiohttp.ClientSession, url: str, num_blocks: int) -> dict[str, int]:
    """The engine's running and waiting requests and free KV blocks, from its metrics."""
    exposition = await metrics(session, url)
    usage = sample(exposition, "vllm:kv_cache_usage_perc")
    return {
        "running": round(sample(exposition, "vllm:num_requests_running")),
        "waiting": round(sample(exposition, "vllm:num_requests_waiting")),
        "free": round((1 - usage) * num_blocks),
    }


def sample(exposition: str, name: str) -> float:
    """The metric from this engine's only KV pool."""
    values = [value for _, _, value in stats.metric_samples(exposition, (name,))]
    if len(values) != 1:
        raise ValueError(f"expected one sample of {name}, got {len(values)}")
    return values[0]


async def stream(
    session: aiohttp.ClientSession,
    url: str,
    path: str,
    body: dict,
    marks: tuple[int, ...] = (),
    first: asyncio.Event | None = None,
) -> list[float | None]:
    """Seconds to the first streamed token and to each token count in ``marks``, by the usage of each chunk. With
    ``first``, set it at the first token and read the stream to its end: closing the response would make vLLM abort
    the request. Without it, return at the last mark."""
    started = time.perf_counter()
    times: list[float | None] = [None] * (1 + len(marks))
    body = body | {
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    async with session.post(f"{url}{path}", json=body) as response:
        if response.status != 200:
            raise RuntimeError(f"{response.status}: {await response.text()}")
        async for chunk in chunks(response):
            usage = chunk.get("usage")
            if usage is None:
                continue
            tokens = token_count(usage, "completion_tokens")
            if times[0] is None and tokens:
                times[0] = time.perf_counter() - started
                if first is not None:
                    first.set()
            for i, mark in enumerate(marks, 1):
                if times[i] is None and tokens >= mark:
                    times[i] = time.perf_counter() - started
            if first is None and marks and times[-1] is not None:
                return times
    if times[0] is None:
        raise RuntimeError("the stream ended before its first token")
    return times


async def wait_for_pressure(
    session: aiohttp.ClientSession,
    engine: Engine,
    case: str,
    tasks: list[asyncio.Task],
    first_tokens: list[asyncio.Event],
) -> dict[str, int]:
    """Wait for a pressure sample while the background streams are still active."""
    while True:
        state = await engine_state(session, engine.url, engine.num_gpu_blocks - 1)
        if any(task.done() for task in tasks):
            raise RuntimeError(f"background work ended before the {case} condition ({state})")
        if case == "prefill" and all(event.is_set() for event in first_tokens):
            raise RuntimeError("all background requests began decoding before the prefill probe")
        if state["running"] == len(tasks) and (
            case == "prefill" or state["free"] * engine.block_size <= FREE_TOKENS
        ):
            return state
        # The metrics and streaming endpoints can publish the same step at different times.
        await asyncio.sleep(0.05)


async def main(address: str, case: str, reply: int | None, seed: int | None = None) -> None:
    rng = random.Random(seed)
    session, url = connect(address)
    async with session:
        engine = await read_engine(session, url)
        model, num_gpu_blocks, block_size = engine.model, engine.num_gpu_blocks, engine.block_size
        num_blocks = num_gpu_blocks - 1  # less vLLM's null block
        count, prompt_tokens = background(case, num_gpu_blocks, block_size, engine.max_model_len)
        bodies = [
            {
                "model": model,
                "prompt": [rng.choice(engine.token_ids) for _ in range(prompt_tokens)],
                "max_tokens": decode_tokens(engine.max_model_len),
                "ignore_eos": True,
                "priority": 2,
            }
            for _ in range(count)
        ]
        started = [asyncio.Event() for _ in bodies]
        # A voice session's history that the engine has never seen, so nothing of it is cached,
        # ending on the caller's turn.
        words = CALL.split()
        system = "You are a voice agent on a phone call. Answer briefly."
        messages = [{"role": "system", "content": system}] + [
            {"role": role, "content": " ".join(rng.choices(words, k=120)) + f" ({rng.random()})"}
            for role in ("user", "assistant", "user", "assistant", "user")
        ]
        tokenize = {"model": model, "messages": messages}
        async with session.post(f"{url}/tokenize", json=tokenize) as response:
            response.raise_for_status()
            voice_tokens = (await response.json())["count"]

        output = reply or 2 * FIRST_TOKENS
        if voice_tokens + output > engine.max_model_len:
            raise ValueError(
                f"voice prompt ({voice_tokens}) and reply ({output}) exceed the "
                f"{engine.max_model_len}-token context"
            )
        if case == "kv" and voice_tokens <= FREE_TOKENS:
            raise ValueError(
                f"the voice prompt ({voice_tokens} tokens) fits inside the KV headroom"
            )
        async with asyncio.timeout(180), asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(stream(session, url, "/v1/completions", body, first=event))
                for body, event in zip(bodies, started, strict=True)
            ]
            if case == "kv":
                await asyncio.gather(*(event.wait() for event in started))

            state = await wait_for_pressure(session, engine, case, tasks, started)
            body = {"model": model, "messages": messages, "priority": 0, "max_tokens": output}
            marks = (FIRST_TOKENS,)
            if reply is not None:
                marks += (reply,)
                body["ignore_eos"] = True
            decoding_at_dispatch = sum(event.is_set() for event in started)
            ttft, *marked = await stream(session, url, "/v1/chat/completions", body, marks)
            if reply is not None and marked[-1] is None:
                raise RuntimeError(f"the stream ended before reporting {reply} completion tokens")
            decoding_at_reply = sum(event.is_set() for event in started)
            after = await engine_state(session, url, num_blocks)
            timed = ", ".join(
                f"{mark} tokens " + ("—" if seconds is None else f"{seconds * 1000:.0f} ms")
                for mark, seconds in zip(marks, marked, strict=True)
            )
            print(
                f"{case}: priority-0 TTFT {ttft * 1000:.0f} ms, {timed},"
                f" for {voice_tokens} prompt tokens, sent with {state['running']} priority-2 requests of"
                f" {prompt_tokens} tokens running and {state['free']} of {num_blocks} blocks free; after"
                f" it, {after['running']} running and {after['waiting']} waiting"
            )
            if case == "prefill":
                print(
                    f"probe: background streams with a first token: {decoding_at_dispatch}/{count}"
                    f" at dispatch, {decoding_at_reply}/{count} at reply end"
                )
            for task in tasks:
                task.cancel()


def reply_tokens(value: str) -> int:
    length = int(value)
    if length <= FIRST_TOKENS:
        raise argparse.ArgumentTypeError(f"a whole reply is longer than {FIRST_TOKENS} tokens")
    return length


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "engine",
        nargs="?",
        default=ENGINE,
        help="the engine's address: unix: and its socket (the GPU node's), or http://host:port",
    )
    parser.add_argument("case", nargs="?", default="kv", choices=("kv", "prefill"))
    parser.add_argument(
        "--reply", type=reply_tokens, metavar="TOKENS", help="the voice turn's whole reply"
    )
    parser.add_argument("--seed", type=int, help="draw the same prompts on each comparison arm")
    args = parser.parse_args()
    asyncio.run(main(args.engine, args.case, args.reply, args.seed))
