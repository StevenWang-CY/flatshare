"""Measure realtime reply latency, agent waits and completed agent work under a sustained mixed load.

Two simulated callers share an engine with closed-loop coding agents. Agent prompts either grow
across turns or start fresh with each request. Pool size and context length set the default agent
count and prompt lengths. Use --reply to time complete replies or --hint to announce each turn
before submitting it.

Failed turns count at the 30-second timeout in the latency distribution. The summary reports
these failures, agents that stopped early, the agents' waits for a first token, and completed
requests, prompt tokens and output tokens per second. An agent still waiting at the end counts with
the wait it had, so a starved one shows. An engine started with --enable-prompt-tokens-details adds
the share of the prompt tokens it computed.
"""

import argparse
import asyncio
import logging
import math
import random
import statistics
import time
from dataclasses import dataclass, field

import aiohttp

import flatshare_stats as stats

from .engine import Engine, chunks, connect, read_engine, token_count

CALL = (
    "the order is late and the customer wants it moved to friday so check the address then confirm"
)
TIMEOUT_MS = 30_000.0  # E2's REPLY_TIMEOUT_MS
# A call's reply: 16 tokens, or with --reply a whole reply, timed to its 16th token as well.
FIRST_TOKENS = 16
AGENT_TOKENS = 48  # an agent's output tokens a turn
LONGEST_PROMPT = 30_000  # an agent's longest prompt
# The frozen box's agents, and its KV pool: 2,275 blocks of 16 tokens.
BOX_AGENTS, BOX_POOL_TOKENS = 12, 36_400
AGENT_THINK_S = (0, 3)  # an agent's thought after each turn
CALL_START_S, CALL_GAP_S = (0, 4), (4, 8)  # a call's first turn, then the time between its turns


def prompt_scale(engine: Engine) -> float:
    """Keep the longest agent prompt and its reply inside the context."""
    if engine.max_model_len <= AGENT_TOKENS:
        raise ValueError(f"the context is too short for {AGENT_TOKENS} output tokens")
    return min(1.0, (engine.max_model_len - AGENT_TOKENS) / LONGEST_PROMPT)


def agents_for_pool(engine: Engine) -> int:
    return max(1, round(BOX_AGENTS * engine.pool_tokens / BOX_POOL_TOKENS / prompt_scale(engine)))


@dataclass
class AgentWork:
    requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int | None = None
    """The prompt tokens the engine found cached, where it reports them."""
    waits_s: list[float] = field(default_factory=list)
    """Each request's wait for its first token, and what one still waiting at the end had waited."""
    unserved: int = 0

    def report(self, seconds: float) -> str:
        return (
            f"agents: {self.requests} requests in {seconds:.0f} s, {self.requests / seconds:.2f} a second, with"
            f" {self.prompt_tokens / seconds:,.0f} prompt and {self.output_tokens / seconds:,.0f} output tokens a second"
        )

    def waited(self) -> str:
        """The waits, and the share of the prompt tokens computed."""
        if len(self.waits_s) < 2:
            return f"agents' first tokens: {len(self.waits_s)}"
        waits = sorted(self.waits_s)
        q = stats.quantiles(waits, 20)
        line = (
            f"agents' first tokens: mean {statistics.mean(waits):.1f} p50 {statistics.median(waits):.1f}"
            f" p90 {q[17]:.1f} max {waits[-1]:.1f} s, {self.unserved} still waiting at the end"
        )
        if self.cached_tokens is not None and self.prompt_tokens:
            line += f"; {1 - self.cached_tokens / self.prompt_tokens:.1%} of the prompt computed"
        return line


async def before_deadline(delay: float, stop: float) -> bool:
    """Sleep until the next arrival if it falls inside the run."""
    if time.monotonic() + delay >= stop:
        return False
    await asyncio.sleep(delay)
    return time.monotonic() < stop


async def agent_turn(session: aiohttp.ClientSession, url: str, body: dict, work: AgentWork) -> None:
    """Send one fixed-length request and add its wait and the engine's usage to ``work``."""
    started = time.monotonic()
    answered, finished, usage = False, None, None
    unlimited = aiohttp.ClientTimeout(total=None)  # the run's deadline ends it
    try:
        async with session.post(f"{url}/v1/completions", json=body, timeout=unlimited) as response:
            response.raise_for_status()
            async for chunk in chunks(response):
                if chunk.get("choices"):
                    if not answered:
                        answered = True
                        work.waits_s.append(time.monotonic() - started)
                    finished = chunk["choices"][0].get("finish_reason") or finished
                usage = chunk.get("usage") or usage
    except asyncio.CancelledError:
        if not answered:
            work.unserved += 1
            work.waits_s.append(time.monotonic() - started)
        raise
    if finished not in ("length", "stop") or usage is None:
        raise ValueError("engine returned no finished completion with usage")
    prompt, output = (token_count(usage, f"{kind}_tokens") for kind in ("prompt", "completion"))
    if output != AGENT_TOKENS:
        raise ValueError(f"engine returned {output} of {AGENT_TOKENS} requested tokens")
    work.requests += 1
    work.prompt_tokens += prompt
    work.output_tokens += output
    if details := usage.get("prompt_tokens_details"):
        work.cached_tokens = (work.cached_tokens or 0) + token_count(details, "cached_tokens")


async def agent(
    session: aiohttp.ClientSession,
    engine: Engine,
    seed: int,
    stop: float,
    fresh: bool,
    work: AgentWork,
    round_seed: int = 0,
) -> bool:
    """Accumulate completed, fixed-length requests. A failed request ends the session."""
    rng = random.Random(f"{round_seed}:{seed}" if round_seed else seed)
    scale = prompt_scale(engine)

    def size(low: int, high: int) -> int:
        least = max(1, round(low * scale))
        return rng.randrange(least, max(least + 1, round(high * scale)))

    def tokens(n: int) -> list[int]:
        return [rng.choice(engine.token_ids) for _ in range(n)]

    context = tokens(size(6000, 14000))
    while time.monotonic() < stop:
        body = {
            "model": engine.model,
            "prompt": context,
            "max_tokens": AGENT_TOKENS,
            "ignore_eos": True,
            "priority": 2,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            async with asyncio.timeout(stop - time.monotonic()):
                await agent_turn(session, engine.url, body, work)
        except (aiohttp.ClientError, TimeoutError, ValueError) as error:
            if time.monotonic() >= stop:
                break
            logging.getLogger(__name__).warning("agent %d stopped: %s", seed, error)
            return False
        if fresh:  # E2's discriminating replay computes about 95% of its prompt tokens
            context = tokens(size(6000, LONGEST_PROMPT))
        else:
            context = context + tokens(size(1000, 4000))
            if len(context) > round(LONGEST_PROMPT * scale):
                context = tokens(size(6000, 14000))
        if not await before_deadline(rng.uniform(*AGENT_THINK_S), stop):
            break
    return True


async def turn(
    session: aiohttp.ClientSession, url: str, body: dict, marks: tuple[int, ...] = ()
) -> tuple[list[float | None], str]:
    """Measure the first visible text and the first reported usage at each token mark, in ms."""
    started = time.monotonic()
    times: list[float | None] = [None] * (1 + len(marks))
    reply: list[str] = []
    try:
        async with session.post(
            f"{url}/v1/chat/completions",
            json=body,
            timeout=aiohttp.ClientTimeout(total=TIMEOUT_MS / 1000),
        ) as response:
            if response.status == 200:
                async for chunk in chunks(response):
                    now = (time.monotonic() - started) * 1000
                    match chunk:
                        case {"choices": [{"delta": {"content": str() as text}}, *_]} if text:
                            reply.append(text)
                            if times[0] is None:
                                times[0] = now
                    usage = chunk.get("usage")
                    count = token_count(usage, "completion_tokens") if usage is not None else 0
                    for i, mark in enumerate(marks, 1):
                        if times[i] is None and count >= mark:
                            times[i] = now
    except (TimeoutError, aiohttp.ClientError, ValueError):
        pass
    return times, "".join(reply)


def marks_for(reply: int | None) -> tuple[int, ...]:
    """The token counts a call turn is timed to after its first: none, or a whole reply's 16th and last."""
    return () if reply is None else (FIRST_TOKENS, reply)


def timed(marks: tuple[int, ...], times: list[float | None]) -> str:
    """A call turn's times as its line prints them."""
    if times[0] is None:
        return "failed"
    return ", ".join(
        [f"ttft {times[0]:6.0f} ms"]
        + [
            f"{mark} tokens " + ("failed" if t is None else f"{t:6.0f} ms")
            for mark, t in zip(marks, times[1:], strict=True)
        ]
    )


async def call(
    session: aiohttp.ClientSession,
    engine: Engine,
    seed: int,
    stop: float,
    turns: list[list[float | None]],
    reply: int | None = None,
    hint: float | None = None,
    round_seed: int = 0,
) -> None:
    """Run a call until ``stop``, appending each turn's times in ms (to its first token, and with ``reply`` to its 16th
    and last), None where the turn failed to reach one; with ``hint``, announcing each turn ``hint`` ms before it."""
    rng = random.Random(f"{round_seed}:{seed}" if round_seed else seed)
    hints: set[asyncio.Task] = set()
    marks = marks_for(reply)
    messages = [
        {
            "role": "system",
            "content": f"You are a phone agent ({seed}). Answer in one short sentence.",
        }
    ]
    delay = rng.uniform(*CALL_START_S)
    while await before_deadline(delay, stop):
        if hint is not None:
            if time.monotonic() + hint / 1000 >= stop:
                break
            task = asyncio.create_task(announce(session, engine, list(messages)))
            hints.add(task)
            task.add_done_callback(hints.discard)
            if not await before_deadline(hint / 1000, stop):
                print(f"hint: call {seed} reached the run deadline before dispatch", flush=True)
                break
        messages.append({"role": "user", "content": " ".join(rng.choices(CALL.split(), k=20))})
        body = {
            "model": engine.model,
            "messages": messages,
            "max_tokens": reply or FIRST_TOKENS,
            "truncate_prompt_tokens": engine.max_model_len - (reply or FIRST_TOKENS),
            "truncation_side": "left",
            "priority": 0,
            "stream": True,
        }
        if reply is not None:
            body |= {
                "ignore_eos": True,
                "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            }
        started = time.time()  # UTC for the record; turn() times latency on the monotonic clock
        times, text = await turn(session, engine.url, body, marks)
        turns.append(times)
        at = f"{time.strftime('%H:%M:%S', time.gmtime(started))}.{int(started % 1 * 1000):03d}"
        print(f"{at} call {seed} {timed(marks, times)}", flush=True)
        messages.append({"role": "assistant", "content": text})
        delay = rng.uniform(*CALL_GAP_S)
    await asyncio.gather(*hints)


async def announce(session: aiohttp.ClientSession, engine: Engine, messages: list[dict]) -> None:
    """A turn's hint: the conversation so far, one token, at priority 0; a failure only loses the hint."""
    body = {
        "model": engine.model,
        "messages": messages,
        "max_tokens": 1,
        "truncate_prompt_tokens": engine.max_model_len - 1,
        "truncation_side": "left",
        "priority": 0,
        "vllm_xargs": {"flatshare": "turn-hint"},
    }
    try:
        async with session.post(f"{engine.url}/v1/chat/completions", json=body) as response:
            await response.read()
    except (aiohttp.ClientError, TimeoutError):
        pass


def ms(value: float) -> str:
    return ("≥" if value >= TIMEOUT_MS else "") + f"{value:.0f}"


def spread(samples: list[float]) -> str:
    """Sorted samples' p50, p90, p95 and max in ms, the percentiles flatshare-stats' inclusive ones, as E2's report
    computes them."""
    q = stats.quantiles(samples, 20)
    return f"p50 {ms(statistics.median(samples))} p90 {ms(q[17])} p95 {ms(q[18])} max {ms(samples[-1])} ms"


def summary(ttfts: list[float | None], agents_ran: list[bool]) -> str:
    """The calls' first-token tail, a failed turn counted at TIMEOUT_MS (≥ marks a percentile one sets), and how
    many turns failed and agents stopped early. The percentiles are inclusive, as E2's report computes them."""
    samples = sorted(TIMEOUT_MS if ttft is None else ttft for ttft in ttfts)
    failed = sum(ttft is None for ttft in ttfts)
    stopped = sum(not ran for ran in agents_ran)
    agents = f"agents: {stopped} of {len(agents_ran)} stopped early"
    if len(samples) < 2:
        return f"calls: {len(samples)} turns, {failed} failed; {agents}"
    return (
        f"calls: {len(samples)} turns, {failed} failed (counted at {TIMEOUT_MS:,.0f} ms), TTFT {spread(samples)};"
        f" {agents}"
    )


def replies(marks: tuple[int, ...], turns: list[list[float | None]]) -> str:
    """The calls' times to each mark of their whole replies, a turn that failed to reach one counted at TIMEOUT_MS."""
    if len(turns) < 2:
        return f"replies: {len(turns)} turns"
    parts = [
        f"{mark} tokens {spread(sorted(TIMEOUT_MS if t[i] is None else t[i] for t in turns))}"
        for i, mark in enumerate(marks, 1)
    ]
    return f"replies: {len(turns)} turns, " + ", ".join(parts)


async def main(
    address: str,
    seconds: float,
    agents: int | None,
    fresh: bool,
    reply: int | None = None,
    hint: float | None = None,
    seed: int = 0,
) -> None:
    turns: list[list[float | None]] = []
    work = AgentWork()
    session, url = connect(address)
    async with session:
        engine = await read_engine(session, url)
        if (reply or FIRST_TOKENS) >= engine.max_model_len:
            raise ValueError("the reply leaves no room for the voice prompt")
        count = agents_for_pool(engine) if agents is None else agents
        scale = prompt_scale(engine)
        prompts = f"{round(6000 * scale):,}-{round(LONGEST_PROMPT * scale):,}"
        print(
            f"tail: {count} agents with {'fresh' if fresh else 'growing'} prompts of {prompts} tokens beside 2 calls"
            f" with {reply or FIRST_TOKENS}-token replies, for {seconds:.0f} s; {engine.model}, a context of"
            f" {engine.max_model_len:,} tokens, a pool of {engine.pool_tokens:,}"
            + ("" if hint is None else f"; each turn announced {hint:.0f} ms ahead")
            + (f"; seed {seed}" if seed else ""),
            flush=True,
        )
        stop = time.monotonic() + seconds
        agents_ran = await asyncio.gather(
            *(agent(session, engine, 100 + i, stop, fresh, work, seed) for i in range(count)),
            *(call(session, engine, i, stop, turns, reply, hint, seed) for i in (1, 2)),
        )
    marks = marks_for(reply)
    if marks:
        missed = sum(times[-1] is None for times in turns)
        print(f"reply outcomes: {missed} of {len(turns)} turns missed {reply} tokens")
        print(replies(marks, turns))
    print(work.report(seconds))
    print(work.waited())
    print(summary([times[0] for times in turns], list(agents_ran[:count])))


def agent_count(value: str) -> int | None:
    if value == "pool":
        return None
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("AGENTS is a count of at least 1, or pool")
    return count


def reply_tokens(value: str) -> int:
    length = int(value)
    if length <= FIRST_TOKENS:
        raise argparse.ArgumentTypeError(f"a whole reply is longer than {FIRST_TOKENS} tokens")
    return length


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "engine", help="the engine's address: unix: and its socket, or http://host:port"
    )
    parser.add_argument("seconds", type=float)
    parser.add_argument(
        "agents", nargs="?", default="pool", type=agent_count, help="a count, or pool (the default)"
    )
    parser.add_argument("mode", nargs="?", default="grow", choices=("fresh", "grow"))
    parser.add_argument("--seed", type=int, default=0, help="match workload streams across runs")
    parser.add_argument("--reply", type=reply_tokens, metavar="TOKENS", help="whole call replies")
    parser.add_argument(
        "--hint", type=float, metavar="MS", help="announce each call turn MS ms ahead"
    )
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("seconds must be a finite, positive duration")
    if args.hint is not None and (not math.isfinite(args.hint) or args.hint < 0):
        parser.error("--hint must be a finite, nonnegative delay")
    asyncio.run(
        main(
            args.engine,
            args.seconds,
            args.agents,
            args.mode == "fresh",
            args.reply,
            args.hint,
            args.seed,
        )
    )
