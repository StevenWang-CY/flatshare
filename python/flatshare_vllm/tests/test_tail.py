"""Workload, timing and accounting for the mixed-load scheduler probe."""

import asyncio
import json
import random
import re
import shutil
import sys
import tempfile
import time

import pytest

aiohttp = pytest.importorskip("aiohttp")
web = pytest.importorskip("aiohttp.web")


@pytest.fixture(scope="module")
def tail():
    from flatshare_vllm.probes import tail

    return tail


@pytest.fixture
def box(tail):
    """The frozen box's engine: Qwen3-4B's 32,768-token context and a pool of 2,275 blocks of 16 tokens."""
    return tail.Engine(
        "http://engine", "Qwen/Qwen3-4B-Instruct-2507-FP8", 32768, 2275, 16, range(1000, 100_000)
    )


class Response:
    """An aiohttp response as tail.py reads it: a status, and a stream of server-sent lines."""

    def __init__(
        self,
        status: int,
        lines: list[bytes] | None = None,
        error: Exception | None = None,
    ):
        self.status, self.lines, self.error = status, lines or [], error

    async def __aenter__(self):
        if self.error is not None:
            raise self.error
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def read(self) -> bytes:
        return b""

    def raise_for_status(self):
        if self.status >= 400:
            raise aiohttp.ClientError(f"HTTP {self.status}")

    @property
    def content(self):
        async def lines():
            for line in self.lines:
                yield line

        return lines()


class Session:
    def __init__(self, *responses: Response):
        self.responses = list(responses)
        self.bodies: list[dict] = []

    def post(self, url, json=None, timeout=None):
        self.bodies.append(json)
        return self.responses.pop(0)


def streamed(*deltas: str) -> list[bytes]:
    chunks = [{"choices": [{"delta": {"content": delta}}]} for delta in deltas]
    return [f"data: {json.dumps(chunk)}\n".encode() for chunk in chunks] + [b"data: [DONE]\n"]


def streamed_with_usage(tokens: int, done: bool = True) -> list[bytes]:
    """A chat stream as vLLM sends it with continuous usage: the role, one chunk a token, the finish and the usage."""
    chunks = [
        {
            "choices": [{"delta": {"role": "assistant", "content": ""}}],
            "usage": {"completion_tokens": 0},
        }
    ]
    chunks += [
        {"choices": [{"delta": {"content": f" t{k}"}}], "usage": {"completion_tokens": k}}
        for k in range(1, tokens + 1)
    ]
    if done:
        chunks += [
            {
                "choices": [{"delta": {}, "finish_reason": "length"}],
                "usage": {"completion_tokens": tokens},
            },
            {"choices": [], "usage": {"completion_tokens": tokens}},
        ]
    lines = [f"data: {json.dumps(chunk)}\n".encode() for chunk in chunks]
    return lines + ([b"data: [DONE]\n"] if done else [])


def test_a_call_turn_fails_on_an_error_status_an_exception_or_the_timeout(tail):
    body = {"messages": [{"role": "user", "content": "hello"}]}

    def turn(response):
        return asyncio.run(tail.turn(Session(response), "http://engine", body))

    times, reply = turn(Response(200, streamed("Sure", ", done.")))
    assert times[0] is not None and reply == "Sure, done."
    assert turn(Response(500)) == ([None], "")
    assert turn(Response(200, error=aiohttp.ClientConnectionError())) == ([None], "")
    assert turn(Response(200, error=TimeoutError())) == ([None], "")
    assert turn(Response(200, [b"data: [DONE]\n"])) == ([None], "")  # no token at all


def test_the_calls_reach_an_engine_on_its_unix_socket(tail):
    seen = []

    async def chat(request):
        seen.append(request.path)
        response = web.StreamResponse()
        await response.prepare(request)
        for line in streamed("Sure", ", done."):
            await response.write(line)
        return response

    async def main():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat)
        runner = web.AppRunner(app)
        await runner.setup()
        # A short path: a socket's must fit sun_path, which pytest's tmp_path may not.
        directory = tempfile.mkdtemp(prefix="flatshare-tail-")
        path = f"{directory}/engine.sock"
        await web.UnixSite(runner, path).start()
        try:
            session, url = tail.connect(f"unix:{path}")
            async with session:
                return await tail.turn(
                    session, url, {"messages": [{"role": "user", "content": "hi"}]}
                )
        finally:
            await runner.cleanup()
            shutil.rmtree(directory, ignore_errors=True)

    times, reply = asyncio.run(main())
    assert times[0] is not None and reply == "Sure, done."
    assert seen == ["/v1/chat/completions"]


def test_an_agent_stops_at_its_first_failed_request(tail, box):
    for response in (Response(503), Response(200, error=aiohttp.ClientConnectionError())):
        session = Session(response)
        ran = asyncio.run(
            tail.agent(session, box, 100, stop=float("inf"), fresh=True, work=tail.AgentWork())
        )
        assert ran is False and not session.responses


def completion(prompt, output, **details) -> list[bytes]:
    """An agent's stream as vLLM sends it: its text, its finish, then its usage."""
    usage = {"prompt_tokens": prompt, "completion_tokens": output, **details}
    chunks = [
        {"choices": [{"text": " t", "finish_reason": None}]},
        {"choices": [{"text": "", "finish_reason": "length"}]},
        {"choices": [], "usage": usage},
    ]
    return [f"data: {json.dumps(chunk)}\n".encode() for chunk in chunks] + [b"data: [DONE]\n"]


@pytest.mark.parametrize(
    "incomplete",
    [
        completion(91, 7),
        completion(91, True),
        [b"data: [DONE]\n"],
        [b'data: {"error": "failed"}\n'],
    ],
)
def test_agent_work_counts_engine_usage_for_completed_requests(tail, box, monkeypatch, incomplete):
    monkeypatch.setattr(tail, "AGENT_THINK_S", (0, 0))
    work = tail.AgentWork()
    session = Session(Response(200, completion(79, 48)), Response(200, incomplete))
    assert not asyncio.run(tail.agent(session, box, 100, float("inf"), False, work))
    assert (work.requests, work.prompt_tokens, work.output_tokens) == (1, 79, 48)
    assert work.cached_tokens is None and not work.unserved


def test_agent_waits_include_the_one_the_run_ends(tail, box, monkeypatch):
    """The engine reports 60 of 80 tokens cached on the first request. The second is still waiting at the deadline."""
    monkeypatch.setattr(tail, "AGENT_THINK_S", (0, 0))

    class Waiting(Response):
        async def __aenter__(self):
            await asyncio.sleep(60)

    work = tail.AgentWork()
    details = {"prompt_tokens_details": {"cached_tokens": 60}}
    session = Session(Response(200, completion(80, 48, **details)), Waiting(200))
    assert asyncio.run(tail.agent(session, box, 100, time.monotonic() + 0.2, False, work))
    assert (work.requests, work.unserved, len(work.waits_s)) == (1, 1, 2)
    assert work.waits_s[0] < 0.1 < work.waits_s[1]
    assert re.fullmatch(
        r"agents' first tokens: mean 0\.1 p50 0\.1 p90 0\.[12] max 0\.2 s, 1 still waiting at the end;"
        r" 25\.0% of the prompt computed",
        work.waited(),
    )


def test_a_hint_cannot_schedule_a_turn_past_the_end_of_the_run(tail, box, monkeypatch):
    monkeypatch.setattr(tail, "CALL_START_S", (0, 0))
    session = Session()
    asyncio.run(tail.call(session, box, 1, time.monotonic() + 1, [], hint=60_000))
    assert not session.bodies


def test_the_summary_counts_failed_turns_at_the_timeout_and_stopped_agents(tail):
    ttfts = [100.0 + i for i in range(18)] + [None, None]
    assert tail.summary(ttfts, [True] * 11 + [False]) == (
        "calls: 20 turns, 2 failed (counted at 30,000 ms), TTFT p50 110 p90 3105 p95 ≥30000 max ≥30000 ms; "
        "agents: 1 of 12 stopped early"
    )
    assert tail.summary([100.0 + i for i in range(20)], [True]) == (
        "calls: 20 turns, 0 failed (counted at 30,000 ms), TTFT p50 110 p90 117 p95 118 max 119 ms; "
        "agents: 0 of 1 stopped early"
    )


def prompts(tail, monkeypatch, engine, seed: int, fresh: bool, requests: int) -> list[int]:
    """The prompt lengths an agent sends, its first ``requests`` requests answered and the next one failed."""
    monkeypatch.setattr(tail, "AGENT_THINK_S", (0, 0))
    session = Session(*[Response(200, completion(91, 48))] * requests, Response(503))
    assert not asyncio.run(tail.agent(session, engine, seed, float("inf"), fresh, tail.AgentWork()))
    assert {body["model"] for body in session.bodies} == {engine.model}
    return [len(body["prompt"]) for body in session.bodies[:requests]]


def box_prompts(seed: int, fresh: bool, requests: int, scale: float = 1.0) -> list[int]:
    """The prompt lengths of tail.py's agent before the engine sized it, drawn as it drew them, each bound of its laws
    times ``scale``."""
    rng = random.Random(seed)

    def tokens(n: int) -> list[int]:
        return [rng.randrange(1000, 100_000) for _ in range(n)]

    def size(low: int, high: int) -> int:
        return rng.randrange(round(low * scale), round(high * scale))

    context, lengths = tokens(size(6000, 14000)), []
    for _ in range(requests):
        lengths.append(len(context))
        if fresh:
            context = tokens(size(6000, 30_000))
        else:
            context = context + tokens(size(1000, 4000))
            if len(context) > round(30_000 * scale):
                context = tokens(size(6000, 14000))
        rng.uniform(0, 3)
    return lengths


@pytest.mark.parametrize("fresh", [True, False])
def test_the_frozen_box_keeps_its_agents_and_their_prompts(tail, box, monkeypatch, fresh):
    assert (tail.agents_for_pool(box), tail.prompt_scale(box)) == (12, 1.0)
    for seed in (100, 111):
        assert prompts(tail, monkeypatch, box, seed, fresh, 30) == box_prompts(seed, fresh, 30)


@pytest.mark.parametrize("fresh", [True, False])
def test_a_short_context_shrinks_the_prompts_and_adds_agents(tail, monkeypatch, fresh):
    # A 3 GiB pool of Qwen3-4B's KV (1,365 blocks), its context cut to 16,384 tokens to fit it.
    engine = tail.Engine("http://engine", "m", 16384, 1365, 16, range(1000, 100_000))
    assert tail.prompt_scale(engine) == pytest.approx(16336 / 30000)
    assert (
        tail.agents_for_pool(engine) == 13
    )  # 12 x 0.6 of the box's pool, over the prompts' scale of 0.54
    lengths = prompts(tail, monkeypatch, engine, 100, fresh, 200)
    assert max(lengths) <= 16384 - tail.AGENT_TOKENS and min(lengths) >= 3267
    assert lengths == box_prompts(100, fresh, 200, 16336 / 30000)


def test_a_larger_pool_adds_agents(tail):
    # Qwen3-14B's pool on the A100 40GB (117,344 tokens, the forecast's), at a 32,768-token context.
    assert (
        tail.agents_for_pool(
            tail.Engine("http://engine", "m", 32768, 7334, 16, range(1000, 100_000))
        )
        == 39
    )


def test_a_whole_reply_is_timed_to_its_16th_and_last_token(tail):
    def turn(lines, marks):
        return asyncio.run(tail.turn(Session(Response(200, lines)), "http://engine", {}, marks))

    times, reply = turn(streamed_with_usage(40), (16, 40))
    assert None not in times and times == sorted(times)
    assert reply == "".join(f" t{k}" for k in range(1, 41))
    # A reply cut after 20 tokens reached its 16th but not its 40th.
    times, _ = turn(streamed_with_usage(20, done=False), (16, 40))
    assert times[0] is not None and times[1] is not None and times[2] is None
    # Text can arrive without usage. A chunk can represent any number of tokens.
    times, _ = turn(streamed(*[f" w{k}" for k in range(20)]), (16,))
    assert times[0] is not None and times[1] is None
    # Retain an observed mark when the next event is truncated or reports an engine error.
    for bad in (b'data:{"choices":', b'data: {"error":"aborted"}'):
        times, _ = turn([*streamed_with_usage(18, done=False), bad], (16, 40))
        assert times[0] is not None and times[1] is not None and times[2] is None


def test_the_lines_of_a_run_with_whole_replies(tail):
    assert tail.timed((), [123.4]) == "ttft    123 ms"
    assert tail.timed((), [None]) == "failed"
    assert tail.timed((16, 40), [100.0, 400.0, 900.0]) == (
        "ttft    100 ms, 16 tokens    400 ms, 40 tokens    900 ms"
    )
    assert (
        tail.timed((16, 40), [100.0, 400.0, None])
        == "ttft    100 ms, 16 tokens    400 ms, 40 tokens failed"
    )
    turns = [[100.0, 300.0 + i, 900.0 + i] for i in range(19)] + [[100.0, 320.0, None]]
    assert tail.replies((16, 40), turns) == (
        "replies: 20 turns, 16 tokens p50 310 p90 317 p95 318 max 320 ms, "
        "40 tokens p50 910 p90 917 p95 2372 max ≥30000 ms"
    )
    assert tail.replies((16, 40), turns[:1]) == "replies: 1 turns"
    assert tail.AgentWork(48, 660_000, 2_304).report(240) == (
        "agents: 48 requests in 240 s, 0.20 a second, with 2,750 prompt and 10 output tokens a second"
    )


def run(tail, monkeypatch, engine, *args) -> None:
    """tail.main against a stand-in engine, with the agents' thought and the calls' gaps shortened."""
    monkeypatch.setattr(tail, "AGENT_THINK_S", (0, 0.01))
    monkeypatch.setattr(tail, "CALL_START_S", (0, 0.05))
    monkeypatch.setattr(tail, "CALL_GAP_S", (0.05, 0.1))

    async def main():
        async with engine as url:
            await tail.main(url, *args)

    asyncio.run(main())


# What the PR bodies' renderer reads of a run: the turn lines, and the summary as the last line.
TURN = re.compile(r" call \d (?:ttft +(\d+) ms|failed)$")
SUMMARY = re.compile(r"^calls: (\d+) turns, (\d+) failed .*; agents: (\d+) of (\d+) stopped early$")


def test_a_run_prints_what_the_renderer_reads(tail, monkeypatch, capsys):
    from fake_engine import FakeEngine

    engine = FakeEngine()
    run(tail, monkeypatch, engine, 1.0, None, True)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "tail: 12 agents with fresh prompts of 6,000-30,000 tokens beside 2 calls with 16-token replies, for 1 s;"
        " Qwen/Qwen3-4B-Instruct-2507-FP8, a context of 32,768 tokens, a pool of 36,400"
    )
    turns = [match for line in lines if (match := TURN.search(line))]
    [summary] = [match for line in lines if (match := SUMMARY.match(line))]
    assert lines[-1] == summary.string and re.search(r"TTFT p50 \d+ p90 \d+ p95 \d+", lines[-1])
    assert int(summary[1]) == len(turns) >= 4 and summary.groups()[1:] == ("0", "0", "12")
    assert re.match(
        r"^agents: \d+ requests in 1 s, [\d.]+ a second, with [\d,]+ prompt and [\d,]+ output",
        lines[-3],
    )
    assert re.match(
        r"^agents' first tokens: mean [\d.]+ p50 .* still waiting at the end$", lines[-2]
    )
    calls = [body for body in engine.bodies if "messages" in body]
    assert {body["max_tokens"] for body in calls} == {16} and not any(
        "ignore_eos" in body for body in calls
    )


def test_whole_replies_on_a_short_context(tail, monkeypatch, capsys):
    from fake_engine import FakeEngine

    engine = FakeEngine(num_gpu_blocks=1365, max_model_len=16384)
    run(tail, monkeypatch, engine, 1.0, None, False, 40)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(
        "tail: 13 agents with growing prompts of 3,267-16,336 tokens beside 2 calls with 40-token replies"
    )
    turns = [line for line in lines if " call " in line]
    assert turns and all(
        re.search(r"ttft +\d+ ms, 16 tokens +\d+ ms, 40 tokens +\d+ ms$", line) for line in turns
    )
    assert re.match(r"^replies: \d+ turns, 16 tokens p50 \d+ .* 40 tokens p50 \d+ ", lines[-4])
    assert lines[-5] == f"reply outcomes: 0 of {len(turns)} turns missed 40 tokens"
    assert lines[-1].endswith("; agents: 0 of 13 stopped early") and engine.rejected == 0
    calls = [body for body in engine.bodies if "messages" in body]
    assert all(
        body["truncate_prompt_tokens"] == 16344 and body["truncation_side"] == "left"
        for body in calls
    )
    assert all(body["max_tokens"] == 40 and body["ignore_eos"] for body in calls)


def test_a_hinted_run_announces_each_call_turn_with_the_conversation_so_far(
    tail, monkeypatch, capsys
):
    """Each dispatched turn has a hint. A caller can reach the deadline between its hint and its last turn."""
    from fake_engine import FakeEngine

    engine = FakeEngine()
    run(tail, monkeypatch, engine, 1.0, 1, False, None, 20)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("; each turn announced 20 ms ahead")
    calls = [body for body in engine.bodies if "messages" in body]
    hints = [body for body in calls if body.get("vllm_xargs") == {"flatshare": "turn-hint"}]
    turns = [body for body in calls if body not in hints]
    assert len(turns) >= 4
    assert all(
        (body["max_tokens"], body["priority"], "stream" in body) == (1, 0, False) for body in hints
    )
    for caller in (1, 2):
        system = f"You are a phone agent ({caller}). Answer in one short sentence."
        announced = [h["messages"] for h in hints if h["messages"][0]["content"] == system]
        sent = [t["messages"] for t in turns if t["messages"][0]["content"] == system]
        missed = lines.count(f"hint: call {caller} reached the run deadline before dispatch")
        assert len(announced) == len(sent) + missed and missed <= 1
        assert announced[: len(sent)] == [messages[:-1] for messages in sent]
        assert all(messages[-1]["role"] == "user" for messages in sent)


def test_a_delayed_wakeup_records_the_hint_and_drops_the_late_turn(tail, box, monkeypatch, capsys):
    async def before_deadline(delay, stop):
        await asyncio.sleep(0)
        return delay == 0

    monkeypatch.setattr(tail, "CALL_START_S", (0, 0))
    monkeypatch.setattr(tail, "before_deadline", before_deadline)
    session = Session(Response(200))
    turns = []
    asyncio.run(tail.call(session, box, 2, float("inf"), turns, hint=20))
    [hint] = session.bodies
    assert hint["vllm_xargs"] == {"flatshare": "turn-hint"} and not turns
    assert (
        capsys.readouterr().out.strip() == "hint: call 2 reached the run deadline before dispatch"
    )


@pytest.mark.parametrize("options", [["0"], ["inf"], ["nan"], ["1", "--hint", "-1"]])
def test_cli_requires_a_finite_run(tail, monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["flatshare-vllm-tail", "unix:/unused.sock", *options])
    with pytest.raises(SystemExit) as error:
        tail.cli()
    assert error.value.code == 2
    assert "must be a finite" in capsys.readouterr().err


def test_round_seed_replays_the_same_work_without_changing_default(tail, box):
    def first(seed):
        session = Session(Response(503))
        assert not asyncio.run(
            tail.agent(session, box, 101, float("inf"), True, tail.AgentWork(), round_seed=seed)
        )
        return session.bodies[0]["prompt"]

    assert first(7) == first(7)
    assert first(7) != first(8) and first(7) != first(0)


def test_oversized_voice_reply_stops_before_dispatch(tail, monkeypatch):
    from fake_engine import FakeEngine

    engine = FakeEngine(max_model_len=4096)
    with pytest.raises(ValueError, match="no room"):
        run(tail, monkeypatch, engine, 1.0, 1, False, 4096)
    assert not engine.bodies
