"""Pressure workloads, stream timing and compatibility with the published probe records."""

import asyncio
import importlib.util
import re
import shutil
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")

ROOT = Path(__file__).resolve().parents[3]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe():
    from flatshare_vllm.probes import pressure

    return pressure


@pytest.fixture(scope="module")
def check():
    return load(
        "flatshare_probe_check", ROOT / "benchmarks/results/2026-10-23-make-room-probes/check.py"
    )


# The result line in full, as the PR bodies' renderer reads it: case, TTFT, 16 tokens, the voice turn's prompt, the
# priority-2 requests and their prompt, the free blocks and the pool, the state after the turn.
LINE = re.compile(
    r"^(kv|prefill): priority-0 TTFT (\d+) ms, 16 tokens (\d+) ms, for (\d+) prompt tokens, sent with (\d+) "
    r"priority-2 requests of (\d+) tokens running and (\d+) of (\d+) blocks free; after it, (\d+) running and "
    r"(\d+) waiting$"
)


def test_the_frozen_box_keeps_its_sizes(probe):
    # 2,275 blocks of 16 tokens and a 32,768-token context: two of 17,999 tokens leave 24 blocks free; three of 10,000.
    assert probe.background("kv", 2275, 16, 32768) == (2, 17_999)
    assert probe.background("prefill", 2275, 16, 32768) == (3, 10_000)
    assert probe.FIRST_TOKENS == 16 and not hasattr(probe, "FIRST_SENTENCE")


@pytest.mark.parametrize(
    "num_gpu_blocks, max_model_len, kv, prefill",
    [
        # A 3 GiB pool of Qwen3-4B's KV, its context cut to fit.
        (1365, 16384, (2, 10_719), (3, 6_000)),
        # A 4.75 GiB pool.
        (2161, 32768, (2, 17_087), (3, 9_488)),
        # Qwen3-14B's 117,344 tokens on the A100 40GB (the forecast's).
        (7334, 32768, (5, 23_375), (4, 24_160)),
        # The box's pool behind a short context.
        (2275, 8192, (9, 3_999), (8, 3_744)),
    ],
)
def test_another_pool_or_context_sizes_the_requests_from_it(
    probe, num_gpu_blocks, max_model_len, kv, prefill
):
    assert probe.background("kv", num_gpu_blocks, 16, max_model_len) == kv
    assert probe.background("prefill", num_gpu_blocks, 16, max_model_len) == prefill
    count, prompt = kv
    # Each request fits its context with its decode, and once each has its first token, 24 blocks or fewer are free.
    assert prompt + probe.DECODE_TOKENS <= max_model_len
    free = num_gpu_blocks - 1 - count * ((prompt + 1 + 15) // 16)
    assert 0 <= free - (probe.FREE_TOKENS // 16) < count
    count, prompt = prefill
    assert prompt + probe.DECODE_TOKENS <= max_model_len
    # The prefills take about three times 625 blocks of every 2,275, whatever the count.
    share = count * prompt / 16 / (num_gpu_blocks * 3 * 625 / 2275)
    assert 0.99 < share <= 1.0


def test_a_short_context_has_room_for_the_prompt_and_the_decode(probe):
    for case in ("kv", "prefill"):
        count, prompt = probe.background(case, 2275, 16, 4096)
        assert count > 1 and 0 < prompt <= 2048
        assert probe.decode_tokens(4096) == 2048
        assert prompt + probe.decode_tokens(4096) <= 4096


def test_a_context_without_room_for_one_block_is_refused(probe):
    with pytest.raises(ValueError, match="no room"):
        probe.background("kv", 2275, 16, 16)


def run(probe, engine, case: str, reply: int | None = None) -> None:
    async def main():
        async with engine as url:
            await probe.main(url, case, reply)

    asyncio.run(main())


@pytest.mark.parametrize("case", ["kv", "prefill"])
def test_the_result_line_still_parses(probe, check, capsys, case):
    from fake_engine import FakeEngine

    engine = FakeEngine()
    run(probe, engine, case)
    line, *details = capsys.readouterr().out.splitlines()
    assert details == (
        ["probe: background streams with a first token: 0/3 at dispatch, 0/3 at reply end"]
        if case == "prefill"
        else []
    )
    match = LINE.match(line)
    assert match, line
    background = {"kv": ("2", "17999"), "prefill": ("3", "10000")}[case]
    assert match.group(1) == case and (match.group(5), match.group(6)) == background
    assert match.group(8) == "2274"
    if case == "kv":
        assert int(match.group(7)) <= (probe.FREE_TOKENS // 16)
    # check.py's pattern, which reads the committed outputs, reads it too.
    assert check.RUN.match(line), line
    # The model's name came from the engine, and every request carried it.
    assert {body["model"] for body in engine.bodies} == {engine.model}
    voice = engine.bodies[-1]
    assert voice["priority"] == 0 and voice["max_tokens"] == 32 and "ignore_eos" not in voice


def test_a_whole_reply_is_timed_at_its_last_token(probe, capsys):
    from fake_engine import FakeEngine

    engine = FakeEngine()
    run(probe, engine, "prefill", reply=40)
    line = capsys.readouterr().out.splitlines()[0]
    match = re.match(
        r"^prefill: priority-0 TTFT (\d+) ms, 16 tokens (\d+) ms, 40 tokens (\d+) ms, for \d+ ",
        line,
    )
    assert match, line
    ttft, t16, t40 = (int(group) for group in match.groups())
    assert ttft <= t16 <= t40
    voice = engine.bodies[-1]
    assert voice["max_tokens"] == 40 and voice["ignore_eos"] is True


def test_a_short_fixed_length_reply_invalidates_the_pressure_trial(probe):
    from fake_engine import FakeEngine

    class ShortReply(FakeEngine):
        async def stream(self, request, request_id, body, chat, prompt, tokens):
            return await super().stream(
                request, request_id, body, chat, prompt, 7 if chat else tokens
            )

    with pytest.raises(ExceptionGroup) as errors:
        run(probe, ShortReply(), "prefill", reply=40)
    assert errors.value.subgroup(
        lambda err: isinstance(err, RuntimeError) and "40 completion tokens" in str(err)
    )


def test_the_probe_reaches_an_engine_on_its_unix_socket(probe, capsys):
    from fake_engine import FakeEngine

    # A short path: a socket's must fit sun_path, which pytest's tmp_path may not.
    directory = tempfile.mkdtemp(prefix="flatshare-probe-")
    engine = FakeEngine(socket=f"{directory}/engine.sock")
    try:
        run(probe, engine, "kv")
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    [line] = capsys.readouterr().out.splitlines()
    assert LINE.match(line), line
    assert engine.bodies and {body["model"] for body in engine.bodies} == {engine.model}
    # By default it takes the GPU node's engine socket.
    runtime = probe.os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{probe.os.getuid()}"
    assert f"unix:{runtime}/flatshare/engine.sock" == probe.ENGINE


def test_a_large_pool_fills_with_more_requests(probe, capsys):
    from fake_engine import FakeEngine

    engine = FakeEngine(num_gpu_blocks=7334)
    run(probe, engine, "kv")
    [line] = capsys.readouterr().out.splitlines()
    match = LINE.match(line)
    assert match, line
    assert (match.group(5), match.group(6), match.group(8)) == ("5", "23375", "7333")
    assert int(match.group(7)) <= (probe.FREE_TOKENS // 16)
    assert sum(body["priority"] == 2 for body in engine.bodies) == 5


def test_another_block_size_and_tokenizer_exercise_the_same_kv_pressure(probe, capsys):
    from fake_engine import FakeEngine

    engine = FakeEngine(model="small-vocabulary", block_size=64, num_gpu_blocks=570)
    run(probe, engine, "kv")
    match = LINE.match(capsys.readouterr().out)
    assert match and int(match.group(7)) * engine.block_size <= probe.FREE_TOKENS
    for body in engine.bodies:
        if "prompt" in body:
            assert set(body["prompt"]) == {7, 13, 19}


@pytest.mark.parametrize("metrics", ["", 'g{engine="0"} 1\ng{engine="1"} 2'])
def test_pressure_requires_one_engine_sample(probe, metrics):
    with pytest.raises(ValueError, match="expected one sample"):
        probe.sample(metrics, "g")


@pytest.mark.parametrize("case", ["prefill", "kv"])
def test_pressure_uses_the_streams_alongside_the_metrics(probe, monkeypatch, case):
    async def go():
        # Both streams have produced a token, but the first scrape still predates admission.
        observations = iter([{"running": 0, "free": 100}, {"running": 2, "free": 24}])

        async def state(*_):
            return next(observations)

        monkeypatch.setattr(probe, "engine_state", state)
        engine = probe.Engine("http://engine", "model", 8192, 585, 16, range(100))
        first = [asyncio.Event(), asyncio.Event()]
        for event in first:
            event.set()
        streams = [asyncio.get_running_loop().create_future() for _ in first]
        if case == "prefill":
            with pytest.raises(RuntimeError, match="began decoding"):
                await probe.wait_for_pressure(None, engine, case, streams, first)
        else:
            assert (await probe.wait_for_pressure(None, engine, case, streams, first))["free"] == 24

    asyncio.run(go())
