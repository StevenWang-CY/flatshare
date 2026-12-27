"""The failure drills' client: how a stream's end is classified, the probe, the CPU tier's fill, and the reports, which
are those of the committed drills."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from hosts import REPO

from flatshare_bench.cli import main
from flatshare_bench.drills.cpu_tier import fill_cpu_tier
from flatshare_bench.drills.report import report, start_phases
from flatshare_bench.drills.streams import (
    BROKEN,
    DONE,
    ERROR_EVENT,
    HTTP_ERROR,
    DrillConfig,
    Plane,
    StreamRecord,
    probe,
    read_stream,
    run_streams,
)
from flatshare_bench.protocol import SloClass

DRILLS = REPO / "benchmarks" / "results" / "2026-10-25-drills"
CHUNK = b'data: {"choices": [{"delta": {"content": "1\\n"}}]}\n\n'
END = b"data: [DONE]\n\n"


class Body(httpx.AsyncByteStream):
    """A streamed body of ``chunks``, ``gap`` seconds apart, which then ends, or breaks off as its connection does."""

    def __init__(self, *chunks: bytes, broken: bool = False, gap: float = 0.0) -> None:
        self.chunks, self.broken, self.gap = chunks, broken, gap

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i, chunk in enumerate(self.chunks):
            if i and self.gap:
                await asyncio.sleep(self.gap)
            yield chunk
        if self.broken:
            raise httpx.RemoteProtocolError("peer closed connection")


def client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://gateway")


def plane(slo_class: str, handler, **headers: str) -> Plane:
    return Plane(SloClass(slo_class), client(handler), client(handler), headers)


def streams(request: httpx.Request) -> bool:
    """Whether a request is one of the drill's streams, and not its probe's."""
    return bool(json.loads(request.content).get("stream"))


ANSWERED = httpx.Response(200, json={"choices": []})


def gateway_error(status: int, code: str) -> httpx.Response:
    """The gateway's own error, which its ``code`` names."""
    error = {"message": "down", "type": "server_error", "code": code}
    return httpx.Response(status, json={"error": error})


# The streams


LOST = b'data: {"error": {"message": "the engine went away", "type": "lost", "code": 502}}\n\n'


@pytest.mark.parametrize(
    ("response", "end", "chunks", "error"),
    [
        (httpx.Response(200, stream=Body(CHUNK, CHUNK, END)), DONE, 2, None),
        (
            httpx.Response(200, stream=Body(CHUNK, broken=True)),
            *(BROKEN, 1, "RemoteProtocolError: peer closed connection"),
        ),
        (httpx.Response(200, stream=Body(CHUNK)), BROKEN, 1, "the stream ended without [DONE]"),
        (
            httpx.Response(200, stream=Body(CHUNK, LOST)),
            *(ERROR_EVENT, 1, "lost: the engine went away"),
        ),
        (
            gateway_error(502, "upstream_unavailable"),
            *(HTTP_ERROR, 0, "upstream_unavailable: down"),
        ),
    ],
)
def test_a_stream_is_recorded_by_how_it_ended(
    response: httpx.Response, end: str, chunks: int, error: str | None
) -> None:
    record = StreamRecord(0, "realtime")
    asyncio.run(read_stream(plane("realtime", lambda request: response), {}, record))
    assert (record.end, record.chunks, record.error) == (end, chunks, error)
    assert record.status == response.status_code and record.ended is not None
    if chunks:
        assert record.sent <= record.first_byte <= record.last_chunk <= record.ended
    else:
        assert record.first_byte is None


def test_the_probe_goes_on_until_a_request_succeeds() -> None:
    failures = [
        httpx.ConnectError("refused"),
        gateway_error(502, "upstream_unavailable"),
        gateway_error(503, "upstream_not_ready"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        answer = failures.pop(0) if failures else ANSWERED
        if isinstance(answer, Exception):
            raise answer
        return answer

    config = DrillConfig(probe_interval_s=0.01)
    found = asyncio.run(probe([plane("background", handler)], lambda: True, config))
    assert [a.outcome for a in found] == [
        "ConnectError",
        "http 502 upstream_unavailable",
        "http 503 upstream_not_ready",
        "ok",
    ]
    assert all(a.slo_class == "background" and a.answered >= a.sent for a in found)


def engine_counting(*running: int) -> httpx.AsyncClient:
    """An engine whose /metrics give these running requests, one after another, and then none."""
    left = iter(running)

    def metrics(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/metrics"
        count = f"vllm:num_requests_running {next(left, 0)}.0\nvllm:num_requests_waiting 1.0\n"
        return httpx.Response(200, text=count)

    return client(metrics)


def test_a_drill_records_every_stream_and_the_probe(tmp_path: Path, capsys) -> None:
    bodies: list[dict] = []

    def voice(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, stream=Body(CHUNK, END)) if streams(request) else ANSWERED

    def agents(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k"
        bodies.append(json.loads(request.content))
        broken = httpx.Response(200, stream=Body(CHUNK, broken=True))
        return broken if streams(request) else ANSWERED

    config = DrillConfig(realtime=1, background=2, max_tokens=5, probe_interval_s=0.01)
    planes = [plane("realtime", voice), plane("background", agents, Authorization="Bearer k")]
    event, out = tmp_path / "event", tmp_path / "drill.json"
    event.write_text("1792900000.5\n")
    record = asyncio.run(run_streams(config, planes, engine_counting(), out, event))
    ends = [(s["slo_class"], s["end"]) for s in record["streams"]]
    assert ends == [("realtime", DONE), ("background", BROKEN), ("background", BROKEN)]
    assert record["event"] == 1792900000.5
    probed = {(a["slo_class"], a["outcome"]) for a in record["probe"]["attempts"]}
    assert probed == {("realtime", "ok"), ("background", "ok")}
    assert json.loads(out.read_text()) == record
    assert [body["max_tokens"] for body in bodies if body.get("stream")] == [5, 5, 5]
    # What ops/drills/drill.sh waits for.
    said = capsys.readouterr().out
    assert "streaming" in said and "event 1792900000.500" in said and "streams ended" in said


def test_the_probe_runs_from_the_event_beside_the_streams_until_requests_succeed(
    tmp_path: Path,
) -> None:
    # New connections are refused for 0.3 s from the event, while the open streams go on.
    event = tmp_path / "event"

    def gateway(request: httpx.Request) -> httpx.Response:
        if streams(request):
            return httpx.Response(200, stream=Body(*[CHUNK] * 20, END, gap=0.05))
        if time.time() < float(event.read_text()) + 0.3:
            raise httpx.ConnectError("refused")
        return ANSWERED

    async def write_event() -> None:
        await asyncio.sleep(0.15)
        event.write_text(f"{time.time():.6f}\n")

    async def drill() -> dict:
        writing = asyncio.create_task(write_event())
        intervals = {"probe_interval_s": 0.05, "sample_interval_s": 0.05}
        config = DrillConfig(realtime=1, background=1, deadline_s=10, **intervals)
        planes = [plane(slo_class, gateway) for slo_class in ("realtime", "background")]
        engine, out = engine_counting(6, 6, 6, 4, 2, 0), tmp_path / "drill.json"
        record = await run_streams(config, planes, engine, out, event)
        await writing
        return record

    record = asyncio.run(drill())
    at, attempts = record["event"], record["probe"]["attempts"]
    assert attempts and all(a["sent"] >= at for a in attempts)
    assert all(s["end"] == DONE for s in record["streams"])
    # Once the connections work again it goes on for as long as the streams do.
    ended = max(s["ended"] for s in record["streams"])
    assert attempts[0]["sent"] < ended and ended - attempts[-1]["sent"] < 0.3
    for slo_class in ("realtime", "background"):
        mine = [a for a in attempts if a["slo_class"] == slo_class]
        assert mine[0]["outcome"] == "ConnectError" and mine[-1]["outcome"] == "ok"
        assert all(a["outcome"] == "ok" for a in mine if a["sent"] >= at + 0.35)
    samples = record["engine"]
    assert [s["running"] for s in samples[:6]] == [6, 6, 6, 4, 2, 0]
    assert samples[0]["waiting"] == 1
    assert all(b["at"] > a["at"] for a, b in itertools.pairwise(samples))


# The reports


GRAPHS = "the CUDA graphs are captured"


@pytest.mark.parametrize("text", sorted(DRILLS.glob("*/report.txt")), ids=lambda p: p.parent.name)
def test_a_committed_drills_report_is_what_its_record_gives(text: Path, capsys) -> None:
    drill, written = text.parent, text.read_text()
    if (drill / "drill.json").exists():
        label = f"the {' '.join(drill.name.split('-')[-2:])}"  # the engine kill
        event = (drill / "event").read_text().strip()
        options = [str(drill / "drill.json"), "--event", event, "--label", label]
        assert main(["drill", "report", *options]) == 0
    else:
        journals = re.findall(r"^(\S+):$", written, re.M)
        assert main(["drill", "start", *(str(drill / name) for name in journals)]) == 0
        if drill.name == "w6-start-box":  # written when a start was timed at its first capture
            written = written.replace(f"55.4 s  {GRAPHS}", f"57.4 s  {GRAPHS}", 1)
    assert capsys.readouterr().out == written


def test_a_report_says_what_never_recovered() -> None:
    failed = {"slo_class": "realtime", "sent": 100.1, "answered": 100.2, "outcome": "ConnectError"}
    record = {
        "event": 100.0,
        "streams": [{"slo_class": "realtime", "end": DONE, "ended": 101.0, "error": None}],
        "probe": {"attempts": [failed, failed | {"sent": 100.3, "answered": 100.7}]},
        "engine": [
            {"at": 99.5, "running": 6.0, "waiting": 0.0, "error": None},
            {"at": 100.1, "running": None, "waiting": None, "error": "ConnectError"},
            {"at": 100.6, "running": None, "waiting": None, "error": "ConnectError"},
        ],
    }
    assert report(record, label="the kill").splitlines() == [
        "realtime: 1 streams: 1 done",
        "  ended 1,000 ms after the kill at the median, 1,000 ms at most",
        "probe, realtime: 2 attempts (2 ConnectError); no success before its deadline; the slowest took 0.40 s",
        "engine: 6 running and 0 waiting before the kill; no answer from 0.1 to 0.6 s after it (ConnectError)",
    ]


def test_a_start_is_timed_from_the_journals_last_starting_line() -> None:
    journal = (DRILLS / "start-engine" / "lh-engine-journal.txt").read_text()
    phases = start_phases(journal)
    assert len(phases) == 9 and phases[0][1] == 0.0
    earlier = "1792890000.0 phastform systemd[1]: Starting an earlier start\n"
    assert start_phases(earlier + journal) == phases
    assert start_phases("no journal lines\n") == []


# The CPU tier


class FakeEngine:
    """An engine with a GPU pool of ``pool`` tokens and a CPU tier of ``tier_bytes``, at 2 bytes a token. Each drops
    what was used the longest ago. The tier stores nothing after ``stores`` prompts."""

    def __init__(self, pool: int, tier_bytes: int, stores: float = float("inf")) -> None:
        self.pool, self.tier_bytes, self.stores = pool, tier_bytes, stores
        self.gpu: dict[tuple, int] = {}
        self.cpu: dict[tuple, int] = {}
        self.gpu_hits = self.cpu_hits = self.stored = 0

    @staticmethod
    def _keep(cache: dict[tuple, int], key: tuple, size: int, limit: int) -> None:
        cache.pop(key, None)
        cache[key] = size
        while sum(cache.values()) > limit:
            cache.pop(next(iter(cache)))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/server_info":
            connector = {"kv_connector_extra_config": {"cpu_bytes_to_use": self.tier_bytes}}
            return httpx.Response(200, json={"vllm_config": {"kv_transfer_config": connector}})
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/metrics":
            text = (
                f'vllm:cache_config_info{{block_size="1",num_gpu_blocks="{self.pool}"}} 1\n'
                f"vllm:prefix_cache_hits_total {self.gpu_hits}\n"
                f"vllm:external_prefix_cache_hits_total {self.cpu_hits}\n"
                f"vllm:kv_offload_store_bytes_total {self.stored}\n"
            )
            return httpx.Response(200, text=text)
        prompt = tuple(json.loads(request.content)["prompt"])
        if prompt in self.gpu:
            self.gpu_hits += len(prompt)
        elif prompt in self.cpu:
            self.cpu_hits += len(prompt)
        self._keep(self.gpu, prompt, len(prompt), self.pool)
        self._keep(self.cpu, prompt, len(prompt) * 2, self.tier_bytes)
        if self.stores > 0:
            self.stored += len(prompt) * 2
        self.stores -= 1
        return httpx.Response(200, json={"usage": {"prompt_tokens": len(prompt)}})


def test_a_full_cpu_tier_drops_the_oldest_prompt_and_keeps_the_latest(tmp_path: Path) -> None:
    engine = FakeEngine(pool=20_000, tier_bytes=100_000)
    record = asyncio.run(fill_cpu_tier(client(engine), tmp_path / "tier.json", tokens=1000))
    assert record["passed"] and record["healthy"] and record["stored_bytes"] >= 2 * 100_000
    samples = [(s["tier"], s["cpu_hit_tokens"], s["gpu_hit_tokens"]) for s in record["samples"]]
    assert samples == [
        ("recompute", 0, 0),
        ("recompute", 0, 0),
        ("cpu", 1000, 0),
        ("recompute", 0, 0),
    ]
    assert json.loads((tmp_path / "tier.json").read_text()) == record


@pytest.mark.parametrize(
    ("stores", "fills", "failure"),
    [
        (0, 3, "the CPU tier's store counter did not move in 3 fills"),
        # Its first three fills of 32,768 bytes give a rate that needs 62 for 2,000,000: twice that, and 2.
        (4, 2 * 62 + 2, "the CPU tier stored 98,304 of 2,000,000 bytes in 126 fills"),
    ],
)
def test_the_fills_stop_when_the_cpu_tier_stores_too_little(
    tmp_path: Path, stores: int, fills: int, failure: str
) -> None:
    engine = FakeEngine(pool=20_000, tier_bytes=1_000_000, stores=stores)
    record = asyncio.run(fill_cpu_tier(client(engine), tmp_path / "tier.json", tokens=1000))
    assert (record["passed"], record["fill_requests"]) == (False, fills)
    assert record["failure"] == failure and len(record["samples"]) == 1


@pytest.mark.parametrize("action", [["streams", "--event-file", "event"], ["cpu-tier"]])
def test_a_drill_says_in_a_line_why_it_cannot_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    action: list[str],
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = tmp_path / ".config" / "flatshare" / "e2-host.toml"
    settings.parent.mkdir(parents=True)
    settings.write_text('aiperf_cores = "16-23"\ncores = "0-7"\n')
    assert main(["drill", *action, "--out", str(tmp_path / "record.json")]) == 1
    assert capsys.readouterr().err.startswith(f"flatshare-bench drill: {settings} sets cores;")
