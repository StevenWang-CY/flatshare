"""The client side of a drill (:func:`run_streams`), which runs beside ops/drills/drill.sh.

It opens streaming completions on both planes and says ``streaming`` once each has its first byte. The script then
kills the engine or the gateway, or restarts it, and writes the event's time to a file. From when the client sees it
until the streams have ended and requests succeed again, it also sends a one-token completion on each plane every
second, each over a new connection, as a new caller's would be. Every time is wall-clock, to line up with those of the
other hosts.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import orjson

from flatshare_bench.e2.host import Host, agents_key
from flatshare_bench.protocol import DEFAULT_MODEL, SloClass
from flatshare_bench.transport import async_client
from flatshare_stats import metric_samples

URL = "/v1/chat/completions"
PROMPT = "Count from 1 to 3000, one number per line, with nothing else."
"""It keeps a reply going until ``max_tokens``, whatever the sampling."""
RUNNING, WAITING = "vllm:num_requests_running", "vllm:num_requests_waiting"
LOOK_S = 0.02
"""How often the client looks at what it waits for."""

# How a stream ended:
DONE = "done"  # with data: [DONE]
ERROR_EVENT = "error-event"  # with a data: {"error": ...}
BROKEN = "broken"  # without either: its connection broke, or its body ended
HTTP_ERROR = "http-error"  # it never began: the answer was not 200
TIMEOUT = "timeout"  # it was still open at the deadline


@dataclass(frozen=True)
class DrillConfig:
    realtime: int = 2
    """How many streams the voice plane opens, and ``background`` the agents'."""
    background: int = 4
    max_tokens: int = 2000
    deadline_s: float = 600.0
    """The longest the streams may take, and then the probe."""
    probe_interval_s: float = 1.0
    sample_interval_s: float = 0.5
    """How often the engine's requests are counted."""
    model: str = DEFAULT_MODEL


@dataclass(frozen=True)
class Plane:
    """One way into the gateway, for one class of requests."""

    slo_class: SloClass
    streams: httpx.AsyncClient
    probe: httpx.AsyncClient
    """Opens a connection for each request."""
    headers: Mapping[str, str]


@dataclass
class StreamRecord:
    """One stream as its client saw it."""

    stream: int
    slo_class: str
    sent: float = 0.0
    status: int | None = None
    first_byte: float | None = None
    chunks: int = 0
    last_chunk: float | None = None
    end: str = ""
    ended: float | None = None
    error: str | None = None

    def finish(self, end: str, error: str | None = None) -> None:
        self.end, self.ended, self.error = end, time.time(), error


@dataclass
class Attempt:
    """One request of the probe. Its outcome is ``ok``, ``http STATUS CODE`` or an exception's name."""

    slo_class: str
    sent: float
    answered: float | None = None
    outcome: str = ""


@dataclass
class EngineSample:
    """The engine's running and waiting requests, or why it did not answer."""

    at: float
    running: float | None = None
    waiting: float | None = None
    error: str | None = None


def error_text(body: bytes) -> str:
    """The name and the message of an error. The gateway names its own errors by their ``code``; vLLM's have a name
    in ``type``, and the HTTP status as ``code``."""
    try:
        error = orjson.loads(body).get("error")
    except (orjson.JSONDecodeError, AttributeError):
        return body[:200].decode(errors="replace")
    if not isinstance(error, Mapping):
        return str(error)[:200]
    code = error.get("code")
    name = code if isinstance(code, str) and code else error.get("type") or "error"
    return f"{name}: {str(error.get('message', ''))[:200]}"


async def read_stream(plane: Plane, body: Mapping[str, Any], record: StreamRecord) -> None:
    """Send one streaming completion, and fill ``record`` until the stream ends."""
    record.sent = time.time()
    try:
        async with plane.streams.stream("POST", URL, headers=plane.headers, json=body) as response:
            record.status = response.status_code
            if response.status_code != 200:
                return record.finish(HTTP_ERROR, error_text(await response.aread()))
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                record.first_byte = record.first_byte or time.time()
                if data == "[DONE]":
                    return record.finish(DONE)
                if data.startswith('{"error"'):
                    return record.finish(ERROR_EVENT, error_text(data.encode()))
                record.chunks += 1
                record.last_chunk = time.time()
            record.finish(BROKEN, "the stream ended without [DONE]")
    except httpx.HTTPError as exc:
        record.finish(BROKEN, f"{type(exc).__name__}: {exc}"[:300])


async def attempt(plane: Plane, model: str, timeout: float) -> Attempt:
    """Send one one-token completion and record what came of it within ``timeout``."""
    found = Attempt(plane.slo_class.value, time.time())
    messages = [{"role": "user", "content": "Say ok."}]
    body = {"model": model, "messages": messages, "max_tokens": 1}
    try:
        sent = plane.probe.post(URL, headers=plane.headers, json=body)
        response = await asyncio.wait_for(sent, timeout)
        found.outcome = "ok"
        if response.status_code != 200:
            name = error_text(response.content).split(":")[0]
            found.outcome = f"http {response.status_code} {name}"
    except (httpx.HTTPError, TimeoutError) as exc:
        found.outcome = type(exc).__name__
    found.answered = time.time()
    return found


async def probe(
    planes: Sequence[Plane], streams_ended: Callable[[], bool], config: DrillConfig
) -> list[Attempt]:
    """Send an attempt on each plane every ``probe_interval_s``, without waiting for the ones before, until the
    streams have ended and each plane's latest attempt has succeeded, or for ``deadline_s``."""
    deadline = time.monotonic() + config.deadline_s
    tasks: list[asyncio.Task[Attempt]] = []

    def recovered() -> bool:
        latest = tasks[-len(planes) :]
        return streams_ended() and all(t.done() and t.result().outcome == "ok" for t in latest)

    while time.monotonic() < deadline and not (tasks and recovered()):
        left = deadline - time.monotonic()
        tasks += [asyncio.create_task(attempt(plane, config.model, left)) for plane in planes]
        next_at = time.monotonic() + config.probe_interval_s
        while time.monotonic() < next_at and not recovered():
            await asyncio.sleep(min(LOOK_S, config.probe_interval_s))
    return sorted(await asyncio.gather(*tasks), key=lambda a: a.sent)


async def sample_engine(
    engine: httpx.AsyncClient, stop: asyncio.Event, interval_s: float
) -> list[EngineSample]:
    """Count the engine's requests every ``interval_s`` until ``stop``."""
    samples = []
    while not stop.is_set():
        sample = EngineSample(time.time())
        samples.append(sample)
        try:
            response = await engine.get("/metrics", timeout=5.0)
            if response.status_code == 200:
                counts = {RUNNING: 0.0, WAITING: 0.0}
                for name, _, value in metric_samples(response.text, counts):
                    counts[name] += value
                sample.running, sample.waiting = counts[RUNNING], counts[WAITING]
            else:
                sample.error = f"http {response.status_code}"
        except httpx.HTTPError as exc:
            sample.error = type(exc).__name__
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), max(0.0, sample.at + interval_s - time.time()))
    return samples


def read_event(path: Path) -> float | None:
    """The event's time, once the script has written it to ``path``."""
    try:
        return float(path.read_text())
    except (OSError, ValueError):
        return None


def open_planes(host: Host, config: DrillConfig) -> list[Plane]:
    """The gateway's own socket, which needs no key, for the voice plane, and its TCP port with the agents' key."""
    timeout = httpx.Timeout(config.deadline_s, connect=10.0)
    fresh = httpx.Limits(max_keepalive_connections=0)

    def plane(slo_class: SloClass, address: str, headers: Mapping[str, str]) -> Plane:
        streams = async_client(address, timeout=timeout)
        return Plane(
            slo_class, streams, async_client(address, timeout=timeout, limits=fresh), headers
        )

    key = {"Authorization": f"Bearer {agents_key(host)}"}
    return [
        plane(SloClass.REALTIME, host.gateway_socket, {}),
        plane(SloClass.BACKGROUND, host.gateway_url, key),
    ]


async def run_streams(
    config: DrillConfig,
    planes: Sequence[Plane],
    engine: httpx.AsyncClient,
    out: Path,
    event_file: Path,
) -> dict[str, Any]:
    """Run the client side of a drill, whose event's time comes in ``event_file``, and write its record to ``out``."""
    body = {
        "model": config.model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": config.max_tokens,
        "stream": True,
    }
    counts = {SloClass.REALTIME: config.realtime, SloClass.BACKGROUND: config.background}
    opened = [plane for plane in planes for _ in range(counts[plane.slo_class])]
    records = [StreamRecord(i, plane.slo_class.value) for i, plane in enumerate(opened)]
    started, deadline = time.time(), time.monotonic() + config.deadline_s
    async with contextlib.AsyncExitStack() as stack:
        for client in (engine, *(c for plane in planes for c in (plane.streams, plane.probe))):
            await stack.enter_async_context(client)
        tasks = [
            asyncio.create_task(read_stream(plane, body, record))
            for plane, record in zip(opened, records, strict=True)
        ]

        def ended() -> bool:
            return all(task.done() for task in tasks)

        stop = asyncio.Event()

        async def watch_engine() -> list[EngineSample]:
            """Say when every stream has its first byte, and sample the engine from then on."""
            while any(record.first_byte is None for record in records):
                if ended():
                    return []
                await asyncio.sleep(LOOK_S)
            print(f"streaming {time.time():.3f}", flush=True)  # drill.sh waits for this line
            return await sample_engine(engine, stop, config.sample_interval_s)

        watching = asyncio.create_task(watch_engine())
        while (event := read_event(event_file)) is None and time.monotonic() < deadline:
            await asyncio.sleep(LOOK_S)
        attempts: list[Attempt] = []
        if event is not None:
            print(f"event {event:.3f}", flush=True)
            attempts = await probe(planes, ended, config)
        await asyncio.wait(tasks, timeout=max(0.0, deadline - time.monotonic()))
        for task, record in zip(tasks, records, strict=True):
            if not task.done():
                task.cancel()
                record.finish(TIMEOUT)
        await asyncio.gather(*tasks, return_exceptions=True)
        print(f"streams ended {time.time():.3f}", flush=True)  # and for this one
        stop.set()
        samples = await watching
    print(f"probe done {time.time():.3f}", flush=True)
    result = {
        "kind": "drill",
        "started": started,
        "config": asdict(config),
        "event": event,
        "streams": [asdict(record) for record in records],
        "probe": {"attempts": [asdict(found) for found in attempts]},
        "engine": [asdict(sample) for sample in samples],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2) + b"\n")
    return result
