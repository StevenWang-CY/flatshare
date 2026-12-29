"""Measure the first prompt and announcements against the live local engine.

Use only a disposable rehearsal's request bodies. Neither the requests nor the
model's output are written to the record.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import http.client
import json
import threading
import time
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit

from flatshare_talk.node import Node


def record(out: Path, name: str, **fields) -> None:
    line = json.dumps(fields)
    print(line, flush=True)
    with (out / f"{name}.jsonl").open("a") as file:
        print(line, file=file)


def stream(settings: dict[str, str], path: str, body: dict) -> Iterator[dict]:
    headers = {
        "Authorization": "Bearer " + settings["ANTHROPIC_AUTH_TOKEN"],
        **dict(line.split(": ", 1) for line in settings["ANTHROPIC_CUSTOM_HEADERS"].splitlines()),
        "Content-Type": "application/json",
    }
    address = urlsplit(settings["ANTHROPIC_BASE_URL"])
    client = http.client.HTTPConnection(address.netloc, timeout=120)
    try:
        client.request("POST", address.path + path, json.dumps(body), headers)
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Request failed with HTTP {response.status}")
        for line in response:
            if line.startswith(b"data: {"):
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError("The engine ended the stream with an error")
                yield event
    finally:
        client.close()


def first(settings: dict[str, str], out: Path, case: str, step: str, body: dict) -> None:
    content = started = None
    usage = {}
    begin = time.monotonic()
    for event in stream(settings, "/v1/messages?beta=true", body):
        started = started or time.monotonic()
        if event["type"] == "content_block_delta":
            content = content or time.monotonic()
        usage.update(event.get("usage", {}))
        usage.update(event.get("message", {}).get("usage", {}))
    if not started or not usage.get("output_tokens"):
        raise RuntimeError("Missing response or token counts")
    record(
        out,
        "prefix",
        case=case,
        step=step,
        first_s=round((content or started) - begin, 3),
        start_s=round(started - begin, 3),
        total_s=round(time.monotonic() - begin, 3),
        usage=usage,
    )


def prompts(settings: dict[str, str], out: Path, bodies: dict[str, Path], reverse: bool) -> None:
    cases = ["all", "six", "six", "all"] * 2
    for index, case in enumerate(cases):
        if reverse:
            case = "six" if case == "all" else "all"
        body = json.loads(bodies[case].read_text())
        body.update(model=settings["ANTHROPIC_MODEL"], max_tokens=16)
        # Change an early tool description between trials, keeping it fixed within a warm pair.
        tool = body["tools"][0]
        tool["description"] = f"Trial {index}. " + tool.get("description", "")
        direct = copy.deepcopy(body)
        direct["tools"][0]["description"] = "Blind. " + tool["description"]
        before = {**body, "messages": [{"role": "user", "content": "Hello."}], "max_tokens": 1}
        if index % 2 == 0:
            first(settings, out, case, "direct", direct)
        first(settings, out, case, "cold", before)
        first(settings, out, case, "warm", body)
        if index % 2:
            first(settings, out, case, "direct", direct)


def decoding(node: Node, settings: dict[str, str], out: Path, reverse: bool) -> None:
    """Count token IDs arriving on the same stream in alternating five-second windows."""
    arrivals = []
    done = threading.Event()

    def generate() -> None:
        body = {
            "model": node.model,
            "prompt": "One two three four,",
            "temperature": 0,
            "ignore_eos": True,
            "max_tokens": 16000,
            "stream": True,
            "return_token_ids": True,
        }
        for event in stream(settings, "/v1/completions", body):
            if done.is_set():
                break
            for choice in event.get("choices", []):
                if ids := choice.get("token_ids"):
                    arrivals.append((time.monotonic(), len(ids)))

    worker = threading.Thread(target=generate, daemon=True)
    worker.start()
    try:
        time.sleep(4)
        if not arrivals:
            raise RuntimeError("No token counts in the stream")
        for index, active in enumerate([False, True, True, False, True, False, False, True] * 2):
            send = active != reverse
            times = []
            began = time.monotonic()
            for i in range(10):
                if send:
                    start = time.monotonic()
                    body = json.dumps({"model": node.model, "max_tokens": 1, "prompt": "."})
                    status, _ = node._ask("POST", "/v1/completions", body)
                    if status != 200:
                        raise RuntimeError(f"Announcement failed with HTTP {status}")
                    times.append(round(1000 * (time.monotonic() - start), 1))
                time.sleep(max(0, began + (i + 1) * 0.5 - time.monotonic()))
            end = time.monotonic()
            window = [(t, n) for t, n in arrivals if began <= t < end]
            if len(window) < 2 or not worker.is_alive():
                raise RuntimeError("The decode stream did not last through this window")
            gap = max(t - a for (a, _), (t, _) in pairwise(window))
            record(
                out,
                "overhead",
                mode="on" if send else "off",
                interval=index,
                seconds=round(end - began, 4),
                tokens=sum(n for _, n in window),
                max_gap_ms=round(gap * 1000, 1),
                hints_ms=times,
            )
    finally:
        done.set()
        worker.join(timeout=3)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prompts", nargs=2, type=Path, metavar=("ALL", "SIX"))
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    node = Node()
    try:
        await node.start()
        # Check session directories once, outside both request timers.
        settings = node.asks()
        if args.prompts:
            prompts(
                settings,
                args.out,
                dict(zip(("all", "six"), args.prompts, strict=True)),
                args.reverse,
            )
        decoding(node, settings, args.out, args.reverse)
    finally:
        node.stop()


if __name__ == "__main__":
    asyncio.run(main())
