"""Compare speech beside a stream of new prompts. Run with flatshare-talk's voice extra on a Mac."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

from gateway import Gateway

from flatshare_talk.node import Node
from flatshare_talk.rehearse import Rehearsal
from flatshare_talk.voice import VoiceProcess

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python/flatshare_talk/rehearsal"))

from exam import Examination
from run import summary

WORDS = [
    "order",
    "total",
    "discount",
    "table",
    "column",
    "test",
    "shop",
    "tax",
    "price",
    "item",
    "cart",
    "path",
    "file",
    "line",
    "value",
    "error",
    "check",
    "build",
    "cache",
    "store",
    "route",
    "page",
    "user",
    "name",
    "list",
]
LINES = [
    "How's it going?",
    "Don't touch the database yet.",
    "Did the tests pass?",
    "Skip the slow tests.",
]


def prompt(gateway: Gateway, phase: int, index: int, phase_start: float) -> dict:
    """An interactive request with a fresh first block and a fixed amount of work."""
    rng = random.Random(index)
    text = f"Sample {phase}. " + " ".join(rng.choice(WORDS) for _ in range(9000))
    body = {
        "model": gateway.model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": 64,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    payload = json.dumps(body)
    first, usage = None, {}
    begin = time.monotonic()
    for chunk in gateway.stream("/v1/chat/completions", payload):
        usage = chunk.get("usage") or usage
        for choice in chunk["choices"]:
            if any(choice["delta"].get(k) for k in ("content", "reasoning", "reasoning_content")):
                first = first or time.monotonic()
    if first is None or usage.get("completion_tokens") != 64:
        raise RuntimeError(f"Incomplete request: {usage}")
    return {
        "at_s": round(begin - phase_start, 3),
        "first_s": round(first - begin, 3),
        "total_s": round(time.monotonic() - begin, 3),
        "tokens": usage["prompt_tokens"],
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    }


async def phase(
    node: Node,
    gateway: Gateway,
    voice: VoiceProcess,
    out: Path,
    index: int,
    mode: str,
    quick: bool,
) -> None:
    folder = out / f"{index}-{mode}"
    folder.mkdir()
    lines = [
        {
            "say": text,
            "while": "the tests run",
            "after": "exam.next" if i else "talk.open",
            "wait": 0.3 if i else 2,
        }
        for i, text in enumerate(LINES)
    ]
    if quick:
        # Make the second remark of each pair before the previous line has closed.
        for follow_up in lines[1::2]:
            follow_up.update(after="voice.stop", wait=0.6)
    speaker = Rehearsal({"voice": "Samantha", "lines": [*lines, {"after": "exam.next"}]})
    exam = Examination("en", lines, speaker, voice, folder)
    if mode == "speech":
        exam.journal.read(node.reads)
    elif mode == "reply":
        # The earlier talk renewed through the pause before the voice answered.
        # Keep a turn open until the reply stops, including an interruption.
        talking = False

        def through_reply(event: dict) -> None:
            nonlocal talking
            kind = event["event"]
            if kind in ("you.start", "line.open"):
                talking |= kind == "you.start"
                node.reads({"event": "voice.start"})
            elif kind == "you.stop":
                talking = False
            elif kind != "voice.stop" or not talking:
                node.reads(event)

        exam.journal.read(through_reply)
    elif mode == "line":

        def whole_line(event: dict) -> None:
            if event["event"] == "line.open":
                node.reads({"event": "voice.start"})
            elif event["event"] in ("line.close", "line.lost"):
                node.reads(event)

        exam.journal.read(whole_line)

    stop = asyncio.Event()
    replies = []

    async def load() -> None:
        while not stop.is_set() and mode != "idle":
            reply = await asyncio.to_thread(prompt, gateway, index, len(replies), begin)
            replies.append(reply)

    await exam.line.start()
    begin = time.monotonic()
    job = asyncio.create_task(load())
    try:
        exam.journal.note("talk.open")
        await speaker.hold(exam)
    finally:
        duration = time.monotonic() - begin
        stop.set()
        await exam.line.close()
        exam.journal.note("talk.close")
        exam.journal.close()
        # The last request finishes under its own policy. Never carry it into the next measurement.
        await job
    result = {
        "policy": mode,
        "quick": quick,
        "duration_s": round(duration, 3),
        "requests": replies,
        **summary(exam.journal.events),
    }
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        mode, [r["answer_after_s"] for r in result["lines"]], result["gaps_ms"], replies, flush=True
    )
    await asyncio.sleep(1)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("modes", choices=["idle", "busy", "line", "reply", "speech"], nargs="+")
    parser.add_argument("--quick", action="store_true", help="speak again before the line closes")
    opts = parser.parse_args()
    opts.out.mkdir(parents=True)
    node = Node()
    voice = VoiceProcess("ryan", "en", opts.out / "voice.log")
    try:
        await node.start()
        gateway = Gateway(node.asks())
        for index, mode in enumerate(opts.modes):
            await phase(node, gateway, voice, opts.out, index, mode, opts.quick)
    finally:
        voice.stop()
        node.stop()


if __name__ == "__main__":
    asyncio.run(main())
