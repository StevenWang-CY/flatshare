"""Show a journal on the page as it happened: ``python -m tests.replay talk.jsonl [--from S] [--speed X] [--port P]``.

For looking at the page without a microphone, a model or an agent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import uvicorn

from flatshare_talk.journal import Journal
from flatshare_talk.page import Page


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("journal", type=Path)
    parser.add_argument("--from", dest="since", type=float, default=0.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--port", type=int, default=18099)
    options = parser.parse_args()
    events = [json.loads(line) for line in options.journal.read_text().splitlines()]
    now = asyncio.get_running_loop().time
    began = now() - options.since / options.speed
    journal = Journal(clock=lambda: (now() - began) * options.speed)
    journal._began = 0.0
    page = Page(journal, port=options.port, key="replay")

    async def nothing(_: object) -> None:
        pass

    page.hear, page.told = lambda _: None, nothing
    config = uvicorn.Config(page.app(), port=options.port, log_level="warning")
    server = asyncio.create_task(uvicorn.Server(config).serve())
    print(page.address, flush=True)
    for event in events:
        await asyncio.sleep(max(0.0, (event["t"] - journal.now()) / options.speed))
        journal.put(event)
    await server


if __name__ == "__main__":
    asyncio.run(main())
