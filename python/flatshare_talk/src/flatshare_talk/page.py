"""The page: your microphone, your speaker, and the work at a glance.

A browser does well what is hard to do on one's own: it asks for the microphone once, cancels the
echo of what it plays, and follows you from the speakers to a headset. The page is served on this
machine's loopback address alone. Since it can put a coding agent to work, it opens only with the
key in the address that the talk prints, and no other website can reach it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from .ear import BLOCK
from .journal import Event, Journal

WEB = Path(__file__).with_name("web")
BLOCK_BYTES = 2 * BLOCK
HOSTS = ["127.0.0.1", "localhost"]
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; connect-src 'self' ws:; frame-ancestors 'none'",
    "Cache-Control": "no-cache",
    "Referrer-Policy": "no-referrer",
}


class Files(StaticFiles):
    """The page's files. The browser asks for each one anew, so that an update takes effect."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = HEADERS["Cache-Control"]
        return response


class Page:
    """The page's server, and the :class:`~flatshare_talk.line.Speaker` of the talk.

    ``hear`` takes each block of the microphone, and ``told`` what you do on the page.
    """

    def __init__(self, journal: Journal, *, port: int, key: str | None = None) -> None:
        self.port, self.key = port, key or secrets.token_urlsafe(18)
        self._journal = journal
        self._out: asyncio.Queue[bytes | str] | None = None
        """What is on its way to the page that is open."""
        self.hear: Callable[[bytes], None]
        self.told: Callable[[dict[str, Any]], Awaitable[None]]
        self.preview: Callable[[str], str] | None = None
        journal.read(lambda event: self.cue("event", of=self._shown(event)))

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.port}/#{self.key}"

    # What goes to the page -----------------------------------------------------------------------

    def _shown(self, event: Event) -> Event:
        """An open permission card can show more than belongs in the permanent record."""
        if self.preview and event["event"] == "agent.needs" and (full := self.preview(event["id"])):
            return {**event, "detail": full}
        return event

    def sound(self, pcm: bytes) -> None:
        if self._out is not None:
            self._out.put_nowait(pcm)

    def cue(self, type: str, **fields: Any) -> None:
        if self._out is not None:
            self._out.put_nowait(json.dumps({"type": type, **fields}, ensure_ascii=False))

    # What comes from it --------------------------------------------------------------------------

    def app(self) -> Starlette:
        return Starlette(
            routes=[
                Route("/", self._index),
                Mount("/web", Files(directory=WEB)),
                WebSocketRoute("/line", self._line),
            ],
            middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)],
        )

    async def _index(self, _: Request) -> FileResponse:
        return FileResponse(WEB / "index.html", headers=HEADERS)

    def _admits(self, socket: WebSocket) -> bool:
        """Only this page, opened with the key. A browser names the page that asks in ``Origin``."""
        origin = socket.headers.get("origin")
        return origin in [f"http://{host}:{self.port}" for host in HOSTS] and (
            secrets.compare_digest(socket.query_params.get("key", ""), self.key)
        )

    async def _line(self, socket: WebSocket) -> None:
        if not self._admits(socket):
            await socket.close(code=1008)
            return
        await socket.accept()
        if self._out is not None:  # another page is open, and the newest one has the line
            self.cue("taken")
            await self.told({"type": "left"})
        out = self._out = asyncio.Queue()
        events = self._journal.events
        past = {
            "type": "past",
            "now": self._journal.now(),
            "events": [self._shown(e) for e in events] if self.preview else events,
        }
        out.put_nowait(json.dumps(past, ensure_ascii=False))
        writer = asyncio.create_task(self._write(socket, out))
        try:
            while self._out is out:
                message = await socket.receive()
                if self._out is not out or message["type"] == "websocket.disconnect":
                    break
                if block := message.get("bytes"):
                    if len(block) == BLOCK_BYTES:
                        self.hear(block)
                elif text := message.get("text"):
                    await self.told(json.loads(text))
        finally:
            if self._out is out:
                self._out = None
                await self.told({"type": "left"})
            writer.cancel()

    async def _write(self, socket: WebSocket, out: asyncio.Queue[bytes | str]) -> None:
        with contextlib.suppress(WebSocketDisconnect, RuntimeError):  # it closed meanwhile
            while True:
                item = await out.get()
                await (socket.send_bytes if isinstance(item, bytes) else socket.send_text)(item)
