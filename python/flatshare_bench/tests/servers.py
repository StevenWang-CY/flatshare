"""The servers that tests stand up in process, as an engine or a gateway, on loopback or on a Unix socket.
:func:`serve` runs one from a daemon thread until :func:`stop`, which also removes a Unix socket's file."""

from __future__ import annotations

import contextlib
import json
import socketserver
import tempfile
import threading
from collections import Counter
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

POLL_S = 0.01
"""How often a serving thread looks for its shutdown."""


class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """A server on a Unix socket that handles each connection in a thread of its own, which does not keep the
    tests' process alive."""

    daemon_threads = True


def socket_file(prefix: str, name: str = "s.sock") -> Path:
    """A socket's path, ``name`` in a new directory of its own: short, since a socket's path must fit sun_path
    (104 bytes on macOS), which a test's tmp_path may not."""
    return Path(tempfile.mkdtemp(prefix=prefix)) / name


def serve[Server: socketserver.BaseServer](server: Server) -> Server:
    """``server``, serving from a daemon thread until :func:`stop`."""
    threading.Thread(target=server.serve_forever, args=(POLL_S,), daemon=True).start()
    return server


Routes = dict[str, Callable[[int], tuple[int, Any]]]
"""What answers each path: from how many requests it has had, a status and a body, text or JSON."""


class _Routed:
    """What a service on either kind of address has. ``hits`` counts the requests of each path."""

    def route(self, routes: Routes) -> None:
        self.routes = routes
        self.hits: Counter[str] = Counter()
        self.asked: list[str] = []
        """Each request's path with its query."""


class Service(_Routed, ThreadingHTTPServer):
    """An HTTP service on loopback."""

    def __init__(self, routes: Routes) -> None:
        self.route(routes)
        super().__init__(("127.0.0.1", 0), _Handler)
        serve(self)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class UnixService(_Routed, UnixServer):
    """The same on a Unix socket of its own, as the gateway's, or an engine's through its tunnel."""

    def __init__(self, routes: Routes) -> None:
        self.route(routes)
        self.path = socket_file("flatshare-")
        super().__init__(str(self.path), _Handler)
        serve(self)

    @property
    def url(self) -> str:
        return f"unix:{self.path}"


class _Handler(BaseHTTPRequestHandler):
    server: Service | UnixService

    def answer(self) -> None:
        path = self.path.split("?")[0]
        self.server.asked.append(self.path)
        self.server.hits[path] += 1
        route = self.server.routes.get(path)
        status, body = route(self.server.hits[path]) if route else (404, "")
        data = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = answer

    def log_message(self, *args: object) -> None:
        pass


def stop(server: socketserver.BaseServer) -> None:
    """Stop ``server`` and close its listener; on a Unix socket, its file goes, and its directory once empty."""
    server.shutdown()
    server.server_close()
    if isinstance(server, socketserver.UnixStreamServer):
        path = Path(server.server_address)
        path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):  # not empty: another socket, or what the test put there
            path.parent.rmdir()
