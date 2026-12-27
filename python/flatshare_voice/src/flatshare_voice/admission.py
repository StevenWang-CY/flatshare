"""Serve mode: which calls the worker takes, and who is told.

:class:`Admission` takes at most ``max_calls`` calls, and none while a service is not ready or a
release drains the worker. LiveKit asks it twice. It reads the worker's load, and offers a full
worker nothing. Then it offers each call, which is refused if the worker has filled up meanwhile:
LiveKit only estimates the calls it has offered that do not run yet, and this count is exact.

:class:`Monitor` asks the services every second and writes the worker's state to a file, for releases
and deploy/bin/serving-check. :class:`Availability` tells LiveKit at once when a line comes free.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.client
import json
import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from livekit.agents import AgentServer, JobRequest
from livekit.agents.utils.aio import ChanClosed

from . import nodes
from .protocol import room_session_id

INTERVAL_S = 1.0
"""How often the services are asked and the status file is written."""
PROBE_TIMEOUT_S = 1.0
SCHEMA = 1
"""The status file's format, which deploy/bin/serving-check reads."""

logger = logging.getLogger(__name__)


class _UnixConnection(http.client.HTTPConnection):
    """HTTP to a server on a Unix socket, for the monitor's thread."""

    def __init__(self, path: str) -> None:
        super().__init__("localhost", timeout=PROBE_TIMEOUT_S)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


class ServiceProbe:
    """Whether the service on a Unix socket is ready: ``path`` answers 200."""

    def __init__(self, uds: str, path: str, service: str = "engine") -> None:
        self.uds, self.path, self.service = uds, path, service
        self.ready, self.why = False, "not asked yet"
        """What it last answered, and how."""

    def ask(self) -> None:
        # A connection of its own each time: a gateway that reloads keeps serving the old ones from
        # the process that is leaving.
        connection = _UnixConnection(self.uds)
        try:
            connection.request("GET", self.path)
            response = connection.getresponse()
            status, body = response.status, response.read(512).decode("utf-8", "replace").strip()
        except (OSError, http.client.HTTPException) as error:
            ready, why = False, f"{self.path} on {self.uds} did not answer: {error}"
        else:
            ready, why = status == 200, f"{self.path} answered {status}"
            if status in (404, 405) and self.path == "/ready":  # a gateway that has no such route
                ready, why = True, f"{why}: calls are taken by capacity alone"
            elif not ready and body:
                why += f": {body.splitlines()[0][:120]}"
        finally:
            connection.close()
        if ready != self.ready:
            log = logger.info if ready else logger.warning
            log("the %s %s: %s", self.service, "serves" if ready else "does not serve", why)
        self.ready, self.why = ready, why


class Admission:
    """The calls that serve mode takes.

    ``running`` counts the calls in progress. While the file ``drain`` exists, or one of ``probes``
    is not ready, no call comes in. With ``gateway``, its socket, a call is placed on a GPU node
    before its job is accepted, so that one no node can serve is refused rather than left silent.
    """

    def __init__(
        self,
        max_calls: int,
        running: Callable[[], int],
        *,
        probes: Iterable[ServiceProbe] = (),
        drain: str | Path | None = None,
        gateway: str | None = None,
    ) -> None:
        self.max_calls = max_calls
        self.running = running
        self.probes = tuple(probes)
        self.drain = Path(drain) if drain else None
        self.gateway = gateway
        self.accepting = 0
        """The calls accepted that do not run yet."""
        self.refused = 0

    def calls(self) -> int:
        return self.running() + self.accepting

    def closed(self) -> str | None:
        """Why no call may come at all, or None while one may."""
        if self.drain is not None and self.drain.exists():
            return f"draining: {self.drain} exists"
        for probe in self.probes:
            if not probe.ready:
                return f"the {probe.service} does not serve: {probe.why}"
        return None

    def load(self) -> float:
        """The worker's load as LiveKit reads it: at 1 the worker is full."""
        return 1.0 if self.closed() else min(1.0, self.calls() / self.max_calls)

    async def request(self, job: JobRequest) -> None:
        """LiveKit offers a call: accept its job, or refuse it, so that another worker may."""
        refusal = self.closed()
        if refusal is None and self.calls() >= self.max_calls:
            refusal = f"{self.calls()} of {self.max_calls} calls in progress"
        if refusal is None:
            self.accepting += 1  # before anything is awaited, so that the next request counts it
            try:
                refusal = await self._accept(job)
            finally:
                self.accepting -= 1
        if refusal is not None:
            self.refused += 1
            logger.warning("refusing a call: %s", refusal, extra={"refused": self.refused})
            await job.reject(terminate=False)

    async def _accept(self, job: JobRequest) -> str | None:
        """Place the call and accept its job, which then runs. Returns why it is refused after all.
        A call that does not run, whatever the reason, gives its place back first."""
        if self.gateway is None:
            await job.accept()
            return None
        session_id = room_session_id(job.room.sid)
        accepted = False
        try:
            # The gate may have closed while the gateway answered.
            refusal = await nodes.admit(self.gateway, session_id) or self.closed()
            if refusal is None:
                await job.accept()
                accepted = True
            return refusal
        finally:
            if not accepted:
                await nodes.end(self.gateway, session_id)


class Availability:
    """Tells LiveKit at once when the worker takes calls again, or no more.

    LiveKit offers a room once, and to no worker whose last status said full. The SDK sends the
    status only every 2.5 s, so a call that came right after another had ended found no agent
    although a line was free. Here the status also goes out as each call's process closes, and
    whenever :meth:`changed` is called.
    """

    def __init__(self, server: AgentServer) -> None:
        self._server = server
        self._loop: asyncio.AbstractEventLoop | None = None
        self.sending: set[asyncio.Task[None]] = set()
        """The sends under way, kept here because the loop holds its tasks only weakly."""
        server.on("worker_started", self._started)

    def _started(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._server._proc_pool.on("process_closed", self._send_soon)

    def changed(self) -> None:
        """Send the status now. Any thread may call this. Before the worker has started it does
        nothing, since LiveKit learns the first status as the worker registers."""
        if self._loop is not None:
            with contextlib.suppress(RuntimeError):  # the loop has closed
                self._loop.call_soon_threadsafe(self._send_soon)

    def _send_soon(self) -> None:
        # In a task, because the SDK reports a process closed before it drops its call.
        task = asyncio.get_running_loop().create_task(self._send())
        self.sending.add(task)
        task.add_done_callback(self.sending.discard)

    async def _send(self) -> None:
        try:
            with contextlib.suppress(ChanClosed):  # the worker is closing
                await self._server._refresh_worker_load()
                await self._server._update_worker_status()
        except Exception:
            logger.warning("could not send LiveKit the worker's availability", exc_info=True)


class Monitor:
    """The thread that asks the services every second, writes the worker's state to ``path`` and
    calls ``changed`` when calls may come again, or no more. ``settings`` go into the file too."""

    def __init__(
        self,
        admission: Admission,
        path: str | Path | None,
        settings: dict[str, Any],
        changed: Callable[[], None],
    ) -> None:
        self.admission = admission
        self.path = Path(path) if path else None
        self.settings = settings
        self._changed = changed
        self._open = False

    def start(self) -> None:
        """The first round is now, so that the worker registers with its true state."""
        self.tick()
        threading.Thread(target=self._run, name="voice-admission", daemon=True).start()

    def _run(self) -> None:
        while True:
            time.sleep(INTERVAL_S)
            self.tick()

    def tick(self) -> None:
        for probe in self.admission.probes:
            probe.ask()
        is_open = self.admission.closed() is None
        if is_open != self._open:
            self._open = is_open
            self._changed()
        if self.path is not None:
            self._write(self.path)

    def _write(self, path: Path) -> None:
        """Write the state to ``path`` whole, so that a reader never sees half of it."""
        staged = path.with_name(f".{path.name}.{os.getpid()}")
        try:
            staged.write_text(json.dumps(self.state(), indent=1) + "\n")
            staged.replace(path)
        except OSError as error:
            with contextlib.suppress(OSError):
                staged.unlink()
            logger.warning("cannot write the worker's status to %s: %s", path, error)

    def state(self) -> dict[str, Any]:
        closed, calls = self.admission.closed(), self.admission.calls()
        return {
            "schema": SCHEMA,
            "pid": os.getpid(),
            "updated": time.time(),
            **self.settings,
            "active_calls": calls,
            "admitting": closed is None and calls < self.admission.max_calls,
            "reason": closed or f"{calls} of {self.admission.max_calls} calls",
            "refused": self.admission.refused,
        }
