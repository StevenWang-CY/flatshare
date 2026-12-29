"""Keep a local Claude Code invocation with its talk, even when the talk is killed.

The SDK owns this executable. Claude Code keeps its normal stdin, stdout and arguments. Some
commands start process groups of their own, so signalling just the CLI's group would miss them.
"""

from __future__ import annotations

import contextlib
import os
import select
import shlex
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psutil


def command(scratch: Path, cli: str) -> str:
    """The SDK takes a single executable path. Put it in the talk's private directory."""
    path = scratch / "local-cli"
    start = [sys.executable, "-I", __file__, str(os.getpid()), os.path.abspath(cli)]
    path.write_text(f'#!/bin/sh\nexec {shlex.join(start)} "$@"\n')
    path.chmod(0o700)
    return str(path)


def paired(gateway: psutil.Process, upstream: socket.socket) -> bool:
    """Check this connection after accept, before sending even the HTTP headers.

    Testing that the old PID exists does not say who owns a reused port. An established
    connection stays with the process that accepted it, including during a reload.
    """
    server, client = upstream.getpeername(), upstream.getsockname()
    deadline = time.monotonic() + 1
    while gateway.is_running() and time.monotonic() < deadline:
        for link in gateway.net_connections(kind="tcp4"):
            if link.laddr == server and link.raddr == client and link.status == "ESTABLISHED":
                return True
        time.sleep(0.01)
    return False


@contextlib.contextmanager
def route() -> Iterator[None]:
    """The SDK takes an HTTP base URL. Keep its loopback listener until the CLI exits.

    Forward bytes unchanged, never adding credentials or sharing the trusted voice socket.
    """
    pid = os.environ.pop("FLATSHARE_GATEWAY_PID", "")
    if not pid:
        yield
        return
    gateway = psutil.Process(int(pid))
    url = urlsplit(os.environ["ANTHROPIC_BASE_URL"])
    if url.hostname != "127.0.0.1" or not url.port:
        sys.exit("The local agent needs a loopback gateway.")
    address = url.hostname, url.port

    class Connection(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            client = self.request
            with (
                contextlib.suppress(OSError, psutil.Error),
                socket.create_connection(address, timeout=2) as upstream,
            ):
                if not paired(gateway, upstream):
                    return
                upstream.settimeout(None)
                while True:
                    for source in select.select([client, upstream], [], [])[0]:
                        data = source.recv(65536)
                        if not data:
                            return
                        (upstream if source is client else client).sendall(data)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Connection) as listener:
        listener.daemon_threads = True
        host = "127.0.0.1:" + str(listener.server_address[1])
        os.environ["ANTHROPIC_BASE_URL"] = url._replace(netloc=host).geturl()
        threading.Thread(target=listener.serve_forever, args=(0.1,), daemon=True).start()
        try:
            yield
        finally:
            listener.shutdown()


def forward(pipe: int, eof: threading.Event) -> None:
    """Relay SDK input. Only the supervisor can pass EOF on to the CLI."""
    with contextlib.suppress(BrokenPipeError):
        while data := os.read(0, 65536):
            while data:
                data = data[os.write(pipe, data) :]
    eof.set()


def main() -> int:
    owner = int(sys.argv[1])
    stopping = False

    def stop(*_: Any) -> None:
        nonlocal stopping
        stopping = True

    for sign in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(sign, stop)
    if stopping or os.getppid() != owner:
        return 1
    cli = psutil.Popen(sys.argv[2:], stdin=subprocess.PIPE, start_new_session=True)
    assert cli.stdin
    eof = threading.Event()
    threading.Thread(target=forward, args=(cli.stdin.fileno(), eof), daemon=True).start()
    # A worker can outlive its group leader even before our first observation.
    groups: dict[int, psutil.Process | None] = {cli.pid: cli}

    pending: set[psutil.Process] = {cli}

    def scan() -> set[psutil.Process]:
        """Follow each surviving tree. A reparented worker can start new commands."""
        known = {p.pid: p for p in pending if p.is_running()}
        seen = set(known.values())
        for process in known.values():
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                if process.ppid() not in known:
                    seen.update(process.children(recursive=True))
        for child in seen:
            with contextlib.suppress(ProcessLookupError):
                group = os.getpgid(child.pid)
                if child.is_running():
                    if group == child.pid:
                        groups[group] = child
                    else:
                        groups.setdefault(group, None)
        return seen

    code = 1
    check = 0.0
    while not stopping and os.getppid() == owner:
        if eof.is_set() and not cli.stdin.closed:
            # A CLI that exits immediately at EOF would orphan its commands before we
            # could identify them. Allow the usual SDK grace period to flush history.
            pending = scan()
            cli.stdin.close()
        elif time.monotonic() >= check:
            # A CLI can exit without waiting for EOF. Keep track of long-lived
            # commands too, retiring their groups as soon as they are empty.
            for group in tuple(groups):
                try:
                    os.killpg(group, 0)
                except (ProcessLookupError, PermissionError):
                    del groups[group]
            pending = scan()
            check = time.monotonic() + 0.5
        with contextlib.suppress(psutil.TimeoutExpired):
            code = cli.wait(timeout=0.1)
            break

    pending = scan()
    for process in pending:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            process.terminate()
    _, alive = psutil.wait_procs(pending, timeout=1)
    # A TERM handler can start more work while winding down. The CLI itself may have
    # already exited, so check each remaining parent before escalating.
    remaining = set(alive)
    for process in alive:
        with contextlib.suppress(psutil.NoSuchProcess):
            remaining.update(process.children(recursive=True))
    for process in remaining:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            process.kill()
    for group, leader in groups.items():
        # An orphan can keep the group alive after the leader has exited. A new
        # process with the leader's PID belongs to a different generation.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            if not psutil.pid_exists(group) or (leader and leader.is_running()):
                os.killpg(group, signal.SIGKILL)
    psutil.wait_procs(remaining, timeout=1)
    return code


if __name__ == "__main__":
    with route():
        sys.exit(main())
