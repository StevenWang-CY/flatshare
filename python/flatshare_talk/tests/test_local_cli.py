"""The local CLI and the commands it has launched when its talk disappears."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import psutil
import pytest

from flatshare_talk.local_cli import command, route

from .fakes import until


def test_only_the_paired_process_receives_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    body = b"Private request" * 10000
    address = "127.0.0.1"
    with socket.create_server((address, 0)) as gateway:
        gateway.settimeout(10)
        _, port = gateway.getsockname()
        monkeypatch.setenv("FLATSHARE_GATEWAY_PID", str(os.getpid()))
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://{address}:{port}/local/instance")
        with route():
            url = urlsplit(os.environ["ANTHROPIC_BASE_URL"])
            assert url.hostname == address and url.port and url.port != port
            assert url.path == "/local/instance"
            assert "FLATSHARE_GATEWAY_PID" not in os.environ
            with (
                socket.create_connection((address, url.port), timeout=10) as client,
                gateway.accept()[0] as server,
            ):
                server.settimeout(10)
                client.sendall(body)
                with server.makefile("rb") as stream:
                    assert stream.read(len(body)) == body
                server.sendall(b"answer")
                assert client.recv(6) == b"answer"

            # Another local program occupies the same port while the old PID still lives.
            gateway.close()
            replacement = f"""
import socket
with socket.create_server(({address!r}, {port})) as listener:
    listener.settimeout(10)
    print("ready", flush=True)
    with listener.accept()[0] as peer:
        peer.settimeout(10)
        print(len(peer.recv(65536)), flush=True)
"""
            with subprocess.Popen(
                [sys.executable, "-c", replacement], stdout=subprocess.PIPE
            ) as other:
                assert other.stdout and other.stdout.readline() == b"ready\n"
                with (
                    socket.create_connection((address, url.port), timeout=10) as client,
                    contextlib.suppress(ConnectionResetError),
                ):
                    client.sendall(body)
                    assert not client.recv(1)
                assert other.stdout.readline() == b"0\n"


def test_a_known_background_worker_can_start_a_server_after_its_parent_exits(
    tmp_path: Path,
) -> None:
    worker = """
import os, subprocess, sys, time
from pathlib import Path
parent = os.getppid()
while os.getppid() == parent:
    time.sleep(0.01)
server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(25)"], start_new_session=True)
Path("server").write_text(str(server.pid))
time.sleep(25)
"""
    wrapper = f"""
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", {worker!r}])
time.sleep(1.5)
"""
    cli = f"""
import subprocess, sys, time
subprocess.run([sys.executable, "-c", {wrapper!r}])
time.sleep(25)
"""

    async def run() -> None:
        started = tmp_path / "server"
        with subprocess.Popen(
            [command(tmp_path, sys.executable), "-c", cli], cwd=tmp_path, stdin=subprocess.PIPE
        ) as guard:
            await until(lambda: started.exists() and started.read_text())
            server = psutil.Process(int(started.read_text()))
            try:
                await asyncio.sleep(0.7)
                guard.terminate()
                guard.wait(timeout=10)
                server.wait(timeout=2)
            finally:
                with contextlib.suppress(psutil.NoSuchProcess):
                    server.kill()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("end", "background"),
    [
        ("kill", False),
        ("kill", True),
        ("closed input", False),
        ("closed input", True),
        ("cli cleanup", True),
        ("cli exit", True),
        ("worker", False),
        ("worker", True),
    ],
)
def test_the_talk_ends_a_command_in_its_own_process_group(
    tmp_path: Path, end: str, background: bool
) -> None:
    directory = tmp_path / "Mae's shop"
    directory.mkdir()
    cleanup = """
import os, time
from pathlib import Path
time.sleep(3)
Path("changed").touch()
"""
    command = f"""
import os, signal, time, subprocess, sys
from pathlib import Path
def finish(*args):
    last = subprocess.Popen([sys.executable, "-c", {cleanup!r}])
    Path("late").write_text(str(last.pid))
    if not {background}:
        last.wait()
    sys.exit(0)
signal.signal(signal.SIGTERM, finish)
Path("started").write_text(str(os.getpid()))
time.sleep(30)
"""
    cli = f"""
import subprocess, sys, time
from pathlib import Path
end = {end!r}
args = [sys.executable, "-c", {command!r}]
if end == "worker":
    # Let the first scan finish. The group leader exits before the next one.
    time.sleep(0.15)
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], process_group=0)
    command = subprocess.Popen(args, process_group=parent.pid, stdin=subprocess.DEVNULL)
    parent.terminate()
    parent.wait()
else:
    command = subprocess.Popen(args, start_new_session=True, stdin=subprocess.DEVNULL)
if end == "kill":
    command.wait()
elif end in ("cli exit", "worker"):
    while not Path('quit').exists():
        time.sleep(0.01)
else:
    sys.stdin.buffer.read()
if end.startswith("cli "):
    command.terminate()
    command.wait()
"""
    owner = f"""
import subprocess, sys
from pathlib import Path
from flatshare_talk.local_cli import command
directory = Path({str(directory)!r})
guard = subprocess.Popen([command(directory, sys.executable), "-c", {cli!r}],
                         cwd=directory, stdin=subprocess.PIPE)
if {end == "cli cleanup"}:
    sys.stdin.buffer.read()
    guard.stdin.close()
guard.wait()
"""

    def stopped(process: psutil.Process) -> bool:
        try:
            return process.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True

    async def run() -> None:
        started = directory / "started"
        child = None
        with subprocess.Popen([sys.executable, "-c", owner], stdin=subprocess.PIPE) as talk:
            try:
                await until(lambda: started.exists() and started.read_text())
                child = psutil.Process(int(started.read_text()))
                descendants = psutil.Process(talk.pid).children(recursive=True)
                assert child in descendants
                if end == "cli cleanup":
                    assert talk.stdin
                    talk.stdin.close()
                elif end in ("cli exit", "worker"):
                    await asyncio.sleep(1.5)  # a long-running command before an unsolicited exit
                    (directory / "quit").touch()
                else:
                    talk.kill()
                talk.wait(timeout=10)
                late = directory / "late"
                await until(lambda: late.exists() and late.read_text())
                with contextlib.suppress(psutil.NoSuchProcess):
                    descendants.append(psutil.Process(int(late.read_text())))
                await until(lambda: all(stopped(p) for p in descendants))
                assert not (directory / "changed").exists()
            finally:
                if talk.poll() is None:
                    talk.kill()
                if child:
                    with contextlib.suppress(psutil.NoSuchProcess):
                        child.kill()

    asyncio.run(run())
