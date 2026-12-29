"""The talk's local agent. The portable node runs its model beside the voice on one GPU.

Claude Code asks the gateway as an interactive client. The line has the voice socket, where a
one-token request tells the scheduler to leave the GPU to speech between decoding steps.

The talk can borrow a node or start one. Only in the second case does it own its lifetime.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import http.client
import json
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import hub, models
from .floor import LONGEST_S
from .journal import Event

ROOT = Path(__file__).resolve().parents[4]
PORTABLE = ROOT / "deploy/portable"
NAME = "qwen3.5-9b"
REPO, REVISION = "mlx-community/Qwen3.5-9B-4bit", "8b2b98c00a6b4d291155e4890773ca8f769aee53"
CONTEXT = 100_000
"""Claude Code's smallest auto-compact window. Leave room for it in the KV cache."""
REPLY = 32_000
"""Claude Code's reply limit, for new nodes only."""
HOLD_MS = 1_000
HOLD_S = HOLD_MS / 1000
"""How long the engine holds the agent's prompts after hearing from the line."""
READY_S = 300.0
"""How long to wait once a gateway is actually listening, excluding the first download."""


class Gateway(http.client.HTTPConnection):
    """The voice's connection to the gateway, on a private socket."""

    def __init__(self, folder: Path) -> None:
        super().__init__("localhost", timeout=3)
        self.path = folder / "gateway.sock"

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.path))

    def peer_pid(self) -> int:
        """Ask the kernel which process accepted this connection before sending any HTTP."""
        assert self.sock
        if sys.platform == "darwin":
            # SOL_LOCAL, LOCAL_PEERPID in sys/un.h. Python exposes neither on macOS.
            return self.sock.getsockopt(0, 2)
        if sys.platform.startswith("linux"):
            # struct ucred starts with pid_t, followed by uid_t and gid_t.
            cred = self.sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            return int.from_bytes(cred[:4], sys.byteorder, signed=True)
        raise RuntimeError("The local node needs Unix peer credentials")


def loopback(address: str, *, binding: bool = False) -> int:
    host, _, port = address.partition(":")
    if (
        host != "127.0.0.1"
        or not port.isdecimal()
        or not (0 if binding else 1) <= int(port) <= 65535
    ):
        raise RuntimeError("Expected a loopback listener at 127.0.0.1 in gateway.toml")
    return int(port)


class Node:
    def __init__(self, folder: Path | None = None) -> None:
        folder = folder or Path(os.environ.get("FLATSHARE_NODE") or Path.home() / ".flatshare/node")
        self.folder = folder.expanduser().resolve()
        self.model = ""
        self.lost = False
        self._watching: asyncio.Task[None] | None = None
        self._you = False
        self._replying = False
        self._until = 0.0
        self._silent: float | None = None
        self._control: socket.socket | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._speaking: asyncio.Task[None] | None = None
        self._voice: tuple[int, list[int]]

    async def start(self) -> None:
        """Wait until the model is ready. Start a node only if nobody is listening."""
        if len(os.fsencode(self.folder / "gateway.sock")) >= 104:
            raise RuntimeError("The socket path is too long. Set FLATSHARE_NODE to a shorter path.")
        waiting = None
        while True:
            if self._process and (code := self._process.poll()) is not None:
                if code == 4:  # another talk won the race to start this folder
                    self._process = None
                    assert self._control
                    self._control.close()
                    self._control = None
                elif code in (2, 3):
                    log = "gateway" if code == 2 else "engine"
                    raise RuntimeError(f"The {log} did not start: {self.folder}/{log}.log")
                else:
                    raise RuntimeError("The local node did not start. See the error above.")
            try:
                status, _ = await asyncio.to_thread(self._ask, "GET", "/ready")
            except (FileNotFoundError, ConnectionRefusedError):
                if self._process is None and waiting is None:
                    command = [*models.PYTHON, "-m", "flatshare_talk.node", str(self.folder)]
                    self._control, peer = socket.socketpair()
                    with peer:
                        self._process = subprocess.Popen(
                            command, stdin=peer, start_new_session=True
                        )
                    self._control.setblocking(False)
                    # The installer writes once, just before it starts the services. EOF
                    # instead means it exited, with the specific error checked above.
                    await asyncio.get_running_loop().sock_recv(self._control, 1)
                    waiting = time.monotonic()
                elif waiting is not None and time.monotonic() - waiting > READY_S:
                    raise RuntimeError(
                        f"No listener at {self.folder}/gateway.sock. See gateway.log."
                    ) from None
            else:
                if status == 200:
                    break
                waiting = waiting or time.monotonic()
                if status != 503 or time.monotonic() - waiting > READY_S:
                    raise RuntimeError(
                        f"Local node not ready (HTTP {status}). See {self.folder}/engine.log"
                    )
            await asyncio.sleep(0.5)
        private(self.folder)
        self._key = (self.folder / "interactive-key").read_text().strip()
        status, body = await asyncio.to_thread(self._ask, "GET", "/ready?local")
        try:
            route = json.loads(body)
            if status != 200 or not fixed_engine(self.folder, route["engine"]):
                raise ValueError
            self._address = route["tcp"]
            loopback(self._address)
            self._instance = route["instance"]
            if not re.fullmatch("[0-9a-f]{32}", self._instance):
                raise ValueError
            self._limit = min(REPLY, int(route["max_reply_tokens"] or REPLY))
            self._gateway = int(route["pid"])
            self._server = int(route["engine_pid"])
            self._socket = socket_id(self.folder)
            if (
                min(self._gateway, self._server, self._limit) <= 0
                or self._gateway != self._voice[0]
                or route["socket_id"] != self._socket
            ):
                raise ValueError
            os.kill(self._gateway, 0)
            os.kill(self._server, 0)
        except (OSError, LookupError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"Cannot confirm this gateway serves {self.folder}/engine.sock (HTTP {status}). "
                "Use its real engine path without symlinks. Rebuild and restart the portable node."
            ) from error
        self._engine = self._scheduler()
        status, body = await asyncio.to_thread(self._ask, "GET", "/v1/models")
        try:
            if status != 200:
                raise ValueError
            model = json.loads(body)["data"][0]
            self.model = model["id"]
            self.context = int(model["max_model_len"])
        except (LookupError, TypeError, ValueError) as error:
            raise RuntimeError(f"No local model at /v1/models (HTTP {status})") from error
        if self.context < CONTEXT:
            raise RuntimeError(
                f"This model fits {self.context:,} tokens. Claude Code's auto-compact window "
                f"needs at least {CONTEXT:,}."
            )

    def _scheduler(self) -> int:
        """The portable launcher puts the API and its workers in one process group."""
        report = self.folder / "scheduler/effective.json"
        try:
            if report.stat().st_mtime_ns >= (self.folder / "engine.lock").stat().st_mtime_ns:
                current = json.loads(report.read_text())
                pid = int(current["pid"])
                if (
                    pid > 0
                    and os.getpgid(pid) == os.getpgid(self._server)
                    and current["scheduler"]["policy"] == "priority"
                    and current["make_room"]["hint_hold_ms"] == HOLD_MS
                ):
                    return pid
        except (OSError, LookupError, ValueError, TypeError, OverflowError):
            pass
        raise RuntimeError(
            f"Expected the paired engine's priority scheduler with hint_hold_ms={HOLD_MS} in {report}. "
            "Restart the portable node or let --local start it."
        )

    def watch(self, ends: asyncio.Event) -> None:
        """End promptly on replacement. The gateway also checks each connection before forwarding."""

        async def watching() -> None:
            while True:
                try:
                    os.kill(self._gateway, 0)
                    os.kill(self._server, 0)
                    os.kill(self._engine, 0)
                    if (
                        socket_id(self.folder) != self._socket
                        or socket_id(self.folder, "gateway.sock") != self._voice[1]
                    ):
                        self.lost = True
                except OSError:
                    self.lost = True
                if self.lost:
                    ends.set()
                    return
                await asyncio.sleep(0.25)

        self._watching = asyncio.create_task(watching())

    def stop(self) -> None:
        """End the announcements, and the node if we started it."""
        self._quiet()
        if self._watching:
            self._watching.cancel()
        if self._control:
            self._control.close()
        if self._process:
            try:
                self._process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self._process.pid, signal.SIGKILL)
                self._process.wait()

    def asks(self, repo: Path | None = None) -> dict[str, str]:
        """Claude Code uses this node's models, credentials and session history."""
        return {
            "ANTHROPIC_BASE_URL": f"http://{self._address}/local/{self._instance}",
            "FLATSHARE_GATEWAY_PID": str(self._gateway),
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_AUTH_TOKEN": self._key,
            "ANTHROPIC_CUSTOM_HEADERS": "X-Flatshare-Class: interactive",
            "ANTHROPIC_MODEL": self.model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": self.model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": self.model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": self.model,
            "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(self.context),
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(self._limit),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST": "1",
            "CLAUDE_CODE_OAUTH_TOKEN": "",
            **{
                f"CLAUDE_CODE_USE_{provider}": ""
                for provider in (
                    "BEDROCK",
                    "VERTEX",
                    "FOUNDRY",
                    "MANTLE",
                    "ANTHROPIC_AWS",
                    "ANTHROPIC_GOOGLE_CLOUD",
                )
            },
            "CLAUDE_CONFIG_DIR": str(profile(self.folder, repo or Path.cwd())),
        }

    def reads(self, event: Event) -> None:
        """Hold while someone speaks. The end of a lost line counts too."""
        kind = event["event"]
        now = time.monotonic()
        if kind == "you.start":
            self._you = True
        elif kind == "you.stop":
            self._you = False
        elif kind == "voice.start":
            self._replying = True
        elif kind in ("voice.stop", "line.close", "line.lost", "talk.close"):
            self._replying = False
        # News can open an idle connection well before its first audio block.
        if kind in ("you.start", "voice.start") or (kind == "line.open" and self._you):
            rested = self._silent is not None and now - self._silent >= HOLD_S
            self._silent = None
            if self._speaking is None:
                # Reconnects and adjacent replies share the budget until a full hold
                # has elapsed in silence.
                if not self._until or rested:
                    self._until = now + LONGEST_S - HOLD_S
                self._cancel = threading.Event()
                self._speaking = asyncio.create_task(self._speaks(self._until, self._cancel))
        elif kind in ("you.stop", "voice.stop", "line.close", "line.lost", "talk.close"):
            quiet = not self._you and not self._replying
            if quiet or kind in ("line.close", "line.lost", "talk.close"):
                self._quiet()
            if quiet and self._silent is None:
                self._silent = now

    def _quiet(self) -> None:
        if self._speaking:
            self._cancel.set()
            self._speaking.cancel()
            self._speaking = None

    async def _speaks(self, until: float, cancelled: threading.Event) -> None:
        """Renew a one-second hold. Leave the task in place at the limit until silence."""

        def live() -> bool:
            return not cancelled.is_set() and time.monotonic() < until

        body = json.dumps({"model": self.model, "prompt": ".", "max_tokens": 1})
        while live():
            began = time.monotonic()
            with contextlib.suppress(OSError, http.client.HTTPException):
                status, _ = await asyncio.to_thread(
                    self._ask, "POST", "/v1/completions", body, live=live
                )
                if status == 404:
                    # The old PID may still be draining after a reload. Confirm that the
                    # instance's own model route is gone, without sending a key to its successor.
                    status, _ = await asyncio.to_thread(self._ask, "GET", "/v1/models")
                    if status == 404:
                        self.lost = True
                        return
            await asyncio.sleep(HOLD_S / 2 - (time.monotonic() - began))

    def _ask(
        self, method: str, path: str, body: str = "", *, live: Callable[[], bool] | None = None
    ) -> tuple[int, bytes]:
        with contextlib.closing(Gateway(self.folder)) as gateway:
            gateway.connect()
            # The thread can start late, and cancellation cannot recall it.
            if live and not live():
                raise TimeoutError("This announcement has expired")
            voice = gateway.peer_pid(), socket_id(self.folder, "gateway.sock")
            if path == "/ready":
                self._voice = voice
            elif self._voice != voice:
                self.lost = True
                raise ConnectionError("The local voice socket changed owners")
            headers = {"Content-Type": "application/json"}
            if path == "/ready?local":
                headers["Authorization"] = f"Bearer {self._key}"
            elif path.startswith("/v1/"):
                path = f"/local/{self._instance}{path}"
            gateway.request(method, path, body, headers)
            reply = gateway.getresponse()
            return reply.status, reply.read()


# In the process --------------------------------------------------------------------------------------


def private(folder: Path) -> None:
    if folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
        raise RuntimeError(f"Expected a private directory owned by you: {folder}")


def fixed_engine(folder: Path, engine: str) -> bool:
    """The gateway reconnects by name. An alias like current/engine.sock can change targets."""
    path = Path(engine)
    return path == folder / "engine.sock" and path.resolve() == path


def socket_id(folder: Path, name: str = "engine.sock") -> list[int]:
    file = (folder / name).lstat()
    return [file.st_dev, file.st_ino]


def ordinary_profile(repo: Path) -> Path:
    # The CLI resolves relative configuration paths in the repository it works in.
    configured = os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"
    return repo / Path(configured).expanduser()


def profile(folder: Path, repo: Path) -> Path:
    """A local --continue or --resume must never follow the ordinary CLI's history."""
    local = folder / "claude"
    ordinary = ordinary_profile(repo)
    projects = local / "projects"
    why = f"Local sessions need a separate Claude Code profile in {local}"
    for path, other in [(local, ordinary), (projects, ordinary / "projects")]:
        if path.is_symlink():
            raise RuntimeError(why)
        # Ask the filesystem about case and aliases even on the first start.
        path.mkdir(mode=0o700, exist_ok=True)
        if other.exists() and path.samefile(other):
            raise RuntimeError(why)
    if shared_history(projects, ordinary / "projects"):
        raise RuntimeError(why)
    return local


def shared_history(projects: Path, ordinary: Path) -> bool:
    """Check directory entries only. The two profiles can use different project names."""
    links = set()
    for path in projects.rglob("*"):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            return True
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            links.add((info.st_dev, info.st_ino))

    def inside(path: Path, root: Path) -> bool:
        # A link to a missing session becomes live as soon as the CLI creates
        # it. Compare existing ancestors on disk, including on case-folding volumes.
        target = path.resolve()
        return any(p.exists() and p.samefile(root) for p in (target, *target.parents))

    if inside(ordinary, projects):
        return True
    if not ordinary.is_dir():
        return False
    if inside(projects, ordinary):
        return True

    # The CLI resumes projects/<project>/<session>.jsonl. Follow project
    # aliases once, without descending into arbitrary trees linked below them.
    seen = set()
    pending = [ordinary]
    while pending:
        directory = pending.pop()
        info = directory.stat()
        identity = info.st_dev, info.st_ino
        if identity in seen:
            continue
        seen.add(identity)
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_symlink() and inside(Path(entry.path), projects):
                    return True
                if directory == ordinary and entry.is_dir():
                    pending.append(Path(entry.path))
                elif links and entry.is_file():
                    info = entry.stat()
                    if (info.st_dev, info.st_ino) in links:
                        return True
    return False


def initialize(folder: Path) -> None:
    """Only a complete configuration is published by the portable initializer."""
    if not folder.exists():
        if not PORTABLE.is_dir():
            sys.exit("Run ./talk --local from a Flatshare checkout.")
        try:
            subprocess.run(
                [
                    sys.executable,
                    PORTABLE / "init.py",
                    folder,
                    "--interactive-reply-tokens",
                    str(REPLY),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as error:
            # Two talks can both see a missing folder. Only one publishes it.
            if not (folder / "gateway.toml").is_file():
                raise RuntimeError(error.stderr.strip()) from error
    private(folder)


def install(folder: Path) -> tuple[Path, Path, Path]:
    """Prepare a private node and return the engine's Python, the gateway and the model."""
    if shutil.which("cargo") is None:
        sys.exit("The local gateway needs Rust: https://rustup.rs")
    if not PORTABLE.is_dir():
        sys.exit("Run ./talk --local from a Flatshare checkout.")
    config = tomllib.loads((folder / "gateway.toml").read_text())
    upstream = config.get("upstream", "")
    if not upstream.startswith("unix:") or not fixed_engine(folder, upstream[5:]):
        sys.exit(f"Expected this node's own engine.sock in {folder}/gateway.toml")
    if not any(
        "unix" in entry and Path(entry["unix"]).resolve() == folder / "gateway.sock"
        for entry in config.get("listen", [])
    ):
        sys.exit(f"Expected this node's own gateway.sock in {folder}/gateway.toml")
    address = next((entry["tcp"] for entry in config.get("listen", []) if "tcp" in entry), "")
    try:
        socket.create_server(("127.0.0.1", loopback(address, binding=True))).close()
    except OSError as error:
        sys.exit(f"The gateway cannot listen on {address}: {error}. See {folder}/gateway.toml")
    engine = models.cache() / "engine"
    python = engine / "bin/python"
    weights = models.cache() / f"{REPO.split('/')[1]}-{REVISION[:12]}"
    with models.alone("engine.lock"):
        if not python.exists():
            print("Installing the engine, 2 GB, this once.", flush=True)
            subprocess.run(["uv", "venv", "-q", "--python", "3.12", engine], check=True)
        lock = PORTABLE / "requirements/metal.txt"
        subprocess.run(["uv", "pip", "sync", "-q", "--python", python, lock], check=True)
        if not weights.exists():
            print("Downloading the agent's model, 6 GB, this once.", flush=True)
            # End every writer before the cache lock is released, even if the talk was killed.
            previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
            try:
                hub.fetch([(REPO, REVISION, weights)])
            except (OSError, RuntimeError, ValueError) as error:
                print(f"Local model: {error}", file=sys.stderr, flush=True)
                os._exit(1)
            finally:
                signal.signal(signal.SIGTERM, previous)
    target = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
    build = ["cargo", "build", "-q", "--release", "--locked", "-p", "flatshare-gateway"]
    subprocess.run([*build, "--target-dir", target], check=True, cwd=ROOT)
    return python, target / "release/flatshare-gateway", weights


def engine_command(python: Path, folder: Path, weights: Path) -> list[str | Path]:
    return [
        python,
        PORTABLE / "serve.py",
        folder,
        weights,
        "--served-model-name",
        NAME,
        "--max-model-len",
        str(CONTEXT),
        "--kv-cache-memory",
        "4G",
        "--language-model-only",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--reasoning-parser",
        "qwen3",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--additional-config.make_room.hint_hold_ms",
        str(HOLD_MS),
    ]


def main() -> None:
    """The talk owns this session. Closing the control socket ends the whole group."""
    if os.getsid(0) != os.getpid():
        sys.exit("Start the local node with ./talk --local.")
    folder = Path(sys.argv[1])
    runs: dict[str, subprocess.Popen[bytes]] = {}
    ending = False

    def stop(*_: Any) -> None:
        raise SystemExit(0)

    def ends_with_the_talk() -> None:
        with contextlib.suppress(ConnectionResetError):
            os.read(0, 1)
        os.kill(os.getpid(), signal.SIGTERM)

    def finish(*_: Any) -> None:
        nonlocal ending
        ending = True

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, stop)
    threading.Thread(target=ends_with_the_talk, daemon=True).start()
    lock = None
    try:
        initialize(folder)
        lock = (folder / "talk.lock").open("a")
        # A concurrent first download has no readiness deadline. Wait for the
        # owner to open its socket, or take over if it left before it could.
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                owner = True
            except BlockingIOError:
                owner = False
            if (folder / "gateway.sock").is_socket():
                with (
                    contextlib.suppress(FileNotFoundError, ConnectionRefusedError),
                    contextlib.closing(Gateway(folder)) as listener,
                ):
                    listener.connect()
                    sys.exit(4)
            if owner:
                break
            time.sleep(0.5)
        python, gateway, weights = install(folder)
        # From here on a signal may arrive inside Popen. Record the child before
        # leaving, so that even that child will be waited for.
        signal.signal(signal.SIGTERM, finish)
        os.write(0, b"R")
        commands = {
            "gateway": [gateway, "--config", folder / "gateway.toml", "--no-reload"],
            "engine": engine_command(python, folder, weights),
        }
        for name, command in commands.items():
            if ending:
                return
            with (folder / f"{name}.log").open("ab") as log:
                runs[name] = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    env={
                        **os.environ,
                        "HF_HUB_OFFLINE": "1",
                        "TOKENIZERS_PARALLELISM": "false",
                        "FLATSHARE_ENGINE_EFFECTIVE": str(folder / "scheduler/effective.json"),
                    },
                )
        while not ending:
            for name, run in runs.items():
                if run.poll() is not None:
                    sys.exit(2 if name == "gateway" else 3)
            time.sleep(0.2)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # The gateway stops on SIGHUP. serve.py takes care of its own separate
        # process group, including when its control socket closes.
        os.killpg(0, signal.SIGTERM)
        for run in runs.values():
            try:
                run.wait(5)
            except subprocess.TimeoutExpired:
                run.kill()
                run.wait()
        if lock:
            lock.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Local node: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
