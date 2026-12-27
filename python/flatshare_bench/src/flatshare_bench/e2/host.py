"""The control host, as a run or a soak finds it: its settings (:class:`Host`), the GPU nodes it reaches
(:class:`Node`), its user units (:class:`Systemd`), and the lock that lets one run, soak or drill use it at a time
(:func:`exclusive`). What a run changes on it is in :mod:`.configure`."""

from __future__ import annotations

import contextlib
import fcntl
import math
import os
import re
import shlex
import subprocess
import sys
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.transport import UNIX, runtime_socket

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
"""The replay's configuration, in the source tree, which the package is installed from as editable."""
HOST_FILE = Path(".config") / "flatshare" / "e2-host.toml"
"""Where a host sets :class:`Host`'s fields, under its home directory. The reference control host has none."""
GATEWAY = "flatshare-gateway"
WORKER = "flatshare-voice-worker"
NODE_NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")
"""A GPU node's name: the first label of its host's, which unit, file and socket names carry."""


@dataclass(frozen=True)
class Host:
    """The control host's settings, by default the reference one's (ops/RUNBOOK.md), and how its tools run there."""

    home: Path = field(default_factory=Path.home)
    gateway_url: str = "http://127.0.0.1:18080"
    """The gateway's TCP port, where the agents come in with their tenant's key."""
    gateway_socket: str = field(default_factory=lambda: runtime_socket("gateway.sock"))
    """The gateway's own socket, which answers this user without a key."""
    engine_url: str = ""
    """The engine's address on a single host, which runs it itself. Any other reaches its nodes' by their tunnels."""
    aiperf_cores: str = "16-23"
    caller_cores: str = "24-31"
    profile: str = "rtx-5060-ti"
    """The GPU node's hardware profile (deploy/profiles), whose engine settings a run expects."""
    preflight: str = ""
    """A single host's preflight.json (deploy/a100/host.py), whose findings each run's record keeps."""
    node: str = "phastform"
    """The GPU node a run measures on unless it names another; ``localhost`` on a single host."""

    @classmethod
    def load(cls, home: Path | None = None) -> Host:
        """The host's settings: the defaults, and the fields its HOST_FILE sets, if it has one."""
        home = home or Path.home()
        path = home / HOST_FILE
        if not path.exists():
            return cls(home=home)
        table = read_toml(path)
        names = [f.name for f in fields(cls) if f.name != "home"]
        if unknown := sorted(set(table) - set(names)):
            raise E2Error(f"{path} sets {', '.join(unknown)}; a host sets {', '.join(names)}")
        if wrong := sorted(key for key, value in table.items() if not isinstance(value, str)):
            raise E2Error(f"{path}: {', '.join(wrong)} must be strings")
        if "node" in table and not NODE_NAME.fullmatch(table["node"]):
            raise E2Error(f"{path}: node {table['node']!r} is not a GPU node's name")
        return cls(home=home, **table)

    def node_for(self, name: str | None = None) -> Node:
        """GPU node ``name``, by default the host's own, as a run reaches it from here."""
        name = name or self.node
        if not NODE_NAME.fullmatch(name):
            raise E2Error(f"{name!r} is not a GPU node's name")
        if name != self.node and self.engine_url:
            raise E2Error(f"this host runs {self.node}'s engine itself: it cannot measure {name}")
        engine = self.engine_url or runtime_socket(f"{name}-engine.sock")
        return Node(name, engine, own=name == self.node)

    @property
    def root(self) -> Path:
        return self.home / "flatshare"

    @property
    def config(self) -> Path:
        return self.home / ".config" / "flatshare"

    @property
    def units(self) -> Path:
        return self.home / ".config" / "systemd" / "user"

    def aiperf(self) -> list[str]:
        """The command that starts AIPerf, from this environment, on the load generators' cores."""
        aiperf = Path(sys.executable).with_name("aiperf")
        config = CONFIGS / "agentic_replay.yaml"
        return ["taskset", "-c", self.aiperf_cores, str(aiperf), "profile", "--config", str(config)]

    def callers(self, command: str) -> list[str]:
        """``flatshare-voice COMMAND``, the callers, in the voice plane's network namespace on their own cores."""
        voicenet = self.root / "src" / "deploy" / "bin" / "in-voicenet"
        flatshare_voice = self.root / "venvs" / "voice" / "bin" / "flatshare-voice"
        return ["taskset", "-c", self.caller_cores, str(voicenet), str(flatshare_voice), command]


@dataclass(frozen=True)
class Node:
    """The GPU node a run measures on, as the control host reaches it (:meth:`Host.node_for`)."""

    name: str
    engine_url: str
    own: bool
    """Whether it is the host's own, which its units reach already."""

    def socket(self, server: str) -> str:
        """The path of the node's tunnel socket for ``server``: engine, stt or tts."""
        return runtime_socket(f"{self.name}-{server}.sock").removeprefix(UNIX)

    @property
    def tunnel(self) -> str:
        """The unit that serves the node's sockets here."""
        return f"flatshare-tunnel@{self.name}.service"


class Systemd:
    """The host's user units, through ``systemctl --user`` and ``journalctl --user``."""

    def __call__(self, *args: str) -> str:
        """The output of ``systemctl --user ARGS``; its failure is an error with its message."""
        done = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)
        if done.returncode:
            reason = done.stderr.strip() or f"exit status {done.returncode}"
            raise E2Error(f"systemctl --user {' '.join(args)}: {reason}")
        return done.stdout

    def active(self, unit: str) -> bool:
        return subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0

    def environment(self, unit: str) -> dict[str, str]:
        """The variables that ``unit``'s ``Environment=`` lines set."""
        env = {}
        for assignment in shlex.split(self("show", unit, "--property=Environment", "--value")):
            name, _, value = assignment.partition("=")
            env[name] = value
        return env

    def journal(self, unit: str, since: float, until: float | None = None) -> str:
        command = ["journalctl", "--user", "--unit", unit, "--since", f"@{int(since)}", "-o", "cat"]
        if until is not None:
            command += ["--until", f"@{math.ceil(until)}"]
        return subprocess.run(command, capture_output=True, text=True).stdout


@contextlib.contextmanager
def exclusive(host: Host) -> Iterator[None]:
    """Hold the host's lock, whose file names the holder's pid."""
    path = host.root / "runs" / ".flatshare-bench-e2.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Opened to append: "w" would empty the holder's pid before the lock is even tried.
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise E2Error(f"another flatshare-bench e2 run or reset holds {path}") from None
        lock.truncate(0)
        lock.write(f"{os.getpid()}\n")
        lock.flush()
        yield


def read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise E2Error(f"{path}: {exc}") from None


def read_env(path: Path) -> dict[str, str]:
    """The ``NAME=value`` lines of a shell environment file (``export`` and quotes allowed)."""
    env = {}
    for line in path.read_text().splitlines():
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if not sep or name.startswith("#"):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        env[name.strip()] = value
    return env


def agents_key(host: Host) -> str:
    """The key of the agents' tenant at the gateway."""
    keys = host.config / "gateway-keys.env"
    key = read_env(keys).get("FLATSHARE_GATEWAY_AGENTS_KEY") if keys.exists() else None
    if not key:
        raise E2Error(f"{keys} has no FLATSHARE_GATEWAY_AGENTS_KEY, the agents tenant's key")
    return key


SECRETS = frozenset({"keys_sha256", "api_key", "admin_api_key", "hf_token"})
"""The settings of the gateway and the engines that hold a credential or its digest."""


def redacted(config: Any) -> Any:
    """A configuration as a record keeps it: of each credential, only that it is set."""
    if isinstance(config, Mapping):
        return {
            k: (["<redacted>"] * len(v) if isinstance(v, list) else "<redacted>")
            if k in SECRETS and v
            else redacted(v)
            for k, v in config.items()
        }
    if isinstance(config, list):
        return [redacted(v) for v in config]
    return config
