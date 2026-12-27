"""A run's directory, for the evaluation's runs and the soaks: its record (:class:`RunRecord`), written again at each
step so that a run that dies keeps its state, its log, and what ran (:func:`versions`)."""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import orjson

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.host import NODE_NAME, Host
from flatshare_bench.e2.tools import kill_left, tool_scope

PYPROJECT = Path(__file__).resolve().parents[3] / "pyproject.toml"
_SOURCE = re.compile(rf"({NODE_NAME.pattern})=([A-Za-z0-9._+-]*)")
"""A GPU node and its deployed revision, as ``git describe`` writes one, or nothing."""


def write_json(path: Path, data: Any) -> None:
    path.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2) + b"\n")


def replace_text(path: Path, text: str) -> None:
    """Write ``path`` whole: whoever reads it meanwhile, or after a run that died, finds the old text or the new."""
    staged = path.with_name(f".{path.name}.new")
    staged.write_text(text)
    staged.replace(path)


def fresh(out: Path, record: str, what: str) -> None:
    """Make ``out`` the directory of a new ``what``, whose record is the file ``record``. One that holds a complete
    record is refused, an incomplete one is moved aside to ``out.incomplete-TIME``, and anything else is refused."""
    path = out / record
    if path.exists():
        with contextlib.suppress(ValueError):  # cut short, so not complete
            if json.loads(path.read_text()).get("status") == "complete":
                raise E2Error(f"{out} holds a complete {what}, which is never written over")
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        out.rename(out.with_name(f"{out.name}.incomplete-{stamp}"))
    elif out.exists() and any(out.iterdir()):
        raise E2Error(f"{out} is not empty and holds no {what}")
    out.mkdir(parents=True, exist_ok=True)


class RunRecord:
    """A run's record at ``path`` (run.json) and its log beside it (run.log)."""

    STAMP = "%H:%M:%SZ"

    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self.path = path
        self.log = path.with_suffix(".log")
        self.data = data
        self.write()

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.write()

    def write(self) -> None:
        write_json(self.path, self.data)

    def say(self, message: str) -> None:
        line = f"[{time.strftime(self.STAMP, time.gmtime())}] {message}"
        with self.log.open("a") as log:
            log.write(line + "\n")
        # A run goes on when the ssh session that started it closes; the log keeps every line.
        with contextlib.suppress(OSError):
            print(line, file=sys.stderr, flush=True)

    def fail(self, exc: BaseException) -> None:
        error = str(exc) if isinstance(exc, E2Error) else f"{type(exc).__name__}: {exc}"
        self.data |= {"status": "failed", "error": error, "finished": time.time()}
        self.write()
        self.say(f"failed: {error}")

    def finish(self, **more: Any) -> None:
        self.data |= {"status": "complete", **more, "finished": time.time()}
        self.write()

    def end_leftovers(self, host: Host) -> None:
        """End what a run that was killed left running. Under the host's lock no other run's programs are alive."""
        if leftovers := kill_left(tool_scope(host)):
            self["leftovers_killed"] = leftovers
            self.say(f"killed {len(leftovers)} processes left by an earlier run: {leftovers}")


def versions(host: Host, gpu_source: Mapping[str, str | None] | None) -> dict[str, Any]:
    """What runs: the commit deployed on the control host and those of the GPU nodes, where given, and the tools'
    versions."""
    deployed = host.root / "src" / "DEPLOYED"  # deploy/deploy.sh writes it
    gateway = host.root / "bin" / "flatshare-gateway"
    gateway_version = aiperf = None
    if gateway.exists():
        with contextlib.suppress(OSError):
            shown = subprocess.run([gateway, "--version"], capture_output=True, text=True)
            gateway_version = shown.stdout.strip() or None
    with contextlib.suppress(metadata.PackageNotFoundError):
        aiperf = metadata.version("aiperf")
    return {
        "source": deployed.read_text().strip() if deployed.exists() else None,
        "gpu_source": None if gpu_source is None else dict(gpu_source),
        "flatshare_bench": metadata.version("flatshare-bench"),
        "aiperf": aiperf,
        "flatshare_gateway": gateway_version,
    }


def gpu_sources(values: Sequence[str]) -> dict[str, str | None] | None:
    """The ``--gpu-source NODE=REVISION`` values by node, an empty revision None; None without any."""
    sources: dict[str, str | None] = {}
    for value in values:
        if not (match := _SOURCE.fullmatch(value)):
            raise E2Error(f"--gpu-source {value!r} is not NODE=REVISION")
        node, revision = match.groups()
        if node in sources:
            raise E2Error(f"--gpu-source names {node} twice")
        sources[node] = revision or None
    return sources or None


def stale_install(pyproject: Path = PYPROJECT) -> str | None:
    """Why the installed version is not the source's, or None. An editable install runs the source tree but keeps the
    version of its install, which run.json records, until its environment is synced again."""
    if not pyproject.exists():
        return None
    source = tomllib.loads(pyproject.read_text())["project"]["version"]
    if (installed := metadata.version("flatshare-bench")) != source:
        return (
            f"flatshare-bench's venv was installed at version {installed} and its source is {source}: sync "
            "the venv (deploy/cyan/bootstrap.sh) so that run.json names the version that runs"
        )
    return None
