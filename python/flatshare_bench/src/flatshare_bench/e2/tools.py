"""The programs a run starts, AIPerf and the callers, and how a run waits for things.

Each program runs in a process group of its own (:class:`Process`), so that stopping it reaches everything it started.
A run that was killed leaves its programs behind, and the next one ends them first (:func:`kill_left`): each group is
named in a file until it is stopped, and each process carries a mark in its environment.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from flatshare_bench.e2.arm import E2Error

if TYPE_CHECKING:
    from flatshare_bench.e2.host import Host

POLL_S = 1.0
"""How often a run looks at what it waits for."""
TOOL_MARK = "FLATSHARE_E2_TOOL"
"""The environment variable that marks a program and its children: ``SCOPE/PID-NS``, the run's scope, its pid and the
program's start."""
TOOLS = ".flatshare-bench-e2-tools"
"""The directory in the scope with a file for each running program, named by its process group and holding its leader's
start and cgroup. AIPerf's services blank their environment, and the mark in it, but stay in its process group."""
NEEDS_WAITID = "a run needs os.waitid, to watch its tools without reaping them: Linux, or macOS from Python 3.13"


def until(done: Callable[[], bool], timeout: float, message: str) -> None:
    """Return once ``done()``; past ``timeout`` seconds raise an E2Error that says ``message``."""
    deadline = time.monotonic() + timeout
    while not done():
        if time.monotonic() > deadline:
            raise E2Error(message)
        time.sleep(POLL_S)


def pause(at_most: float = math.inf) -> None:
    """Wait before looking again: POLL_S, or ``at_most`` seconds if that is less."""
    time.sleep(min(POLL_S, at_most))


class Process:
    """A program in its own process group, its output in ``log``. ``scope`` is :func:`tool_scope`'s."""

    def __init__(
        self, name: str, command: Sequence[str], log: Path, env: Mapping[str, str], scope: str
    ) -> None:
        self.name = name
        self.log = log
        self.scope = scope
        self.mark = f"{scope}/{os.getpid()}-{time.monotonic_ns()}"
        # Made before the tool starts: a scope where its group cannot be named starts none.
        tools = Path(scope) / TOOLS
        tools.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as out:
            self.popen = subprocess.Popen(
                list(command),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=dict(env) | {TOOL_MARK: self.mark},
                start_new_session=True,
            )
        self.status: int | None = None
        pid = self.popen.pid
        self.record = tools / str(pid)
        try:
            self.record.write_text(f"{_started(pid) or ''}\n{_cgroup(pid) or ''}")
        except BaseException:
            # Nothing would stop a tool that neither a Process nor a record names.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
            self.popen.wait()
            raise

    def exited(self) -> bool:
        """Whether the tool has exited, without reaping it: its group id stays taken until stop()."""
        if self.status is not None:
            return True
        flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
        return os.waitid(os.P_PID, self.popen.pid, flags) is not None

    def stop(self, grace: float = 0.0) -> int:
        """Interrupt the tool if it still runs, give it ``grace`` seconds to finish, kill what is left of its process
        group and return its exit status."""
        if self.status is None:
            pid = self.popen.pid
            if not self.exited():
                os.kill(pid, signal.SIGINT)
                deadline = time.monotonic() + grace
                while not self.exited() and time.monotonic() < deadline:
                    time.sleep(POLL_S / 5)
            # A group with nothing left but its exited leader answers ESRCH (Linux) or EPERM (macOS).
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
            kill_marked(self.scope, self.mark)
            self.status = self.popen.wait()
            self.record.unlink(missing_ok=True)
        return self.status

    def tail(self) -> str:
        """The end of its log."""
        return "\n".join(self.log.read_text(errors="replace").splitlines()[-15:])

    def failure(self, what: str) -> E2Error:
        """Stop the tool, and return an error with its exit status and the end of its log."""
        tail = self.tail()
        return E2Error(f"{self.name} {what} (exit status {self.stop()}); {self.log}:\n{tail}")


def tool_scope(host: Host) -> str:
    """What the tools of runs under one lock share: the root whose ``runs/`` holds that lock. A run ends what an
    earlier one of its scope left, and touches nothing of a run under another root."""
    return str(host.root)


def kill_left(scope: str) -> list[int]:
    """Kill what tools of ``scope`` left running and return the pids. It reads ``/proc``, so it finds none off Linux.

    For each process group named in ``TOOLS`` during this boot: all of it when its leader is the one named there, and
    of a group whose leader is gone only the processes that read as a tool's (:func:`_titled`), since its number may
    have been given to another's group. Then each process that carries a mark of the scope.
    """
    killed = []
    tools, boot = Path(scope) / TOOLS, _boot()
    for record in sorted(tools.glob("[0-9]*")) if tools.is_dir() else []:
        if not re.fullmatch("[1-9][0-9]*", record.name):
            continue  # not a record: Process names each by its tool's pid
        pgid = int(record.name)
        started, _, cgroup = record.read_text().partition("\n")
        # An empty record (off Linux, or a write cut short) names nothing.
        if boot and started.startswith(f"{boot}/"):
            leader = _started(pgid)
            if leader == started:
                members = _members(pgid)
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pgid, signal.SIGKILL)
                    killed += members
            elif leader is None:
                for pid in _members(pgid):
                    if _titled(pid, cgroup):
                        with contextlib.suppress(ProcessLookupError, PermissionError):
                            os.kill(pid, signal.SIGKILL)
                            killed.append(pid)
        record.unlink(missing_ok=True)
    return killed + [pid for pid in kill_marked(scope) if pid not in killed]


def kill_marked(scope: str, mark: str | None = None) -> list[int]:
    """Kill the processes whose environment carries a mark of ``scope`` (only ``mark``, when given), which reaches
    the ones that left their group, and return their pids."""
    killed = []
    for environ in Path("/proc").glob("[0-9]*/environ"):
        try:
            variables = environ.read_bytes().split(b"\0")
        except OSError:  # another user's process, or one that just exited
            continue
        marks = [v.split(b"=", 1)[1] for v in variables if v.startswith(f"{TOOL_MARK}=".encode())]
        ours = marks and marks[0].rsplit(b"/", 1)[0] == scope.encode()
        if ours and (mark is None or marks[0] == mark.encode()):
            pid = int(environ.parent.name)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
    return killed


def _boot() -> str | None:
    """The id of this boot; None off Linux."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def _started(pid: int) -> str | None:
    """When process ``pid`` started: the boot's id and the clock ticks since (the 22nd field of its stat), which a
    later process of the same number does not share. None off Linux, or once it is gone."""
    try:
        # Bytes: the kernel keeps 15 bytes of a name, which may end inside a character.
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    boot = _boot()
    return f"{boot}/{int(stat.rsplit(b') ', 1)[1].split()[19])}" if boot else None


def _cgroup(pid: int) -> str | None:
    """Process ``pid``'s cgroups, which its children inherit; None off Linux, or once it is gone."""
    try:
        return Path(f"/proc/{pid}/cgroup").read_text()
    except OSError:
        return None


def _members(pgid: int) -> list[int]:
    """The processes of group ``pgid`` (the 5th field of their stat)."""
    members = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, IndexError, ValueError):
            if int(stat.read_bytes().rsplit(b") ", 1)[1].split()[2]) == pgid:
                members.append(int(stat.parent.name))
    return members


def _titled(pid: int, cgroup: str) -> bool:
    """Whether process ``pid`` reads as a service of AIPerf that started in ``cgroup``: its environment blank, as a
    title set over it leaves it, and in that cgroup. vLLM's engine core reads blank too, in a cgroup of its unit's."""
    try:
        environ = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:  # another user's process, one that is not dumpable, or a zombie
        return False
    return not environ.strip(b"\0") and _cgroup(pid) == cgroup
