"""The guard of the GPUs that a soak loads (:class:`Guard`): the load stops while another's process holds one.

Each GPU node is checked by ``deploy/bin/node-report``, which lists the GPU's processes, each as the service's own or
another's, and gives the journal's new lines about the node's units (:class:`NodeGuard`). It runs on this host for its
own GPU (``local``), or over SSH at the target of the node's tunnel (``ssh``) or at ``ssh:TARGET``, with a key that may
run nothing else there (``deploy/authorize-guard.sh``).

The gateway places the calls and the sessions, so a soak cannot keep its load off one node: a pause stops all of it.
What is kept says whether a process is this user's or another's, never whose, and names a node in place of its target.
"""

from __future__ import annotations

import getpass
import json
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.host import Host, read_env

METHODS = ("ssh", "local", "off")
CHECK_TIMEOUT_S = 30.0
"""The longest a check may take: the SSH connection, nvidia-smi and the journal."""
OVERLAP_S = 5.0
"""How far back of the last check a check asks the node's journal from, since the hosts' clocks may differ."""
GUARD_KEY = Path(".ssh") / "flatshare_guard_ed25519"
"""The guard's SSH key under the home directory (deploy/authorize-guard.sh)."""
SSH_OPTIONS = (
    "-T",
    "-o", "BatchMode=yes",
    "-o", "IdentitiesOnly=yes",
    "-o", "ConnectTimeout=10",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "LogLevel=ERROR",
)  # fmt: skip
CLEAR_S = 300.0
"""How long every GPU must stay clear before a paused load resumes."""
BLIND_AFTER = 3
"""How many checks in a row may fail to tell before the load pauses."""


@dataclass(frozen=True)
class Check:
    """One check of a node's GPU: ``clear``, ``taken`` by another's process, or ``blind`` when it could not tell."""

    node: str
    verdict: str
    at: float
    processes: tuple[Mapping[str, Any], ...] = ()
    """The GPU's processes: ``whose`` (ours or other), ``pid``, ``owner`` (self or another), ``memory_mib``, ``name``."""
    error: str | None = None
    journal: tuple[Mapping[str, Any], ...] = ()
    """The journal's lines about the node's units since the check before: ``at``, ``unit``, ``message``, and for a
    failure the unit's ``own_lines``."""

    def record(self) -> dict[str, Any]:
        """The check's line of guard.jsonl."""
        found: dict[str, Any] = {
            "node": self.node,
            "verdict": self.verdict,
            "at": round(self.at, 3),
        }
        if self.processes:
            found["processes"] = [dict(p) for p in self.processes]
        if self.error is not None:
            found["error"] = self.error
        return found

    def others(self) -> str:
        """The other processes on the GPU, as text."""
        return ", ".join(
            f"pid {p['pid']} ({p['owner']}'s {p['name']}, {p['memory_mib']} MiB)"
            for p in self.processes
            if p["whose"] == "other"
        )


def parse_list(text: str, me: str) -> tuple[dict[str, Any], ...]:
    """The processes that ``gpu-guard --list`` printed, one a line, tab-separated; ``me`` is this user's name."""

    def number(cell: str) -> int | str:
        return int(cell) if cell.isdigit() else cell

    found = []
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) == 5 and fields[0] in ("ours", "other"):
            whose, pid, owner, memory, name = fields
            process = {"whose": whose, "pid": number(pid)}
            process["owner"] = "self" if owner == me else "another"
            found.append(process | {"memory_mib": number(memory), "name": name})
    return tuple(found)


Runner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass
class NodeGuard:
    """How one node's GPU is checked. ``command`` runs node-report there, or is None where the guard is off."""

    node: str
    method: str
    command: Sequence[str] | None
    hidden: tuple[str, ...] = ()
    """What nothing kept may carry, the SSH target: the node's name takes its place."""
    run: Runner = field(default=subprocess.run, repr=False)
    me: str = field(default_factory=getpass.getuser, repr=False)
    since: float | None = None
    """Where the next check reads the node's journal from; None reads nothing of it."""
    read: set[tuple[Any, ...]] = field(default_factory=set, repr=False)
    """The lines that the last check read, some of which the next one reads again."""

    def check(self, now: float | None = None) -> Check | None:
        """Check the GPU, and read the journal since the last check; None where the guard is off."""
        if self.command is None:
            return None
        at = time.time() if now is None else now
        since = [f"since={self.since:.3f}"] if self.since is not None else []
        try:
            done = self.run(
                [*self.command, *since],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=CHECK_TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return Check(self.node, "blind", at, error=self._hide(f"{type(exc).__name__}: {exc}"))

        def blind(said: str) -> str:
            last = (said.strip().splitlines() or [""])[-1]
            return self._hide(f"exit status {done.returncode}" + (f": {last}" if last else ""))

        try:
            report = json.loads(done.stdout)
            listed, said = str(report["gpu_guard"]["stdout"]), str(report["gpu_guard"]["stderr"])
        except (ValueError, KeyError, TypeError):  # SSH failed, or there is no node-report
            return Check(self.node, "blind", at, error=blind(done.stderr))
        journal = self._new_lines(report["journal"], at) if "journal" in report else ()
        processes = parse_list(listed, self.me)
        if done.returncode == 0:
            return Check(self.node, "clear", at, processes, journal=journal)
        if done.returncode == 1 and any(p["whose"] == "other" for p in processes):
            return Check(self.node, "taken", at, processes, journal=journal)
        return Check(self.node, "blind", at, processes, blind(said), journal)

    def _new_lines(self, lines: Any, at: float) -> tuple[dict[str, Any], ...]:
        """The report's journal lines that no check has read before; the next check starts a little before ``at``."""
        found = {}
        for line in lines if isinstance(lines, list) else []:
            if isinstance(line, dict) and isinstance(line.get("message"), str) and "at" in line:
                message = self._hide(line["message"])
                kept = {"at": line["at"], "unit": str(line.get("unit")), "message": message}
                key = tuple(kept.values())
                if isinstance(line.get("own_lines"), list):
                    kept["own_lines"] = [self._hide(str(text)) for text in line["own_lines"]]
                found[key] = kept
        new = tuple(line for key, line in found.items() if key not in self.read)
        self.read, self.since = set(found), at - OVERLAP_S
        return new

    def _hide(self, text: str) -> str:
        for secret in filter(None, self.hidden):
            text = text.replace(secret, f"{self.node}'s target")
        return text

    def record(self) -> dict[str, Any]:
        return {"node": self.node, "method": self.method}


def parse_guards(values: Iterable[str]) -> dict[str, str]:
    """The ``--guard NODE=METHOD`` values by node."""
    found: dict[str, str] = {}
    for value in values:
        node, _, method = value.partition("=")
        if not node or not (method in METHODS or method.startswith("ssh:")):
            raise E2Error(
                f"--guard {value!r} is not NODE=ssh, NODE=ssh:TARGET, NODE=local or NODE=off"
            )
        if node in found:
            raise E2Error(f"--guard names {node} twice")
        found[node] = method
    return found


def node_guard(node: str, method: str, host: Host, run: Runner = subprocess.run) -> NodeGuard:
    """The guard of ``node`` by ``method``, as this host reaches it."""
    if method == "off":
        return NodeGuard(node, "off", None, run=run)
    if method == "local":
        report = host.root / "src" / "deploy" / "bin" / "node-report"
        return NodeGuard(node, "local", ["python3", str(report)], run=run)
    target: str | None = method.removeprefix("ssh:") if method.startswith("ssh:") else None
    if target is None:
        env_file = host.config / f"tunnel-{node}.env"
        target = read_env(env_file).get("FLATSHARE_TUNNEL_TARGET") if env_file.exists() else None
        if not target:
            raise E2Error(
                f"the guard of {node} goes over SSH to its tunnel's target, and {env_file} names none "
                f"(FLATSHARE_TUNNEL_TARGET): pass --guard {node}=ssh:TARGET, or {node}=off"
            )
    key = host.home / GUARD_KEY
    if not key.exists():
        raise E2Error(
            f"no guard key {key}: deploy/authorize-guard.sh cyan {node}, from a workstation, makes it and lets it "
            f"run {node}'s node-report alone (or pass --guard {node}=off)"
        )
    hidden = (target, target.rpartition("@")[2])  # the longer first, since it holds the other
    return NodeGuard(node, "ssh", ["ssh", "-i", str(key), *SSH_OPTIONS, target], hidden, run)


class Guard:
    """Whether the load may run: not while a node's GPU is taken, nor once ``blind_after`` checks of it in a row could
    not tell, until it has been clear for ``clear_s``. Every check goes to guard.jsonl in ``out``, and the journal
    lines it read to units.jsonl."""

    def __init__(
        self,
        guards: Mapping[str, NodeGuard],
        out: Path,
        clear_s: float = CLEAR_S,
        blind_after: int = BLIND_AFTER,
    ) -> None:
        self.guards = dict(guards)
        self.out = out
        self.clear_s = clear_s
        self.blind_after = blind_after
        self.tripped: dict[str, str] = {}
        """Each node that holds the load back, and why."""
        self._blind = dict.fromkeys(self.guards, 0)
        """How many checks in a row could not tell."""
        self._clear_since: dict[str, float | None] = dict.fromkeys(self.guards)

    @property
    def paused(self) -> bool:
        return bool(self.tripped)

    def why(self) -> str:
        return "; ".join(f"{node}: {why}" for node, why in sorted(self.tripped.items()))

    def check(self, now: float | None = None) -> list[Check]:
        """Check every node whose guard is on."""
        checks = [c for g in self.guards.values() if (c := g.check(now)) is not None]
        for check in checks:
            with (self.out / "guard.jsonl").open("a") as file:
                file.write(json.dumps(check.record()) + "\n")
            if check.journal:
                with (self.out / "units.jsonl").open("a") as file:
                    for line in check.journal:
                        unit = f"{check.node}:{line['unit']}"
                        file.write(json.dumps({**line, "unit": unit}) + "\n")
        return checks

    def observe(self, checks: Iterable[Check]) -> list[dict[str, Any]]:
        """Take the checks in, and return the events they make: ``guard_taken`` or ``guard_blind`` when a node starts
        to hold the load back, ``guard_clear`` when it no longer does, and ``guard_failed`` for the first of several
        checks in a row that could not tell."""
        events: list[dict[str, Any]] = []
        for check in checks:
            node, held = check.node, check.node in self.tripped
            if check.verdict != "blind":
                self._blind[node] = 0
            if check.verdict != "clear":
                self._clear_since[node] = None
            if check.verdict == "taken":
                if not held:
                    events.append({"event": "guard_taken"} | check.record())
                self.tripped[node] = f"its GPU is in use by {check.others()}"
            elif check.verdict == "blind":
                self._blind[node] = blind = self._blind[node] + 1
                if blind == 1:
                    events.append({"event": "guard_failed"} | check.record())
                if blind >= self.blind_after and not held:
                    events.append({"event": "guard_blind", "checks": blind} | check.record())
                    self.tripped[node] = f"its GPU could not be read {blind} times in a row"
            elif held:
                since = self._clear_since[node]
                if since is None:
                    since = self._clear_since[node] = check.at
                if (clear_s := check.at - since) >= self.clear_s:
                    del self.tripped[node]
                    events.append(
                        {"event": "guard_clear", "clear_s": round(clear_s, 1)} | check.record()
                    )
        return events
