"""What a soak checks before it starts (:func:`check_service`). It changes nothing on the control host, so it refuses
one that does not serve as it would for real callers, and a GPU that is in use."""

from __future__ import annotations

import contextlib
import json
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from flatshare_bench.e2.arm import E2Error, flag_values
from flatshare_bench.e2.configure import drop_ins_left
from flatshare_bench.e2.engine import profile_flags
from flatshare_bench.e2.host import WORKER, Host, Systemd, agents_key, read_env, read_toml, redacted
from flatshare_bench.e2.replay import corpus
from flatshare_bench.soak.guard import Guard, Runner, node_guard
from flatshare_bench.soak.options import SoakOptions
from flatshare_bench.transport import UNIX, client, runtime_socket, socket_path

STALE_S = 5.0
"""An older status is not from a running worker, which writes one every second."""
WORKER_SETTINGS = (
    "FLATSHARE_VOICE_MODE",
    "FLATSHARE_AUDIO",
    "FLATSHARE_TURN_DETECTION",
    "FLATSHARE_PREEMPTIVE_GENERATION",
    "FLATSHARE_EVENTS",
    "FLATSHARE_NODE_BINDING",
    "FLATSHARE_LLM_UDS",
    "FLATSHARE_SERVING_PROFILE",
    "FLATSHARE_VOICE_STATUS",
    "FLATSHARE_IDLE_PROCESSES",
)
"""The voice worker's settings that a soak's record keeps."""
STATUS_KEYS = (
    "mode",
    "max_calls",
    "active_calls",
    "admitting",
    "reason",
    "refused",
    "audio",
    "turn_detection",
    "endpointing_min_delay",
    "endpointing_max_delay_s",
    "vad_min_silence",
    "node_binding",
    "profile",
)


@dataclass(frozen=True)
class Service:
    """The service that a soak loads, as it was found."""

    status_file: Path
    """Where the voice worker writes its status."""
    nodes: list[str]
    """The GPU nodes behind the gateway."""
    with_nodes: bool
    """Whether the gateway knows them by name (``[[nodes]]``)."""
    model: str
    guard: Guard
    hidden: list[str]
    """The SSH targets of the tunnels, which nothing that a soak keeps may carry."""
    record: dict[str, Any]
    """What soak.json keeps of it, in ``serving``."""


def check_service(
    options: SoakOptions,
    host: Host,
    systemd: Systemd,
    out: Path,
    say: Callable[[str], None],
    run: Runner = subprocess.run,
) -> Service:
    """Check the service and return it; an E2Error says what is wrong. The guard's first checks go into ``out``, and
    ``run`` runs their commands."""
    began = time.time()
    env = systemd.environment(WORKER)
    _check_units(host, env)
    status_file = Path(
        env.get("FLATSHARE_VOICE_STATUS") or runtime_socket("voice-worker.json").removeprefix(UNIX)
    )
    status = _fresh_status(status_file)
    config = read_toml(host.config / "gateway.toml")
    nodes, with_nodes = gateway_nodes(config)
    _check_ready(host)
    profile = _serving_profile(env)
    model = options.model or (profile or {}).get("model")
    model = model or flag_values(profile_flags(host.profile))["--model"]
    _check_model(host, model)
    _check_corpora(options, host)
    guard = _guard(options, host, nodes, out, run, began)
    checks = guard.check()
    for check in checks:
        if check.verdict == "taken":
            raise E2Error(
                f"{check.node}'s GPU is in use by {check.others()}, which is not the service's: a soak does not "
                "start beside another's work"
            )
        if check.verdict == "blind":
            raise E2Error(
                f"the guard cannot read {check.node}'s GPU ({check.error}): authorize the guard key from a "
                f"workstation (deploy/authorize-guard.sh cyan {check.node}), or pass --guard {check.node}=off"
            )
    if unguarded := [node for node, g in guard.guards.items() if g.method == "off"]:
        say(f"no guard on {', '.join(unguarded)} (--guard NODE=off): its GPU is not checked")
    if (env.get("FLATSHARE_AUDIO") or status.get("audio")) == "microphone":
        say(
            "the worker runs the microphone configuration (the end-of-turn model, LiveKit's AEC warm-up): the "
            "synthetic callers' V2V holds its endpointing, and their SLO's reference must be a voice-alone soak "
            "of the same configuration"
        )
    record = {
        "worker": {key: env[key] for key in WORKER_SETTINGS if key in env},
        "worker_status": status,
        "serving_profile": profile,
        "gateway": redacted(config),
        "nodes": nodes,
        "with_nodes": with_nodes,
        "model": model,
        "guards": [g.record() for g in guard.guards.values()],
        "first_checks": [check.record() for check in checks],
    }
    return Service(status_file, nodes, with_nodes, model, guard, _tunnel_targets(host), record)


def _check_units(host: Host, env: Mapping[str, str]) -> None:
    """Refuse a voice worker in bench mode, and units that an evaluation's run has left changed."""
    if (mode := env.get("FLATSHARE_VOICE_MODE", "bench")) != "serve":
        raise E2Error(
            f"{WORKER} runs {mode} mode, and a soak measures the serving path, whose admission refuses calls "
            "past the serving profile's: link deploy/cyan/variants/serve (ops/RUNBOOK.md, The voice plane)"
        )
    if left := [f"{path.parent.name}/{path.name}" for path in drop_ins_left(host)]:
        raise E2Error(
            f"an evaluation's run left its drop-ins in the units ({', '.join(left)}), so the host does not serve "
            "as deployed: flatshare-bench e2 reset removes them"
        )


def _fresh_status(path: Path) -> dict[str, Any]:
    """The voice worker's status, from a worker that runs."""
    status = read_worker_status(path)
    if status is None or status["age_s"] is None or status["age_s"] > STALE_S:
        why = "has none" if status is None else f"its last is {status['age_s']} s old"
        raise E2Error(
            f"in serve mode the voice worker writes its status to {path} every second, and it {why}: "
            f"is {WORKER} running?"
        )
    return status


def read_worker_status(path: Path, now: float | None = None) -> dict[str, Any] | None:
    """The voice worker's status file with its age in seconds, ``age_s``; None when there is none to read."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    updated, now = data.get("updated"), time.time() if now is None else now
    age = round(now - updated, 1) if isinstance(updated, (int, float)) else None
    return {key: data.get(key) for key in STATUS_KEYS} | {"age_s": age}


def gateway_nodes(config: Mapping[str, Any]) -> tuple[list[str], bool]:
    """The GPU nodes behind a gateway, and whether it knows them by name: its ``[[nodes]]``, or the one whose tunnel's
    socket (``NAME-engine.sock``) is its upstream, or ``localhost`` on a single host."""
    if "nodes" in config:
        return [str(node["name"]) for node in config["nodes"]], True
    upstream = str(config.get("upstream", ""))
    path = socket_path(upstream) if upstream.startswith(UNIX) else None
    name, tunnel, _ = Path(path or "").name.partition("-engine.sock")
    return [name if tunnel else "localhost"], False


def _get(host: Host, path: str) -> httpx.Response:
    try:
        with client(host.gateway_socket, timeout=10.0) as http:
            return http.get(path)
    except httpx.HTTPError as exc:
        raise E2Error(f"GET {path} on the gateway's socket {host.gateway_socket}: {exc}") from None


def _check_ready(host: Host) -> None:
    ready = _get(host, "/ready")
    if ready.status_code != 200:
        raise E2Error(
            f"the gateway's /ready answered {ready.status_code} ({ready.text.strip()[:120]}): a soak needs a "
            "service that is up"
        )


def _check_model(host: Host, model: str) -> None:
    answer = _get(host, "/v1/models")
    served: list[Any] = []
    if answer.status_code == 200:
        with contextlib.suppress(ValueError, AttributeError, TypeError):
            served = [m.get("id") for m in answer.json().get("data", [])]
    if model not in served:
        raise E2Error(
            f"the gateway serves {', '.join(map(str, served)) or 'no model'} (/v1/models: HTTP "
            f"{answer.status_code}), and the soak's agents ask for {model}: pass --model"
        )


def _check_corpora(options: SoakOptions, host: Host) -> None:
    callers = host.root / "data" / "callers"
    if not (callers / "manifest.json").is_file():
        raise E2Error(
            f"no callers' corpus at {callers} (flatshare-voice render-callers writes one)"
        )
    if options.agents_sessions:
        corpus(host, options.agents_data)
        agents_key(host)


def _serving_profile(env: Mapping[str, str]) -> dict[str, Any] | None:
    """What the record keeps of the serving profile that the worker runs (its serving.json)."""
    if not (path := env.get("FLATSHARE_SERVING_PROFILE")):
        return None
    try:
        profile = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise E2Error(f"the worker's serving profile {path}: {exc}") from None
    engine = profile.get("engine") or {}
    return {
        "profile": profile.get("profile"),
        "node": profile.get("node"),
        "variant": profile.get("variant"),
        "model": (engine.get("model") or {}).get("model"),
        "scheduler": engine.get("scheduler"),
        "make_room": engine.get("make_room"),
        "voice": profile.get("voice"),
    }


def _guard(
    options: SoakOptions, host: Host, nodes: list[str], out: Path, run: Runner, since: float
) -> Guard:
    """The guard of every node, reading the nodes' journals from ``since``."""
    if unknown := sorted(set(options.guards) - set(nodes)):
        raise E2Error(
            f"--guard names {', '.join(unknown)}, and the gateway fronts {', '.join(nodes)}"
        )
    guards = {}
    for node in nodes:
        method = options.guards.get(node, "local" if node == "localhost" else "ssh")
        guards[node] = node_guard(node, method, host, run)
        guards[node].since = since
    return Guard(guards, out, options.guard_clear_s, options.guard_blind_after)


def _tunnel_targets(host: Host) -> list[str]:
    """The tunnels' SSH targets and the hosts in them, the longest first."""
    found: set[str] = set()
    for path in host.config.glob("tunnel-*.env"):
        with contextlib.suppress(OSError):
            if target := read_env(path).get("FLATSHARE_TUNNEL_TARGET"):
                found |= {target, target.rpartition("@")[2]}
    return sorted(found, key=len, reverse=True)
