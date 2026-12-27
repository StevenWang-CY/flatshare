"""A configuration's file, one of ``benchmarks/e2/arms`` (:func:`load_arm`): the calls, the agents beside them, the
gateway's settings and the engine the GPU node runs. The run is named after the file."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

AGENTS_WINDOW_S = 355.0
"""How long a run without calls is measured unless its file says otherwise: about as long as two callers' calls take."""
_WORD = re.compile(r"[A-Za-z0-9._:/=,+-]+")
"""An engine flag travels through ssh and a systemd environment line, so each is one plain word."""


class E2Error(Exception):
    """A failure that the tools foresee: a run that cannot be measured as asked. The command prints it as one line."""


@dataclass(frozen=True)
class Voice:
    """``[voice]``: the calls, and what the voice worker sends. Without callers the agents are measured alone."""

    callers: int = 2
    turns: int = 25
    barge_in: float = 0.25
    """The share of turns on which the caller interrupts the reply."""
    seed: int = 0
    warmup_turns: int = 0
    """Turns that open each call and are not measured."""
    preemptive_generation: bool = True
    """LiveKit's preemptive generation: the reply is requested at the final transcript, before the turn has ended."""
    turn_hints: bool = False
    """Each turn announced to the engine as the caller stops speaking, for an engine that holds prefill back for it."""
    events: bool = True
    """The course of the call sent to the gateway."""


@dataclass(frozen=True)
class Agents:
    """``[agents]``: the replay beside the calls. No sessions is voice alone."""

    sessions: int = 0
    """Sessions that AIPerf keeps running, each with its subagents."""
    think_cap: float = 120.0
    """The longest pause between two turns, in seconds."""
    warmup: float = 60.0
    """Seconds of replay before the first call."""
    data: str = "weka-x32"
    """A corpus that ``scale-traces`` wrote, under ~/flatshare/data."""
    seed: int = 11
    window_s: float = 0.0
    """How long a run without calls is measured, in seconds. A run with calls is measured over them and sets none."""


@dataclass(frozen=True)
class Engine:
    """``[engine]``: what the GPU node runs, as ``variant.sh use`` takes it."""

    variant: str = "frozen"
    """A directory of deploy/phastform/variants, or ``frozen`` for the baseline."""
    flags: tuple[str, ...] = ()
    """Flags at the end of the engine's command line, where they beat its configuration and the variant's."""

    def __str__(self) -> str:
        return " ".join([self.variant, *self.flags])


@dataclass(frozen=True)
class Arm:
    name: str
    label: str
    voice: Voice = Voice()
    agents: Agents = Agents()
    gateway: Mapping[str, Any] = field(default_factory=dict)
    """Merged into the host's gateway.toml."""
    engine: Engine = Engine()
    router: str | None = None
    """``smg``: start that router, which the ``[gateway]`` table points the gateway at."""
    arm: str = ""
    """The number that the configurations of the older records have. Their reports group by it."""


_REQUIRED = object()


class _Table:
    """One table of the file, read key by key; whatever is left over is a misspelling."""

    def __init__(self, table: Mapping[str, Any], where: str) -> None:
        self.rest = dict(table)
        self.where = where

    def get(self, key: str, kind: type | tuple[type, ...], default: Any = _REQUIRED) -> Any:
        if key not in self.rest:
            if default is _REQUIRED:
                raise E2Error(f"{self.where}: {key} is required")
            return default
        value = self.rest.pop(key)
        kinds = kind if isinstance(kind, tuple) else (kind,)
        if float in kinds and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if not isinstance(value, kinds) or (isinstance(value, bool) and bool not in kinds):
            expected = " or ".join(k.__name__ for k in kinds)
            raise E2Error(f"{self.where}: {key} must be {expected}, not {value!r}")
        return value

    def done(self) -> None:
        if self.rest:
            raise E2Error(f"{self.where}: unknown key(s): {', '.join(sorted(self.rest))}")


def _section[T](top: _Table, name: str, cls: type[T]) -> T:
    """A table of settings, each of the type of its default."""
    table = _Table(top.get(name, dict, {}), f"{top.where} [{name}]")
    defaults = cls()
    values = {
        f.name: table.get(f.name, type(getattr(defaults, f.name)), getattr(defaults, f.name))
        for f in fields(cls)  # type: ignore[arg-type]
    }
    table.done()
    return cls(**values)


def _engine(top: _Table) -> Engine:
    table = _Table(top.get("engine", dict, {}), f"{top.where} [engine]")
    variant = table.get("variant", str, "frozen")
    flags = table.get("flags", list, [])
    table.done()
    for word in [variant, *flags]:
        if not isinstance(word, str) or not _WORD.fullmatch(word):
            raise E2Error(f"{top.where} [engine]: {word!r} is not a plain word")
    flag_values(flags)  # a value that follows no flag is an error
    return Engine(variant, tuple(flags))


def load_arm(path: Path) -> Arm:
    """Read and check a configuration's file."""
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise E2Error(f"{path}: {exc}") from None
    top = _Table(raw, path.name)
    arm = Arm(
        name=path.stem,
        arm=str(top.get("arm", (int, str), "")),
        label=top.get("label", str),
        router=top.get("router", str, None),
        voice=_section(top, "voice", Voice),
        agents=_section(top, "agents", Agents),
        gateway=top.get("gateway", dict, {}),
        engine=_engine(top),
    )
    top.done()
    voice, agents = arm.voice, arm.agents
    calls = voice.callers > 0
    for ok, what in (
        (arm.router in (None, "smg"), "router can only be smg"),
        (voice.callers >= 0, "[voice] callers cannot be negative"),
        (voice.turns >= 1 or not calls, "[voice] needs a turn"),
        (calls or agents.sessions >= 1, "a run without calls needs [agents] sessions"),
        (voice.warmup_turns >= 0, "[voice] warmup_turns cannot be negative"),
        (0 <= voice.barge_in <= 1, "[voice] barge_in is a share of turns, 0 to 1"),
        (agents.sessions >= 0, "[agents] sessions cannot be negative"),
        (agents.think_cap > 0 and agents.warmup >= 0, "[agents] think_cap and warmup are seconds"),
        (agents.window_s >= 0, "[agents] window_s is seconds"),
        (not calls or agents.window_s == 0, "[agents] window_s is for a run without calls"),
        (
            not {"nodes", "placement"} & set(arm.gateway),
            "a run measures one GPU node, so [gateway] takes no nodes and no placement",
        ),
    ):
        if not ok:
            raise E2Error(f"{path.name}: {what}")
    if not calls and agents.window_s == 0:
        arm = replace(arm, agents=replace(agents, window_s=AGENTS_WINDOW_S))
    return arm


def arm_record(arm: Arm) -> dict[str, Any]:
    """The configuration as run.json keeps it; ``window_s`` only where it applies, without calls."""
    record = asdict(arm)
    if arm.voice.callers:
        del record["agents"]["window_s"]
    return record


def flag_values(flags: Sequence[str]) -> dict[str, str]:
    """The ``--flag value`` pairs of an engine's command line; a flag without a value is ``true``."""
    values: dict[str, str] = {}
    name = None
    for word in flags:
        if word.startswith("--"):
            if name is not None:
                values[name] = "true"
            name = word
        elif name is not None:
            values[name], name = word, None
        else:
            raise E2Error(f"engine flag value {word!r} follows no flag")
    if name is not None:
        values[name] = "true"
    return values
