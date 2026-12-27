"""The engine a run measures: what it says of itself (:func:`describe_engine`), and the check that it is the one the
file asks for (:func:`check_engine`).

vLLM answers ``/server_info`` with its whole configuration. The check builds the command line that the GPU node's
engine.yaml, the engine variant and the file make together, and compares each of its flags with that answer, so that a
run never measures an engine an earlier run left behind.
"""

from __future__ import annotations

import json
import shlex
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from flatshare_bench.e2.arm import E2Error, Engine, flag_values
from flatshare_bench.e2.record import model_id
from flatshare_bench.e2.tools import until
from flatshare_bench.tiers import pool_tokens
from flatshare_bench.transport import client, fetch

DEPLOY = Path(__file__).resolve().parents[5] / "deploy"
"""The deployment's files, in the source tree that the package is installed from as editable."""
VARIANTS = DEPLOY / "phastform" / "variants"
PROFILES = DEPLOY / "profiles"
SGLANG = "sglang"
"""The one variant that serves SGLang; every other one serves vLLM."""
SETTING_NAMES = {"--scheduling-policy": "policy", "--kv-cache-memory": "kv_cache_memory_bytes"}
"""vLLM's flags whose setting has another name; any other ``--a-flag`` sets ``a_flag``."""
SCHEDULER = "--scheduler-cls"
ADDITIONAL = "--additional-config."
"""vLLM's flags that set one key of ``additional_config``, where the rules for voice take their settings."""
MEASURE = (
    "vLLM serves /server_info and the cache resets only in its development mode, which the measurement "
    "drop-in sets (deploy/phastform/variant.sh measure on) beside any variant but the serving one, "
    "make-room-serve, which keeps it off: a measured point runs another (variant.sh use NAME)"
)


@dataclass(frozen=True)
class EngineInfo:
    """An engine's own account of itself."""

    server: str
    """``vllm`` or ``sglang``."""
    version: str | None
    pool_tokens: int | None
    """The GPU KV pool in tokens."""
    settings: Mapping[str, Any]
    """Its settings by name: vLLM's of the cache, the scheduler, the kernels and the model, SGLang's arguments."""
    config: Mapping[str, Any]
    """Its whole configuration, for engine.json."""


def describe_engine(engine: str) -> EngineInfo:
    """What the engine at the address ``engine`` says of itself."""
    info = _get_json(engine, "/server_info", params={"config_format": "json"}, missing=MEASURE)
    if "vllm_config" in info:
        config = info["vllm_config"]
        model = config.get("model_config") or {}
        name, revision = model_id(model.get("model"), model.get("revision"))
        settings = {
            **config.get("cache_config", {}),
            **config.get("scheduler_config", {}),
            **(config.get("kernel_config") or {}),
        }
        named = {"model": name, "revision": revision, "max_model_len": model.get("max_model_len")}
        settings |= {key: value for key, value in named.items() if value is not None}
        version = _get_json(engine, "/version").get("version")
        return EngineInfo("vllm", version, pool_tokens(fetch(engine)), settings, config)
    if "internal_states" in info:
        config = {k: v for k, v in info.items() if k != "internal_states"}
        pool = info.get("max_total_num_tokens")
        return EngineInfo(SGLANG, info.get("version"), pool, config, config)
    raise E2Error(f"{engine}: /server_info is neither vLLM's nor SGLang's")


# The command line that a run expects


def load_profile(name: str, profiles: Path = PROFILES) -> dict[str, Any]:
    """A GPU node's hardware profile, over the one it names as its base, as deploy/profile.py loads it."""
    path = profiles / f"{name}.toml"
    if not path.is_file():
        raise E2Error(f"no hardware profile {name} in {profiles}")
    profile = tomllib.loads(path.read_text())
    base = profile.get("profile", {}).pop("base", None)
    if base is None:
        return profile
    merged = load_profile(base, profiles)
    for section, table in profile.items():
        merged[section] = merged.get(section, {}) | table if isinstance(table, dict) else table
    return merged


def profile_flags(name: str, profiles: Path = PROFILES) -> tuple[str, ...]:
    """The flags that a GPU node's engine.yaml amounts to, by its hardware profile: the scheduler's settings and the
    model."""
    profile = load_profile(name, profiles)
    model, engine = profile["model"], profile["engine"]
    return (
        "--scheduling-policy", "priority",
        "--max-num-batched-tokens", str(engine["max_num_batched_tokens"]),
        "--long-prefill-token-threshold", str(engine["long_prefill_token_threshold"]),
        "--model", model["name"],
        "--revision", model["revision"],
        "--max-model-len", str(model["max_model_len"]),
    )  # fmt: skip


def variant_flags(variant: str, variants: Path = VARIANTS) -> tuple[str, ...]:
    """The flags of a variant's command, the last ``ExecStart=`` of its drop-in; none for ``frozen``. ``--config``
    names engine.yaml and ``--uds`` the engine's socket, which are no settings, and ``variant.sh use`` puts the
    file's flags in place of ``$FLATSHARE_ENGINE_FLAGS``."""
    if variant == "frozen":
        return ()
    if not (variants / variant).is_dir():
        raise E2Error(f"no engine variant {variant} in {variants}")
    conf = variants / variant / "flatshare-engine.conf"
    if not conf.exists():
        return ()  # a variant that leaves the engine's command line alone
    # systemd joins a line that ends in a backslash with the next one.
    lines = conf.read_text().replace("\\\n", " ").splitlines()
    starts = [line.partition("=")[2] for line in lines if line.startswith("ExecStart=")]
    words = shlex.split(starts[-1]) if starts else []
    first = next((i for i, word in enumerate(words) if word.startswith("--")), len(words))
    flags: list[str] = []
    for word in words[first:]:
        if flags and flags[-1] in ("--config", "--uds"):
            flags.pop()
        elif not word.startswith("$"):
            flags.append(word)
    return tuple(flags)


# The check


def check_engine(
    engine: Engine, info: EngineInfo, base: Sequence[str], variants: Path = VARIANTS
) -> dict[str, list[str]]:
    """Check that the engine runs the command line of ``base``, the node's own flags, then the variant's, then the
    file's, where the last of a repeated flag wins. Returns the flags checked, and those unchecked because the engine
    does not report their setting."""
    vllm = engine.variant != SGLANG
    expected = "vllm" if vllm else SGLANG
    switch = f"switch it with deploy/phastform/variant.sh use {engine}"
    if info.server != expected:
        raise E2Error(f"the engine is {info.server}, the arm file needs {expected}: {switch}")
    wanted = flag_values(variant_flags(engine.variant, variants)) | flag_values(engine.flags)
    if vllm:
        wanted = flag_values(base) | wanted
    checked, unchecked = [], []
    for flag, value in wanted.items():
        if vllm and (flag == SCHEDULER or flag.startswith(ADDITIONAL)):
            continue
        key = SETTING_NAMES.get(flag, flag.removeprefix("--").replace("-", "_"))
        if key not in info.settings:
            unchecked.append(flag)
        elif _same(info.settings[key], value):
            checked.append(flag)
        else:
            raise E2Error(
                f"the engine runs {key} = {info.settings[key]!r}, the point needs {flag} {value}: {switch}"
            )
    if vllm:
        # Each as a whole, so that an engine with a scheduler or a setting too many does not pass either.
        for part in (_scheduler, _additional):
            flags, reported, problem = part(info, wanted)
            if problem:
                raise E2Error(f"{problem}: {switch}")
            (checked if reported else unchecked).extend(flags)
    return {"checked": checked, "unchecked": unchecked}


def _scheduler(info: EngineInfo, wanted: Mapping[str, str]) -> tuple[list[str], bool, str]:
    """The flag that names the scheduler class, whether the engine reports its own, and what is wrong with it."""
    flags = [SCHEDULER] if SCHEDULER in wanted else []
    if "scheduler_cls" not in info.settings:
        return flags, False, ""
    runs = info.settings["scheduler_cls"]
    if runs == wanted.get(SCHEDULER):
        return flags, True, ""
    needs = f"{SCHEDULER} {wanted[SCHEDULER]}" if flags else "vLLM's own scheduler"
    return flags, True, f"the engine runs scheduler_cls = {runs!r}, the point needs {needs}"


def _additional(info: EngineInfo, wanted: Mapping[str, str]) -> tuple[list[str], bool, str]:
    """The same of the flags that build ``additional_config``."""
    flags = [flag for flag in wanted if flag.startswith(ADDITIONAL)]
    reported = info.config.get("additional_config")
    if not isinstance(reported, Mapping):
        return flags, False, ""
    built = _additional_config({flag: wanted[flag] for flag in flags})
    return flags, True, _differs(reported, built, ())


def _additional_config(flags: Mapping[str, str]) -> dict[str, Any]:
    """The ``additional_config`` that ``--additional-config.KEY VALUE`` flags build: KEY's dots nest tables, and each
    value stays text."""
    config: dict[str, Any] = {}
    for flag, value in flags.items():
        *tables, key = flag.removeprefix(ADDITIONAL).split(".")
        table = config
        for name in tables:
            table = table.setdefault(name, {})
            if not isinstance(table, dict):
                raise E2Error(f"{flag} sets a key inside a value of another flag")
        if isinstance(table.get(key), dict):
            raise E2Error(f"{flag} sets a value where other flags set keys")
        table[key] = value
    return config


def _differs(reported: Mapping[str, Any], built: Mapping[str, Any], path: tuple[str, ...]) -> str:
    """Where the engine's ``additional_config`` is not the one the flags build, in words; empty when it is."""
    for key in [*built, *(key for key in reported if key not in built)]:
        name, flag = ".".join((*path, key)), ADDITIONAL + ".".join((*path, key))
        if key not in reported:
            needs = _flag_line(flag, built[key])
            return f"the engine's additional_config has no {name}, the point needs {needs}"
        runs = f"the engine runs additional_config {name} = {reported[key]!r}"
        if key not in built:
            return f"{runs}, which the point's flags do not set"
        if isinstance(built[key], dict) and isinstance(reported[key], Mapping):
            if problem := _differs(reported[key], built[key], (*path, key)):
                return problem
        elif isinstance(built[key], dict) or not _same(reported[key], built[key]):
            return f"{runs}, the point needs {_flag_line(flag, built[key])}"
    return ""


def _flag_line(flag: str, value: Any) -> str:
    """The flags that set a value of ``additional_config``."""
    if not isinstance(value, dict):
        return f"{flag} {value}"
    return " ".join(_flag_line(f"{flag}.{key}", item) for key, item in value.items())


def _same(reported: Any, text: str) -> bool:
    """Whether a setting is what the flag's text says."""
    if isinstance(reported, bool):
        return text.lower() == str(reported).lower()
    if isinstance(reported, int | float):
        try:
            return float(text) == float(reported)
        except ValueError:
            return False
    return str(reported) == text


# The requests


def reset_prefix_cache(engine: str, server: str, timeout: float = 120.0) -> None:
    """Empty the engine's prefix cache, and vLLM's CPU tier. Both engines refuse while requests run or KV moves, so
    this asks again until they do it."""
    path = "/reset_prefix_cache?reset_external=true" if server == "vllm" else "/flush_cache"

    def done() -> bool:
        with client(engine, timeout=30) as http:
            response = http.post(path)
        if response.status_code == 404:
            raise E2Error(f"{engine}: no {path.split('?')[0]}. {MEASURE}")
        if server == "vllm":
            return response.status_code == 200 and response.json().get("success") is True
        return response.status_code == 200

    until(done, timeout, f"the engine did not reset its prefix cache within {timeout:.0f} s")


def _get_json(address: str, path: str, missing: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """The JSON of ``GET path`` from the server at ``address``; ``missing`` says why it may be a 404."""
    try:
        with client(address, timeout=30) as http:
            response = http.get(path, **kwargs)
        if response.status_code == 404 and missing:
            raise E2Error(f"{address}: no {path}. {missing}")
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        raise E2Error(f"GET {path} from {address}: {exc}") from None
