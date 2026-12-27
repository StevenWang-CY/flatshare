"""The engine that a run measures, checked against its arm file (flatshare_bench.e2.engine)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from hosts import FAKES, FROZEN_SCHEDULER, REPO, REVISION, STOCK_SCHEDULER, fake_engine
from servers import stop

from flatshare_bench.e2.arm import E2Error, Engine, flag_values, load_arm
from flatshare_bench.e2.engine import (
    VARIANTS,
    EngineInfo,
    check_engine,
    describe_engine,
    profile_flags,
    variant_flags,
)

RESULTS = REPO / "benchmarks" / "results" / "2026-10-23-e2"
PHASTFORM = REPO / "deploy" / "phastform"
FROZEN = (
    "--scheduling-policy", "priority",
    "--max-num-batched-tokens", "512",
    "--long-prefill-token-threshold", "256",
)  # fmt: skip
"""The scheduler settings of the reference GPU node's engine.yaml."""


def check(
    engine: Engine,
    info: EngineInfo,
    variants: Path = VARIANTS,
    base: tuple[str, ...] = FROZEN,
) -> dict[str, list[str]]:
    return check_engine(engine, info, base, variants)


def vllm(additional_config: dict[str, Any] | None = None, **scheduler: Any) -> EngineInfo:
    """A tuned vLLM as its /server_info reports it, with ``scheduler`` settings and ``additional_config`` changed."""
    settings = FROZEN_SCHEDULER | {"watermark": 0.0} | scheduler
    return EngineInfo(
        "vllm", "0.32.0", 36400, settings, {"additional_config": additional_config or {}}
    )


def test_the_engine_check_compares_each_flag_with_the_engines_setting(tmp_path: Path) -> None:
    engine = Engine("frozen", ("--max-num-batched-tokens", "1024", "--watermark", "0", "--kv-x"))
    frozen = ["--scheduling-policy", "--max-num-batched-tokens", "--long-prefill-token-threshold"]
    assert check(engine, vllm(max_num_batched_tokens=1024)) == {
        "checked": [*frozen, "--watermark"],
        "unchecked": ["--kv-x"],
    }
    with pytest.raises(E2Error, match="max_num_batched_tokens = 512, the point needs --max-num"):
        check(engine, vllm())
    with pytest.raises(E2Error, match="the engine is vllm, the arm file needs sglang"):
        check(Engine("sglang", ()), vllm())
    variants = write_variant(tmp_path, "sglang", "python -m sglang.launch_server --page-size 16")
    sglang = EngineInfo("sglang", "0.5.22", 36400, {"chunked_prefill_size": 512}, {})
    flags = ("--chunked-prefill-size", "512")
    assert check(Engine("sglang", flags), sglang, variants) == {
        "checked": ["--chunked-prefill-size"],
        "unchecked": ["--page-size"],  # the variant's own flag, which this engine does not report
    }


def write_variant(variants: Path, name: str, command: str) -> Path:
    """An engine variant whose unit starts ``command``, then the arm file's flags; returns the variants directory."""
    (variants / name).mkdir(parents=True)
    (variants / name / "flatshare-engine.conf").write_text(
        f"# Variant {name}\n[Service]\nExecStart=\nExecStart={command} $FLATSHARE_ENGINE_FLAGS\n"
    )
    return variants


VLLM_SERVE = (
    "%h/flatshare/venvs/engine/bin/vllm serve --config %h/flatshare/src/engine.yaml "
    "--uds ${FLATSHARE_ENGINE_SOCKET}"
)

MAKE_ROOM = {"max_preemptions_per_step": 2, "budget_cap": True, "reserve_tokens": 2048}
MAKE_ROOM_CLS = "flatshare_make_room_scheduler.AsyncScheduler"


def variants_of_the_node(tmp_path: Path) -> Path:
    """Two variants that start the engine with a scheduler of their own, and one that leaves its command alone."""
    write_variant(
        tmp_path,
        "make-room",
        f"{VLLM_SERVE} --scheduler-cls {MAKE_ROOM_CLS} "
        "--additional-config.make_room.max_preemptions_per_step 2 \\\n"
        "  --additional-config.make_room.budget_cap true "
        "--additional-config.make_room.reserve_tokens 2048",
    )
    write_variant(
        tmp_path,
        "pr54530",
        f"{VLLM_SERVE} --scheduler-cls flatshare_pr54530_scheduler.AsyncScheduler --max-num-seqs 12",
    )
    (tmp_path / "mps").mkdir()
    (tmp_path / "mps" / "flatshare-stt.conf").write_text("[Service]\nEnvironment=X=1\n")
    return tmp_path


def test_a_variants_flags_are_those_of_the_engine_command_it_starts(tmp_path: Path) -> None:
    variants = variants_of_the_node(tmp_path)
    assert variant_flags("make-room", variants) == (
        "--scheduler-cls", MAKE_ROOM_CLS,
        "--additional-config.make_room.max_preemptions_per_step", "2",
        "--additional-config.make_room.budget_cap", "true",
        "--additional-config.make_room.reserve_tokens", "2048",
    )  # fmt: skip
    assert variant_flags("frozen", variants) == variant_flags("mps", variants) == ()
    with pytest.raises(E2Error, match="no engine variant nope in"):
        variant_flags("nope", variants)
    # The repository's variants: each names its scheduler class, and its flags pair up.
    for variant in (PHASTFORM / "variants").iterdir():
        if variant.is_dir():
            flag_values(variant_flags(variant.name))
    assert dict(pairs(variant_flags("make-room")))["--scheduler-cls"] == MAKE_ROOM_CLS
    assert dict(pairs(variant_flags("pr54530"))) == {
        "--scheduler-cls": "flatshare_pr54530_scheduler.AsyncScheduler",
        "--max-num-seqs": "12",
    }


def pairs(flags: tuple[str, ...]) -> list[tuple[str, str]]:
    return list(flag_values(flags).items())


def test_the_engine_check_tells_the_variants_apart(tmp_path: Path) -> None:
    variants = variants_of_the_node(tmp_path)
    frozen = vllm()
    make_room = vllm({"make_room": MAKE_ROOM}, scheduler_cls=MAKE_ROOM_CLS)
    pr54530 = vllm(scheduler_cls="flatshare_pr54530_scheduler.AsyncScheduler", max_num_seqs=12)
    engines = {"frozen": frozen, "make-room": make_room, "pr54530": pr54530}
    for variant, info in engines.items():
        check(Engine(variant, ()), info, variants)  # each passes for itself
    assert check(Engine("make-room", ()), make_room, variants)["checked"] == [
        "--scheduling-policy",
        "--max-num-batched-tokens",
        "--long-prefill-token-threshold",
        "--scheduler-cls",
        "--additional-config.make_room.max_preemptions_per_step",
        "--additional-config.make_room.budget_cap",
        "--additional-config.make_room.reserve_tokens",
    ]
    for variant in engines:
        for other, info in engines.items():
            if other != variant:  # and none for another
                with pytest.raises(E2Error, match=f"use {variant}$"):
                    check(Engine(variant, ()), info, variants)
    with pytest.raises(
        E2Error, match=f"scheduler_cls = None, the point needs --scheduler-cls {MAKE_ROOM_CLS}"
    ):
        check(Engine("make-room", ()), frozen, variants)
    with pytest.raises(
        E2Error, match=f"scheduler_cls = '{MAKE_ROOM_CLS}', the point needs vLLM's own"
    ):
        check(Engine("frozen", ()), make_room, variants)


def test_the_engine_runs_exactly_the_switches_its_flags_set(tmp_path: Path) -> None:
    variants = variants_of_the_node(tmp_path)
    no_reserve = Engine("make-room", ("--additional-config.make_room.reserve_tokens", "0"))
    reserve0 = vllm({"make_room": MAKE_ROOM | {"reserve_tokens": 0}}, scheduler_cls=MAKE_ROOM_CLS)
    assert (
        "--additional-config.make_room.reserve_tokens"
        in (check(no_reserve, reserve0, variants)["checked"])
    )
    reserve = vllm({"make_room": MAKE_ROOM}, scheduler_cls=MAKE_ROOM_CLS)
    window = vllm({"make_room": MAKE_ROOM | {"budget_cap_tokens": 48}}, scheduler_cls=MAKE_ROOM_CLS)
    unset = vllm({"make_room": {"budget_cap": True}}, scheduler_cls=MAKE_ROOM_CLS)
    for engine, info, error in (
        # an ablation on an engine that still runs the switch it turns off
        (no_reserve, reserve, "runs additional_config make_room.reserve_tokens = 2048, the point "
         "needs --additional-config.make_room.reserve_tokens 0"),
        # an engine left with a 48-token window
        (Engine("make-room", ()), window, "runs additional_config make_room.budget_cap_tokens = 48, "
         "which the point's flags do not set"),
        (Engine("make-room", ()), unset, "additional_config has no "
         "make_room.max_preemptions_per_step, the point needs "
         "--additional-config.make_room.max_preemptions_per_step 2"),
        # vLLM's own scheduler with make-room's switches left over: they act on nothing, but it is another engine
        (Engine("frozen", ()), vllm({"make_room": MAKE_ROOM}), "runs additional_config make_room = "
         "{'max_preemptions_per_step': 2, 'budget_cap': True, 'reserve_tokens': 2048}, which the "
         "point's flags do not set"),
        # flags that set a table and a value in the same place
        (Engine("make-room", ("--additional-config.make_room", "0")), reserve,
         "--additional-config.make_room sets a value where other flags set keys"),
        (Engine("make-room", ("--additional-config.make_room.budget_cap.x", "0")), reserve,
         "--additional-config.make_room.budget_cap.x sets a key inside a value of another flag"),
        # a value where the point sets a table
        (Engine("make-room", ()), vllm({"make_room": 0}, scheduler_cls=MAKE_ROOM_CLS), "runs "
         "additional_config make_room = 0, the point needs "
         "--additional-config.make_room.max_preemptions_per_step 2 "
         "--additional-config.make_room.budget_cap true "
         "--additional-config.make_room.reserve_tokens 2048"),
    ):  # fmt: skip
        with pytest.raises(E2Error, match=re.escape(error)):
            check(engine, info, variants)
    # An engine that reports neither leaves them unchecked.
    bare = EngineInfo(
        "vllm",
        "0.32.0",
        36400,
        {k: v for k, v in reserve.settings.items() if k != "scheduler_cls"},
        {},
    )
    assert check(no_reserve, bare, variants)["unchecked"] == [
        "--scheduler-cls",
        "--additional-config.make_room.max_preemptions_per_step",
        "--additional-config.make_room.budget_cap",
        "--additional-config.make_room.reserve_tokens",
    ]


def test_the_committed_points_ran_the_engines_their_arm_files_name() -> None:
    """Each vLLM point of the committed records passes the engine check of its arm file, its scheduler
    class among what is checked: the check refuses none of the engines the variants start."""
    checked = 0
    for engine_json in sorted(RESULTS.glob("*/*/engine.json")):
        config = json.loads(engine_json.read_text())
        if "scheduler_config" not in config:
            continue  # SGLang's
        arm = load_arm(engine_json.with_name("arm.toml"))
        settings = config["cache_config"] | config["scheduler_config"]
        if former := settings.get("scheduler_cls"):  # the module's name when the first ones ran
            settings["scheduler_cls"] = re.sub("^(lh|leaseholder)_", "flatshare_", former)
        flags = check(arm.engine, EngineInfo("vllm", "0.32.0", 36400, settings, config))
        assert "--scheduler-cls" not in flags["unchecked"], engine_json
        checked += 1
    assert checked == 119


def test_a_vllm_point_needs_the_frozen_settings_its_flags_keep(tmp_path: Path) -> None:
    with pytest.raises(E2Error, match="policy = 'fcfs', the point needs --scheduling-policy prio"):
        check(Engine("frozen", ()), vllm(**STOCK_SCHEDULER))  # left over from vLLM's defaults
    variants = variants_of_the_node(tmp_path)
    pr54530 = vllm(scheduler_cls="flatshare_pr54530_scheduler.AsyncScheduler", max_num_seqs=12)
    assert check(Engine("pr54530", ()), pr54530, variants)["unchecked"] == []
    engine_yaml = (PHASTFORM / "engine.yaml").read_text()
    for flag, value in flag_values(FROZEN).items():
        assert re.search(rf"^{flag.removeprefix('--')}: {value}$", engine_yaml, re.M), flag


def rendered_engine_yaml(tmp_path: Path, name: str) -> str:
    """A profile's engine.yaml as deploy/profile.py renders it, on an A100 host's facts."""
    facts = json.loads((FAKES / "a100-host.json").read_text())
    host_file = tmp_path / "host.json"
    host_file.write_text(json.dumps(facts))
    out = tmp_path / name
    render = [sys.executable, str(REPO / "deploy" / "profile.py"), "render", name]
    done = subprocess.run(
        [*render, "--host", str(host_file), "--out", str(out)], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return (out / "engine.yaml").read_text()


def test_a_profile_gives_the_engine_settings_its_engine_yaml_sets(tmp_path: Path) -> None:
    box = profile_flags("rtx-5060-ti")
    assert box[: len(FROZEN)] == FROZEN
    assert flag_values(box[len(FROZEN) :]) == {
        "--model": "Qwen/Qwen3-4B-Instruct-2507-FP8",
        "--revision": REVISION,
        "--max-model-len": "32768",
    }
    for name in ("rtx-5060-ti", "a100-40gb"):
        engine_yaml = (
            (PHASTFORM / "engine.yaml").read_text()
            if name == "rtx-5060-ti"
            else rendered_engine_yaml(tmp_path, name)
        )
        for flag, value in flag_values(profile_flags(name)).items():
            line = rf"^{flag.removeprefix('--')}: {re.escape(value)}$"
            assert re.search(line, engine_yaml, re.M), (name, flag)
    with pytest.raises(E2Error, match="no hardware profile h100"):
        profile_flags("h100")


def test_the_engine_check_holds_the_profiles_model_and_the_kernels(tmp_path: Path) -> None:
    box = profile_flags("rtx-5060-ti")
    model = {
        "model": "Qwen/Qwen3-4B-Instruct-2507-FP8",
        "revision": REVISION,
        "max_model_len": 32768,
    }
    engine = vllm(**model, linear_backend="auto")
    frozen = ["--scheduling-policy", "--max-num-batched-tokens", "--long-prefill-token-threshold"]
    assert check(Engine("frozen", ()), engine, base=box) == {
        "checked": [*frozen, "--model", "--revision", "--max-model-len"],
        "unchecked": [],
    }
    # An arm file that names another model.
    other = ("--model", "Qwen/Qwen3-14B-FP8", "--revision", "abc", "--max-model-len", "32768")
    with pytest.raises(
        E2Error,
        match="model = 'Qwen/Qwen3-4B-Instruct-2507-FP8', the point needs --model Qwen/Qwen3-14B",
    ):
        check(Engine("frozen", other), engine, base=box)
    # The linear kernel is in kernel_config.
    marlin = Engine("frozen", ("--linear-backend", "marlin"))
    assert (
        "--linear-backend"
        in check(marlin, vllm(**model, linear_backend="marlin"), base=box)["checked"]
    )
    with pytest.raises(
        E2Error, match="linear_backend = 'auto', the point needs --linear-backend marlin"
    ):
        check(marlin, engine, base=box)


def test_an_engines_settings_name_its_model_by_its_id_and_hold_its_kernels() -> None:
    engine = fake_engine(dict(FROZEN_SCHEDULER))
    try:
        info = describe_engine(engine.url)
    finally:
        stop(engine)
    # Offline mode reports the model by its path in the cache; the settings name it by its id.
    assert (info.settings["model"], info.settings["revision"]) == (
        "Qwen/Qwen3-4B-Instruct-2507-FP8",
        REVISION,
    )
    assert info.settings["max_model_len"] == 32768 and info.settings["linear_backend"] == "auto"
    assert info.settings["policy"] == "priority" and info.pool_tokens == 36400
