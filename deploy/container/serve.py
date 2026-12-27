#!/usr/bin/env python3
"""The container's entrypoint: starts vLLM with the serving profile's settings, and checks that it runs them.

    serve.py [VLLM_FLAG...]

The settings come from serving.json, which deploy/profile.py renders from the serving profile. The container's own
arguments follow them, such as ``--host 0.0.0.0 --port 8000`` or ``--uds /run/flatshare/sock/engine.sock``.

Once the engine has written the configuration it runs (``FLATSHARE_ENGINE_EFFECTIVE``), deploy/bin/serving-check
compares that with serving.json. An engine that runs anything else is stopped, and the exit status is 1. SIGTERM and
SIGINT reach the engine as SIGINT.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("FLATSHARE_HOME", "/opt/flatshare"))
"""Where the image keeps the repository's files that the engine needs, each at its path in the repository."""
SERVING = HOME / "deploy" / "phastform" / "serving.json"
ENGINE_CONFIG = HOME / "deploy" / "phastform" / "engine.yaml"
SERVING_CHECK = HOME / "deploy" / "bin" / "serving-check"


def flags(serving: dict, config: Path = ENGINE_CONFIG) -> list[str]:
    """The flags of ``vllm serve`` that the serving profile sets, in the make-room-serve drop-in's order."""
    engine = serving["engine"]
    scheduler = engine["scheduler"]
    args = [
        "--config",
        str(config),
        "--max-num-batched-tokens",
        str(scheduler["max_num_batched_tokens"]),
        "--long-prefill-token-threshold",
        str(scheduler["long_prefill_token_threshold"]),
        "--scheduler-cls",
        engine["scheduler_cls"],
    ]
    for key, value in engine["make_room"].items():
        args += [f"--additional-config.make_room.{key}", json.dumps(value)]
    jit = engine["jit"]
    args += ["--additional-config.flatshare_jit.margin_ms", json.dumps(jit["margin_ms"])]
    for key, value in jit["step_cost"].items():
        args += [f"--additional-config.flatshare_jit.step_cost.{key}", json.dumps(value)]
    args += [
        "--additional-config.flatshare_queue.oldest_share",
        json.dumps(engine["queue"]["oldest_share"]),
    ]
    args += [
        "--additional-config.flatshare_copy.sm_load_programs",
        json.dumps(engine["copy"]["sm_load_programs"]),
    ]
    return args


def main(argv: list[str]) -> int:
    serving = json.loads(SERVING.read_text())
    effective = Path(
        os.environ.setdefault("FLATSHARE_ENGINE_EFFECTIVE", "/run/flatshare/engine-effective.json")
    )
    effective.parent.mkdir(parents=True, exist_ok=True)
    effective.unlink(missing_ok=True)
    engine = subprocess.Popen(["vllm", "serve", *flags(serving), *argv])

    def stop(signum: int, frame: object) -> None:
        engine.send_signal(signal.SIGINT)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    # The scheduler writes the file as it starts, whole, by a rename.
    while engine.poll() is None and not effective.exists():
        time.sleep(1)
    if engine.poll() is not None:
        return engine.returncode
    check = [
        sys.executable,
        str(SERVING_CHECK),
        str(SERVING),
        "--engine",
        str(effective),
        "--pid",
        str(engine.pid),
    ]
    if subprocess.run(check).returncode != 0:
        print(
            "serve.py: the engine does not run the serving profile; stopping it",
            file=sys.stderr,
            flush=True,
        )
        engine.send_signal(signal.SIGINT)
        engine.wait()
        return 1
    return engine.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
