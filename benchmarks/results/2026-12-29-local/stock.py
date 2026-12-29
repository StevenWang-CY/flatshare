"""Rehearse against vLLM's own scheduler. Only for the disposable shop in this record.

The production command requires a scheduler that honors speech announcements. Borrow
the running control engine instead. Keep the gateway, requests and signal cadence.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import psutil

from flatshare_talk import cli, node

DRIVER = Path(__file__).resolve().parents[3] / "python/flatshare_talk/rehearsal/run.py"
STOCK = "vllm.v1.core.sched.scheduler.Scheduler"


class Control(node.Node):
    def _ask(self, *args, **kwargs) -> tuple[int, bytes]:
        try:
            return super()._ask(*args, **kwargs)
        except (FileNotFoundError, ConnectionRefusedError) as error:
            # Node.start would otherwise start a Flatshare node in an empty directory.
            raise RuntimeError(f"Start the control gateway in {self.folder} first") from error

    def launcher(self, folder: Path) -> int:
        # serve.py starts engine_group.py as group leader. The API process paired
        # with this gateway belongs to that group.
        parent = psutil.Process(os.getpgid(self._server)).parent()
        if parent is None or parent.pid != int(os.environ["STOCK_ENGINE_PID"]):
            raise RuntimeError(f"{folder}/engine.sock does not belong to the control launcher")
        command = parent.cmdline()
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--scheduler-cls")
        parser.add_argument("--max-num-batched-tokens")
        flags, rest = parser.parse_known_args(command)
        if (
            not any(Path(arg).name == "serve.py" for arg in rest)
            or flags.scheduler_cls != STOCK
            or flags.max_num_batched_tokens != "256"
        ):
            raise RuntimeError("Expected serve.py with the stock scheduler and batch limit 256")
        return parent.pid


def main() -> None:
    if len(sys.argv) != 4 or sys.argv[-1] != "--local":
        raise SystemExit("Use stock.py SCENE NEW_OUTPUT_DIRECTORY --local")
    control = Control()
    with (
        patch.object(cli, "Node", return_value=control),
        patch.object(node, "scheduler", control.launcher),
    ):
        runpy.run_path(str(DRIVER), run_name="__main__")


if __name__ == "__main__":
    main()
