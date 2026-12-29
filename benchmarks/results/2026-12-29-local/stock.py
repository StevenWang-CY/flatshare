"""Rehearse against vLLM's own scheduler. Only for the disposable shop in this record.

The production command requires a scheduler that honors speech announcements. Use the
known control engine PID in place of that check. The gateway, class, requests, signal
cadence and the rest of the talk are unchanged.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

from flatshare_talk import node

DRIVER = Path(__file__).resolve().parents[3] / "python/flatshare_talk/rehearsal/run.py"


def main() -> None:
    if len(sys.argv) != 4 or sys.argv[-1] != "--local":
        raise SystemExit("Use stock.py SCENE NEW_OUTPUT_DIRECTORY --local")
    pid = int(os.environ["STOCK_ENGINE_PID"])
    if pid <= 0:
        raise SystemExit("Supply the PID of the control engine.")
    os.kill(pid, 0)
    with patch.object(node, "scheduler", return_value=pid):
        runpy.run_path(str(DRIVER), run_name="__main__")


if __name__ == "__main__":
    main()
