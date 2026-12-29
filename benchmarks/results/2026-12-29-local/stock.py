"""Rehearse against vLLM's own scheduler. Only for the disposable shop in this record.

The production command requires a scheduler that honors speech announcements. Use the
known control engine PID in place of that check. The gateway, class, requests, signal
cadence and the rest of the talk are unchanged.
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

from flatshare_talk import cli, node


def main() -> None:
    if "--local" not in sys.argv or "--rehearse" not in sys.argv:
        raise SystemExit("Use --local --rehearse SCENE with an isolated copy of the shop.")
    pid = int(os.environ["STOCK_ENGINE_PID"])
    if pid <= 0:
        raise SystemExit("Supply the PID of the control engine.")
    os.kill(pid, 0)
    with patch.object(node, "scheduler", return_value=pid):
        cli.main()


if __name__ == "__main__":
    main()
