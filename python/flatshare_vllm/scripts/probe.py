"""flatshare-vllm-probe from a checkout, with the Python of the engine that serves: nothing to install."""

import sys
from pathlib import Path

if __name__ == "__main__":
    package = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(package / "src"), str(package.parent / "flatshare_stats/src")]
    from flatshare_vllm.probes.pressure import cli

    cli()
