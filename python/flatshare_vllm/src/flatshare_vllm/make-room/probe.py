"""Run the probe command from a checkout using the serving engine's Python."""

import sys
from pathlib import Path

if __name__ == "__main__":
    here = Path(__file__).resolve()
    sys.path[:0] = [str(here.parents[2]), str(here.parents[4] / "flatshare_stats/src")]
    from flatshare_vllm.probes.pressure import cli

    cli()
