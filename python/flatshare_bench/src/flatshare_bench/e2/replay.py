"""The agents' side of a run: AIPerf replaying recorded sessions through the gateway (:class:`Replay`). The
evaluation's runs and the soaks start it alike."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.host import CONFIGS, Host, agents_key, read_env
from flatshare_bench.e2.tools import Process, pause, tool_scope

PROFILING = "Credit phase start: profiling"
"""AIPerf's log line as its replay begins, once its dataset is built."""
PROFILING_TIMEOUT_S = 1200.0
"""Building the dataset of the whole corpus takes minutes; configs/aiperf.env allows it 900 s."""
STOP_S = 120.0
"""How long AIPerf may take to cancel its requests and write its exports after SIGINT."""


@dataclass(frozen=True)
class Sessions:
    """What is replayed: how many sessions at once, of which corpus, how, and for which model."""

    sessions: int
    data: str
    seed: int
    think_cap: float
    model: str


def corpus(host: Host, data: str) -> Path:
    """The directory of the corpus ``data``; an error when it, or the replay's configuration, is not there."""
    directory = host.root / "data" / data
    if not directory.is_dir():
        raise E2Error(f"no trace corpus at {directory} (flatshare-bench scale-traces writes one)")
    if not (CONFIGS / "agentic_replay.yaml").is_file():
        raise E2Error(
            f"no AIPerf configuration in {CONFIGS}: install the package from its source tree"
        )
    return directory


def replay_env(host: Host, out: Path, what: Sessions, duration_s: int) -> dict[str, str]:
    """AIPerf's environment, from which its configuration takes the run's settings."""
    return (os.environ | read_env(CONFIGS / "aiperf.env")) | {
        "FLATSHARE_BENCH_URL": f"{host.gateway_url}/v1/chat/completions",
        "FLATSHARE_BENCH_API_KEY": agents_key(host),
        "FLATSHARE_BENCH_DATA": str(corpus(host, what.data)),
        "FLATSHARE_BENCH_SESSIONS": str(what.sessions),
        "FLATSHARE_BENCH_DURATION": str(duration_s),
        "FLATSHARE_BENCH_GRACE": "30",
        "FLATSHARE_BENCH_THINK_CAP": f"{what.think_cap:g}",
        "FLATSHARE_BENCH_SEED": str(what.seed),
        "FLATSHARE_BENCH_ARTIFACTS": str(out / "aiperf"),
        "FLATSHARE_BENCH_MODEL": what.model,
        "FLATSHARE_BENCH_TOKENIZER": what.model,
    }


class Replay(Process):
    """AIPerf, replaying into ``out``: its exports in ``aiperf/`` and its output in ``aiperf.log``.

    It leaves its dataset's memory map in the temp directory, so it gets one of its own, removed once it has stopped.
    """

    def __init__(self, host: Host, out: Path, what: Sessions, duration_s: int) -> None:
        env = replay_env(host, out, what, duration_s)
        self.scratch = Path(tempfile.mkdtemp(prefix="flatshare-aiperf-"))
        self.since: float | None = None
        """When the replay was first seen to have begun."""
        env["TMPDIR"] = str(self.scratch)
        try:
            super().__init__("AIPerf", host.aiperf(), out / "aiperf.log", env, tool_scope(host))
        except BaseException:
            shutil.rmtree(self.scratch, ignore_errors=True)
            raise

    def begun(self) -> bool:
        """Whether AIPerf has built its dataset and replays."""
        if self.since is None and PROFILING in self.log.read_text(errors="replace"):
            self.since = time.time()
        return self.since is not None

    def warm_up(
        self,
        seconds: float,
        say: Callable[[str], None],
        stopped: Callable[[], bool] = lambda: False,
    ) -> None:
        """Return once it has replayed for ``seconds``, or as soon as ``stopped()``."""
        deadline = time.monotonic() + PROFILING_TIMEOUT_S
        while not self.begun():
            if self.exited():
                raise self.failure("exited before its profiling phase")
            if time.monotonic() > deadline:
                raise self.failure(f"did not start profiling within {PROFILING_TIMEOUT_S:.0f} s")
            if stopped():
                return
            pause()
        say(f"AIPerf is profiling; {seconds:g} s of warm-up")
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0 and not stopped():
            if self.exited():
                raise self.failure("exited during the warm-up")
            pause(left)

    def stop(self, grace: float = 0.0) -> int:
        status = super().stop(grace)
        shutil.rmtree(self.scratch, ignore_errors=True)
        return status
