"""The models and the voice's runtime: which ones, at which revision, and where they are kept.

AmphionLive's authors publish the weights of their voice model on Hugging Face and the code that runs
it on a Mac in their repository. Both are used as published, each at one revision, and so are the
models that speak and write beside it. ``python -m flatshare_talk.models`` downloads what is not here
yet.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from . import hub

RUNTIME_URL = "https://github.com/AmphionTeam/AmphionLive"
RUNTIME_COMMIT = "d285bb1bf9b6ed7f1899dd7eaba28c4b0c589a0c"
RUNTIME_FILES = ("mac", "model_serving/amphionlive1", "model_serving/config")

PARTS = {
    "model": (
        "AmphionLive/AmphionLive-1.0-4B-MLX-4bit",
        "3fbc36a9441c043878c8fb167025a0abf425c80f",
    ),
    "speech": ("mlx-community/Kokoro-82M-bf16", "a71e4d38b236d968966a2002c4c895dbd12b1c3c"),
    "chinese": ("1038lab/Kokoro-82M-zh-MLX", "4bd6c9644da381fee105f37fcd8cb63d038ba7e8"),
    "scribe": ("mlx-community/Qwen3-ASR-0.6B-8bit", "89e96d92ba34aca20b3e29fb10cc284097d1219f"),
}
"""What the voice consists of, and where on Hugging Face each part comes from."""
UNUSED = [
    "talker_mlx/dit.*",
    "talker_mlx/llm.*",
    "talker_mlx/patch_encoder.*",
    "talker_mlx/vocoder.*",
    "samples/*",
    "*.pt",
]
"""AmphionLive's own speech model, which is too slow for a live talk on a Mac, samples of Kokoro's, and
second copies of its voices."""
PYTHON = sys.executable, "-P"
"""How a program of ours is started: without the modules of the folder you are in, which may have a
``queue.py`` of its own."""
DOWNLOAD_GB = 7
VOICE_GB = 6
"""The memory that all of it takes."""


def cache() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "flatshare"


def runtime() -> Path:
    """Where AmphionLive's code for a Mac is kept."""
    return cache() / f"amphionlive-{RUNTIME_COMMIT[:12]}"


def weights() -> dict[str, Path]:
    """Where each part is kept. It is complete when it has that name, and may be a link to a copy that
    you have already."""
    return {part: cache() / f"{repo.split('/')[1]}-{at[:12]}" for part, (repo, at) in PARTS.items()}


def here() -> bool:
    """Whether nothing has to be downloaded."""
    return all(path.exists() for path in (runtime(), *weights().values()))


async def download() -> None:
    """Fetch what is not here, in a process of its own: its threads would hold up a Ctrl-C."""
    print(f"Downloading the voice, {DOWNLOAD_GB} GB, this once.", flush=True)
    fetching = await asyncio.create_subprocess_exec(*PYTHON, "-m", "flatshare_talk.models")
    try:
        if await fetching.wait():
            raise RuntimeError(
                "The voice could not be downloaded. The next start goes on from here."
            )
    finally:
        if fetching.returncode is None:
            fetching.terminate()
            await fetching.wait()


def fetch() -> None:
    """Download what is not here yet."""
    with _alone():
        if not runtime().exists():
            _code(runtime())
        missing = [(*PARTS[part], path) for part, path in weights().items() if not path.exists()]
        for *_, path in missing:
            path.unlink(missing_ok=True)  # a link to a folder that is gone
        hub.fetch(missing, unused=UNUSED)


@contextlib.contextmanager
def _alone() -> Iterator[None]:
    """While no other start downloads: two would write into the same files."""
    cache().mkdir(parents=True, exist_ok=True)
    with (cache() / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another start is downloading it. This one waits.", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _code(path: Path) -> None:
    """The runtime, by git, which checks that it is that commit."""
    part = path.with_suffix(".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()

    def git(*arguments: str) -> None:
        subprocess.run(["git", "-C", str(part), *arguments], check=True)

    git("init", "-q")
    git("remote", "add", "origin", RUNTIME_URL)
    git("sparse-checkout", "set", *RUNTIME_FILES)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", RUNTIME_COMMIT)
    git("-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD")
    part.rename(path)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl-C ends it at once, without a word
    try:
        fetch()
    except Exception as error:
        print(f"\n{type(error).__name__}: {error}", file=sys.stderr, flush=True)
        os._exit(1)  # without a wait for the lines that still try
