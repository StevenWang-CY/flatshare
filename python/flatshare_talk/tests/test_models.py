"""Fetching the models, and what happens when that is broken off."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
import time
from collections.abc import Collection
from pathlib import Path

import pytest

from flatshare_talk import cli, models

from .fakes import program, until


@pytest.fixture
def git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine that has to download everything, and whose git is a script to be written here."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    return tmp_path / "bin/git"


def test_what_is_not_here_is_fetched_at_its_revision(
    git: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = []

    def fetch(its: list[tuple[str, str, Path]], *, unused: Collection[str]) -> None:
        assert unused == models.UNUSED
        for repo, revision, folder in its:
            fetched.append((repo, revision))
            folder.mkdir()

    monkeypatch.setattr(models.hub, "fetch", fetch)
    program(git, "exit 0")
    mine = models.weights()["speech"]
    mine.parent.mkdir(parents=True)
    (tmp_path / "mine").mkdir()
    mine.symlink_to(tmp_path / "mine")  # a copy that you have already
    gone = models.weights()["scribe"]
    gone.symlink_to(tmp_path / "gone")
    assert not models.here()
    models.fetch()
    assert models.here()
    assert fetched == [at for part, at in models.PARTS.items() if part != "speech"]


def test_a_second_start_waits_for_the_first(
    git: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    begun, goes_on, fetched = threading.Event(), threading.Event(), []

    def fetch(its: list[tuple[str, str, Path]], *, unused: Collection[str]) -> None:
        for repo, revision, folder in its:
            fetched.append((repo, revision))
            begun.set()
            assert goes_on.wait(20)
            folder.mkdir()

    monkeypatch.setattr(models.hub, "fetch", fetch)
    program(git, "exit 0")
    starts = [threading.Thread(target=models.fetch) for _ in range(2)]
    starts[0].start()
    assert begun.wait(20)
    starts[1].start()
    while "This one waits." not in capsys.readouterr().out:
        time.sleep(0.01)
    goes_on.set()
    for start in starts:
        start.join()
    assert fetched == [*models.PARTS.values()], "each once"


def test_the_folder_you_are_in_has_no_part_in_it(git: Path, tmp_path: Path) -> None:
    """Your repository may have a ``queue.py`` of its own."""
    program(git, "exit 0")
    (yours := tmp_path / "yours").mkdir()
    for module in ("queue", "ssl", "flatshare_talk"):
        (yours / f"{module}.py").write_text("raise SystemExit('not this one')")
    for folder in (models.runtime(), *models.weights().values()):
        folder.mkdir(parents=True)
    fetch = [*models.PYTHON, "-m", "flatshare_talk.models"]
    assert subprocess.run(fetch, cwd=yours, timeout=60).returncode == 0


def test_ctrl_c_ends_a_download(git: Path) -> None:
    program(git, f"echo > {git}.began", "exec sleep 5")
    ends = asyncio.Event()

    async def whole() -> float:
        async def begun() -> float:
            while not Path(f"{git}.began").exists():
                await asyncio.sleep(0.01)
            ends.set()
            return time.monotonic()

        beginning = asyncio.create_task(begun())
        await cli.unless(ends, models.download())
        return time.monotonic() - await beginning

    assert asyncio.run(whole()) < 4


def test_a_download_that_fails_ends_in_a_line(git: Path) -> None:
    program(git, "exit 1")
    with pytest.raises(RuntimeError, match="could not be downloaded"):
        asyncio.run(models.download())


def test_a_killed_talk_leaves_no_downloader_git_or_scan(
    git: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pids = git.with_suffix(".pids")
    program(git, f'echo "$PPID $$" > "{pids}"', "exec sleep 60")
    scan = tmp_path / "scan"
    # Stand in for the first library. No model, Metal device or network required.
    (tmp_path / "misaki.py").write_text(
        f"import os, time, pathlib\npathlib.Path({str(scan)!r}).write_text(str(os.getpid()))\ntime.sleep(60)"
    )
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])
    )
    command = """
import asyncio
from pathlib import Path
from flatshare_talk.voice import VoiceProcess
asyncio.run(VoiceProcess("ryan", "en", Path("unused"))._start())
"""

    def gone(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    async def whole() -> None:
        with subprocess.Popen([sys.executable, "-c", command]) as parent:
            try:
                await until(lambda: pids.is_file() and pids.read_text().strip())
                await until(lambda: scan.is_file() and scan.read_text())
                download, helper = map(int, pids.read_text().split())
                inspector = int(scan.read_text())
                assert not any(map(gone, (download, helper, inspector)))
            finally:
                parent.kill()
        await until(lambda: all(map(gone, (download, helper, inspector))))

    asyncio.run(whole())
