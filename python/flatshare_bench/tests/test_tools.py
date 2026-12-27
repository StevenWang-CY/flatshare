"""The programs that a run starts, and how it ends them and what a killed run left of them (flatshare_bench.e2.tools)."""

from __future__ import annotations

import contextlib
import errno
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from hosts import FAKES, PROC, gone, marked, needs_waitid, titled, wait_for, write

from flatshare_bench.e2 import tools
from flatshare_bench.e2.tools import Process


def aiperf(directory: Path, mode: str = "") -> tuple[Process, Path]:
    """The stand-in for AIPerf, started in ``directory``, its scope, and where it writes."""
    artifacts = directory / "aiperf"
    env = os.environ | {"FLATSHARE_BENCH_ARTIFACTS": str(artifacts), "FAKE_AIPERF": mode}
    command = [sys.executable, str(FAKES / "fake_aiperf.py")]
    return Process("AIPerf", command, directory / "log", env, str(directory)), artifacts


@needs_waitid
def test_stopping_a_tool_kills_its_whole_process_group(tmp_path: Path) -> None:
    tool, artifacts = aiperf(tmp_path, "stubborn")
    assert tool.mark.startswith(f"{tmp_path}/")  # its scope, the test's own
    child = int(wait_for(artifacts / "child.pid").read_text())
    assert not tool.exited()
    assert tool.stop(grace=0.3) == -9  # it ignored SIGINT, so it was killed
    assert gone(child)  # and so was the process it started
    assert tool.exited() and tool.stop() == -9


@PROC
@needs_waitid
def test_stopping_a_tool_kills_what_it_started_in_a_session_of_its_own(tmp_path: Path) -> None:
    """AIPerf starts some services with setsid, out of its process group: its mark reaches them."""
    tool, artifacts = aiperf(tmp_path, "orphan")
    child = int(wait_for(artifacts / "child.pid").read_text())
    assert os.getpgid(child) != tool.popen.pid
    assert tool.stop(grace=5) == 0  # it stopped on SIGINT
    assert gone(child)


@PROC
@needs_waitid
def test_a_run_ends_the_process_group_a_killed_run_left_although_its_titles_blanked_their_marks(
    tmp_path: Path,
) -> None:
    """AIPerf's services set their titles (setproctitle), which blanks /proc/PID/environ and the mark in it,
    but stay in AIPerf's process group, which is named in the run's scope until the tool is stopped: a
    run killed before it could stop its tools leaves both running, and the next run's start ends them."""
    pytest.importorskip("setproctitle")
    tool, artifacts = aiperf(tmp_path, "titled")
    child = int(wait_for(artifacts / "child.pid").read_text())
    try:
        assert os.getpgid(child) == tool.popen.pid
        titled(child)
        assert (tmp_path / tools.TOOLS / str(tool.popen.pid)).exists()
        # The run is killed here, before stop(); the next run's start:
        assert sorted(tools.kill_left(str(tmp_path))) == sorted([tool.popen.pid, child])
        assert gone(child) and tool.popen.wait(timeout=5) == -9
        assert list((tmp_path / tools.TOOLS).iterdir()) == []
    finally:
        for pid in (child, tool.popen.pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@needs_waitid
def test_a_stopped_tool_leaves_no_group_named_in_its_scope(tmp_path: Path) -> None:
    tool, artifacts = aiperf(tmp_path)
    wait_for(artifacts / "profile_export.jsonl")
    assert tool.stop(grace=5) == 0
    assert list((tmp_path / tools.TOOLS).iterdir()) == [] and tools.kill_left(str(tmp_path)) == []


def leaderless(scope: Path) -> tuple[Path, int]:
    """A tool in ``scope`` as a run killed before it could stop it may leave it: its leader exited and
    reaped, and its titled child running on in its group, which keeps the group's number taken. Returns
    the tool's record and the child's pid."""
    pytest.importorskip("setproctitle")
    tool, artifacts = aiperf(scope, "titled")
    child = int(wait_for(artifacts / "child.pid").read_text())
    titled(child)
    os.kill(tool.popen.pid, signal.SIGINT)  # which the child ignores
    assert tool.popen.wait(timeout=10) == 0
    return scope / tools.TOOLS / str(tool.popen.pid), child


@PROC
@needs_waitid
def test_a_run_ends_the_titled_processes_of_a_tools_group_whose_leader_is_gone(
    tmp_path: Path,
) -> None:
    """The members of a group whose leader has exited keep its number taken: those titled in the
    cgroup the tool started in are the tool's."""
    named, child = leaderless(tmp_path)
    try:
        assert tools.kill_left(str(tmp_path)) == [child]
        assert gone(child) and not named.exists()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


@PROC
@needs_waitid
@pytest.mark.parametrize("which", ["empty", "of an earlier boot", "of another cgroup"])
def test_a_record_that_does_not_name_the_tool_leaves_the_titled_processes_of_its_group(
    tmp_path: Path, which: str
) -> None:
    """A record cut short names nothing, and a pid of an earlier boot nothing of this one. A titled
    process in another cgroup is another's: vLLM's engine core reads blank too, and on a single host it
    runs as flatshare-bench's user, in its unit's cgroup under systemd."""
    named, child = leaderless(tmp_path)
    started = named.read_text().partition("\n")[0]
    cgroup = Path(f"/proc/{child}/cgroup").read_text()
    unit = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/flatshare-engine.service\n"
    records = {
        "empty": "",
        "of an earlier boot": f"an-earlier-boot/{started.split('/')[1]}\n{cgroup}",
        "of another cgroup": f"{started}\n{unit}",
    }
    named.write_text(records[which])
    try:
        assert tools.kill_left(str(tmp_path)) == [] and not gone(child, timeout=0.2)
        assert not named.exists()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(child, signal.SIGKILL)


def name_group(scope: Path, pgid: int, started: str | None) -> Path:
    """Name process group ``pgid`` in ``scope`` as Process names a tool's: ``started`` for its leader's
    start, and the cgroup of this process, which the processes it starts share."""
    named = scope / tools.TOOLS / str(pgid)
    named.parent.mkdir(exist_ok=True)
    named.write_text(f"{started}\n{Path('/proc/self/cgroup').read_text()}")
    return named


@PROC
def test_a_record_leaves_a_process_that_took_its_number_since(tmp_path: Path) -> None:
    """A killed run's record outlives its tool's group, whose number may be another's by the next run's
    start: here the leader of a group of its own, started after the tool."""
    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        named = name_group(tmp_path, other.pid, tools._started(os.getpid()))  # the tool's, earlier
        assert tools.kill_left(str(tmp_path)) == [] and other.poll() is None
        assert not named.exists()
    finally:
        other.kill()


@PROC
def test_a_record_leaves_a_group_that_took_its_number_since_and_lost_its_own_leader(
    tmp_path: Path,
) -> None:
    """The group that took a record's number may have lost its own leader too, as a shell's pipeline
    can, or a daemon's that forked: its members' environments read without the mark."""
    shell = subprocess.Popen(
        ["sh", "-c", "sleep 60 >/dev/null & echo $!"],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    member = int(shell.communicate()[0])  # the shell has exited, and been reaped
    try:
        assert os.getpgid(member) == shell.pid
        named = name_group(tmp_path, shell.pid, tools._started(os.getpid()))
        assert tools.kill_left(str(tmp_path)) == [] and not gone(member, timeout=0.2)
        assert not named.exists()
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(member, signal.SIGKILL)


@PROC
def test_a_record_reads_a_process_whose_name_the_kernel_cut_inside_a_character(
    tmp_path: Path,
) -> None:
    """The kernel keeps 15 bytes of a process's name, which can end inside a character, and then
    /proc/PID/stat is not UTF-8. A file in the directory that no pid names is no record."""
    name = ("abcdefghijklmn" + chr(0xE9)).encode()  # 16 bytes: é is two
    program = (
        "import ctypes, sys, time\n"
        "ctypes.CDLL(None).prctl(15, bytes.fromhex(sys.argv[1]), 0, 0, 0)  # PR_SET_NAME\n"
        "time.sleep(60)"
    )
    cut = subprocess.Popen([sys.executable, "-c", program, name.hex()], start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while Path(f"/proc/{cut.pid}/comm").read_bytes() != name[:15] + b"\n":
            assert time.monotonic() < deadline, "the process never took its name"
            time.sleep(0.02)
        name_group(tmp_path, cut.pid, tools._started(os.getpid()))  # another start
        assert tools.kill_left(str(tmp_path)) == [] and cut.poll() is None
        name_group(tmp_path, cut.pid, tools._started(cut.pid))
        write(tmp_path / tools.TOOLS, "1.part", "")
        assert tools.kill_left(str(tmp_path)) == [cut.pid] and cut.wait(timeout=5) == -9
        assert [path.name for path in (tmp_path / tools.TOOLS).iterdir()] == ["1.part"]
    finally:
        cut.kill()


@PROC
@needs_waitid
def test_a_tool_that_cannot_be_named_is_not_left_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing would stop a tool that no Process names: a scope that cannot hold its record starts
    none, and a record that cannot be written (a full disk, say) ends it before the error goes on."""
    env = os.environ | {"FLATSHARE_BENCH_ARTIFACTS": str(tmp_path / "aiperf")}
    command = [sys.executable, str(FAKES / "fake_aiperf.py")]
    scope = write(tmp_path, "not-a-directory", "")
    with pytest.raises(NotADirectoryError):
        Process("AIPerf", command, tmp_path / "log", env, str(scope))
    assert tools.kill_marked(str(scope)) == []  # nothing runs with its mark

    def full(path: Path, *args: object, **kwargs: object) -> int:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))

    with monkeypatch.context() as patched:
        patched.setattr(Path, "write_text", full)
        with pytest.raises(OSError, match="No space left on device"):
            Process("AIPerf", command, tmp_path / "log", env, str(tmp_path))
    assert tools.kill_marked(str(tmp_path)) == []


@PROC
def test_a_marked_process_left_by_an_earlier_run_is_found_and_killed(tmp_path: Path) -> None:
    # A mark is its run's scope, the root its run lock is in, and the run's pid and the tool's start.
    here, beside = tmp_path / "a" / "flatshare", tmp_path / "a" / "flatshare" / "b"
    earlier, other = marked(f"{here}/123-456"), marked(f"{beside}/123-456")
    try:
        assert tools.kill_marked(str(here), f"{here}/123-789") == []
        assert tools.kill_marked(str(here)) == [earlier.pid]  # not a scope inside its root's
        assert earlier.wait(timeout=5) == -9 and other.poll() is None
        assert tools.kill_marked(str(beside), f"{beside}/123-456") == [other.pid]
        assert other.wait(timeout=5) == -9
    finally:
        earlier.kill()
        other.kill()
