"""How a talk starts, and how it ends."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import shutil
import signal
import socket
import subprocess
from pathlib import Path

import pytest
from websockets.asyncio.client import connect

from flatshare_talk import cli
from flatshare_talk.journal import Journal
from flatshare_talk.talk import Talk

from .fakes import FakeClaude, FakeVoice, program

ROOT = Path(__file__).resolve().parents[3]


def test_ctrl_c_ends_what_is_going_on() -> None:
    async def whole() -> None:
        ends, left = asyncio.Event(), []

        async def loads() -> None:
            try:
                await asyncio.sleep(60)
            finally:
                left.append(True)

        asyncio.get_running_loop().call_later(0.01, ends.set)
        await cli.unless(ends, loads())
        assert left

    asyncio.run(whole())


def test_a_start_that_fails_says_why() -> None:
    async def whole() -> None:
        async def loads() -> None:
            raise RuntimeError("no voice")

        with pytest.raises(RuntimeError, match="no voice"):
            await cli.unless(asyncio.Event(), loads())

    asyncio.run(whole())


def test_only_somebody_with_claude_code_can_talk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setattr("sys.argv", ["flatshare-talk", str(tmp_path)])
    with pytest.raises(SystemExit, match="Claude Code is not installed"):
        cli.main()
    monkeypatch.setattr("sys.argv", ["flatshare-talk", str(tmp_path / "none")])
    with pytest.raises(SystemExit, match="is no folder"):
        cli.main()


def test_a_talk_begins_in_the_language_in_which_the_last_one_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "TALKS", tmp_path)
    for terminal, yours in {"zh_CN.UTF-8": "zh", "de_DE.UTF-8": "en", "C": "en"}.items():
        monkeypatch.setenv("LANG", terminal)
        assert cli.language() == yours
    held = Journal(tmp_path / "2026-12-28-090000.jsonl")
    held.note("talk.open", repo="/repo", voice="AmphionLive 4B", language="en", at=0)
    assert cli.language() == "en"
    held.note("talk.language", language="zh")
    held.note("you.text", turn=1, since=1, text='{"event": "talk.language", "language": "en"}')
    assert cli.language() == "zh"
    Journal(tmp_path / "2026-12-28-100000.jsonl")  # this one never began
    assert cli.language() == "zh"


def test_a_second_talk_learns_at_once_that_the_port_is_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: name)
    with socket.create_server(("127.0.0.1", 0)) as first:
        port = first.getsockname()[1]
        monkeypatch.setattr("sys.argv", ["flatshare-talk", str(tmp_path), f"--port={port}"])
        with pytest.raises(SystemExit, match=f"No page on port {port}: .* in use"):
            cli.main()


def test_the_page_hears_that_the_talk_is_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def whole() -> None:
        async with FakeVoice() as voice:
            monkeypatch.setattr(shutil, "which", lambda name: name)
            monkeypatch.setattr(cli.VoiceProcess, "dial", lambda _: voice.dial())
            claude = functools.partial(Talk, transport=FakeClaude())
            monkeypatch.setattr(cli, "Talk", claude)
            with socket.create_server(("127.0.0.1", 0)) as free:
                port = free.getsockname()[1]
            arguments = [str(tmp_path), f"--port={port}", f"--out={tmp_path}", "--quiet"]
            monkeypatch.setattr("sys.argv", ["flatshare-talk", *arguments])
            talk = asyncio.create_task(cli.talk(cli.arguments()))
            printed = ""
            while "Ctrl-C" not in printed:
                await asyncio.sleep(0.01)
                printed += capsys.readouterr().out
            key = printed.split("/#")[1].split()[0]
            home = f"http://127.0.0.1:{port}"
            line = f"{home.replace('http', 'ws')}/line?key={key}"
            async with connect(line, origin=home, proxy=None) as page:
                assert json.loads(await page.recv())["type"] == "past"
                os.kill(os.getpid(), signal.SIGINT)
                assert json.loads(await page.recv())["of"]["event"] == "talk.close"
            await talk

    asyncio.run(whole())


def test_an_agent_that_does_not_start_ends_the_talk_in_a_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def forever(_: cli.VoiceProcess) -> None:
        await asyncio.sleep(60)

    claude = program(tmp_path / "claude", "exit 1")
    monkeypatch.setattr(shutil, "which", lambda _: str(claude))
    monkeypatch.setattr(cli.VoiceProcess, "dial", forever)
    arguments = [str(tmp_path), "--port=0", f"--out={tmp_path / 'talk'}", "--quiet"]
    monkeypatch.setattr("sys.argv", ["flatshare-talk", *arguments])
    with pytest.raises(SystemExit, match="Claude Code did not start"):
        cli.main()


def test_the_agent_works_in_your_environment_and_not_in_flatshares(tmp_path: Path) -> None:
    shutil.copy(ROOT / "talk", tmp_path)
    program(tmp_path / "bin/uname", "echo Darwin arm64")
    program(tmp_path / "bin/uv", 'echo "uv in ${VIRTUAL_ENV-none}: $1"')
    talk = "python/flatshare_talk/.venv/bin/flatshare-talk"
    program(tmp_path / talk, 'echo "talk in $VIRTUAL_ENV: $*"')
    env = {"VIRTUAL_ENV": "/yours", "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"}
    ran = subprocess.run(
        [tmp_path / "talk", "/repo", "--quiet"], env=env, capture_output=True, text=True, check=True
    )
    assert ran.stdout.splitlines() == ["uv in none: sync", "talk in /yours: /repo --quiet"]
