"""How a talk starts, and how it ends."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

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


@pytest.mark.parametrize("local", [True, False])
def test_the_page_hears_that_the_talk_is_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], local: bool
) -> None:
    async def whole() -> None:
        async with FakeVoice() as voice:
            monkeypatch.setattr(shutil, "which", lambda name: name)
            monkeypatch.setattr(cli.VoiceProcess, "dial", lambda _: voice.dial())
            claude = Mock(side_effect=lambda *a, **kw: Talk(*a, **kw, transport=FakeClaude()))
            monkeypatch.setattr(cli, "Talk", claude)
            with socket.create_server(("127.0.0.1", 0)) as free:
                port = free.getsockname()[1]
            arguments = [str(tmp_path), f"--port={port}", f"--out={tmp_path}", "--quiet"]
            if local:
                arguments.append("--local")
                monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "ordinary"))
                monkeypatch.setattr(cli.Node, "start", AsyncMock())
                monkeypatch.setattr(cli.Node, "watch", lambda *_: None)
                monkeypatch.setattr(cli.Node, "asks", lambda _, repo: {})
            monkeypatch.setattr("sys.argv", ["flatshare-talk", *arguments])
            talk = asyncio.create_task(cli.talk(cli.arguments()))
            printed = ""
            while "Ctrl-C" not in printed:
                await asyncio.sleep(0.01)
                printed += capsys.readouterr().out
            key = printed.split("/#")[1].split()[0]
            options = claude.call_args.kwargs
            if local:
                assert json.loads(options["settings"]) == {
                    "permissions": {"ask": ["Bash", "Edit", "Write"]}
                }
                assert "allowed_tools" not in options
                assert claude.call_args.args[1].preview is not None
            else:
                assert "settings" not in options
                assert claude.call_args.args[1].preview is None
            home = f"http://127.0.0.1:{port}"
            line = f"{home.replace('http', 'ws')}/line?key={key}"
            async with connect(line, origin=home, proxy=None) as page:
                assert json.loads(await page.recv())["type"] == "past"
                os.kill(os.getpid(), signal.SIGINT)
                assert json.loads(await page.recv())["of"]["event"] == "talk.close"
            await talk

    asyncio.run(whole())


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_partial_journal_write_cannot_lose_the_samples_or_hide_an_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "python/flatshare_talk/rehearsal"))
    import run

    out = tmp_path / "trial"

    async def hold(_: cli.Rehearsal, talk: Talk) -> None:
        path = out / "shop/shop.db"
        original = path.read_bytes()
        path.write_bytes(b"")
        await asyncio.sleep(0.15)
        path.write_bytes(original)
        stream = talk.journal._file

        class Full:
            def write(self, line: str) -> None:
                assert stream is not None
                stream.write(line[:9])
                raise OSError("out of space")

        with monkeypatch.context() as patch:
            patch.setattr(talk.journal, "_file", Full())
            talk.journal.note("you.say")
        talk.journal.note("you.said", text="Wait.\u2028Please.")
        if interrupted:
            raise RuntimeError("lost the node")

    scene = tmp_path / "scene.json"
    scene.write_text('{"language":"en","lines":[]}')
    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(cli, "Talk", lambda *a, **kw: Talk(*a, **kw, transport=FakeClaude()))
    monkeypatch.setattr(Talk, "start", AsyncMock())
    monkeypatch.setattr(cli.Rehearsal, "hold", hold)
    monkeypatch.setattr(cli.Rehearsal, "save", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["run.py", str(scene), str(out)])
    with pytest.raises(SystemExit, match="lost the node" if interrupted else "incomplete journal"):
        run.main()
    assert "talk.close" in (out / "talk.jsonl").read_text()
    result = json.loads((out / "summary.json").read_text())
    assert result["completed"] is False
    assert result["first_change_s"] == result["emptied_s"] > 0
    assert result["migrated_s"] is None
    assert result["lines"][0]["said"] == "Wait.\u2028Please."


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


def test_an_unattended_rehearsal_denies_calls_that_need_a_click() -> None:
    assert cli.ALIKE["permission_mode"] == "dontAsk"
    assert cli.ALIKE["allowed_tools"] == ["Bash", "Edit", "Write"]


def test_a_local_talk_cannot_also_choose_a_remote_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["flatshare-talk", "--local", "--model", "remote"])
    with pytest.raises(SystemExit) as error:
        cli.arguments()
    assert error.value.code == 2


@pytest.mark.parametrize("why", ["interrupt", "error", "rehearsal"])
def test_a_local_start_ends_with_the_talk_even_before_the_voice_starts(
    why: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped = []

    async def load(_: cli.Node) -> None:
        if why == "error":
            raise RuntimeError("No gateway")
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(60)

    monkeypatch.setattr(shutil, "which", lambda name: name)
    monkeypatch.setattr(cli.Node, "start", load)
    monkeypatch.setattr(cli.Node, "stop", lambda self: stopped.append(self))
    monkeypatch.setattr(cli, "Talk", lambda *_a, **_kw: pytest.fail("started an agent"))
    args = ["flatshare-talk", "--port=0", "--local", "--out", str(tmp_path)]
    monkeypatch.setattr("sys.argv", args)
    if why == "error":
        with pytest.raises(SystemExit, match="No gateway"):
            cli.main()
    elif why == "rehearsal":
        scene = tmp_path / "scene.json"
        scene.write_text('{"lines":[]}')
        args += ["--rehearse", str(scene)]
        with pytest.raises(SystemExit, match="rehearsal was interrupted"):
            cli.main()
    else:
        cli.main()
    assert len(stopped) == 1
