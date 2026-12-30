"""The node of a talk: the agent's model beside the voice."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from flatshare_talk import cli, models, node
from flatshare_talk.journal import Journal
from flatshare_talk.node import Node

from .fakes import FakeClaude, FakeVoice, program, until


class Gateway:
    """The node's, on its socket in a folder of its own."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, Any]] = []
        self.ready = True
        self.missing: set[str] = set()
        self.context = 100_000

    async def __aenter__(self) -> Gateway:
        # A Unix socket's path is a short one.
        self._folder = tempfile.TemporaryDirectory(dir="/tmp")
        self.folder = Path(self._folder.name).resolve()
        (self.folder / "engine.sock").touch()
        self.pair = {
            "pid": os.getpid(),
            "engine_pid": os.getpid(),
            "socket_id": node.socket_id(self.folder),
            "instance": "a" * 32,
            "engine": str(self.folder / "engine.sock"),
            "tcp": "127.0.0.1:18080",
            "max_reply_tokens": 2048,
        }
        (self.folder / "engine.lock").touch()
        self.report = self.folder / "scheduler/effective.json"
        self.report.parent.mkdir()
        self.report.write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "scheduler": {"policy": "priority"},
                    "make_room": {"hint_hold_ms": 1000},
                }
            )
        )
        (self.folder / "gateway.toml").write_text(
            '[[listen]]\ntcp = "127.0.0.1:19000"\n[classes.interactive]\nmax_reply_tokens = 4096\n'
        )
        (self.folder / "interactive-key").write_text("a key\n")
        socket = self.folder / "gateway.sock"
        self._server = await asyncio.start_unix_server(self._answers, socket)
        return self

    async def __aexit__(self, *_: Any) -> None:
        self._server.close()
        await self._server.wait_closed()
        self._folder.cleanup()

    async def _answers(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode()
        size = int(head.split("Content-Length: ")[1].split("\r\n")[0])
        body = (await reader.readexactly(size)).decode()
        path = head.split()[1]
        if path.startswith("/local/"):
            prefix = "/local/" + "a" * 32
            assert path.startswith(prefix + "/v1/")
            path = path.removeprefix(prefix)
        else:
            assert path in ("/ready", "/ready?local")
        self.asked.append((path, json.loads(body) if body else None))
        status = "200 OK" if self.ready else "503 Service Unavailable"
        if path in self.missing:
            status = "404 Not Found"
        if path == "/ready?local":
            assert "Authorization: Bearer a key" in head
            answer = json.dumps(self.pair)
        elif path == "/v1/models":
            answer = json.dumps({"data": [{"id": "a-model", "max_model_len": self.context}]})
        else:
            answer = "{}"
        writer.write(f"HTTP/1.1 {status}\r\n\r\n{answer}".encode())
        writer.close()


def test_a_talk_uses_the_node_that_runs_already() -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            gateway.ready = False
            here = Node(gateway.folder)
            starts = asyncio.create_task(here.start())
            await until(lambda: gateway.asked)
            assert not starts.done(), "its model still loads"
            gateway.ready = True
            await starts
            here.stop()
            assert here._process is None
            other = Node(gateway.folder)
            await other.start()
            other.stop()
            assert other._process is None, "it was there before, and stays"
            asks = other.asks()
            # The file already names a different port and limit than the gateway in service.
            assert asks["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18080/local/" + "a" * 32
            assert asks["ANTHROPIC_AUTH_TOKEN"] == "a key"
            assert asks["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == other.model == "a-model"
            assert asks["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "100000"
            assert asks["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "2048"
            assert asks["CLAUDE_CONFIG_DIR"] == str(gateway.folder.resolve() / "claude")
            assert asks["ANTHROPIC_CUSTOM_HEADERS"] == "X-Flatshare-Class: interactive"

    asyncio.run(whole())


@pytest.mark.parametrize(
    "alias", ["claude", "claude/projects", "claude/projects/shop", "ordinary", "relative"]
)
def test_a_local_session_cannot_reuse_the_ordinary_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    (ordinary / "history.jsonl").write_text("other model")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(ordinary))

    async def whole() -> None:
        async with Gateway() as gateway:
            if alias == "relative":
                monkeypatch.setenv("CLAUDE_CONFIG_DIR", "claude")
            elif alias == "ordinary":
                monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(gateway.folder / "claude"))
            else:
                shared = gateway.folder / alias
                shared.parent.mkdir(parents=True, exist_ok=True)
                shared.symlink_to(ordinary, target_is_directory=True)
            here = Node(gateway.folder)
            try:
                with pytest.raises(RuntimeError, match="separate Claude Code profile"):
                    await here.start()
                    here.asks(gateway.folder)
            finally:
                here.stop()

    asyncio.run(whole())
    assert (ordinary / "history.jsonl").read_text() == "other model"


@pytest.mark.parametrize(
    "alias",
    ["project", "session", "hardlink", "unrelated", "missing", "renamed", "renamed record"],
)
def test_ordinary_links_cannot_share_a_local_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str
) -> None:
    ordinary = tmp_path / "ordinary"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(ordinary))
    folder = tmp_path / "node"
    local = folder / "claude"
    project = local / "projects/shop"
    project.mkdir(parents=True)
    record = project / "session.jsonl"
    record.write_text("local")
    other = ordinary / "projects/shop"
    other.parent.mkdir(parents=True)
    if alias == "missing":
        other.symlink_to(local / "projects/next", target_is_directory=True)
    elif alias == "renamed":
        other.with_name("archive").symlink_to(project, target_is_directory=True)
    elif alias == "project":
        other.symlink_to(project, target_is_directory=True)
    else:
        other.mkdir()
        shared = other / record.name
        if alias == "hardlink":
            shared.hardlink_to(record)
        elif alias == "renamed record":
            shared.with_name("other.jsonl").hardlink_to(record)
        elif alias == "session":
            shared.symlink_to(record)
        else:
            shared.symlink_to(ordinary / "own.jsonl")
            (ordinary / "own.jsonl").write_text("ordinary")
            assert node.profile(folder, tmp_path) == local
            return
    with pytest.raises(RuntimeError, match="separate Claude Code profile"):
        node.profile(folder, tmp_path)


@pytest.mark.parametrize("shared", [False, True])
def test_an_archived_project_can_refer_back_to_a_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: bool
) -> None:
    ordinary = tmp_path / "ordinary"
    histories = ordinary / "projects"
    histories.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(ordinary))
    folder = tmp_path / "node"
    local = folder / "claude"
    project = local / "projects/shop"
    project.mkdir(parents=True)
    record = project / "session.jsonl"
    record.write_text("local")
    archive = tmp_path / "archive"
    archive.mkdir()
    (histories / "shop").symlink_to(archive, target_is_directory=True)
    (archive / "back").symlink_to(histories, target_is_directory=True)
    if shared:
        (archive / record.name).hardlink_to(record)
        with pytest.raises(RuntimeError, match="separate Claude Code profile"):
            node.profile(folder, tmp_path)
    else:
        (archive / record.name).write_text("ordinary")
        assert node.profile(folder, tmp_path) == local


def test_a_new_local_profile_cannot_share_a_case_insensitive_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "node"
    folder.mkdir()
    if not (tmp_path / "Node").exists():
        pytest.skip("the filesystem distinguishes letter case")
    repo = tmp_path / "shop"
    repo.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "../node/Claude")
    with pytest.raises(RuntimeError, match="separate Claude Code profile"):
        node.profile(folder, repo)


@pytest.mark.parametrize(("language", "speaker"), [("zh", "serena"), ("en", "ryan")])
def test_the_local_page_and_resume_command_use_the_same_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    language: str,
    speaker: str,
) -> None:
    repo = tmp_path / "Ada's shop"
    repo.mkdir()
    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "../ordinary")
    restrictions = {"deny": ["Read(./private)", "Bash(echo test)"], "ask": ["Grep"]}
    user = {
        "permissions": {**restrictions, "allow": ["Bash"], "defaultMode": "acceptEdits"},
        "env": {"EXAMPLE": "ordinary"},
        "hooks": {"Stop": []},
    }
    (ordinary / "settings.json").write_text(json.dumps(user), encoding="utf-8-sig")
    # The language saved in a different talk must not override the page's last choice.
    other = "en" if language == "zh" else "zh"
    monkeypatch.setattr(cli, "language", lambda: other)
    args = [str(repo), "--local", "--port=0", "--quiet", "--out", str(tmp_path), "--voice", speaker]
    # A CLI update during a long install can remove the name from PATH.
    lookup = iter(["/usr/bin/true", None])
    monkeypatch.setattr(cli.shutil, "which", lambda _: next(lookup))
    talk = cli.Talk
    started = []

    def open_talk(*args: Any, **kwargs: Any) -> cli.Talk:
        held = talk(*args, transport=FakeClaude(), **kwargs)
        started.append(held)
        return held

    async def page(self: cli.Server, **kwargs: Any) -> None:
        assert started[0].agent.repo == repo.resolve()
        options = started[0].agent._client.options
        assert options.model == "a-model"
        assert options.cli_path == "/usr/bin/true"
        assert options.env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18080/local/" + "a" * 32
        assert options.env["ANTHROPIC_AUTH_TOKEN"] == "a key"
        local = Path(options.env["CLAUDE_CONFIG_DIR"])
        assert local != ordinary and not (local / "settings.json").exists()
        assert json.loads(options.settings) == {
            "permissions": {"ask": [*cli.ACTIONS, "Grep"], "deny": restrictions["deny"]}
        }
        assert "Bash" in options.tools and not options.allowed_tools
        assert callable(options.can_use_tool)
        assert started[0].line.language == other
        await started[0].told({"type": "language", "language": language})
        started[0].agent.session = "session-id"

    async def whole() -> None:
        async with Gateway() as gateway, FakeVoice() as voice:
            monkeypatch.setenv("FLATSHARE_NODE", str(gateway.folder))
            monkeypatch.setattr(cli.VoiceProcess, "dial", lambda _: voice.dial())
            monkeypatch.setattr(cli, "Talk", open_talk)
            monkeypatch.setattr(cli.Server, "serve", page)
            # Another talk still owns the default port when this one resumes.
            with socket.create_server(("127.0.0.1", 0)) as first:
                monkeypatch.setattr(cli, "PORT", first.getsockname()[1])
                await cli.talk(cli.arguments(args))
                printed = capsys.readouterr().out.split("Its session goes on with: ")[1].strip()
                resume = shlex.split(printed)
                options = cli.arguments(resume[3:])
                with cli.listen(options.port) as second:
                    assert second.getsockname() != first.getsockname()
            assert resume[:3] == ["env", f"FLATSHARE_NODE={gateway.folder}", str(cli.ROOT / "talk")]
            assert (options.language, options.voice) == (language, speaker)
            assert options.local and options.quiet and options.port == 0
            assert options.repo == repo and options.resume == "session-id"
            assert options.out is None and not options.last

    asyncio.run(whole())


def test_settings_relative_rules_keep_their_original_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    ordinary = tmp_path / "user [1] (test)*"
    ordinary.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", f"../{ordinary.name}")
    same = ["Read(./notes/**)", "Read(//tmp/**)", "Edit(~/.cache/*)", "Bash(/bin/echo *)"]
    rules = {"deny": ["Read(/notes/**)", *same], "ask": ["Edit(/notes/*.md)"]}
    (ordinary / "settings.json").write_text(json.dumps({"permissions": rules}))

    permissions = json.loads(cli.local_settings(repo))["permissions"]
    root = f"/{tmp_path.resolve()}" + r"/user [[]1] \(test\)\\*"
    assert permissions["deny"] == [f"Read({root}/notes/**)", *same]
    assert permissions["ask"] == [*cli.ACTIONS, f"Edit({root}/notes/*.md)"]


@pytest.mark.parametrize(
    "contents",
    [
        "{",
        "null",
        '{"permissions":[]}',
        '{"permissions":{"deny":"Read"}}',
        '{"permissions":{"ask":[1]}}',
    ],
)
def test_a_broken_permission_file_never_silently_drops_a_rule(
    contents: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    ordinary = tmp_path / ".claude"
    ordinary.mkdir()
    (ordinary / "settings.json").write_text(contents)
    with pytest.raises(RuntimeError, match=r"settings\.json"):
        cli.local_settings(tmp_path / "repo")


@pytest.mark.parametrize(
    ("begin", "end"),
    [
        ("you.start", "line.close"),
        ("you.start", "line.lost"),
        ("voice.start", "voice.stop"),
        ("voice.start", "talk.close"),
    ],
)
def test_while_somebody_speaks_the_engine_is_told_so(
    monkeypatch: pytest.MonkeyPatch, begin: str, end: str
) -> None:
    monkeypatch.setattr(node, "HOLD_S", 0.02)

    async def whole() -> None:
        async with Gateway() as gateway:
            here, journal = Node(gateway.folder), Journal()
            await here.start()
            journal.read(here.reads)
            gateway.asked.clear()
            journal.note(begin)
            await until(lambda: len(gateway.asked) > 3)
            assert {path for path, _ in gateway.asked} == {"/v1/completions"}
            told = gateway.asked[0][1]
            assert (told["model"], told["max_tokens"]) == ("a-model", 1)
            journal.note(end)
            await asyncio.sleep(0.02)
            gateway.asked.clear()
            await asyncio.sleep(0.1)
            assert not gateway.asked
        journal.note("voice.start")  # the node is gone, and the talk goes on
        await asyncio.sleep(0.05)
        journal.note("line.close", heard=40)

    asyncio.run(whole())


def test_a_silent_news_connection_leaves_the_whole_budget_for_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node, "HOLD_S", 0.02)
    monkeypatch.setattr(node, "LONGEST_S", 0.15)

    async def whole() -> None:
        async with Gateway() as gateway:
            here = Node(gateway.folder)
            await here.start()
            try:
                gateway.asked.clear()
                here.reads({"event": "line.open", "why": "news"})
                await asyncio.sleep(0.2)
                assert not gateway.asked
                here.reads({"event": "voice.start"})
                await until(lambda: len(gateway.asked) >= 2)
                here.reads({"event": "voice.stop"})
                await asyncio.sleep(0.04)
                here.reads({"event": "you.start"})
                here.reads({"event": "line.lost"})
                here.reads({"event": "line.open", "why": "you"})
                gateway.asked.clear()
                await until(lambda: len(gateway.asked) >= 2)
            finally:
                here.stop()

    asyncio.run(whole())


@pytest.mark.parametrize(
    ("code", "why"), [(1, "error above"), (2, "gateway.log"), (3, "engine.log")]
)
def test_a_node_that_does_not_start_says_where_to_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, why: str
) -> None:
    monkeypatch.setattr(models, "PYTHON", (str(program(tmp_path / "python", f"exit {code}")),))
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        here = Node(Path(folder))
        with pytest.raises(RuntimeError, match=why):
            asyncio.run(here.start())
        here.stop()


@pytest.mark.parametrize("over", ["the talk", "the engine", "the gateway"])
def test_the_node_ends_as_a_whole(tmp_path: Path, over: str) -> None:
    """With the talk, also when that is killed, and when one of its two programs ends."""
    for name, does in {"engine": "wait $!", "gateway": "wait $!"}.items():
        ends = (
            f"while ! test -e {tmp_path}/end; do sleep 0.02; done; kill $!; exit 3"
            if over == f"the {name}"
            else does
        )
        program(
            tmp_path / name,
            f"trap 'echo over; kill $!; exit' TERM; echo began; sleep 60 & {ends}",
        )
    script = f"""
from pathlib import Path
from flatshare_talk import node
folder = Path({str(tmp_path)!r})
node.install = lambda _: (folder / "engine", folder / "gateway", folder)
node.main()
"""
    control, peer = socket.socketpair()
    with peer:
        began = subprocess.Popen(
            [sys.executable, "-c", script, tmp_path], stdin=peer, start_new_session=True
        )
    assert control.recv(1) == b"R"

    async def whole() -> None:
        logs = [tmp_path / "engine.log", tmp_path / "gateway.log"]
        await until(lambda: all(log.exists() and "began" in log.read_text() for log in logs))
        if over == "the talk":
            control.close()
        else:
            (tmp_path / "end").touch()
        await until(lambda: began.poll() is not None)
        assert began.returncode == {"the talk": 0, "the gateway": 2, "the engine": 3}[over]
        assert "over" in logs[0 if over == "the gateway" else 1].read_text()

    with control:
        asyncio.run(whole())


@pytest.mark.parametrize("end", ["deadline", "line.lost"])
def test_a_signal_that_only_connects_after_its_turn_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    connecting, resume, closed = threading.Event(), threading.Event(), threading.Event()
    sent = []

    class Late(node.Gateway):
        def connect(self) -> None:
            connecting.set()
            assert resume.wait(10)

        def request(self, *args: Any, **kwargs: Any) -> None:
            sent.append(args)
            raise OSError

        def close(self) -> None:
            closed.set()

    async def whole() -> None:
        async with Gateway() as gateway:
            here = Node(gateway.folder)
            await here.start()
            now = 1.0
            monkeypatch.setattr(node, "time", SimpleNamespace(monotonic=lambda: now))
            monkeypatch.setattr(node, "Gateway", Late)
            here.reads({"event": "you.start"})
            await until(connecting.is_set)
            if end == "deadline":
                now += node.LONGEST_S
            else:
                here.reads({"event": end})
            resume.set()
            await until(closed.is_set)
            here.stop()
            assert not sent

    asyncio.run(whole())


def test_a_room_that_never_falls_silent_cannot_hold_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node, "HOLD_S", 0.02)
    monkeypatch.setattr(node, "LONGEST_S", 0.15)

    async def whole() -> None:
        async with Gateway() as gateway:
            here = Node(gateway.folder)
            await here.start()
            gateway.asked.clear()
            here.reads({"event": "you.start"})
            await until(lambda: gateway.asked)
            await until(lambda: here._speaking and here._speaking.done())
            gateway.asked.clear()
            here.reads({"event": "voice.start"})
            await asyncio.sleep(0.06)
            assert not gateway.asked
            here.reads({"event": "line.lost"})
            here.reads({"event": "line.open"})
            await asyncio.sleep(0.06)
            assert not gateway.asked, "a reconnect during the same speech cannot extend the hold"
            here.reads({"event": "you.stop"})
            here.reads({"event": "voice.stop"})
            here.reads({"event": "voice.start"})
            await asyncio.sleep(0.06)
            assert not gateway.asked, "adjacent replies share one budget"
            here.reads({"event": "line.close"})
            await asyncio.sleep(0.03)
            here.reads({"event": "you.start"})
            await until(lambda: gateway.asked)
            here.stop()

    asyncio.run(whole())


def test_a_pause_can_reset_speech_priority_before_the_line_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(node, "HOLD_S", 0.02)
    monkeypatch.setattr(node, "LONGEST_S", 0.12)

    async def whole() -> None:
        async with Gateway() as gateway:
            here = Node(gateway.folder)
            await here.start()
            try:
                here.reads({"event": "you.start"})
                await until(lambda: here._speaking and here._speaking.done())
                here.reads({"event": "you.stop"})
                await asyncio.sleep(0.04)
                gateway.asked.clear()
                here.reads({"event": "you.start"})
                await until(lambda: gateway.asked, within=2)
            finally:
                here.stop()

    asyncio.run(whole())


def test_a_pause_across_the_sending_deadline_starts_a_fresh_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            here = Node(gateway.folder)
            await here.start()
            now = 0.0
            monkeypatch.setattr(node, "time", SimpleNamespace(monotonic=lambda: now))
            try:
                here.reads({"event": "you.start"})
                now = here._until - 1
                here.reads({"event": "you.stop"})
                now += 1.2
                here.reads({"event": "you.start"})
                assert here._until == now + node.LONGEST_S - node.HOLD_S
            finally:
                here.stop()

    asyncio.run(whole())


def test_new_node_uses_the_portable_engine_with_the_measured_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "node"
    monkeypatch.setattr(models, "cache", lambda: tmp_path / "cache")
    monkeypatch.setattr(node.shutil, "which", lambda name: name)
    calls = []
    run = subprocess.run

    def install(args: list, **kwargs: Any) -> None:
        calls.append(args)
        if args[1] == node.PORTABLE / "init.py":
            args.extend(["--port", str(port)])
            run(args, **kwargs)

    downloaded = []
    monkeypatch.setattr(subprocess, "run", install)
    monkeypatch.setattr(node.hub, "fetch", downloaded.extend)
    with socket.create_server(("127.0.0.1", 0)) as occupied:
        port = occupied.getsockname()[1]
        node.initialize(folder)
        with pytest.raises(SystemExit, match=f"gateway cannot listen on 127.0.0.1:{port}"):
            node.install(folder)
        assert not downloaded and len(calls) == 1
    python, gateway, model = node.install(folder)
    settings = tomllib.loads((folder / "gateway.toml").read_text())
    assert settings["listen"][0]["tcp"] == f"127.0.0.1:{port}"
    assert settings["classes"]["interactive"]["max_reply_tokens"] == 32_000
    assert downloaded == [("mlx-community/Qwen3.5-9B-4bit", node.REVISION, model)]
    assert gateway.name == "flatshare-gateway"
    command = node.engine_command(python, folder, model)
    assert command[:4] == [python, node.PORTABLE / "serve.py", folder, model]
    for flag, value in {
        "--max-model-len": "100000",
        "--kv-cache-memory": "4G",
        "--additional-config.make_room.hint_hold_ms": "1000",
        "--tool-call-parser": "qwen3_coder",
        "--default-chat-template-kwargs": '{"enable_thinking":false}',
    }.items():
        assert command[command.index(flag) + 1] == value
    assert "--language-model-only" in command


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("tcp", "example.org:443", "loopback"),
        ("tcp", "127.0.0.1:0", "loopback"),
        ("engine", "/another/engine.sock", "confirm this gateway"),
        ("pid", 0, "confirm this gateway"),
        ("pid", os.getppid(), "confirm this gateway"),
        ("engine_pid", 0, "confirm this gateway"),
        ("socket_id", "stale", "confirm this gateway"),
    ],
)
def test_a_local_agent_never_uses_an_unverified_route(
    field: str, value: str | int, reason: str
) -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            gateway.pair[field] = value
            with pytest.raises(RuntimeError, match=reason):
                await Node(gateway.folder).start()
            assert not any(path == "/v1/models" for path, _ in gateway.asked)

    asyncio.run(whole())


@pytest.mark.parametrize("part", ["parent", "socket"])
def test_the_engine_path_cannot_follow_a_movable_alias(tmp_path: Path, part: str) -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            if part == "parent":
                link = tmp_path / "current"
                link.symlink_to(gateway.folder)
                gateway.pair["engine"] = str(link / "engine.sock")
            else:
                (gateway.folder / "engine.sock").unlink()
                (gateway.folder / "engine.sock").symlink_to(tmp_path / "other.sock")
            with pytest.raises(RuntimeError, match="Cannot confirm"):
                await Node(gateway.folder).start()
            assert not any(path == "/v1/models" for path, _ in gateway.asked)

    asyncio.run(whole())


@pytest.mark.parametrize("wrong", ["stale", "absent", "policy", "off", "long", "short"])
def test_an_incompatible_node_cannot_silently_take_the_talk(wrong: str) -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            report = json.loads(gateway.report.read_text())
            if wrong == "stale":
                os.utime(gateway.report, (1, 1))
            elif wrong == "absent":
                gateway.report.unlink()
            elif wrong == "short":
                gateway.context = 16_384
            else:
                if wrong == "policy":
                    report["scheduler"]["policy"] = "fcfs"
                else:
                    report["make_room"]["hint_hold_ms"] = 5000 if wrong == "long" else 0
                gateway.report.write_text(json.dumps(report))
            expected = "auto-compact" if wrong == "short" else "hint_hold_ms"
            with pytest.raises(RuntimeError, match=expected):
                await Node(gateway.folder).start()

    asyncio.run(whole())


@pytest.mark.parametrize("separate", [False, True])
def test_a_live_scheduler_must_belong_to_the_paired_engine_group(separate: bool) -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            with subprocess.Popen(
                [sys.executable, "-c", "import sys; sys.stdin.read()"],
                stdin=subprocess.PIPE,
                start_new_session=separate,
            ) as worker:
                report = json.loads(gateway.report.read_text())
                report["pid"] = worker.pid
                gateway.report.write_text(json.dumps(report))
                here = Node(gateway.folder)
                try:
                    if separate:
                        with pytest.raises(RuntimeError, match="scheduler"):
                            await here.start()
                        assert not any(path == "/v1/models" for path, _ in gateway.asked)
                    else:
                        await here.start()
                        assert here._engine == worker.pid
                finally:
                    here.stop()

    asyncio.run(whole())


def test_a_gateway_that_never_recovers_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(node, "READY_S", -1)

    async def whole() -> None:
        async with Gateway() as gateway:
            gateway.ready = False
            with pytest.raises(RuntimeError, match="503"):
                await Node(gateway.folder).start()

    asyncio.run(whole())


def test_a_reload_can_remove_the_route_before_the_old_process_exits() -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            here = Node(gateway.folder)
            try:
                await here.start()
                ends = asyncio.Event()
                here.watch(ends)
                gateway.missing.add("/v1/completions")
                here.reads({"event": "you.start"})
                await until(lambda: gateway.asked.count(("/v1/models", None)) >= 2)
                assert not ends.is_set()
                gateway.missing.add("/v1/models")
                await until(ends.is_set)
                assert here.lost
            finally:
                here.stop()

    asyncio.run(whole())


def test_the_talk_ends_when_the_engine_socket_is_replaced_at_the_same_path() -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            here = Node(gateway.folder)
            try:
                await here.start()
                ends = asyncio.Event()
                here.watch(ends)
                socket = gateway.folder / "engine.sock"
                socket.rename(gateway.folder / "old.sock")
                socket.touch()
                await until(ends.is_set)
                assert here.lost
            finally:
                here.stop()

    asyncio.run(whole())


def test_a_replacement_voice_socket_receives_no_model_name() -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            here = Node(gateway.folder)
            try:
                await here.start()
                path = gateway.folder / "gateway.sock"
                path.rename(gateway.folder / "old.sock")
                received = []

                async def replacement(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
                    received.append(await reader.read(4096))
                    writer.close()

                async with await asyncio.start_unix_server(replacement, path):
                    here.reads({"event": "voice.start"})
                    await until(lambda: received or here.lost)
                    assert not any(received)
                    ends = asyncio.Event()
                    here.watch(ends)
                    await until(ends.is_set)
                    assert here.lost
            finally:
                here.stop()

    asyncio.run(whole())


@pytest.mark.parametrize("owner_field", ["pid", "engine_pid"])
def test_losing_the_owner_of_a_listener_ends_the_talk(
    owner_field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def whole() -> None:
        async with Gateway() as gateway:
            with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as owner:
                gateway.pair[owner_field] = owner.pid
                if owner_field == "pid":
                    monkeypatch.setattr(node.Gateway, "peer_pid", lambda _: owner.pid)
                here = Node(gateway.folder)
                try:
                    await here.start()
                    ends = asyncio.Event()
                    here.watch(ends)
                    await asyncio.sleep(0)
                    assert not ends.is_set()
                    owner.terminate()
                    owner.wait()
                    await until(ends.is_set)
                    assert here.lost
                finally:
                    owner.terminate()
                    here.stop()

    asyncio.run(whole())


def test_too_long_a_socket_path_is_explained_before_installation(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="FLATSHARE_NODE"):
        asyncio.run(Node(tmp_path / ("字" * 36)).start())


def test_a_gateway_that_just_started_keeps_its_logs() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp") as home, socket.socket(socket.AF_UNIX) as live:
        folder = Path(home)
        live.bind(str(folder / "gateway.sock"))
        live.listen()
        log = folder / "gateway.log"
        log.write_text("still running")
        with subprocess.Popen(
            [sys.executable, "-m", "flatshare_talk.node", folder],
            stdin=subprocess.PIPE,
            start_new_session=True,
        ) as other:
            try:
                assert other.wait(timeout=10) == 4
            finally:
                if other.poll() is None:
                    other.kill()
        assert log.read_text() == "still running"


def test_the_talk_can_stop_a_first_install() -> None:
    script = """
import time
from pathlib import Path
from flatshare_talk import node
flock = node.fcntl.flock
def attempting(file, flags):
    try:
        flock(file, flags)
    except BlockingIOError:
        Path(file.name).with_name("waiting").touch()
        raise
node.fcntl.flock = attempting
def install(folder):
    (folder / "installing").touch(exist_ok=False)
    time.sleep(60)
node.install = install
node.main()
"""
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as home,
        socket.socket(socket.AF_UNIX) as listener,
        subprocess.Popen(
            [sys.executable, "-c", script, home], stdin=subprocess.PIPE, start_new_session=True
        ) as child,
    ):
        tmp_path = Path(home)

        async def interrupt() -> None:
            try:
                await until(lambda: (tmp_path / "installing").exists())
                with subprocess.Popen(
                    [sys.executable, "-c", script, tmp_path],
                    stdin=subprocess.PIPE,
                    start_new_session=True,
                ) as other:
                    try:
                        await until(lambda: (tmp_path / "waiting").exists())
                        assert other.poll() is None
                        listener.bind(str(tmp_path / "gateway.sock"))
                        listener.listen()
                        await until(lambda: other.poll() is not None)
                        assert other.returncode == 4
                    finally:
                        if other.poll() is None:
                            other.kill()
                assert child.poll() is None
                assert child.stdin
                child.stdin.close()
                await until(lambda: child.poll() is not None)
                assert child.returncode == 0
            finally:
                if child.poll() is None:
                    child.kill()

        asyncio.run(interrupt())


def test_losing_the_talk_ends_a_download_and_all_its_writers(tmp_path: Path) -> None:
    """A worker blocked on the network must not keep appending after the cache lock is free."""
    script = f"""
import os, subprocess, threading, time
from pathlib import Path
from flatshare_talk import node
folder = Path({str(tmp_path)!r})
node.models.cache = lambda: folder / 'cache'
node.shutil.which = lambda tool: tool
def fetch(_):
    def writing():
        (folder / 'writing').touch()
        time.sleep(60)
    threading.Thread(target=writing,daemon=False).start()
    time.sleep(60)
node.hub.fetch = fetch
node.subprocess.run = lambda *args, **kwargs: None
node.main()
"""
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    (tmp_path / "gateway.toml").write_text(
        f'upstream = "unix:{tmp_path}/engine.sock"\n[[listen]]\ntcp = "127.0.0.1:{port}"\n'
        f'[[listen]]\nunix = "{tmp_path}/gateway.sock"\n'
    )
    tmp_path.chmod(0o700)
    with subprocess.Popen(
        [sys.executable, "-c", script, tmp_path], stdin=subprocess.PIPE, start_new_session=True
    ) as child:

        async def interrupt() -> None:
            try:
                await until(lambda: (tmp_path / "writing").exists() or child.poll() is not None)
                assert child.poll() is None and child.stdin
                # The same agent download must wait, but a default talk may fetch its voice.
                with (
                    (tmp_path / "cache/engine.lock").open("w") as engine,
                    pytest.raises(BlockingIOError),
                ):
                    fcntl.flock(engine, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (tmp_path / "cache/lock").open("w") as voice:
                    fcntl.flock(voice, fcntl.LOCK_EX | fcntl.LOCK_NB)
                child.stdin.close()
                await until(lambda: child.poll() is not None)
                assert child.returncode == -signal.SIGTERM
            finally:
                if child.poll() is None:
                    child.kill()

        asyncio.run(interrupt())


def test_the_gateway_does_not_inherit_the_talk_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = tmp_path / "sid"
    helper = program(
        tmp_path / "node",
        f'"{sys.executable}" -c "import os; print(os.getsid(0))" > "{session}"; cat',
    )
    monkeypatch.setattr(models, "PYTHON", (str(helper),))

    async def whole() -> None:
        with tempfile.TemporaryDirectory(dir="/tmp") as folder:
            here = Node(Path(folder))
            task = asyncio.create_task(here.start())
            try:
                await until(lambda: session.exists() and session.stat().st_size)
                assert int(session.read_text()) != os.getsid(0)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                here.stop()

    asyncio.run(whole())


def test_a_missing_listener_times_out_after_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = program(tmp_path / "node", "printf R >&0; cat")
    monkeypatch.setattr(models, "PYTHON", (str(helper),))
    monkeypatch.setattr(node, "READY_S", 0)
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        here = Node(Path(folder))
        try:
            with pytest.raises(RuntimeError, match=r"gateway\.sock"):
                asyncio.run(here.start())
        finally:
            here.stop()


def test_a_port_can_be_chosen_at_bind_time() -> None:
    assert node.loopback("127.0.0.1:0", binding=True) == 0


def test_a_different_voice_socket_is_refused_before_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node.shutil, "which", lambda name: name)
    tmp_path.chmod(0o700)
    (tmp_path / "gateway.toml").write_text(
        f'upstream = "unix:{tmp_path}/engine.sock"\n[[listen]]\nunix = "{tmp_path}/other.sock"\n'
    )
    with pytest.raises(SystemExit, match=r"gateway\.sock"):
        node.install(tmp_path)


def test_shutdown_during_spawn_still_reaps_the_child(tmp_path: Path) -> None:
    """Deliver SIGTERM after fork but before Popen returns to the supervisor."""
    script = f"""
import os, signal, subprocess, sys
from pathlib import Path
from flatshare_talk import node
folder = Path({str(tmp_path)!r})
node.install = lambda _: (folder / "engine", folder / "gateway", folder)
spawn = subprocess.Popen
def interrupt(cmd, **kwargs):
    child = spawn([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
    (folder / "pid").write_text(str(child.pid))
    os.kill(os.getpid(), signal.SIGTERM)
    return child
node.subprocess.Popen = interrupt
node.main()
"""
    control, peer = socket.socketpair()
    with (
        control,
        peer,
        subprocess.Popen(
            [sys.executable, "-c", script, tmp_path], stdin=peer, start_new_session=True
        ) as owner,
    ):
        peer.close()
        assert owner.wait(timeout=15) == 0
        pid = int((tmp_path / "pid").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize("why", ["local node stopped", "rehearsal was interrupted"])
def test_an_interrupted_rehearsal_does_not_report_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    scene = tmp_path / "scene.json"
    scene.write_text('{"lines":[]}')
    monkeypatch.setattr(
        "sys.argv", ["flatshare-talk", "--local", "--out", str(tmp_path), "--rehearse", str(scene)]
    )
    monkeypatch.setattr(cli.shutil, "which", lambda _: "/usr/bin/true")
    talk = cli.Talk
    monkeypatch.setattr(cli, "Talk", lambda *a, **kw: talk(*a, transport=FakeClaude(), **kw))

    async def whole() -> None:
        async with Gateway() as gateway, FakeVoice() as voice:
            monkeypatch.setenv("FLATSHARE_NODE", str(gateway.folder))
            monkeypatch.setattr(cli.VoiceProcess, "dial", lambda _: voice.dial())
            with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"]) as owner:
                gateway.pair["engine_pid"] = owner.pid

                async def hold(self: cli.Rehearsal, _: cli.Talk) -> None:
                    if why == "local node stopped":
                        owner.terminate()
                        owner.wait()
                    else:
                        os.kill(os.getpid(), signal.SIGTERM)
                    await asyncio.sleep(10)

                monkeypatch.setattr(cli.Rehearsal, "hold", hold)
                try:
                    with pytest.raises(SystemExit, match=why):
                        await cli.talk(cli.arguments())
                finally:
                    owner.terminate()

    asyncio.run(whole())
    assert "talk.close" in (tmp_path / "talk.jsonl").read_text()
