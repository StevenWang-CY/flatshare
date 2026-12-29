"""Stand-ins for the programs that a talk runs."""

from __future__ import annotations

import asyncio
import itertools
import json
import tempfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import numpy as np
from claude_agent_sdk import Transport
from websockets.asyncio.client import ClientConnection, unix_connect
from websockets.asyncio.server import ServerConnection, unix_serve

from flatshare_talk.ear import BLOCK


class FakeClaude(Transport):
    """Claude Code as the worker sees it, through the Agent SDK's own protocol: it answers control
    requests, takes your messages, and asks the hooks before and after each call."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        """What the user has sent."""
        self.interrupts = 0
        self.tasks: list[str] = []
        """The tasks in the background, which it can stop."""
        self._out: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._hooks: dict[str, str] = {}
        self._replies: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._ids = (f"fake-{n}" for n in itertools.count(1))

    async def connect(self) -> None:
        pass

    async def write(self, data: str) -> None:
        message = json.loads(data)
        match message["type"]:
            case "user":
                self.messages.append(message)
            case "control_request":
                request = message["request"]
                if request["subtype"] == "initialize":
                    self._hooks = {
                        event: matchers[0]["hookCallbackIds"][0]
                        for event, matchers in request["hooks"].items()
                    }
                elif request["subtype"] == "interrupt":
                    self.interrupts += 1
                answer = {
                    "subtype": "success",
                    "request_id": message["request_id"],
                    "response": {"hook_on_failure_supported": True, "hooks_applied": True},
                }
                if (task := request.get("task_id")) in self.tasks:
                    self.tasks.remove(task)
                elif task:
                    answer |= {"subtype": "error", "error": f"No task found with ID: {task}"}
                self.emit({"type": "control_response", "response": answer})
            case "control_response":
                self._replies.pop(message["response"]["request_id"]).set_result(message["response"])

    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        while (message := await self._out.get()) is not None:
            yield message

    async def close(self) -> None:
        self._out.put_nowait(None)

    def is_ready(self) -> bool:
        return True

    async def end_input(self) -> None:
        pass

    # What it does ------------------------------------------------------------------------------

    def emit(self, message: dict[str, Any]) -> None:
        self._out.put_nowait(message)

    async def ask(self, **request: Any) -> dict[str, Any]:
        """Ask the worker something, and wait for its answer."""
        id = next(self._ids)
        reply = self._replies[id] = asyncio.get_running_loop().create_future()
        self.emit({"type": "control_request", "request_id": id, "request": request})
        return (await reply)["response"]

    async def hook(self, event: str, id: str | None, agent: str, **call: Any) -> dict[str, Any]:
        """Tell the worker's hook of ``event``. With ``agent``, a subagent's id, it is that one's."""
        call |= {"hook_event_name": event, "tool_use_id": id}
        reply = await self.ask(
            subtype="hook_callback",
            callback_id=self._hooks[event],
            input={**call, **({"agent_id": agent} if agent else {})},
            tool_use_id=id,
        )
        return reply.get("hookSpecificOutput", {})

    async def before(self, id: str, tool: str, *, agent: str = "", **given: Any) -> dict[str, Any]:
        return await self.hook("PreToolUse", id, agent, tool_name=tool, tool_input=given)

    async def after(
        self, id: str, result: Any = None, *, failed: bool = False, agent: str = ""
    ) -> dict[str, Any]:
        """A call has ended. One that has failed has an error for a result."""
        if failed:
            error = result or "Exit code 1"
            return await self.hook("PostToolUseFailure", id, agent, error=error)
        return await self.hook("PostToolUse", id, agent, tool_response=result)

    async def starts(self, agent: str) -> str:
        """It has sent off a subagent, which begins with what the worker adds to its task."""
        return (await self.hook("SubagentStart", None, agent)).get("additionalContext", "")

    async def makes(
        self, message: str | None, id: str, tool: str, *, agent: str = "", **given: Any
    ) -> dict[str, Any]:
        """A call in one of the model's messages. The message comes first, and then the hook asks."""
        use = {"type": "tool_use", "id": id, "name": tool, "input": given}
        self.emit(
            {
                "type": "assistant",
                "message": {
                    **({"id": message} if message is not None else {}),
                    "model": "claude-test",
                    "content": [use],
                },
                "parent_tool_use_id": "its task" if agent else None,
            }
        )
        return await self.before(id, tool, agent=agent, **given)

    async def permit(self, id: str, tool: str, *, agent: str = "", **given: Any) -> dict[str, Any]:
        return await self.ask(
            subtype="can_use_tool",
            tool_name=tool,
            input=given,
            tool_use_id=id,
            permission_suggestions=[],
            **({"agent_id": agent} if agent else {}),
        )

    def reads(self, at: int = -1) -> None:
        """It takes a message of the user's into its context, and says so as the model begins."""
        self.emit({**self.messages[at], "isReplay": True})
        begins = {"type": "message_start", "message": {}}
        self.emit({"type": "stream_event", "uuid": "s", "session_id": "session-1", "event": begins})

    def says(self, text: str) -> None:
        content = [{"type": "text", "text": text}]
        self.emit(
            {
                "type": "assistant",
                "message": {"content": content, "model": "claude-test"},
                "parent_tool_use_id": None,
            }
        )

    def system(self, subtype: str, **data: Any) -> None:
        self.emit(
            {"type": "system", "subtype": subtype, "uuid": "u", "session_id": "session-1", **data}
        )

    def gives(self, id: str, content: str, *, ok: bool = True) -> None:
        """The result of a call, as the model reads it."""
        result = {
            "type": "tool_result",
            "tool_use_id": id,
            "content": content,
            "is_error": not ok,
        }
        message = {"role": "user", "content": [result]}
        self.emit({"type": "user", "uuid": "r", "parent_tool_use_id": None, "message": message})

    def ends(self, text: str = "", *, ok: bool = True, **more: Any) -> None:
        self.emit(
            {
                "type": "result",
                "subtype": "success" if ok else "error_during_execution",
                "is_error": not ok,
                "result": text,
                "session_id": "session-1",
                "duration_ms": 1,
                "duration_api_ms": 1,
                "num_turns": 1,
                **more,
            }
        )


async def until(true: Callable[[], Any], *, within: float = 10.0) -> None:
    """Wait for something that other tasks bring about."""
    async with asyncio.timeout(within):
        while not true():
            await asyncio.sleep(0.005)


class FakeVoice:
    """The voice's process, as far as the line sees it: AmphionLive's server, with one session at a
    time, on a Unix socket, and a scribe that reads what :func:`said` has put into the sound."""

    def __init__(self) -> None:
        self.sessions: list[dict[str, Any]] = []
        """How each session was opened."""
        self.heard: list[bytes | dict[str, Any]] = []
        """The blocks and the messages, in the order in which they came."""
        self._before = 0
        """How many of them the sessions before this one have heard."""
        self.refuses = 0
        """How many sessions to turn away first."""
        self.loads = asyncio.Event()
        """Until it is set, a session does not begin."""
        self.loads.set()
        self.writes = True
        """Whether the scribe answers."""
        self._socket: ServerConnection | None = None

    async def __aenter__(self) -> FakeVoice:
        # A socket's path is short on macOS, and pytest's folders are not.
        self._folder = tempfile.TemporaryDirectory(dir="/tmp")
        self.path = f"{self._folder.name}/voice.sock"
        self._server = await unix_serve(self._serve, self.path)
        return self

    async def __aexit__(self, *_: Any) -> None:
        self._server.close()
        await self._server.wait_closed()
        self._folder.cleanup()

    async def dial(self) -> ClientConnection:
        return await unix_connect(self.path, "ws://voice/ws/amphionlive")

    async def write(self, sound: bytes) -> str:
        await asyncio.sleep(0)
        if not self.writes:
            raise ConnectionRefusedError("nobody is there")
        return written(sound)

    async def _serve(self, socket: ServerConnection) -> None:
        start = json.loads(await socket.recv())
        self._socket = socket
        if self.refuses:
            self.refuses -= 1
            await self.send({"type": "error", "message": "another session is running"})
            return await socket.close(1013)
        self.sessions.append(start)
        self._before = len(self.heard)
        await self.loads.wait()
        await self.send({"type": "session.ready", "mode": "delegation"})
        async for message in socket:
            self.heard.append(message if isinstance(message, bytes) else json.loads(message))

    async def send(self, *messages: bytes | dict[str, Any]) -> None:
        assert self._socket is not None
        for message in messages:
            await self._socket.send(message if isinstance(message, bytes) else json.dumps(message))

    async def dies(self) -> None:
        assert self._socket is not None
        await self._socket.close()

    @property
    def lines(self) -> int:
        """How many connections there are."""
        return len(self._server.connections)

    @property
    def blocks(self) -> list[bytes]:
        return [m for m in self.heard if isinstance(m, bytes)]

    @property
    def words(self) -> str:
        """What you have said to this session."""
        return written(b"".join(m for m in self.heard[self._before :] if isinstance(m, bytes)))

    @property
    def told(self) -> list[str]:
        return [m["text"] for m in self.heard if isinstance(m, dict) and m["type"] == "input.text"]


class FakeSpeaker:
    def __init__(self) -> None:
        self.sounds: list[bytes] = []
        self.cues: list[dict[str, Any]] = []

    def sound(self, pcm: bytes) -> None:
        self.sounds.append(pcm)

    def cue(self, type: str, **fields: Any) -> None:
        self.cues.append({"type": type, **fields})


LOUD = 3000
WORDS: list[str] = []
"""All that has been said. A block of speech has the level of its word."""


def said(text: str) -> list[bytes]:
    """``text`` as sound that the detector below takes for speech, two blocks for each word."""
    WORDS.extend(word for word in dict.fromkeys(text.split()) if word not in WORDS)
    return [speech(WORDS.index(word)) for word in text.split() for _ in range(2)]


def written(sound: bytes) -> str:
    """The words in ``sound``."""
    levels = np.frombuffer(sound, "<i2")[::BLOCK]
    words = [level - LOUD for level, _ in itertools.groupby(levels) if level >= LOUD]
    return " ".join(WORDS[word] for word in words)


def speech(word: int = 0) -> bytes:
    return np.full(BLOCK, LOUD + word, "<i2").tobytes()


def silence(n: int = 0) -> bytes:
    """``n`` tells blocks apart."""
    return np.full(BLOCK, n % 100, "<i2").tobytes()


def loud(block: np.ndarray) -> float:
    """A detector for tests: whatever is loud is speech."""
    return float(np.abs(block).max() > 0.05)


def program(path: Path, *lines: str) -> Path:
    """A shell script in a program's place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["#!/bin/sh", *lines]) + "\n")
    path.chmod(0o755)
    return path
