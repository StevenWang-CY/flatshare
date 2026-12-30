"""``flatshare-talk``: talk with Claude Code while it works in a repository.

It starts the voice model in a process of its own, Claude Code in the repository, and the page that
joins them to your microphone, and ends them all when you press Ctrl-C.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import sys
import time
import warnings
import webbrowser
from collections.abc import Callable, Coroutine, Iterator
from pathlib import Path
from typing import Any

import uvicorn
from claude_agent_sdk import CanUseToolShadowedWarning, ClaudeSDKError

from .journal import Event, Journal
from .node import ROOT, Node, ordinary_profile
from .page import Page
from .rehearse import Rehearsal
from .talk import Talk
from .voice import VoiceProcess

PORT = 18090
"""Always the same, so that the browser asks for the microphone once."""
TALKS = Path.home() / ".flatshare/talks"
"""Where each talk's journal is kept."""


def arguments(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="flatshare-talk", description="Talk with Claude Code while it works in a repository."
    )
    add = parser.add_argument
    add("repo", type=Path, nargs="?", default=Path(), help="where it works (default: here)")
    add("--language", choices=["en", "zh"], default=language(), help="yours (default: %(default)s)")
    add("--voice", choices=["ryan", "serena"], default="ryan", help="who speaks")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--model", help="the agent's model, as Claude Code takes it")
    route.add_argument(
        "--local", action="store_true", help="run the agent's model on this Mac, beside the voice"
    )
    add("--resume", metavar="SESSION", help="go on with this session of Claude Code's")
    add("--continue", dest="last", action="store_true", help="go on with the last one")
    add("--port", type=int, default=PORT, help="of the page (default: %(default)s)")
    add("--quiet", action="store_true", help="do not open the page")
    add = parser.add_argument_group("a rehearsal, without a person or a sound").add_argument
    add("--rehearse", type=Path, metavar="SCENE", help="your lines, and when to say them")
    add("--echo", type=float, metavar="DB", help="have the microphone hear so much of the voice")
    add("--out", type=Path, metavar="FOLDER", help="where the journal goes, and the recording")
    return parser.parse_args(args)


def language() -> str:
    """The one of your last talk, at its end. Before the first talk it is the terminal's."""
    for journal in sorted(TALKS.glob("*.jsonl"), reverse=True):
        noted = journal.read_text(errors="replace")  # it may end within a letter
        if spoken := re.findall(r'"event": "talk\..*"language": "(en|zh)"', noted):
            return str(spoken[-1])
    return "zh" if os.environ.get("LANG", "").startswith("zh") else "en"


def listen(port: int) -> socket.socket:
    """The page's port, taken before anything loads: a second talk learns at once that it is in use,
    and the browser may come before the page is served."""
    try:
        return socket.create_server(("127.0.0.1", port))
    except OSError as error:
        why = os.strerror(error.errno or 0)
        sys.exit(f"No page on port {port}: {why}. Another talk may be on; see --port.")


class Server(uvicorn.Server):
    """The page's. It leaves Ctrl-C to the talk, so that the page still hears that it is over."""

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


async def talk(
    options: argparse.Namespace, *, observe: Callable[[Event], None] | None = None
) -> None:
    repo = options.repo.expanduser().resolve()
    if not repo.is_dir():
        sys.exit(f"{repo} is no folder")
    executable = shutil.which("claude")
    if executable is None:
        sys.exit("Claude Code is not installed: https://code.claude.com/docs/en/setup")
    port = None if options.rehearse else listen(options.port)
    began = time.time()
    folder = options.out or TALKS
    name = "talk" if options.out else time.strftime("%Y-%m-%d-%H%M%S")
    journal = Journal(folder / f"{name}.jsonl")
    if observe is not None:
        journal.read(observe)
    voice = VoiceProcess(options.voice, options.language, folder / f"{name}-voice.log")
    speaker: Rehearsal | Page
    if port is None:
        warnings.simplefilter("ignore", CanUseToolShadowedWarning)  # nobody can be asked
        speaker = Rehearsal(json.loads(options.rehearse.read_text()), echo=options.echo)
    else:
        speaker = Page(journal, port=port.getsockname()[1])
    ends = asyncio.Event()
    for sign in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # the last if its window closes
        asyncio.get_running_loop().add_signal_handler(sign, ends.set)
    agent: dict[str, Any] = {"model": options.model, **(ALIKE if options.rehearse else {})}
    node = None
    held = None

    def interrupted() -> bool:
        if node and node.lost:
            sys.exit("The local node stopped. The talk ended early.")
        if ends.is_set() and options.rehearse:
            sys.exit("The rehearsal was interrupted.")
        return ends.is_set()

    try:
        if options.local:
            if not options.rehearse:
                agent["settings"] = local_settings(repo)
            node = Node()
            print("Loading the agent's model.", flush=True)
            await unless(ends, node.start())
            if interrupted():
                return
            node.watch(ends)
            agent |= {
                "model": node.model,
                "local": True,
                "cli_path": os.path.abspath(executable),
                "env": {**agent.get("env", {}), **node.asks(repo)},
            }
            journal.read(node.reads)
        held = Talk(
            repo,
            speaker,
            voice,
            journal=journal,
            language=options.language,
            resume=options.resume,
            continue_conversation=options.last,
            **agent,
        )
        print("Loading the voice model.", flush=True)
        await unless(ends, held.start())
        if interrupted():
            return
        journal.note(
            "talk.open",
            required=True,
            repo=str(repo),
            agent="Claude Code",
            voice="AmphionLive 4B",
            language=options.language,
            at=began,
        )
        if isinstance(speaker, Rehearsal):
            await unless(ends, speaker.hold(held))
            speaker.save(folder / f"{name}.wav")
        elif not ends.is_set():
            speaker.hear, speaker.told = held.line.hear, held.told
            if options.local:
                speaker.preview = held.agent.preview
            server = Server(uvicorn.Config(speaker.app(), log_level="warning", lifespan="off"))
            print(f"Talk at {speaker.address}\nCtrl-C ends it.", flush=True)
            if not options.quiet:
                webbrowser.open(speaker.address)
            await unless(ends, server.serve(sockets=[port]))
    except ClaudeSDKError as error:
        sys.exit(f"Claude Code did not start: {error}")
    except (RuntimeError, OSError) as error:  # no voice
        sys.exit(str(error))
    finally:
        try:
            if held:
                await held.close()
            else:
                journal.close()
        finally:
            voice.stop()
            if node:
                node.stop()
    if held.agent.session and not options.rehearse:
        command = ["claude"]
        if node:
            command = [
                "env",
                f"FLATSHARE_NODE={node.folder}",
                str(ROOT / "talk"),
                str(repo),
                "--language",
                held.line.language,
                "--voice",
                options.voice,
            ]
            if options.port != PORT:
                command.extend(["--port", str(options.port)])
            if options.quiet:
                command.append("--quiet")
            command.append("--local")
        print(f"Its session goes on with: {shlex.join([*command, '--resume', held.agent.session])}")
    interrupted()
    if journal.incomplete:
        sys.exit("The talk ended with an incomplete journal.")


ACTIONS = ["Bash", "Edit", "Write"]
ALIKE: dict[str, Any] = {
    "setting_sources": [],
    "allowed_tools": ACTIONS,
    "permission_mode": "dontAsk",  # refuse anything else that would wait for a click
    "env": {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
    "extra_args": {"no-session-persistence": None},
}
"""What makes a rehearsal the same for everybody: nobody's settings count, nobody is asked, and none
of it is kept among your sessions."""


def _inline_rule(rule: str, folder: Path) -> str:
    """In a file, Read(/a) starts at its folder. In inline settings that folder is lost."""
    if not re.match(r"(Read|Edit)\(/(?!/)", rule):
        return rule
    # // is absolute. Quote the folder for the glob, then for Tool(...), leaving the glob alone.
    quote = str.maketrans({"[": "[[]", "*": r"\\*", "\\": r"\\\\", "(": r"\(", ")": r"\)"})
    root = str(folder.resolve()).rstrip("/").translate(quote)
    return rule.replace("(", f"(/{root}", 1)


def local_settings(repo: Path) -> str:
    """Keep restrictions across the profile change, without importing grants or hooks."""
    path = ordinary_profile(repo) / "settings.json"
    rules = {"ask": ACTIONS.copy()}
    try:
        settings = json.loads(path.read_text(encoding="utf-8-sig"))
        permissions = settings.get("permissions", {})
        for key in ("ask", "deny"):
            entries = permissions.get(key, [])
            if not isinstance(entries, list) or not all(isinstance(e, str) for e in entries):
                raise ValueError
            if entries:
                rules.setdefault(key, []).extend(
                    _inline_rule(rule, path.parent) for rule in entries
                )
    except FileNotFoundError:
        pass  # No user settings yet.
    except (ValueError, AttributeError) as error:
        raise RuntimeError(f"Cannot read Claude Code permission rules in {path}") from error
    return json.dumps({"permissions": rules})


async def unless(ends: asyncio.Event, act: Coroutine[Any, Any, None]) -> None:
    """Do something, and leave it when you end the talk."""
    doing, ending = asyncio.create_task(act), asyncio.create_task(ends.wait())
    await asyncio.wait([doing, ending], return_when=asyncio.FIRST_COMPLETED)
    ending.cancel()
    if not doing.done():
        doing.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await doing


def main(args: list[str] | None = None, *, observe: Callable[[Event], None] | None = None) -> None:
    asyncio.run(talk(arguments(args), observe=observe))


if __name__ == "__main__":
    main()
