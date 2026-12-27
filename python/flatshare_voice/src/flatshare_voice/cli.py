"""The ``flatshare-voice`` command line: render the callers' lines, and call the voice agent.

``render-callers`` makes the corpus. ``bots`` makes calls at once and measures them, and ``arrivals``
makes calls at random times for hours. The agent itself is ``flatshare-voice-worker``.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import sys
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from .arrivals import Arrivals, ArrivalsConfig
from .bots import BotsConfig, run_bots
from .callers import render

CREDENTIALS = ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
"""The LiveKit server's key and secret, which sign the callers' join tokens."""


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "render-callers":
        manifest = render(args.tts_url, args.out, model=args.model, uds=args.uds)
        print(f"wrote {len(manifest)} clips to {args.out}")
        return 0
    if missing := " and ".join(name for name in CREDENTIALS if not os.environ.get(name)):
        parser.error(f"{args.command} needs {missing} in the environment for its join tokens")
    try:
        calls = _bots(args) if args.command == "bots" else _arrivals(args)
    except ValueError as error:  # an option's value is out of its range
        parser.error(str(error))
    summary = asyncio.run(calls)
    # LiveKit's handles have to go while its native library is loaded. Left to the interpreter's
    # exit, each prints a failed assertion.
    gc.collect()
    print(json.dumps(summary, indent=1))
    return 3 if args.command == "bots" and summary["errors"] else 0


def _bots(args: argparse.Namespace) -> Coroutine[Any, Any, dict[str, Any]]:
    more = {"callers": args.callers, "in_order": args.in_order, "save_audio": args.save_audio}
    return run_bots(_calls(args, **more), args.out)


def _arrivals(args: argparse.Namespace) -> Coroutine[Any, Any, dict[str, Any]]:
    config = ArrivalsConfig(
        bots=_calls(args, callers=1),
        calls_per_hour=args.calls_per_hour,
        duration_s=args.duration,
        run=args.run,
        first_call=args.first_call,
        dispatch_timeout=args.dispatch_timeout,
        max_open=args.max_open,
        worker_status=args.worker_status or _worker_status(),
    )
    return Arrivals(config, args.out).run()


def _calls(args: argparse.Namespace, **more: Any) -> BotsConfig:
    """How the calls go, from the options of :func:`_add_call_options`."""
    key, secret = (os.environ[name] for name in CREDENTIALS)
    return BotsConfig(
        url=args.url,
        api_key=key,
        api_secret=secret,
        corpus=args.corpus,
        turns=args.turns,
        barge_in=args.barge_in,
        seed=args.seed,
        warmup_turns=args.warmup_turns,
        **more,
    )


def _worker_status() -> Path:
    """The worker's status file: where its environment says, or where its unit puts it."""
    if path := os.environ.get("FLATSHARE_VOICE_STATUS"):
        return Path(path)
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(runtime) / "flatshare" / "voice-worker.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flatshare-voice", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    corpus = commands.add_parser(
        "render-callers",
        help="render the scripted caller lines to 16 kHz WAVs with a TTS server",
        description="Render the caller corpus once through an OpenAI-compatible TTS server: "
        "16 kHz mono WAVs and manifest.json.",
    )
    corpus.add_argument("out", type=Path, help="corpus directory")
    corpus.add_argument(
        "--tts-url", default="http://127.0.0.1:8880/v1", help="TTS base URL (default %(default)s)"
    )
    corpus.add_argument("--uds", help="reach the TTS server through this Unix socket")
    corpus.add_argument("--model", default="kokoro", help="TTS model (default %(default)s)")

    bots = commands.add_parser(
        "bots",
        help="call the voice agent and measure voice-to-voice latency and barge-in",
        description="Run callers against the voice agent through LiveKit (inside the voice-plane "
        "namespace). LIVEKIT_API_KEY and LIVEKIT_API_SECRET come from the environment. The exit "
        "status is 3 if a turn failed.",
    )
    _add_call_options(bots, turns=20, warmup_turns=0)
    bots.add_argument(
        "--callers", type=int, default=2, help="concurrent calls (default %(default)s)"
    )
    bots.add_argument(
        "--in-order",
        action="store_true",
        help="play the corpus's turn lines in order rather than drawing each: caller i from line "
        "i x TURNS on, every line once when TURNS is the number of lines and there is one caller",
    )
    bots.add_argument(
        "--save-audio",
        action="store_true",
        help="also write each call's audio and its turns' times, once the calls have ended "
        "(call-<i>.wav, call-<i>.json)",
    )

    arrivals = commands.add_parser(
        "arrivals",
        help="call the voice agent at random times for hours, and record every attempt",
        description="Calls that arrive one at a time, as a Poisson process, through LiveKit (inside "
        "the voice-plane namespace). Each attempt goes to attempts.jsonl with its outcome: accepted, "
        "refused (no agent came, for the reason the worker's status file gives), failed (no room) or "
        "skipped. Each turn goes to turns.jsonl. SIGINT or SIGTERM ends each call with its current "
        "turn, and a second one at once. LIVEKIT_API_KEY and LIVEKIT_API_SECRET come from the "
        "environment.",
    )
    _add_call_options(arrivals, turns=10, warmup_turns=1)
    arrivals.add_argument(
        "--calls-per-hour", type=float, required=True, help="the calls' mean arrival rate"
    )
    arrivals.add_argument(
        "--duration", type=float, required=True, help="seconds over which calls arrive"
    )
    arrivals.add_argument(
        "--run", type=int, default=0, help="the run's number in its soak (default %(default)s)"
    )
    arrivals.add_argument(
        "--first-call",
        type=int,
        default=0,
        help="the number of the run's first call: the soak's calls so far (default %(default)s)",
    )
    arrivals.add_argument(
        "--dispatch-timeout",
        type=float,
        default=15.0,
        help="seconds a caller waits for the agent before the call counts as refused "
        "(default %(default)s)",
    )
    arrivals.add_argument(
        "--max-open",
        type=int,
        default=8,
        help="attempts open at once at most: a call due beyond them is skipped "
        "(default %(default)s)",
    )
    arrivals.add_argument(
        "--worker-status",
        type=Path,
        help="the voice worker's status file (default $FLATSHARE_VOICE_STATUS, else "
        "$XDG_RUNTIME_DIR/flatshare/voice-worker.json)",
    )
    return parser


def _add_call_options(command: argparse.ArgumentParser, turns: int, warmup_turns: int) -> None:
    """The options of both commands that call the agent."""
    command.add_argument(
        "--url",
        default=os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:17880"),
        help="LiveKit signalling URL (env LIVEKIT_URL; default %(default)s)",
    )
    command.add_argument("--corpus", type=Path, required=True, help="directory from render-callers")
    command.add_argument(
        "--turns", type=int, default=turns, help="measured turns per call (default %(default)s)"
    )
    command.add_argument(
        "--barge-in",
        type=float,
        default=0.25,
        help="share of turns with an interruption, from 0 to 1 (default %(default)s)",
    )
    command.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed of all that is drawn: lines, interruptions, pauses and arrival times "
        "(default %(default)s)",
    )
    command.add_argument(
        "--warmup-turns",
        type=int,
        default=warmup_turns,
        help="turns that open each call unmeasured: a line and its reply, no interruption, "
        'marked "warmup" in turns.jsonl and left out of the summary (default %(default)s)',
    )
    command.add_argument("--out", type=Path, required=True, help="run directory")


if __name__ == "__main__":
    sys.exit(main())
