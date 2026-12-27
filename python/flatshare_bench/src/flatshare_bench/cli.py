"""``flatshare-bench``: the evaluation, the soaks, the failure drills, the probes of single servers and the traces.

A failure that a command foresees, such as a file or an engine it cannot measure with, is one line on stderr and exit
status 1.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import fields
from pathlib import Path

from flatshare_bench import kv_metrics, mock_server, tiers, traces, voice_turn
from flatshare_bench.arguments import ADDRESS, address, lengths
from flatshare_bench.drills.command import add_drill
from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.command import add_e2
from flatshare_bench.protocol import DEFAULT_MODEL
from flatshare_bench.soak.command import add_soak
from flatshare_bench.transport import fetch, runtime_socket

Commands = argparse._SubParsersAction  # what add_subparsers returns


def _scale(args: argparse.Namespace) -> int:
    done = traces.scale_corpus(args.src, args.out_dir, args.factor)
    print(
        f"wrote {done.traces} traces ({done.requests} requests) to {args.out_dir}; "
        f"largest in+out is {done.peak_tokens} tokens"
    )
    return 0


def _add_scale_traces(commands: Commands) -> None:
    scale = commands.add_parser(
        "scale-traces",
        help="shrink recorded agent sessions to a small context",
        description="Divide the tokens of every request of a trace corpus by the same factor, and keep its hashes, "
        "sessions, subagents and think times.",
    )
    scale.add_argument("src", type=Path, help="the traces: a .jsonl file or a directory of *.json")
    scale.add_argument("out_dir", type=Path, help="the scaled traces' directory")
    scale.add_argument(
        "--factor",
        type=int,
        default=32,
        help="32 fits a context of 32k tokens, 64 one of 16k (default %(default)s)",
    )
    scale.set_defaults(func=_scale)


def _mock(args: argparse.Namespace) -> int:
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("ab") as log:
        mock_server.serve(
            args.port,
            log,
            model=args.model,
            ttft_ms=args.ttft_ms,
            itl_ms=args.itl_ms,
            max_tokens=args.max_tokens,
        )
    return 0


def _add_mock_server(commands: Commands) -> None:
    mock = commands.add_parser(
        "mock-server", help="a stand-in for an engine on 127.0.0.1 that records every request"
    )
    mock.add_argument("--port", type=int, default=8000, help="(default %(default)s)")
    mock.add_argument(
        "--log", type=Path, default="/dev/null", help="append a JSON line per request to this file"
    )
    mock.add_argument("--model", default="mock", help="its model's name (default %(default)s)")
    mock.add_argument(
        "--ttft-ms", type=float, default=20.0, help="time to the first token (default %(default)s)"
    )
    mock.add_argument(
        "--itl-ms", type=float, default=2.0, help="time between tokens (default %(default)s)"
    )
    mock.add_argument(
        "--max-tokens", type=int, default=64, help="the longest reply (default %(default)s)"
    )
    mock.set_defaults(func=_mock)


def _kv_snapshot(args: argparse.Namespace) -> int:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(fetch(args.address))
    return 0


def _kv_compare(args: argparse.Namespace) -> int:
    print(kv_metrics.compare(args.before.read_text(), args.after.read_text()))
    return 0


def _add_kv_metrics(commands: Commands) -> None:
    kv = commands.add_parser(
        "kv-metrics",
        help="how long the engine's KV blocks lived and waited during a run",
        description="Compare two snapshots of an engine's /metrics by vLLM's histograms of its KV blocks "
        "(the engine needs --kv-cache-metrics).",
    )
    actions = kv.add_subparsers(dest="action", required=True)
    snapshot = actions.add_parser("snapshot", help="save a server's /metrics to a file")
    snapshot.add_argument("address", type=address, help=f"the server, {ADDRESS}")
    snapshot.add_argument("out", type=Path, help="the file")
    snapshot.set_defaults(func=_kv_snapshot)
    compare = actions.add_parser("compare", help="what the histograms counted between two")
    compare.add_argument("before", type=Path, help="the snapshot from before the run")
    compare.add_argument("after", type=Path, help="the one from after it")
    compare.set_defaults(func=_kv_compare)


def _tiers(args: argparse.Namespace) -> int:
    config = tiers.TiersConfig(
        url=args.url, model=args.model, lengths=args.lengths, reps=args.reps, seed=args.seed
    )
    summary = asyncio.run(tiers.run_tiers(config, args.out))
    print(tiers.render(summary))
    return 0 if not summary["invalid"] else 3


def _add_tiers(commands: Commands) -> None:
    probe = commands.add_parser(
        "tiers",
        help="time to first token of a prompt computed, on the GPU, and restored from the CPU tier",
        description="Send unique prompts three times: new, again, and after flushing the GPU's KV pool. Writes "
        "run.json, samples.jsonl and summary.json; exits 3 when a sample was not served as intended.",
    )
    probe.add_argument(
        "--url",
        type=address,
        default=runtime_socket("phastform-engine.sock"),
        help=f"the engine, {ADDRESS} (default %(default)s)",
    )
    probe.add_argument("--model", default=DEFAULT_MODEL, help="(default %(default)s)")
    probe.add_argument(
        "--lengths",
        type=lengths,
        default="1024,2048,4096,8192,16384,24576,31744",
        help="the prompts' lengths in tokens (default %(default)s)",
    )
    probe.add_argument(
        "--reps", type=int, default=5, help="samples of each length (default %(default)s)"
    )
    probe.add_argument(
        "--seed", type=int, default=0, help="the prompts' seed (default %(default)s)"
    )
    probe.add_argument("--out", type=Path, required=True, help="the results' directory")
    probe.set_defaults(func=_tiers)


def _voice_turn(args: argparse.Namespace) -> int:
    names = [f.name for f in fields(voice_turn.VoiceTurnConfig)]
    config = voice_turn.VoiceTurnConfig(**{n: getattr(args, n) for n in names if hasattr(args, n)})
    summary = asyncio.run(voice_turn.run_voice_turns(config, args.out))
    print(voice_turn.render(summary))
    return 0


def _add_voice_turn(commands: Commands) -> None:
    turn = commands.add_parser(
        "voice-turn",
        help="time one voice turn on the servers: speech to text, the reply, text to speech",
        description="Run turns against OpenAI-compatible servers and time each stage. Writes run.json, turns.jsonl "
        "and summary.json.",
    )
    for server, socket in (
        ("stt", "phastform-stt.sock"),
        ("llm", "phastform-engine.sock"),
        ("tts", "phastform-tts.sock"),
    ):
        turn.add_argument(
            f"--{server}",
            type=address,
            default=runtime_socket(socket),
            help=f"the {server.upper()} server, {ADDRESS} (default %(default)s)",
        )
    turn.add_argument("--stt-model", default="openai/whisper-large-v3-turbo")
    turn.add_argument("--llm-model", default=DEFAULT_MODEL)
    turn.add_argument("--tts-model", default="kokoro")
    turn.add_argument("--voice", default="af_heart", help="(default %(default)s)")
    turn.add_argument(
        "--audio",
        type=Path,
        action="append",
        required=True,
        help="what is said, a WAV (repeatable)",
    )
    turn.add_argument(
        "--reps", type=int, default=20, help="measured turns of each caller (default %(default)s)"
    )
    turn.add_argument(
        "--warm", type=int, default=2, help="turns before them, not measured (default %(default)s)"
    )
    turn.add_argument(
        "--concurrency", type=int, default=1, help="callers at once (default %(default)s)"
    )
    turn.add_argument(
        "--max-tokens", type=int, default=60, help="the longest reply (default %(default)s)"
    )
    turn.add_argument("--out", type=Path, required=True, help="the results' directory")
    turn.set_defaults(func=_voice_turn)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flatshare-bench", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for add in (
        add_e2,
        add_soak,
        add_drill,
        _add_tiers,
        _add_voice_turn,
        _add_kv_metrics,
        _add_scale_traces,
        _add_mock_server,
    ):
        add(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except E2Error as exc:
        print(f"flatshare-bench {args.command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
