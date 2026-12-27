"""``flatshare-bench drill``: ``streams``, ``report``, ``cpu-tier`` and ``start``."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import orjson

from flatshare_bench.arguments import ADDRESS, address
from flatshare_bench.drills.cpu_tier import fill_cpu_tier
from flatshare_bench.drills.report import report, start_phases
from flatshare_bench.drills.streams import DrillConfig, open_planes, run_streams
from flatshare_bench.e2.host import Host, exclusive
from flatshare_bench.transport import async_client


def _streams(args: argparse.Namespace) -> int:
    host, config = Host.load(), DrillConfig()
    with exclusive(host):
        planes = open_planes(host, config)
        engine = async_client(args.engine or host.node_for().engine_url, timeout=10.0)
        asyncio.run(run_streams(config, planes, engine, args.out, args.event_file))
    return 0


def _report(args: argparse.Namespace) -> int:
    print(report(orjson.loads(args.record.read_bytes()), args.event, args.label))
    return 0


def _cpu_tier(args: argparse.Namespace) -> int:
    host = Host.load()
    with exclusive(host):
        engine = async_client(args.engine or host.node_for().engine_url, timeout=300.0)
        record = asyncio.run(fill_cpu_tier(engine, args.out))
    print(orjson.dumps(record, option=orjson.OPT_INDENT_2).decode())
    return 0 if record["passed"] else 1


def _start(args: argparse.Namespace) -> int:
    for journal in args.journal:
        print(f"{journal.name}:")
        for phase, seconds in start_phases(journal.read_text()):
            print(f"  {seconds:7.1f} s  {phase}")
    return 0


def add_drill(commands: argparse._SubParsersAction) -> None:
    drill = commands.add_parser(
        "drill",
        help="the client side of a failure drill, and its report",
        description="What clients see while the engine or the gateway fails, for the scripts in ops/drills.",
    )
    actions = drill.add_subparsers(dest="action", required=True)

    streams = actions.add_parser(
        "streams",
        help="stream through the gateway, and probe it from the event until requests succeed again",
    )
    streams.add_argument(
        "--event-file",
        type=Path,
        required=True,
        help="where the drill's script writes the time of the event",
    )
    streams.add_argument("--out", type=Path, required=True, help="the record (JSON)")
    streams.set_defaults(func=_streams)

    summary = actions.add_parser("report", help="a drill's record as text")
    summary.add_argument("record", type=Path, help="the record that drill streams wrote")
    summary.add_argument(
        "--event", type=float, help="the event's time (default the one in the record)"
    )
    summary.add_argument(
        "--label", default="the event", help="what to call it (default %(default)s)"
    )
    summary.set_defaults(func=_report)

    tier = actions.add_parser(
        "cpu-tier", help="fill the engine's CPU tier past its capacity, and check what it holds"
    )
    tier.add_argument("--out", type=Path, required=True, help="the record (JSON)")
    tier.set_defaults(func=_cpu_tier)
    for parser in (streams, tier):
        parser.add_argument(
            "--engine",
            type=address,
            metavar="ADDRESS",
            help=f"the engine, {ADDRESS} (default that of the host's own node)",
        )

    start = actions.add_parser("start", help="the phases of a server's start, from its journal")
    start.add_argument(
        "journal", type=Path, nargs="+", help="its journal (journalctl -o short-unix)"
    )
    start.set_defaults(func=_start)
