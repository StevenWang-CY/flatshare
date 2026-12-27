"""``flatshare-bench e2``: ``run``, ``report``, ``export``, ``engine`` and ``reset``."""

from __future__ import annotations

import argparse
import signal
import sys
from dataclasses import replace
from pathlib import Path

from flatshare_bench.arguments import count, seconds
from flatshare_bench.e2.arm import load_arm
from flatshare_bench.e2.configure import reset
from flatshare_bench.e2.frontier import write_report
from flatshare_bench.e2.host import Host, Systemd
from flatshare_bench.e2.record import export_point
from flatshare_bench.e2.report import load_points
from flatshare_bench.e2.run import KV_SAMPLE_S, run_point
from flatshare_bench.e2.rundir import gpu_sources
from flatshare_bench.e2.summary import render


def _run(args: argparse.Namespace) -> int:
    # A closed ssh session does not stop a run; SIGINT and SIGTERM do, after cleaning up.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _interrupt)
    host = Host.load()
    if args.profile:
        host = replace(host, profile=args.profile)
    try:
        summary = run_point(
            args.arm,
            args.out,
            host,
            node=args.node,
            gpu_source=gpu_sources(args.gpu_source),
            agents_seed=args.agents_seed,
            kv_sample_s=args.kv_sample_s,
            save_audio=args.save_audio,
        )
    except KeyboardInterrupt:
        print(f"flatshare-bench e2: {args.arm.stem} interrupted", file=sys.stderr)
        return 130
    print(render(summary))
    return 0


def _interrupt(signum: int, _frame: object) -> None:
    raise KeyboardInterrupt(signal.Signals(signum).name)


def _incomplete(run_dir: Path) -> None:
    print(f"flatshare-bench e2: {run_dir}: the point did not complete", file=sys.stderr)


def _report(args: argparse.Namespace) -> int:
    rows, incomplete = load_points(args.run_dirs)
    for run_dir in incomplete:
        _incomplete(run_dir)
    if not rows:
        print("flatshare-bench e2: no complete point to report", file=sys.stderr)
        return 1
    for path in write_report(rows, args.out):
        print(path)
    return 0


def _export(args: argparse.Namespace) -> int:
    records = []
    for run_dir in args.run_dirs:
        if (record := export_point(run_dir, args.out)) is None:
            _incomplete(run_dir)
        else:
            records.append(record)
            print(record)
    if not records:
        print("flatshare-bench e2: no complete point to export", file=sys.stderr)
        return 1
    return 0


def _engine(args: argparse.Namespace) -> int:
    print(load_arm(args.arm).engine)
    return 0


def _reset(args: argparse.Namespace) -> int:
    applied = reset(Host.load(), Systemd())
    for unit in ("gateway", "worker"):
        print(f"{unit}: {'restarted' if applied[unit]['restarted'] else 'unchanged'}")
    return 0


def add_e2(commands: argparse._SubParsersAction) -> None:
    e2 = commands.add_parser(
        "e2",
        help="measure a configuration beside its load, and compare several",
        description="Measure voice-to-voice latency beside coding agents, one configuration a run, and compare runs.",
    )
    actions = e2.add_subparsers(dest="action", required=True)

    run = actions.add_parser(
        "run",
        help="measure one configuration, on the control host",
        description="Check the engine, configure the host's units, start the agents' replay, play the calls, and "
        "write the run directory with its summary.",
    )
    run.add_argument("arm", type=Path, help="the configuration's file; the run is named after it")
    run.add_argument("--out", type=Path, required=True, help="the run directory")
    run.add_argument(
        "--node",
        help="the GPU node to measure, through its tunnel (default the host's own)",
    )
    run.add_argument(
        "--profile",
        metavar="NAME",
        help="the GPU node's hardware profile, whose engine settings the run expects (default the host's)",
    )
    run.add_argument(
        "--gpu-source",
        action="append",
        default=[],
        metavar="NODE=REVISION",
        help="a GPU node's deployed revision, for run.json (repeatable)",
    )
    run.add_argument(
        "--agents-seed",
        type=count,
        metavar="N",
        help="the replay's seed, in place of the file's [agents] seed",
    )
    run.add_argument(
        "--kv-sample-s",
        type=seconds,
        default=KV_SAMPLE_S,
        metavar="SECONDS",
        help="how often to sample the engine's KV cache during the calls, 0 for never (default %(default)s)",
    )
    run.add_argument("--save-audio", action="store_true", help="keep the audio of each call")
    run.set_defaults(func=_run)

    report = actions.add_parser("report", help="compare runs: frontier.csv and frontier.md")
    report.add_argument(
        "run_dirs", type=Path, nargs="+", metavar="RUN_DIR", help="a run directory or a record"
    )
    report.add_argument("--out", type=Path, required=True, help="the report's directory")
    report.set_defaults(func=_report)

    export = actions.add_parser(
        "export",
        help="write the compact records of runs, to commit",
        description="Write each complete run's record into OUT/CAMPAIGN/RUN: the files a report reads, without "
        "logs, exports, credentials or home paths.",
    )
    export.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR", help="a run directory")
    export.add_argument("--out", type=Path, required=True, help="the records' directory")
    export.set_defaults(func=_export)

    engine = actions.add_parser(
        "engine", help="print the engine a file asks for, as variant.sh use takes it"
    )
    engine.add_argument("arm", type=Path, help="the configuration's file")
    engine.set_defaults(func=_engine)

    actions.add_parser("reset", help="put back what runs changed on this host").set_defaults(
        func=_reset
    )
