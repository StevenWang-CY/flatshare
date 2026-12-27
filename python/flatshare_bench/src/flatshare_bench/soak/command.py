"""``flatshare-bench soak``: ``run``, ``report`` and ``export``."""

from __future__ import annotations

import argparse
import contextlib
import signal
import sys
from dataclasses import fields
from pathlib import Path

from flatshare_bench.arguments import count, positive, seconds
from flatshare_bench.e2.rundir import gpu_sources
from flatshare_bench.soak.data import load
from flatshare_bench.soak.guard import parse_guards
from flatshare_bench.soak.options import SoakOptions
from flatshare_bench.soak.record import export
from flatshare_bench.soak.run import run_soak
from flatshare_bench.soak.summary import render_hour, render_markdown, summarize, write_summary


def _run(args: argparse.Namespace) -> int:
    # A closed ssh session does not stop a soak; SIGINT and SIGTERM end it, its summary written.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    given = {f.name: getattr(args, f.name) for f in fields(SoakOptions) if hasattr(args, f.name)}
    given |= {"guards": parse_guards(args.guards), "gpu_source": gpu_sources(args.gpu_source)}
    try:
        overall = run_soak(SoakOptions(**given), args.out)["overall"]
        said, code = f"{args.out}: {render_hour(overall)}" if overall else None, 0
    except KeyboardInterrupt:
        said, code = f"flatshare-bench soak: {args.out} aborted", 130
    # The terminal may have closed long ago.
    with contextlib.suppress(OSError):
        if said:
            print(said, file=sys.stderr if code else sys.stdout, flush=True)
    return code


def _report(args: argparse.Namespace) -> int:
    summary = summarize(load(args.soak), args.slo_reference_ms, args.slo_margin_ms)
    if args.write:
        write_summary(args.soak, summary)
    print(render_markdown(summary), end="")
    return 0


def _export(args: argparse.Namespace) -> int:
    try:
        print(export(args.soak, args.out, args.slo_reference_ms, args.slo_margin_ms))
    except ValueError as exc:
        print(f"flatshare-bench soak: {exc}", file=sys.stderr)
        return 1
    return 0


def add_soak(commands: argparse._SubParsersAction) -> None:
    soak = commands.add_parser(
        "soak",
        help="load the deployed service for hours: calls, agents, scrapes and a guard of the GPUs",
        description="Load the service as it is deployed, for hours, and keep every call and every scrape "
        "(python/flatshare_bench/README.md, Hours of service).",
    )
    actions = soak.add_subparsers(dest="action", required=True)

    run = actions.add_parser(
        "run",
        help="run a soak, on the control host",
        description="Check that the host serves as deployed, then load it with calls and agents for --hours, and "
        "write the soak's directory with a summary for each hour and for all. SIGINT or SIGTERM ends it early.",
    )

    def option(group: argparse._ActionsContainer, name: str, field: str, help: str, **more) -> None:
        """An option of the field of SoakOptions, whose default it has."""
        default = getattr(SoakOptions, field)
        shown = f"{help} (default %(default)s)" if default is not None else help
        group.add_argument(name, dest=field, default=default, help=shown, **more)

    run.add_argument("--hours", type=positive, required=True, help="how long, in hours")
    run.add_argument("--out", type=Path, required=True, help="the soak's directory")
    slo = run.add_argument_group("the latency objective")
    option(
        slo,
        "--slo-reference",
        "slo_reference_ms",
        type=positive,
        metavar="MS",
        help="the p95 voice-to-voice latency of the same calls without agents; replies later than it by more "
        "than --slo-margin are counted",
    )
    option(
        slo,
        "--slo-margin",
        "slo_margin_ms",
        type=positive,
        metavar="MS",
        help="what the agents may add to it",
    )
    calls = run.add_argument_group("the calls (flatshare-voice arrivals)")
    option(
        calls,
        "--calls-per-hour",
        "calls_per_hour",
        type=positive,
        help="how many arrive in an hour on average, at random moments",
    )
    option(calls, "--turns", "turns", type=count, help="measured turns of each call")
    option(
        calls,
        "--warmup-turns",
        "warmup_turns",
        type=count,
        help="turns before them that are not measured",
    )
    option(
        calls, "--barge-in", "barge_in", type=float, help="share of the turns with an interruption"
    )
    option(calls, "--caller-seed", "caller_seed", type=int, help="the calls' seed")
    option(
        calls,
        "--dispatch-timeout",
        "dispatch_timeout_s",
        type=positive,
        metavar="SECONDS",
        help="how long a caller waits for the agent before the call counts as refused",
    )
    option(
        calls,
        "--max-open",
        "max_open",
        type=count,
        help="calls open at once at most; one that is due beyond them is skipped",
    )
    option(
        calls,
        "--drain-s",
        "drain_s",
        type=seconds,
        metavar="SECONDS",
        help="how long the calls in progress at the end may play on",
    )
    agents = run.add_argument_group("the agents (AIPerf's replay, as the evaluation runs it)")
    option(
        agents,
        "--agents-sessions",
        "agents_sessions",
        type=count,
        help="sessions replayed at once; 0 for voice alone",
    )
    option(
        agents,
        "--agents-data",
        "agents_data",
        help="the corpus, a directory under ~/flatshare/data that scale-traces wrote",
    )
    option(agents, "--agents-seed", "agents_seed", type=int, help="AIPerf's seed")
    option(
        agents,
        "--think-cap",
        "think_cap_s",
        type=positive,
        metavar="SECONDS",
        help="cap on each recorded think time",
    )
    option(
        agents,
        "--agents-warmup",
        "agents_warmup_s",
        type=seconds,
        metavar="SECONDS",
        help="how long the replay runs before the window opens",
    )
    option(
        agents,
        "--agents-run-hours",
        "agents_run_hours",
        type=seconds,
        metavar="HOURS",
        help="start AIPerf again after this many hours; 0 for one run",
    )
    option(
        agents, "--model", "model", help="the model they ask for (default the serving profile's)"
    )
    service = run.add_argument_group("the scrapes and the guard")
    option(
        service,
        "--scrape-s",
        "scrape_s",
        type=positive,
        metavar="SECONDS",
        help="how often the service is scraped",
    )
    option(
        service,
        "--guard-s",
        "guard_s",
        type=positive,
        metavar="SECONDS",
        help="how often each GPU node is checked",
    )
    service.add_argument(
        "--guard",
        dest="guards",
        action="append",
        default=[],
        metavar="NODE=METHOD",
        help="how a node's GPU is checked: ssh (over its tunnel's target), ssh:TARGET, local (this host's own GPU) "
        "or off (repeatable; default ssh, or local on a single host)",
    )
    option(
        service,
        "--guard-clear-s",
        "guard_clear_s",
        type=seconds,
        metavar="SECONDS",
        help="how long every GPU must stay clear before a paused load resumes",
    )
    service.add_argument(
        "--gpu-source",
        action="append",
        default=[],
        metavar="NODE=REVISION",
        help="a GPU node's deployed revision, for soak.json (repeatable)",
    )
    run.set_defaults(func=_run)

    report = actions.add_parser(
        "report", help="print the summary of a soak, from its directory or its compact record"
    )
    report.add_argument("soak", type=Path, help="a soak's directory, or its compact record")
    report.add_argument("--write", action="store_true", help="write summary.json and summary.md")
    report.set_defaults(func=_report)

    export_ = actions.add_parser(
        "export",
        help="write a soak's compact record, to commit",
        description="Write a soak's compact record: what its summary is made from and the summary, without raw "
        "scrapes, exports, request logs, credentials or home paths.",
    )
    export_.add_argument("soak", type=Path, help="a soak's directory")
    export_.add_argument("--out", type=Path, required=True, help="the record's directory")
    export_.set_defaults(func=_export)
    for parser in (report, export_):
        parser.add_argument(
            "--slo-reference",
            dest="slo_reference_ms",
            type=positive,
            metavar="MS",
            help="the p95 voice-to-voice latency without agents (default the one the soak was run with)",
        )
        parser.add_argument(
            "--slo-margin",
            dest="slo_margin_ms",
            type=positive,
            metavar="MS",
            help="what the agents may add to it (default as the soak was run)",
        )
