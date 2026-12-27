"""Arm files, and whole runs of ``flatshare-bench e2 run`` against fakes: a gateway on loopback, an engine and the
gateway's own socket, a systemctl that only records, and stand-ins for AIPerf and the callers that run as real
processes, so that stopping them is real."""

from __future__ import annotations

import contextlib
import errno
import itertools
import json
import math
import os
import re
import signal
import stat
import sys
import time
import tomllib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest
from hosts import (
    FAKES,
    FROZEN_SCHEDULER,
    PROC,
    REPO,
    REVISION,
    STOCK_SCHEDULER,
    FakeHost,
    engine_metrics,
    fake_engine,
    gone,
    make_home,
    marked,
    titled,
    wait_for,
    write,
)
from servers import Service, UnixServer, UnixService, serve, socket_file, stop

from flatshare_bench.cli import main
from flatshare_bench.e2 import command, rundir, tools
from flatshare_bench.e2 import run as e2
from flatshare_bench.e2.arm import E2Error, Engine, Voice, arm_record, flag_values, load_arm
from flatshare_bench.e2.configure import reset
from flatshare_bench.e2.host import Systemd, exclusive
from flatshare_bench.e2.report import load_points
from flatshare_bench.e2.run import KvSampler, run_point
from flatshare_bench.e2.rundir import gpu_sources, stale_install
from flatshare_bench.e2.summary import render
from flatshare_bench.e2.tools import Process

ARM = """\
label = "stock vLLM, 4 agent sessions"

[voice]
callers = 1
turns = 3
preemptive_generation = false
events = false

[agents]
sessions = 4
warmup = 0.2
data = "corpus"

[gateway]
upstream_priority = []

[gateway.admission]
policy = "static-cap"
background_max_in_flight = 2

[engine]
flags = ["--scheduling-policy", "fcfs", "--max-num-batched-tokens", "2048", "--long-prefill-token-threshold", "0"]
"""

VOICE_ALONE = 'label = "voice alone"\n'


@pytest.fixture(autouse=True)
def _quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "POLL_S", 0.02)
    for name in ("FAKE_AIPERF", "FAKE_BOTS"):
        monkeypatch.delenv(name, raising=False)


# The arm file


AGENTS_ONLY = """\
label = "the agents alone, 4 sessions"

[voice]
callers = 0

[agents]
sessions = 4
warmup = 0.2
data = "corpus"
window_s = 1
"""


def test_an_agents_only_point_has_no_calls_and_a_fixed_window(tmp_path: Path) -> None:
    # A card for agents alone serves no call: the window is [agents] window_s, 355 s by default. A run with calls is
    # measured over them, and its record names no window.
    arm = load_arm(write(tmp_path, "agents.toml", AGENTS_ONLY))
    assert (arm.voice.callers, arm.agents.sessions, arm.agents.window_s) == (0, 4, 1.0)
    default = AGENTS_ONLY.replace("window_s = 1\n", "")
    assert load_arm(write(tmp_path, "default.toml", default)).agents.window_s == 355.0
    assert arm_record(arm)["agents"]["window_s"] == 1.0
    voice = load_arm(write(tmp_path, "a1-voice.toml", VOICE_ALONE))
    assert "window_s" not in arm_record(voice)["agents"]
    assert arm_record(voice)["agents"] == {
        "sessions": 0, "think_cap": 120.0, "warmup": 60.0, "data": "weka-x32", "seed": 11
    }  # fmt: skip
    for text, error in (
        (
            AGENTS_ONLY.replace("sessions = 4", "sessions = 0"),
            "a run without calls needs [agents] sessions",
        ),
        (AGENTS_ONLY.replace("callers = 0", "callers = -1"), "callers cannot be negative"),
        (
            AGENTS_ONLY.replace("callers = 0", "callers = 2"),
            "[agents] window_s is for a run without calls",
        ),
        (AGENTS_ONLY.replace("window_s = 1", "window_s = -5"), "window_s is seconds"),
    ):
        with pytest.raises(E2Error, match=re.escape(error)):
            load_arm(write(tmp_path, "bad.toml", text))


def test_an_arm_file_fills_in_the_defaults(tmp_path: Path) -> None:
    arm = load_arm(write(tmp_path, "a1-voice.toml", VOICE_ALONE))
    assert (arm.name, arm.arm, arm.label) == ("a1-voice", "", "voice alone")
    assert arm.voice == Voice(callers=2, turns=25, barge_in=0.25, preemptive_generation=True)
    assert arm.voice.warmup_turns == 0
    assert (arm.agents.sessions, arm.agents.think_cap) == (0, 120.0)
    assert (arm.gateway, arm.engine, arm.router) == ({}, Engine("frozen", ()), None)


def test_an_arm_file_says_everything_about_its_point(tmp_path: Path) -> None:
    arm = load_arm(write(tmp_path, "a2-stock-s4.toml", ARM))
    assert arm.voice.preemptive_generation is False and arm.voice.barge_in == 0.25
    assert arm.voice.events is False
    assert arm.agents.warmup == 0.2 and isinstance(arm.agents.think_cap, float)
    assert arm.gateway == {
        "upstream_priority": [],
        "admission": {"policy": "static-cap", "background_max_in_flight": 2},
    }
    assert str(arm.engine) == (
        "frozen --scheduling-policy fcfs --max-num-batched-tokens 2048"
        " --long-prefill-token-threshold 0"
    )
    sub = load_arm(write(tmp_path, "a7b.toml", 'arm = "7b"\nlabel = "SGLang"\nrouter = "smg"\n'))
    assert (sub.arm, sub.router) == ("7b", "smg")


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("[agents]\nsessions = 2\n", "label is required"),
        ('label = "x"\ncallers = 2\n', "unknown key(s): callers"),
        ('label = "x"\n[voice]\ncaller = 2\n', "[voice]: unknown key(s): caller"),
        ('label = "x"\n[voice]\nturns = true\n', "turns must be int, not True"),
        ('label = "x"\n[agents]\nwarmup = "60"\n', "warmup must be float"),
        ('label = "x"\n[voice]\npreemptive_generation = 1\n', "must be bool"),
        ('label = "x"\n[voice]\nevents = "off"\n', "events must be bool"),
        ('label = "x"\nrouter = "nginx"\n', "router can only be smg"),
        ('label = "x"\n[voice]\nbarge_in = 1.5\n', "barge_in is a share"),
        ('label = "x"\n[voice]\nwarmup_turns = -1\n', "warmup_turns cannot be negative"),
        ('label = "x"\n[engine]\nflags = ["--a b"]\n', "is not a plain word"),
        ('label = "x"\n[engine]\nflags = ["512"]\n', "follows no flag"),
        ('label = "x"\n[engine]\nflags = "--a"\n', "flags must be list"),
        ("label = \n", "a2.toml"),
        (
            'label = "x"\n[gateway.nodes.a]\nupstream = "http://127.0.0.1:1"\n',
            "[gateway] takes no nodes and no placement",
        ),
        (
            'label = "x"\n[gateway.placement]\npolicy = "least-loaded"\n',
            "[gateway] takes no nodes and no placement",
        ),
    ],
)
def test_a_wrong_arm_file_says_what_is_wrong(tmp_path: Path, text: str, error: str) -> None:
    with pytest.raises(E2Error, match=re.escape(error)):
        load_arm(write(tmp_path, "a2.toml", text))


def test_flag_values_pair_each_flag_with_its_value() -> None:
    flags = ["--max-num-seqs", "12", "--no-async-scheduling", "--watermark", "0.1", "--x"]
    assert flag_values(flags) == {
        "--max-num-seqs": "12",
        "--no-async-scheduling": "true",
        "--watermark": "0.1",
        "--x": "true",
    }


# The gateway's configuration and the environment files


# The engine


# Processes


# A point, against fakes


class CountingEngine(UnixServer):
    """An engine's /metrics on a Unix socket, as the tunnel's on cyan, that counts the connections it accepts and
    keeps each one open between requests (HTTP/1.1), as vLLM does for 60 s; the requests numbered in ``drop`` get
    no answer, and lose their connection."""

    def __init__(self, drop: frozenset[int] = frozenset()) -> None:
        self.accepted = self.requests = 0
        self.drop = drop
        self.path = socket_file("flatshare-kv-")
        super().__init__(str(self.path), _KeepAlive)
        serve(self)

    def get_request(self):
        request = super().get_request()
        self.accepted += 1
        return request


class _KeepAlive(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: CountingEngine

    def do_GET(self) -> None:
        self.server.requests += 1
        if self.server.requests in self.server.drop:
            self.close_connection = True
            return
        body = (
            b'vllm:kv_cache_usage_perc{engine="0"} 0.5\n'
            b'vllm:num_requests_running{engine="0"} 2\n'
            b'vllm:num_requests_waiting{engine="0"} 0\n'
        )
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


def gateway_metrics(n: int, ended: int = 0) -> tuple[int, str]:
    """The gateway's metrics at its ``n``-th scrape, when it had ended ``ended`` requests."""
    return 200, (
        f'flatshare_gateway_request_outcomes_total{{class="realtime",outcome="completed"}} {ended}\n'
        f'flatshare_gateway_requests_total{{class="realtime",status="200"}} {10 * n}\n'
        f'flatshare_gateway_first_byte_seconds_bucket{{class="realtime",le="0.1"}} {8 * n}\n'
        f'flatshare_gateway_first_byte_seconds_bucket{{class="realtime",le="0.5"}} {10 * n}\n'
        f'flatshare_gateway_first_byte_seconds_bucket{{class="realtime",le="+Inf"}} {10 * n}\n'
        f'flatshare_gateway_first_byte_seconds_sum{{class="realtime"}} {0.9 * n}\n'
        f'flatshare_gateway_first_byte_seconds_count{{class="realtime"}} {10 * n}\n'
    )


class FakeSystemd(Systemd):
    """Records systemctl calls; the worker runs with fixed endpointing and registers at once. A unit
    in ``failing`` does not start, and its log says why. ``journals`` gives a unit's journal from
    ``since`` to ``until``; otherwise the gateway's holds the request lines of ten realtime requests
    (GATEWAY_FIRST_BYTES) and any other unit's only the worker's registration. ``ended`` counts the
    requests the gateway's journal reads show ending, which the fake gateway's metrics report: a point
    reads its base before the journal and its last count before the check reads it again."""

    def __init__(self, env: dict[str, str] | None = None) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.running: set[str] = set()
        self.failing: set[str] = set()
        self.journals: dict[str, Callable[[float, float | None], str]] = {}
        self.ended = 0
        self.env = env or {
            "FLATSHARE_TURN_DETECTION": "vad",
            "FLATSHARE_VOICE_MODE": "bench",
            "FLATSHARE_LLM_UDS": "/run/user/1/flatshare/gateway.sock",
        }

    def __call__(self, *args: str) -> str:
        if args[0] == "show":
            return " ".join(f"{k}={v}" for k, v in self.env.items())
        self.calls.append(args)
        if args[0] in ("start", "restart") and args[1] in self.failing:
            raise E2Error(f"systemctl --user {' '.join(args)}: Job for {args[1]}.service failed")
        if args[0] == "start":
            self.running.add(args[1])
        elif args[0] == "stop":
            self.running.discard(args[1])
        return ""

    def active(self, unit: str) -> bool:
        return unit in self.running

    def journal(self, unit: str, since: float, until: float | None = None) -> str:
        if unit in self.failing:
            return f"{unit}: starting\n{unit}: config: unknown field `upstream_priority`\n"
        if unit in self.journals:
            text = self.journals[unit](since, until)
        elif unit == "flatshare-gateway":
            text = "\n".join(
                logged_request(since + n / 100, "realtime", first_byte)
                for n, first_byte in enumerate(GATEWAY_FIRST_BYTES, 1)
            )
        else:
            return "registered worker"
        if unit == "flatshare-gateway":
            self.ended += ended_requests(text, since, until)
        return text


def ended_requests(journal: str, since: float, until: float | None) -> int:
    """The requests that went upstream with a class (a ``class`` and an ``outcome``) whose lines in a
    fake gateway journal end within ``since``..``until``."""
    ended = 0
    for line in journal.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("message") == "request" and "class" in record and "outcome" in record:
            at = datetime.fromisoformat(record["timestamp"]).timestamp()
            ended += since < at <= (until or math.inf)
    return ended


GATEWAY_FIRST_BYTES = (50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0)
"""The first bytes of the realtime requests the fake gateway logs during the calls."""


@dataclass
class Cyan:
    host: FakeHost
    systemd: FakeSystemd
    gateway: Service
    gateway_socket: UnixService
    engine: UnixService
    scheduler: dict[str, Any]
    """What the engine's /server_info reports, as variant.sh use would leave it."""
    arms: Path


@pytest.fixture
def cyan(tmp_path: Path) -> Iterator[Cyan]:
    if not hasattr(os, "waitid"):
        pytest.skip(tools.NEEDS_WAITID)  # every point runs its tools
    home = make_home(tmp_path / "home", "corpus")
    scheduler = dict(FROZEN_SCHEDULER)
    systemd = FakeSystemd()
    # AIPerf's TCP listener, and the socket from which a point reads the gateway's metrics.
    gateway = Service({"/ready": lambda n: (200, "")})
    socket = UnixService({"/metrics": lambda n: gateway_metrics(n, systemd.ended)})
    engine = fake_engine(scheduler)
    host = FakeHost(
        home=home, gateway_url=gateway.url, gateway_socket=socket.url, engine_url=engine.url
    )
    arms = tmp_path / "arms"
    arms.mkdir()
    yield Cyan(host, systemd, gateway, socket, engine, scheduler, arms)
    for service in (gateway, socket, engine):
        stop(service)


def run(cyan: Cyan, name: str, text: str, out: str | None = None) -> dict[str, Any]:
    """A run on the fake hosts, without the KV sampler, whose reads the fake engine's counters would count."""
    arm_file = write(cyan.arms, f"{name}.toml", text)
    path = cyan.host.root / "runs" / (out or name)
    return run_point(arm_file, path, cyan.host, cyan.systemd, kv_sample_s=0)


def run_stock(cyan: Cyan, out: str | None = None) -> dict[str, Any]:
    """The stock arm, on an engine switched to it as variant.sh use would."""
    cyan.scheduler.update(STOCK_SCHEDULER)
    return run(cyan, "a2-stock-s4", ARM, out)


def record(cyan: Cyan, name: str) -> dict[str, Any]:
    return json.loads((cyan.host.root / "runs" / name / "run.json").read_text())


def test_an_arm_with_turn_hints_links_the_workers_drop_in_and_reset_removes_it(cyan: Cyan) -> None:
    hinted = VOICE_ALONE + "\n[voice]\nturn_hints = true\n"
    run(cyan, "a1-voice-hints", hinted)
    worker = cyan.host.units / "flatshare-voice-worker.service.d"
    assert {link.readlink().parts[-2] for link in worker.glob("variant-*.conf")} >= {"turn-hints"}
    drop_in = REPO / "deploy" / "cyan" / "variants" / "turn-hints" / "flatshare-voice-worker.conf"
    assert "Environment=FLATSHARE_TURN_HINTS=true" in drop_in.read_text().splitlines()
    assert record(cyan, "a1-voice-hints")["cyan"]["worker"]["turn_hints"] is True
    reset(cyan.host, cyan.systemd)
    assert not list(worker.glob("variant-turn-hints.conf"))


def test_voice_alone_runs_the_calls_on_the_host_as_it_is(cyan: Cyan) -> None:
    summary = run(cyan, "a1-voice", VOICE_ALONE)
    out = cyan.host.root / "runs" / "a1-voice"
    # The gateway as configured, but for its inference canary, which every point switches off; nothing else
    # changes, so only the gateway restarts.
    assert cyan.systemd.calls == [("daemon-reload",), ("restart", "flatshare-gateway")]
    deployed = tomllib.loads((cyan.host.config / "gateway.toml").read_text())
    generated = tomllib.loads((cyan.host.config / "gateway-e2.toml").read_text())
    assert "canary" not in deployed and generated == deployed | {"canary": {"enabled": False}}
    assert cyan.engine.hits["/reset_prefix_cache"] == 2  # retried until the engine could
    assert not (out / "aiperf.log").exists()
    run_json = record(cyan, "a1-voice")
    assert run_json["status"] == "complete"
    frozen = ["--scheduling-policy", "--max-num-batched-tokens", "--long-prefill-token-threshold"]
    model = ["--model", "--revision", "--max-model-len"]  # the node's profile's
    assert run_json["engine"] == {
        "server": "vllm",
        "version": "0.32.0",
        "pool_tokens": 36400,
        "flags": {"checked": [*frozen, *model], "unchecked": []},
    }
    assert run_json["profile"] == "rtx-5060-ti"
    engine = json.loads((out / "engine.json").read_text())
    assert engine["scheduler_config"] == FROZEN_SCHEDULER
    assert engine["model_config"]["hf_token"] == "<redacted>"
    assert run_json["cyan"]["llm_path"].endswith("gateway.sock")
    assert run_json["cyan"]["gateway"]["config"]["canary"] == {"enabled": False}
    assert run_json["versions"]["aiperf"] == "0.13.0"
    # No campaign named the GPU node's revision; it goes beside cyan's.
    assert list(run_json["versions"])[:2] == ["source", "gpu_source"]
    assert run_json["versions"]["gpu_source"] is None
    assert (out / "arm.toml").read_text().startswith("label = ")
    args = json.loads((out / "bots.args").read_text())
    assert args[args.index("--turns") + 1] == "25" and args[args.index("--callers") + 1] == "2"
    assert "--save-audio" not in args and run_json["save_audio"] is False
    assert args[args.index("--warmup-turns") + 1] == "0"
    assert summary["name"] == "a1-voice" and summary["background"] is None
    assert summary["voice"]["v2v_ms"]["p95"] == 1800.0
    assert summary["engine"]["preemptions"] == 1  # one scrape apart
    # Exactly from the gateway's request lines of the calls, which the run keeps.
    assert len((out / "gateway.jsonl").read_text().splitlines()) == len(GATEWAY_FIRST_BYTES)
    assert summary["gateway"]["realtime_first_byte_ms"] == {
        "n": 10, "mean": 95.0, "p50": 95.0, "p95": 135.5, "p99": 139.1, "source": "log",
    }  # fmt: skip
    assert summary["worker"] is None  # nor does this worker log turn lines
    assert json.loads((out / "summary.json").read_text()) == summary


@PROC
def test_a_point_kills_what_its_own_runs_left_and_not_another_sessions_tools(cyan: Cyan) -> None:
    # Runs under another home hold another lock, and may be going on.
    other_root = cyan.host.root.parent / "other-session" / "flatshare"
    left, others = marked(f"{cyan.host.root}/1-1"), marked(f"{other_root}/2-2")
    try:
        run(cyan, "a1-voice", VOICE_ALONE)
        assert left.wait(timeout=5) == -9
        assert others.poll() is None  # the other session's tool runs on
        assert record(cyan, "a1-voice")["leftovers_killed"] == [left.pid]
    finally:
        left.kill()
        others.kill()


@PROC
def test_a_point_ends_the_group_a_killed_runs_tool_left_its_titled_processes_too(
    cyan: Cyan, tmp_path: Path
) -> None:
    """A service that has set its title carries no mark any more: the next run finds it by its process group."""
    pytest.importorskip("setproctitle")
    artifacts = tmp_path / "left"
    env = os.environ | {"FLATSHARE_BENCH_ARTIFACTS": str(artifacts), "FAKE_AIPERF": "titled"}
    command = [sys.executable, str(FAKES / "fake_aiperf.py")]
    tool = Process("AIPerf", command, tmp_path / "left.log", env, tools.tool_scope(cyan.host))
    child = int(wait_for(artifacts / "child.pid").read_text())
    try:
        titled(child)
        run(cyan, "a1-voice", VOICE_ALONE)
        killed = record(cyan, "a1-voice")["leftovers_killed"]
        assert sorted(killed) == sorted([tool.popen.pid, child])
        assert gone(child) and tool.popen.wait(timeout=5) == -9
    finally:
        for pid in (child, tool.popen.pid):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def test_a_point_whose_leftovers_cannot_be_ended_fails_and_says_why(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(scope: str) -> list[int]:
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), scope)

    monkeypatch.setattr(rundir, "kill_left", refused)
    with pytest.raises(PermissionError):
        run(cyan, "a1-voice", VOICE_ALONE)
    run_json = record(cyan, "a1-voice")
    assert run_json["status"] == "failed" and "Permission denied" in run_json["error"]


def test_a_point_with_agents_configures_cyan_and_stops_aiperf_after_the_calls(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stand-in leaves a temp directory, as AIPerf does.
    monkeypatch.setenv("FAKE_AIPERF_TEMP", "1")
    summary = run_stock(cyan)
    out = cyan.host.root / "runs" / "a2-stock-s4"
    units = cyan.host.units
    gateway_link = units / "flatshare-gateway.service.d" / "variant-e2-gateway.conf"
    worker = units / "flatshare-voice-worker.service.d"
    assert gateway_link.readlink().parts[-2:] == ("e2-gateway", "flatshare-gateway.conf")
    assert {link.readlink().parts[-2] for link in worker.glob("variant-*.conf")} == {
        "no-preemptive-generation",
        "no-events",
    }
    assert (
        REPO / "deploy" / "cyan" / "variants" / "no-events" / "flatshare-voice-worker.conf"
    ).exists()
    assert cyan.systemd.calls == [  # the worker restarts once for both of its drop-ins
        ("daemon-reload",),
        ("restart", "flatshare-gateway"),
        ("restart", "flatshare-voice-worker"),
    ]
    generated = cyan.host.config / "gateway-e2.toml"
    assert stat.S_IMODE(generated.stat().st_mode) == 0o600  # it holds the key digests
    config = tomllib.loads(generated.read_text())
    assert config["upstream_priority"] == [] and config["admission"]["policy"] == "static-cap"
    assert config["canary"] == {"enabled": False}  # every point's, beside the arm's table
    assert config["tenants"]["agents"]["keys_sha256"] == ["<sha256 of the agents key>"]
    env = json.loads((out / "aiperf" / "env.json").read_text())
    assert env["FLATSHARE_BENCH_URL"] == f"{cyan.gateway.url}/v1/chat/completions"
    assert env["FLATSHARE_BENCH_API_KEY"] == "agents-key"
    assert env["FLATSHARE_BENCH_SESSIONS"] == "4"
    # The model of the node's profile, since the arm's flags name none.
    assert (
        env["FLATSHARE_BENCH_MODEL"]
        == env["FLATSHARE_BENCH_TOKENIZER"]
        == "Qwen/Qwen3-4B-Instruct-2507-FP8"
    )
    assert env["AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID"] == "false"  # from configs/aiperf.env
    # AIPerf's temp files went to a directory of its own, which went with it.
    scratch, left = Path(env["TMPDIR"]), Path((out / "aiperf" / "left.txt").read_text())
    assert scratch.name.startswith("flatshare-aiperf-") and left.parent == scratch
    assert not scratch.exists()
    run_json = record(cyan, "a2-stock-s4")
    assert run_json["aiperf"] == {"exit_status": 0}
    assert run_json["cyan"]["worker"] == {
        "restarted": True,
        "preemptive_generation": False,
        "events": False,
        "turn_hints": False,
    }
    assert "agents-key" not in (out / "run.json").read_text()
    assert run_json["cyan"]["gateway"]["config"]["tenants"]["agents"]["keys_sha256"] == [
        "<redacted>"
    ]
    assert "Exporting all records" in (out / "aiperf.log").read_text()  # SIGINT let it finish
    background = summary["background"]
    assert background["requests"] > 0 and background["errors"] == 0
    assert background["tokens_per_s"] == pytest.approx(
        background["requests_per_s"] * 1010, rel=0.01
    )
    assert 100 <= background["ttft_ms"]["p50"] <= 109
    assert 20 <= background["itl_ms"]["p50"] <= 24  # AIPerf's per request
    window = run_json["window"]
    assert 0.3 <= window["end"] - window["start"] < 5


def test_an_agent_point_samples_the_engines_kv(cyan: Cyan) -> None:
    # The KV pool is full at every other read (2 of its 2,274 blocks free) and half used at the others.
    def metrics(n: int) -> tuple[int, str]:
        _, counters = engine_metrics(1)
        full = n % 2 == 1
        return 200, counters + (
            f'vllm:kv_cache_usage_perc{{engine="0"}} {0.999 if full else 0.5}\n'
            f'vllm:num_requests_running{{engine="0"}} {4 if full else 2}\n'
            'vllm:num_requests_waiting{engine="0"} 1\n'
        )

    model = {
        "model": "Qwen/Qwen3-4B-Instruct-2507-FP8",
        "revision": REVISION,
        "max_model_len": 32768,
    }
    config = {
        "model_config": model,
        "cache_config": {"block_size": 16, "num_gpu_blocks": 2275},
        "scheduler_config": cyan.scheduler,
        "additional_config": {},
    }
    cyan.engine.routes["/metrics"] = metrics
    cyan.engine.routes["/server_info"] = lambda n: (200, {"vllm_config": config})
    cyan.scheduler.update(STOCK_SCHEDULER)
    arm_file = write(cyan.arms, "a2-stock-s4.toml", ARM)
    out = cyan.host.root / "runs" / "a2-stock-s4"
    summary = run_point(arm_file, out, cyan.host, cyan.systemd, kv_sample_s=0.02)
    assert record(cyan, "a2-stock-s4")["kv_sample_s"] == 0.02
    lines = (out / "metrics" / "engine-kv.csv").read_text().splitlines()
    assert lines[0] == "time,kv_cache_usage,running,waiting"
    window = record(cyan, "a2-stock-s4")["window"]
    times = [float(line.split(",")[0]) for line in lines[1:]]
    assert times == sorted(times) and window["start"] <= times[0]
    kv = summary["kv"]
    assert kv["samples"] >= 5 and 0.25 <= kv["running_share"] <= 0.75
    assert kv["free_blocks"]["min"] == 2 and kv["running"]["max"] == 4
    assert kv["waiting"] == {"p50": 1, "max": 1}
    # A voice-alone point has no agents, and so no samples.
    cyan.scheduler.update(FROZEN_SCHEDULER)
    alone = run_point(
        write(cyan.arms, "a1-voice.toml", VOICE_ALONE),
        cyan.host.root / "runs" / "a1-voice",
        cyan.host,
        cyan.systemd,
        kv_sample_s=0.02,
    )
    assert (
        alone["kv"] is None
        and not (cyan.host.root / "runs" / "a1-voice" / "metrics" / "engine-kv.csv").exists()
    )
    assert record(cyan, "a1-voice")["kv_sample_s"] is None
    # An interval of 0 samples nothing.
    cyan.scheduler.update(STOCK_SCHEDULER)
    unsampled = cyan.host.root / "runs" / "a2-stock-s4-w5"
    plain = run_point(
        write(cyan.arms, "a2-stock-s4-w5.toml", ARM),
        unsampled,
        cyan.host,
        cyan.systemd,
        kv_sample_s=0,
    )
    assert plain["kv"] is None and not (unsampled / "metrics" / "engine-kv.csv").exists()
    assert record(cyan, "a2-stock-s4-w5")["kv_sample_s"] is None


def test_the_kv_sampler_keeps_one_connection_to_the_engine(tmp_path: Path) -> None:
    # Each new one would be an SSH session on the GPU node. It opens another only after a request failed, here the 4th.
    engine = CountingEngine(drop=frozenset({4}))
    path = tmp_path / "engine-kv.csv"
    with KvSampler(f"unix:{engine.path}", path, 0.01):
        deadline = time.monotonic() + 20
        while engine.requests < 10 and time.monotonic() < deadline:
            time.sleep(0.01)
    stop(engine)
    assert engine.requests >= 10 and engine.accepted == 2
    rows = path.read_text().splitlines()[1:]
    assert len(rows) == engine.requests - 1  # every answered sample, the failed one left out


def test_e2_run_takes_the_kv_samplers_interval(tmp_path: Path, monkeypatch) -> None:
    seen: list[float] = []

    def recorded(arm_file, out, host, **options):
        seen.append(options["kv_sample_s"])
        raise E2Error("recorded")

    monkeypatch.setattr(command, "run_point", recorded)
    monkeypatch.setenv("HOME", str(tmp_path))  # Host.load reads the host's settings from the home
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGHUP, signal.SIGTERM)}
    arm = write(tmp_path, "a2-stock-s4.toml", ARM)
    try:
        args = ["e2", "run", str(arm), "--out", str(tmp_path / "out")]
        for extra in ([], ["--kv-sample-s", "0"], ["--kv-sample-s", "2.5"]):
            assert main([*args, *extra]) == 1
        for wrong in (["--kv-sample-s", "-1"], ["--agents-seed", "-1"]):
            with pytest.raises(SystemExit):
                main([*args, *wrong])
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    assert seen == [e2.KV_SAMPLE_S, 0.0, 2.5]  # the CLI's default is the run's


def test_a_campaign_sets_the_agents_seed_and_run_json_keeps_it(cyan: Cyan) -> None:
    arm_file = write(cyan.arms, "a2-stock-s4.toml", ARM)
    cyan.scheduler.update(STOCK_SCHEDULER)
    runs = cyan.host.root / "runs"
    for out, seed, used in (("own", None, 11), ("campaign", 13, 13)):
        run_point(arm_file, runs / out, cyan.host, cyan.systemd, agents_seed=seed)
        run_json = json.loads((runs / out / "run.json").read_text())
        env = json.loads((runs / out / "aiperf" / "env.json").read_text())
        assert (env["FLATSHARE_BENCH_SEED"], run_json["agents_seed"]) == (str(used), used)
        assert run_json["arm"]["agents"]["seed"] == 11  # the arm as read
    cyan.scheduler.update(FROZEN_SCHEDULER)
    run(cyan, "a1-voice", VOICE_ALONE)  # no replay, no seed
    assert record(cyan, "a1-voice")["agents_seed"] is None


def stale_metadata(monkeypatch: pytest.MonkeyPatch) -> str:
    """flatshare-bench's installed metadata as an editable install left it before a version change; returns
    the version of the source it runs."""
    versions = {"flatshare-bench": "0.1.0"}
    real = rundir.metadata.version
    monkeypatch.setattr(rundir.metadata, "version", lambda name: versions.get(name) or real(name))
    return tomllib.loads(rundir.PYPROJECT.read_text())["project"]["version"]


def test_a_point_is_refused_on_an_install_older_than_its_source(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert stale_install() is None  # these tests' own environment is synced from the source
    source = stale_metadata(monkeypatch)
    out = cyan.host.root / "runs" / "stale"
    error = f"was installed at version 0.1.0 and its source is {source}: sync the venv"
    with pytest.raises(E2Error, match=re.escape(error)):
        run_point(write(cyan.arms, "a.toml", VOICE_ALONE), out, cyan.host, cyan.systemd)
    assert not out.exists() and cyan.systemd.calls == []
    assert stale_install(tmp_path / "pyproject.toml") is None  # an installed wheel has no source


def test_the_same_arm_again_restarts_nothing(cyan: Cyan) -> None:
    run_stock(cyan)
    cyan.systemd.calls.clear()
    run_stock(cyan, out="again")
    assert cyan.systemd.calls == []
    cyan.scheduler.update(FROZEN_SCHEDULER)
    run(cyan, "a1-voice", VOICE_ALONE)  # and back: the arm's settings go, the units restart
    assert cyan.systemd.calls == [
        ("daemon-reload",),
        ("restart", "flatshare-gateway"),
        ("restart", "flatshare-voice-worker"),
    ]
    # The worker's drop-ins go; the gateway's stays, for the canary that every point switches off.
    linked = [p.name for p in cyan.host.units.glob("*.service.d/variant-*.conf")]
    assert linked == ["variant-e2-gateway.conf"]


def logged_request(
    at: float, slo_class: str | None, first_byte_ms: float | None, **fields: Any
) -> str:
    """One of the gateway's JSON request lines (log_format = "json"), for a request that ended at
    ``at``; like the gateway, it leaves out the fields it has no value for."""
    stamp = (
        datetime.fromtimestamp(at, UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    )
    line = {
        "timestamp": stamp,
        "level": "INFO",
        "message": "request",
        "class": slo_class,
        "route": "chat_completions",
        "status": 200,
        "outcome": "completed",
        "first_byte_ms": first_byte_ms,
        "total_ms": 2000.0,
        "target": "flatshare_gateway::request",
    }
    return json.dumps({k: v for k, v in (line | fields).items() if v is not None})


def worker_line(name: str, message: str, **fields: Any) -> str:
    """One of the voice worker's JSON log lines, as LiveKit's formatter writes them."""
    line = {"message": message, "level": "INFO", "name": name, **fields, "pid": 7}
    return json.dumps(line | {"timestamp": "2026-10-23T05:00:00+00:00"})


TURNS, SESSIONS = "flatshare_voice.turns", "flatshare_voice.events"


def test_a_point_keeps_the_gateways_requests_and_the_workers_lines(cyan: Cyan) -> None:
    def gateway(since: float, until: float | None) -> str:
        assert until is not None and since < until  # the window of the calls
        first_bytes = (120.0, 180.0, 240.0)
        return "\n".join(
            [
                logged_request(since - 0.5, "realtime", 999.0),  # in journalctl's second, earlier
                *(
                    logged_request(since + n / 100, "realtime", b)
                    for n, b in enumerate(first_bytes, 1)
                ),
                logged_request(since + 0.05, "background", 3000.0),
                logged_request(since + 0.06, None, None, route="events", status=202, outcome=None),
                '{"timestamp":"2026-10-23T05:00:00.000000Z","message":"lifecycle event"}',
                "flatshare-gateway serving",
            ]
        )

    reads: list[float | None] = []
    counts = {"turns": 1, "events_sent": 10, "events_dropped": 1, "events_failed": 0}
    ended = [worker_line(SESSIONS, "session ended", session_id=f"s{n}", **counts) for n in (0, 1)]

    def worker(since: float, until: float | None) -> str:
        reads.append(until)
        return "\n".join(
            [
                "registered worker",
                worker_line(TURNS, "turn", session_id="s0", turn=0, e2e_ms=1000.0),
                worker_line(
                    TURNS, "turn", session_id="s1", turn=0, llm_ttft_ms=50.0, e2e_ms=1200.0
                ),
                *(ended if len(reads) >= 3 else []),  # the sessions end a little after the calls
            ]
        )

    cyan.systemd.journals = {"flatshare-gateway": gateway, "flatshare-voice-worker": worker}
    summary = run(cyan, "a1-voice", VOICE_ALONE)
    out = cyan.host.root / "runs" / "a1-voice"
    kept = [json.loads(line) for line in (out / "gateway.jsonl").read_text().splitlines()]
    assert len(kept) == 6 and {line["message"] for line in kept} == {"request"}
    # Exact, from the three realtime requests that ended during the calls.
    assert summary["gateway"]["realtime_first_byte_ms"] == {
        "n": 3, "mean": 180.0, "p50": 180.0, "p95": 234.0, "p99": 238.8, "source": "log",
    }  # fmt: skip
    assert summary["gateway"]["background_first_byte_ms"]["p50"] == 3000.0
    assert len(reads) == 3, "it waited for both calls' sessions to end"
    assert "session ended" in (out / "voice-worker.log").read_text()
    worker_summary = summary["worker"]
    assert (worker_summary["sessions"], worker_summary["turns"]) == (2, 2)
    assert worker_summary["events"] == {"sent": 20, "dropped": 2, "failed": 0}
    assert worker_summary["waterfall"]["e2e_ms"]["p50"] == 1100.0
    assert worker_summary["waterfall"]["llm_ttft_ms"]["n"] == 1
    assert worker_summary["waterfall"]["end_of_turn_ms"] == {"n": 0}


def test_a_call_opens_with_its_warm_up_turns_which_nothing_measures(cyan: Cyan) -> None:
    def worker(since: float, until: float | None) -> str:
        lines = ["registered worker"]
        for session in ("s0", "s1"):  # each session's reply to the warm-up line comes first
            for turn, e2e in ((0, 9000.0), (1, 1000.0), (2, 1200.0), (3, 1400.0)):
                lines.append(worker_line(TURNS, "turn", session_id=session, turn=turn, e2e_ms=e2e))
            lines.append(worker_line(SESSIONS, "session ended", session_id=session))
        return "\n".join(lines)

    cyan.systemd.journals = {"flatshare-voice-worker": worker}
    arm = VOICE_ALONE + "[voice]\ncallers = 2\nturns = 3\nwarmup_turns = 1\n"
    summary = run(cyan, "a1-warm", arm)
    out = cyan.host.root / "runs" / "a1-warm"
    args = json.loads((out / "bots.args").read_text())
    assert args[args.index("--warmup-turns") + 1] == "1"
    assert record(cyan, "a1-warm")["arm"]["voice"]["warmup_turns"] == 1
    turns = [json.loads(line) for line in (out / "bots" / "turns.jsonl").read_text().splitlines()]
    assert [t["turn"] for t in turns if t.get("warmup")] == [0, 0]  # one a call, kept, marked
    waterfall = summary["worker"]["waterfall"]["e2e_ms"]
    assert (summary["worker"]["turns"], waterfall["n"], waterfall["p50"]) == (6, 6, 1200.0)
    assert "calls: 2 callers, 3 turns each after 1 warm-up" in (out / "run.log").read_text()


def test_a_point_checks_that_the_journal_kept_every_request_line(cyan: Cyan) -> None:
    run(cyan, "a1-voice", VOICE_ALONE)
    # Ten requests ended between the idle moments before and after the point, and the journal has their lines.
    assert record(cyan, "a1-voice")["gateway_log"] == {"request_lines": 10, "requests_ended": 10}

    # journald dropped a line: what the check reads lacks one of the requests the gateway counted.
    reads = itertools.count()

    def dropping(since: float, until: float | None) -> str:
        n = 10 if next(reads) == 0 else 9
        return "\n".join(
            logged_request(since + i / 100, "realtime", 100.0) for i in range(1, n + 1)
        )

    cyan.systemd.journals["flatshare-gateway"] = dropping
    with pytest.raises(E2Error, match="kept 9 request lines of the 10 requests it ended"):
        run(cyan, "a1-voice", VOICE_ALONE, out="dropped")
    assert record(cyan, "dropped")["status"] == "failed"


def test_a_gateway_that_does_not_go_idle_fails_the_point(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(e2, "GATEWAY_IDLE_S", 0.2)
    cyan.gateway_socket.routes["/metrics"] = lambda n: (
        200,
        f'flatshare_gateway_request_outcomes_total{{class="background",outcome="completed"}} {n}\n'
        'flatshare_gateway_streams_active{class="background"} 1\n',
    )
    with pytest.raises(E2Error, match="the gateway did not go idle within"):
        run(cyan, "a1-voice", VOICE_ALONE)


def test_a_gateway_that_logs_no_request_lines_fails_the_point(cyan: Cyan) -> None:
    cyan.systemd.journals = {
        "flatshare-gateway": lambda since, until: "flatshare-gateway serving"
    }  # text
    with pytest.raises(E2Error, match="the gateway logged no request line for the calls"):
        run(cyan, "a1-voice", VOICE_ALONE)
    run_json = record(cyan, "a1-voice")
    assert run_json["status"] == "failed" and 'log_format = "json"' in run_json["error"]
    assert not (cyan.host.root / "runs" / "a1-voice" / "summary.json").exists()


def test_the_worker_journal_waits_only_for_sessions_that_end(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(e2, "SESSIONS_END_S", 0.2)
    reads: list[float | None] = []

    def journal(*lines: str) -> Callable[[float, float | None], str]:
        def read(since: float, until: float | None) -> str:
            reads.append(until)
            return "\n".join(["registered worker", *lines])

        return read

    # A worker that logs no turn lines (a build from before them): nothing to wait for.
    cyan.systemd.journals = {"flatshare-voice-worker": journal()}
    assert run(cyan, "a1-voice", VOICE_ALONE)["worker"] is None
    assert len(reads) == 1
    # Two calls and one session that ends: the wait is bounded, and the summary says what came.
    turn = worker_line(TURNS, "turn", session_id="s", turn=0, e2e_ms=900.0)
    cyan.systemd.journals = {
        "flatshare-voice-worker": journal(
            turn, worker_line(SESSIONS, "session ended", session_id="s")
        )
    }
    reads.clear()
    summary = run(cyan, "a1-voice", VOICE_ALONE, out="again")
    assert len(reads) >= 3
    assert (summary["worker"]["sessions"], summary["worker"]["events"]) == (1, None)


def test_run_json_keeps_each_gpu_nodes_deployed_revision(cyan: Cyan, capsys) -> None:
    arm_file = write(cyan.arms, "a1-voice.toml", VOICE_ALONE)
    out = cyan.host.root / "runs" / "a1-voice"
    sources = gpu_sources(["phastform=v0.3-30-g6851e13", "gray="])
    assert sources == {"phastform": "v0.3-30-g6851e13", "gray": None}
    run_point(arm_file, out, cyan.host, cyan.systemd, gpu_source=sources)
    assert record(cyan, "a1-voice")["versions"]["gpu_source"] == sources
    for values, error in (
        (["phastform"], "'phastform' is not NODE=REVISION"),
        (["phastform=v0.3 dirty"], "is not NODE=REVISION"),
        (["a b=v0.3"], "is not NODE=REVISION"),
        (["gray=a", "gray=b"], "names gray twice"),
    ):
        with pytest.raises(E2Error, match=re.escape(error)):
            gpu_sources(values)
    # The command line refuses one before it measures anything.
    args = ["e2", "run", str(arm_file), "--out", str(out.with_name("again"))]
    assert main([*args, "--gpu-source", "phastform"]) == 1
    assert "--gpu-source 'phastform' is not NODE=REVISION" in capsys.readouterr().err
    assert not out.with_name("again").exists()


def test_the_callers_save_their_audio_when_the_run_asks(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch
) -> None:
    # They write it after their calls have ended, and the window and its last metrics end with the calls.
    monkeypatch.setenv("FAKE_BOTS_SAVE_SECONDS", "1.0")
    arm_file = write(cyan.arms, "a1-voice.toml", VOICE_ALONE)
    out = cyan.host.root / "runs" / "a1-voice"
    run_point(arm_file, out, cyan.host, cyan.systemd, save_audio=True)
    assert "--save-audio" in json.loads((out / "bots.args").read_text())
    assert record(cyan, "a1-voice")["save_audio"] is True  # a run option, not the arm's
    saved = float((out / "bots" / "saved").read_text())
    assert record(cyan, "a1-voice")["window"]["end"] < saved - 0.5
    assert (out / "metrics" / "gateway-end.prom").stat().st_mtime < saved - 0.5


def test_smg_runs_only_for_the_points_that_route_through_it(cyan: Cyan) -> None:
    run(cyan, "a8b", 'arm = "8b"\nlabel = "SMG"\nrouter = "smg"\n')
    assert (
        "start",
        "flatshare-smg",
    ) in cyan.systemd.calls and "flatshare-smg" in cyan.systemd.running
    run(cyan, "a1-voice", VOICE_ALONE)
    assert "flatshare-smg" not in cyan.systemd.running


def test_a_point_on_gray_measures_there_and_the_reset_points_cyan_back(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch, short_dir: Path
) -> None:
    # Another node than the host's own: the run starts its tunnel, reads its engine through that, and points the
    # gateway and the worker's speech sockets at it, until the reset points them back.
    (short_dir / "flatshare").mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_dir))
    (short_dir / "flatshare" / "gray-engine.sock").symlink_to(cyan.engine.path)
    host = replace(cyan.host, engine_url="")
    arm_file = write(cyan.arms, "a1-voice.toml", VOICE_ALONE)
    out = cyan.host.root / "runs" / "rg" / "a1-voice"
    sources = {"gray": "v1.6-41-gba09ebe"}
    run_point(arm_file, out, host, cyan.systemd, node="gray", gpu_source=sources, kv_sample_s=0)
    run_json = json.loads((out / "run.json").read_text())
    assert (run_json["status"], run_json["node"]) == ("complete", "gray")
    assert run_json["versions"]["gpu_source"] == sources
    flatshare = short_dir / "flatshare"
    assert run_json["tunnel"] == {
        "name": "gray",
        "tunnel": "flatshare-tunnel@gray.service",
        "tunnel_started": True,
        "sockets": {s: str(flatshare / f"gray-{s}.sock") for s in ("engine", "stt", "tts")},
    }
    assert cyan.systemd.calls[0] == ("start", "flatshare-tunnel@gray.service")
    generated = tomllib.loads((cyan.host.config / "gateway-e2.toml").read_text())
    assert generated["upstream"] == f"unix:{flatshare}/gray-engine.sock"
    assert run_json["cyan"]["gateway"]["config"]["upstream"] == generated["upstream"]
    drop_in = cyan.host.units / "flatshare-voice-worker.service.d" / "variant-e2-node.conf"
    assert "Environment=FLATSHARE_STT_UDS=%t/flatshare/gray-stt.sock" in drop_in.read_text()
    assert run_json["cyan"]["worker"]["restarted"]
    assert ("restart", "flatshare-voice-worker") in cyan.systemd.calls
    # The campaign's next point on Gray finds cyan as the first left it.
    cyan.systemd.calls.clear()
    again = out.with_name("a1-voice-again")
    run_point(arm_file, again, host, cyan.systemd, node="gray", gpu_source=sources, kv_sample_s=0)
    assert cyan.systemd.calls == []
    assert json.loads((again / "run.json").read_text())["tunnel"]["tunnel_started"] is False
    applied = reset(host, cyan.systemd)
    assert applied["gateway"]["restarted"] and applied["worker"]["restarted"]
    assert not drop_in.exists()
    # On the host's own node: no tunnel started, no drop-in, and the upstream of gateway.toml.
    cyan.systemd.calls.clear()
    run(cyan, "a1-voice", VOICE_ALONE)
    assert cyan.systemd.calls == [("daemon-reload",), ("restart", "flatshare-gateway")]
    assert record(cyan, "a1-voice")["node"] == "phastform" and "tunnel" not in record(
        cyan, "a1-voice"
    )
    deployed = tomllib.loads((cyan.host.config / "gateway.toml").read_text())
    generated = tomllib.loads((cyan.host.config / "gateway-e2.toml").read_text())
    assert generated["upstream"] == deployed["upstream"]


def test_a_point_on_another_node_needs_its_own_routing_and_a_matching_revision(
    cyan: Cyan,
) -> None:
    host = replace(cyan.host, engine_url="")
    arm_file = write(cyan.arms, "a1-voice.toml", VOICE_ALONE)
    with pytest.raises(E2Error, match="the run measures gray, and --gpu-source names phastform"):
        run_point(
            arm_file,
            cyan.host.root / "runs" / "x",
            host,
            cyan.systemd,
            node="gray",
            gpu_source={"phastform": None},
        )
    smg = write(cyan.arms, "a8b.toml", 'arm = "8b"\nlabel = "SMG"\nrouter = "smg"\n')
    with pytest.raises(E2Error, match="sets its own router or \\[gateway\\] upstream"):
        run_point(
            smg,
            cyan.host.root / "runs" / "y",
            host,
            cyan.systemd,
            node="gray",
            kv_sample_s=0,
        )
    assert not any(cyan.host.units.glob("*.service.d/variant-e2-node.conf"))


def test_an_agents_only_point_measures_the_agents_over_its_window(cyan: Cyan) -> None:
    cyan.scheduler.update(STOCK_SCHEDULER)
    cyan.systemd.journals["flatshare-gateway"] = lambda since, until: "\n".join(
        logged_request(since + n / 100, "background", 200.0 + n) for n in range(1, 6)
    )
    arm = AGENTS_ONLY + "\n[engine]\nflags = " + json.dumps(
        ["--scheduling-policy", "fcfs", "--max-num-batched-tokens", "2048",
         "--long-prefill-token-threshold", "0"]
    ) + "\n"  # fmt: skip
    summary = run(cyan, "agents-s4", arm)
    out = cyan.host.root / "runs" / "agents-s4"
    assert not (out / "bots").exists() and not (out / "bots.log").exists()
    assert not (out / "voice-worker.log").exists()
    assert (summary["voice"], summary["worker"]) == (None, None)
    assert 1.0 <= summary["window_s"] < 2.0
    assert summary["background"]["requests"] > 0
    assert summary["gateway"]["realtime_first_byte_ms"] == {"n": 0, "source": "log"}
    assert summary["gateway"]["background_first_byte_ms"]["n"] == 5
    run_json = record(cyan, "agents-s4")
    assert run_json["status"] == "complete" and run_json["arm"]["agents"]["window_s"] == 1.0
    window = run_json["window"]
    assert 1.0 <= window["end"] - window["start"] < 2.0
    assert render(summary).startswith("agents-s4: no calls, the agents alone for ")
    # Its compact record has no callers' files, and the report reads it as its run directory.
    records = cyan.host.root / "records"
    main(["e2", "export", str(out), "--out", str(records)])
    kept = records / "runs" / "agents-s4"
    assert sorted(p.name for p in kept.iterdir()) == [
        "arm.toml",
        "engine.json",
        "run.json",
        "summary.json",
    ]
    rows, _ = load_points([out])
    assert load_points([kept])[0] == rows


def test_reset_puts_cyan_back(cyan: Cyan) -> None:
    run_stock(cyan)
    cyan.systemd.running.add("flatshare-smg")
    cyan.systemd.calls.clear()
    applied = reset(cyan.host, cyan.systemd)
    assert applied["gateway"]["restarted"] and applied["worker"]["restarted"]
    assert ("stop", "flatshare-smg") in cyan.systemd.calls
    assert not any(cyan.host.units.glob("*.service.d/variant-*.conf"))


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("exit-early", "AIPerf exited before its profiling phase (exit status 3)"),
        ("exit-later", "AIPerf exited while the calls ran, so its load did not cover them"),
    ],
)
def test_aiperf_failing_fails_the_point_and_stops_everything(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch, mode: str, error: str
) -> None:
    monkeypatch.setenv("FAKE_AIPERF", mode)
    monkeypatch.setenv("FAKE_BOTS_SECONDS", "5")
    with pytest.raises(E2Error, match=re.escape(error)):
        run_stock(cyan)
    run_json = record(cyan, "a2-stock-s4")
    assert run_json["status"] == "failed" and error in run_json["error"]
    assert "failed: AIPerf" in (cyan.host.root / "runs" / "a2-stock-s4" / "run.log").read_text()
    bots_pid = cyan.host.root / "runs" / "a2-stock-s4" / "bots.pid"
    if bots_pid.exists():  # the calls had started: they were stopped too
        assert gone(int(bots_pid.read_text()))


def test_callers_crashing_fail_the_point_and_stop_aiperf(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_BOTS", "crash")
    with pytest.raises(E2Error, match=r"flatshare-voice bots failed \(exit status 1\)"):
        run_stock(cyan)
    out = cyan.host.root / "runs" / "a2-stock-s4"
    assert "Exporting all records" in (out / "aiperf.log").read_text()  # AIPerf got its SIGINT
    assert record(cyan, "a2-stock-s4")["status"] == "failed"


def test_a_wrong_engine_fails_before_anything_starts(cyan: Cyan) -> None:
    cyan.scheduler.update(STOCK_SCHEDULER)
    error = (
        "the engine runs max_num_batched_tokens = 2048, the point needs --max-num-batched-tokens"
        " 1024: switch it with deploy/phastform/variant.sh use frozen --scheduling-policy fcfs"
        " --max-num-batched-tokens 1024 --long-prefill-token-threshold 0"
    )
    with pytest.raises(E2Error, match=re.escape(error)):
        run(cyan, "a4", ARM.replace('"2048"', '"1024"'))
    out = cyan.host.root / "runs" / "a4"
    assert cyan.systemd.calls == [] and not (out / "aiperf.log").exists()
    run_json = record(cyan, "a4")
    assert run_json["status"] == "failed" and run_json["engine"]["server"] == "vllm"
    assert (out / "engine.json").exists()


@pytest.mark.parametrize("route", ["/server_info", "/reset_prefix_cache"])
def test_an_engine_without_the_measurement_drop_in_fails_the_point_and_says_so(
    cyan: Cyan, route: str
) -> None:
    # vLLM has these routes in its development mode alone, which the serving variant forbids.
    del cyan.engine.routes[route]
    hint = f"no {route}.*variant.sh measure on.*make-room-serve.*variant.sh use"
    with pytest.raises(E2Error, match=hint):
        run(cyan, "a1-voice", VOICE_ALONE)
    assert record(cyan, "a1-voice")["status"] == "failed"


def test_a_point_on_make_room_fails_on_vllms_own_scheduler(cyan: Cyan) -> None:
    error = (
        "the engine runs scheduler_cls = None, the point needs --scheduler-cls "
        "flatshare_make_room_scheduler.AsyncScheduler: "
        "switch it with deploy/phastform/variant.sh use make-room"
    )
    with pytest.raises(E2Error, match=re.escape(error)):
        run(cyan, "a9", 'arm = 9\nlabel = "x"\n[engine]\nvariant = "make-room"\n')
    assert cyan.systemd.calls == [] and record(cyan, "a9")["status"] == "failed"


def test_a_gateway_that_refuses_its_configuration_says_why(cyan: Cyan) -> None:
    cyan.systemd.failing.add("flatshare-gateway")
    with pytest.raises(E2Error, match="unknown field `upstream_priority`") as failed:
        run_stock(cyan)
    assert "Job for flatshare-gateway.service failed" in str(failed.value)
    assert "flatshare-bench e2 reset puts it back on gateway.toml" in str(failed.value)
    run_json = record(cyan, "a2-stock-s4")
    assert run_json["status"] == "failed" and "unknown field" in run_json["error"]
    assert not (cyan.host.root / "runs" / "a2-stock-s4" / "aiperf.log").exists()


@pytest.mark.parametrize(
    ("setting", "error"),
    [
        ({"FLATSHARE_TURN_DETECTION": "model"}, "link deploy/cyan/variants/vad-turns"),
        ({"FLATSHARE_VOICE_MODE": "serve"}, "unlink deploy/cyan/variants/serve"),
    ],
)
def test_a_point_needs_a_worker_in_bench_mode_with_fixed_endpointing(
    cyan: Cyan, setting: dict[str, str], error: str
) -> None:
    cyan.systemd.env |= setting
    with pytest.raises(E2Error, match=error):
        run(cyan, "a1-voice", VOICE_ALONE)
    assert cyan.systemd.calls == []


def test_a_complete_point_is_kept_and_an_incomplete_one_moved_aside(
    cyan: Cyan, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_BOTS", "crash")
    with pytest.raises(E2Error):
        run(cyan, "a1-voice", VOICE_ALONE)
    monkeypatch.delenv("FAKE_BOTS")
    run(cyan, "a1-voice", VOICE_ALONE)
    runs = cyan.host.root / "runs"
    [earlier] = runs.glob("a1-voice.incomplete-*")
    assert json.loads((earlier / "run.json").read_text())["status"] == "failed"
    with pytest.raises(E2Error, match="holds a complete run"):
        run(cyan, "a1-voice", VOICE_ALONE)
    (runs / "other").mkdir()
    (runs / "other" / "notes.txt").write_text("mine")
    with pytest.raises(E2Error, match="is not empty and holds no run"):
        run(cyan, "a1-voice", VOICE_ALONE, out="other")


def test_one_point_at_a_time(cyan: Cyan) -> None:
    lock = cyan.host.root / "runs" / ".flatshare-bench-e2.lock"
    with exclusive(cyan.host):
        with pytest.raises(E2Error, match="another flatshare-bench e2 run"):
            run(cyan, "a1-voice", VOICE_ALONE)
        assert lock.read_text() == f"{os.getpid()}\n"  # the holder's, kept through the refusal


def test_the_engine_command_prints_what_variant_sh_use_takes(tmp_path: Path, capsys) -> None:
    path = write(tmp_path, "a7a.toml", 'arm = "7a"\nlabel = "x"\n[engine]\nvariant = "pr54530"\n')
    assert main(["e2", "engine", str(path)]) == 0
    assert capsys.readouterr().out == "pr54530\n"
    assert main(["e2", "engine", str(write(tmp_path, "bad.toml", "arm = 2\n"))]) == 1
    assert "label is required" in capsys.readouterr().err


def test_the_record_keeps_a_failed_step_even_when_the_engine_is_down(cyan: Cyan) -> None:
    host = replace(cyan.host, engine_url="unix:/nonexistent/engine.sock")  # nothing listens there
    with pytest.raises(E2Error, match="/server_info"):
        run_point(
            write(cyan.arms, "a1.toml", VOICE_ALONE), host.root / "runs" / "a1", host, cyan.systemd
        )
    assert record(cyan, "a1")["status"] == "failed"
