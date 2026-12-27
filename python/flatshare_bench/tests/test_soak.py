"""``flatshare-bench soak run``: what it scrapes, how it guards the GPUs, what it refuses to start on, and whole soaks of
seconds, on a home directory whose gateway, units and GPU node are stand-ins and whose tools run as real processes."""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hosts import MODEL, REPO, FakeHost, gone, make_home
from servers import UnixService, stop

from flatshare_bench.cli import main
from flatshare_bench.e2 import tools
from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.host import Host, exclusive
from flatshare_bench.e2.rundir import fresh
from flatshare_bench.soak import command, guard, load, run, summary
from flatshare_bench.soak.guard import Check, Guard, NodeGuard, node_guard, parse_guards, parse_list
from flatshare_bench.soak.options import SoakOptions
from flatshare_bench.soak.preflight import gateway_nodes, read_worker_status
from flatshare_bench.soak.run import run_soak
from flatshare_bench.soak.scrape import (
    ENGINE_KEPT,
    GATEWAY_KEPT,
    RawScrapes,
    Scraper,
    SoakSystemd,
    kept_series,
    manager_lines,
    own_lines,
    parse_key,
    series_key,
)
from flatshare_stats import metric_samples

GATEWAY_METRICS = REPO / "crates" / "flatshare-gateway" / "metrics.txt"
NODES_METRICS = REPO / "crates" / "flatshare-gateway" / "metrics-nodes.txt"
"""Every metric the gateway exports, with one node and with several; its own tests keep the files current."""
VLLM_METRICS = REPO / "ops" / "metrics" / "vllm-0.32.0.txt"
TARGET = "alice@gpu.example.org"
"""The SSH target of the GPU node's tunnel, which nothing that a soak keeps may name."""


@pytest.fixture(autouse=True)
def _quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "POLL_S", 0.02)
    for name in ("FAKE_AIPERF", "FAKE_ARRIVALS"):
        monkeypatch.delenv(name, raising=False)


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# The scrapes


def test_the_kept_series_are_the_gateways() -> None:
    one, several = GATEWAY_METRICS.read_text(), NODES_METRICS.read_text()
    exported = {name for text in (one, several) for name, _, _ in metric_samples(text)}
    assert set(GATEWAY_KEPT) <= exported, sorted(set(GATEWAY_KEPT) - exported)
    series = kept_series(one, GATEWAY_KEPT)
    for key in (
        'sli_valid_total{class="realtime"}',
        'sli_good_total{class="background"}',
        'requests_offered_total{class="background",route="/v1/chat/completions",tenant="agents"}',
        'request_outcomes_total{class="realtime",outcome="timeout_total"}',
        'engine_state{state="serving"}',
        'usage_tokens_total{class="background",kind="prompt"}',
        'in_flight{class="realtime"}',
        'admission_refused_total{class="realtime",reason="queue_full"}',
    ):
        assert series.get(f"flatshare_gateway_{key}") == 0.0, key
    assert {parse_key(key)[0] for key in series} <= set(GATEWAY_KEPT)  # no histogram's buckets
    # With several nodes the engines' metrics name theirs, and the nodes have some of their own.
    series = kept_series(several, GATEWAY_KEPT)
    for key in (
        'node_healthy{node="gray"}',
        'engine_state{node="phastform",state="serving"}',
        'node_in_flight{class="realtime",node="gray"}',
        'placements_total{class="realtime",node="gray",reason="moved"}',
        'node_component_healthy{component="tts",node="phastform"}',
        'placements_refused_total{class="realtime",reason="no_call_slot"}',
    ):
        assert series.get(f"flatshare_gateway_{key}") == 0.0, key


def test_the_kept_series_of_vllm_leave_out_the_models_path() -> None:
    lines = [line for line in VLLM_METRICS.read_text().splitlines() if line and line[0] != "#"]
    assert {name.removesuffix("_total") for name in ENGINE_KEPT} <= {x.split()[0] for x in lines}
    model = 'model_name="/home/alice/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/859"'
    exposition = (
        f'vllm:num_preemptions_total{{engine="0",{model}}} 54.0\n'
        f'vllm:kv_cache_usage_perc{{engine="0",{model}}} 0.29991204925241866\n'
        f'vllm:prompt_tokens_by_source_total{{engine="0",{model},source="local_compute"}} 1.8e+06\n'
        f'vllm:num_preemptions_created{{engine="0",{model}}} 1.79e9\n'  # not kept
        f'vllm:iteration_tokens_total_bucket{{engine="0",le="1.0",{model}}} 7\n'
    )
    assert kept_series(exposition, ENGINE_KEPT) == {
        'vllm:num_preemptions_total{engine="0"}': 54.0,
        'vllm:kv_cache_usage_perc{engine="0"}': 0.29991204925241866,
        'vllm:prompt_tokens_by_source_total{engine="0",source="local_compute"}': 1.8e6,
    }


def test_a_series_key_gives_its_metric_and_labels_back() -> None:
    labels = {"b": 'say "hi"', "a": "C:\\dir\\", "c": "two\nlines"}
    key = series_key("m_total", labels | {"model_name": "/home/x"})
    assert key == 'm_total{a="C:\\\\dir\\\\",b="say \\"hi\\"",c="two\\nlines"}'
    assert parse_key(key) == ("m_total", labels)
    assert series_key("m", {}) == "m" and parse_key("m") == ("m", {})


def raw_scrapes(directory: Path) -> list[tuple[str, str]]:
    """Every source's header and text in scrapes/, in order."""
    files = sorted(directory.glob("*.gz"))
    text = b"".join(gzip.decompress(path.read_bytes()) for path in files).decode()
    parts = [part.partition("\n") for part in text.split("# soak-scrape ")[1:]]
    return [(header, body) for header, _, body in parts]


def test_the_raw_scrapes_keep_every_source_whole_in_a_file_an_hour(tmp_path: Path) -> None:
    raw = RawScrapes(tmp_path, start=1000.0)
    raw.write(1060.0, {"gateway": ("ok", "a_total 1\n"), "engine/gray": ("HTTP 502: down", "")})
    raw.write(4700.0, {"gateway": ("ok", "a_total 2")})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["000.gz", "001.gz"]
    assert raw_scrapes(tmp_path) == [
        ("1060.000 gateway ok", "a_total 1\n"),
        ("1060.000 engine/gray HTTP", ""),
        ("4700.000 gateway ok", "a_total 2\n"),
    ]


def test_the_journal_lines_that_are_kept_name_no_target() -> None:
    gateway, tunnel = "flatshare-gateway.service", "flatshare-tunnel@gray.service"
    entries = [
        (10.5, gateway, f"{gateway}: Main process exited, code=killed"),
        (11.0, tunnel, f"master connected to {TARGET}"),
        (12.0, "other.service", "Started other.service"),
    ]
    text = "\n".join([*(manager_entry(*entry) for entry in entries), "not json"])
    assert manager_lines(text, [TARGET, "gpu.example.org"]) == [
        {"at": 10.5, "unit": gateway, "message": f"{gateway}: Main process exited, code=killed"},
        {"at": 11.0, "unit": tunnel, "message": "master connected to <hidden>"},
    ]
    own = own_lines('panicked at src/main.rs\n{"message":"request","status":200}\n\nexit 101\n')
    assert own == ["panicked at src/main.rs", "exit 101"]


def manager_entry(at: float, unit: str, message: str) -> str:
    """A line of the user manager's journal, as journalctl writes it in JSON."""
    entry = {"__REALTIME_TIMESTAMP": str(int(at * 1e6)), "USER_UNIT": unit, "MESSAGE": message}
    return json.dumps(entry)


NODES = {
    "nodes": [
        {"name": "phastform", "verdict": "healthy", "available": True, "covering": True}
        | {"sessions": {"realtime": 2}, "in_flight": {"realtime": 1}},
        {"name": "gray", "verdict": "unhealthy", "available": False, "covering": False}
        | {"sessions": {}, "in_flight": {}, "max_calls": 2},
    ]
}


def fake_gateway() -> UnixService:
    """The gateway's socket: its counters and the engines' grow at every scrape."""
    counters = {
        'sli_valid_total{class="realtime"}': 10,
        'sli_good_total{class="realtime"}': 9,
        'requests_offered_total{tenant="agents",class="background"}': 5,
        'requests_terminal_total{class="background",outcome="completed"}': 4,
        'first_byte_seconds_bucket{class="realtime",le="+Inf"}': 1,
    }

    def metrics(n: int) -> tuple[int, str]:
        return 200, "".join(f"flatshare_gateway_{key} {k * n}\n" for key, k in counters.items())

    def engine(n: int) -> tuple[int, str]:
        label = '{engine="0",model_name="/home/alice/m"}'
        preemptions, usage = "vllm:num_preemptions_total", "vllm:kv_cache_usage_perc"
        return 200, f"{preemptions}{label} {n}\n{usage}{label} 0.5\n"

    return UnixService(
        {
            "/metrics": metrics,
            "/metrics/engine": engine,
            "/ready": lambda n: (200, "ready"),
            "/v1/models": lambda n: (200, {"data": [{"id": MODEL}]}),
            "/nodes": lambda n: (200, NODES),
        }
    )


def down(n: int) -> tuple[int, str]:
    return 503, "engine warming"


@pytest.fixture
def gateway() -> Iterator[UnixService]:
    service = fake_gateway()
    yield service
    stop(service)


def test_several_nodes_engines_are_asked_for_by_name(tmp_path: Path, gateway: UnixService) -> None:
    nodes = ["phastform", "gray"]
    scraper = Scraper(tmp_path, gateway.url, nodes, True, lambda: None, FakeSystemd({}), 0.0)
    line, events = scraper.scrape(1.0, "window")
    engines = [asked for asked in gateway.asked if asked.startswith("/metrics/engine")]
    assert engines == ["/metrics/engine?node=phastform", "/metrics/engine?node=gray"]
    kept = {
        'vllm:num_preemptions_total{engine="0"}': 2.0,
        'vllm:kv_cache_usage_perc{engine="0"}': 0.5,
    }
    assert line["engines"]["gray"] == kept
    assert line["nodes"]["gray"] == {
        "verdict": "unhealthy",
        "available": False,
        "covering": False,
        "sessions": {},
        "in_flight": {},
    }
    assert line["nodes"]["phastform"]["sessions"] == {"realtime": 2}
    assert events == [] and line["label"] == "window" and jsonl(tmp_path / "series.jsonl") == [line]
    sources = [header.split()[1] for header, _ in raw_scrapes(tmp_path / "scrapes")]
    assert sources == ["gateway", "engine/phastform", "engine/gray", "nodes", "worker"]


def test_a_scrape_that_fails_and_a_counter_that_goes_down_are_events(
    tmp_path: Path, gateway: UnixService
) -> None:
    scraper = Scraper(tmp_path, gateway.url, ["n"], False, lambda: None, FakeSystemd({}), 0.0)
    scraper.scrape(0.0)
    scraper.scrape(60.0)
    answer, gateway.routes["/metrics/engine"] = gateway.routes["/metrics/engine"], down
    line, failed = scraper.scrape(120.0)
    gateway.routes["/metrics/engine"] = answer
    gateway.hits.clear()  # every counter starts again
    _, back = scraper.scrape(180.0)
    error = "HTTP 503: engine warming"
    assert (line["engines"], line["errors"]) == ({"n": None}, {"engine/n": error})
    assert failed == [{"event": "scrape_failed", "source": "engine/n", "error": error}]
    assert {(e["event"], e["source"]) for e in back} == {
        ("scrape_answered", "engine/n"),
        ("counter_reset", "gateway"),
        ("counter_reset", "engine/n"),
    }


# The guard


def node_report(
    status: int, listed: str = "", said: str = "", journal: list[Any] | None = None
) -> subprocess.CompletedProcess[str]:
    """deploy/bin/node-report's answer: gpu-guard --list's status, lines and errors, and the journal it was asked for."""
    found: dict[str, Any] = {"gpu_guard": {"status": status, "stdout": listed, "stderr": said}}
    text = json.dumps(found | ({"journal": journal} if journal is not None else {}))
    return subprocess.CompletedProcess([], status, text, "")


OURS = "ours\t2211\talice\t13990\tpython3\n"
OTHERS = "other\t9001\tbob\t5120\ttrain.py\n"
UNREACHED = subprocess.CompletedProcess([], 255, "", f"ssh: connect to {TARGET}: refused")


def test_a_check_says_whose_processes_hold_the_gpu() -> None:
    unmeasured = "other\t9002\talice\t[N/A]\tnotebook\n"
    assert parse_list(OURS + OTHERS + unmeasured + "garbage\n", "alice") == (
        {"whose": "ours", "pid": 2211, "owner": "self", "memory_mib": 13990, "name": "python3"},
        {"whose": "other", "pid": 9001, "owner": "another", "memory_mib": 5120, "name": "train.py"},
        {"whose": "other", "pid": 9002, "owner": "self", "memory_mib": "[N/A]", "name": "notebook"},
    )

    def checked(answer: Callable[..., subprocess.CompletedProcess[str]]) -> Check:
        found = NodeGuard("gray", "ssh", ["ssh", TARGET], (TARGET,), answer, "alice").check(1.0)
        assert found is not None and TARGET not in json.dumps(found.record())
        return found

    clear = checked(lambda *_, **__: node_report(0, OURS))
    assert (clear.verdict, len(clear.processes), clear.journal) == ("clear", 1, ())
    taken = checked(lambda *_, **__: node_report(1, OURS + OTHERS + unmeasured))
    named = "pid 9001 (another's train.py, 5120 MiB), pid 9002 (self's notebook, [N/A] MiB)"
    assert (taken.verdict, taken.others()) == ("taken", named)
    assert "bob" not in json.dumps(taken.record())
    unreached = checked(lambda *_, **__: UNREACHED)
    said = "exit status 255: ssh: connect to gray's target: refused"
    assert (unreached.verdict, unreached.error) == ("blind", said)
    said = "gpu-guard: nvidia-smi could not list the GPU's processes"
    unread = checked(lambda *_, **__: node_report(2, "", said))
    assert (unread.verdict, unread.error) == ("blind", f"exit status 2: {said}")

    def hangs(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 30)

    assert checked(hangs).verdict == "blind"
    assert NodeGuard("gray", "off", None).check() is None


def test_a_check_reads_the_nodes_journal_from_where_the_last_one_ended() -> None:
    asked: list[str] = []
    engine = "flatshare-engine.service"
    failed = {"at": 1010.5, "unit": engine, "message": f"{engine}: Main process exited"}
    lost = {"own_lines": [f"connection to {TARGET} lost"]}
    started = {"at": 1011.0, "unit": engine, "message": f"Started {engine}"}

    def answer(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        asked.append(command[-1])
        lines = [failed | lost, started, "not a line"]
        return node_report(0, journal=lines if command[-1].startswith("since=") else None)

    node = NodeGuard("gray", "ssh", ["ssh", TARGET], (TARGET,), answer, "alice")
    node.check(1000.0)
    node.since = 1000.0
    check = node.check(1060.0)
    assert check is not None
    assert check.journal == (failed | {"own_lines": ["connection to gray's target lost"]}, started)
    again = node.check(1120.0)
    # It reads a little of what the last check read, as the hosts' clocks may differ, and keeps no line twice.
    assert again is not None and again.journal == ()
    assert asked == [TARGET, "since=1000.000", f"since={1060 - guard.OVERLAP_S:.3f}"]


def test_the_guard_pauses_while_a_gpu_is_taken_and_until_it_has_stayed_clear(
    tmp_path: Path,
) -> None:
    nodes = {name: NodeGuard(name, "ssh", ["ssh"]) for name in ("phastform", "gray")}
    guard = Guard(nodes, tmp_path, clear_s=120.0, blind_after=3)
    other = {"whose": "other", "pid": 7, "owner": "another", "memory_mib": 900, "name": "train.py"}

    def after(node: str, verdict: str, at: float) -> tuple[list[str], bool]:
        """The events that a check makes, and whether the load is paused after it."""
        events = guard.observe([Check(node, verdict, at, (other,) if verdict == "taken" else ())])
        return [e["event"] for e in events], guard.paused

    assert after("phastform", "clear", 0) == ([], False)
    assert after("gray", "taken", 60) == (["guard_taken"], True)
    assert guard.why() == "gray: its GPU is in use by pid 7 (another's train.py, 900 MiB)"
    assert after("gray", "taken", 120) == ([], True)
    assert after("gray", "clear", 180) == ([], True)
    assert after("gray", "blind", 240) == (["guard_failed"], True)  # the 120 s start again
    assert after("gray", "clear", 300) == ([], True)
    assert after("gray", "clear", 360) == ([], True)
    assert after("gray", "clear", 420) == (["guard_clear"], False)
    # Three checks in a row that cannot tell pause the load too.
    assert after("phastform", "blind", 480) == (["guard_failed"], False)
    assert after("phastform", "blind", 540) == ([], False)
    assert after("phastform", "blind", 600) == (["guard_blind"], True)
    assert "could not be read 3 times in a row" in guard.why()


def test_a_nodes_guard_goes_to_its_tunnels_target_with_the_guards_key(tmp_path: Path) -> None:
    host = Host(home=tmp_path)
    with pytest.raises(E2Error, match="names none"):
        node_guard("gray", "ssh", host)
    host.config.mkdir(parents=True)
    (host.config / "tunnel-gray.env").write_text(f"FLATSHARE_TUNNEL_TARGET={TARGET}\n")
    with pytest.raises(E2Error, match=re.escape("deploy/authorize-guard.sh cyan gray")):
        node_guard("gray", "ssh", host)
    key = tmp_path / guard.GUARD_KEY
    key.parent.mkdir()
    key.write_text("key\n")
    found = node_guard("gray", "ssh", host)
    assert found.command is not None and found.command[:3] == ["ssh", "-i", str(key)]
    assert found.command[-1] == TARGET and "BatchMode=yes" in found.command
    assert found.hidden == (TARGET, "gpu.example.org")
    assert found.record() == {"node": "gray", "method": "ssh"}
    assert node_guard("gray", "ssh:bob@other", host).command[-1] == "bob@other"  # type: ignore[index]
    local = [str(host.root / "src" / "deploy" / "bin" / "node-report")]
    assert node_guard("localhost", "local", host).command == ["python3", *local]
    assert node_guard("gray", "off", host).command is None
    methods = {"gray": "off", "phastform": "ssh:a@b"}
    assert parse_guards(["gray=off", "phastform=ssh:a@b"]) == methods
    for wrong in (["gray"], ["gray=maybe"], ["gray=off", "gray=ssh"]):
        with pytest.raises(E2Error):
            parse_guards(wrong)


# The settings


@pytest.mark.parametrize(
    ("wrong", "says"),
    [
        ({"hours": 0.0}, "hours must be above 0"),
        ({"hours": 1000.0}, "at most two weeks"),
        ({"turns": 0}, "a call needs a measured turn"),
        ({"barge_in": 1.5}, "barge_in is a share"),
        ({"scrape_s": 0.5}, "scrape_s and guard_s are 1 s or more"),
    ],
)
def test_a_soak_refuses_settings_it_cannot_run(wrong: dict[str, Any], says: str) -> None:
    with pytest.raises(E2Error, match=says):
        SoakOptions(**({"hours": 1.0} | wrong))


def test_the_usual_rate_of_calls_finds_the_worker_full_now_and_then() -> None:
    # Calls of 26 turns lasted 336 to 476 s in the evaluation, so a soak's of 11 offer the worker's two places 0.79 to
    # 1.12 calls at once, and by Erlang's B formula one call in 6.7 to one in 4.4 finds both taken.
    def refused(places: int, offered: float) -> float:
        blocked = 1.0
        for n in range(1, places + 1):
            blocked = offered * blocked / (n + offered * blocked)
        return blocked

    options = SoakOptions(hours=24)
    turns = options.warmup_turns + options.turns
    offered = [options.calls_per_hour * turns * (seconds / 26) / 3600 for seconds in (336, 476)]
    assert [round(calls, 2) for calls in offered] == [0.79, 1.12]
    assert [round(1 / refused(2, calls), 1) for calls in offered] == [6.7, 4.4]


def test_the_nodes_are_those_behind_the_gateway() -> None:
    run = "unix:/run/user/1/flatshare"
    assert gateway_nodes({"upstream": f"{run}/phastform-engine.sock"}) == (["phastform"], False)
    assert gateway_nodes({"upstream": f"{run}/engine.sock"}) == (["localhost"], False)
    several = {"nodes": [{"name": "phastform"}, {"name": "gray"}]}
    assert gateway_nodes(several) == (["phastform", "gray"], True)


def test_the_worker_status_is_read_with_its_age(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    assert read_worker_status(path) is None
    described = {"mode": "serve", "active_calls": 2, "endpointing_max_delay_s": 1.5}
    path.write_text(json.dumps({"updated": 100.0} | described))
    status = read_worker_status(path, now=101.25)
    assert status is not None and status == status | described | {"age_s": 1.2, "reason": None}


# Whole soaks


class FakeSystemd(SoakSystemd):
    """The user manager: the worker's environment, the units' states, and its journal lines (``lines``)."""

    def __init__(self, env: dict[str, str]) -> None:
        self.env = env
        self.lines: list[tuple[float, str, str]] = []

    def __call__(self, *args: str) -> str:
        raise AssertionError(f"a soak changes no unit: systemctl {' '.join(args)}")

    def environment(self, unit: str) -> dict[str, str]:
        return dict(self.env)

    def units(self) -> dict[str, dict[str, str]]:
        state = {"ActiveState": "active", "SubState": "running", "NRestarts": "0"}
        units = ("flatshare-gateway.service", "flatshare-voice-worker.service")
        return {unit: state | {"MainPID": str(pid)} for pid, unit in enumerate(units, 100)}

    def manager_journal(self, units: Any, since: float, until: float) -> str:
        return "\n".join(manager_entry(*line) for line in self.lines if since <= line[0] < until)

    def unit_tail(self, unit: str, since: float, until: float, lines: int = 20) -> str:
        return 'it broke\n{"message":"request","status":200}\n'


@dataclass
class Service:
    """The service that a soak loads, all of it stand-ins."""

    host: FakeHost
    systemd: FakeSystemd
    gateway: UnixService
    status: Path
    checks: list[str] = field(default_factory=lambda: ["clear"])
    """What each check of the GPU finds, the last one again once they run out."""
    node_lines: list[dict[str, Any]] = field(default_factory=list)
    """The GPU node's journal."""

    @property
    def out(self) -> Path:
        return self.host.root / "runs" / "s"

    def check(self, command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        """node-report on the GPU node, over SSH."""
        verdict = self.checks.pop(0) if len(self.checks) > 1 else self.checks[0]
        if verdict == "blind":
            return UNREACHED
        since = float(command[-1].removeprefix("since="))
        journal = [line for line in self.node_lines if line["at"] >= since]
        if verdict == "taken":
            return node_report(1, OURS + OTHERS, journal=journal)
        return node_report(0, OURS, journal=journal)

    def soak(self, **options: Any) -> dict[str, Any]:
        """A soak of three seconds, but for ``options``."""
        settings = {
            "hours": 3 / 3600,
            "scrape_s": 1.0,
            "guard_s": 1.0,
            "agents_sessions": 4,
            "agents_warmup_s": 0.1,
            "drain_s": 5.0,
            "slo_reference_ms": 1784.0,
            "guards": {"phastform": "ssh"},
        } | options
        return run_soak(SoakOptions(**settings), self.out, self.host, self.systemd, self.check)

    def record(self) -> dict[str, Any]:
        return json.loads((self.out / "soak.json").read_text())

    def events(self) -> list[dict[str, Any]]:
        return jsonl(self.out / "events.jsonl")


@pytest.fixture
def service(tmp_path: Path, gateway: UnixService) -> Service:
    if not hasattr(os, "waitid"):
        pytest.skip(tools.NEEDS_WAITID)
    home = make_home(tmp_path / "home", "weka-x32")
    (home / ".config" / "flatshare" / "tunnel-phastform.env").write_text(
        f"FLATSHARE_TUNNEL_TARGET={TARGET}\n"
    )
    (home / guard.GUARD_KEY).parent.mkdir()
    (home / guard.GUARD_KEY).write_text("key\n")
    callers = home / "flatshare" / "data" / "callers"
    callers.mkdir()
    (callers / "manifest.json").write_text("{}")
    status = tmp_path / "voice-worker.json"
    running = {"updated": time.time() + 86400, "mode": "serve", "max_calls": 2, "active_calls": 1}
    status.write_text(json.dumps(running | {"admitting": True, "refused": 0}))
    profile = tmp_path / "serving.json"
    profile.write_text(json.dumps({"engine": {"model": {"model": MODEL}}}))
    env = {
        "FLATSHARE_VOICE_MODE": "serve",
        "FLATSHARE_SERVING_PROFILE": str(profile),
        "FLATSHARE_VOICE_STATUS": str(status),
    }
    host = FakeHost(home=home, gateway_url="http://127.0.0.1:9", gateway_socket=gateway.url)
    return Service(host, FakeSystemd(env), gateway, status)


def test_a_soak_loads_scrapes_and_guards_the_service_and_writes_its_summary(
    service: Service,
) -> None:
    gateway, engine = "flatshare-gateway.service", "flatshare-engine.service"
    service.systemd.lines.append((time.time() + 1.0, gateway, f"Started {gateway}"))
    failed = f"{engine}: Failed with result 'oom-kill'."
    service.node_lines.append({"at": time.time() + 1.5, "unit": engine, "message": failed})
    summary = service.soak()
    out, record = service.out, service.record()
    assert (record["status"], record["ended_by"]) == ("complete", "hours")
    assert (summary["status"], summary["ended_by"]) == ("complete", "hours")
    assert record["serving"]["nodes"] == ["phastform"] and record["serving"]["model"] == MODEL
    assert record["serving"]["guards"] == [{"node": "phastform", "method": "ssh"}]
    assert record["serving"]["worker"]["FLATSHARE_VOICE_MODE"] == "serve"
    assert TARGET not in (out / "soak.json").read_text()
    # A run of each tool: the callers' ended by itself after the window, and AIPerf was stopped.
    [calls], [agents] = record["calls_runs"], record["agents_runs"]
    assert (calls["exit_status"], calls["how"], calls["first_call"]) == (0, "planned", 0)
    assert (agents["exit_status"], agents["how"], agents["seed"]) == (0, "stopped", 11)
    assert agents["profiling"] <= record["window"]["start"]
    given = json.loads((out / "calls" / "run-000" / "args.json").read_text())
    options = dict(zip(given[::2], given[1::2], strict=True))
    expected = {"--calls-per-hour": "20", "--turns": "10", "--warmup-turns": "1", "--run": "0"}
    assert options == options | expected | {"--worker-status": str(service.status)}
    env = json.loads((out / "agents" / "run-000" / "aiperf" / "env.json").read_text())
    assert env["FLATSHARE_BENCH_SESSIONS"] == "4" and env["FLATSHARE_BENCH_MODEL"] == MODEL
    assert not Path(env["TMPDIR"]).exists()
    # Every scrape, and nothing asked of the gateway but what it reads.
    series = jsonl(out / "series.jsonl")
    labels = [line.get("label") for line in series]
    assert labels[:2] == ["before", "window"] and labels[-1] == "after" and len(series) >= 5
    assert all(line["gateway"] and line["engines"]["phastform"] for line in series)
    assert set(service.gateway.hits) == {"/metrics", "/metrics/engine", "/ready", "/v1/models"}
    times = {header.split()[0] for header, _ in raw_scrapes(out / "scrapes")}
    assert len(times) == len(series)
    # The journals of the control host and of the GPU node, each line once although the checks overlap.
    units = [(line["unit"], line["message"]) for line in jsonl(out / "units.jsonl")]
    assert sorted(units) == [(gateway, f"Started {gateway}"), (f"phastform:{engine}", failed)]
    assert summary["overall"]["restarts"]["units"][f"phastform:{engine}"] == {"failed": 1}
    checks = jsonl(out / "guard.jsonl")
    assert {check["verdict"] for check in checks} == {"clear"} and len(checks) >= 3
    kinds = [event["event"] for event in service.events()]
    assert kinds[:3] == ["agents_started", "window_started", "calls_started"]
    assert "window_ended" in kinds
    # The summary is of what the callers and the gateway said.
    attempts = jsonl(out / "calls" / "run-000" / "attempts.jsonl")
    overall = summary["overall"]
    assert overall["calls"]["attempted"] == len(attempts) >= 4
    refused = sum(attempt["outcome"] == "refused" for attempt in attempts)
    assert overall["calls"]["refused_by"] == {"capacity": refused}
    assert overall["turns"]["measured"] == 10 * overall["calls"]["ended"]["completed"]
    assert overall["gateway"]["realtime_sli"]["good_share"] == 0.9
    assert json.loads((out / "summary.json").read_text()) == summary
    assert "ended by hours" in (out / "summary.md").read_text()
    assert gone(int((out / "calls" / "run-000" / "arrivals.pid").read_text()))


class _LateClock:
    """The time module, with a wall clock that is always 0.6 ms into its millisecond, so that a time rounded to the
    millisecond, as series.jsonl keeps it, is later than the time it was."""

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    @staticmethod
    def time() -> float:
        return math.floor(time.time() * 1000) / 1000 + 0.0006


def test_the_window_starts_at_its_scrape_whatever_the_clocks_fraction(
    service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Else what the counters counted before it, as the agents started, would be in the first hour.
    monkeypatch.setattr(run, "time", _LateClock())
    [hour] = service.soak()["hours"]
    before, window, *_, last = jsonl(service.out / "series.jsonl")
    assert (before["label"], window["label"]) == ("before", "window")
    valid = 'flatshare_gateway_sli_valid_total{class="realtime"}'
    grown = last["gateway"][valid] - window["gateway"][valid]
    assert hour["gateway"]["realtime_sli"]["valid"] == grown
    assert service.record()["window"]["start"] == window["at"]


def test_each_hours_summary_is_written_as_the_hour_ends(
    service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in (run, summary):
        monkeypatch.setattr(module, "HOUR_S", 1.0)
    found = service.soak(hours=3.5 / 3600)
    log = (service.out / "soak.log").read_text()
    assert "hour 0: calls " in log and "hour 1: calls " in log
    hours, overall = found["hours"], found["overall"]
    assert [hour["hour"] for hour in hours] == [0, 1, 2, 3]
    assert sum(h["calls"]["attempted"] for h in hours) == overall["calls"]["attempted"]
    assert sum(h["turns"]["measured"] for h in hours) == overall["turns"]["measured"]


def test_sigint_ends_a_soak_with_its_summary_written(service: Service) -> None:
    def interrupt() -> None:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if (service.out / "soak.json").exists() and "window" in service.record():
                time.sleep(2.0)
                os.kill(os.getpid(), signal.SIGINT)
                return
            time.sleep(0.05)

    started, handler = time.monotonic(), signal.getsignal(signal.SIGINT)
    threading.Thread(target=interrupt, daemon=True).start()
    found = service.soak(hours=1.0)
    assert time.monotonic() - started < 30
    record = service.record()
    assert (record["status"], record["ended_by"]) == ("complete", "SIGINT")
    [calls] = record["calls_runs"]
    assert (calls["how"], calls["exit_status"]) == ("stopped", 0)
    assert found["window"]["hours"] < 0.01 and len(found["hours"]) == 1
    assert found["overall"]["calls"]["attempted"] >= 1
    assert json.loads((service.out / "summary.json").read_text()) == found
    assert jsonl(service.out / "series.jsonl")[-1]["label"] == "after"
    assert signal.getsignal(signal.SIGINT) is handler


def test_the_load_pauses_while_another_holds_the_gpu(
    service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(load, "LEFT_S", 0.5)  # a window of seconds has time left for new runs
    service.checks[:] = ["clear", "clear", "taken", "taken", "clear"]
    found = service.soak(hours=9 / 3600, guard_clear_s=1.0)
    record = service.record()
    [pause] = record["pauses"]
    assert record["status"] == "complete" and pause["end"] > pause["start"]
    assert "pid 9001 (another's train.py, 5120 MiB)" in pause["why"]
    kinds = [event["event"] for event in service.events()]
    order = [kinds.index(k) for k in ("guard_taken", "load_paused", "guard_clear", "load_resumed")]
    assert order == sorted(order)
    first, second = record["calls_runs"]
    assert first["how"] == "stopped" and len(record["agents_runs"]) == 2
    made = jsonl(service.out / "calls" / "run-000" / "attempts.jsonl")
    assert (first["first_call"], second["first_call"]) == (0, max(a["call"] for a in made) + 1)
    guarded = found["overall"]["guard"]
    assert (guarded["pauses"], guarded["checks"]["taken"]) == (1, 2) and guarded["paused_s"] > 0


def test_a_tool_that_fails_is_started_again(
    service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(load, "BACKOFF_S", (0.2,))
    monkeypatch.setattr(load, "LEFT_S", 0.5)
    monkeypatch.setenv("FAKE_ARRIVALS", "crash")  # the callers' first run does not start
    found = service.soak(hours=4 / 3600)
    failed, again = service.record()["calls_runs"][:2]
    assert (failed["exit_status"], failed["how"]) == (1, "ended")
    assert "could not start" in failed["log_tail"]
    assert (again["exit_status"], again["run"]) == (0, 1)
    ended = next(e for e in service.events() if e["event"] == "calls_ended")
    assert ended == ended | {"run": 0, "exit_status": 1, "restart_in_s": 0.2}
    assert found["overall"]["restarts"]["calls_runs_ended"] == 1


def test_a_soak_can_be_voice_alone_and_unguarded(service: Service) -> None:
    service.soak(agents_sessions=0, guards={"phastform": "off"})
    record = service.record()
    assert record["status"] == "complete" and record["agents_runs"] == []
    assert record["serving"]["guards"] == [{"node": "phastform", "method": "off"}]
    assert not (service.out / "guard.jsonl").exists()
    assert "no guard on phastform" in (service.out / "soak.log").read_text()


# What it refuses


def left_drop_in(service: Service) -> None:
    drop_in = service.host.units / "flatshare-gateway.service.d" / "variant-e2-gateway.conf"
    drop_in.parent.mkdir(parents=True)
    drop_in.write_text("")


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda s: s.systemd.env.update(FLATSHARE_VOICE_MODE="bench"), "runs bench mode"),
        (
            lambda s: s.status.write_text(json.dumps({"updated": time.time() - 60})),
            "its last is 60",
        ),
        (lambda s: s.gateway.routes.update({"/ready": down}), "/ready answered 503"),
        (lambda s: s.systemd.env.update(FLATSHARE_SERVING_PROFILE="/none"), "serving profile"),
        (lambda s: s.checks.__setitem__(0, "taken"), "in use by pid 9001"),
        (lambda s: s.checks.__setitem__(0, "blind"), "deploy/authorize-guard.sh cyan phastform"),
        (left_drop_in, "flatshare-bench e2 reset removes them"),
    ],
)
def test_a_soak_refuses_a_host_that_does_not_serve_as_deployed(
    service: Service, change: Callable[[Service], Any], says: str
) -> None:
    change(service)
    with pytest.raises(E2Error, match=re.escape(says)):
        service.soak()
    record = service.record()
    assert record["status"] == "failed" and says in record["error"]
    assert record["calls_runs"] == record["agents_runs"] == []


def test_a_soak_does_not_start_beside_a_run_of_the_evaluation(service: Service) -> None:
    with exclusive(service.host), pytest.raises(E2Error, match="holds"):
        service.soak()
    assert not service.out.exists()


def test_a_complete_soak_is_never_written_over(tmp_path: Path) -> None:
    out = tmp_path / "s"
    out.mkdir()
    (out / "soak.json").write_text(json.dumps({"status": "complete"}))
    with pytest.raises(E2Error, match="holds a complete soak"):
        fresh(out, "soak.json", "soak")
    (out / "soak.json").write_text(json.dumps({"status": "failed"}))
    fresh(out, "soak.json", "soak")
    assert not any(out.iterdir())
    [aside] = [path for path in tmp_path.iterdir() if path != out]
    assert aside.name.startswith("s.incomplete-") and (aside / "soak.json").exists()
    (out / "x").write_text("")
    with pytest.raises(E2Error, match="holds no soak"):
        fresh(out, "soak.json", "soak")


# The command


class _GoneTerminal:
    """A terminal whose SSH session has closed: every write fails."""

    def write(self, _text: str) -> int:
        raise OSError(5, "Input/output error")

    flush = write


def test_a_finished_soak_exits_0_when_its_terminal_has_gone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ran: list[Any] = []
    monkeypatch.setattr(command, "run_soak", lambda *a: ran.append(a) or {"overall": {"calls": 1}})
    monkeypatch.setattr(command, "render_hour", lambda period: "calls 10, replies 90")
    monkeypatch.setattr(sys, "stdout", _GoneTerminal())
    hangup = signal.getsignal(signal.SIGHUP)
    try:
        assert main(["soak", "run", "--hours", "1", "--turns", "3", "--out", str(tmp_path)]) == 0
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN  # a closed session's hangup
    finally:
        signal.signal(signal.SIGHUP, hangup)
    [(options, out)] = ran
    assert options == SoakOptions(hours=1.0, turns=3) and out == tmp_path
