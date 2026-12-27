"""The control host's settings, its GPU nodes, and the configuration that a run writes for it
(flatshare_bench.e2.host and .configure)."""

from __future__ import annotations

import json
import os
import re
import stat
import tomllib
from pathlib import Path

import pytest
from hosts import EXAMPLE, write

from flatshare_bench.e2.arm import E2Error
from flatshare_bench.e2.configure import (
    CANARY_OFF,
    _merge,
    _write_private,
    node_drop_in,
    toml_text,
)
from flatshare_bench.e2.host import Host, Node, read_env, redacted


def test_every_point_switches_the_gateways_canary_off_unless_its_arm_sets_it() -> None:
    # Its completions would count in what a run reads from the engine.
    assert CANARY_OFF == {"canary": {"enabled": False}}
    base = tomllib.loads(EXAMPLE.read_text())
    arm = {"admission": {"policy": "static-cap", "background_max_in_flight": 4}}
    assert _merge(base, _merge(CANARY_OFF, arm)) == base | arm | CANARY_OFF
    own = {"canary": {"enabled": True, "interval_s": 5}}
    assert _merge(CANARY_OFF, own) == own


def test_the_gateway_configuration_merges_the_arm_and_round_trips(tmp_path: Path) -> None:
    base = tomllib.loads(EXAMPLE.read_text())
    overlay = {
        "upstream": "unix:/run/user/1007/flatshare/smg.sock",
        "upstream_priority": ["smg-header"],
        "admission": {"policy": "flow-control", "ttft_target_ms": {"realtime": 300.0}},
        "tenants": {"agents": {"max_class": "background"}},
    }
    merged = _merge(base, overlay)
    assert tomllib.loads(toml_text(merged)) == merged
    assert merged["tenants"]["agents"]["trusted"] is True  # tables merge key by key
    assert merged["tenants"]["agents"]["max_class"] == "background"
    assert merged["listen"] == base["listen"]  # [[listen]] stays an array of tables
    tricky = {
        "text": 'quote " slash \\ tab \t del \x7f ünï',
        "odd key": 1,
        "nested": {"a.b": [1.5, 2]},
    }
    assert tomllib.loads(toml_text(tricky)) == tricky
    kept = redacted(merged)
    assert kept["tenants"]["agents"]["keys_sha256"] == ["<redacted>"]
    assert "<sha256" not in json.dumps(kept)


def test_the_generated_configuration_is_private_from_its_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # It holds the keys' digests, which nobody else may read, neither before its mode is set nor through a file that
    # an interrupted write left open.
    path, staged = tmp_path / "gateway-e2.toml", tmp_path / "gateway-e2.toml.new"
    staged.write_text("stale\n")
    staged.chmod(0o644)
    monkeypatch.setattr(Path, "chmod", lambda *args, **kwargs: None)  # no mode set after the fact
    mask = os.umask(0)
    try:
        with staged.open() as reader:
            assert _write_private(path, "digests\n")
            assert reader.read() == "stale\n"
    finally:
        os.umask(mask)
    assert path.read_text() == "digests\n" and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not staged.exists()
    assert not _write_private(path, "digests\n"), "an unchanged configuration is not written"


def test_env_files_read_like_the_shell_reads_them(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "a.env",
        "# comment\nexport A=1\nB=\"two words\"\nC='x'\n\nD=a=b\n# export E=5\nnot an assignment\n",
    )
    assert read_env(path) == {"A": "1", "B": "two words", "C": "x", "D": "a=b"}


def test_a_host_file_sets_the_hosts_fields(tmp_path: Path) -> None:
    home = tmp_path / "home"
    assert Host.load(home) == Host(home=home)  # no file: the defaults
    path = home / ".config" / "flatshare" / "e2-host.toml"
    path.parent.mkdir(parents=True)
    path.write_text('profile = "a100-40gb"\naiperf_cores = "21-27"\ncaller_cores = "28-31"\n')
    host = Host.load(home)
    assert (host.profile, host.aiperf_cores, host.caller_cores) == ("a100-40gb", "21-27", "28-31")
    assert host.engine_url == Host().engine_url and host.home == home
    path.write_text('profile = "a100-40gb"\nengine_cores = "0-7"\n')
    with pytest.raises(E2Error, match="sets engine_cores; a host sets"):
        Host.load(home)
    path.write_text("aiperf_cores = 21\n")
    with pytest.raises(E2Error, match="aiperf_cores must be strings"):
        Host.load(home)


def test_a_point_reaches_its_gpu_node_by_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each node through its tunnel's sockets here; a single host, which runs the engine itself, only its own.
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1007")
    home = tmp_path / "home"
    cyan = Host.load(home)
    assert (
        cyan.node_for()
        == cyan.node_for("phastform")
        == Node("phastform", "unix:/run/user/1007/flatshare/phastform-engine.sock", own=True)
    )
    gray = cyan.node_for("gray")
    assert gray == Node("gray", "unix:/run/user/1007/flatshare/gray-engine.sock", own=False)
    assert (gray.socket("stt"), gray.tunnel) == (
        "/run/user/1007/flatshare/gray-stt.sock",
        "flatshare-tunnel@gray.service",
    )
    with pytest.raises(E2Error, match=re.escape("'gray/../x' is not a GPU node's name")):
        cyan.node_for("gray/../x")
    path = home / ".config" / "flatshare" / "e2-host.toml"
    path.parent.mkdir(parents=True)
    path.write_text(
        'engine_url = "unix:/run/user/1000/flatshare/engine.sock"\nnode = "localhost"\n'
    )
    single = Host.load(home)
    assert single.node_for("localhost") == Node("localhost", single.engine_url, own=True)
    with pytest.raises(E2Error, match="runs localhost's engine itself: it cannot measure gray"):
        single.node_for("gray")
    path.write_text('node = "a b"\n')
    with pytest.raises(E2Error, match="node 'a b' is not a GPU node's name"):
        Host.load(home)


def test_the_workers_drop_in_for_another_node_points_its_sockets_at_that_nodes_tunnel() -> None:
    gray = Node("gray", "unix:/run/user/1007/flatshare/gray-engine.sock", own=False)
    through_gateway = node_drop_in(
        gray, {"FLATSHARE_LLM_UDS": "/run/user/1007/flatshare/gateway.sock"}
    )
    assert through_gateway is not None
    lines = through_gateway.splitlines()
    assert lines[lines.index("[Unit]") :] == [
        "[Unit]",
        "Wants=flatshare-tunnel@gray.service",
        "After=flatshare-tunnel@gray.service",
        "[Service]",
        "Environment=FLATSHARE_STT_UDS=%t/flatshare/gray-stt.sock",
        "Environment=FLATSHARE_TTS_UDS=%t/flatshare/gray-tts.sock",
    ]
    # A worker that reaches its engine past the gateway reaches the other node's.
    bypass = node_drop_in(
        gray, {"FLATSHARE_LLM_UDS": "/run/user/1007/flatshare/phastform-engine.sock"}
    )
    assert bypass is not None
    assert bypass.splitlines()[-1] == "Environment=FLATSHARE_LLM_UDS=%t/flatshare/gray-engine.sock"
    assert node_drop_in(Node("phastform", "unix:x", own=True), {}) is None
