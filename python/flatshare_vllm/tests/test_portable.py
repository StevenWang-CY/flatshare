"""The portable node's credentials, launch ownership and socket lifecycle."""

import fcntl
import hashlib
import importlib.util
import socket
import tomllib
from pathlib import Path

import pytest

PORTABLE = Path(__file__).resolve().parents[3] / "deploy/portable"


def load(name):
    spec = importlib.util.spec_from_file_location(name, PORTABLE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_init_publishes_matching_credentials_and_never_rotates_an_existing_key(tmp_path):
    directory = tmp_path / 'node "a"'
    init = load("init")
    init.initialize(directory, 18080)
    config = tomllib.loads((directory / "gateway.toml").read_text())
    assert config["upstream"] == f"unix:{directory}/engine.sock"
    key = (directory / "agents-key").read_text().strip()
    assert config["tenants"]["agents"]["keys_sha256"] == [hashlib.sha256(key.encode()).hexdigest()]
    assert config["listen"] == [
        {"tcp": "127.0.0.1:18080"},
        {"unix": str(directory / "gateway.sock"), "tenant": "voice"},
    ]
    assert directory.stat().st_mode & 0o777 == 0o700
    assert all(
        Path(config[k]).stat().st_mode & 0o777 == 0o600
        for k in ("cache_salt_secret_file", "metrics_key_file")
    )
    with pytest.raises(ValueError, match="already exists"):
        init.initialize(directory, 18080)
    assert (directory / "agents-key").read_text().strip() == key


def test_restart_reclaims_only_a_stale_socket(tmp_path, monkeypatch):
    # A relative address fits sun_path even when the runner has a long temp prefix.
    monkeypatch.chdir(tmp_path)
    path = Path("engine.sock")
    clear = load("serve").clear_stale_socket
    clear(path)
    with socket.socket(socket.AF_UNIX) as live:
        live.bind(str(path))
        live.listen()
        with pytest.raises(ValueError, match="listening"):
            clear(path)
    clear(path)
    assert not path.exists()
    path.write_text("operator data")
    with pytest.raises(ValueError, match="not a socket"):
        clear(path)
    assert path.read_text() == "operator data"


def test_another_supervisor_cannot_replace_the_running_engine(tmp_path):
    with (tmp_path / "engine.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="already owns"):
            load("serve").serve(tmp_path, "unused", [])
    assert not (tmp_path / "scheduler").exists()
