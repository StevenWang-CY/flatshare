"""The portable node's credentials, launch ownership and socket lifecycle."""

import fcntl
import hashlib
import importlib.util
import os
import signal
import socket
import subprocess
import sys
import time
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
    assert config["classes"]["interactive"]["max_reply_tokens"] == 2048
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


def test_a_new_node_records_the_actual_directory_for_reconnects(tmp_path):
    link = tmp_path / "current"
    parent = tmp_path / "first"
    parent.mkdir()
    link.symlink_to(parent)
    load("init").initialize(link / "node", 18080)
    config = tomllib.loads((parent / "node/gateway.toml").read_text())
    assert config["upstream"] == f"unix:{parent.resolve()}/node/engine.sock"


def test_a_local_talk_can_raise_only_its_interactive_reply_limit(tmp_path):
    init = load("init")
    directory = tmp_path / "node"
    init.initialize(directory, 18080, interactive_reply_tokens=32000)
    classes = tomllib.loads((directory / "gateway.toml").read_text())["classes"]
    assert {name: c["max_reply_tokens"] for name, c in classes.items()} == {
        "realtime": 128,
        "interactive": 32000,
        "background": 2048,
    }
    for invalid in (0, 2**32):
        with pytest.raises(ValueError, match="reply limit"):
            init.initialize(tmp_path / "bad", 18080, interactive_reply_tokens=invalid)
        assert not (tmp_path / "bad").exists()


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


@pytest.mark.parametrize("stop", ["graceful", "frontend-crash", "guardian-crash", "launcher-crash"])
def test_engine_group_releases_worker_resources(tmp_path, stop):
    # A child holds a resource independently of the frontend, as MLX does with GPU memory.
    (tmp_path / "worker.py").write_text(
        "import fcntl, pathlib, time\n"
        "with open('resource', 'w') as resource:\n"
        "    fcntl.flock(resource, fcntl.LOCK_EX)\n"
        "    pathlib.Path('ready').touch()\n"
        "    time.sleep(30)\n"
    )
    (tmp_path / "frontend.py").write_text(
        "import os, pathlib, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGINT, lambda *_: sys.exit(37))\n"
        "pathlib.Path('frontend.pid').write_text(str(os.getpid()))\n"
        "worker = subprocess.Popen([sys.executable, 'worker.py'])\n"
        "time.sleep(30)\n"
    )
    launch = (
        "import os, sys; sys.path.insert(0, sys.argv[1]); import serve; "
        "lock = open('engine.lock', 'w'); "
        "sys.exit(serve.run_engine([sys.executable, 'frontend.py'], os.environ, lock.fileno()))"
    )
    with subprocess.Popen([sys.executable, "-c", launch, str(PORTABLE)], cwd=tmp_path) as launcher:
        try:
            deadline = time.monotonic() + 10
            while not (tmp_path / "ready").exists():
                assert launcher.poll() is None and time.monotonic() < deadline
                time.sleep(0.025)
            if stop in {"frontend-crash", "guardian-crash"}:
                frontend = int((tmp_path / "frontend.pid").read_text())
                target = frontend if stop == "frontend-crash" else os.getpgid(frontend)
                os.kill(target, signal.SIGKILL)
                assert launcher.wait(timeout=10) == 128 + signal.SIGKILL
            elif stop == "launcher-crash":
                launcher.kill()
                assert launcher.wait(timeout=10) == -signal.SIGKILL
            else:
                launcher.terminate()
                assert launcher.wait(timeout=10) == 37
            with (tmp_path / "resource").open() as resource:
                deadline = time.monotonic() + 5
                while True:
                    try:
                        fcntl.flock(resource, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        assert time.monotonic() < deadline, "worker still holds its resource"
                        time.sleep(0.025)
        finally:
            launcher.kill()


@pytest.mark.parametrize(
    ("backend", "hip", "target"),
    [("cuda", None, "cuda:0"), ("rocm", "7.2", "cuda:0"), ("xpu", None, "xpu:0")],
)
def test_native_probe_uses_the_first_visible_device(monkeypatch, backend, hip, target):
    from types import SimpleNamespace

    device = load("device")
    platform = SimpleNamespace(device_name=backend, is_out_of_tree=lambda: False)
    device.check_platform(platform, backend)
    with pytest.raises(ValueError, match="vLLM selected"):
        device.check_platform(platform, "mlx")

    class Matrix:
        def __matmul__(self, other):
            return {(0, 0): SimpleNamespace(item=lambda: 16.0)}

    def ones(shape, *, device):
        assert shape == (16, 16) and device == target
        return Matrix()

    props = SimpleNamespace(name="test GPU", total_memory=8 << 30)
    runtime = SimpleNamespace(is_available=lambda: True, get_device_properties=[props].__getitem__)
    torch = SimpleNamespace(ones=ones, version=SimpleNamespace(hip=hip), __version__="test")
    setattr(torch, target.split(":")[0], runtime)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert device.check_torch(backend) == ("test GPU", 8 << 30, 16)
    if backend == "rocm":
        with pytest.raises(ValueError, match="does not match cuda"):
            device.check_torch("cuda")
    runtime.is_available = lambda: False
    with pytest.raises(ValueError, match="no visible"):
        device.check_torch(backend)


def test_metal_uses_the_plugin_and_requires_gpu_execution(monkeypatch):
    from types import SimpleNamespace

    class MetalPlatform:
        __module__ = "vllm_metal.platform"
        device_name = "cpu"

        def is_out_of_tree(self):
            return True

    device = load("device")
    device.check_platform(MetalPlatform(), "mlx")
    cpu = SimpleNamespace(device_name="cpu", is_out_of_tree=lambda: False)
    with pytest.raises(ValueError, match="vLLM selected"):
        device.check_platform(cpu, "mlx")
    envs = SimpleNamespace(VLLM_METAL_BACKEND="mlx", VLLM_MLX_DEVICE="cpu")
    monkeypatch.setitem(sys.modules, "vllm_metal", SimpleNamespace(envs=envs))
    with pytest.raises(ValueError, match="VLLM_MLX_DEVICE=gpu"):
        device.check_mlx()


def test_interactive_credentials_are_separate_and_bounded(tmp_path):
    directory = tmp_path / "node"
    load("init").initialize(directory, 18080)
    tenants = tomllib.loads((directory / "gateway.toml").read_text())["tenants"]
    key = directory / "interactive-key"
    assert key.stat().st_mode & 0o777 == 0o600
    assert key.read_bytes() != (directory / "agents-key").read_bytes()
    assert tenants["interactive"] == {
        "keys_sha256": [hashlib.sha256(key.read_bytes().strip()).hexdigest()],
        "default_class": "background",
        "max_class": "interactive",
        "allow_class_header": True,
    }
    assert tenants["agents"]["max_class"] == "background"
