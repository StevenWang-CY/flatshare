"""Start the portable engine on its private socket with the current interpreter's vLLM."""

import argparse
import errno
import fcntl
import json
import os
import signal
import socket
import stat
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "python/flatshare_vllm/src/flatshare_vllm/build.py"


def clear_stale_socket(path: Path) -> None:
    """vLLM leaves its socket behind on exit. Only a refused socket is stale."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(mode):
        raise ValueError(f"{path} exists and is not a socket")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(1)
        result = client.connect_ex(str(path))
    if result != errno.ECONNREFUSED:
        reason = os.strerror(result) if result else "the engine is listening"
        raise ValueError(f"{path}: {reason}")
    path.unlink()


def run_engine(command: list[str], env: dict[str, str], lock_fd: int) -> int:
    """Preserve the frontend's exit code and clean up the group even if its leader dies."""
    control, peer = socket.socketpair()
    with control, peer:

        def stop(_signum, _frame):
            with suppress(BrokenPipeError):
                control.send(b"S")

        previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            with subprocess.Popen(
                [sys.executable, HERE / "engine_group.py", *command],
                stdin=peer,
                pass_fds=(lock_fd,),
                start_new_session=True,
                env=env,
            ) as group:
                peer.close()
                try:
                    status = control.recv(1)
                finally:
                    # The unreaped leader pins the group even if the guardian itself died.
                    # Darwin can return EPERM when only zombies remain in the group.
                    with suppress(ProcessLookupError, PermissionError):
                        os.killpg(group.pid, signal.SIGKILL)
                    code = group.wait()
                return status[0] if status else (code if code >= 0 else 128 - code)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def engine_flags(flags: list[str]) -> list[str]:
    """Keep the profile's scheduler switches when tuning one field on the CLI."""
    profile = HERE / "engine.yaml"
    args = ["--config", str(profile)]
    keys = [flag.partition("=")[0].replace("_", "-") for flag in flags if flag.startswith("--")]
    if any(key.startswith("--additional-config.") for key in keys):
        if "--additional-config" in keys:
            raise ValueError("use either --additional-config JSON or dotted overrides")
        import yaml

        # vLLM merges dotted arguments with one another, then replaces the
        # entire YAML mapping. Seed that merge with the same profile.
        defaults = yaml.safe_load(profile.read_text())["additional-config"]
        for key, value in defaults.items():
            args.extend([f"--additional-config.{key}", json.dumps(value)])
    return [*args, *flags]


def serve(directory: Path, model: str, flags: list[str], backend: str | None = None) -> int:
    directory = directory.resolve()
    if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError(f"{directory} must be a private directory owned by the serving user")
    os.umask(0o077)
    # The guardian shares this lock until it has stopped the old engine group.
    with (directory / "engine.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"an engine already owns {directory}") from None
        path = directory / "engine.sock"
        clear_stale_socket(path)
        modules = directory / "scheduler"
        subprocess.run([sys.executable, BUILD, "make-room", modules], check=True)
        env = os.environ.copy()
        # Date this start under the engine lock. A scheduler that writes no report must
        # never inherit the previous one's claim to support speech announcements.
        os.utime(lock.fileno())
        env.setdefault("FLATSHARE_ENGINE_EFFECTIVE", str(modules / "effective.json"))
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(modules), env.get("PYTHONPATH"))))
        env["VLLM_SERVER_DEV_MODE"] = "0"
        env.setdefault("VLLM_NO_USAGE_STATS", "1")
        preflight = [str(HERE / "device.py"), backend] if backend else []
        return run_engine(
            [
                sys.executable,
                *preflight,
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                model,
                *engine_flags(flags),
                "--uds",
                str(path),
            ],
            env,
            lock.fileno(),
        )


if __name__ == "__main__":
    from device import BACKENDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=BACKENDS, help="verify vLLM and execute a GPU operation before serving"
    )
    parser.add_argument("directory", type=Path, help="private directory created by init.py")
    parser.add_argument("model", help="checkpoint path or Hugging Face model ID")
    parser.add_argument(
        "vllm_flags", nargs=argparse.REMAINDER, help="remaining flags for vllm serve"
    )
    args = parser.parse_args()
    try:
        sys.exit(serve(args.directory, args.model, args.vllm_flags, args.backend))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
