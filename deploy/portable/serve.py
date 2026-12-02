"""Start the portable engine on its private socket with the current interpreter's vLLM."""

import argparse
import errno
import fcntl
import os
import socket
import stat
import subprocess
import sys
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


def serve(directory: Path, model: str, flags: list[str]) -> None:
    directory = directory.resolve()
    if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError(f"{directory} must be a private directory owned by the serving user")
    os.umask(0o077)
    # Keep ownership across exec and until vLLM exits. Two supervisors cannot
    # replace each other's socket or scheduler module during a rolling restart.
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
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(modules), env.get("PYTHONPATH"))))
        env["VLLM_SERVER_DEV_MODE"] = "0"
        env.setdefault("VLLM_NO_USAGE_STATS", "1")
        os.set_inheritable(lock.fileno(), True)
        os.execve(
            sys.executable,
            [
                sys.executable,
                "-m",
                "vllm.entrypoints.cli.main",
                "serve",
                model,
                "--config",
                str(HERE / "engine.yaml"),
                *flags,
                "--uds",
                str(path),
            ],
            env,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="private directory created by init.py")
    parser.add_argument("model", help="checkpoint path or Hugging Face model ID")
    parser.add_argument(
        "vllm_flags", nargs=argparse.REMAINDER, help="remaining flags for vllm serve"
    )
    args = parser.parse_args()
    try:
        serve(args.directory, args.model, args.vllm_flags)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
