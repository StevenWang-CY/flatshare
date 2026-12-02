"""Run vLLM and its workers in one session owned by the portable launcher."""

import os
import select
import signal
import stat
import subprocess
import sys
import threading
from contextlib import suppress


def stop_on_request(engine: subprocess.Popen) -> None:
    # fd 0 is the launcher's private socket. A byte requests a drain. EOF means
    # the launcher has died, even on SIGKILL. A second signal ends the drain.
    try:
        if os.read(0, 1):
            engine.send_signal(signal.SIGINT)
            select.select([0], [], [], 50)
    finally:
        os.killpg(0, signal.SIGKILL)


def run(command: list[str]) -> None:
    # The launcher made this process the session and group leader. vLLM inherits
    # the group and standard logs. Its children inherit neither the lock nor the socket.
    if os.getsid(0) != os.getpid() or not stat.S_ISSOCK(os.fstat(0).st_mode):
        sys.exit("start the engine with deploy/portable/serve.py")
    try:
        engine = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        monitor = threading.Thread(target=stop_on_request, args=(engine,), daemon=True)
        monitor.start()
        code = engine.wait()
        with suppress(BrokenPipeError):
            os.write(0, bytes([code if code >= 0 else 128 - code]))
            # The launcher now has the exit code and terminates the whole group.
            monitor.join()
    finally:
        # The group includes us. All workers lose the GPU even if both the API
        # and the launcher disappear during the same scheduling interval.
        os.killpg(0, signal.SIGKILL)


if __name__ == "__main__":
    run(sys.argv[1:])
