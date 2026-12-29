"""Fetching a model's files: in pieces, over a line that is as bad as it likes, and each byte once."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from socket import SO_LINGER, SOL_SOCKET, socket
from typing import Any
from unittest.mock import Mock

import pytest

from flatshare_talk import hub

REPO, AT = "someone/voice", "0123abcd"
FILES = {
    "config.json": b'{"sizes": [1, 2]}',
    "empty.txt": b"",
    "voices/a voice.bin": b"small",
    "model.safetensors": bytes(n % 251 for n in range(4500)),
    "samples/hello.wav": b"nobody needs this",
}
WHOLE = {path: data for path, data in FILES.items() if path != "samples/hello.wav"}


class Hub:
    """Hugging Face, and the line to it."""

    def __init__(self) -> None:
        self.files = dict(FILES)
        self.asked: list[tuple[str, int, int]] = []
        """Each file that was asked for, and which of its bytes."""
        self.refuses: Callable[[], bool] = lambda: False
        self.send: Callable[[socket, bytes], None] = socket.sendall
        """How the bytes of a file come. The connection ends after that."""
        self.ranges = True
        self.lists: Callable[[], bytes] = lambda: json.dumps(tree()).encode()


def tree() -> list[dict[str, Any]]:
    def published(path: str, data: bytes) -> dict[str, Any]:
        git = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        file = {"type": "file", "path": path, "size": len(data), "oid": git}
        if path.endswith(".safetensors"):
            file |= {"oid": "a pointer's", "lfs": {"oid": hashlib.sha256(data).hexdigest()}}
        return file

    folder = {"type": "directory", "path": "voices", "size": 0, "oid": "a folder's"}
    return [folder, *(published(*file) for file in FILES.items())]


@pytest.fixture
def its(monkeypatch: pytest.MonkeyPatch) -> Iterator[Hub]:
    its = Hub()

    class Answer(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if its.refuses():
                self.give(503)
            elif self.path == f"/api/models/{REPO}/tree/{AT}?recursive=true":
                self.give(200, its.lists())
            elif self.path.startswith(at := f"/{REPO}/resolve/{AT}/"):
                self.give(302, Location=f"/store/{self.path.removeprefix(at)}")
            else:
                path = self.path.removeprefix("/store/").replace("%20", " ")
                begin, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
                its.asked.append((path, begin, last + 1))
                if its.ranges:
                    self.give(206, its.files[path][begin : last + 1], its.send)
                else:
                    self.give(200, its.files[path])

        def give(
            self,
            status: int,
            data: bytes = b"",
            send: Callable[[socket, bytes], None] = socket.sendall,
            **headers: str,
        ) -> None:
            self.send_response(status)
            for name, value in {"Content-Length": str(len(data)), **headers}.items():
                self.send_header(name, value)
            self.end_headers()
            send(self.connection, data)

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=server.serve_forever, args=[0.01], daemon=True).start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(hub, "URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(hub, "PIECE", 1000)
    monkeypatch.setattr(hub, "WAITS_S", (0.01, 0.02, 0.03))
    monkeypatch.setattr(hub, "SHOWN_S", 0.01)
    asks = Mock(wraps=hub.urlopen)
    monkeypatch.setattr(hub, "urlopen", asks)
    yield its
    assert all(call.kwargs["context"] is hub.TRUST for call in asks.call_args_list)
    server.shutdown()
    server.server_close()


def fetch(folder: Path, *others: Path) -> dict[str, bytes]:
    """Fetch into the folders, and give what is in the first one then."""
    try:
        hub.fetch([(REPO, AT, path) for path in (folder, *others)], unused=["samples/*"])
    finally:  # the lines that still try, which end with their process otherwise
        for line in threading.enumerate():
            if line.name.startswith("ThreadPoolExecutor"):
                line.join()
    assert not folder.with_name(f"{folder.name}.part").exists()
    paths = [path for path in folder.rglob("*") if path.is_file()]
    return {str(path.relative_to(folder)): path.read_bytes() for path in paths}


def test_the_files_come_in_pieces(its: Hub, tmp_path: Path) -> None:
    assert fetch(tmp_path / "new/voice") == WHOLE
    assert sorted(its.asked) == [
        ("config.json", 0, 17),
        *(("model.safetensors", at, min(at + 1000, 4500)) for at in range(0, 4500, 1000)),
        ("voices/a voice.bin", 0, 5),
    ]


@pytest.mark.parametrize("resets", [False, True])
def test_a_piece_goes_on_where_the_line_broke(its: Hub, tmp_path: Path, resets: bool) -> None:
    def breaks(line: socket, data: bytes) -> None:
        line.sendall(data[:400])
        if resets and len(data) > 400:
            time.sleep(0.05)
            line.setsockopt(SOL_SOCKET, SO_LINGER, struct.pack("ii", 1, 0))

    its.send = breaks
    assert fetch(tmp_path / "voice") == WHOLE
    second = [asked for asked in its.asked if 1000 <= asked[1] < 2000]
    assert second == [("model.safetensors", at, 2000) for at in (1000, 1400, 1800)]


def test_all_the_models_come_at_a_time_and_one_line_says_how_far(
    its: Hub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pieces = threading.Barrier(2 * 7)

    def together(line: socket, data: bytes) -> None:
        pieces.wait(10)
        line.sendall(data)

    its.send = together
    monkeypatch.setattr(hub, "PATIENCE_S", 15)
    assert fetch(tmp_path / "a", tmp_path / "b") == WHOLE
    assert {folder.name for folder in tmp_path.iterdir()} == {"a", "b"}
    assert capsys.readouterr().out.count("\n") == 1
    hub.fetch([])
    assert not capsys.readouterr().out, "there is nothing to tell"


def test_the_next_start_goes_on_too(
    its: Hub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = iter([600] * 7)
    its.send = lambda line, data: line.sendall(data[: next(lines, 0)])
    monkeypatch.setattr(hub, "PATIENCE_S", 0.3)
    with pytest.raises(ConnectionError, match="nothing comes"):
        fetch(tmp_path / "voice")
    assert not (tmp_path / "voice").exists()
    came = sum(path.stat().st_size for path in tmp_path.rglob("*") if path.is_file())
    its.asked.clear()
    its.send = socket.sendall
    assert fetch(tmp_path / "voice") == WHOLE
    asked = sum(end - begin for _, begin, end in its.asked)
    assert 0 < came == sum(map(len, WHOLE.values())) - asked


def test_nothing_is_left_of_pieces_that_were_cut_otherwise(
    its: Hub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    its.send = lambda line, data: line.sendall(b"")
    with monkeypatch.context() as patched:
        patched.setattr(hub, "PIECE", 700)
        patched.setattr(hub, "PATIENCE_S", 0.3)
        with pytest.raises(ConnectionError):
            fetch(tmp_path / "voice")
    assert (tmp_path / "voice.part/model.safetensors.700-1400.piece").exists()
    its.send = socket.sendall
    assert fetch(tmp_path / "voice") == WHOLE


@pytest.mark.parametrize("path", ["model.safetensors", "config.json"])
def test_other_bytes_than_the_published_ones_are_not_kept(
    its: Hub, tmp_path: Path, path: str
) -> None:
    its.files[path] = b"?" * len(FILES[path])
    with pytest.raises(ValueError, match=f"{re.escape(path)} came with other bytes"):
        fetch(tmp_path / "voice")
    assert not (tmp_path / "voice").exists()
    its.files[path] = FILES[path]
    its.asked.clear()
    assert fetch(tmp_path / "voice") == WHOLE
    assert {path for path, *_ in its.asked} == {path}


def test_a_large_file_in_one_piece_is_not_taken(
    its: Hub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    its.ranges = False
    monkeypatch.setattr(hub, "PATIENCE_S", 0.3)
    with pytest.raises(ConnectionError, match=r"model\.safetensors: it does not come in pieces"):
        fetch(tmp_path / "voice")


def test_a_host_may_serve_two_at_a_time_and_refuse_the_others(its: Hub, tmp_path: Path) -> None:
    asks, served = count(), []

    def slowly(line: socket, data: bytes) -> None:
        served.append(line)
        time.sleep(0.05)
        line.sendall(data)
        served.remove(line)

    its.send = slowly
    its.refuses = lambda: next(asks) < 2 or len(served) >= 2
    assert fetch(tmp_path / "voice") == WHOLE


def test_a_page_to_sign_in_is_not_what_the_repository_holds(its: Hub, tmp_path: Path) -> None:
    answers = iter([b"<p>Welcome to our Wi-Fi</p>"])
    its.lists = lambda: next(answers, json.dumps(tree()).encode())
    assert fetch(tmp_path / "voice") == WHOLE


def test_it_waits_longer_after_every_try_in_vain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub, "_ask", Mock(side_effect=ConnectionRefusedError))
    over = Mock(**{"is_set.side_effect": [*[False] * 8, True]})
    hub._bring(hub.Piece("a file", 0, 9, tmp_path / "piece"), over, deque())
    waits = [call.args[0] for call in over.wait.call_args_list]
    assert waits == [1, 3, 7, 15, 30, 30, 30, 30]


def test_a_connection_that_trickles_is_left(
    its: Hub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def trickles(line: socket, data: bytes) -> None:
        if len(data) < 4500:
            return line.sendall(data)
        with contextlib.suppress(OSError):  # it is left
            for byte in data:
                line.sendall(bytes([byte]))
                time.sleep(0.05)

    monkeypatch.setattr(hub, "PIECE", 4500)
    monkeypatch.setattr(hub, "TURN_S", 0.5)
    its.send = trickles
    began = time.monotonic()
    assert fetch(tmp_path / "voice") == WHOLE
    assert time.monotonic() - began < 100, "that one alone would take 225 s"


def test_a_line_that_is_slow_is_not_dead(
    its: Hub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slowly(line: socket, data: bytes) -> None:
        time.sleep(0.1)
        line.sendall(data[:50])

    its.send = slowly
    monkeypatch.setattr(hub, "PATIENCE_S", 1.5)
    began = time.monotonic()
    assert fetch(tmp_path / "voice") == WHOLE
    assert time.monotonic() - began > 2, "but something came all the time"


def test_it_says_how_far_it_is(
    its: Hub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fetch(tmp_path / "voice")
    assert capsys.readouterr().out.endswith("\r0.00 of 0.00 GB\x1b[K\n")
    assert hub._far(3 * 10**9, 5 * 10**9, 10**9, 600) == "3.00 of 5.00 GB, 20 min left"
    assert hub._far(3 * 10**9, 5 * 10**9, 10**6, 3) == "3.00 of 5.00 GB", "not 100 min left"
    assert hub._far(3 * 10**9, 5 * 10**9, 0, 60) == "3.00 of 5.00 GB", "nothing comes"
