"""The files of models from Hugging Face, over whatever line there is.

The voice is 7 GB, and a line may be slow for an hour or break off. So the files come in pieces, many at
a time, since on some lines one connection gets only a small part of what there is. Where a piece breaks
off the next connection goes on, and so does the next start. A file gets its name when its bytes are the
published ones, and the folder when all of its files are there.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import ssl
import time
from collections import deque
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor, wait
from fnmatch import fnmatch
from http.client import HTTPException, HTTPResponse
from pathlib import Path
from threading import Event
from typing import Any, NamedTuple
from urllib.parse import quote
from urllib.request import Request, urlopen

URL = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
TRUST = ssl.create_default_context()
"""Python's certificates, and the Mac's, since Python may have come without any."""
if (macs := Path("/etc/ssl/cert.pem")).exists():
    TRUST.load_verify_locations(macs)
PIECE = 4 << 20
LINES = 64
"""The most pieces that come at a time."""
TURN_S = 120
"""How long a connection has. One may get next to nothing, for ever, while the others are fast."""
WAITS_S = (1, 3, 7, 15, 30, 30)
"""How long to wait before another try, after one in vain, after two, and so on."""
PATIENCE_S = 120
"""When nothing at all has come for so long, the line is dead."""
SHOWN_S = 1
"""How often it shows how far it is."""


class Piece(NamedTuple):
    """A part of a file, and where it is kept until the file is whole."""

    url: str
    begin: int
    end: int
    path: Path

    def missing(self) -> int:
        have = self.path.stat().st_size if self.path.exists() else 0
        return self.end - self.begin - have


class File(NamedTuple):
    url: str
    size: int
    sum: str
    """The SHA-256 of its bytes if the file is large, and git's sum if it is small."""
    path: Path

    def pieces(self) -> list[Piece]:
        pieces = []
        for begin in range(0, max(self.size, 1), PIECE):
            end = min(begin + PIECE, self.size)
            path = self.path.with_name(f"{self.path.name}.{begin}-{end}.piece")
            pieces.append(Piece(self.url, begin, end, path))
        return pieces


def fetch(models: Collection[tuple[str, str, Path]], *, unused: Collection[str] = ()) -> None:
    """Bring the ``models``, all at once: each repository at its revision into its folder, but for the
    ``unused`` files."""
    files = {folder: _files(repo, at, _part(folder), unused) for repo, at, folder in models}
    _bring_all([file for its in files.values() for file in its])
    for folder, its in files.items():
        _finish(folder, its)


def _part(folder: Path) -> Path:
    """What ``folder`` is called until it is complete."""
    return folder.with_name(f"{folder.name}.part")


def _files(repo: str, revision: str, folder: Path, unused: Collection[str]) -> list[File]:
    """What has to come into ``folder``."""
    return [
        File(
            f"{URL}/{repo}/resolve/{revision}/{quote(file['path'])}",
            file["size"],
            file.get("lfs", file)["oid"],
            folder / file["path"],
        )
        for file in _list(f"{URL}/api/models/{repo}/tree/{revision}?recursive=true")
        if file["type"] == "file" and not any(fnmatch(file["path"], name) for name in unused)
    ]


def _list(url: str) -> list[dict[str, Any]]:
    """What a repository holds."""
    for wait_s in (0, *WAITS_S):
        time.sleep(wait_s)
        try:
            with urlopen(url, timeout=30, context=TRUST) as answer:
                return json.load(answer)
        except (OSError, HTTPException, ValueError) as error:  # the last from a sign-in page
            why = error
    raise ConnectionError(f"{url}: {why}")


def _bring_all(files: list[File]) -> None:
    """Bring what is missing of the files, and show how far that is."""
    pieces = [piece for file in files if not file.path.exists() for piece in file.pieces()]
    if not pieces:
        return
    size = sum(file.size for file in files)
    missing = at_first = sum(piece.missing() for piece in pieces)
    came = began = time.monotonic()
    over, trouble = Event(), deque(["nothing comes"], maxlen=1)
    lines = ThreadPoolExecutor(LINES)
    try:
        coming = {lines.submit(_bring, piece, over, trouble) for piece in pieces}
        while coming:
            done, coming = wait(coming, timeout=SHOWN_S)
            for line in done:
                line.result()
            before, missing = missing, sum(piece.missing() for piece in pieces)
            now = time.monotonic()
            if missing < before:
                came = now
            elif now - came > PATIENCE_S:
                raise ConnectionError(trouble[0])
            far = _far(size - missing, size, at_first - missing, now - began)
            print(f"\r{far}\x1b[K", end="", flush=True)
        print()
    finally:
        over.set()
        lines.shutdown(wait=False, cancel_futures=True)


def _far(have: int, size: int, came: int, s: float) -> str:
    """How far it is, and how long the rest will take, when so much has come in so many seconds. In the
    first few nobody can tell."""
    far = f"{have / 1e9:.2f} of {size / 1e9:.2f} GB"
    left = size - have
    return f"{far}, {math.ceil(left / came * s / 60)} min left" if left and came and s > 10 else far


def _bring(piece: Piece, over: Event, trouble: deque[str]) -> None:
    """Bring what is missing of a piece, over as many connections as it takes until it is ``over``."""
    piece.path.parent.mkdir(parents=True, exist_ok=True)
    piece.path.touch()
    vain = 0
    while (missing := piece.missing()) > 0 and not over.is_set():
        until = time.monotonic() + TURN_S
        try:
            with (
                _ask(piece.url, piece.end - missing, piece.end) as answer,
                piece.path.open("ab") as file,
            ):
                # With read1, since an error would lose what a longer read has gathered.
                while time.monotonic() < until and (data := answer.read1(1 << 16)):
                    file.write(data)
        except (OSError, HTTPException) as error:
            trouble.append(f"{piece.url}: {error}")
        if piece.missing() < missing:
            vain = 0
        else:
            over.wait(WAITS_S[min(vain, len(WAITS_S) - 1)])
            vain += 1


def _ask(url: str, begin: int, end: int) -> HTTPResponse:
    """The bytes of ``url`` from ``begin`` to ``end``."""
    request = Request(url, headers={"Range": f"bytes={begin}-{end - 1}"})
    answer = urlopen(request, timeout=30, context=TRUST)
    if answer.length != end - begin:
        answer.close()
        raise OSError("it does not come in pieces")
    return answer


def _finish(folder: Path, files: list[File]) -> None:
    """Make the files of a model of their pieces, and then its folder of the part."""
    for file in files:
        right = file.path.exists() or _join(file)
        for piece in file.pieces():
            piece.path.unlink(missing_ok=True)
        if not right:
            raise ValueError(f"{file.path.name} came with other bytes than the published ones")
    # Those that are left are from a version that cut the files otherwise.
    for piece in list(_part(folder).rglob("*.piece")):
        piece.unlink()
    _part(folder).rename(folder)


def _join(file: File) -> bool:
    """Make a file of its pieces, unless its bytes are other ones than the published."""
    digest = hashlib.sha256() if len(file.sum) == 64 else hashlib.sha1(b"blob %d\0" % file.size)
    with (whole := file.path.with_name(f"{file.path.name}.whole")).open("wb") as joined:
        for piece in file.pieces():
            digest.update(data := piece.path.read_bytes())
            joined.write(data)
    if right := digest.hexdigest() == file.sum:
        whole.rename(file.path)
    return right
