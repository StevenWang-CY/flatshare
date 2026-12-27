from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture
def sockets() -> Iterator[Path]:
    """A directory for Unix sockets. Their paths are limited to about 100 bytes, which pytest's own
    directories exceed."""
    with tempfile.TemporaryDirectory(prefix="fs-voice-") as directory:
        yield Path(directory)
