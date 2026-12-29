"""The page's own tests, which node runs."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="needs node")
@pytest.mark.parametrize("name", ["audio", "page", "prose", "state"])
def test_the_page(name: str) -> None:
    file = Path(__file__).with_name("web") / f"{name}.test.mjs"
    ran = subprocess.run([str(NODE), "--test", file], capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stdout + ran.stderr
