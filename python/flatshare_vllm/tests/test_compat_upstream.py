"""scripts/compat_upstream.py against a small repository that stands in for vLLM's."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/compat_upstream.py"
SCHED = Path("vllm/v1/core/sched")
VLLM_SRC = os.environ.get("VLLM_SRC")


def git_version() -> tuple[int, ...]:
    done = subprocess.run(["git", "version"], capture_output=True, text=True, check=True)
    return tuple(map(int, re.search(r"(\d+)\.(\d+)", done.stdout).groups()))


pytestmark = [
    pytest.mark.skipif(git_version() < (2, 38), reason="needs git merge-tree --write-tree"),
    pytest.mark.skipif(not VLLM_SRC, reason="needs VLLM_SRC, a vLLM checkout of VLLM_REF"),
]


class Upstream:
    """vLLM's scheduler on main, with pull requests that each change a file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "uploadpack.allowFilter", "true")
        self.git("config", "uploadpack.allowAnySHA1InWant", "true")
        shutil.copytree(Path(VLLM_SRC) / SCHED, path / SCHED)
        self.commit("The release", {"vllm/__init__.py": "", "a.py": "1\n", "b.py": "1\n"})
        self.git("tag", os.environ.get("VLLM_REF", "v0.32.0"))
        self.git("tag", "v0.31.9")
        self.git("tag", "v9.0.0rc1")

    def git(self, *args: str) -> None:
        identity = (
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@localhost",
            "-c",
            "commit.gpgsign=false",
        )
        subprocess.run(
            ["git", "-C", str(self.path), *identity, *args], check=True, capture_output=True
        )

    def commit(self, subject: str, files: dict[str, str]) -> None:
        for name, text in files.items():
            (self.path / name).parent.mkdir(parents=True, exist_ok=True)
            (self.path / name).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", subject)

    def pull_request(self, number: int, files: dict[str, str]) -> None:
        self.git("checkout", "-q", "--detach", "main")
        self.commit(f"Request {number}", files)
        self.git("update-ref", f"refs/pull/{number}/head", "HEAD")
        self.git("checkout", "-q", "main")


@pytest.fixture
def upstream(tmp_path: Path) -> Upstream:
    return Upstream(tmp_path / "vllm")


def check(upstream: Upstream, *args: str) -> tuple[int, list[str]]:
    command = [sys.executable, str(SCRIPT), "--clone", str(upstream.path.parent / "clone.git")]
    done = subprocess.run(
        [*command, "--remote", upstream.path.as_uri(), *args], capture_output=True, text=True
    )
    assert not done.stderr, done.stderr
    return done.returncode, done.stdout.splitlines()


def test_it_tells_a_merge_from_a_conflict_and_from_a_merged_request(upstream: Upstream) -> None:
    release = os.environ.get("VLLM_REF", "v0.32.0")
    upstream.pull_request(65282, {"a.py": "2\n"})
    upstream.pull_request(65283, {"b.py": "2\n"})
    assert check(upstream) == (
        0,
        ["#65282: merges into main", "#65283: merges into main", f"{release}: takes the patches"],
    )
    # main takes the first as one commit and changes the second's line. The clone is brought up to date.
    upstream.commit("[Core] Preemption (#65282)", {"a.py": "2\n", "b.py": "3\n"})
    code, lines = check(upstream)
    assert code == 1
    assert re.fullmatch(r"#65282: merged, as [0-9a-f]+", lines[0])
    assert lines[1:] == ["#65283: conflicts with main in b.py", f"{release}: takes the patches"]


def test_it_runs_a_requests_tests_on_the_merge(upstream: Upstream) -> None:
    upstream.pull_request(65282, {"a.py": "2\n", "tests/test_a.py": "def test_a(): pass\n"})
    upstream.pull_request(65283, {"tests/test_b.py": "def test_b(): assert False\n"})
    upstream.commit("A file pytest reads", {"pyproject.toml": "[tool.pytest.ini_options]\n"})
    code, lines = check(upstream, "--python", sys.executable)
    assert code == 1
    assert re.match(r"#65282: 1 passed", lines[1]) and re.match(r"#65283: 1 failed", lines[3])


def test_it_names_the_hunk_that_a_new_release_does_not_take(upstream: Upstream) -> None:
    upstream.pull_request(65282, {"a.py": "2\n"})
    upstream.pull_request(65283, {"b.py": "2\n"})
    scheduler = (upstream.path / SCHED / "scheduler.py").read_text()
    upstream.commit("A new release", {str(SCHED / "scheduler.py"): "import os\n" + scheduler})
    upstream.git("tag", "v0.40.0")
    code, lines = check(upstream)
    assert code == 1 and lines[2].startswith("v0.40.0: build.py: make-room: ")
    assert "63350.patch: hunk" in lines[2]
