"""Whether the change still fits vLLM: the two pull requests on its main branch, and the patches on its newest release.

    python scripts/compat_upstream.py [--clone DIR] [--python TORCH_PYTHON]

The clone is bare and without file contents, which git fetches as it needs them. For each pull request it prints whether
main has it, whether it merges, or the files in conflict. With ``--python``, a Python with torch and the dependencies of
vLLM's main, it also runs the request's own tests on the merge, on a CPU. Then it builds make-room on the newest release.

Exits 1 when a request conflicts, a test fails or a release does not take the patches. Needs git 2.38.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REMOTE = "https://github.com/vllm-project/vllm"
PULL_REQUESTS = (65282, 65283)
BUILD = Path(__file__).resolve().parents[1] / "src/flatshare_vllm/build.py"


class Clone:
    def __init__(self, path: Path, remote: str) -> None:
        self.path = path
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            self.git("init", "-q", "--bare", str(path), at=path.parent)
            self.git("remote", "add", "origin", remote)
            self.git("config", "remote.origin.promisor", "true")
            self.git("config", "remote.origin.partialclonefilter", "blob:none")
        self.git("worktree", "prune")
        heads = [f"+refs/pull/{number}/head:refs/pull/{number}" for number in PULL_REQUESTS]
        self.git("fetch", "-q", "--filter=blob:none", "--tags", "origin", "+main:refs/heads/main", *heads)  # fmt: skip

    def git(self, *args: str, at: Path | None = None, ok: tuple[int, ...] = (0,)) -> str:
        command = ["git", "-C", str(at or self.path), *args]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode not in ok:
            sys.exit(f"compat_upstream.py: {' '.join(command)}: {done.stderr.strip()}")
        return done.stdout.strip()

    def checkout(self, commit: str, into: Path, *paths: str) -> Path:
        """``commit``'s files under ``paths``, fetched together."""
        self.git("worktree", "add", "-q", "--detach", "--no-checkout", str(into), commit)
        self.git("sparse-checkout", "set", "--no-cone", *paths, at=into)
        self.git("checkout", "-q", at=into)
        return into

    def newest_release(self) -> str:
        tags = self.git("tag", "--list", "v*").split()
        final = [tag for tag in tags if re.fullmatch(r"v\d+(\.\d+)+", tag)]
        return max(final, key=lambda tag: [int(part) for part in tag[1:].split(".")])


def pull_request(clone: Clone, number: int, python: str | None, scratch: Path) -> bool:
    """Prints how the pull request stands with main. False when it conflicts or one of its tests fails."""
    head = f"refs/pull/{number}"
    base = clone.git("merge-base", "main", head)
    # vLLM merges a request as one commit, whose subject ends with the request's number.
    for line in clone.git("log", "--format=%h %s", f"{base}..main").splitlines():
        if line.endswith(f"(#{number})"):
            print(f"#{number}: merged, as {line.split()[0]}")
            return True
    tree, *rest = clone.git(
        "merge-tree", "--write-tree", "--name-only", "--no-messages", "main", head, ok=(0, 1)
    ).splitlines()
    if rest:
        print(f"#{number}: conflicts with main in {', '.join(sorted(set(rest)))}")
        return False
    print(f"#{number}: merges into main")
    tests = clone.git("diff", "--name-only", "--diff-filter=AM", base, head, "--", "tests").split()
    tests = [path for path in tests if Path(path).name.startswith("test_")]
    if python is None or not tests:
        return True
    identity = ("-c", "user.name=compat", "-c", "user.email=compat@localhost")
    merge = clone.git(*identity, "commit-tree", tree, "-p", "main", "-p", head, "-m", "Merge")
    source = clone.checkout(merge, scratch / str(number), "/vllm", "/tests", "/pyproject.toml")
    done = subprocess.run(
        [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=source,
        env=os.environ | {"PYTHONPATH": str(source), "VLLM_TARGET_DEVICE": "cpu"},
        capture_output=True,
        text=True,
    )
    print(f"#{number}: {(done.stdout + done.stderr).strip().splitlines()[-1].strip('= ')}")
    return done.returncode == 0


def release(clone: Clone, scratch: Path) -> bool:
    """Builds make-room on the newest release. False when no release's patches apply to it."""
    tag = clone.newest_release()
    source = clone.checkout(tag, scratch / tag, "/vllm/__init__.py", "/vllm/v1/core/sched")
    done = subprocess.run(
        [sys.executable, str(BUILD), "make-room", str(scratch / "build"), "--source-tree"],
        env=os.environ | {"PYTHONPATH": str(source)},
        capture_output=True,
        text=True,
    )
    print(f"{tag}: {done.stderr.strip() or 'takes the patches'}")
    return done.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--clone", type=Path, default=Path.home() / ".cache/flatshare/vllm-upstream"
    )
    parser.add_argument("--python", help="a Python that can run vLLM's scheduler tests on a CPU")
    parser.add_argument("--remote", default=REMOTE, help=argparse.SUPPRESS)
    args = parser.parse_args()
    clone = Clone(args.clone, args.remote)
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        fits = [pull_request(clone, number, args.python, scratch) for number in PULL_REQUESTS]
        fits.append(release(clone, scratch))
    sys.exit(0 if all(fits) else 1)


if __name__ == "__main__":
    main()
