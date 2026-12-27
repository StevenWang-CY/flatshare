"""Build Flatshare's scheduler from the vLLM that is installed.

    python build.py VARIANT OUT_DIR [--source-tree [--release R]]

It copies vLLM's scheduler, applies the variant's patches and writes ``OUT_DIR/flatshare_<variant>_scheduler.py``. For
``make-room`` it also copies the modules of ``serve``, which add the agents' queue, late planning and the copy. vLLM
itself is never modified. An engine with ``OUT_DIR`` on its ``PYTHONPATH`` picks its scheduler with ``--scheduler-cls``:

- ``flatshare_make_room_serve.AsyncScheduler``: everything, each part off until ``--additional-config`` sets it.
- ``flatshare_make_room_scheduler.AsyncScheduler``: the patches alone.

``.Scheduler`` of either is for engines that run one step at a time, such as vLLM-Metal.

The patches are one directory for each variant, beside this file:

- ``make-room``: ``63350.patch`` and ``63351.patch`` are vLLM #65282 and #65283 as of 9 November 2026, under the numbers
  they were first opened with, and ``variant.patch`` adds what only Flatshare has. ``make-room/v0.33.0`` and
  ``make-room/v0.36.0`` hold the same for those releases. ``scripts/make-room-patches.sh`` writes them from a vLLM clone,
  and each one's header names its commits.
- ``pr54530``: vLLM #54530, a baseline of the evaluation.

A hunk applies only at its stated line and on the exact text it was written for. An installed version without patches,
or a source that differs from its release, fails the build with the hunk's name. A source checkout has no version to
check, so ``--source-tree`` finds the release whose patches apply, or takes ``--release``.

The generated module also holds vLLM's ``AsyncScheduler``, so that it extends the patched ``Scheduler``. It is vLLM's
code with the change: Apache-2.0, Copyright contributors to the vLLM project.

This file needs only the standard library, and finds vLLM without importing it: every engine start runs it first.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path

VLLM_VERSION = "0.32.0"
"""The release the serving profile runs, whose patches are in each variant's directory."""
SCHEDULER = "vllm/v1/core/sched/scheduler.py"
HERE = Path(__file__).resolve().parent
SERVE = HERE / "serve"

# Each variant's patches, in the order they apply, and what its module says it is.
VARIANTS: dict[str, tuple[tuple[str, ...], str]] = {
    "make-room": (
        ("63350.patch", "63351.patch", "variant.patch"),
        "Flatshare's make-room (#65282, #65283)",
    ),
    "pr54530": (("pr54530.patch",), "vLLM PR #54530 ported to v0.32.0"),
}
RELEASES: dict[str, tuple[str, ...]] = {
    "make-room": (VLLM_VERSION, "0.33.0", "0.36.0"),
    "pr54530": (VLLM_VERSION,),
}
"""The vLLM releases each variant's patches are written against."""


def patch_paths(variant: str, release: str) -> list[Path]:
    """``variant``'s patches for vLLM ``release``, in the order they apply: in its directory for VLLM_VERSION, in a
    subdirectory named for any other release (``make-room/v0.33.0``)."""
    where = HERE / variant if release == VLLM_VERSION else HERE / variant / f"v{release}"
    return [where / name for name in VARIANTS[variant][0]]


# The stock AsyncScheduler, appended after the patched Scheduler, extends it instead of importing the stock one, and
# keeps the scheduler's logger, which its own would rebind to the module's name, outside vLLM's logging config. vLLM
# 0.36.0's has no logger of its own.
ASYNC_IMPORT = "from vllm.v1.core.sched.scheduler import Scheduler\n"
ASYNC_LOGGER = "logger = init_logger(__name__)\n"

HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(Exception):
    pass


def apply_patch(source: str, patch: str, name: str) -> str:
    """``source``, the stock scheduler.py, with ``patch`` applied: a unified diff of that file alone (text before its
    ``diff --git`` line is the patch's description). Each hunk applies at its stated line, its context and removed
    lines as they are there, or PatchError names it."""
    lines = source.splitlines(keepends=True)
    patch_lines = patch.splitlines(keepends=True)
    starts = [i for i, line in enumerate(patch_lines) if line.startswith("diff --git ")]
    if len(starts) != 1 or patch_lines[starts[0]] != f"diff --git a/{SCHEDULER} b/{SCHEDULER}\n":
        raise PatchError(f"{name}: expected one diff, of {SCHEDULER}")
    i = starts[0] + 1
    while i < len(patch_lines) and not patch_lines[i].startswith("@@"):
        if patch_lines[i].startswith(("--- ", "+++ ")) and patch_lines[i][4:].rstrip("\n") not in (
            f"a/{SCHEDULER}",
            f"b/{SCHEDULER}",
        ):
            raise PatchError(f"{name}: expected one diff, of {SCHEDULER}")
        i += 1
    out: list[str] = []
    pos = 0  # the next source line not yet copied, 0-based
    while i < len(patch_lines):
        header = patch_lines[i]
        match = HUNK.match(header)
        if not match:
            raise PatchError(f"{name}: expected a hunk at its line {i + 1}: {header!r}")
        old_start, old_len = int(match[1]), int(match[2] or 1)
        new_len = int(match[4] or 1)
        i += 1
        old: list[str] = []
        new: list[str] = []
        while len(old) < old_len or len(new) < new_len:
            if i == len(patch_lines):
                raise PatchError(f"{name}: hunk {header.strip()} ends early")
            line = patch_lines[i]
            if line.startswith("\\"):
                raise PatchError(
                    f"{name}: hunk {header.strip()}: the scheduler ends with a newline"
                )
            kind, text = line[:1], line[1:]
            if kind not in " -+":
                raise PatchError(f"{name}: hunk {header.strip()}: unexpected line {line!r}")
            if kind in " -":
                old.append(text)
            if kind in " +":
                new.append(text)
            i += 1
        start = old_start - 1 if old_len else old_start
        if start < pos or lines[start : start + old_len] != old:
            raise PatchError(
                f"{name}: hunk {header.strip()} does not match the scheduler at its line {start + 1}"
            )
        out += lines[pos:start] + new
        pos = start + old_len
    return "".join(out + lines[pos:])


def sched_dir(variant: str, source_tree: bool) -> tuple[Path, str | None]:
    """The scheduler package of the vLLM this interpreter finds, without importing vLLM (which needs a GPU stack), and
    its release: an installed vLLM that ``variant`` is written against, or with ``source_tree``, a source checkout,
    which has no package metadata to check (None)."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("build.py: vllm is not installed in this interpreter")
    version = None
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        if not source_tree:
            sys.exit(
                "build.py: vllm has no package metadata; --source-tree builds from a source checkout"
            )
    else:
        # CUDA, ROCm and macOS wheels can carry a PEP 440 local build label
        # (the vLLM-Metal core is 0.33.0+cpu). Its public version selects the
        # patch set; apply_patch still checks each hunk against this wheel.
        release = version.partition("+")[0]
        if release not in RELEASES[variant]:
            releases = " and ".join(", ".join(RELEASES[variant]).rsplit(", ", 1))
            sys.exit(
                f"build.py: {variant} is written against vLLM {releases}, and vLLM {version} is installed"
            )
        version = release
    return Path(next(iter(spec.submodule_search_locations))) / "v1" / "core" / "sched", version


def source_release(variant: str, sched: Path) -> str:
    """The release of a source checkout's scheduler package ``sched``: the one whose patches of ``variant`` apply to
    its scheduler.py. None or more than one exits, with each release's reason."""
    source = (sched / "scheduler.py").read_text()
    fits, reasons = [], []
    for release in RELEASES[variant]:
        try:
            text = source
            for patch in patch_paths(variant, release):
                text = apply_patch(text, patch.read_text(), patch.name)
        except PatchError as error:
            reasons.append(f"{release}: {error}")
        else:
            fits.append(release)
    if len(fits) != 1:
        sys.exit(
            f"build.py: {variant}: the source's scheduler takes the patches of "
            f"{' and '.join(fits) or 'no release'} ({'; '.join(reasons) or 'each applies'})"
        )
    return fits[0]


def module_source(sched: Path, patches: Iterable[Path]) -> str:
    """The scheduler module's source without its header: ``sched``'s scheduler.py with ``patches`` applied in order,
    then its async_scheduler.py, whose AsyncScheduler extends the patched Scheduler."""
    source = (sched / "scheduler.py").read_text()
    for patch in patches:
        source = apply_patch(source, patch.read_text(), patch.name)
    async_source = (sched / "async_scheduler.py").read_text()
    for line in (ASYNC_IMPORT, ASYNC_LOGGER) if "logger" in async_source else (ASYNC_IMPORT,):
        if async_source.count(line) != 1:
            sys.exit(
                f"build.py: {line.strip()!r} found {async_source.count(line)} times in async_scheduler.py"
            )
        async_source = async_source.replace(line, "")
    return source + "\n\n" + async_source


def write_whole(target: Path, text: str) -> None:
    """``text`` to ``target``, whole or not at all: an engine that starts meanwhile imports the previous module or this
    one, never a part. The staged file's name is no module's."""
    staged = target.with_name(f".{target.name}.{os.getpid()}")
    try:
        staged.write_text(text)
        staged.replace(target)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def build(
    variant: str, out_dir: Path, source_tree: bool = False, release: str | None = None
) -> Path:
    """``variant``'s module in ``out_dir``, for make-room with those of ``serve`` beside it. ``release``, with
    ``source_tree``, names the checkout's release: the build then fails on the first hunk that does not apply."""
    name = f"flatshare_{variant.replace('-', '_')}_scheduler"
    sched, installed = sched_dir(variant, source_tree)
    release = installed or release or source_release(variant, sched)
    try:
        source = module_source(sched, patch_paths(variant, release))
    except PatchError as error:
        sys.exit(f"build.py: {variant}: {error}")
    module = (
        f'"""vLLM v1 Scheduler and AsyncScheduler with {VARIANTS[variant][1]},\n'
        'generated by python/flatshare_vllm/src/flatshare_vllm/build.py. Do not edit."""\n'
    ) + source
    compile(module, f"{name}.py", "exec")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(SERVE.glob("*.py")) if variant == "make-room" else ():
        write_whole(out_dir / path.name, path.read_text())
    write_whole(out_dir / f"{name}.py", module)
    return out_dir / f"{name}.py"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="build.py", description="Build Flatshare's scheduler from the vLLM that is installed."
    )
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("out_dir", type=Path, metavar="OUT_DIR")
    parser.add_argument(
        "--source-tree", action="store_true", help="take a source checkout, which names no version"
    )
    parser.add_argument("--release", metavar="R", help="the checkout's release, with --source-tree")
    args = parser.parse_args()
    if args.release and not (args.source_tree and args.release in RELEASES[args.variant]):
        parser.error(
            f"--release names one of {', '.join(RELEASES[args.variant])}, with --source-tree"
        )
    print(build(args.variant, args.out_dir, args.source_tree, args.release))


if __name__ == "__main__":
    main()
