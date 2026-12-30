"""How far a running command is, read from what it prints.

An agent hears nothing of a command until it ends, so a test run of five minutes is five minutes in
which nobody could say how it goes. Its output says it: a share done, the tests that passed, and the
names of those that failed. :class:`Printout` takes the output as it grows and keeps those three. It
knows the lines of pytest, unittest, Jest, Vitest, Mocha, Node, Bun, go test and cargo test. Most of
them say in the end how many tests it were, and that holds. Of any other command it keeps the last
line and a percentage.
"""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

NAMES_KEPT = 5
"""The failures kept by name. The rest are only counted."""

_WHERE = re.compile(r"^[^\s\[]*(?:::|/)")
"""The files, the modules and the classes before a test's own name."""
_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")
_PERCENT = re.compile(r"(?<![\d.])(\d{1,3})(?:\.\d+)?\s?%")
_OF = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]")
_MARKS = r"^(?:(?P<file>\S+\.py)\s+)?(?P<marks>[.FEsxX]+)"
_SUFFIX = r"\s*\[.*\]|\s+\d+(?:\.\d+[um]?s|m \d+s|h \d+m)"
"""pytest can follow the marks with a percentage, a count or a duration."""
_UNFINISHED = r"\s*\[\s*\d*(?:%|/\d*)?|\s+\d+(?:\.\d*[um]?|[mh](?: \d+)?)?"
_DOTS = re.compile(rf"{_MARKS}(?:{_SUFFIX})?$")
_GROWING_DOTS = re.compile(rf"{_MARKS}(?:{_SUFFIX}|{_UNFINISHED})?$")
"""A read can stop anywhere in the suffix. Only a finished line commits its counts."""
_TOTAL = re.compile(r"^(?:running|collected) (\d+) (?:tests?|items?)\b")
_CAPTURE = re.compile(r"^-+ Captured (?:stdout|stderr|log) (?:setup|call|teardown) -+$")
_PYTEST_TIME = re.compile(r" in \d+(?:\.\d+)?s(?: \([\d:]+\))?$")
_SELECTED = re.compile(r"\b(\d+) selected\b")
_FAILED = (
    re.compile(r"^(?P<name>\S+::\S+) (?:FAILED|ERROR)\b"),  # pytest -v
    re.compile(r"^(?:FAILED|ERROR) (?P<name>[^\s(]\S*)(?: - .*)?$"),  # pytest's summary
    re.compile(r"^test (?P<name>.+?) \.\.\. FAILED$"),  # cargo test
    re.compile(r"^\s*--- FAIL: (?P<name>\S+)"),  # go test
    re.compile(r"^(?P<name>\S+) (?P<of>\(\S+\)) \.\.\. (?:FAIL|ERROR)$"),  # unittest -v
    re.compile(r"^(?:FAIL|ERROR): (?P<name>\S+) (?P<of>\(\S+\))"),  # and its summary
    re.compile(r"^\s*[✗✘✕✖×]\s+(?P<name>.+?(?<!:))(?:\s+\(?[\d.]+\s?ms\)?)?$"),
)
_PASSED = (
    re.compile(r"^\S+::\S+ PASSED\b"),
    re.compile(r"^test .+ \.\.\. ok$"),
    re.compile(r"^\s*--- PASS: \S+"),
    re.compile(r"^\s*[✓✔√]\s+\S"),
    re.compile(r"^\S+ \(\S+\) \.\.\. ok$"),
)
_MANY = r"(\d+) (pass|fail|error)(?:ed|ing|s)?(?=\s*(?:[,;|(=]|in\b|$))"
_IN_ALL = re.compile(
    rf"^[\s=]*(?:Tests:?\s+|test result: \w+\. )?(?:\d+ (?:skipped|todo)[,|] *)*{_MANY}"
)
"""How many tests it were: "3 failed, 5 passed in 0.01s". Mocha takes a line for each number."""
_NODE = re.compile(r"^[ℹ#] (pass|fail) (\d+)$")  # the second is a comment in TAP
_RAN = re.compile(r"^Ran (\d+) tests? in ")
_HOW = re.compile(r"^(?:OK|FAILED)(?: \((.+)\))?$")
"""unittest says it on two lines."""


def _counts(marks: str) -> tuple[int, int, int]:
    passed = marks.count(".")
    failed = marks.count("F") + marks.count("E")
    return passed, failed, len(marks) - passed - failed


@dataclass
class Run:
    """The tests of one runner. A command may start several."""

    passed: int = 0
    failed: int = 0
    unnamed: int = 0
    """Failures counted as F or E whose names have yet to appear in a summary."""
    said: set[str] = field(default_factory=set)
    """Of what the runner has said how many it were."""


@dataclass
class Printout:
    """What the output so far says. :meth:`feed` takes the next piece of it."""

    tests: bool = True
    """It is of tests. Other commands print dots and check marks too."""
    _percent: int | None = None
    last: str = ""
    """The last line that says something."""
    _names: list[str] = field(default_factory=list)
    _runs: list[Run] = field(default_factory=lambda: [Run()])
    _ran: int = 0
    _total: int = 0
    _partial: str = ""
    _section: Literal["progress", "report", "details", "capture"] = "progress"
    """The runner's progress or summary, or a traceback and the test's own output."""
    _skipped: int = 0
    _pending: tuple[int, int, int] = (0, 0, 0)
    """Passes, failures and other outcomes on the line a carriage return can still replace."""
    _seen: set[str] = field(default_factory=set)

    @property
    def percent(self) -> int | None:
        if self._total and any(self._pending):
            return self._progress()
        return self._percent

    def _progress(self) -> int:
        done = self.passed + self.failed + self._skipped + self._pending[2]
        return min(100, 100 * done // self._total)

    @property
    def progress(self) -> bool:
        """Even an all-skipped run can have a percentage to report."""
        return self.percent is not None or bool(self.passed or self.failed)

    @property
    def passed(self) -> int:
        return sum(run.passed for run in self._runs) + self._pending[0]

    @property
    def failed(self) -> int:
        return sum(run.failed for run in self._runs) + self._pending[1]

    @property
    def names(self) -> list[str]:
        """The tests that have failed, as people say them: without the file they are in."""
        return [_WHERE.sub("", name) for name in self._names]

    @property
    def said(self) -> bool:
        """Whether a runner has said how many it were."""
        return any(run.said for run in self._runs)

    def feed(self, text: str) -> bool:
        """Read ``text``, the next piece of the output. True if it changes what can be said."""
        before = (self.percent, self.passed, self.failed, self.last)
        *lines, self._partial = (self._partial + text).split("\n")
        self._pending = (0, 0, 0)
        for line in lines:
            self._line(line)
        # A line of dots grows for minutes before it ends.
        # A color escape split across reads has not yet changed the visible line.
        tail = self._clean(self._partial).partition("\x1b")[0].rstrip()
        # A read can stop at the E of an exception or the F of FAILED.
        prefix = self._section == "report" and tail in ("E", "F")
        running = self._section in ("progress", "report") and not prefix
        if self.tests and running and (marks := _GROWING_DOTS.match(tail)):
            self._pending = _counts(marks["marks"])
        if tail and len(self._partial) < 4096:
            self.last = tail
        return (self.percent, self.passed, self.failed, self.last) != before

    @staticmethod
    def _clean(line: str) -> str:
        # What a carriage return overwrote was never meant to stay.
        return _ESCAPE.sub("", line).rstrip("\r").rpartition("\r")[2]

    def _line(self, raw: str) -> None:
        visible = self._clean(raw)
        line = visible.rstrip()
        # pytest prefixes even a blank line in an exception with E and indentation.
        if line == "E" and visible != line:
            return
        if self.tests and line.startswith("==="):
            match line.strip(" ="):
                case "FAILURES" | "XFAILURES" | "ERRORS" | "PASSES" | "XPASSES":
                    self._section = "details"
                case "warnings summary" | "warnings summary (final)":
                    self._section = "details"
                case "" | "short test summary info":  # unittest separates failures with === alone.
                    self._section = "report"
                case _:
                    self._section = "progress"
        if not line.strip(" =-_*#"):
            return
        self.last = line.strip()
        if self.tests:
            self._count(line)
            if self._section != "progress":  # A report can quote percentages in an error message.
                return
        if of := _OF.search(line):
            done, total = int(of[1]), int(of[2])
            self._percent = min(100, 100 * done // total) if total else self._percent
        elif percent := _PERCENT.findall(line):
            self._percent = min(100, int(percent[-1]))
        elif self._total:
            self._percent = self._progress()

    def _count(self, line: str) -> None:
        if _CAPTURE.match(line):
            self._section = "capture"
        if self._section == "capture":
            if line[0].isdigit() and _IN_ALL.match(line) and _PYTEST_TIME.search(line):
                self._summary(line)
            return
        if total := _TOTAL.match(line):
            # A new runner can follow pytest -qq without a final count from pytest.
            previous = self._runs[-1]
            if previous.passed or previous.failed or previous.said:
                self._runs.append(Run())
            done = self.passed + self.failed + self._skipped
            self._total = done + int((_SELECTED.search(line) or total)[1])
            self._section = "progress"
            return
        if self._section == "details":
            if line.startswith("-- Docs: "):
                self._section = "progress"
                return
            # A quiet run can print its totals directly after a warning or traceback.
            if not (line[0].isdigit() and _IN_ALL.match(line)):
                return
        if marks := _DOTS.match(line):
            self._section = "progress"
            run = self._run()
            passed, bad, skipped = _counts(marks["marks"])
            run.passed += passed
            run.failed += bad
            run.unnamed += bad
            self._skipped += skipped
            if bad and marks["file"]:
                self._name(marks["file"])
        elif failure := next((m for rule in _FAILED if (m := rule.match(line))), None):
            # A runner names a failure where it happens and again in its summary.
            if self._name(failure["name"], failure.groupdict().get("of", "")):
                run = self._run()
                if run.unnamed and line.startswith(("FAILED ", "ERROR ", "FAIL:", "ERROR:")):
                    run.unnamed -= 1
                else:
                    run.failed += 1
        elif any(rule.match(line) for rule in _PASSED):
            self._run().passed += 1
        elif _IN_ALL.match(line):
            self._summary(line)
        elif node := _NODE.match(line):
            self._says(node[1], int(node[2]))
        elif ran := _RAN.match(line):
            self._section = "report"
            self._ran = int(ran[1])
        elif self._ran and (how := _HOW.match(line)):
            kinds = dict(re.findall(r"(?:^|, )(\w+)=(\d+)", how[1] or ""))  # none that it expects
            failed = int(kinds.get("failures", 0)) + int(kinds.get("errors", 0))
            self._says("pass", self._ran - failed - int(kinds.get("skipped", 0)))
            self._says("fail", failed)
            self._ran = 0

    def _summary(self, line: str) -> None:
        counts = [(how, int(n)) for n, how in re.findall(_MANY, line)]
        if self._section == "capture":
            # pytest -q -rP prints its totals right after the test's own output.
            # Only accept a timed summary that agrees with the marks we saw.
            run = self._runs[-1]
            passed = sum(n for how, n in counts if how == "pass")
            failed = sum(n for how, n in counts if how != "pass")
            if (passed, failed) != (run.passed, run.failed):
                return
        for how, many in counts:
            self._says(how, many)

    def _run(self, how: str = "") -> Run:
        """The present run. When its runner has said how many it were, another one begins."""
        said = self._runs[-1].said
        if how in said or (said and not how):
            self._runs.append(Run())
        return self._runs[-1]

    def _says(self, how: str, many: int) -> None:
        """The runner says how many tests have passed, how many have failed, or how many errors."""
        self._section = "progress"
        run = self._run(how)
        if how == "pass":
            run.passed = many
        else:
            run.failed = many + (run.failed if "fail" in run.said else 0)
        run.said.add(how)

    def _name(self, name: str, of: str = "") -> bool:
        """Keep a failure's name. False if it was known already."""
        if name + of in self._seen:
            return False
        self._seen.add(name + of)
        # For a row of dots there was only the file's.
        self._names = [known for known in self._names if not name.startswith(f"{known}::")]
        if len(self._names) < NAMES_KEPT:
            self._names.append(name)
        return True


class Growing:
    """The output of a command in the file that it goes to while the command runs. The file is kept
    open, since Claude Code deletes it at the end, and hands over only a part of a long output."""

    def __init__(self, path: Path, *, tests: bool) -> None:
        self._file = path.open("rb")
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.out = Printout(tests=tests)

    def reads(self) -> bool:
        """Read on. True if that changes what can be said."""
        return self.out.feed(self._decoder.decode(self._file.read()))

    def ends(self) -> Printout:
        """All that the command has printed."""
        self.reads()
        self.out.feed("\n")
        self._file.close()
        return self.out
