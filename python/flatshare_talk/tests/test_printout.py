"""How far a command is, by what it prints."""

from __future__ import annotations

from pathlib import Path

import pytest

from flatshare_talk.printout import Growing, Printout

RUNS = {
    "pytest -v": (
        "collected 8 items\n\n"
        "tests/test_api.py::test_get PASSED      [ 12%]\n"
        "tests/test_api.py::test_put PASSED      [ 25%]\n"
        "tests/test_orders.py::Orders::test_discount[a/b] FAILED [ 37%]\n",
        (37, 2, 1, ["test_discount[a/b]"]),
    ),
    "pytest": (
        "tests/test_api.py ......                 [ 40%]\ntests/test_orders.py ..F.    [ 66%]\n",
        (66, 9, 1, ["test_orders.py"]),
    ),
    "pytest -q": ("....................F.........   [ 72%]\n", (72, 29, 1, [])),
    "cargo test": (
        "running 4 tests\ntest gateway::tests::drains ... ok\ntest sim::replays ... FAILED\n",
        (50, 1, 1, ["replays"]),
    ),
    "go test -v": (
        "=== RUN   TestGet\n--- PASS: TestGet (0.00s)\n=== RUN   TestPut\n--- FAIL: TestPut (0.01s)\n",
        (None, 1, 1, ["TestPut"]),
    ),
    "vitest": (
        " ✓ src/cart.test.ts (12 tests) 31ms\n   × applies the discount 6ms\n",
        (None, 1, 1, ["applies the discount"]),
    ),
    "jest": (
        "FAIL src/orders.test.ts\n  ✓ adds a line (2 ms)\n  ✕ rounds and/or cuts (4 ms)\n",
        (None, 1, 1, ["rounds and/or cuts"]),
    ),
    "unittest -v": (
        "test_total (tests.test_orders.Orders.test_total) ... ERROR\n"
        "test_price_00 (tests.test_prices.Prices.test_price_00) ... ok\n"
        "ERROR: test_total (tests.test_orders.Orders.test_total)\n",
        (None, 1, 1, ["test_total"]),
    ),
    "a build": ("[ 41/120] Compiling orders.c\n", (34, 0, 0, [])),
    "a download": ("model.bin:  63.4% of 2.1 GB\n", (63, 0, 0, [])),
}
"""What has been printed when somebody asks: how far it is, how many tests have passed, how many have
failed, and which."""

PYTEST = """\
============================= test session starts ==============================
collected 8 items

tests/test_cart.py ...FF                                                 [ 62%]
tests/test_user.py ..F                                                   [100%]

=========================== short test summary info ============================
FAILED tests/test_cart.py::Cart::test_tax - AssertionError: 1 != 2
FAILED tests/test_cart.py::Cart::test_total - AssertionError: 1 != 2
FAILED tests/test_user.py::test_c - assert 1 == 2
========================= 3 failed, 5 passed in 0.01s ==========================
"""
PYTEST_Q = """\
...FF..F                                                                 [100%]
=========================== short test summary info ============================
FAILED tests/test_cart.py::Cart::test_tax - AssertionError: 1 != 2
FAILED tests/test_cart.py::Cart::test_total - AssertionError: 1 != 2
FAILED tests/test_user.py::test_c - assert 1 == 2
3 failed, 5 passed in 0.00s
"""
UNITTEST = """\
...FF
======================================================================
FAIL: test_tax (tests.test_cart.Cart.test_tax)
----------------------------------------------------------------------
AssertionError: 1 != 2

======================================================================
FAIL: test_total (tests.test_cart.Cart.test_total)
----------------------------------------------------------------------
AssertionError: 1 != 2

----------------------------------------------------------------------
Ran 5 tests in 0.000s

FAILED (failures=2)
"""
UNITTEST_V = """\
test_add (tests.test_cart.Cart.test_add) ... ok
test_drop (tests.test_cart.Cart.test_drop) ... ok
test_sum (tests.test_cart.Cart.test_sum) ... ok
test_tax (tests.test_cart.Cart.test_tax) ... FAIL
test_total (tests.test_cart.Cart.test_total) ... FAIL

======================================================================
FAIL: test_tax (tests.test_cart.Cart.test_tax)
----------------------------------------------------------------------
AssertionError: 1 != 2

----------------------------------------------------------------------
Ran 5 tests in 0.000s

FAILED (failures=2)
"""
MOCHA = """\

  Cart
    ✔ adds an item
    ✔ drops an item
    1) applies the discount
    ✔ sums it up


  3 passing (3ms)
  1 failing

  1) Cart
       applies the discount:
"""
VITEST = """\

 RUN  v4.1.11 /r

 ❯ src/orders.test.ts (8 tests | 1 failed) 4ms
   × applies the discount 2ms

⎯⎯⎯⎯⎯⎯⎯ Failed Tests 1 ⎯⎯⎯⎯⎯⎯⎯

 FAIL  src/orders.test.ts > applies the discount
AssertionError: expected 1 to be 2 // Object.is equality

⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯[1/1]⎯

 Test Files  1 failed | 1 passed (2)
      Tests  1 failed | 19 passed (20)
   Start at  16:00:33
"""
"""Version 4 names no test that has passed when a program reads it."""
NODE = """\
✔ adds an item (0.471833ms)
✔ drops an item (0.059875ms)
✖ applies the discount (0.506584ms)
✔ sums it up (0.04475ms)
ℹ tests 4
ℹ suites 0
ℹ pass 3
ℹ fail 1
ℹ cancelled 0

✖ failing tests:

test at test/cart.test.mjs:5:1
✖ applies the discount (0.506584ms)
"""
WHOLE = {
    "pytest": (PYTEST, (100, 5, 3, ["test_tax", "test_total", "test_c"])),
    "pytest -q": (PYTEST_Q, (100, 5, 3, ["test_tax", "test_total", "test_c"])),
    "unittest": (UNITTEST, (None, 3, 2, ["test_tax", "test_total"])),
    "unittest -v": (UNITTEST_V, (None, 3, 2, ["test_tax", "test_total"])),
    "its last lines alone": ("\n-----\nRan 5 tests in 20.104s\n\nOK\n", (None, 5, 0, [])),
    "mocha": (MOCHA, (None, 3, 1, [])),
    "vitest": (VITEST, (100, 19, 1, ["applies the discount"])),
    "node --test": (NODE, (None, 3, 1, ["applies the discount"])),
    "and its last lines alone": ("ℹ pass 3\nℹ fail 1\nℹ cancelled 0\n", (None, 3, 1, [])),
    "one twice in a command": ("3 passed in 0.1s\n2 passed in 0.1s\n", (None, 5, 0, [])),
    "two in one command": (
        PYTEST + VITEST,
        (100, 24, 4, ["test_tax", "test_total", "test_c", "applies the discount"]),
    ),
}
"""And when it has ended. A failure is named twice then, and mostly the runner says how many it were."""


@pytest.mark.parametrize(
    ("text", "counts"),
    [*RUNS.values(), *WHOLE.values()],
    ids=[*RUNS, *(f"{run}, to its end" for run in WHOLE)],
)
def test_a_run_is_read_line_by_line(text: str, counts: tuple) -> None:
    whole, pieces = Printout(), Printout()
    whole.feed(text)
    for i in range(0, len(text), 7):  # it arrives in pieces that end anywhere
        pieces.feed(text[i : i + 7])
    for out in (whole, pieces):
        assert (out.percent, out.passed, out.failed, out.names) == counts


def test_what_is_no_test_run_counts_none() -> None:
    built = "✓ 3 modules transformed.\nrendering chunks...\n✓ built in 32ms\n"
    out = Printout(tests=False)
    out.feed(built)
    assert (out.passed, out.last) == (0, "✓ built in 32ms")
    out.feed("EE...")
    assert (out.passed, out.failed) == (0, 0)


def test_a_quiet_unittest_run_reports_errors_while_its_line_grows() -> None:
    out = Printout()
    assert out.feed("EE")
    assert (out.passed, out.failed) == (0, 2)
    assert out.feed("..")
    assert (out.passed, out.failed) == (2, 2)
    assert not out.feed("")
    out.feed(".\n")
    assert (out.passed, out.failed) == (3, 2)
    out.feed("Ran 5 tests in 5s\nFAILED (errors=2)\n")
    assert (out.passed, out.failed) == (3, 2)


@pytest.mark.parametrize("blank", ["E       ", "\x1b[1m\x1b[31mE       \x1b[0m"])
def test_a_blank_line_in_a_pytest_exception_is_not_another_failure(blank: str) -> None:
    # pytest -qq has no final count to correct a mistake in the traceback.
    report = (
        f"====== FAILURES ======\nE       ValueError: x\n{blank}\nE       y\n"
        "====== short test summary info ======\nFAILED a.py::test_blank - ValueError: x\n"
    )
    out = Printout()
    out.feed("F   [100%]\n")
    for piece in report:
        out.feed(piece)
        assert out.failed == 1
    assert out.names == ["test_blank"]
    out.feed("1 failed in 0.1s\n")
    out.feed("E")
    assert out.failed == 2
    out.feed("E...\n")
    assert (out.passed, out.failed) == (3, 3)


@pytest.mark.parametrize("source", ["stdout call", "stderr setup", "log teardown"])
@pytest.mark.parametrize("split", [False, True])
def test_captured_output_is_not_another_test_run(source: str, split: bool) -> None:
    out = Printout()
    out.feed("F   [100%]\n====== FAILURES ======\n")
    report = (
        f"----- Captured {source} -----\nrunning 2 tests\nF\n.E\n1 failed, 20 passed in 0.10s\n"
        "ERROR fake.py::test_fake\n[ 1/2 ]\n"
        "====== short test summary info ======\nFAILED a.py::test_example - assert False\n"
    )
    for piece in report if split else [report]:
        out.feed(piece)
        assert (out.passed, out.failed, out.percent) == (0, 1, 100)
    assert out.names == ["test_example"]
    out.feed(".")
    assert (out.passed, out.failed) == (1, 1)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(
    "startup", ["", "    Finished `test` profile in 0.07s\n    Running tests\n"]
)
def test_a_new_runner_after_pytest_displays_passing_output(split: bool, startup: str) -> None:
    out = Printout()
    # pytest -q -rP prints its final count directly after the test's own output.
    report = (
        ".   [100%]\n====== PASSES ======\n----- Captured stdout call -----\n"
        "running 9 tests\ntest fake ... FAILED\n1 passed in 0.01s\n\n"
        f"{startup}running 2 tests\ntest empty ... ok\ntest nonempty ... FAILED\n"
    )
    for part in report if split else [report]:
        out.feed(part)
        assert "fake" not in out.names
    assert (out.passed, out.failed, out.names) == (2, 1, ["nonempty"])
    out.feed("test result: FAILED. 1 passed; 1 failed; 0 ignored\n")
    assert (out.passed, out.failed, out.percent) == (2, 1, 100)


@pytest.mark.parametrize("split", [False, True])
def test_a_quiet_pytest_capture_can_end_before_vitest(split: bool) -> None:
    out = Printout()
    report = (
        ".   [100%]\n====== PASSES ======\n----- Captured stdout call -----\n"
        "hello\n1 passed in 65.00s (0:01:05)\n"
    )
    for part in report if split else [report]:
        out.feed(part)
    assert out.said and out.passed == 1
    for part in VITEST if split else [VITEST]:
        out.feed(part)
    assert (out.passed, out.failed, out.names) == (20, 1, ["applies the discount"])


@pytest.mark.parametrize("count", ["4 passed in 0.10s", "1 failed, 1 passed in 0.10s", "1 passed"])
def test_a_count_inside_a_capture_does_not_end_it(count: str) -> None:
    out = Printout()
    out.feed(".   [100%]\n====== PASSES ======\n----- Captured stdout call -----\n")
    out.feed(f"{count}\nrunning 2 tests\ntest fake ... FAILED\n")
    assert (out.passed, out.failed, out.names) == (1, 0, [])


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(
    ("runner", "passed", "name"),
    [
        (
            "    Finished `test` profile in 0.07s\n    Running tests\nrunning 2 tests\n"
            "test empty ... ok\ntest nonempty ... FAILED\n"
            "test result: FAILED. 1 passed; 1 failed; 0 ignored\n",
            2,
            "nonempty",
        ),
        (VITEST, 20, "applies the discount"),
    ],
)
def test_timed_pytest_marks_before_a_second_runner(
    split: bool, runner: str, passed: int, name: str
) -> None:
    # pytest -q -rP -o console_output_style=times
    report = (
        ".     1.234ms\n====== PASSES ======\n----- Captured stdout call -----\n"
        "hello\n1 passed in 0.01s\n"
    )
    out = Printout()
    for part in (report + runner) if split else [report + runner]:
        out.feed(part)
    assert (out.passed, out.failed, out.names) == (passed, 1, [name])


@pytest.mark.parametrize("duration", ["1.234us", "21.2ms", "5.000s", "1m 3s", "12h 5m"])
def test_marks_stay_visible_through_a_duration(duration: str) -> None:
    out = Printout()
    out.feed("test_one.py .F")
    for char in f"   \x1b[31m{duration}\x1b[0m\n":
        out.feed(char)
        assert (out.passed, out.failed) == (1, 1)


@pytest.mark.parametrize("tail", ["123", "1.2", "12m", "3h 2", "0.321ms left"])
def test_an_incomplete_duration_does_not_count_on_a_finished_line(tail: str) -> None:
    out = Printout()
    out.feed(f".F   {tail}\n")
    assert (out.passed, out.failed) == (0, 0)


@pytest.mark.parametrize("title", ["FAILURES", "ERRORS"])
@pytest.mark.parametrize("split", [False, True])
def test_a_pytest_traceback_cannot_change_progress(title: str, split: bool) -> None:
    out = Printout()
    out.feed("F   [100%]\n")
    report = (
        f"====== {title} ======\n___ test_bad ___\n"
        '>       raise ValueError("invalid [4/5]")\n'
        "E       ValueError: invalid\nE       [1, 2]\nE       [ 50%]\nE       99%\n"
        "====== short test summary info ======\nFAILED a.py::test_bad - ValueError: 30%\n"
    )
    for part in report if split else [report]:
        out.feed(part)
        assert (out.passed, out.failed, out.percent) == (0, 1, 100)
    assert out.names == ["test_bad"]
    out.feed("E   [ 25%]\n")
    assert (out.failed, out.percent) == (2, 25)


def test_a_quiet_summary_can_follow_a_warning_without_a_heading() -> None:
    out = Printout()
    out.feed(".  [100%]\n====== warnings summary ======\n    warnings.warn('20%')\n")
    assert out.percent == 100
    out.feed("1 passed, 1 warning in 0.03s\n")
    assert out.said
    out.feed("FF")
    assert (out.passed, out.failed) == (1, 2)


@pytest.mark.parametrize("title", ["XFAILURES", "XPASSES"])
def test_expected_results_can_include_tracebacks(title: str) -> None:
    out = Printout()
    out.feed("xX  [100%]\n")
    for char in f"====== {title} ======\nE       [1, 2]\nE       [ 30%]\n":
        out.feed(char)
        assert (out.passed, out.failed, out.percent) == (0, 0, 100)


@pytest.mark.parametrize("docs", ["", "-- Docs: https://docs.pytest.org/\n"])
def test_a_second_runner_after_a_quiet_warning_keeps_both_counts(docs: str) -> None:
    out = Printout()
    out.feed(".   [100%]\n====== warnings summary ======\n    warnings.warn('20%')\n" + docs)
    out.feed("running 2 tests\n")
    assert (out.passed, out.percent) == (1, 33)
    out.feed("test empty ... ok\n")
    assert (out.passed, out.percent) == (2, 66)
    out.feed("test nonempty ... FAILED\n")
    assert out.failed == 1 and out.names == ["nonempty"]
    out.feed("test result: FAILED. 1 passed; 1 failed; 0 ignored\n")
    assert (out.passed, out.failed, out.percent) == (2, 1, 100)


def test_another_quiet_run_can_begin_after_the_warnings_footer() -> None:
    out = Printout()
    out.feed(".   [100%]\n====== warnings summary ======\n-- Docs: https://docs.pytest.org/\n")
    out.feed("EE")
    assert (out.passed, out.failed) == (1, 2)


@pytest.mark.parametrize(
    ("mark", "title", "kind"), [("F", "FAIL", "failures"), ("E", "ERROR", "errors")]
)
def test_a_unittest_failure_heading_cannot_signal_a_second_failure(
    mark: str, title: str, kind: str
) -> None:
    out = Printout()
    out.feed(f".{mark}\n")
    report = (
        "=" * 70 + f"\n{title}: test_bad (test_case.Example.test_bad)\n"
        "----------------------------------------------------------------------\n"
        f"Ran 2 tests in 0.001s\n\nFAILED ({kind}=1)\n"
    )
    for char in report:
        out.feed(char)
        assert (out.passed, out.failed) == (1, 1)
    assert out.names == ["test_bad"]
    out.feed(mark)  # the next run
    assert out.failed == 2


@pytest.mark.parametrize("suffix", ["   [ 50%]", "\x1b[0m  \x1b[31m[ 50%]\x1b[0m"])
@pytest.mark.parametrize(
    ("marks", "expected"), [("EE...", (3, 2)), ("test_a.py .F", (1, 1)), ("E", (0, 1))]
)
def test_a_split_percentage_keeps_the_progress_on_the_same_line(
    suffix: str, marks: str, expected: tuple[int, int]
) -> None:
    out = Printout()
    out.feed(marks)
    for char in suffix:
        out.feed(char)
        assert (out.passed, out.failed) == expected
    out.feed("\rCompiling")
    assert (out.passed, out.failed) == (0, 0)
    out.feed("\rEE... [ 50")
    assert (out.passed, out.failed) == (3, 2)
    out.feed(" items")
    assert (out.passed, out.failed) == (0, 0)


def test_progress_tracks_an_unfinished_line_and_its_replacement() -> None:
    out = Printout()
    out.feed("collected 10 items\n.....")
    assert (out.passed, out.percent) == (5, 50)
    out.feed("\rWaiting")
    assert (out.passed, out.percent) == (0, 0)
    out.feed("\r...E\n")
    assert (out.passed, out.failed, out.percent) == (3, 1, 40)


def test_skipped_and_expected_failures_still_advance_the_run() -> None:
    out = Printout()
    out.feed("collected 10 items\na.py ssss. [ 50%]\nb.py ..")
    assert (out.passed, out.failed, out.percent) == (3, 0, 70)
    out.feed("\rb.py sxX")
    assert (out.passed, out.failed, out.percent) == (1, 0, 80)
    out.feed("\rb.py sx\n")
    assert (out.passed, out.failed, out.percent) == (1, 0, 70)


def test_even_the_first_mark_can_be_followed_by_a_long_wait() -> None:
    out = Printout()
    out.feed("F")
    assert out.failed == 1
    out.feed("\n")
    assert out.failed == 1
    out = Printout()
    out.feed("collected 10 items\nsxX\rs")
    assert (out.passed, out.failed, out.percent) == (0, 0, 10)


@pytest.mark.parametrize(
    ("marks", "summary"),
    [
        ("F [100%]", "FAILED tests/a.py::test_price - AssertionError"),
        ("E", "ERROR: test_price (tests.shop.Prices.test_price)"),
    ],
)
def test_a_failure_summary_names_the_mark_already_counted(marks: str, summary: str) -> None:
    out = Printout()
    out.feed(marks + "\n")
    assert out.failed == 1
    out.feed(summary + "\n")
    assert out.failed == 1 and out.names == ["test_price"]
    out.feed("FAILED tests/a.py::test_more\n")
    assert out.failed == 2 and out.names == ["test_price", "test_more"]


def test_only_selected_cases_count_toward_the_total() -> None:
    out = Printout()
    out.feed("collected 10 items / 6 deselected / 4 selected\na.py .s [ 50%]\n")
    assert out.percent == 50
    out.feed("b.py x")
    assert (out.passed, out.failed, out.percent) == (1, 0, 75)
    out.feed("F\n")
    assert (out.passed, out.failed, out.percent) == (1, 1, 100)


def test_the_last_partial_line_can_be_overwritten() -> None:
    out = Printout()
    out.feed(".F\nfile.py EE")
    assert (out.passed, out.failed) == (1, 3)
    out.feed("\rfile.py ...")
    assert (out.passed, out.failed, out.names) == (4, 1, [])
    out.feed("\n")
    assert (out.passed, out.failed, out.names) == (4, 1, [])


def test_the_last_line_is_what_a_terminal_would_show() -> None:
    out = Printout()
    out.feed("\x1b[32mCompiling\x1b[0m orders\n")
    assert out.last == "Compiling orders"
    out.feed("10 of 40\r20 of 40\r30 of 40")
    assert out.last == "30 of 40"
    out.feed("\n==========\n")
    assert out.last == "30 of 40"


def test_it_says_whether_anything_new_was_printed() -> None:
    out = Printout()
    assert out.feed("....  [ 10%]\n")
    assert not out.feed("")
    assert not out.feed("\n")


def test_a_file_that_grows_is_read_to_its_end_though_it_is_deleted(tmp_path: Path) -> None:
    text = "test_总价 (tests.A.test_总价) ... ok\ntest_折扣 (tests.A.test_折扣) ... FAIL".encode()
    path = tmp_path / "t1.output"
    with path.open("wb") as file:
        file.write(text[:6])  # in the middle of a character
        file.flush()
        growing = Growing(path, tests=True)
        assert growing.reads() and growing.out.passed == 0
        assert not growing.reads(), "there is nothing new"
        path.unlink()
        file.write(text[6:])
    out = growing.ends()
    assert (out.passed, out.failed, out.names) == (1, 1, ["test_折扣"])


@pytest.mark.parametrize(
    ("how", "counts"),
    [
        ("OK (expected failures=1)", (20, 0)),
        ("OK (skipped=2, expected failures=1)", (18, 0)),
        ("FAILED (failures=1, errors=2, expected failures=1)", (17, 3)),
        ("FAILED (failures=1, unexpected successes=1)", (19, 1)),
    ],
)
def test_a_failure_that_unittest_expects_is_none(how: str, counts: tuple) -> None:
    out = Printout()
    out.feed(f"Ran 20 tests in 0.1s\n\n{how}\n")
    assert (out.passed, out.failed) == counts and out.said


def test_many_failures_are_counted_and_the_first_are_named() -> None:
    out = Printout()
    out.feed("".join(f"FAILED tests/a.py::test_{i}\n" for i in range(40)))
    assert out.failed == 40
    assert out.names == [f"test_{i}" for i in range(5)]
