"""The words for the work."""

from __future__ import annotations

import pytest

from flatshare_talk.phrases import PHRASES, _doing


@pytest.mark.parametrize(
    ("title", "doing"),
    [
        ("Run the tests", "running the tests"),
        ("Edit orders.py", "editing orders.py"),
        ("Write orders.py", "writing orders.py"),
        ("Commit the fix", "committing the fix"),
        ("Show git status", "showing git status"),
        ("Fix the rounding", "fixing the rounding"),
        ("Install the dependencies", "installing the dependencies"),
        ("See what failed", "seeing what failed"),
        ("Process the queue", "processing the queue"),
        ("Read the Makefile", "reading the Makefile"),
        ("Re-run the tests", "re-running the tests"),
        ("Reset the counter", "resetting the counter"),
        ("Render the page", "rendering the page"),
        ("Format the code", "formatting the code"),
        ("Debug the parser", "debugging the parser"),
        ("Re-read the schema", "re-reading the schema"),
        ("Check the schema, then run the tests", "checking the schema, then running the tests"),
        ("Run the migration, then the tests", "running the migration, then the tests"),
        ("Read the Makefile and list the files", "reading the Makefile and listing the files"),
        ("Stop the server and re-run it", "stopping the server and re-running it"),
        ("Compare the unit and browser tests", "comparing the unit and browser tests"),
        ("Check the schema and back up shop.db", "checking the schema and backing up shop.db"),
        ("Show the diff and build config", "showing the diff and build config"),
        ("Run lint, then tests", "running lint, then tests"),
        ("Stage the files, then git push", "staging the files, then git push"),
        (
            "Check status, migrate shop.db, check again",
            "checking status, migrating shop.db, checking again",
        ),
        (
            "Read db, orders and tests; check status",
            "reading db, orders and tests; checking status",
        ),
        ("git push origin main", 'doing "git push origin main"'),
        ("Tests for the cart", 'doing "Tests for the cart"'),
        ("Final check of the diff", 'doing "Final check of the diff"'),
        ("What the linter says", 'doing "What the linter says"'),
        ("Read-only check of the schema", 'doing "Read-only check of the schema"'),
        ("Running the tests", 'doing "Running the tests"'),
        ("A subagent", 'doing "A subagent"'),
        ("Deploy", 'doing "Deploy"'),
        ("linear: create issue", 'doing "linear: create issue"'),
    ],
)
def test_a_title_is_said_as_what_is_being_done(title: str, doing: str) -> None:
    assert _doing(title) == doing


@pytest.mark.parametrize(
    ("language", "asks", "permission"),
    [
        (
            "en",
            "They pass.\nIt has a question for the user. Say in one sentence what came out, and then "
            "ask them:\nShall I?",
            "It's waiting for you to allow this on the screen: push the branch.",
        ),
        (
            "zh",
            "They pass.\n它有话要问用户。用一句话说结果，再问用户：\nShall I?",
            "它在等你在屏幕上批准：Push the branch。",
        ),
    ],
)
def test_its_question_stands_on_a_line_of_its_own(
    language: str, asks: str, permission: str
) -> None:
    say = PHRASES[language]
    assert say.puts("Shall I?", "They pass.") == asks
    assert say.needs("Push the branch") == permission
