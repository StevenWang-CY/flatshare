"""What the voice is told of the work, from the journal's events."""

from __future__ import annotations

from typing import Any

import pytest

from flatshare_talk.cues import question
from flatshare_talk.desk import Desk


class Work:
    def __init__(self, language: str = "en") -> None:
        self.now, self.language = 0.0, language
        self.desk = Desk(language, repo="shop", clock=lambda: self.now)

    def at(self, t: float, event: str, **fields: Any) -> Work:
        self.now = t
        if event in ("agent.say", "agent.done"):
            fields = {"asks": question(fields["text"]), **fields}
        self.desk.read({"t": t, "event": event, **fields})
        return self

    def sends(self, t: float, id: int, text: str, by: str = "voice", *, turn: int = 0) -> Work:
        """Words go to the agent: those of your turn ``turn``, or typed."""
        return self.at(t, "words.send", id=id, turn=turn, text=text, since=t, at=t, by=by)

    def step(self, t: float, id: str, title: str, by: str = "", tool: str = "Bash") -> Work:
        call = {"tool": tool, "title": title, "detail": "", "acts": True, "by": by}
        return self.at(t, "step.start", id=id, **call)

    def prints(self, t: float, id: str, text: str = "", **counts: Any) -> Work:
        none = {"percent": None, "passed": 0, "failed": 0, "names": []}
        return self.at(t, "step.print", id=id, text=text, **{**none, **counts})

    def says(self, question: str) -> str:
        """What the voice is to say when you ask that."""
        return dict(self.desk.answers())[question]


def the_tests_run(work: Work) -> Work:
    """The user asks for the tests, two of them fail, and the user rules the database out."""
    work.sends(0, 1, "Run the tests and fix what fails.")
    work.at(1, "words.read", id=1)
    work.step(2, "a", "Read the Makefile").at(4, "step.stop", id="a", ok=True)
    work.step(5, "b", "Run the tests")
    names = ["test_discount", "test_discount_is_kept"]
    work.prints(20, "b", "test_total ... ok", percent=55, passed=9, failed=2, names=names)
    return work.sends(24, 2, "Don't touch the database yet.")


def failed(work: Work, id: str, began: float) -> Work:
    """A test run in which two of twenty fail."""
    names = ["test_a", "test_b"]
    work.step(began, id, "Run the tests").prints(began + 8, id, passed=18, failed=2, names=names)
    return work.at(began + 9, "step.stop", id=id, ok=False)


def test_it_tells_what_has_ended_and_what_runs_and_how_far_it_is() -> None:
    work = the_tests_run(Work())
    work.now = 35
    assert work.desk.work().splitlines() == [
        "It has been working for 35 seconds.",
        "It has finished reading the Makefile.",
        "It has been running the tests for 30 seconds, 55% done, 9 passed and 2 failed so far "
        "(test_discount, test_discount_is_kept).",
        'The user told it: "Don\'t touch the database yet." It has yet to read it.',
    ]
    runs = "running the tests, 55% done, 9 passed and 2 failed so far"
    assert work.says("How's it going?") == work.says("What is it doing?") == f"It's {runs}."
    assert work.says("Is it done?") == f"Not yet, it's {runs}."
    assert work.says("How are the tests?") == f"It's {runs}."
    assert work.says("Did the tests pass?") == f"It's {runs}."
    assert work.says("Did any fail?") == "2 failed: test_discount and test_discount_is_kept."


def test_it_says_so_in_chinese() -> None:
    work = the_tests_run(Work("zh"))
    work.at(36, "words.read", id=2)
    assert work.desk.work().splitlines() == [
        "它干了 36 秒了。",
        "Read the Makefile：好了。",
        "正在做：Run the tests，31 秒了，到现在完成了 55%，通过 9 个，失败 2 个"
        "（test_discount、test_discount_is_kept）。",
        "用户告诉过它：“Don't touch the database yet.”它已经知道了。",
    ]
    runs = "它正在Run the tests，到现在完成了 55%，通过 9 个，失败 2 个。"
    assert work.says("怎么样了？") == work.says("它在干嘛？") == runs
    assert work.says("做完没有？") == f"还没有，{runs}"
    assert work.says("测试怎么样？") == runs
    assert work.says("测试过了没有？") == runs
    assert work.says("有没有失败的？") == "挂了 2 个：test_discount、test_discount_is_kept。"


@pytest.mark.parametrize("language", ["en", "zh"])
def test_what_a_step_came_to_is_told_with_what_it_does_now(language: str) -> None:
    said = {
        "en": {
            "how": "How's it going?",
            "tests": "How are the tests?",
            "which": "Did any fail?",
            "failed": "It has finished running the tests, but 2 failed and 18 passed, "
            "and now it's thinking about the next step.",
            "ones": "2 failed: test_a and test_b.",
            "pass": "Did the tests pass?",
            "no": "No, 2 failed and 18 passed.",
            "edits": "It has finished running the tests, but 2 failed and 18 passed, "
            "and now it's editing orders.py.",
            "runs": "It's running the tests.",
            "passed": "It has finished running the tests, and all 20 passed, "
            "and now it's thinking about the next step.",
            "all": "It has finished running the tests, and all 20 passed",
            "broken": "It has finished building the site, but that failed, "
            "and now it's thinking about the next step.",
        },
        "zh": {
            "how": "怎么样了？",
            "tests": "测试怎么样？",
            "which": "有没有失败的？",
            "failed": "测试跑完了，失败了 2 个，通过 18 个，现在它在想下一步怎么做。",
            "ones": "挂了 2 个：test_a、test_b。",
            "pass": "测试过了没有？",
            "no": "失败了 2 个，通过 18 个。",
            "edits": "测试跑完了，失败了 2 个，通过 18 个，现在它正在修改 orders.py。",
            "runs": "它正在跑测试。",
            "passed": "测试跑完了，20 个全过了，现在它在想下一步怎么做。",
            "all": "测试跑完了，20 个全过了",
            "broken": "编译网站：失败了，现在它在想下一步怎么做。",
        },
    }[language]
    test, edit, build = {
        "en": ("Run the tests", "Edit orders.py", "Build the site"),
        "zh": ("跑测试", "修改 orders.py", "编译网站"),
    }[language]
    work = Work(language).sends(0, 1, "Fix the tests.").step(1, "a", test)
    work.prints(8, "a", passed=18, failed=2, names=["test_a", "test_b"])
    work.at(9, "step.stop", id="a", ok=False)
    assert work.says(said["how"]) == work.says(said["tests"]) == said["failed"]
    assert work.says(said["which"]) == said["ones"]
    assert work.says(said["pass"]) == said["no"]
    work.step(12, "b", edit)
    assert work.says(said["how"]) == work.says(said["tests"]) == said["edits"]
    assert work.says(said["which"]) == said["ones"]
    # An edit comes to nothing that you want to hear.
    work.at(13, "step.stop", id="b", ok=True).step(14, "c", test)
    assert work.says(said["how"]) == said["runs"]
    work.prints(20, "c", passed=20).at(21, "step.stop", id="c", ok=True)
    assert work.says(said["how"]) == work.says(said["tests"]) == said["passed"]
    assert work.says(said["pass"]) == work.says(said["which"]) == said["passed"]
    work.step(22, "d", build).at(30, "step.stop", id="d", ok=False)
    assert work.says(said["how"]) == said["broken"]
    assert work.says(said["tests"]).startswith(said["all"])


@pytest.mark.parametrize(
    "language, test, asked",
    [
        (
            "en",
            "Run the tests",
            'When the user asks "How\'s it going?" or "What is it doing?", you say "It\'s running the '
            'tests." When the user asks "Is it done?", you say "Not yet, it\'s running the tests."',
        ),
        (
            "zh",
            "跑测试",
            "用户问“怎么样了？”“它在干嘛？”，你说“它正在跑测试。”用户问“做完没有？”，你说“还没有，它正在跑测试。”",
        ),
    ],
)
def test_questions_with_the_same_answer_stand_together(
    language: str, test: str, asked: str
) -> None:
    work = Work(language).sends(0, 1, "Fix the tests.").step(1, "a", test)
    assert asked in work.desk.sheet()


def test_a_command_that_counts_nothing_is_quoted() -> None:
    work = Work().sends(0, 1, "Deploy it.").step(1, "a", "Deploy the site")
    work.prints(9, "a", "Uploading the image")
    line = 'It has been deploying the site for 8 seconds. Its last line: "Uploading the image"'
    assert line in work.desk.work()


def test_a_call_held_back_for_your_words_did_not_happen() -> None:
    work = the_tests_run(Work())
    work.at(40, "step.stop", id="b", ok=False).step(41, "c", "Apply the migration")
    work.at(41, "step.back", id="c").at(42, "words.read", id=2)
    assert work.desk.work().splitlines()[1:4] == [
        "It has finished reading the Makefile.",
        "It has finished running the tests, but 2 failed (test_discount, test_discount_is_kept) and "
        "9 passed.",
        "It was held back from applying the migration, which has not run.",
    ]
    assert work.says("How's it going?") == "It's thinking about the next step."
    # The agent reads them, and may make the same call again.
    work.step(44, "d", "Apply the migration").at(45, "step.stop", id="d", ok=True)
    assert "has not run" not in work.desk.work()


@pytest.mark.parametrize(
    ("language", "title", "how", "waiting", "answer", "fact", "runs"),
    [
        (
            "en",
            "Push the branch",
            "What is it doing?",
            "What is it waiting for?",
            "It's waiting for you to finish speaking before pushing the branch.",
            "It has not started pushing the branch. It is waiting for the user to finish speaking.",
            "It has been pushing the branch for 3 seconds.",
        ),
        (
            "zh",
            "推送分支",
            "它在干嘛？",
            "它在等什么？",
            "它在等你说完，还没开始推送分支。",
            "它还没开始推送分支，正在等用户说完。",
            "正在做：推送分支，3 秒了。",
        ),
    ],
)
def test_what_waits_for_speech_is_neither_running_nor_awaiting_a_click(
    language: str, title: str, how: str, waiting: str, answer: str, fact: str, runs: str
) -> None:
    work = Work(language).sends(0, 1, title).step(2, "a", title).at(2, "step.wait", id="a")
    assert fact in work.desk.work() and work.says(how) == work.says(waiting) == answer
    work.step(4, "a", title).at(4, "agent.needs", id="a", title=title)
    assert fact not in work.desk.work() and work.says(waiting) != answer
    work.at(304, "you.click", id="a", allowed=True).at(304, "step.wait", id="a")
    assert fact in work.desk.sheet(news=True) and answer in work.desk.sheet()
    assert work.says(how) == work.says(waiting) == answer
    work.step(308, "a", title)
    work.now = 311
    assert runs in work.desk.work() and waiting not in dict(work.desk.answers())


def test_what_waits_for_your_permission_is_said_before_all_else_until_you_answer() -> None:
    for language, how, waiting, waits, held in (
        (
            "en",
            "How's it going?",
            "What is it waiting for?",
            "It's waiting for you to allow this on the screen: push the branch.",
            "It has not started pushing the branch yet: the user has to allow that on the screen first.",
        ),
        (
            "zh",
            "怎么样了？",
            "它在等什么？",
            "它在等你在屏幕上批准：Push the branch。",
            "Push the branch：还没有做，用户要先在屏幕上批准。",
        ),
    ):
        work = the_tests_run(Work(language)).at(30, "step.stop", id="b", ok=False)
        work.step(31, "c", "Push the branch")
        work.at(32, "agent.needs", id="c", title="Push the branch", detail="git push")
        assert held in work.desk.work() and work.says(how) == waits, "nobody pushes it yet"
        assert work.says(waiting) == waits
        work.at(35, "you.click", id="c", allowed=True)
        assert held not in work.desk.work() and "2" in work.says(how), "it is a step like any other"
        assert waiting not in dict(work.desk.answers())


def test_what_it_has_started_runs_on_when_it_has_said_its_last_word() -> None:
    for language, how, waits, runs in (
        ("en", "How's it going?", "It waits. It wrote 3 seconds ago:", "It's running the tests,"),
        ("zh", "怎么样了？", "它在等着。它在 3 秒前写道：", "它正在Run the tests，"),
    ):
        work = the_tests_run(Work(language)).at(25, "step.behind", id="b")
        work.at(26, "words.read", id=2)
        assert work.says(how).startswith(runs)
        work.at(27, "agent.done", ok=True, text="I leave the database alone.", more=False)
        work.now = 30
        said, _ = work.desk.work().splitlines()
        assert said.startswith(waits) and "I leave the database alone." in said
        assert work.says(how).startswith(runs)
    # If it asks you something, it waits for that.
    asks = "They run. Shall I skip the slow ones?"
    work = the_tests_run(Work()).at(27, "agent.done", ok=True, text=asks, more=False)
    assert work.says("What is it doing?") == (
        "It's waiting for your answer: Shall I skip the slow ones?"
    )
    # A subagent may need you then too.
    work = Work().sends(0, 1, "Push it.").step(1, "s", "Push the branch", by="sub-1")
    work.at(2, "agent.needs", id="s", title="Push the branch", detail="git push")
    work.at(3, "agent.done", ok=True, text="A subagent does it.", more=False)
    waits = "It's waiting for you to allow this on the screen: push the branch."
    assert work.says("How's it going?") == work.says("What is it waiting for?") == waits
    work = the_tests_run(Work())
    work.at(27, "agent.done", ok=True, text="", more=False)
    work.at(28, "agent.needs", id="s", title="Push the branch", detail="git push")
    assert work.desk.work().startswith("It waits.\nIt has been running the tests")
    assert work.says("How's it going?") == (
        "It's running the tests, 55% done, 9 passed and 2 failed so far, "
        "and waiting for you to allow this on the screen: push the branch."
    )
    work.at(29, "you.click", id="s", allowed=False)
    # What you say next is the work now, and the tests still run.
    work.sends(40, 3, "Now the linter.")
    work.now = 42
    assert work.desk.work().startswith("It has been working for 2 seconds.\nIt has been running")
    assert "Makefile" not in work.desk.work() and "database" not in work.desk.work()


def test_words_that_are_still_to_be_read_keep_it_at_work() -> None:
    work = the_tests_run(Work()).at(25, "step.stop", id="b", ok=False)
    work.at(26, "agent.say", text="Two tests fail. I look at the migrations.")
    work.at(27, "agent.done", ok=True, text="", more=True)
    work.now = 30
    brief = work.desk.work()
    assert brief.startswith("It has been working for 30 seconds.\nIt has finished reading")
    assert 'It wrote 4 seconds ago: "Two tests fail. I look at the migrations."' in brief


def test_when_the_work_is_done_it_says_since_when_and_with_what_result() -> None:
    work = Work()
    waits = "It hasn't started yet. It's waiting for you to tell it what to do."
    assert work.says("How's it going?") == waits
    the_tests_run(work).at(59, "step.stop", id="b", ok=True)
    work.at(60, "agent.done", ok=True, text="All 20 tests pass.\n\n- orders.py", more=False)
    work.now = 60 + 180
    assert work.desk.work() == (
        'It finished 3 minutes ago. Its last message: "All 20 tests pass. - orders.py"'
    )
    assert work.says("What is it doing?") == "It has finished."
    # The next request begins a new piece of work, and the old one is forgotten.
    work.sends(300, 3, "Now the linter.")
    work.now = 310
    assert work.desk.work().splitlines()[0] == "It has been working for 10 seconds."
    assert "20 tests" not in work.desk.work()
    # It may wait for an answer, or have been stopped.
    work.at(320, "agent.done", ok=True, text="It passes. Shall I push it?", more=False)
    assert work.says("What is it doing?") == "It's waiting for your answer: Shall I push it?"
    work.at(330, "agent.settle").sends(330, 4, "Yes.")
    work.at(340, "agent.done", ok=False, text="", more=False)
    assert work.says("What is it doing?") == "It has stopped."


@pytest.mark.parametrize(
    "language, text, how, tests",
    [
        (
            "en",
            "All 20 tests pass. Done.",
            "It has finished. All 20 tests pass.",
            "All 20 tests pass.",
        ),
        ("en", "The rounding is fixed.", "It has finished. The rounding is fixed.", ""),
        ("en", "Tests pass now.", "It has finished. Tests pass now.", "Tests pass now."),
        ("en", "The latest version is up.", "It has finished. The latest version is up.", ""),
        ("en", "See https://shop.dev/tests for that.", "It has finished.", ""),
        (
            "en",
            "Shall I run the tests?",
            "It's waiting for your answer: Shall I run the tests?",
            "",
        ),
        ("en", "18 tests pass. Go on?", "It's waiting for your answer: Go on?", "18 tests pass."),
        ("zh", "测试全过了。改好了。", "它做完了。测试全过了。", "测试全过了。"),
        ("zh", "测试环境部署好了。", "它做完了。测试环境部署好了。", ""),
        ("zh", "要跑测试吗？", "它在等你回答：要跑测试吗？", ""),
        ("zh", "", "它做完了，现在没在做什么。", ""),
    ],
)
def test_the_first_sentence_of_its_last_message_is_what_came_out(
    language: str, text: str, how: str, tests: str
) -> None:
    work = Work(language).sends(0, 1, "Fix the tests.")
    work.at(9, "agent.done", ok=True, text=text, more=False)
    asks = {"en": ("How's it going?", "How are the tests?"), "zh": ("怎么样了？", "测试怎么样？")}
    assert work.says(asks[language][0]) == how
    if tests:
        assert work.says(asks[language][1]) == tests
    else:
        assert asks[language][1] not in dict(work.desk.answers())


@pytest.mark.parametrize(
    "language, how, stopped, ended",
    [
        ("en", "How's it going?", "It has stopped.", "It has finished."),
        ("zh", "怎么样了？", "它停下了，现在没在做什么。", "它做完了，现在没在做什么。"),
    ],
)
def test_nor_is_it_what_came_out_when_that_is_not_true_any_more(
    language: str, how: str, stopped: str, ended: str
) -> None:
    # You have stopped it before it did what it says.
    work = Work(language).sends(0, 1, "Fix the tests.").at(3, "agent.say", text="Now I run them.")
    assert work.at(4, "agent.done", ok=False, text="", more=False).says(how) == stopped
    # What it has left running has ended.
    work = (
        Work(language).sends(0, 1, "Go.").step(1, "a", "Run the tests").at(2, "step.behind", id="a")
    )
    work.at(3, "agent.done", ok=True, text="They run in the background.", more=False)
    assert work.at(9, "step.stop", id="a", ok=True).says(how) == ended
    # It has only asked you something, and you have said no.
    work = Work(language).sends(0, 1, "Fix the tests.")
    work.at(3, "agent.done", ok=True, text="Shall I run the tests?", more=False)
    assert work.at(9, "agent.settle").says(how) == ended
    assert "Shall I" not in str(work.desk.answers())


def test_who_goes_on_after_its_last_message_and_whether_that_stays() -> None:
    def has_finished() -> Work:
        work = Work().sends(0, 1, "Run the tests.")
        return work.at(9, "agent.done", ok=True, text="They pass. Shall I push it?", more=False)

    # The agent, by itself: that is work again.
    work = has_finished().step(120, "a", "Fix the rounding")
    assert work.desk.busy and work.desk.work().startswith("It has been working for a second.")
    work = has_finished().at(120, "agent.say", text="The server has stopped.")
    assert work.desk.busy
    assert work.desk.work().splitlines()[1:] == [
        'It still waits for an answer to this: "Shall I push it?"',
        'It wrote a second ago: "The server has stopped."',
    ]
    # And so it does after that.
    work.at(121, "agent.done", ok=True, text="The server has stopped.", more=False)
    assert "Shall I push it?" in work.desk.work()
    assert work.says("What is it doing?") == "It's waiting for your answer: Shall I push it?"
    assert "Shall I push it?" not in work.at(130, "agent.settle").desk.sheet()
    # A question of its own stays, for whoever hears your answer.
    work = Work().sends(0, 1, "Fix the tests.").step(5, "a", "Run the tests")
    assert "They run" not in work.at(6, "agent.say", text="They run.").desk.work()
    long = "Two of them need the migration. " * 20 + "Shall I apply it?"
    assert "Shall I apply it?" in work.at(9, "agent.say", text=long).desk.work()
    # A subagent: the agent still waits for you.
    work = has_finished().step(120, "s", "Read routes.py", by="sub-1")
    said, runs = work.desk.work().splitlines()
    assert "Shall I push it?" in said and "reading routes.py" in runs
    # The agent, about something that the voice had kept, which may be about that message.
    work = has_finished().sends(120, 2, "What is uncommitted?", by="aside")
    assert work.desk.busy and "Shall I push it?" in work.desk.work()
    work.at(125, "agent.done", ok=True, text="", more=False)
    assert "Shall I push it?" in work.desk.work()


def test_which_tests_have_failed_is_known_while_they_run_again() -> None:
    work = failed(Work().sends(0, 1, "Fix the tests."), "a", 2).step(20, "b", "Run the tests again")
    assert work.says("What is it doing?") == "It's running the tests again."
    assert work.says("How are the tests?") == (
        "It has finished running the tests, but 2 failed and 18 passed, and now it's running the "
        "tests again."
    )
    again = ", and now it's running the tests again."
    assert work.says("Did the tests pass?") == f"No, 2 failed and 18 passed{again}"
    assert work.says("Did any fail?") == f"2 failed: test_a and test_b{again}"
    work = failed(Work("zh").sends(0, 1, "Fix the tests."), "a", 2).step(20, "b", "重新跑测试")
    assert work.says("测试过了没有？") == "失败了 2 个，通过 18 个，现在它正在重新跑测试。"
    assert work.says("有没有失败的？") == "挂了 2 个：test_a、test_b，现在它正在重新跑测试。"
    # Of two runs at once, the one with a failure is the news, and then the one that goes on.
    work = Work().sends(0, 1, "Fix the tests.").step(2, "a", "Run the backend tests")
    work.step(3, "b", "Run the frontend tests").prints(
        9, "a", passed=40, failed=1, names=["test_pay"]
    )
    assert work.prints(9, "b", passed=12).says("Did any fail?") == "1 failed: test_pay."
    work.at(10, "step.stop", id="b", ok=True)
    assert "40 passed and 1 failed so far" in work.says("How are the tests?")
    assert work.says("Did any fail?") == "1 failed: test_pay."


@pytest.mark.parametrize(
    "asked, runs",
    [
        (
            "Did the tests pass?",
            {
                "Run the tests": "No, 2 failed and 18 passed.",
                "Run the cart tests on a copy": "It has finished running the cart tests on a copy, "
                "and all 4 passed",
                "Run test_a": "It has finished running test_a, and it passed",
            },
        ),
        (
            "测试过了没有？",
            {
                "跑一下测试": "失败了 2 个，通过 18 个。",
                "在副本上跑购物车的测试": "在副本上跑购物车的测试：跑完了，4 个全过了",
                "跑 test_a": "test_a跑完了，过了",
            },
        ),
    ],
)
def test_that_a_few_pass_is_not_said_of_all(asked: str, runs: dict[str, str]) -> None:
    work = Work("en" if asked.isascii() else "zh").sends(0, 1, "Fix the tests.")
    fails = {"passed": 18, "failed": 2, "names": ["test_a", "test_b"]}
    for (title, says), counts in zip(
        runs.items(), (fails, {"passed": 4}, {"passed": 1}), strict=True
    ):
        work.step(1, title, title).prints(2, title, **counts)
        work.at(3, "step.stop", id=title, ok=counts is not fails)
        assert work.says(asked).startswith(says)
    assert all(says in work.desk.work() for says in [*runs.values()][1:]), "and so do the facts"


def test_which_tests_have_failed_is_known_after_its_last_word() -> None:
    work = Work().sends(0, 1, "Fix the tests.").step(2, "a", "Run the tests")
    work.prints(20, "a", passed=14, failed=2, names=["test_a", "test_b"])
    work.at(25, "agent.done", ok=True, text="They run on.", more=False)
    assert "test_a" in work.says("Did any fail?")
    work.at(35, "step.stop", id="a", ok=False)
    assert "test_a" in work.says("Did any fail?")
    # Then it goes on by itself, and looks at them.
    work.step(38, "b", "Read orders.py").at(39, "step.stop", id="b", ok=True)
    assert "test_a" in work.says("Did any fail?")
    # Its next last message tells of all that.
    work.at(60, "agent.done", ok=True, text="They pass now.", more=False)
    assert "test_a" not in str(work.desk.answers())


def test_a_server_that_runs_on_is_not_what_it_does() -> None:
    work = Work().sends(0, 1, "Fix the login page.").step(2, "a", "Start the dev server")
    assert work.says("What is it doing?") == "It's starting the dev server."
    work.at(3, "step.behind", id="a").prints(4, "a", "ready on port 5173", percent=100)
    assert work.says("What is it doing?") == "It's thinking about the next step."
    assert "It has been starting the dev server for 2 seconds. Its last line:" in work.desk.work()
    work.at(9, "agent.done", ok=True, text="The page is finished.", more=False)
    assert work.says("What is it doing?") == (
        "It has finished, and in the background it's starting the dev server."
    )
    work.at(20, "agent.done", ok=True, text="Shall I push it?", more=False)
    assert work.says("What is it doing?") == "It's waiting for your answer: Shall I push it?"
    # A subagent in the background is at work.
    work = Work().sends(0, 1, "Fix it.").step(2, "a", "Fix the login page", tool="Agent")
    work.at(3, "step.behind", id="a")
    assert work.says("What is it doing?") == "It's fixing the login page."


def test_what_somebody_has_stopped_has_neither_passed_nor_failed() -> None:
    work = Work().sends(0, 1, "Fix the tests.").step(1, "a", "Run the tests")
    work.prints(8, "a", passed=14, percent=70).at(9, "step.stop", id="a", ok=None)
    assert work.says("How's it going?") == (
        "It was stopped while running the tests, 70% done, 14 passed and none failed so far, "
        "and now it's thinking about the next step."
    )
    assert work.says("Did the tests pass?") == work.says("How's it going?"), "nobody knows"
    # And you may stop the agent, while something runs on.
    work.step(10, "b", "Lint the code").at(12, "agent.done", ok=False, text="", more=False)
    assert work.desk.work().splitlines()[0] == "It stopped a second ago."


def test_what_many_do_at_once_is_said_in_a_breath() -> None:
    def many(language: str) -> Work:
        work = Work(language).sends(0, 1, "Look at all services.")
        for n in range(6):  # its subagents, and each is at a step
            work.step(2, f"t{n}", f"Look at service {n} and list its endpoints")
            work.step(3, f"s{n}", f"Search for def handle in services/{n}", by=f"sub-{n}")
        return work

    assert many("zh").says("怎么样了？").endswith("，也在做另外 9 件事。")
    said = many("en").says("How's it going?")
    assert len(said.split()) < 60 and said.endswith("and doing 9 more things.")
    assert said.startswith("It's looking at service 0"), "its own steps first"


@pytest.mark.parametrize("language", ["en", "zh"])
def test_it_says_everything_in_both_languages(language: str) -> None:
    """The sentences that no other test here has in both."""
    said = {
        "en": {
            "how": "How's it going?",
            "does": "What is it doing?",
            "ready": "It does not know yet what to do, and waits for you to tell it.",
            "idle": "It hasn't started yet. It's waiting for you to tell it what to do.",
            "last": 'It has been deploying the site for 8 seconds. Its last line: "Uploading"',
            "begun": "It has been running the tests for a second.",
            "both": "It's deploying the site, and running the tests.",
            "far": "It's deploying the site, and running the tests, 40% done, 0 passed and 3 failed "
            "so far.",
            "which": "Did any fail?",
            "ones": "3 failed: test_a, test_b and 1 more.",
            "back": "It was held back from deploying the site, which has not run.",
            "cut": "It was stopped while running the tests.",
            "stopped": ("It stopped a second ago.", "It has stopped."),
            "waiting": "What is it waiting for?",
            "asks": "It's waiting for your answer: Shall I?",
            "waits": 'It still waits for an answer to this: "Shall I?"',
        },
        "zh": {
            "how": "怎么样了？",
            "does": "它在干嘛？",
            "ready": "它还不知道要做什么，等你转达。",
            "idle": "它还没开始，在等你告诉它要做什么。",
            "last": "正在做：发布网站，8 秒了。最后一行输出：“Uploading”",
            "begun": "正在做：跑测试，1 秒了。",
            "both": "它正在发布网站，也正在跑测试。",
            "far": "它正在发布网站，也正在跑测试，到现在完成了 40%，通过 0 个，失败 3 个。",
            "which": "有没有失败的？",
            "ones": "挂了 3 个：test_a、test_b，还有另外 1 个。",
            "back": "发布网站：被拦下了，没有执行。",
            "cut": "跑测试：中途停下了。",
            "stopped": ("它在 1 秒前停下了。", "它停下了，现在没在做什么。"),
            "waiting": "它在等什么？",
            "asks": "它在等你回答：Shall I?",
            "waits": "它还在等用户回答：“Shall I?”",
        },
    }[language]
    deploy, test = {"en": ("Deploy the site", "Run the tests"), "zh": ("发布网站", "跑测试")}[
        language
    ]
    work = Work(language)
    assert (work.desk.work(), work.says(said["how"])) == (said["ready"], said["idle"])
    work.sends(0, 1, "Deploy it.").step(1, "a", deploy).prints(9, "a", "Uploading")
    assert said["last"] in work.desk.work()
    assert work.step(10, "b", test).says(said["does"]) == said["both"]
    assert said["begun"] in work.desk.work().splitlines()
    work.prints(11, "b", percent=40, failed=3, names=["test_a", "test_b"])
    assert work.says(said["does"]) == said["far"]
    assert work.says(said["which"]) == said["ones"]
    work.prints(11, "b").at(11, "step.back", id="a").at(12, "step.stop", id="b", ok=None)
    assert work.desk.work().splitlines()[1:] == [said["back"], said["cut"]]
    work.at(20, "agent.done", ok=False, text="", more=False)
    assert (work.desk.work(), work.says(said["does"])) == said["stopped"]
    work.at(30, "agent.done", ok=True, text="Shall I?", more=False)
    assert work.says(said["does"]) == work.says(said["waiting"]) == said["asks"]
    assert said["waits"] in work.at(40, "agent.say", text="It is up.").desk.work()


def test_a_long_message_is_cut_between_words() -> None:
    work = Work().sends(0, 1, "Go.")
    work.at(9, "agent.done", ok=False, text="word " * 500, more=False)
    brief = work.desk.work()
    assert brief.startswith("It stopped a second ago.") and len(brief) < 800
    assert "word… word" in brief
    work.sends(10, 2, "Go on.")
    work.at(19, "agent.done", ok=True, text="It is done. " + "跑" * 900 + "要提交吗？", more=False)
    assert work.desk.work().endswith('跑要提交吗？"'), "its question is there"


def test_the_sheet_holds_what_went_to_the_agent_and_the_voice_s_answers_to_that() -> None:
    work = Work().at(2, "you.text", turn=1, since=1, text="Run the test")
    work.at(3, "voice.start", reply=1, turn=1).at(3, "voice.text", reply=1, text="On it.")
    work.sends(4, 1, "Run the tests.", turn=1)
    work.at(6, "voice.start", reply=2, turn=0)
    work.at(6, "voice.text", reply=2, text="It waits for you to allow it.")
    work.at(11, "voice.start", reply=3, turn=2).at(11, "voice.text", reply=3, text="Eleven")
    work.at(11.1, "you.text", turn=2, since=9, text="How is it going?")
    work.at(12, "voice.text", reply=3, text="Eleven have passed.")
    work.at(13, "words.aside", turn=2, text="How is it going?")
    work.sends(20, 2, "Skip the\nslow ones.", "key")
    assert [line.text for line in work.desk.lines] == [
        "Run the tests.",
        "On it.",
        "It waits for you to allow it.",
        "How is it going?",
        "Eleven have passed.",
        "Skip the\nslow ones.",
    ], "each line stands where it began"
    work.at(21, "voice.start", reply=4, turn=1)  # and it has yet to say something
    sheet = work.desk.sheet()
    assert sheet.startswith("You are on a call with the user while the coding agent works for them")
    assert (
        "Said so far:\nUser: Run the tests.\nYou: On it.\nUser: Skip the slow ones.\n\n"
        "The agent right now:\nIt has been working for" in sheet
    ), "the voice would give the old news and the old answer again"
    assert 'delegate "Leave the login page alone"' in sheet
    assert work.desk.say.when_asked(work.desk.answers()) in sheet
    news = work.desk.sheet(news=True)
    assert "login page" not in news and "you say" not in news, "it is not asked then"


def test_an_aside_that_the_agent_takes_on_is_your_line_as_it_stands() -> None:
    work = Work().at(2, "you.text", turn=1, since=1, text="Run the tests.")
    work.at(3, "voice.start", reply=1, turn=1)
    work.at(3, "voice.text", reply=1, text="Whenever you like.")
    work.sends(5, 1, "Run the tests.", "aside", turn=1).at(5, "words.read", id=1)
    assert [line.text for line in work.desk.lines] == ["Run the tests.", "Whenever you like."]
    assert work.desk.busy and work.desk.task[0].read


def test_a_sheet_stays_short() -> None:
    work = Work("zh")
    assert "说过的话" not in work.desk.sheet()
    work.sends(0, 1, "跑测试。", turn=1).at(1, "voice.start", reply=1, turn=1)
    work.at(1, "voice.text", reply=1, text="好。")
    assert "到目前为止说过的话：\n用户：跑测试。\n你：好。\n\n" in work.desk.sheet()
    for n in range(1, 100):
        work.sends(n, n, "跑" * 900, turn=n)
        work.at(n, "voice.start", reply=n, turn=n).at(n, "voice.text", reply=n, text="跑" * 900)
    assert len(work.desk.sheet()) < 2700
