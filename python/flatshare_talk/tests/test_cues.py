"""What words tell by themselves."""

from __future__ import annotations

import pytest

from flatshare_talk.cues import brief, nods, of_stopping, puts, question, stops


@pytest.mark.parametrize(
    "text",
    [
        "Stop.",
        "Wait, stop.",
        "Stop it right now!",
        "Okay, stop everything.",
        "Could you stop for a moment, please.",
        "I want you to stop, please.",
        "You need to stop working on that.",
        "This is wrong, stop!",
        "Never mind, cancel that.",
        "I said stop.",
        "Tell Claude to stop.",
        "Cancel that.",
        "No, no, abort.",
        "Stop stop stop!",
        "You\u2019re doing it again, stop.",
        "先停一下。",
        "停停停！",
        "全部停止。",
        "快让它停下来。",
        "算了，取消吧。",
        "停了吧。",
        "把它停了。",
        "先 stop 一下。",
        "麻烦 Claude 立即停下。",
        # Whatever comes after it is for the agent, and small talk may come before it.
        "Stop, don't touch the database.",
        "Stop! Why are you deleting that?",
        "That is the production database! Stop!",
        "That's enough, stop now.",
        "No, that's wrong. Cancel it.",
        "Hey Claude, stop.",
        "Hold on, stop what you are doing.",
        "Stop, okay?",
        "停，别动数据库。",
        "不对，停！",
        "等一下，先停。",
        "别弄了，让它们全停下。",
        "别删，停！",
        "够了，都给我停下来。",
        "那是生产库！快停下！",
    ],
)
def test_an_order_to_stop_that_names_nothing_is_for_everything(text: str) -> None:
    assert stops(text)


@pytest.mark.parametrize(
    "text",
    [
        "Stop the tests.",
        "No, tell it to stop the server.",
        "Stop using tabs.",
        "Stop when all tests pass.",
        "When all tests pass, stop.",
        "If a test fails, stop.",
        "Run the tests. If one fails, stop.",
        "If it takes more than five minutes, cancel it.",
        "Finish this file, and then stop.",
        "Finish this file. Then stop.",
        "No need to stop.",
        "It's fine, no need to stop.",
        "Leave the server alone, it will stop.",
        "It will stop.",
        "I'll stop here.",
        "You should never stop.",
        "Add three buttons: start, stop, cancel.",
        'Rename the button "Stop" to "Cancel".',
        '"Stop" is the wrong label.',
        "Stop-gap or not, leave it.",
        "stop.sh is missing the shebang.",
        "stop.sh 没有执行权限。",
        "The page keeps reloading. I want it to stop.",
        "Leave the server running. I can stop it.",
        "That would stop it.",
        "You said it would stop.",
        "Stop at the first failure.",
        "Stop asking.",
        "Can you stop?",
        "Don't stop.",
        "Don't push anything until I've looked at it.",
        "Make the cancel button red.",
        "Rename abort to close.",
        "It stopped at eighty percent.",
        "Did you stop?",
        "把测试停掉。",
        "先跑测试，数据库迁移停掉。",
        "先别停。",
        "它停不下来。",
        "它停了。",
        "它停了吗？",
        "停了，但是端口没有释放。",
        "我把它停了，端口现在空着。",
        "它先停了。",
        "动画一直在转。我想让它停下来。",
        "把这个停掉。",
        "服务器挂过两次。现在停了。",
        "如果有测试挂了，就停下来。",
        "跑完测试，就停。",
        "跑完这个就停。",
        "先跑测试，然后停。",
        "不用停。",
        "没事，不用停。",
        "没让你停。",
        "加三个按钮：开始、暂停、停止。",
        "按钮改成“取消”。",
        "算了，还是先跑测试吧。",
        "算了吧。",
        "Never mind.",
        "你要停吗",
        "停车场那个页面也改一下。",
        "给取消订单加个测试。",
        "总价重新计算了一遍。",
        "先别动数据库。",
        "",
    ],
)
def test_any_other_word_about_stopping_is_for_the_agent_to_read(text: str) -> None:
    assert not stops(text)


@pytest.mark.parametrize(
    ("text", "of_that"),
    [
        ("Okay, stopping.", True),
        ("I\u2019ll stop it.", True),
        ("好，我停下了。", True),
        ("好，先 stop。", True),
        ("Stop the tests.", True),
        ("把测试停掉。", True),
        ("Okay.", False),
        ("The login page has a stopper.", False),
        ("It has stopped.", False),
        ("它还在跑测试。", False),
    ],
)
def test_words_may_be_about_something_that_stops(text: str, of_that: bool) -> None:
    assert of_stopping(text) is of_that


@pytest.mark.parametrize(
    ("text", "while_it_waits", "otherwise"),
    [
        ("Mm-hmm.", True, False),
        ("Yes.", True, False),
        ("Okay, got it. Thank you!", True, False),
        ("Great, thank you!", True, True),
        ("Okay, 谢谢", True, False),
        ("Okay, do it.", False, False),
        ("No.", False, False),
        ("Right?", False, False),
        ("嗯嗯。", True, False),
        ("好的，知道了，谢谢！", True, False),
        ("谢谢啊。", True, True),
        ("谢谢你。", True, True),
        ("好，跑吧。", False, False),
        ("不行。", False, False),
        ("。", False, False),
        ("", False, False),
    ],
)
def test_a_nod_says_nothing_else_and_may_be_an_answer_when_the_agent_has_finished(
    text: str, while_it_waits: bool, otherwise: bool
) -> None:
    assert (nods(text, waits=True), nods(text, waits=False)) == (while_it_waits, otherwise)


@pytest.mark.parametrize(
    ("text", "asked"),
    [
        ("It is done. Shall I push v1.2 of `shop.db`?", "Shall I push v1.2 of `shop.db`?"),
        ("It is done.\n\nWhich one? Or both? I would take both.", "Which one? Or both?"),
        ("Pick one:\n\n- Push it?\n- Or wait?\n", "- Push it? - Or wait?"),
        ("跑完了。要提交吗？选好了告诉我。", "要提交吗？"),
        ("Why did it fail? A column was missing. I have added it.", ""),
        ("Shall I push it?\n\nThe branch is new.", ""),
        ("It is done.", ""),
        ("The field is optional now, `email?: string`.", ""),
        ("It returns `ok ? 1 : 2`.", ""),
        ("It is done. See http://localhost:3000/login?next=/cart", ""),
        ("?", ""),
        ("", ""),
    ],
)
def test_a_message_may_end_with_a_question(text: str, asked: str) -> None:
    assert question(text) == asked


COMMIT = "Do you want me to commit it, or leave it uncommitted for you to review?"
MIGRATE = "Should I run the migration on `shop.db`?"
KEEP = "要不要把 `shop.db` 的这次迁移提交到 main，还是先留着你先看？"


@pytest.mark.parametrize(
    ("text", "asks", "has"),
    [
        ("All pass. Shall it commit them?", COMMIT, True),
        ("So I'm asking you whether to commit it or leave it uncommitted.", COMMIT, True),
        ("都过了。它还问要不要把数据库的这次迁移提交到 main，还是先留着让你看。", KEEP, True),
        ("It has a question for you, and the details are on screen.", COMMIT, False),
        ("The two tests need the migration on shop.db, so I haven't run it.", MIGRATE, False),
        ("I ask you to look at the screen.", MIGRATE, False),
        (
            "You asked me to leave the database alone.",
            "Shall I migrate, or leave the database alone?",
            False,
        ),
        (
            "It tested whether the cart works with the new config.",
            "Shall I use the new config for the cart?",
            False,
        ),
        ("两个没过，是同一个原因，细节在屏幕上。", KEEP, False),
        ("有两个问题，都是因为没有应用第二个迁移。", "要我应用第二个迁移吗？", False),
        ("", MIGRATE, False),
    ],
)
def test_the_voice_may_put_a_question_in_other_words(text: str, asks: str, has: bool) -> None:
    assert puts(text, asks) is has


@pytest.mark.parametrize(
    ("text", "can_be_said"),
    [
        ("Yes. `make test` takes 20 seconds, since each test sleeps for one.", True),
        ("x" * 250, True),
        ("x" * 251, False),
        ("测" * 62, True),
        ("测" * 63, False),
        ("All pass.\n- Nothing else has changed.", False),
        ("It is at https://example.com/pull/12.", False),
        ('API Error: 529 {"type": "overloaded_error"}', False),
    ],
)
def test_a_few_sentences_are_said_as_they_are_written(text: str, can_be_said: bool) -> None:
    assert brief(text) is can_be_said
