"""What is said of the work, in both languages.

:class:`English` and :class:`Chinese` put into words what the desk knows: the facts, what to say when
you ask for them, and the news.

``rehearsal/exam.py`` measures what the voice makes of the wording. A change here is worth a run.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .cues import joined

if TYPE_CHECKING:
    from .desk import Step

ORDER = re.compile(
    r"(?!(All|Any|Final|First|Fresh|Full|Git|How|Last|New|One?|Only|Quick|Second|The|Type|Unit|Wh.*"
    r"|With)$)(Re-[a-z]|[A-Z])[a-z]+(?<![^s]s)(?<!ed)(?<!ing)"
)
"""The verb that opens an order. "Tests", "Failed", "Running" and the "Final" of a check are none."""
DOUBLES = re.compile(
    r"(?!render)((re-?(?=[^aeiou]))?[^aeiou]*[aeiou][bdgmnprt]"
    r"|begin|bootstrap|commit|debug|format|infer|screenshot|snapshot|submit|unwrap)$"
)
"""The verbs that double their last letter before "ing"."""
SECOND = re.compile(
    r"(\band|\bthen|[,;]) (?=(re-?)?(add|apply|back(?= up)|build(?= (?:the|a|it)\b)|check|commit"
    r"|compare|compute|confirm|copy|count|create|delete|deploy|execute|extract|fetch|find|fix|grep"
    r"|inspect|install|lint|list|locate|look|make|measure|migrate|move|open|prepare|print|push|read"
    r"|remove|rename|render|restart|restore|revert|run|save|scan|search|see|show|start|stop"
    r"|summarize|try|update|validate|verify|view|wait|write)\b)([a-z-]+)"
)
"""The verb of the next order in the same title. It is one of those that people use, since "tests" may
follow too, or "git push"."""


def _doing(title: str) -> str:
    """The title of a step, which is an order, as what is being done: "Run the tests" as "running the
    tests". Any other title is quoted."""
    verb, _, rest = title.partition(" ")
    if not rest or not ORDER.fullmatch(verb):
        return f'doing "{title}"'
    return f"{_ing(verb.lower())} {SECOND.sub(lambda next: f'{next[1]} {_ing(next[4])}', rest)}"


def _ing(verb: str) -> str:
    if DOUBLES.match(verb):
        verb += verb[-1]
    elif verb.endswith("e") and not verb.endswith("ee"):
        verb = verb[:-1]
    return f"{verb}ing"


def _low(title: str) -> str:
    """``title`` within a sentence. A name keeps its capitals."""
    return title[0].lower() + title[1:] if title[1:2].islower() else title


def _and(words: list[str], last: str = "and") -> str:
    return f" {last} ".join([", ".join(words[:-1]), words[-1]] if words[1:] else words)


Answers = list[tuple[str, str]]
"""What people ask about the work, in their own words, and what the voice says to that."""


def _by_answer(answers: Answers, quoted: str) -> list[tuple[list[str], str]]:
    """The questions that have the same answer, together."""
    asked: dict[str, list[str]] = {}
    for question, answer in answers:
        asked.setdefault(answer, []).append(quoted.format(question))
    return [(questions, answer) for answer, questions in asked.items()]


class English:
    def sheet(self, repo: str, said: list[tuple[bool, str]], work: str) -> str:
        lines = "\n".join(f"{'User' if yours else 'You'}: {text}" for yours, text in said)
        return "\n\n".join(
            [
                "You are on a call with the user while the coding agent works for them in the "
                f"repository {repo}.",
                *([f"Said so far:\n{lines}"] if lines else []),
                f"The agent right now:\n{work}",
                "When the user asks how it is going, they mean the agent's work. Answer from the "
                "facts above, in one sentence. When the user wants the agent to do something, to "
                "leave something alone or to stop, say that you will tell it, and pass it on with "
                "delegate, in the user's own words.",
            ]
        )

    example = (
        ' For example, when they say "Leave the login page alone", you say "Okay, I\'ll tell it" '
        'and delegate "Leave the login page alone". When they ask something that the facts do not '
        'tell, such as "What have you changed?", "Why is it so slow?" or "What is a mutex?", you say '
        '"I\'ll ask it" and delegate "Why is it so slow?".'
    )

    def time(self, s: float) -> str:
        if s >= 90:
            return f"{round(s / 60)} minutes"
        return "a second" if s < 1.5 else f"{round(s)} seconds"

    # The facts

    def ready(self) -> str:
        return "It does not know yet what to do, and waits for you to tell it."

    def working(self, ago: str) -> str:
        return f"It has been working for {ago}."

    def past(self, step: Step) -> str:
        return f"{self._ended(step, names=True)}."

    def _ended(self, step: Step, *, names: bool = False) -> str:
        """A step that has ended, and what it came to, with the ``names`` of the tests that failed."""
        if step.state == "back":
            return f"It was held back from {_doing(step.title)}, which has not run"
        if step.ok is None:
            return f"It was stopped while {_doing(step.title)}{self._far(step)}"
        came = ""
        if step.failed:
            which = self._which(step) if names else ""
            came = f", but {step.failed} failed{which} and {step.passed} passed"
        elif not step.ok:
            came = ", but that failed"
        elif step.passed:
            came = f", and {'it' if step.passed == 1 else f'all {step.passed}'} passed"
        return f"It has finished {_doing(step.title)}{came}"

    def _which(self, step: Step) -> str:
        return f" ({', '.join(step.names)})" if step.names else ""

    def runs(self, step: Step, ago: str) -> str:
        far = self._far(step)
        last = f' Its last line: "{step.last}"' if step.last and not far else ""
        return f"It has been {_doing(step.title)} for {ago}{far}{self._which(step)}.{last}"

    def _far(self, step: Step) -> str:
        parts = [f"{step.percent}% done"] if step.percent is not None and step.percent < 100 else []
        if step.passed or step.failed:
            parts.append(f"{step.passed} passed and {step.failed or 'none'} failed")
        return f", {', '.join(parts)} so far" if parts else ""

    def held(self, title: str) -> str:
        """A call that waits for your permission."""
        first = "the user has to allow that on the screen first"
        return f"It has not started {_doing(title)} yet: {first}."

    def paused(self, title: str) -> str:
        return f"It has not started {_doing(title)}. It is waiting for the user to finish speaking."

    def finished(self, ok: bool, ago: str, text: str, *, more: bool) -> str:
        """Its turn has ended. If there is ``more``, as something that it has started runs on, it waits:
        told that the agent had finished, the voice said the same of the tests."""
        if ok and more:
            return "It waits." + (f" {self.remark(ago, text)}" if text else "")
        how = "finished" if ok else "stopped"
        return f"It {how} {ago} ago." + (f' Its last message: "{text}"' if text else "")

    def remark(self, ago: str, text: str) -> str:
        return f'It wrote {ago} ago: "{text}"'

    def asked(self, question: str) -> str:
        """A question from before its last message."""
        return f'It still waits for an answer to this: "{question}"'

    def told(self, text: str, read: bool) -> str:
        return f'The user told it: "{text}" ' + ("It knows." if read else "It has yet to read it.")

    # What to say

    def now(
        self, runs: list[Step], needs: list[str], more: int = 0, *, paused: tuple[str, ...] = ()
    ) -> str:
        """What it does at this moment, as the voice says it to you."""
        does = [f"{_doing(step.title)}{self._far(step)}" for step in runs]
        does += [f"doing {more} more things"] if more > 0 else []
        does += map(self._waits, needs)
        does += [f"waiting for you to finish speaking before {_doing(title)}" for title in paused]
        return f"it's {', and '.join(does) or 'thinking about the next step'}"

    def _waits(self, title: str) -> str:
        return f"waiting for you to allow this on the screen: {_low(title)}"

    def answers(self, now: str, came: Step | None, tested: Step | None, *, waits: bool) -> Answers:
        """What the last step ``came`` to belongs to how it is going. ``tested`` is the last step that
        has run tests. It may be you for whom it ``waits``."""
        how = f"{self._ended(came)}, and now {now}." if came else f"{now}."
        return self._whole(
            ("How's it going?", how),
            ("What is it doing?", f"{now}."),
            *([("What is it waiting for?", f"{now}.")] if waits else []),
            ("Is it done?", f"not yet, {now}."),
            *self._tests(tested, f", and now {now}"),
        )

    def _tests(self, step: Step | None, now: str = "") -> Answers:
        """Most questions about the tests have one answer, which is true however you ask. It names the
        run, which may have been of a few tests only."""
        if step is None:
            return []
        again = ""
        if step.state == "runs":
            how = passed = f"it's {_doing(step.title)}{self._far(step)}."
        else:
            how = passed = f"{self._ended(step)}{now}."
            again = now if "test" in now else ""  # the next run, which has counted none yet
            if step.failed:
                passed = f"no, {step.failed} failed and {step.passed} passed{again}."
        failed = how
        if step.names:
            others = step.failed - len(step.names)
            names = step.names + ([f"{others} more"] if others > 0 else [])
            failed = f"{step.failed} failed: {_and(names)}{again}."
        return [
            ("How are the tests?", how),
            ("Have the tests finished?", how),
            ("Did the tests pass?", passed),
            ("Did any fail?", failed),
        ]

    def idle(self) -> Answers:
        waits = "it hasn't started yet. It's waiting for you to tell it what to do."
        return self._whole(("How's it going?", waits))

    def over(self, ok: bool, asked: str, first: str, behind: str, tested: Step | None) -> Answers:
        """Its work is over, and may have ended with a question. ``first`` says what came out, in its own
        words. ``behind`` it something may go on, such as a server."""
        rests = f"it has {'finished' if ok else 'stopped'}"
        rests += f", and in the background {behind}." if behind else "."
        does = f"it's waiting for your answer: {asked}" if asked else rests
        of_tests = re.search(r"\btests?\b", first, re.IGNORECASE)
        tests = [("How are the tests?", first)] if of_tests else []
        return self._whole(
            ("How's it going?", does if asked else joined(does, first)),
            ("What is it doing?", does),
            *([("What is it waiting for?", does)] if asked else []),
            ("Is it done?", does),
            *(self._tests(tested) or tests),
        )

    def _whole(self, *answers: tuple[str, str]) -> Answers:
        """The answers begin small, as they may stand in the middle of a sentence. Here none does."""
        return [(asked, f"{answer[0].upper()}{answer[1:]}") for asked, answer in answers]

    def when_asked(self, answers: Answers) -> str:
        """The answers, as the sheet has them."""
        return " ".join(
            f'When the user asks {_and(asked, "or")}, you say "{answer}"'
            for asked, answer in _by_answer(answers, '"{}"')
        )

    # The news

    def needs(self, title: str) -> str:
        """It needs your permission. The voice says this word for word (:data:`.voice.SAY`)."""
        return f"It's {self._waits(title)}."

    def puts(self, question: str, first: str) -> str:
        """Its message ends with a question, and is not to be said as it is: the first sentence, and the
        question on a line of its own (:func:`.voice.teach`). Of all of it the voice told only the
        beginning."""
        if not first:
            return f"It asks the user:\n{question}"
        return (
            f"{first}\nIt has a question for the user. Say in one sentence what came out, and then "
            f"ask them:\n{question}"
        )


class Chinese:
    def sheet(self, repo: str, said: list[tuple[bool, str]], work: str) -> str:
        lines = "\n".join(f"{'用户' if yours else '你'}：{text}" for yours, text in said)
        return "\n\n".join(
            [
                f"你正在和用户通话，编程智能体此时在 {repo} 仓库里替用户干活。",
                *([f"到目前为止说过的话：\n{lines}"] if lines else []),
                f"智能体此刻的情况：\n{work}",
                "用户问进度时，问的就是智能体的工作。只根据上面的事实，用一句话直接回答，不转达。"
                "用户想让智能体做什么、别动什么、停下什么，就说你会告诉它，"
                "并用 delegate 转达，用他的原话。",
            ]
        )

    example = (
        "比如用户说“先别改登录页”，你说“好，我告诉它”，并用 delegate 转达“先别改登录页”。"
        "用户问的事实里没有，比如“为什么这么慢”或“什么是死锁”，你说“我问问它”，"
        "并用 delegate 转达“为什么这么慢”。"
    )

    def time(self, s: float) -> str:
        return f"{max(1, round(s))} 秒" if s < 90 else f"{round(s / 60)} 分钟"

    def ready(self) -> str:
        return "它还不知道要做什么，等你转达。"

    def working(self, ago: str) -> str:
        return f"它干了 {ago}了。"

    def past(self, step: Step) -> str:
        return f"{self._ended(step, names=True)}。"

    def _ended(self, step: Step, *, names: bool = False) -> str:
        if step.state == "back":
            return f"{step.title}：被拦下了，没有执行"
        if step.ok is None:
            return f"{step.title}：中途停下了{self._far(step)}"
        # 跑后端测试 gives 后端测试跑完了. It names the run, as another one may have failed.
        ran = re.sub("^跑(一[下遍])? ?(.*)：", r"\2", f"{step.title}：跑完了")
        if step.failed:
            which = self._which(step) if names else ""
            return f"{ran}，失败了 {step.failed} 个{which}，通过 {step.passed} 个"
        if not step.ok:
            return f"{step.title}：失败了"
        if step.passed:
            return f"{ran}，{'过了' if step.passed == 1 else f'{step.passed} 个全过了'}"
        return f"{step.title}：好了"

    def _which(self, step: Step) -> str:
        return f"（{'、'.join(step.names)}）" if step.names else ""

    def runs(self, step: Step, ago: str) -> str:
        far = self._far(step)
        last = f"最后一行输出：“{step.last}”" if step.last and not far else ""
        return f"正在做：{step.title}，{ago}了{far}{self._which(step)}。{last}"

    def _far(self, step: Step) -> str:
        parts = (
            [f"完成了 {step.percent}%"] if step.percent is not None and step.percent < 100 else []
        )
        if step.passed or step.failed:
            parts += [f"通过 {step.passed} 个", f"失败 {step.failed} 个"]
        return f"，到现在{'，'.join(parts)}" if parts else ""

    def held(self, title: str) -> str:
        return f"{title}：还没有做，用户要先在屏幕上批准。"

    def paused(self, title: str) -> str:
        return f"它还没开始{title}，正在等用户说完。"

    def finished(self, ok: bool, ago: str, text: str, *, more: bool) -> str:
        if ok and more:
            return "它在等着。" + (self.remark(ago, text) if text else "")
        how = "做完了" if ok else "停下了"
        return f"它在 {ago}前{how}。" + (f"它最后说：“{text}”" if text else "")

    def remark(self, ago: str, text: str) -> str:
        return f"它在 {ago}前写道：“{text}”"

    def asked(self, question: str) -> str:
        return f"它还在等用户回答：“{question}”"

    def told(self, text: str, read: bool) -> str:
        return f"用户告诉过它：“{text}”" + ("它已经知道了。" if read else "它还没读到。")

    def now(
        self, runs: list[Step], needs: list[str], more: int = 0, *, paused: tuple[str, ...] = ()
    ) -> str:
        does = [f"正在{step.title}{self._far(step)}" for step in runs]
        does += [f"在做另外 {more} 件事"] if more > 0 else []
        does += map(self._waits, needs)
        does += [f"在等你说完，还没开始{title}" for title in paused]
        return f"它{'，也'.join(does) or '在想下一步怎么做'}"

    def _waits(self, title: str) -> str:
        return f"在等你在屏幕上批准：{title}"

    def answers(self, now: str, came: Step | None, tested: Step | None, *, waits: bool) -> Answers:
        how = f"{self._ended(came)}，现在{now}。" if came else f"{now}。"
        return [
            ("怎么样了？", how),
            ("它在干嘛？", f"{now}。"),
            *([("它在等什么？", f"{now}。")] if waits else []),
            ("做完没有？", f"还没有，{now}。"),
            *self._tests(tested, f"，现在{now}"),
        ]

    def _tests(self, step: Step | None, now: str = "") -> Answers:
        if step is None:
            return []
        again = ""
        if step.state == "runs":
            how = passed = f"它正在{step.title}{self._far(step)}。"
        else:
            how = passed = f"{self._ended(step)}{now}。"
            again = now if "测" in now else ""
            if step.failed:
                passed = f"失败了 {step.failed} 个，通过 {step.passed} 个{again}。"
        failed = how
        if step.names:
            others = step.failed - len(step.names)
            names = "、".join(step.names) + (f"，还有另外 {others} 个" if others > 0 else "")
            failed = f"挂了 {step.failed} 个：{names}{again}。"
        return [
            ("测试怎么样？", how),
            ("跑完没有？", how),
            ("测试过了没有？", passed),
            ("有没有失败的？", failed),
        ]

    def idle(self) -> Answers:
        return [("怎么样了？", "它还没开始，在等你告诉它要做什么。")]

    def over(self, ok: bool, asked: str, first: str, behind: str, tested: Step | None) -> Answers:
        done = "它做完了" if ok else "它停下了"
        rests = f"{done}，后台里{behind}。" if behind else f"{done}，现在没在做什么。"
        does = f"它在等你回答：{asked}" if asked else rests
        tests = [("测试怎么样？", first)] if re.search("测试(?!环境)", first) else []
        return [
            ("怎么样了？", does if asked or not first else f"{done}。{first}"),
            ("它在干嘛？", does),
            *([("它在等什么？", does)] if asked else []),
            ("做完没有？", does),
            *(self._tests(tested) or tests),
        ]

    def when_asked(self, answers: Answers) -> str:
        return "".join(
            f"用户问{''.join(asked)}，你说“{answer}”"
            for asked, answer in _by_answer(answers, "“{}”")
        )

    def needs(self, title: str) -> str:
        return f"它{self._waits(title)}。"

    def puts(self, question: str, first: str) -> str:
        if not first:
            return f"它问用户：\n{question}"
        return f"{first}\n它有话要问用户。用一句话说结果，再问用户：\n{question}"


PHRASES: dict[str, English | Chinese] = {"en": English(), "zh": Chinese()}
