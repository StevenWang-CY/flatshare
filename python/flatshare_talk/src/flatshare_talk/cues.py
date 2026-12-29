"""What words tell by themselves, whatever a model makes of them.

Of what the agent writes: its sentences, the question at the end, and whether it can be said as it is. Of
what the voice says: whether it has put that question to you. Of what you say, in English, in Chinese or
in the two mixed: an order to stop, and a mere "okay".
"""

from __future__ import annotations

import itertools
import re

ASKS = ("?", "？")
"""How a question ends."""
BRIEF = 250
"""The letters that the voice says in 16 seconds or so."""


def sentences(text: str) -> list[str]:
    """Those of ``text``. The dot in ``shop.db`` ends none, and nor does anything in code or an address."""
    found = re.findall(r"(?:`[^`\n]*`|[^.!?。！？\n]|[.?](?=[\w:.]))+[.!?。！？]*", text)
    return [said.strip() for said in found if re.search(r"\w", said)]


def question(text: str) -> str:
    """What the agent asks you at the end of ``text``, if it does. One sentence may follow it."""
    said = sentences(text.rstrip().rpartition("\n\n")[2])
    if said and not said[-1].endswith(ASKS):
        said.pop()
    asked = itertools.takewhile(lambda sentence: sentence.endswith(ASKS), reversed(said))
    return joined(*reversed([*asked]))


def joined(*said: str) -> str:
    """One after the other. A Chinese sentence needs no space after it."""
    return re.sub(r"(?<=[。！？]) ", "", " ".join(filter(None, said)))


def brief(text: str) -> bool:
    """Whether the voice can say ``text`` as it is written: a few sentences on one line, with no address
    or data in them. A Chinese letter takes as long to say as four others."""
    letters = len(text) + 3 * len(re.findall(r"[\u4e00-\u9fff]", text))
    return letters <= BRIEF and not re.search(r"\n|://|[{}]", text)


def puts(text: str, asks: str) -> bool:
    """Whether ``text`` puts a question to you, or tells you that somebody asks what ``asks`` does: most
    of its letters come after the verb, as in "It asks whether to push the branch"."""
    if any(mark in text for mark in ASKS):
        return True
    _, *told = re.split(r"\bask(?:s|ing)?\b|问(?!题)", text, maxsplit=1)
    of = _threes(asks)
    return 2 * len(of & _threes("".join(told))) > len(of)


def _threes(text: str) -> set[str]:
    """Every three letters that follow each other."""
    letters = re.sub(r"\W", "", text.casefold())
    return {letters[i : i + 3] for i in range(len(letters) - 2)}


STOP = "(stop|cancel|abort|halt|quit)"
WELL = "(actually|again|and|but|claude|hey|just|no|now|oh|ok|okay|please|so|sure|wait|yes)"
YOU = (
    "((can|could|would) you|you (can|(have|need) to)|let's|i said"
    "|(i|we) (need|want) (you|claude|the agent) to|tell (it|them|claude|the agent) to)"
)
ALL = (
    "(a|again|all|are|at|claude|doing|everything|for|here|immediately|it|me|minute|moment|now|of|okay"
    "|on|once|please|right|second|that|the (agent|work)|them|there|this|what|whatever|working|you"
    "|you're)"
)
"""What people say around the verb, in this order. With any other word the order names one thing that is
to stop, as in "stop the tests", or is none, as in "no need to stop"."""
BARE = re.compile(rf"({WELL}\s+)*({YOU}\s+({WELL}\s+)*)?{STOP}(\s+({ALL}|{STOP}))*")
BEFORE = re.compile(
    rf"(({WELL}|{ALL}|enough|hang|hold|is|mind|never|not|one|sorry|that's|uh|um|whoa|wrong)\s+)*"
)
"""What people say before it: "that's enough"."""
STOP_ZH = "(停止|暂停|停|取消|中止|终止|打住)"
SMALL_ZH = (
    "(好|行|那|先|就|还是|快|请|麻烦|帮我|给我|你|它们?|让|叫|直接|全部?|所有的?|一切|都|赶紧|赶快"
    "|马上|立刻|立即|现在|把|智能体|claude|工作|一下|一停|下来|[掉了吧啊住下手])"
)
"""In Chinese they may come in any order."""
STOPPED_ZH = rf"它|(?!.*(吧|把|先|给我)).*{STOP_ZH}.*了"
"""它 in front of the verb, or 了 behind it, mostly makes a report of it, as in 它停了. 停了吧 and 把它停了
are orders."""
BARE_ZH = re.compile(rf"(?!{STOPPED_ZH}){SMALL_ZH}*(({STOP_ZH}|{STOP}){SMALL_ZH}*)+")
BEFORE_ZH = re.compile(rf"({SMALL_ZH}|别\w{{0,2}}|不要|这个|那个|[不对是等错算够哎喂嘿嗯])+")


def stops(text: str) -> bool:
    """Whether you want everything to stop. The order comes first in a sentence of yours, and it names
    nothing. To stop one thing, or to stop when something has happened, is for the agent."""
    for sentence in sentences(text.casefold().replace("\u2019", "'")):
        for clause, mark in re.findall(r"((?:[\w\s']|\.(?=\w))+)([^\w\s']*)", sentence):
            words, joined = " ".join(clause.split()), "".join(clause.split())
            if BARE.fullmatch(words) or BARE_ZH.fullmatch(joined):
                if mark[:1] in ".,!;:…，。！；：—":  # it is no question, and not in quotes
                    return True
                break
            if not (BEFORE.fullmatch(f"{words} ") or BEFORE_ZH.fullmatch(joined)):
                break
    return False


def of_stopping(text: str) -> bool:
    """Whether that is about something that stops."""
    verb = r"(?<![a-z])(stop(ping)?|cancel(l?ing)?|abort(ing)?|halt|quit)(?![a-z])"
    return re.search(f"{verb}|{STOP_ZH}", text.casefold()) is not None


THANKS = (
    "(?<![a-z])(ah|cool|fine|good|got|great|it|much|nice|oh|perfect|so|thanks?|very|well|you)(?![a-z])"
    "|谢[你您]?|多谢|辛苦|不错|太好|知道|收到|了|啊"
)
NODS = (
    "(?<![a-z])(alright|[hm]+|huh|i|ok|okay|right|see|sure|uh|yeah|yep|yes)(?![a-z])"
    "|嗯|唔|哦|噢|好|的|行|对|是|吧|明白|可以|没事"
)
"""The words of a mere "great, thank you", and of a mere "okay"."""


def nods(text: str, *, waits: bool) -> bool:
    """Whether that is for nobody, as a mere "thanks" always is. A mere "yes" is too while the agent works
    or ``waits`` for you. Otherwise it may be about its last message. A "right?" wants an answer."""
    if text.endswith(ASKS):
        return False
    words = f"{THANKS}|{NODS}" if waits else THANKS
    return re.fullmatch(rf"(\W*({words}))+\W*", text, re.IGNORECASE) is not None
