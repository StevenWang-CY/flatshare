"""What the figures plot, read from the records under ``benchmarks/results``.

A run is one configuration measured once. A record keeps, for each run, every reply's voice-to-voice latency as the
caller heard it (``bots/turns.jsonl``) and a summary (``summary.json``), and everything here derives from those two.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from flatshare_bench.e2.report import v2v_samples
from flatshare_stats import quantiles

REPO = Path(__file__).resolve().parents[5]
RESULTS = REPO / "benchmarks" / "results"

SCREEN = "2026-10-23-e2"
"""Every configuration an operator could deploy, on one sample of the agents."""
MAIN = "2026-10-24-e2-w5"
"""The main comparison: five samples of the agents."""
CAPS = "2026-10-27-sweep"
"""Single runs of other step caps, and of a gateway's caps on the agents."""
STEPS = "2026-10-28-rounds"
"""The step cap, on five new samples, and tuned vLLM beside fewer sessions on the first three of them."""
EARLY_START = "2026-11-02-opt-rounds"
"""The four changes that start a turn early, on five new samples, and the held decodes on two more."""
RELEASE = "2026-11-08-envelope"
"""The queue and the copy, on the first three samples of STEPS."""
A100 = "2026-10-26-a100/e2"
QUEUE = "2026-12-26-queue"
TALK = "2026-12-28-talk"
"""Rehearsals of the talk, a directory each."""

MARGIN_MS = 250
"""The latency objective: the calls' p95 with the GPU to themselves, plus this."""
VOICE = {2: "w5-a1-voice", 4: "w5-a1-voice-c4", 6: "w5-a1-voice-c6"}
"""The calls alone, by the number of callers."""


def percentile(values: Iterable[float], p: int) -> float:
    return quantiles(values)[p - 1]


@dataclass(frozen=True)
class Run:
    """One run: every reply's voice-to-voice latency in ms, and the agents' tokens a second beside the calls."""

    round: str
    point: str
    replies: tuple[float, ...]
    tokens: float
    prompt_share: float
    """How much of ``tokens`` is prompt."""
    stages: dict[str, float]
    finished: int
    """The agents' requests that finished in the calls' first four minutes, over which ``tokens`` is taken."""
    agents_first: tuple[float, float]
    """The agents' time to a first token in s, at the median and at the 99th percentile."""

    @property
    def p95(self) -> float:
        return percentile(self.replies, 95)

    def late(self, objective: float) -> int:
        """How many replies took longer than ``objective``."""
        return sum(reply > objective for reply in self.replies)


def _run(path: Path) -> Run:
    summary = json.loads((path / "summary.json").read_text())
    agents = summary["background"] or {}
    window = agents.get("fixed_window") or {}
    turn = (summary.get("worker") or {}).get("waterfall") or {}
    return Run(
        path.parent.name,
        path.name,
        tuple(v2v_samples(path / "bots" / "turns.jsonl")),
        window.get("tokens_per_s", 0.0),
        agents["prompt_tokens_per_s"] / agents["tokens_per_s"] if agents else 0.0,
        {name: stage["mean"] for name, stage in turn.items() if stage.get("n")},
        window.get("requests", 0),
        tuple((agents.get("ttft_ms") or {}).get(p, 0.0) / 1000 for p in ("p50", "p99")),
    )


@cache
def runs(record: str, point: str, rounds: str = "*") -> tuple[Run, ...]:
    """Every complete run of ``point`` in the record's ``rounds``, a pattern of their directories' names."""
    found = sorted((RESULTS / record).glob(f"{rounds}/{point}/summary.json"))
    if not found:
        raise ValueError(f"{record} has no run of {point} in {rounds}")
    return tuple(_run(path.parent) for path in found)


def alone(record: str, rounds: str = "*", callers: int = 2) -> tuple[Run, ...]:
    """The runs of the calls with the GPU to themselves."""
    return runs(record, "a1-voice" if record == SCREEN else VOICE[callers], rounds)


def late_shares(record: str, found: Iterable[Run]) -> list[float]:
    """The share of late replies of each run: against its own round's calls alone, or the record's median in a round
    without them."""
    own = {run.round: run.p95 + MARGIN_MS for run in alone(record)}
    return [run.late(own.get(run.round, objective(record))) / len(run.replies) for run in found]


def pooled(found: Iterable[Run]) -> list[float]:
    """Every reply of several runs."""
    return [reply for run in found for reply in run.replies]


def objective(record: str) -> float:
    """The latency objective of a record: the calls alone at their median p95, plus the margin."""
    return statistics.median(run.p95 for run in alone(record)) + MARGIN_MS


@dataclass(frozen=True)
class Pair:
    """One round of a comparison: the share of late replies and the agents' tokens a second, without a change and with
    it, on the same sample of the agents."""

    round: str
    replies: int
    late: tuple[float, float]
    tokens: tuple[float, float]


def pairs(record: str, rounds: str, without: str, with_: str, callers: int = 2) -> list[Pair]:
    """A comparison round by round. A round's objective comes from its own calls alone."""
    allowed = {run.round: run.p95 + MARGIN_MS for run in alone(record, rounds, callers)}
    before = {run.round: run for run in runs(record, without, rounds)}
    after = {run.round: run for run in runs(record, with_, rounds)}
    return [
        Pair(
            name,
            len(after[name].replies),
            tuple(r[name].late(allowed[name]) / len(r[name].replies) for r in (before, after)),
            tuple(r[name].tokens for r in (before, after)),
        )
        for name in sorted(allowed)
        if name in before and name in after
    ]


STAGES = ("listening", "first token", "first sentence", "speech", "transport")


def stages(found: Iterable[Run]) -> dict[str, float]:
    """The mean of each stage of a turn over the replies of several runs, in ms, in the order a turn passes them."""
    found = list(found)
    weight = [len(run.replies) for run in found]

    def mean(name: str) -> float:
        return sum(n * run.stages[name] for n, run in zip(weight, found, strict=True)) / sum(weight)

    listening, token, sentence = map(
        mean, ("end_of_turn_ms", "llm_ttft_ms", "llm_first_sentence_ms")
    )
    turn, speech = mean("turn_to_first_sentence_ms"), mean("tts_first_audio_ms")
    whole = statistics.fmean(pooled(found))
    decode = sentence - token
    return dict(
        zip(
            STAGES,
            (listening, turn - decode, decode, speech, whole - listening - turn - speech),
            strict=True,
        )
    )


# The engine alone ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """A 240 s run with agents' prefill held for a reply's first ``tokens`` tokens."""

    tokens: int
    first_ms: float
    fortieth_ms: float
    agents: float


def windows() -> list[Window]:
    """The runs that sized the window, each beside closed-loop agents, with replies of 40 tokens."""
    found = []
    for path in sorted((RESULTS / "2026-10-25-window-knee").glob("w*-[0-9].out")):
        text = path.read_text()
        fortieth = re.search(r"40 tokens p50 \d+ p90 \d+ p95 (\d+)", text)
        first = re.search(r"^calls: .*TTFT p50 \d+ p90 \d+ p95 (\d+)", text, re.MULTILINE)
        agents = re.search(r"^agents: .* with ([\d,]+) prompt and", text, re.MULTILINE)
        found.append(
            Window(
                int(path.stem[1:].split("-")[0]),
                float(first[1]),
                float(fortieth[1]),
                float(agents[1].replace(",", "")),
            )
        )
    return sorted(found, key=lambda window: window.tokens)


# The agents' queue ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Order:
    """One order of the agents' queue at one number of sessions, each value over its samples."""

    sessions: int
    served: tuple[float, ...]
    """Prompt tokens a second."""
    computed: tuple[float, ...]
    """How much of the prompts was computed rather than found in a cache."""
    waited: tuple[float, ...]
    longest: tuple[float, ...]
    """The wait for a first token at the mean and at its longest, in s."""
    calls: tuple[float, ...] = ()
    """The calls' time to a first token at the 95th percentile in ms, where calls ran beside the agents."""


COLUMNS = {
    "served": "prompt_tokens_per_s",
    "computed": "computed_share",
    "waited": "ttft_mean_s",
    "longest": "ttft_max_s",
    "calls": "call_ttft_p95_ms",
}


def _orders(table: str, order: str) -> list[Order]:
    with (RESULTS / QUEUE / table).open() as file:
        rows = [row for row in csv.DictReader(file) if row["order"] == order]
    at: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        at.setdefault(int(row["sessions"]), []).append(row)
    return [
        Order(
            sessions,
            **{
                name: tuple(float(row[column]) for row in found if column in row)
                for name, column in COLUMNS.items()
            },
        )
        for sessions, found in sorted(at.items())
    ]


def simulated(order: str) -> list[Order]:
    """The queue's orders in the simulator, on the traces and the card of the evaluation."""
    return _orders("simulated.csv", order)


def measured(order: str) -> list[Order]:
    """The queue's orders on the engine, on an M5 Max."""
    return _orders("m5-max.csv", order)


TRIAL = ("opt2-env-r2", "opt2-w2g", "opt2-i5g")
"""The rounds of the evaluation's card that ran the queue's trial version beside arrival order, at 24 sessions. The first
has the calls alone, whose objective serves all three: they ran on one card within two days."""


def queue_trial(point: str) -> list[Run]:
    """A configuration's runs in those rounds."""
    return [run for rounds in TRIAL for run in runs(RELEASE, point, rounds)]


def trial_objective() -> float:
    """The latency objective of those rounds."""
    return runs(RELEASE, VOICE[2], TRIAL[0])[0].p95 + MARGIN_MS


@cache
def talks() -> dict[str, dict]:
    """The rehearsals of the talk: each one's summary, by its name."""
    found = sorted((RESULTS / TALK).glob("*/summary.json"))
    return {path.parent.name: json.loads(path.read_text()) for path in found}


def exams() -> dict[str, list[dict]]:
    """The examinations of the voice: what became of every remark, by the language."""
    return {
        language: json.loads((RESULTS / TALK / "exam" / f"{language}.json").read_text())
        for language in ("en", "zh")
    }


def moment(talk: str) -> list[tuple[str, str]]:
    """How a rehearsal went on after its beginning: what you asked, what the voice answered, what you ruled out, and
    what the agent said to that."""
    journal = (RESULTS / TALK / talk / "talk.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in journal]
    said = [event for event in events if event["event"] == "you.said"][1:3]
    answer = [
        e for e in events if e["event"] == "voice.text" and said[0]["t"] < e["t"] < said[1]["t"]
    ][-1]
    read = next(e["t"] for e in events if e["event"] == "words.read" and e["t"] > said[1]["t"])
    heeds = next(e["text"] for e in events if e["event"] == "agent.say" and e["t"] >= read)
    first = re.match(r".*?[.!?](?=\s|$)", heeds.replace("`", ""), re.DOTALL)
    return [
        ("You", said[0]["text"]),
        ("Voice", answer["text"]),
        ("You", said[1]["text"]),
        ("Agent", first[0] if first else heeds),
    ]
