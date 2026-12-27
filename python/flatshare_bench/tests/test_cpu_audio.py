"""The numbers that the CPU speech record (benchmarks/results/2026-10-27-cpu-audio) gives are those of its README."""

from __future__ import annotations

import json
import statistics

from hosts import REPO

RECORD = REPO / "benchmarks" / "results" / "2026-10-27-cpu-audio"


def _rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (RECORD / name).read_text().splitlines()]


def _p(values: list[float], q: int) -> float:
    return statistics.quantiles(sorted(values), n=100, method="inclusive")[q - 1]


def test_the_records_table() -> None:
    tts = _rows("tts.jsonl")
    found = {}
    for c in (1, 2, 4):
        s = [r for r in tts if r["concurrency"] == c]
        first = [r["first_audio_ms"] for r in s]
        rtf = statistics.median(r["total_ms"] / 1000 / r["audio_s"] for r in s)
        found[c] = [round(_p(first, 50)), round(_p(first, 95)), round(rtf, 2)]
        for name in ("stt-t8.jsonl", "stt-t4.jsonl"):
            ms = [r["transcript_ms"] for r in _rows(name) if r["concurrency"] == c]
            found[c] += [round(_p(ms, 50)), round(_p(ms, 95))]
    assert found == {
        1: [991, 1347, 0.42, 9045, 9220, 16347, 16461],
        2: [2736, 4420, 0.75, 18299, 20873, 18259, 18722],
        4: [3988, 7353, 1.28, 30505, 33655, 31100, 34411],
    }
    for name in ("stt-t8.jsonl", "stt-t4.jsonl"):
        rows = _rows(name)
        assert len(rows) == 60
        wer = sum(r["errors"] for r in rows) / sum(r["words"] for r in rows)
        assert f"{wer:.1%}" == "3.8%"
        assert round(statistics.median(r["audio_s"] for r in rows), 2) == 2.76
