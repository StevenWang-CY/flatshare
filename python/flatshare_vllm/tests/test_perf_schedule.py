"""The scheduling-cost check (perf_schedule.py): its states hold on vLLM's scheduler, and it fails what costs more."""

import json
from pathlib import Path

import perf_schedule
import pytest

BASELINE = Path(__file__).resolve().parents[3] / "benchmarks/perf/make-room-schedule.json"


def test_the_baseline_has_every_state() -> None:
    cells = json.loads(BASELINE.read_text())["cells"]
    assert list(cells) == list(perf_schedule.STATES)


def test_a_state_fails_past_the_tolerance_of_either_ratio() -> None:
    before = {"A16": {"stock_us": 100.0, "off_us": 100.0, "on_us": 120.0}}

    def costlier(**now: float) -> set[str]:
        return set(perf_schedule.costlier({"A16": before["A16"] | now}, before))

    assert costlier(on_us=131.0) == set()
    assert costlier(on_us=133.0) == {"A16"}
    assert costlier(off_us=111.0, on_us=133.2) == {"A16"}  # off over vLLM, on over off unchanged
    assert costlier(stock_us=200.0, off_us=200.0, on_us=240.0) == set()  # a slower machine


def test_a_cell_pairs_the_configurations_of_a_round() -> None:
    costs = [{"stock": 100, "off": 100, "on": 150}, {"stock": 200, "off": 200, "on": 300}] * 2
    assert perf_schedule.cell(costs) == {"stock_us": 150.0, "off_us": 150.0, "on_us": 225.0}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("vllm.v1.core.sched.scheduler")
    from conftest import write_model

    out = tmp_path_factory.mktemp("perf")
    build = perf_schedule.load(perf_schedule.HERE.parent / "src/flatshare_vllm/build.py")
    module = perf_schedule.load(build.build("make-room", out, source_tree=True))
    write_model(out, max_position_embeddings=perf_schedule.MAX_MODEL_LEN)
    return module, str(out)


@pytest.mark.parametrize("key", [k for k in perf_schedule.STATES if "256" not in k])
def test_each_state_holds_while_it_is_timed(built, key: str, monkeypatch) -> None:
    module, model = built
    monkeypatch.setattr(perf_schedule, "TRIALS", 2)
    assert set(perf_schedule.measure(module, model, key)) == {"stock", "off", "on"}
