"""The ``flatshare-voice`` command line: what its options set, and what it refuses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from flatshare_voice import cli
from flatshare_voice.arrivals import ArrivalsConfig
from flatshare_voice.bots import BotsConfig

BOTS = ["bots", "--corpus", "corpus", "--out", "run"]
ARRIVALS = ["arrivals", "--corpus", "corpus", "--out", "run", "--calls-per-hour", "20", "--duration", "60"]  # fmt: skip


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LIVEKIT_URL", "FLATSHARE_VOICE_STATUS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/8")
    for name in cli.CREDENTIALS:
        monkeypatch.setenv(name, name.lower())


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Path]]:
    """The configuration and the directory of each run, which is not made: one of its turns fails."""
    runs: list[tuple[Any, Path]] = []

    async def summary() -> dict[str, int]:
        return {"errors": 1}

    def run_bots(config: BotsConfig, out: Path) -> Any:
        runs.append((config, out))
        return summary()

    class Arrivals:
        def __init__(self, config: ArrivalsConfig, out: Path) -> None:
            runs.append((config, out))

        def run(self) -> Any:
            return summary()

    monkeypatch.setattr(cli, "run_bots", run_bots)
    monkeypatch.setattr(cli, "Arrivals", Arrivals)
    return runs


def bots(**changes: Any) -> BotsConfig:
    key, secret = (name.lower() for name in cli.CREDENTIALS)
    return BotsConfig("ws://127.0.0.1:17880", key, secret, Path("corpus"), **changes)


def test_bots_makes_calls_as_its_options_say(calls, capsys) -> None:
    assert cli.main(BOTS) == 3  # since a turn failed
    assert json.loads(capsys.readouterr().out) == {"errors": 1}
    cli.main(
        [*BOTS, "--url", "ws://other", "--callers", "6", "--turns", "10", "--barge-in", "0",
         "--seed", "7", "--warmup-turns", "1", "--in-order", "--save-audio"]
    )  # fmt: skip
    changed = BotsConfig(
        "ws://other", bots().api_key, bots().api_secret, Path("corpus"), callers=6, turns=10,
        barge_in=0.0, seed=7, warmup_turns=1, in_order=True, save_audio=True,
    )  # fmt: skip
    defaults = bots(callers=2, turns=20, barge_in=0.25, seed=0, warmup_turns=0)
    assert calls == [(defaults, Path("run")), (changed, Path("run"))]


def test_arrivals_makes_calls_as_its_options_say(calls, monkeypatch) -> None:
    assert cli.main(ARRIVALS) == 0  # a soak judges its turns itself
    monkeypatch.setenv("FLATSHARE_VOICE_STATUS", "/run/status.json")
    cli.main(ARRIVALS)
    # All that a soak passes (flatshare_bench's soak/load.py).
    cli.main(
        [*ARRIVALS, "--turns", "8", "--warmup-turns", "2", "--barge-in", "0.5", "--seed", "3",
         "--run", "1", "--first-call", "37", "--dispatch-timeout", "20", "--max-open", "4",
         "--worker-status", "/soak/status.json"]
    )  # fmt: skip
    status = Path("/run/user/8/flatshare/voice-worker.json")
    calling = bots(callers=1, turns=10, barge_in=0.25, seed=0, warmup_turns=1)
    defaults = ArrivalsConfig(
        calling, 20.0, 60.0, run=0, first_call=0, dispatch_timeout=15.0, max_open=8, worker_status=status
    )  # fmt: skip
    named = ArrivalsConfig(calling, 20.0, 60.0, worker_status=Path("/run/status.json"))
    changed = ArrivalsConfig(
        bots(callers=1, turns=8, barge_in=0.5, seed=3, warmup_turns=2), 20.0, 60.0, run=1,
        first_call=37, dispatch_timeout=20.0, max_open=4, worker_status=Path("/soak/status.json"),
    )  # fmt: skip
    assert [config for config, _ in calls] == [defaults, named, changed]


@pytest.mark.parametrize(
    ("command", "option", "value", "says"),
    [
        (BOTS, "--callers", "0", "callers and turns must be 1 or more"),
        (BOTS, "--callers", "two", "invalid int value: 'two'"),
        (BOTS, "--turns", "-3", "callers and turns must be 1 or more"),
        (BOTS, "--barge-in", "1.5", "barge_in is a share of the turns, from 0 to 1"),
        (BOTS, "--barge-in", "nan", "barge_in is a share of the turns, from 0 to 1"),
        (BOTS, "--warmup-turns", "-1", "warmup_turns cannot be negative"),
        (ARRIVALS, "--turns", "0", "callers and turns must be 1 or more"),
        (ARRIVALS, "--calls-per-hour", "0", "calls_per_hour must be above 0"),
        (ARRIVALS, "--duration", "-5", "duration_s must be 0 or more"),
        (ARRIVALS, "--duration", "inf", "duration_s must be 0 or more"),
        (ARRIVALS, "--run", "-1", "run and first_call cannot be negative"),
        (ARRIVALS, "--first-call", "-1", "run and first_call cannot be negative"),
        (ARRIVALS, "--dispatch-timeout", "0", "dispatch_timeout must be seconds above 0"),
        (ARRIVALS, "--dispatch-timeout", "inf", "dispatch_timeout must be seconds above 0"),
        (ARRIVALS, "--max-open", "0", "max_open must be 1 or more"),
    ],
)
def test_a_value_no_call_can_be_made_with_is_a_usage_error(
    calls, capsys, command: list[str], option: str, value: str, says: str
) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main([*command, option, value])
    assert stopped.value.code == 2 and calls == []
    assert says in capsys.readouterr().err


@pytest.mark.parametrize("command", [BOTS, ARRIVALS])
def test_a_command_names_the_credentials_it_lacks(calls, capsys, monkeypatch, command) -> None:
    key, secret = cli.CREDENTIALS
    for lacking, says in ((secret, secret), (key, f"{key} and {secret}")):
        monkeypatch.delenv(lacking)
        with pytest.raises(SystemExit) as stopped:
            cli.main(command)
        assert stopped.value.code == 2 and calls == []
        assert f"{command[0]} needs {says} in the environment" in capsys.readouterr().err
