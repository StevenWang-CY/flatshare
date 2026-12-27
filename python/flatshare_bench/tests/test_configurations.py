"""The evaluation's configurations and campaigns (benchmarks/e2 and benchmarks/a100): each loads and is measured by a
campaign, Flatshare's parts are added one at a time, and the last of them is what the service runs."""

from __future__ import annotations

import itertools
import re
from dataclasses import replace
from pathlib import Path

import pytest

from flatshare_bench.e2.arm import Arm, flag_values, load_arm

REPO = Path(__file__).resolve().parents[3]
E2 = REPO / "benchmarks" / "e2"
A100 = REPO / "benchmarks" / "a100"
VARIANTS = REPO / "deploy" / "phastform" / "variants"
CAMPAIGNS = sorted([*E2.glob("campaigns/*.campaign"), *A100.glob("campaigns/*.campaign")])


def lines(campaign: Path) -> list[Path]:
    """The configurations a campaign file lists, as campaign.sh reads them."""
    found = (line.split("#")[0].strip() for line in campaign.read_text().splitlines())
    return [(campaign.parent / line).resolve() for line in found if line]


def arm(name: str) -> Arm:
    return load_arm(E2 / "arms" / f"{name}.toml")


def switches(name: str) -> dict[str, str]:
    """The flags of a configuration's engine, over those of its variant's drop-in."""
    engine = arm(name).engine
    flags = {} if engine.variant == "frozen" else drop_in(engine.variant)
    return flags | flag_values(engine.flags)


def drop_in(variant: str) -> dict[str, str]:
    """The engine flags of a variant's drop-in, without the config file and the socket."""
    text = (VARIANTS / variant / "flatshare-engine.conf").read_text()
    command = re.findall(r"^ExecStart=(.+)$", text, re.M)[-1]
    flags = command.partition("engine.yaml ")[2].partition(" --uds")[0]
    return flag_values(flags.split())


@pytest.mark.parametrize("campaign", CAMPAIGNS, ids=lambda p: f"{p.parents[1].name}-{p.stem}")
def test_a_campaign_lists_configurations_that_load(campaign: Path) -> None:
    listed = lines(campaign)
    assert len(listed) == len(set(listed)) > 1
    for path in listed:
        variant = load_arm(path).engine.variant
        assert variant == "frozen" or (VARIANTS / variant).is_dir(), path.name


def test_every_configuration_is_in_a_campaign() -> None:
    listed = {path for campaign in CAMPAIGNS for path in lines(campaign)}
    assert listed == {path.resolve() for root in (E2, A100) for path in root.glob("arms/*.toml")}


def test_each_part_of_flatshare_is_added_to_the_configuration_before_it() -> None:
    parts = [path.stem for path in lines(E2 / "campaigns" / "parts.campaign")]
    assert parts[:2] == ["calls-alone", "vllm-tuned"] and parts[-1] == "flatshare"
    for before, after in itertools.pairwise(parts[3:]):
        kept = switches(before).items() - switches(after).items()
        # Only the scheduler's class changes: the serving one starts late planning, the queue and the faster loads.
        assert {flag for flag, _ in kept} <= {"--scheduler-cls"}, (before, after, kept)
        assert switches(after) != switches(before)
        assert arm(before).agents == arm(after).agents


def test_flatshare_is_what_the_service_runs() -> None:
    assert switches("flatshare") == drop_in("make-room-serve")


@pytest.mark.parametrize("path", sorted(E2.glob("arms/*-[0-9]*-*.toml")), ids=lambda p: p.stem)
def test_a_configuration_with_another_load_changes_only_the_load(path: Path) -> None:
    if not (found := re.fullmatch(r"(.+)-(\d+)-(sessions|callers)", path.stem)):
        return  # a number of tokens
    base, count, what = arm(found[1]), int(found[2]), found[3]
    other = load_arm(path)
    if what == "sessions":
        expected = replace(base, agents=replace(base.agents, sessions=count))
    else:
        expected = replace(base, voice=replace(base.voice, callers=count))
    assert replace(other, name=base.name, label=base.label) == expected


def test_the_rented_cards_rounds_change_the_engine_once() -> None:
    order = [str(load_arm(path).engine) for path in lines(A100 / "campaigns" / "main.campaign")]
    rounds = order + order[::-1]  # an odd round, then an even one
    assert sum(a != b for a, b in itertools.pairwise(rounds)) == 2
