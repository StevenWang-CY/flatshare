"""benchmarks/e2/campaign.sh, with stand-ins for the hosts (fakes/campaign): ssh runs each command in a directory for
each host, rsync copies between them, and flatshare-bench and the GPU node's variant.sh log what they are asked to do."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hosts import REPO

CAMPAIGN = REPO / "benchmarks" / "e2" / "campaign.sh"
FAKES = Path(__file__).parent / "fakes" / "campaign"
NODE = "phastform.example.org"  # its records name it phastform
DEPLOYED = "v0.3-30-g6851e13"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="campaign.sh needs bash")


@dataclass
class Hosts:
    root: Path
    """The home directory of each host, by its SSH name."""
    campaigns: Path
    results: Path

    def home(self, host: str) -> Path:
        return self.root / host

    def gpu_node(self, host: str = NODE, deployed: str | None = DEPLOYED) -> None:
        """A GPU node, with its variant.sh and the revision that deploy.sh wrote."""
        src = self.home(host) / "flatshare" / "src"
        (src / "deploy" / "phastform").mkdir(parents=True)
        shutil.copy(FAKES / "variant.sh", src / "deploy" / "phastform" / "variant.sh")
        if deployed is not None:
            (src / "DEPLOYED").write_text(deployed + "\n")

    def campaign(self, name: str, *lines: str) -> Path:
        """A campaign file of ``lines``, by default one of the runs a1 and a2, which have calls alone."""
        path = self.campaigns / f"{name}.campaign"
        path.write_text("".join(f"{x}\n" for x in lines or ("arms/a1.toml", "arms/a2.toml")))
        return path

    def run(
        self,
        campaign: Path,
        *options: str,
        gpu: str = NODE,
        script: Path = CAMPAIGN,
        fails: int | None = 0,
        **extra: str,
    ) -> subprocess.CompletedProcess[str]:
        """campaign.sh on ``campaign``, which is to exit with ``fails``."""
        env = {
            "PATH": f"{FAKES}{os.pathsep}{os.environ['PATH']}",
            "FAKE_HOSTS": str(self.root),
            "FAKE_FLATSHARE_BENCH": str(Path(sys.executable).with_name("flatshare-bench")),
            "FLATSHARE_SSH": str(FAKES / "ssh"),
            "FLATSHARE_CYAN": "cyan",
            "FLATSHARE_GPU": gpu,
            "FLATSHARE_E2_RESULTS": str(self.results),
        }
        done = subprocess.run(
            ["bash", str(script), *options, str(campaign)],
            env=os.environ | extra | env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == fails, done.stdout + done.stderr
        return done

    def calls(self, host: str, tool: str) -> list[str]:
        """What ``tool`` was asked to do on ``host``, call by call."""
        log = self.home(host) / f"{tool}.log"
        return log.read_text().splitlines() if log.exists() else []

    def runs(self, host: str = "cyan") -> list[str]:
        """The arguments of each ``flatshare-bench e2 run``."""
        run = "flatshare-bench e2 run "
        return [c.removeprefix(run) for c in self.calls(host, "flatshare-bench") if run in c]

    def log(self, campaign: str) -> str:
        return (self.results / campaign / "campaign.log").read_text()


def install_bench(home: Path) -> None:
    programs = home / "flatshare" / "venvs" / "bench" / "bin"
    programs.mkdir(parents=True)
    shutil.copy(FAKES / "flatshare-bench", programs / "flatshare-bench")


@pytest.fixture
def hosts(tmp_path: Path) -> Hosts:
    hosts = Hosts(tmp_path / "hosts", tmp_path / "campaigns", tmp_path / "results")
    install_bench(hosts.home("cyan"))
    (hosts.campaigns / "arms").mkdir(parents=True)
    for name in ("a1", "a2"):
        arm = hosts.campaigns / "arms" / f"{name}.toml"
        arm.write_text('label = "voice alone"\n')
    return hosts


RUN = "flatshare/runs/e2/{0}/arms/{1}.toml --out flatshare/runs/e2/{0}/{1} --node {2} --gpu-source {2}={3}"
SWITCH = ["variant.sh measure on", "variant.sh use frozen"]


# What each run is measured with


def test_each_run_has_its_engine_its_node_and_the_nodes_revision(hosts: Hosts) -> None:
    hosts.gpu_node()
    hosts.run(hosts.campaign("c1"))
    expected = [RUN.format("c1", name, "phastform", DEPLOYED) for name in ("a1", "a2")]
    assert hosts.runs() == expected
    # The measurement drop-in gives the engine the routes that flatshare-bench e2 run reads.
    assert hosts.calls(NODE, "variant") == SWITCH * 2
    assert f"a1: phastform has {DEPLOYED}" in hosts.log("c1")
    assert (hosts.results / "c1" / "a2" / "run.json").exists()
    assert hosts.calls("cyan", "flatshare-bench")[-1] == "flatshare-bench e2 reset"
    # The samples of the GPU go with the run, each with the GPU's name and UUID.
    [query] = {call.split()[1] for call in hosts.calls(NODE, "nvidia-smi")}
    assert query.startswith("--query-gpu=timestamp,clocks.sm,") and query.endswith(",name,uuid")
    samples = (hosts.home("cyan") / "flatshare/runs/e2/c1/a1/gpu.csv").read_text().splitlines()
    assert samples and all(x.endswith(", NVIDIA GeForce RTX 5060 Ti, GPU-5060") for x in samples)
    # Started again, it measures nothing twice.
    hosts.run(hosts.campaign("c1"))
    assert hosts.runs() == expected


def test_a_host_that_lends_one_of_its_gpus_has_that_one_sampled(hosts: Hosts) -> None:
    hosts.gpu_node()
    hosts.run(hosts.campaign("c1", "arms/a1.toml"), FLATSHARE_GPU_ID="GPU-5060")
    [call] = set(hosts.calls(NODE, "nvidia-smi"))
    assert call.startswith("nvidia-smi -i GPU-5060 --query-gpu=timestamp,")
    samples = (hosts.home("cyan") / "flatshare/runs/e2/c1/a1/gpu.csv").read_text().splitlines()
    assert samples[0] == "# gpu GPU-5060" and samples[1].endswith(", GPU-5060")


def test_a_round_replays_one_sample_and_an_even_one_starts_from_the_end(hosts: Hosts) -> None:
    hosts.gpu_node()
    for round_, order in ((1, ["a1", "a2"]), (2, ["a2", "a1"])):
        before = len(hosts.runs())
        hosts.run(hosts.campaign("c1"), "--round", str(round_))
        name = f"c1-r{round_}"
        given = RUN.replace(" --gpu-source", f" --agents-seed {10 + round_} --gpu-source")
        assert hosts.runs()[before:] == [
            given.format(name, point, "phastform", DEPLOYED) for point in order
        ]
        said = f"campaign {name}: 2 points, arm files at ?, the agents' sample {10 + round_}\n"
        assert said in hosts.log(name)
    for wrong in ("0", "x", ""):
        hosts.run(hosts.campaign("c1"), "--round", wrong, fails=2)


@pytest.mark.parametrize(
    ("lines", "error"),
    [
        (["arms/a3.toml"], "names arms/a3.toml, which is not a file"),
        (["arms/a1.toml"], "names two points a1"),
    ],
)
def test_a_campaign_file_that_does_not_read_is_refused(
    hosts: Hosts, lines: Sequence[str], error: str
) -> None:
    campaign = hosts.campaign("c1", *lines, "arms/a1.toml")
    assert error in hosts.run(campaign, "--dry-run", fails=1).stdout
    listed = hosts.run(campaign, "--points", fails=1)
    assert error in listed.stderr and listed.stdout == ""
    assert not (hosts.root / "ssh.log").exists()


def test_points_lists_a_campaigns_runs_and_reaches_no_host(hosts: Hosts) -> None:
    lines = [
        "# a comment",
        "",
        "arms/a2.toml  # first",
        "arms/a1.toml",
    ]
    assert hosts.run(hosts.campaign("c1", *lines), "--points").stdout == "a2\na1\n"
    assert not (hosts.root / "ssh.log").exists() and not hosts.results.exists()


def test_a_dry_run_checks_the_arm_files_and_lists_the_engines(hosts: Hosts) -> None:
    (hosts.campaigns / "arms" / "a2.toml").write_text(
        'label = "x"\n[engine]\nflags = ["--max-num-seqs", "12"]\n'
    )
    done = hosts.run(hosts.campaign("c1"), "--dry-run")
    assert "a1: pending, engine frozen\n" in done.stdout
    assert "a2: pending, engine frozen --max-num-seqs 12\n" in done.stdout
    assert hosts.runs() == [] and hosts.calls(NODE, "variant") == []
    (hosts.campaigns / "arms" / "a2.toml").write_text("[engine]\n")
    done = hosts.run(hosts.campaign("c1"), "--dry-run", fails=1)
    assert "a2: its arm file does not load" in done.stdout


def test_the_nodes_profile_goes_to_the_engines_check(hosts: Hosts) -> None:
    hosts.gpu_node()
    campaign = hosts.campaign("c1", "arms/a1.toml")
    hosts.run(campaign, FLATSHARE_PROFILE="a100-40gb")
    [run] = hosts.runs()
    assert run.endswith(f" --gpu-source phastform={DEPLOYED} --profile a100-40gb")
    done = hosts.run(campaign, FLATSHARE_PROFILE="../a100", fails=2)
    assert "FLATSHARE_PROFILE is a profile's name" in done.stderr


def test_a_node_without_its_revision_is_measured_with_none(hosts: Hosts) -> None:
    hosts.gpu_node(deployed=None)
    hosts.run(hosts.campaign("c1", "arms/a1.toml"))
    [run] = hosts.runs()
    assert run.endswith(" --gpu-source phastform=")
    assert "a1: phastform has no DEPLOYED" in hosts.log("c1")


def test_a_campaign_on_another_node_measures_there_and_takes_no_run_of_the_usual_one(
    hosts: Hosts,
) -> None:
    gray = "gray.example.org"
    hosts.gpu_node(gray, deployed="v1.6-41-gba09ebe")
    campaign = hosts.campaign("rg", "arms/a1.toml")
    hosts.run(campaign, gpu=gray)
    assert hosts.runs() == [RUN.format("rg", "a1", "gray", "v1.6-41-gba09ebe")]
    assert hosts.calls(gray, "variant") == SWITCH and hosts.calls(gray, "nvidia-smi")
    record = hosts.home("cyan") / "flatshare" / "runs" / "e2" / "rg" / "a1" / "run.json"
    record.write_text('{\n  "status": "complete",\n  "node": "phastform"\n}\n')
    done = hosts.run(campaign, gpu=gray, fails=1)
    assert "a1 is complete in flatshare/runs/e2/rg, measured on phastform" in done.stdout


def test_a_campaign_runs_on_one_gpu_node(hosts: Hosts) -> None:
    for gpus in (f"{NODE},gray.example.org", f"{NODE} gray.example.org"):
        done = hosts.run(hosts.campaign("c1"), gpu=gpus, fails=2)
        assert f"FLATSHARE_GPU names the GPU node's host, one: '{gpus}'" in done.stderr
    assert hosts.runs() == []


def test_a_copied_tree_names_the_commit_in_its_deployed(hosts: Hosts, tmp_path: Path) -> None:
    # deploy.sh copies the tree without its repository.
    script = tmp_path / "src" / "benchmarks" / "e2" / "campaign.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(CAMPAIGN, script)
    (tmp_path / "src" / "DEPLOYED").write_text("472adce\n")
    hosts.run(hosts.campaign("c1", "arms/a1.toml"), "--dry-run", script=script)
    assert "c1: 1 point, arm files at 472adce" in hosts.log("c1")


def test_a_local_campaign_runs_every_step_on_this_host(hosts: Hosts) -> None:
    home = hosts.home("localhost")
    install_bench(home)
    node = home / "flatshare" / "node"
    node.mkdir()
    shutil.copy(FAKES / "variant.sh", node / "variant.sh")
    (home / "flatshare" / "src").mkdir()
    (home / "flatshare" / "src" / "DEPLOYED").write_text(DEPLOYED + "\n")
    campaign, here = hosts.campaign("c1"), {"HOME": str(home)}
    hosts.run(campaign, "--local", FLATSHARE_NODE_DIR="flatshare/node", **here)
    assert hosts.calls("localhost", "variant") == SWITCH * 2
    expected = [RUN.format("c1", name, "localhost", DEPLOYED) for name in ("a1", "a2")]
    assert hosts.runs("localhost") == expected
    assert not (hosts.root / "ssh.log").exists()
    for name in ("a1", "a2"):
        assert (hosts.results / "c1" / name / "run.json").exists()
        assert (hosts.results / "c1" / name / "gpu.csv").read_text()
    done = hosts.run(campaign, "--local", FLATSHARE_NODE_DIR="/etc", fails=2, **here)
    assert "FLATSHARE_NODE_DIR is a directory under the GPU node's home" in done.stderr


# The deadline


def in_minutes(minutes: float) -> datetime:
    return datetime.now(UTC) + timedelta(minutes=minutes)


def test_no_run_starts_that_would_end_after_the_deadline(hosts: Hosts) -> None:
    # Before one has run, a run of calls alone and its switch of the engine count for 9 minutes.
    hosts.gpu_node()
    campaign = hosts.campaign("c1", "arms/a1.toml")
    soon = f"{in_minutes(5):%H:%M}"
    hosts.run(campaign, "--until", soon)
    assert hosts.runs() == [] and f"a1: 9 minutes would end after {soon} UTC" in hosts.log("c1")
    # An epoch that has passed stops every run, where a time of the day would be tomorrow's.
    past = int(in_minutes(-1).timestamp())
    hosts.run(campaign, "--until-epoch", str(past))
    said = f"until {datetime.fromtimestamp(past, UTC):%H:%M} UTC (epoch {past})"
    assert hosts.runs() == [] and said in hosts.log("c1")
    hosts.run(campaign, "--until", f"{in_minutes(60):%H:%M}")
    assert len(hosts.runs()) == 1
    for options in (["--until", "25:00"], ["--until-epoch", "soon"]):
        hosts.run(campaign, *options, fails=2)
    both = hosts.run(campaign, "--until", "12:00", "--until-epoch", str(past), fails=2)
    assert "--until or --until-epoch, not both" in both.stderr


def test_the_deadline_goes_by_how_long_runs_have_taken_here(hosts: Hosts) -> None:
    hosts.gpu_node()
    hosts.run(hosts.campaign("c1", "arms/a1.toml"))
    durations = hosts.results / "durations.tsv"
    measured = [line.split() for line in durations.read_text().splitlines()]
    assert [kind for kind, _ in measured] == ["switch", "voice"]
    assert all(seconds.isdigit() for _, seconds in measured)
    durations.write_text("switch 60\nvoice 1500\nvoice 900\n")  # 25 minutes at the longest
    in_20_minutes = str(int(time.time()) + 20 * 60)
    hosts.run(hosts.campaign("c2", "arms/a1.toml"), "--until-epoch", in_20_minutes)
    assert len(hosts.runs()) == 1 and "a1: 26 minutes would end after" in hosts.log("c2")


# How a campaign ends


STOP = "systemctl --user stop flatshare.target flatshare-engine flatshare-stt flatshare-tts"
LEFT = "both hosts stay as they are: a point may still be running on the control host"


def test_a_failed_campaign_puts_the_host_back_and_with_pause_stops_the_node(hosts: Hosts) -> None:
    hosts.gpu_node()
    hosts.run(hosts.campaign("c1"), "--pause", fails=1, FAKE_E2_FAIL="a2")
    log = hosts.log("c1")
    assert "a2 failed (exit status 1)" in log and "phastform is paused" in log
    assert hosts.calls("cyan", "flatshare-bench")[-1] == "flatshare-bench e2 reset"
    assert hosts.calls(NODE, "systemctl") == [STOP]


@pytest.mark.parametrize(
    ("trouble", "said", "measured"),
    [
        (
            {"FAKE_SSH_DOWN": r"cyan:^grep .*/a2/run\.json"},
            "a2: lost the connection to the control host (ssh exit status 255)",
            1,
        ),
        # The run of an earlier campaign, whose connection dropped, holds the lock.
        ({"FAKE_FLOCK_HELD": "2"}, "a point is still running on the control host", 1),
        (
            {"FAKE_SSH_DOWN": "cyan:e2 run "},
            "a1: lost the connection to the control host; the point may still be running there",
            0,
        ),
    ],
)
def test_a_run_that_may_still_be_going_is_left_alone(
    hosts: Hosts, trouble: dict[str, str], said: str, measured: int
) -> None:
    hosts.gpu_node()
    hosts.run(hosts.campaign("c1"), "--pause", fails=1, **trouble)
    log = hosts.log("c1")
    assert said in log and LEFT in log
    assert len(hosts.runs()) == measured
    assert "flatshare-bench e2 reset" not in hosts.calls("cyan", "flatshare-bench")
    assert hosts.calls(NODE, "systemctl") == []


def test_pull_copies_a_single_hosts_results_and_runs(hosts: Hosts, tmp_path: Path) -> None:
    kept = {
        "results/e2/core/campaign.log": "done\n",
        "runs/probes/kv.log": "kv: priority-0 TTFT 140 ms\n",
        "node/preflight.json": "{}\n",
        "cache/warm.json": '{"configurations": {}}\n',  # and no cache/jit-check.json, which is no failure
    }
    for name, text in kept.items():
        path = hosts.home("a100") / "flatshare" / name
        path.parent.mkdir(parents=True)
        path.write_text(text)
    env = {
        "PATH": f"{FAKES}{os.pathsep}{os.environ['PATH']}",
        "FAKE_HOSTS": str(hosts.root),
        "FLATSHARE_SSH": str(FAKES / "ssh"),
    }
    out = tmp_path / "pulled"
    pull = REPO / "deploy" / "a100" / "pull.sh"
    done = subprocess.run(
        ["bash", str(pull), "--once", "a100", str(out)],
        env=os.environ | env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert {name: (out / name).read_text() for name in kept} == kept
    assert "pull: a100 up to date" in (out / "pull.log").read_text()
