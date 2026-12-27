# The single-host kit

Runs Flatshare and its evaluation on one rented GPU host, which is then GPU node and control host at once. The
[A100 comparison](../../benchmarks/results/2026-10-26-a100/README.md) was measured with it. To choose the settings of a
card you keep, read [HARDWARE.md](../../docs/HARDWARE.md), and to use Flatshare on one machine without the evaluation,
start with [`portable/`](../portable/README.md).

| File | What it does |
|---|---|
| `push.sh`, `pull.sh` | Send the repository, the corpora and the callers' audio to the host, and copy the records back |
| `bootstrap.sh` | Prepares the host in three stages: `stage` without the card, `gpu` with it, and `warm` for the compile caches |
| `host.py` | Finds the host's facts, plans its cores and memory, and checks both before a run |
| `requirements/` | The engine's lock for drivers older than R580 |

## Before the rental

`bootstrap.sh` cannot find out the first three of these.

1. **Access.** The SSH user and key, and a firewall that drops inbound UDP if the host has a public address.
2. **The container.** `/dev/shm` has to hold the CPU tier, so ask for `--shm-size` or `--ipc=host`. Root is needed for
   packages, for user namespaces and to change the compute mode.
3. **The GPU.** Its index or UUID if the host has several, MIG off, and the Default compute mode.
4. **The driver**, R525 or newer.
5. **The host.** 34 CPUs, 17 at least, 45 GiB of memory, and 30 GB of disk that outlives restarts.
6. **Time.** `warm` took 9 minutes on the A100 and 29 on the RTX 5060 Ti, before the paid time if possible: an engine's
   first start compiles its kernels, 532 s on the RTX 5060 Ti against 89 s afterwards. The comparison took 3 hours 13
   minutes.

## Run it

From the workstation, with `weka-x32`, `weka-x32-long` and `callers` in `FLATSHARE_DATA`:

```sh
deploy/a100/push.sh USER@HOST
```

On the host, from the home directory:

```sh
bash flatshare/src/deploy/a100/bootstrap.sh stage    # installs everything, and needs no GPU
bash flatshare/src/deploy/a100/bootstrap.sh gpu      # checks the driver, the card and vLLM's flags
bash flatshare/src/deploy/a100/bootstrap.sh warm     # starts each configuration once
nohup setsid bash flatshare/src/benchmarks/a100/run.sh --until HH:MM \
  >>flatshare/runs/a100/run.log 2>&1 </dev/null &
```

`run.sh` works in blocks and resumes at the one it stopped in, also after a reboot. Meanwhile
`deploy/a100/pull.sh USER@HOST` on the workstation copies the records every two minutes. On a host with several GPUs,
set `FLATSHARE_GPU_ID` to yours at `stage`.

## The hardware profile

A node's configurations and units are rendered from a profile in [`deploy/profiles`](../profiles) by
[`deploy/profile.py`](../profile.py), which needs only Python's standard library:

```sh
uv run --no-project --python 3.12 deploy/profile.py detect --out host.json
uv run --no-project --python 3.12 deploy/profile.py render a100-40gb --host host.json \
  --out ~/flatshare/node
~/flatshare/venvs/engine/bin/python deploy/profile.py check-vllm ~/flatshare/node
```

`detect` writes the host's facts, `render` fills [`deploy/templates`](../templates) from the profile and those facts, and
`check-vllm` runs vLLM's own parser over the result. `node.json` in the node's directory keeps every value and its
reason. The two profiles of the RTX 5060 Ti have fixed values only, and `make profiles` holds `deploy/phastform` to them.

### The rules

What a profile that says "auto" gets:

| | Value | Rule |
|---|---|---|
| R1 | KV cache | The reference card's 36,400 tokens, so that a card runs the same comparison, or what the card has left |
| R2 | Memory of the three servers | The reference card's budgets in GiB. Together they take at most 0.95 of the card |
| R3 | CPU tier | Four times the KV cache, within what `/dev/shm` and the memory allow, and never as small as the cache |
| R4 | Step cap | The reference card's. `run.sh long-steps` also measures 2,048 tokens |
| R5 | Probes | Requests sized to the KV cache |
| R6 | Load | Two callers, and the sessions that press the cache as hard as on the reference card |
| R7 | Cores | Engine, speech, gateway, voice plane, replay and callers at 8, 4, 2, 8, 8 and 4, the engine's beside its GPU. Below 17 cores the plan warns that timings are not comparable |
| R8 | Engine's packages | vLLM 0.32.0 with CUDA 13.0 from R580, and with CUDA 12.9 from R525 |

## The preflight

`host.py preflight NODE [--gpu]` checks what a run depends on, and each stage of `bootstrap.sh` ends with it. Every check
prints what it found and what that means.

- **A refused check stops the stage.** The host lacks what a run needs: a driver, a compiler, the headers of Python, a
  GPU that nobody else uses, Default compute mode, MIG off, room in `/dev/shm`, on the disk and for the caches, the
  models and the corpora, or one supervisor for its units.
- **A degraded check goes into every run's record.** The run works and its timings differ: other kernels (Marlin on an
  A100), a smaller or pageable CPU tier, too few cores, no user namespaces, or no systemd.

## Single-host mode

The GPU servers and the control plane run on one host, on Unix sockets and loopback, each on its own cores. Both
configurations of a comparison run this way, so it is fair within the host and not across hosts.

- **There is no tunnel.** The gateway and the voice worker open the GPU servers' sockets themselves.
- **Only the lent GPU is seen** by the units, the checks and the samples, so another tenant's work stays out of them.
- **The campaign runs on the host** (`benchmarks/e2/campaign.sh --local`), so a dropped connection stops nothing.
- **Without user namespaces** the voice plane shares the host's network, and WebRTC listens on its interfaces. The
  preflight names the public addresses, which must drop inbound UDP.

### flatshare-svc

Where there is no systemd user manager, as in most containers,
[`flatshare-svc`](../bin/flatshare-svc) runs the same unit files. With `deploy/bin/shims` first on `PATH` it answers as
`systemctl` and `journalctl`, so every script works unchanged. It implements the directives that the repository's units
use, and refuses a unit with a specifier it does not know. It differs from systemd in three ways: it starts a target's
units one after another, it tells a unit's processes by an environment variable where systemd uses a cgroup, and a
socket unit holds no listener.
