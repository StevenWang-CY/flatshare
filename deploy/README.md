# Deployment

What each host of a Flatshare deployment runs. [PRODUCTION.md](../docs/PRODUCTION.md) says what to deploy and why, and
the [runbook](../ops/RUNBOOK.md) gives the commands. For one machine with any GPU, start with
[`portable/`](portable/README.md).

## Hosts

The reference deployment has a control host and one or two GPU nodes. Each host has a directory named after it, and
`deploy.sh HOST` releases the directory that HOST's first label names, so `phastform.example.org` gets `phastform/`.

| Directory | Host | Holds |
|---|---|---|
| [`phastform/`](phastform) | The GPU node: vLLM, Whisper and Kokoro on one RTX 5060 Ti, each a `systemd --user` unit on a Unix socket | `engine.yaml`, `stt.yaml`, the units, `serving.json`, and [the engine's variants](phastform/variants/README.md) |
| [`gray/`](gray) | The second GPU node, deployed as Phastform is | Its drop-ins over Phastform's units |
| [`cyan/`](cyan) | The control host: the gateway, LiveKit, the voice worker and a tunnel to each GPU node | Their units, [`gateway.example.toml`](cyan/gateway.example.toml), and the worker's and gateway's variants |
| [`a100/`](a100/README.md) | One rented host that is both, as for the A100 | Its bootstrap, its rules and preflight, and the scripts that send the kit and fetch the records |

A GPU node's engine and speech configurations, its units and its `make-room` drop-ins are rendered, not written by hand.
`profile.py render` makes them from a hardware profile and [`templates/`](templates), and a test holds `phastform/`'s to
its profile byte for byte ([how](a100/README.md#the-hardware-profile)). The rest of `phastform/`, its scripts and the
other variants, is kept by hand.

## Shared parts

| Path | What it is |
|---|---|
| [`profiles/`](profiles) | The hardware profiles a node renders from. `rtx-5060-ti.toml` is the evaluation's baseline, and `rtx-5060-ti-serve.toml` what the service runs |
| [`templates/`](templates) | The engine and speech configurations and units that a profile fills in |
| [`profile.py`](profile.py) | Detects a host's facts, renders a node from a profile, and checks a rendering against its repository copy |
| [`deploy.sh`](deploy.sh) | Releases this commit to a host as an immutable release, and rolls one back |
| [`build-gateway.sh`](build-gateway.sh) | Builds the gateway's binary on a Linux host, for a release to the control host |
| [`authorize-tunnel.sh`](authorize-tunnel.sh), [`authorize-guard.sh`](authorize-guard.sh) | Give the control host's keys their one forced command on a GPU node |
| [`portable/`](portable/README.md) | One machine with any GPU: the engine, the gateway and, on Apple silicon, the speech models |
| [`container/`](container/README.md) | The serving engine as an image built on vLLM's own |
| [`bin/`](bin) | The tools a host's units and releases run, listed below |

## Tools on a host

| Tool | What it does |
|---|---|
| `flatshare-release` | Prepares, verifies and switches a host's releases, and switches back on a failure |
| `serving-check` | Fails an engine's start when what it runs differs from the serving profile |
| `flatshare-tunnel` | Serves a GPU node's three sockets on the control host through SSH |
| `flatshare-gateway-reload` | Reloads the gateway's unit, a handover with no gap |
| `flatshare-gateway-stop` | Stops the gateway's unit once it has drained |
| `gpu-guard` | Refuses to start a GPU server while another process holds the GPU |
| `in-private-net`, `private-net-check` | Run a GPU server in a network namespace of its own, and say whether the host allows one |
| `in-voicenet`, `voicenet-holder` | Hold the voice plane's network namespace, which has no route out, and run a command in it |
| `audit-listeners` | Fails unless the host's own processes listen only where they may |
| `wait-healthy` | Blocks a unit's start until its server answers |
| `node-report` | Prints what a soak reads of a GPU node at each check |
| `flatshare-svc`, `shims/` | Run the units on a host without a systemd user manager |
| `flatshare-local` | Runs a host's command locally, in single-host mode |
