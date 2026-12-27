# Engine variants

What the reference GPU node's engine can run. The service runs `make-room-serve`, the
[serving profile](#the-serving-profile). The evaluation's baseline is `frozen`, vLLM (tuned) as
[`engine.yaml`](../engine.yaml) and the units in [`systemd/`](../systemd) set it. A variant is a directory of systemd
drop-ins over those units, and engine flags can be added to any of them:

```sh
deploy/phastform/variant.sh use NAME|frozen [FLAG...]   # run exactly that variant, with those flags
deploy/phastform/variant.sh measure on|off              # the routes that a measurement needs
systemctl --user cat flatshare-engine                   # what runs
```

`use` restarts what changed, about 2 minutes for the engine. A campaign of the
[evaluation](../../../benchmarks/e2/README.md) calls it for each configuration.

| Variant | What it runs |
|---|---|
| `frozen` | vLLM (tuned): priority scheduling, 512-token steps, at most 256 tokens of one prompt |
| [`make-room-serve`](make-room-serve) | What the service runs, every part of the scheduler |
| [`make-room`](make-room) | KV preemption and held prefill alone, with the switches as flags |
| [`agents-only`](agents-only) | A card without calls: [below](#a-card-for-the-agents-alone) |
| [`pr54530`](pr54530) | vLLM [#54530](https://github.com/vllm-project/vllm/pull/54530) on 0.32.0, which preempts when the number of running requests is the limit. The evaluation adds `--max-num-seqs 12`, so that it is |
| [`sglang`](sglang) | SGLang 0.5.22 with the same model and step cap. It has no Unix socket, so it listens on loopback behind a proxy. `install.sh` builds its environment |
| [`mps`](mps) | The three GPU servers as clients of NVIDIA MPS |

## The switches

The patched scheduler reads its switches from vLLM's `--additional-config`. Each is off by default, and a flag after a
variant's own wins:

```sh
deploy/phastform/variant.sh use make-room --additional-config.make_room.budget_cap_tokens 48
```

| Key of `make_room` | What it does | vLLM's flag in the pull request |
|---|---|---|
| `max_preemptions_per_step` | KV preemption, at most so many a step | `--max-priority-preemptions-per-step` ([#65282](https://github.com/vllm-project/vllm/pull/65282)) |
| `budget_cap`, `budget_cap_tokens` | Held prefill, for so many tokens of a reply (16 by default) | `--priority-prefill-budget-cap`, `--priority-prefill-budget-cap-tokens` ([#65283](https://github.com/vllm-project/vllm/pull/65283)) |
| `decode_hold_tokens` | Held decodes, for as many | |
| `retain_tokens`, `retain_s` | The calls' prefixes stay on the GPU between turns | |
| `take_reservations` | A call counts only the reservations of its own priority | |
| `hint_hold_ms` | How long an announced turn holds the agents' prefill | |
| `reserve_tokens` | KV cache that background requests leave free. The service leaves none | |
| `recompute_tokens` | A call's load from the CPU tier up to this size is computed instead | |

The start fails on an unknown key or a wrong value. `take_reservations` and `decode_hold_tokens` need `budget_cap`.

## The serving profile

[`rtx-5060-ti-serve.toml`](../../profiles/rtx-5060-ti-serve.toml) states what the service runs, with the reason for each
value. `make profiles UPDATE=1` renders it into the drop-in of `make-room-serve` and into
[`serving.json`](../serving.json), which holds every setting, the hash of each module, the number of calls and the
number of agents' sessions. A test holds every value to a configuration that was measured.

At each start the engine writes the configuration it really runs to a file, and
[`serving-check`](../../bin/serving-check) compares it with `serving.json`. On any difference the start fails, and the
journal names the setting. A release runs the same check.

```sh
deploy/phastform/variant.sh use make-room-serve
deploy/phastform/variant.sh measure off
```

## The measurement drop-in

A measurement reads the engine's configuration from `/server_info` and empties its caches with `/reset_prefix_cache`.
vLLM serves both only in its development mode, with routes that can stop or change the engine, so they are on while
[`measure`](../measure/flatshare-engine.conf) is linked and off otherwise. `make-room-serve` turns them off even then.

## A card for the agents alone

`agents-only` is what a card of its own can do for the agents, and the comparison for sharing one
([RESOURCE-GATE.md](../../../benchmarks/quality/RESOURCE-GATE.md)). It starts no speech server and gives their memory
to the KV cache, 61,152 tokens in place of 36,400. It schedules first come, first served with 2,048-token steps, since
there is no call to protect.
