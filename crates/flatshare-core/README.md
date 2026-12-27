# flatshare-core

What the simulator and the gateway share. It is pure code without I/O or a clock: callers pass token counts and events,
and get durations and decisions.

| Module | What it holds | Used by |
|---|---|---|
| `step` | How long an engine step takes for the tokens and the contexts in it | [`flatshare-sim`](../flatshare-sim/README.md), and the gateway's `lifecycle` policy |
| `geometry` | The size of a KV block, and how many each tier holds | The simulator, and the gateway's default KV cache |
| `admission` | The policies that the evaluation runs in the gateway in front of an unchanged engine | [`flatshare-gateway`](../flatshare-gateway/README.md#admission) |

The step model is fitted on the RTX 5060 Ti ([what a prompt costs](../../docs/BENCHMARKS.md#what-things-cost)). For
another card, [`fit_step_cost.py`](../flatshare-sim/README.md#calibration) fits it from measured runs.

`cargo test -p flatshare-core` checks it against the measured values.
