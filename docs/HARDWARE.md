# Other hardware

[The talk](../python/flatshare_talk/README.md) needs a Mac with Apple silicon and has nothing to set. This page is about
the service. Its two scheduling rules and the agents' queue need no knowledge of the card. Five settings do, and a sixth
depends on your voice agent. The [portable installation](../deploy/portable/README.md) gives the commands for a single
machine.

## What has been measured

| Hardware | Evidence |
|---|---|
| RTX 5060 Ti, 16 GB | Everything: the [report](REPORT.md), the soak and the failure drills |
| A100 SXM4, 80 GB | KV preemption and held prefill against vLLM, at two step caps ([record](../benchmarks/results/2026-10-26-a100/README.md)) |
| Apple M5 Max | The same two rules, the agents' queue and spoken calls, under vLLM-Metal ([record](../benchmarks/results/2026-12-02-mlx/README.md), [the queue's](../benchmarks/results/2026-12-26-queue/README.md)) |
| Other NVIDIA cards, AMD ROCm, Intel XPU | The scheduler builds against vLLM's wheels. No run yet |

## Choosing the settings

1. **The KV cache.** Load the model and the speech models, and give the cache most of what is left, in bytes
   (`--kv-cache-memory`), so that it does not change with what else is loaded.
2. **The CPU tier.** Four times the KV cache, in memory the host can pin. A tier no larger than the cache only mirrors
   it.
3. **The step cap.** `--max-num-batched-tokens` bounds how long a call can wait behind one step. Start at 256 and raise
   it while late replies stay under 5%. The RTX 5060 Ti keeps 256. On an A100, steps of 512 tokens met the objective and
   steps of 2,048 served 40% more and missed it.
4. **The window.** `budget_cap_tokens` covers the voice agent's first sentence at its longest, 48 tokens for ours, on
   any card.
5. **The step times.** Late planning predicts when the step in flight ends, so it needs this card's times. Leave
   `flatshare_jit.margin_ms` at 0 until you have fitted them with
   [`fit_step_cost.py`](../crates/flatshare-sim/README.md#calibration). Everything else works without it.
6. **Loads from the CPU tier.** On a slow link (the RTX 5060 Ti has PCIe 3.0 x8), a load over the copy engine delays the
   step beside it by about 200 ms. `flatshare_copy.sm_load_programs` set to 4 moves the load through the compute kernel,
   which adds 0.4 ms to the step ([probe](../benchmarks/results/2026-11-08-envelope/README.md)).

Then qualify the card: [`flatshare-vllm-tail`](PRODUCTION.md#checking-your-own-hardware) runs two callers beside busy
agents for four minutes and reports when their replies come and what the agents are served. Change one setting at a
time.

## A rented card

[`deploy/a100`](../deploy/a100/README.md) is the kit the A100 run used. It turns one rented host into GPU node and
control host, repeats the main comparison on it, and copies the records back.
