# Records

One directory for each measurement, named for the day it began. Its README says what ran, on which build, and how to
compute its tables again. A record does not change once it is in a release. [BENCHMARKS.md](../../docs/BENCHMARKS.md)
gives the numbers by the question they answer.

## The talk

| Record | What was measured |
|---|---|
| [`2026-12-28-talk`](2026-12-28-talk/README.md) | Whole talks with Claude Code at work: how long you wait, and whether the agent heeds you. The voice on single remarks |
| [`2026-12-29-local`](2026-12-29-local/README.md) | The voice and the coding model sharing one Mac GPU |

## Calls beside agents

| Record | What was measured |
|---|---|
| [`2026-10-23-e2`](2026-10-23-e2/README.md) | Every configuration an operator can deploy, on one sample of the agents |
| [`2026-10-24-e2-w5`](2026-10-24-e2-w5/README.md) | The main comparison: KV preemption and held prefill against tuned vLLM, on five samples |
| [`2026-10-25-e2-fb`](2026-10-25-e2-fb/README.md) | The same configuration again, five rounds |
| [`2026-10-26-e2-rs`](2026-10-26-e2-rs/README.md) | How often two calls find too little KV cache, five rounds |
| [`2026-10-27-sweep`](2026-10-27-sweep/README.md) | The step cap and the window, one run each |
| [`2026-10-28-rounds`](2026-10-28-rounds/README.md) | Short steps, and the arrangements of two cards |
| [`2026-11-02-opt-rounds`](2026-11-02-opt-rounds/README.md) | The early start and the held decodes |
| [`2026-11-08-envelope`](2026-11-08-envelope/README.md) | The agents' queue and the copy, and how many sessions one card carries |
| [`2026-12-26-queue`](2026-12-26-queue/README.md) | The queue's share against a bound on the wait, in simulation and on an M5 Max |

## The scheduler alone

| Record | What was measured |
|---|---|
| [`2026-10-23-make-room-probes`](2026-10-23-make-room-probes/README.md) | A call that waits for KV cache, and one beside prefill, on the first version |
| [`2026-10-24-w5-probes`](2026-10-24-w5-probes/README.md) | The same probes on the version of the main comparison |
| [`2026-10-25-window-knee`](2026-10-25-window-knee/README.md) | Windows of 16 to 64 tokens |
| [`2026-10-27-first-sentence`](2026-10-27-first-sentence/README.md) | How many tokens the voice agent's first sentences take |
| [`2026-11-01-engine-points`](2026-11-01-engine-points/README.md) | What each shorter wait does to a call's reply, step by step |
| [`2026-11-04-r3-probes`](2026-11-04-r3-probes/README.md) | The probes on the pull requests as of 3 November |
| [`2026-11-05-liveness`](2026-11-05-liveness/README.md) | A search for stalls |
| [`2026-10-27-compat`](2026-10-27-compat/README.md) | Whether the pull requests merge into vLLM's main branch |
| [`2026-11-02-port-v0.33.0`](2026-11-02-port-v0.33.0/README.md) | The port to vLLM 0.33 |
| [`2026-11-02-quick-start`](2026-11-02-quick-start/README.md) | The README's quick start, run as written |
| [`2026-10-29-quick-start`](2026-10-29-quick-start/README.md) | The quick start of version 1.8 |

## Other GPUs

| Record | What was measured |
|---|---|
| [`2026-10-26-a100`](2026-10-26-a100/README.md) | The main comparison on an A100 |
| [`2026-12-02-mlx`](2026-12-02-mlx/README.md) | KV preemption and held prefill on an M5 Max, with calls, and the builds for ROCm and Intel |
| [`2026-10-25-marlin-dry`](2026-10-25-marlin-dry/README.md) | The A100's configuration, tried on the RTX 5060 Ti |
| [`2026-10-25-a100-rehearsal`](2026-10-25-a100-rehearsal/README.md) and [`2026-10-26-a100-rehearsal`](2026-10-26-a100-rehearsal/README.md) | Two rehearsals of the A100 session |

## The service

| Record | What was measured |
|---|---|
| [`2026-10-28-soak`](2026-10-28-soak/README.md) | 24 hours of calls on two cards |
| [`2026-10-28-two-node-smoke`](2026-10-28-two-node-smoke/README.md) | Two shorter runs before it |
| [`2026-10-25-drills`](2026-10-25-drills/README.md) | An engine killed, and the gateway reloaded, restarted and killed |
| [`2026-10-28-node-failover`](2026-10-28-node-failover/README.md) | The calls' move to the spare when their engine fails |
| [`2026-10-29-status-send`](2026-10-29-status-send/README.md) | How soon a line is free after a call |
| [`2026-10-25-w6-transport`](2026-10-25-w6-transport/README.md) | Unix sockets through SSH against TCP forwards |
| [`2026-10-29-gateway-window`](2026-10-29-gateway-window/README.md) | What the gateway adds to a call's first token |
| [`2026-10-22-agentic-api-http-baseline`](2026-10-22-agentic-api-http-baseline/README.md) | What an API layer in front adds to an agent's turn |

## The voice pipeline and the model

| Record | What was measured |
|---|---|
| [`2026-12-02-voice-endpointing`](2026-12-02-voice-endpointing/README.md) | Voice-to-voice latency by stage on an M5 Max, and pauses inside an utterance |
| [`2026-10-28-endpointing`](2026-10-28-endpointing/README.md) | Shorter silence before a turn ends, against lines answered too soon |
| [`2026-10-27-cpu-audio`](2026-10-27-cpu-audio/README.md) | Speech recognition and synthesis on the CPU |
| [`2026-10-27-quality`](2026-10-27-quality/README.md) | The served model on two useful background jobs |
| [`2026-10-31-fp8-crash`](2026-10-31-fp8-crash/README.md) | Why vLLM crashed with an FP8 KV cache beside the CPU tier |
