# The agents' queue: a share for the oldest request

Orders of the agents' queue as sessions are added, in simulation and on an M5 Max. In arrival order the caches stop
working once the sessions outgrow them. Serving the least left first keeps them working, and a quarter of the prefill
for the longest wait keeps that up at 40 sessions, where a bound of 120 s on the wait does not. The
[report](../../../docs/REPORT.md#55-the-agents-queue-holds-up-under-more-sessions) draws both tables, and
[BENCHMARKS.md](../../../docs/BENCHMARKS.md#the-agents-queue) lists them.

## In simulation

[`flatshare-sim queue`](../../../crates/flatshare-sim/README.md) replays the agents alone, on the RTX 5060 Ti's measured
costs with its KV cache of 36,400 tokens, its CPU tier of 20 GiB and 256-token steps. The sessions are the evaluation's
48 traces with the longest contexts, in three samples (seeds 31, 33 and 36) of half an hour.

[`simulated.csv`](simulated.csv) has a row for each run. `deadline:120` serves any request that has waited 120 s,
`deadline:inf` has no bound, and `share:s` gives the oldest request the share s of the prefill. A share of 0.1 waits
longer at the worst, 28 minutes at 40 sessions, and serves 3% more. A share of 0.5 halves the longest wait and serves 8%
less.

[`overdue.csv`](overdue.csv) says why the bound stops working: the requests that waited the whole 120 s before they were
admitted, and the prompt tokens they had to compute.

| Sessions | Requests that waited 120 s | Their share of the computed tokens |
|---:|---:|---:|
| 16 | 0.1% | 2% |
| 24 | 1.8% | 21% |
| 32 | 13% | 73% |
| 40 | 45% | 93% |

It counts the rows of `flatshare-sim run TRACES --concurrency N --seed S --queue deadline:120 --step-budget 256
--duration 1800 --grace 120 --requests FILE`.

[`fits.csv`](fits.csv) has four pairs of runs from a prototype of the simulator. When the request with the least left
does not fit in the KV cache, one of the pair waits for it and the other admits the next one that does fit. Admitting
what fits computes 19% of the prompt tokens in place of 17% and serves 2% fewer, so the queue waits.

```sh
flatshare-sim queue TRACES --step-budget 256 --duration 1800 --grace 120 --csv simulated.csv \
  --orders arrival,deadline:120,deadline:inf,share:0.1,share:0.25,share:0.5
```

## On an M5 Max

Two simulated calls with 16-token replies beside agents with growing prompts of 1,629 to 8,144 tokens, each sending its
next request up to 3 s after the last reply. The engine is vLLM 0.33.0 with vLLM-Metal 0.33.0 and
`mlx-community/Qwen3-1.7B-4bit`, a KV cache of 37,440 tokens and no CPU tier, configured by
[`deploy/portable`](../../../deploy/portable/engine.yaml). Arrival order is the same engine with a share of 1.

Every run starts its engine anew, warms it for 12 s and measures 130 s. The two orders alternate, with the same prompts
in each pair. [`m5-max.csv`](m5-max.csv) has a row for each run and [`m5-max/`](m5-max) its log. Another program used
the GPU during the last four runs, so they were run again on a GPU nobody else used, and the table has the second runs.

```sh
python deploy/portable/serve.py NODE mlx-community/Qwen3-1.7B-4bit \
  --max-model-len 8192 --kv-cache-memory 4G --enable-prompt-tokens-details \
  --additional-config.flatshare_queue.oldest_share 0.25
flatshare-vllm-tail unix:NODE/engine.sock 130 10 grow --seed 1
```

The share serves 34%, 43% and 52% more prompt tokens at 10, 14 and 20 agents, and the same at 6, where every context
fits in the KV cache. The calls' first token stays between 158 and 342 ms at the 95th percentile in both orders.
