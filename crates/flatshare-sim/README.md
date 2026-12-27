# flatshare-sim

`flatshare-sim` replays recorded coding-agent sessions through a model of vLLM 0.32: its KV cache on the GPU, its CPU
tier and its step loop, with times measured on an RTX 5060 Ti. It studies the order of
[the agents' queue](../../docs/REPORT.md#34-the-agents-queue) at loads a card cannot be measured at, and shows how
closely it follows measured runs. The study's results are in
[BENCHMARKS.md](../../docs/BENCHMARKS.md#the-agents-queue), and every run in its
[record](../../benchmarks/results/2026-12-26-queue/README.md).

## Usage

`DATA/weka-x32` is the [corpus of recorded sessions](../../python/flatshare_bench/README.md#the-agents-sessions), scaled
down 32×. `DATA/weka-x32-long` holds the 48 with the longest contexts, which `benchmarks/e2/long_traces.py` picks.

```sh
cargo build --release -p flatshare-sim    # target/release/flatshare-sim
# cache hits and times to first token, for each size of the CPU tier
flatshare-sim run DATA/weka-x32 --cpu-ratio 0,2,4,8 --csv tiers.csv
# the queue study, 72 runs
flatshare-sim queue DATA/weka-x32-long --step-budget 256 --duration 1800 --grace 120 \
  --orders arrival,deadline:120,deadline:inf,share:0.1,share:0.25,share:0.5 --csv queue.csv
# a measured run, beside what the engine did
flatshare-sim replay-log DATA/weka-x32 RUN/aiperf/profile_export.jsonl --timed --csv timed.csv
```

`replay-log` sends each request at its measured time. Without `--timed` it also ends it at its measured time, and
compares only the cache hits.

| Option | Default | Meaning |
|---|---|---|
| `--concurrency` | 16 | Sessions running at once |
| `--queue` | `arrival` | The order of the waiting queue |
| `--step-budget` | 512/256 | The most tokens in a step, and in one prefill beside other requests |
| `--pool-tokens` | 36,400 | The GPU's KV cache, in tokens |
| `--cpu-gib` | 20 | The CPU tier, in GiB |
| `--step-costs`, `--costs` | RTX 5060 Ti | [Another card's times](#calibration) |

`--help` lists the rest. `queue` takes lists instead, `--sessions`, `--orders` and `--seeds`, and prints means over the
seeds. The orders are:

- **`arrival`**: first come, first served, as in vLLM.
- **`share:X`**: X of the prefill for the longest wait, and the rest for the least left to compute.
- **`deadline:SECONDS`**: the least left to compute, unless a request has waited that long. `deadline:inf` has no bound.

Flatshare serves with `share:0.25` and `--step-budget 256`. The defaults are those of
[the measured runs](#how-close-it-is).

## What it models

### The replay

A port of AIPerf 0.13.0's `agentic_replay` sends the sessions. It plans the corpus's 98,827 turns as AIPerf does.

- **Sessions.** The seed chooses where in its trace each starts, after a warm-up with the request before. When one ends,
  the next trace starts with nothing cached.
- **Turns.** A turn is sent its recorded pause, at most 120 s, after the last one returned. It waits for the same
  subagents as in the recording.

### The cache

- **Blocks.** A block is 16 tokens, known by all that comes before it, so prompts share what they begin with.
- **GPU.** 2,275 blocks, or 36,400 tokens. The block unused for longest goes first, and a prompt's end before its start.
- **CPU.** 9,102 blocks, or 20 GiB at 144 KiB a token, evicted in the same order. A request that ends leaves a copy of
  its blocks there.
- **Admission.** A request waits for free blocks for its prompt and whole reply, and those behind it wait too.

### The step loop

Running requests come first in a step: a decode takes one token, and a prefill what the budget allows. Waiting requests
follow in the queue's order. Restores from the CPU tier run one at a time and take no budget.

- **Preparing a request**, one at a time: 29.6 ms + 7.994 µs a prompt token + 6.5 ms for each request decoding. Fitted
  on 517 requests that ran alone and 92 found in the GPU's cache.
- **A step**: 11.56 ms + 47.99 µs·T + 14.17 ns·P + 429.3 ns·K, and 7.6 ms more with both prefill and decodes. Fitted on
  46,315 steps that only decoded, the 517 requests, 14 measurements of an idle engine and 1,443 mixed steps.
- **A restore**: 10.3 ms + 23.64 µs a token, and steps stop for 0.80 of it. Fitted on `flatshare-bench tiers` and 36
  restores of 2,000 tokens or more.

T is the tokens a step computes, P the token pairs its attention covers, and K the KV tokens it reads.

## Calibration

`scripts/fit_step_cost.py` fits these times from AIPerf runs. Steps that only decoded, requests that ran alone and
measurements of an idle engine weigh equally in a least-squares fit of the relative error. The other terms are medians,
or a slope, of what it leaves.

For another card, start the engine with `--enable-prompt-tokens-details` and the step sizes the script assumes,
`--max-num-batched-tokens 512` and `--long-prefill-token-threshold 256`. Measure it idle with `flatshare-bench tiers`,
which writes `summary.json`. Then run AIPerf at two or more session counts, each on a fresh engine. `replay-log` finds
where each prompt was cached:

```sh
flatshare-sim replay-log DATA/weka-x32 s8.jsonl --pool-tokens N --cpu-gib G --csv s8.csv  # and s16
uv run --no-project python crates/flatshare-sim/scripts/fit_step_cost.py --costs summary.json \
  s8.jsonl s8.csv s16.jsonl s16.csv > steps.json
```

`--step-costs steps.json --costs summary.json` gives the simulator that card's times. The first five values are also
late planning's `flatshare_jit.step_cost`.

## How close it is

The times are fitted on three runs in arrival order, each on a freshly started engine. A held-out row predicts its run
from the other two.

| Sessions | Run | Requests | First token of resumed turns,<br>p50 / p90 / p99 (ms) | Prompts from GPU / CPU /<br>computed (%) |
|---:|---|---:|---:|---:|
| 8 | measured | 408 | 83 / 400 / 1,463 | 66.6 / 29.0 / 4.4 |
| | simulated | 405 (−0.7%) | 81 / 382 / 1,749 (−3 / −5 / +20%) | 66.1 / 29.5 / 4.4 |
| | held out | 405 | 83 / 400 / 1,772 (−0 / −0 / +21%) | 66.1 / 29.5 / 4.4 |
| 16 | measured | 686 | 132 / 743 / 8,102 | 57.4 / 36.0 / 6.6 |
| | simulated | 691 (+0.7%) | 127 / 685 / 7,776 (−4 / −8 / −4%) | 58.8 / 34.3 / 6.9 |
| | held out | 690 | 125 / 751 / 7,830 (−5 / +1 / −3%) | 59.1 / 33.9 / 7.0 |
| 24 | measured | 1,568 | 173 / 1,345 / 15,172 | 52.9 / 34.3 / 12.9 |
| | simulated | 1,649 (+5.2%) | 142 / 942 / 9,896 (−18 / −30 / −35%) | 55.9 / 32.4 / 11.7 |
| | held out | 1,646 | 137 / 826 / 9,931 (−21 / −39 / −35%) | 55.9 / 32.9 / 11.2 |

At 8 and 16 sessions the simulator is within 10% at p50 and p90. At 24 it is 18 to 35% fast, since restores that overlap
take longer on the card. The card varies too: three runs at 16 sessions gave 743 to 966 ms at p90.

The queue study goes further, to other orders, shorter steps and 40 sessions. The card has run two of the orders at 24
sessions, beside two calls. The simulator, without the calls, serves 22 to 29% more prompt tokens on the same sample.

`make reproduce-calibration EXPORTS=<dir> CORPUS=DATA/weka-x32` writes the table from the runs' exports,
`leaseholder-calibration-exports-2026-10-24.tar.gz` of the
[v0.3 release](https://github.com/StevenWang-CY/flatshare/releases/tag/v0.3).

## What it leaves out

- **Calls.** Only agents are replayed.
- **Preemption.** A request takes its whole reply's blocks at once. vLLM takes them as it decodes, and preempted 0 to 3
  times in a measured run.
- **Stores.** Copies to the CPU tier take no time. vLLM waits for one before it reuses the block, likely what the model
  misses at 24 sessions.
- **Chat template.** The corpus has none, and the engine counted 4 to 5% more prompt tokens.

## Tests

`cargo test -p flatshare-sim` checks each part and, in `tests/subset.rs`, 16 traces end to end against pinned results
and AIPerf's plan, which `scripts/aiperf_reference.py` writes. The traces are from
[semianalysisai/cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)
(Apache-2.0).
