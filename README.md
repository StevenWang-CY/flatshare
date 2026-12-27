<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-dark.svg">
    <img src="docs/brand/logo.svg" alt="Flatshare" width="400">
  </picture>
</p>

<h3 align="center">Voice calls and coding agents on one GPU</h3>

<p align="center">
  <a href="https://github.com/StevenWang-CY/flatshare/actions/workflows/ci.yml"><img src="https://github.com/StevenWang-CY/flatshare/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/StevenWang-CY/flatshare/releases/latest"><img src="https://img.shields.io/github/v/release/StevenWang-CY/flatshare?color=57606a" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-57606a" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="docs/REPORT.md"><b>Technical report</b></a> |
  <a href="docs/ARCHITECTURE.md"><b>Architecture</b></a> |
  <a href="docs/BENCHMARKS.md"><b>Benchmarks</b></a> |
  <a href="docs/PRODUCTION.md"><b>Deployment</b></a>
</p>

Flatshare is a serving system for low-latency voice agents and high-throughput coding agents on one GPU, built on vLLM.
The voice agent needs the GPU for a fraction of a second per turn, and the coding agents use the rest.

On vLLM the two do not share well. Beside 24 coding-agent sessions on a 16 GB RTX 5060 Ti, the 95th percentile of a
caller's wait for an answer grows from 1.8 to 10.5 seconds. The time is lost in the engine's scheduler, so that is where
Flatshare acts: a waiting turn takes the KV cache it needs, background work stays out of the reply's first sentence, and
the agents' queue keeps their context cached.

<picture>
  <source media="(max-width: 767px)" srcset="docs/figures/turn-narrow.svg">
  <img src="docs/figures/turn.svg" width="100%" alt="Two timelines of the same voice turn. On vLLM the KV cache is full of three agents' blocks when the turn arrives, so the turn waits until agent C ends, and then every step of its reply also carries agents' prefill: the caller hears the reply after a long silence. On Flatshare the turn takes agent C's place at the next step (1), the steps of the reply's first sentence carry no agents' prefill and are short (2), and agent C's blocks come back from their copies in the CPU tier: the silence is a quarter as long.">
</picture>

One voice turn beside three coding agents. (1) It takes agent C's place at the next step. (2) No agents' prefill shares
a step with the reply's first sentence, and C's blocks then load back from host memory.

## Results

Two calls beside 24 Claude Code sessions, replayed from recorded traces, on one RTX 5060 Ti with Qwen3-4B:

| | Voice-to-voice latency, p95 | Late replies | Agents' tokens/s |
|---|---:|---:|---:|
| Calls alone | 1.78 s | 0.3% | none |
| vLLM (tuned) | 10.48 s | 90% | 3,305 |
| **Flatshare** | **1.87 s** | **1.7%** | **7,253** |

A reply is late when it takes longer than the calls' own p95 plus 250 ms. The agents' tokens are those of their prompts,
cached ones included, and of their output. Keeping late replies under 5%, tuned vLLM carries two agent sessions beside
the calls. Flatshare carries 24, and serves about three times the tokens that vLLM serves its two:

<picture>
  <source media="(max-width: 767px)" srcset="docs/figures/report-sessions-narrow.svg">
  <img src="docs/figures/report-sessions.svg" width="100%" alt="Two plots against the number of agent sessions beside two calls. With tuned vLLM the late replies grow from 2% at 2 sessions to 10% at 4, 39% at 8, 54% at 12 and 92% at 24, and the agents' tokens a second rise from 2,200 to 6,300 at 12 sessions and fall back to 3,400 at 24. With Flatshare 2% of the replies are late at 4, 12 and 24 sessions, and the agents are served 3,300, 6,900 and 7,300 tokens a second.">
</picture>

The best of 14 other engines, settings and gateways still leaves 44% of the replies late. On an A100, KV preemption and
held prefill alone cut the late replies from 78% to 2% at the same agent throughput. Flatshare's runs used an earlier
form of the agents' queue, which the [technical report](docs/REPORT.md) compares with today's.

## How it works

1. **KV preemption.** A waiting turn preempts the latest background request when the KV cache is full. That request's
   blocks are already copied to host memory, so it loads them back later instead of computing them again.
2. **Held prefill.** No background prefill enters the engine's steps until the reply has the 48 tokens that cover its
   first sentence.
3. **The agents' queue.** The request with the least left to compute goes first, which keeps cached sessions cached. A
   quarter of the work goes to whoever has waited longest, so no session starves.

The scheduler loads into a stock vLLM 0.32, 0.33 or 0.36 with `--scheduler-cls` ([how far 0.36 is
tested](python/flatshare_vllm/README.md#build-it)). The first two rules are proposed upstream as
[#65282](https://github.com/vllm-project/vllm/pull/65282) and [#65283](https://github.com/vllm-project/vllm/pull/65283).

## Quick start

**The whole service on one machine**: the engine and the gateway for Apple silicon, CUDA, ROCm or Intel, and on Apple
silicon the speech models too, installed and checked step by step in [deploy/portable](deploy/portable/README.md).

**The scheduler alone, in your vLLM:**

```sh
pip install vllm==0.33.0
git clone https://github.com/StevenWang-CY/flatshare && cd flatshare
python python/flatshare_vllm/src/flatshare_vllm/build.py make-room ~/flatshare-scheduler

PYTHONPATH=~/flatshare-scheduler vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --max-model-len 32768 --max-num-seqs 256 --max-num-batched-tokens 256 \
  --scheduling-policy priority --enable-prefix-caching \
  --scheduler-cls flatshare_make_room_serve.AsyncScheduler \
  --additional-config.make_room.max_preemptions_per_step 2 \
  --additional-config.make_room.budget_cap true \
  --additional-config.make_room.budget_cap_tokens 48 \
  --additional-config.make_room.decode_hold_tokens 48 \
  --additional-config.flatshare_queue.oldest_share 0.25
```

On vLLM 0.36 add `--block-size 16` ([why](python/flatshare_vllm/README.md#build-it)).

Send `"priority": 0` with a call's requests and `"priority": 2` with background work. To see the difference, run the
probe against vLLM with and without the scheduler. It fills the KV cache with long requests and times a voice turn:

```sh
python python/flatshare_vllm/scripts/probe.py http://127.0.0.1:8000 kv
```

On an RTX 5060 Ti with the FP8 checkpoint, the turn's first token comes after 1.78 s on vLLM and 0.19 s with the
scheduler, measured before the queue was added ([record](benchmarks/results/2026-11-02-port-v0.33.0/README.md)).
[PRODUCTION.md](docs/PRODUCTION.md) adds the gateway and the CPU tier, without which a preempted request is computed again.

## Repository

| Directory | What it holds |
|---|---|
| [`python/flatshare_vllm`](python/flatshare_vllm/README.md) | The scheduler: the patches to vLLM, their build, and the engine's serving module |
| [`crates/flatshare-gateway`](crates/flatshare-gateway/README.md) | The gateway: classes, limits, placement and failover |
| [`crates/flatshare-sim`](crates/flatshare-sim/README.md) | The simulator of the engine's KV cache and queue |
| [`python/flatshare_voice`](python/flatshare_voice/README.md) | The LiveKit voice worker, and the callers that measure it |
| [`python/flatshare_bench`](python/flatshare_bench/README.md) | The measurement tools and the figures |
| [`deploy/`](deploy/README.md), [`ops/`](ops/README.md) | What each host runs, and how it is operated |
| [`benchmarks/`](benchmarks/README.md) | The experiments' definitions and the records behind every number |

`make check` builds and tests everything that needs no GPU ([CONTRIBUTING.md](CONTRIBUTING.md)).

## Citation

```bibtex
@software{wang_flatshare_2026,
  author  = {Wang, Chuyue},
  title   = {Flatshare},
  year    = {2026},
  version = {2.0.0},
  url     = {https://github.com/StevenWang-CY/flatshare}
}
```

Flatshare is an independent project under the [Apache License 2.0](LICENSE) and is not affiliated with vLLM, LiveKit or
the other projects it names. The software and models it runs keep their own licenses ([THIRD-PARTY.md](THIRD-PARTY.md)).
