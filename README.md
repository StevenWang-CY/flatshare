<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-dark.svg">
    <img src="docs/brand/logo.svg" alt="Flatshare" width="400">
  </picture>
</p>

<h3 align="center">Talk with your coding agent while it works</h3>

<p align="center">
  <a href="https://github.com/StevenWang-CY/flatshare/actions/workflows/ci.yml"><img src="https://github.com/StevenWang-CY/flatshare/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/StevenWang-CY/flatshare/releases/latest"><img src="https://img.shields.io/github/v/release/StevenWang-CY/flatshare?color=57606a" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-57606a" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="#start"><b>Start</b></a> |
  <a href="docs/ARCHITECTURE.md"><b>Architecture</b></a> |
  <a href="#calls-and-agents-on-one-gpu"><b>The service on a GPU</b></a> |
  <a href="docs/REPORT.md"><b>Technical report</b></a> |
  <a href="docs/README.md"><b>All documents</b></a>
</p>

Flatshare puts you on a call with Claude Code. It runs the tests in your repository, and meanwhile you ask how far they
are, or put in "don't touch the database yet". The voice is a full-duplex model on your Mac. It listens while it speaks,
answers from what the agent is doing at that moment, and passes on what is for the agent, who has read it before its
next action.

<picture>
  <source media="(max-width: 767px) and (prefers-color-scheme: dark)" srcset="docs/brand/talk-narrow-dark.png">
  <source media="(max-width: 767px)" srcset="docs/brand/talk-narrow.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/talk-dark.png">
  <img src="docs/brand/talk.png" width="100%" alt="The page during a talk. A timeline of the last minute has a row for you, one for the voice and one for the agent. You ask the agent to run the tests and fix what fails, and it runs them for 20 seconds. Meanwhile you ask how it is going, and the voice answers: 5 passed and 2 failed so far. Then you say that it must not touch the database yet. The agent's next step is dashed, because it was turned back, and beside the conversation the agent writes that it won't touch shop.db.">
</picture>

At the top is the last minute: what you said, what the voice said, and what the agent did. A blue line leads from your
words to the moment when the agent had read them. The dashed step was turned back, because you had just spoken.

## Start

On a Mac with Apple silicon and 6 GB of free memory, with [uv](https://docs.astral.sh/uv/getting-started/installation)
and [Claude Code](https://code.claude.com/docs/en/setup):

```sh
git clone https://github.com/StevenWang-CY/flatshare && cd flatshare
./talk ~/your/repository
```

The first start downloads 7 GB of models. Then a page opens and asks for the microphone, and you say what you want done.
Add `--language zh`, or change it on the page, to speak Chinese. [The talk's page](python/flatshare_talk/README.md) has
the options and what else you can say.

## Whoever speaks goes first

This one rule shapes the whole system.

- **In the conversation.** You can talk over the voice at any time. It makes room and falls silent, and news of the work
  waits until you have had your answer.
- **In the work.** From your first syllable until the agent has read what you said, it starts nothing that could change
  anything. A test run that is under way goes on.
- **On the GPU.** Where calls and agents share a server, a call's turn takes the memory and the steps it needs, and the
  agents get everything else.

How long you wait, in seven rehearsed talks with the real voice model and the real agent, on a MacBook Pro with an M5 Max
that other programs were using too ([record](benchmarks/results/2026-12-28-talk/README.md)):

| | Median | Longest |
|---|---:|---:|
| From your last word to the voice's answer | 1.1 s | 1.7 s |
| From your last word until the agent has read it | 2.1 s | 2.7 s |
| The same at the start of a talk | 4.2 s | 6.0 s |
| From your first word over the voice until it is silent | 1.0 s | 1.1 s |

## Calls and agents on one GPU

The talk serves one person. Behind a phone number or an app there are many, and their calls share a GPU with coding
agents. On vLLM the two do not share well: beside 24 coding-agent sessions on a 16 GB RTX 5060 Ti, the 95th percentile
of a caller's wait for an answer grows from 1.8 to 10.5 seconds. Flatshare's scheduler for vLLM lets a waiting turn take
the KV cache it needs, keeps background work out of the steps of its first sentence, and queues the agents so that their
context stays cached.

<picture>
  <source media="(max-width: 767px)" srcset="docs/figures/turn-narrow.svg">
  <img src="docs/figures/turn.svg" width="100%" alt="Two timelines of the same voice turn. On vLLM the KV cache is full of three agents' blocks when the turn arrives, so the turn waits until agent C ends, and then every step of its reply also carries agents' prefill: the caller hears the reply after a long silence. On Flatshare the turn takes agent C's place at the next step (1), the steps of the reply's first sentence carry no agents' prefill and are short (2), and agent C's blocks come back from their copies in the CPU tier: the silence is a quarter as long.">
</picture>

Two calls beside 24 Claude Code sessions, replayed from recorded traces with Qwen3-4B:

| | Voice-to-voice latency, p95 | Late replies | Agents' tokens/s |
|---|---:|---:|---:|
| Calls alone | 1.78 s | 0.3% | none |
| vLLM (tuned) | 10.48 s | 90% | 3,305 |
| **Flatshare** | **1.87 s** | **1.7%** | **7,253** |

A reply is late when it takes longer than the calls' own p95 plus 250 ms. The agents' tokens are those of their prompts,
cached ones included, and of their output. Flatshare's runs used an earlier form of the agents' queue, which the
[technical report](docs/REPORT.md) compares with today's. The rules are proposed upstream as
[#65282](https://github.com/vllm-project/vllm/pull/65282) and
[#65283](https://github.com/vllm-project/vllm/pull/65283).

| To | Go to |
|---|---|
| Load the scheduler into your vLLM and see the difference | [`flatshare_vllm`](python/flatshare_vllm/README.md#try-it) |
| Run the engine, the gateway and the speech models on one machine: Apple silicon, CUDA, ROCm or Intel | [Portable node](deploy/portable/README.md) |
| Serve your own calls | [Production](docs/PRODUCTION.md) |

## Repository

| Directory | What it holds |
|---|---|
| [`python/flatshare_talk`](python/flatshare_talk/README.md) | The talk: the page, the voice, the floor, and Claude Code between them |
| [`python/flatshare_vllm`](python/flatshare_vllm/README.md) | The scheduler: the patches to vLLM, their build, and the engine's serving module |
| [`crates/flatshare-gateway`](crates/flatshare-gateway/README.md) | The gateway: classes, limits, placement and failover |
| [`crates/flatshare-sim`](crates/flatshare-sim/README.md) | The simulator of the engine's KV cache and queue |
| [`python/flatshare_voice`](python/flatshare_voice/README.md) | The LiveKit voice worker for calls, and the callers that measure it |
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
  version = {3.0.0},
  url     = {https://github.com/StevenWang-CY/flatshare}
}
```

Flatshare is an independent project under the [Apache License 2.0](LICENSE). It is not affiliated with Anthropic, vLLM,
LiveKit or the other projects it names. The software and models it runs keep their own licenses
([THIRD-PARTY.md](THIRD-PARTY.md)).
