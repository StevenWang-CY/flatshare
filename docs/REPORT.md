# Flatshare: One GPU for Voice Calls and Coding Agents

**Chuyue Wang** · Technical report, version 2.0 · 27 December 2026 ·
[github.com/StevenWang-CY/flatshare](https://github.com/StevenWang-CY/flatshare)

## Abstract

A voice agent needs its GPU for a fraction of a second per turn, and coding agents could use the rest. On vLLM the two
do not share well. Beside 24 coding-agent sessions on a 16 GB card, the 95th percentile of the time from a caller's last
word to the voice agent's first sound grows from 1.8 s to 10.5 s. A waiting turn cannot take KV cache from running
requests, and once admitted it shares every step of its reply with their prefill. Flatshare makes room for the turn
inside the engine's scheduler. A turn preempts background work when the KV cache is full, background prefill stays out
of the reply's first sentence, and the agents' queue serves sessions while their context is still cached. With Flatshare
that percentile is 1.9 s. If at most 5% of the replies may come more than 250 ms after the calls' own 95th percentile,
one card carries 24 agent sessions where tuned vLLM carries two, and serves about three times the agents' tokens. On an
A100 the first two rules alone cut such late replies from 78% to 2%, at no measurable cost to the agents.

## 1. Introduction

A self-hosted voice agent recognizes speech, answers with a language model and speaks the answer. Its GPU is provisioned
for how soon the caller hears that answer, yet it idles for most of a call. Serving systems fill such gaps with
best-effort work [[1](#ref-1), [2](#ref-2), [3](#ref-3)], and coding agents are a natural fit, since nobody waits for a
single one of their requests.

On today's engines the two do not share well. We ran two calls beside 24 Claude Code sessions on one RTX 5060 Ti, with
vLLM [[4](#ref-4)] tuned as an operator would tune it. The median reply starts 4.6 s after the caller stops speaking,
against 1.6 s when the calls have the GPU to themselves, and 90% of the replies miss a latency objective set 250 ms
above the calls' own 95th percentile. The best of 14 other settings, engines and gateways still leaves 44% of them late.

The time goes to two waits inside the engine's scheduler, one for KV cache and one in every step of the reply (§2).
Flatshare removes both there (Figure 1). A third change serves the agents themselves. Their queue runs the sessions
whose context is still cached, which more than pays for the room the calls take.

<picture>
  <source media="(max-width: 767px)" srcset="figures/method-narrow.svg">
  <img src="figures/method.svg" width="100%" alt="Two timelines of the same voice turn. On vLLM the KV cache is full of three agents' blocks when the turn arrives, so the turn waits until agent C ends, and then every step of its reply also carries agents' prefill: the caller hears the reply after a long silence. On Flatshare the turn takes agent C's place at the next step (1), the steps of the reply's first sentence carry no agents' prefill and are short (2), and agent C's blocks come back from their copies in the CPU tier: the silence is a quarter as long.">
</picture>

**Figure 1. Flatshare makes room for a voice turn inside the engine.** Each half shows, from the top, what the caller
hears, who holds the KV cache, its copy on the CPU tier, and the engine's steps. On vLLM the turn waits until agent C
ends, and then shares every step with the agents' prefill. On Flatshare (1) it takes the place of C, the latest arrival,
and (2) no agents' prefill shares a step with its first sentence. C's blocks then load back from the CPU tier. Drawn to
explain, not to scale.

This report makes three contributions:

- **A scheduler for calls beside agents** (§3). Its three rules count tokens and blocks, need no model of the hardware,
  and load into a stock vLLM.
- **A measurement of the whole path** (§5). Latency is read from the sound the caller hears, beside a replay of real
  Claude Code sessions, for Flatshare and 15 configurations that an operator can deploy.
- **A service that runs it** (§4, §6): a gateway, the engine and a voice worker, with a warm spare that takes over the
  calls within a turn.

## 2. Why sharing fails

**The calls.** After the caller's last word, the voice agent decides that the caller has finished, streams the
transcript through the language model, and hands the first complete sentence to speech synthesis. The caller hears
nothing until that sentence is spoken. The time from the caller's last word to the first sound of the reply is the
turn's *voice-to-voice latency*. With the GPU to themselves the calls take 1.62 s at the mean, of which the language
model takes 0.30 s (Figure 2). Their *latency objective* is their own 95th percentile alone plus 250 ms, about 2.0 s
with two callers. A reply that takes longer is *late*, and we ask that at most 5% are.

**The agents.** From here on, *the agents* are the coding agents. An agent alternates model calls with tool calls, and
each model call sends the session so far. In the sessions we replay, scaled down to fit the model (§5.1), the main
agents' median request has 13,900 tokens. What such a request costs depends on where its prefix is. On our card a prompt
of 16,000 tokens takes 3.26 s to compute, 0.51 s to load from host memory and 0.10 s to reuse on the GPU.

<picture>
  <source media="(max-width: 767px)" srcset="figures/report-stages-narrow.svg">
  <img src="figures/report-stages.svg" width="100%" alt="Three stacked bars of the mean voice turn, on an axis of seconds since the caller stopped speaking. The calls alone take 1.62 s, tuned vLLM 5.30 s and Flatshare 1.70 s. On vLLM the wait for the first token takes 2.81 s and the rest of the first sentence 1.07 s. The calls alone need 0.09 s and 0.22 s, and Flatshare 0.11 s and 0.20 s. The other stages differ little.">
</picture>

**Figure 2. The time is lost inside the language model.** A mean voice turn, from the caller's last word to the reply's
first sound, with vLLM and Flatshare beside 24 agent sessions. The two parts in red are the language model's.

**The wait for KV cache.** Beside 24 sessions the agents' running requests fill the KV cache, which holds 36,400 tokens
on this card. A turn needs about 750. vLLM preempts a running request when another running request has to grow, and
never for one that waits [[5](#ref-5)], so the turn waits until an agent finishes. Behind two requests of 18,000 tokens
that took 5 s.

**The wait in every step.** An engine step computes tokens for every running request at once. Chunked prefill
[[6](#ref-6)] bounds how much of a step an agent's prompt may take, but each token of the reply still waits for a chunk.
The reply's tokens then arrive 60 to 66 ms apart, against 16 to 20 ms without.

**A gateway is not enough.** It sees requests, and the two waits are about blocks and steps. Holding back requests that
have not started frees nothing that running ones hold, and aborting running ones throws their work away. Only the
scheduler can take KV cache from a request and keep its work, or decide what shares a step.

## 3. Design

Every request has a priority, 0 for the calls and 2 for the agents, which the gateway sets from the client's key.
Flatshare changes what vLLM's scheduler does with it. Each change is a switch, and with all of them off the scheduler
does what vLLM's does.

### 3.1 KV preemption

When the first waiting request lacks KV cache, it may preempt running requests of a lower priority. The scheduler takes
the latest arrivals of the lowest priority first, as few as make room and at most two in a step. When two would not make
room, it preempts none, so no work is stopped in vain. With the short steps of §3.3 the cache is rarely full when a turn
arrives, and this rule is the guarantee for when it is (§5.4).

A preempted request loses its place and the time to load its blocks back, half a second for 16,000 tokens. The CPU tier
is written through: each block an agent fills is copied to host memory as soon as it is full. Preemption therefore frees
blocks by the next step and copies nothing, and at most the last, unfilled block is computed again.

### 3.2 Held prefill

From the moment a turn is admitted until its reply has 48 tokens, no agents' prefill enters a step (Figure 3). The
turn's own prefill, the load of its cached prefix and its first sentence then run in steps of their own. The hold ends
with the reply if that comes sooner. A turn that does not fit yet holds nothing, and a hold ends after 48 steps in a row
in which its turn computes nothing, so it cannot stall the engine.

<picture>
  <source media="(max-width: 767px)" srcset="figures/report-waits-narrow.svg">
  <img src="figures/report-waits.svg" width="100%" alt="Three stacked bars of a mean voice turn's time inside the language model. On tuned vLLM the first token takes 2.81 s and the first sentence another 1.07 s. With KV preemption they take 0.78 and 1.21 s, and with held prefill as well 0.29 and 0.26 s.">
</picture>

**Figure 3. The two rules remove the two waits.** The two red parts of Figure 2, beside 24 agent sessions, as the rules
are added to tuned vLLM one after the other.

The window has to cover the first sentence, since the caller hears nothing before it is complete. Ours take 15 tokens at
the median and 39 at most, and of 5,571 whole replies all but one ended within 48. With a window of 16 tokens the
reply's later tokens share their steps again, and the 40th comes at 3.8 s instead of 1.0 s at the 95th percentile
(Figure 4). A window longer than the reply costs the agents nothing more.

<picture>
  <source media="(max-width: 767px)" srcset="figures/report-window-narrow.svg">
  <img src="figures/report-window.svg" width="100%" alt="Two plots by the length of the window. The 95th percentile of the time to a reply's 40th token falls from 3.8 s with a window of 16 tokens to 1.0 s with 48, and stays there with 64, while the first token stays at 0.4 s. The agents' prompt tokens a second fall by 8% from a window of 16 to one of 48 and no further.">
</picture>

**Figure 4. A window of 48 tokens covers the reply, and a longer one costs nothing more.** The engine alone, with
replies of 40 tokens beside busy agents. A dot is a run, and a line their mean.

### 3.3 Shorter waits for a step

Smaller changes shorten the waits that remain:

- **Short steps.** A turn that arrives during a step waits for it to end, so a step carries at most 256 tokens instead
  of 512.
- **Early start.** Four changes let a turn begin sooner.
  - *Kept prefixes.* The calls' prefixes stay on the GPU between turns, which saves the load from the CPU tier.
  - *Late planning.* vLLM plans the next step while the current one runs. Flatshare plans it when the current one is
    about to end, so a turn that arrives in between joins it. This part alone needs the card's step times, from a short
    calibration.
  - *An announced turn.* The voice worker tells the engine as soon as the caller stops speaking, before the transcript
    is ready. The agents' prefill then pauses for up to 400 ms.
  - *Blocks before reservations.* An agent's load from the CPU tier reserves its blocks before it starts. A turn may
    take blocks that are only reserved.
- **Held decodes.** Once the turn runs, the agents' decodes pause with their prefill. A step that also decodes an agent
  with 15,000 tokens of context takes 18 to 20 ms, against 13 ms without.

### 3.4 The agents' queue

Nearly all of an agent's request was computed one request earlier. In arrival order, though, with 24 sessions a request
waits longer than the CPU tier keeps its session. By the time it runs, its context is gone and has to be computed again,
which makes the next request wait even longer. With every part but this queue, 90% of the prompt tokens were computed
again, and the median request waited 76 s for its first token.

Operating systems met the same failure as thrashing, and answered it by keeping fewer programs in memory at a time
[[8](#ref-8)]. The agents' queue does this for sessions. It serves the request with the least left to compute, counting
what the GPU and the CPU tier hold. The sessions whose context is cached go first, which keeps it cached.

Alone, that rule would starve a session whose context is gone. A quarter of the prefill therefore goes to the request
that has waited longest, whatever it costs (Algorithm 1). Sessions that lost their context come back one at a time, at a
bounded price to those that still have theirs.

```text
Algorithm 1. The agents' queue, with share s = 1/4 and credit c = 0 at the start.

  1  take the request that has waited longest if c ≥ 0,
     and the one with the least left to compute if not
  2  r ← the tokens it has left to compute
  3  c ← c + s·r, and if it was taken for its wait, c ← c − r
```

The rule needs no clock and no measurement of the card. With s = 1 it is arrival order.

### 3.5 Faster loads from the CPU tier

With the agents' queue the engine loads far more from the CPU tier, 300 GB in a run against 2 GB before. On PCIe 3.0
those loads delay the engine's own steps. The GPU's copy engine runs one copy after another, so the few kilobytes each
step needs wait behind a load of a gigabyte. In a probe, a step of 6 ms took up to 209 ms beside such a load. vLLM has a
compute kernel that copies small pages without the copy engine. Flatshare sends every load through that kernel, and the
step takes 6.1 ms.

## 4. Implementation

**The engine.** A stock vLLM, version 0.32, 0.33 or 0.36, loads the scheduler with `--scheduler-cls` ([how far 0.36 is
tested](../python/flatshare_vllm/README.md#build-it)). A build step makes the scheduler by applying our patches to a
copy of the installed one, so the installed package stays as released. The queue, late planning and the faster loads are
a module beside it. The tests run vLLM's own scheduler on a CPU and hold the patched one to the same schedules whenever
the switches are off. With them on, the patches add at most 1.5 ms to a scheduling call on a 2.1 GHz Xeon, against steps
of 12 ms and more. The queue counts what is cached for at most two waiting requests a step, at 1 to 2.5 ms each, and
keeps the last count of the others. It counts nothing while a call is present. The two rules of §3.1 and §3.2 are
proposed to vLLM in two open pull requests [[9](#ref-9), [10](#ref-10)], and our patches are their revision of 9
November 2026. Two by others propose what the queue and the loads need from vLLM: one counts the CPU tier's hits
[[11](#ref-11)], and one copies a step's own data without the copy engine, so that no load delays it [[12](#ref-12)].

**The gateway.** A Rust gateway with an OpenAI-compatible interface gives each client its class, bounds what each class
may have in flight, and places calls and sessions on the GPUs. It adds 0.12 ms to a call's first token at the median.

**The voice worker.** The calls run on LiveKit Agents [[13](#ref-13)] with Whisper [[14](#ref-14)] and Kokoro
[[15](#ref-15)] on the same GPU. The worker sends the announcement of §3.3.

**Other GPUs.** The scheduler changes contain no code for a particular device, and only the faster loads of §3.5 are
specific to CUDA. A portable configuration covers CUDA, ROCm, Intel and Apple GPUs. It has run on Apple's, where the
first two rules take a call's first token from 1,852 to 127 ms when the agents fill the cache. For ROCm and Intel only
the build is tested.

## 5. Evaluation

### 5.1 Setup

The GPU is an RTX 5060 Ti with 16 GB on a PCIe 3.0 x8 link. It serves the whole voice agent, with Qwen3-4B-Instruct-2507
[[16](#ref-16)] in FP8 on vLLM 0.32, a KV cache of 36,400 tokens and a CPU tier of 20 GiB.

**Calls.** Two scripted callers talk to the voice agent through LiveKit, with 25 turns each and an interruption in 9 of
the 50. Latency is read from the callers' recordings.

**Agents.** AIPerf [[17](#ref-17)] replays recorded Claude Code sessions [[18](#ref-18)] in a closed loop, with their
subagents and pauses. Token blocks are scaled down 32 times, which keeps the prefixes that requests share and fits every
request into the model's context. Unless stated otherwise, 24 sessions replay the traces with the longest contexts.

**Configurations.** *vLLM (tuned)* uses priority scheduling, prefix caching, the CPU tier and steps of 512 tokens, at
most 256 of them from one prompt. The 14 alternatives are four other settings of vLLM, SGLang with and without its host
tier [[19](#ref-19)], and eight gateways. Three cap the agents' requests, one reserves KV cache, one controls flow as
llm-d does [[20](#ref-20)], one is SMG with its priority scheduler [[21](#ref-21)], one defers the agents by the course
of the call, and one aborts those of their requests that have no first token when a turn arrives and submits them again.

**Runs.** A run has 59 replies, 50 to the turns and 9 to the interruptions. Comparisons are made in rounds, in which
every configuration meets the same sample, one draw of the agents' sessions. A round's objective comes from its own run
of the calls alone, and without one it is the median of the other rounds' objectives. The agents' rate is their tokens a
second over the calls' first four minutes. Of these tokens 99.5% are prompt tokens, and cached ones count.

The runs of §5.2 to §5.4 used an earlier form of the agents' queue. It served any request that had waited 120 s, where
Algorithm 1 gives the longest wait a quarter share. §5.5 compares the two.

### 5.2 The calls keep their latency and the agents are served twice as much

<picture>
  <source media="(max-width: 767px)" srcset="figures/report-configurations-narrow.svg">
  <img src="figures/report-configurations.svg" width="100%" alt="A scatter of configurations beside 24 agent sessions: the share of voice replies later than the latency objective, from 0 to 100%, against the agents' tokens a second, from 0 to 9,000. Tuned vLLM, its other settings, SGLang and most gateways lie at 85 to 98% late and 3,300 to 4,300 tokens a second. A gateway that admits one agents' request at a time lies at 69% late, and one that aborts them at 44%. Flatshare's versions run from 89% to 32, 15, 5 and at last 2% late, and the last one serves the agents 7,250 tokens a second.">
</picture>

**Figure 5. Only Flatshare serves the calls on time, and it serves the agents the most.** Every configuration beside 24
agent sessions, better towards the upper left. Each mark is a configuration over all its runs. Flatshare's are numbered
as its parts were added: 1 KV preemption, 2 held prefill, 3 short steps, 4 early start, and 5 the held decodes, the
agents' queue and its faster loads together. A limit on vLLM's queue left 48 of 50 turns unanswered and is not shown.

With every part in place, 3 of 177 replies are late (Figure 5, Table 1). On the same samples the agents are served twice
the tokens that tuned vLLM serves them, and finish two and a half times the requests.

Only two alternatives bring the late replies under 85%. A gateway that lets in one agents' request at a time leaves 69%.
A gateway that aborts the agents' requests leaves 44%, and since each abort sends a request back to the start, one in a
hundred waits more than three minutes for its first token. Steps of 1,024 tokens serve this setting slightly better than
the 512 of tuned vLLM, with 94% late in place of 97 in the same rounds.

**Table 1. Beside 24 agent sessions, Flatshare keeps the calls nearly as fast as alone and serves the agents twice as
much.** Late replies and the calls' p50 are over all replies, and the other values are the median run's. The agents'
requests are those finished in the four minutes, and their wait is for a request's first token. Flatshare ran on three
later samples, and so did the row above it.

| Configuration | Runs | Voice-to-voice<br>p50 / p95 (s) | Late<br>replies | Agents'<br>tokens/s | Agents'<br>requests | Agents' wait<br>p50 / p99 (s) |
|---|---:|---:|---:|---:|---:|---:|
| Calls alone | 5 | 1.62 / 1.78 | 0.3% | none | none | none |
| vLLM (tuned) | 10 | 4.61 / 10.48 | 90% | 3,305 | 69 | 63 / 106 |
| Abort and resubmit | 5 | 2.01 / 2.52 | 44% | 3,332 | 101 | 32 / 193 |
| vLLM (tuned), Flatshare's samples | 3 | 5.18 / 11.17 | 92% | 3,399 | 65 | 67 / 109 |
| **Flatshare** | 3 | **1.69 / 1.87** | **1.7%** | **7,253** | **166** | 4.3 / 133 |

### 5.3 One card carries 24 sessions beside the calls

<picture>
  <source media="(max-width: 767px)" srcset="figures/report-sessions-narrow.svg">
  <img src="figures/report-sessions.svg" width="100%" alt="Two plots against the number of agent sessions beside two calls. With tuned vLLM the late replies grow from 2% at 2 sessions to 10% at 4, 39% at 8, 54% at 12 and 92% at 24, and the agents' tokens a second rise from 2,200 to 6,300 at 12 sessions and fall back to 3,400 at 24. With Flatshare 2% of the replies are late at 4, 12 and 24 sessions, and the agents are served 3,300, 6,900 and 7,300 tokens a second.">
</picture>

**Figure 6. As agent sessions are added, Flatshare keeps the calls on time and the agents served.** Two calls beside
each number of sessions, on the same three samples of the agents. A small mark is a run. A large one is all three
together on the left, and their median on the right. The open mark is Flatshare without the agents' queue.

What sharing is worth depends on how many agents fit beside the calls. Tuned vLLM keeps late replies under 5% with two
sessions, and serves them 2,158 tokens a second (Figure 6). With more sessions it serves more, up to 6,344 at 12, while
54% of the replies are late. At 24 the sessions no longer fit its caches, and the agents' rate falls by half.

Flatshare keeps the late replies at 2% throughout. At 12 sessions it serves the agents as vLLM does, and at 24 it serves
them 7,253 tokens a second. Sample by sample that is 2.9 to 3.4 times what vLLM serves within the 5%, and 1.5 to 2.4
times what it serves at 24 sessions. The replies come about 90 ms later than those of the calls alone, and most of that
comes before the language model, from the speech recognizer under load (Figure 2).

### 5.4 What each part adds

The first four parts lower the late replies, at 2 to 7% of the agents' rate each, and the queue multiplies that rate by
2.5 (Table 2). The queue's row is of a trial version, which could take more of a prompt for cached than the CPU tier
held. The released one leaves 1.7% of the replies late (Table 1).

**Table 2. The first four parts lower the late replies, and the queue multiplies what the agents are served.** An arrow
leads from the configuration before a part to the one with it, on the same samples. The rows ran on different samples,
so one row's end is not the next one's start. Late replies are over all rounds, and tokens/s the median round's. Two of
the last row's rounds are on one sample.

| Part added | Rounds | Late replies | Agents' tokens/s |
|---|---:|---:|---:|
| KV preemption and held prefill | 5 | 88.5% → 31.9% | 3,399 → 3,303 |
| Short steps | 5 | 31.9% → 14.9% | 3,303 → 3,067 |
| Early start | 5 | 18.6% → 5.4% | 3,010 → 2,938 |
| Held decodes, with 2, 4 and 6 callers | 2 | 7.6% → 2.2% | 2,697 → 2,590 |
| The agents' queue, with faster loads | 3 | 2.8% → 6.2% | 3,089 → 7,777 |

KV preemption alone leaves 89% of the replies late, since it shortens the wait for the first token and not the first
sentence (Figure 3). Held prefill shortens both. On the engine alone, the early start and the held decodes take the 95th
percentile of a call's first token from 354 to 88 ms on one RTX 5060 Ti and from 308 to 106 ms on a second one.

Short steps also change how often the first rule acts. With steps of 512 tokens the turns of a run preempt 23 to 38
times. In steps of 256 one agent's prompt takes the whole step, so fewer agents run at once, the cache is rarely full
when a turn arrives, and a run has at most 6 preemptions.

### 5.5 The agents' queue holds up under more sessions

<picture>
  <source media="(max-width: 767px)" srcset="figures/report-queue-narrow.svg">
  <img src="figures/report-queue.svg" width="100%" alt="Three plots against the number of agent sessions. In arrival order the simulated card serves 6,500 prompt tokens a second at 16 sessions, 3,700 at 24 and 3,600 beyond, and the mean wait grows to 135 s at 40. The agents' queue with its earlier rule serves 9,000 at 24 sessions and falls back to 4,700 at 40. With its present one it serves 8,500 to 10,400 at every load, with a mean wait of 21 s at most. On an M5 Max arrival order and the queue serve alike at 6 agents, and from 10 to 20 the queue serves a third to a half more.">
</picture>

**Figure 7. The agents' queue keeps serving as sessions are added, and arrival order does not.** Left and middle, the
agents alone on a simulated RTX 5060 Ti, the mean of three samples. The wait is for a request's first token. The circles
are the runs of Table 2's last row on the card, which carried two calls as well, and on the same sample the simulator
serves 22 to 29% more. Right, two calls beside agents on an M5 Max, where a dot is a run.

In simulation, going from 16 sessions to 24 in arrival order takes 43% off the agents' rate, because only 6% of their
prompt tokens are then still in a cache (Figure 7). The agents' queue serves more with every session added, and at 40
sessions it serves 2.9 times what arrival order does. The mean wait there is 21 s instead of 135 s.

The share is what makes this hold. The earlier rule serves the same at 24 sessions. With more sessions, the requests
that reach the 120 s take most of the prefill, 73% of it at 32 sessions and 93% at 40. At 40 the queue then serves 28%
more than arrival order, and less than half of what it serves with the share. A share limits what the oldest requests
cost, however many there are. In return a session that has lost its context waits longer, up to 15 minutes at 40
sessions.

The order holds on the engine too. On an M5 Max with Qwen3-1.7B and no CPU tier, the queue serves 10 to 20 agents beside
two calls 1.3 to 1.5 times what arrival order does. With 6 agents nearly every context fits in the KV cache, and the
order makes no difference. The simulator replays the same traces with the measured costs of the RTX 5060 Ti.

### 5.6 Other settings

**Table 3. KV preemption and held prefill cut the late replies on an A100 and with longer steps too.** An arrow leads
from vLLM (tuned) to Flatshare with these two rules alone, beside two calls. The settings ran five rounds, and the last
one two.

| Setting | Late replies | Voice-to-voice latency<br>p95 (s) | Agents' tokens/s |
|---|---:|---:|---:|
| RTX 5060 Ti, 16 sessions with shorter contexts | 24% → 16% | 2.52 → 2.05 | 7,131 → 6,815 |
| A100, 24 sessions | 78% → 2% | 4.99 → 1.63 | 8,633 → 8,651 |
| A100, 24 sessions, 2,048-token steps | 53% → 16% | 3.66 → 1.83 | 14,536 → 14,635 |

**A faster card.** An A100 80 GB at the same size of KV cache meets its objective, 1.67 s, with the first two rules
alone (Table 3). At vLLM's default of 2,048 tokens a step the agents are served 40% more on the same samples, and 16% of
the replies are late in place of 53%. At either size the rules change the agents' rate by no more than it varies from
round to round.

**A cache with room.** Sixteen sessions with shorter contexts leave room in the KV cache, and the rules have less to do.
With short steps and early start, 3.4% of the replies are late there.

**More callers.** Over runs with two, four and six callers beside 24 sessions, 2.2% of 720 replies are late once decodes
are held (Table 2). The hold is the limit. When calls overlap so much that one reply's window begins before the last one
ends, at about one reply a second, the agents' prefill stops.

## 6. In service

The service runs on two cards. The first carries both calls and its agents, and the second runs agents and keeps the
speech models loaded, ready to take the calls. When the first engine is killed, the second card answers the calls' next
turn and holds back its agents while it carries a call. In the drills no turn was in flight at that moment and none
failed afterwards, and the killed engine was back after 101 s.

The service has run for 24 hours with the parts up to the short steps, beside at most four agent sessions, a load at
which no turn found the KV cache full. The two cards answered 402 calls and refused 74, nearly all while both lines were
busy. Of 5,058 replies 1.5% were late, no call failed and nothing restarted.

An operator sets three numbers: a window that covers the first sentence of the voice agent in use, and the longest steps
and the most agent sessions that keep the late replies under 5%. Here they are 48 tokens, 256 tokens and 24 sessions.
[PRODUCTION.md](PRODUCTION.md) gives the whole configuration, and [HARDWARE.md](HARDWARE.md) how to qualify another
card.

## 7. Related work

**Online work beside offline work.** ConServe [[1](#ref-1)], HyGen [[2](#ref-2)], Valve [[3](#ref-3)], BROS
[[22](#ref-22)] and Echo [[24](#ref-24)] schedule requests with a latency objective beside best-effort work, and QoServe
[[23](#ref-23)] and ProServe [[25](#ref-25)] serve several classes that each have a target. A spoken reply is useful
only once its first sentence is complete, which sets how long the room has to last, and the agents beside it live on
cached context.

**Preempting for a waiting request.** vLLM's earlier scheduler did so and recomputed what it preempted [[7](#ref-7)].
SGLang [[19](#ref-19)] and an open change to vLLM [[26](#ref-26)] preempt by priority when the number of running
requests is the limit, and a closed change preempted one request at a time until the allocation fits [[27](#ref-27)].
TokenFlow [[28](#ref-28)] and FastServe [[29](#ref-29)] keep the victims' KV cache in host memory, Semantic Scheduling
discards or offloads it [[30](#ref-30)], and Llumnix keeps memory free for urgent requests [[31](#ref-31)]. Flatshare
writes through, as TokenFlow does, so it copies nothing at that moment, and it stops nobody unless the room suffices.

**Keeping prefill out of the way.** Sarathi-Serve bounds the prefill in a step [[6](#ref-6)], and DistServe
[[32](#ref-32)] and Splitwise [[33](#ref-33)] move it to other GPUs. SLOWeave sizes each chunk by the earliest deadline
[[34](#ref-34)], and VoxServe favors the first chunk of speech and those close to their playback deadline
[[35](#ref-35)]. Held prefill ends with the first sentence and touches lower priorities only.

**Agents' KV cache.** InferCept [[36](#ref-36)], TokenCake [[38](#ref-38)], Continuum [[39](#ref-39)] and MORI
[[40](#ref-40)] decide what to keep while an agent waits for a tool, KVFlow [[37](#ref-37)] keeps the prefixes of the
agents that run next in a workflow, and CachedAttention [[41](#ref-41)] and Pensieve [[42](#ref-42)] keep a
conversation's KV cache between turns. The agents' queue leaves eviction as it is and only chooses who runs. SGLang
[[19](#ref-19)] can order its queue by the longest cached prefix, by the least prefill left with its host tier counted,
or by a ratio that grows with the wait. vLLM since 0.34 orders the front of its queue by the hits on the GPU
[[43](#ref-43)]. Ours gives the longest wait a fixed share of the prefill, which bounds what the oldest requests cost at
any load.

**Voice.** Endpoint Anticipation [[44](#ref-44)] and PredGen [[45](#ref-45)] start the language model before the caller
has finished, and Metronome bounds the session cache of full-duplex models [[46](#ref-46)]. The first two shorten the
turn, and Flatshare keeps it short beside other work.

## 8. Limitations

The comparisons use one model of four billion parameters, on a consumer card and on an A100 with the same size of KV
cache. Whether another model or card needs the rules depends on how often its cache is full and how long its steps are.

The callers read scripted lines in synthesized voices, and the end of speech is a fixed pause, so real pauses and
interruptions are not covered. The agents' traces are replayed at a smaller scale, and their rate counts tokens rather
than finished tasks. On the same samples Flatshare's wait at the 99th percentile, 133 s, is longer than vLLM's 109 s
although its median is 4 s instead of 67 s, and what that does to an agent's task is not measured.

The queue with its quarter share was measured on the M5 Max, with a smaller model and no CPU tier, and in simulation
(§5.5). It has yet to be measured on the RTX 5060 Ti beside calls. SGLang 0.5.22 ran with its queue in arrival order,
since that version takes no cache-aware order with priorities, so no other cache-aware queue was compared.

## 9. Conclusion

A voice agent that shares its GPU with coding agents loses its seconds in the engine's scheduler, in waits for KV cache
and for other requests' prefill. Once the scheduler makes room for the turn, and the agents' queue keeps their own
context cached, one 16 GB card carries two calls and 24 coding agents, with the calls nearly as fast as alone.

## References

<a name="ref-1"></a>[1] Y. Qiao et al. [ConServe: Fine-Grained GPU Harvesting for LLM Online and Offline Co-Serving](https://arxiv.org/abs/2410.01228). *ICML 2026*.

<a name="ref-2"></a>[2] T. Sun, P. Wang, and F. Lai. [HyGen: Efficient LLM Serving via Elastic Online-Offline Request Co-location](https://arxiv.org/abs/2501.14808). *NeurIPS 2025*.

<a name="ref-3"></a>[3] F. Liu et al. [Valve: Production Online-Offline Inference Colocation with Jointly-Bounded Preemption Latency and Rate](https://arxiv.org/abs/2604.07874). arXiv:2604.07874, 2026.

<a name="ref-4"></a>[4] W. Kwon et al. [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). *SOSP 2023*.

<a name="ref-5"></a>[5] vLLM issue #40004. [Priority scheduling supports preemption of requests in the running queue by requests in the waiting queue](https://github.com/vllm-project/vllm/issues/40004). 2026.

<a name="ref-6"></a>[6] A. Agrawal et al. [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310). *OSDI 2024*.

<a name="ref-7"></a>[7] vLLM pull request #5958. [Adding priority scheduling](https://github.com/vllm-project/vllm/pull/5958). In vLLM 0.6.2 to 0.10.2.

<a name="ref-8"></a>[8] P. J. Denning. [Thrashing: Its Causes and Prevention](https://doi.org/10.1145/1476589.1476705). *AFIPS Fall Joint Computer Conference, 1968*.

<a name="ref-9"></a>[9] C. Wang. vLLM pull request #65282. [Priority scheduling: preempt lower-priority requests for KV cache space](https://github.com/vllm-project/vllm/pull/65282). Open, 2026.

<a name="ref-10"></a>[10] C. Wang. vLLM pull request #65283. [Priority scheduling: hold lower-priority prefill for first tokens](https://github.com/vllm-project/vllm/pull/65283). Open, 2026.

<a name="ref-11"></a>[11] vLLM pull request #74251. [Cache-aware admission: rank by uncached tokens, counting the CPU offload tier](https://github.com/vllm-project/vllm/pull/74251). Open, 2026.

<a name="ref-12"></a>[12] vLLM pull request #69923. [Copy batch metadata without the H2D copy engine](https://github.com/vllm-project/vllm/pull/69923). Open, 2026.

<a name="ref-13"></a>[13] LiveKit. [LiveKit Agents](https://github.com/livekit/agents), version 1.8.8.

<a name="ref-14"></a>[14] A. Radford et al. [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356). *ICML 2023*.

<a name="ref-15"></a>[15] hexgrad. [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).

<a name="ref-16"></a>[16] A. Yang et al. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388, 2025.

<a name="ref-17"></a>[17] NVIDIA. [AIPerf](https://github.com/ai-dynamo/aiperf), version 0.13.0.

<a name="ref-18"></a>[18] SemiAnalysis. [cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126), traces of Claude Code. 2026.

<a name="ref-19"></a>[19] L. Zheng et al. [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104). *NeurIPS 2024*. Version 0.5.22, with [priority preemption](https://github.com/sgl-project/sglang/pull/8746) and [HiCache](https://github.com/sgl-project/sglang/blob/v0.5.22/docs/docs/advanced_features/hicache.mdx).

<a name="ref-20"></a>[20] llm-d. [Flow control](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/flowcontrol/README.md) in the router of llm-d 1.0.0.

<a name="ref-21"></a>[21] [SMG](https://github.com/smg-project/smg), version 1.13.0.

<a name="ref-22"></a>[22] B. Wan et al. [BROS: Efficient LLM Serving on Hybrid Real-time and Best-effort Requests](https://arxiv.org/abs/2504.09590). *INFOCOM 2026*.

<a name="ref-23"></a>[23] K. Goel et al. [QoServe: Breaking the Silos of LLM Inference Serving](https://arxiv.org/abs/2503.22562). *ASPLOS 2026*.

<a name="ref-24"></a>[24] Z. Wang et al. [Echo: Efficient Co-Scheduling of Hybrid Online-Offline Tasks for Large Language Model Serving](https://arxiv.org/abs/2504.03651). arXiv:2504.03651, 2025.

<a name="ref-25"></a>[25] W. Huang et al. [ProServe: Unified Multi-Priority Request Scheduling for LLM Serving](https://arxiv.org/abs/2512.12928). arXiv:2512.12928, 2025.

<a name="ref-26"></a>[26] vLLM pull request #54530. [Fix priority scheduling: allow waiting high-priority request to preempt running lower-priority one at max_num_seqs](https://github.com/vllm-project/vllm/pull/54530). Open, 2026.

<a name="ref-27"></a>[27] vLLM pull request #40087. [Priority scheduling supports preemption of requests in the running queue by requests in the waiting queue](https://github.com/vllm-project/vllm/pull/40087). Closed, 2026.

<a name="ref-28"></a>[28] J. Chen et al. [TokenFlow: Responsive LLM Text Streaming Serving under Request Burst via Preemptive Scheduling](https://arxiv.org/abs/2510.02758). *EuroSys 2026*.

<a name="ref-29"></a>[29] B. Wu et al. [FastServe: Iteration-Level Preemptive Scheduling for Large Language Model Inference](https://www.usenix.org/conference/nsdi26/presentation/wu-bingyang). *NSDI 2026*.

<a name="ref-30"></a>[30] W. Hua et al. [Semantic Scheduling for LLM Inference](https://arxiv.org/abs/2506.12204). arXiv:2506.12204, 2025.

<a name="ref-31"></a>[31] B. Sun et al. [Llumnix: Dynamic Scheduling for Large Language Model Serving](https://www.usenix.org/conference/osdi24/presentation/sun-biao). *OSDI 2024*.

<a name="ref-32"></a>[32] Y. Zhong et al. [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670). *OSDI 2024*.

<a name="ref-33"></a>[33] P. Patel et al. [Splitwise: Efficient generative LLM inference using phase splitting](https://arxiv.org/abs/2311.18677). *ISCA 2024*.

<a name="ref-34"></a>[34] S. Song et al. [Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving](https://arxiv.org/abs/2609.07883). arXiv:2609.07883, 2026.

<a name="ref-35"></a>[35] K. Kamahori et al. [VoxServe: Streaming-Centric Serving System for Speech Language Models](https://arxiv.org/abs/2602.00269). arXiv:2602.00269, 2026.

<a name="ref-36"></a>[36] R. Abhyankar et al. [InferCept: Efficient Intercept Support for Augmented Large Language Model Inference](https://proceedings.mlr.press/v235/abhyankar24a.html). *ICML 2024*.

<a name="ref-37"></a>[37] Z. Pan et al. [KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows](https://arxiv.org/abs/2507.07400). *NeurIPS 2025*.

<a name="ref-38"></a>[38] Z. Bian et al. [TokenCake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications](https://arxiv.org/abs/2510.18586). *EuroSys 2027*.

<a name="ref-39"></a>[39] H. Li et al. [Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live](https://arxiv.org/abs/2511.02230). *ICLR 2026 Workshop on Lifelong Agents*.

<a name="ref-40"></a>[40] T. Xia et al. [Idleness is Relative: Exploiting Tool-Call Idle Windows for Offloading in Agentic Systems with MORI](https://arxiv.org/abs/2606.00866). arXiv:2606.00866, 2026.

<a name="ref-41"></a>[41] B. Gao et al. [Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention](https://arxiv.org/abs/2403.19708). *USENIX ATC 2024*.

<a name="ref-42"></a>[42] L. Yu, J. Lin, and J. Li. [Stateful Large Language Model Serving with Pensieve](https://arxiv.org/abs/2312.05516). *EuroSys 2025*.

<a name="ref-43"></a>[43] vLLM pull request #54625. [Add cache-aware admission ordering](https://github.com/vllm-project/vllm/pull/54625). Merged 2026.

<a name="ref-44"></a>[44] S. Udupa et al. [Endpoint Anticipation for Low-Latency Spoken Dialogue](https://arxiv.org/abs/2606.13450). *Interspeech 2026*.

<a name="ref-45"></a>[45] S. Li and A. Grover. [PredGen: Accelerated Inference of Large Language Models through Input-Time Speculation for Real-Time Speech Interaction](https://arxiv.org/abs/2506.15556). *COLM 2025*.

<a name="ref-46"></a>[46] J. Meng and B. Li. [Metronome: Bound the Cache, Keep the Beat for Real-Time Interaction Model Serving](https://arxiv.org/abs/2607.02640). arXiv:2607.02640, 2026.

## Appendix

**A. The two configurations.** Both use priority scheduling, prefix caching, a KV cache of 5 GiB, a CPU tier of 20 GiB
that is written through, and contexts of up to 32,768 tokens.

| | vLLM (tuned) | Flatshare |
|---|---|---|
| Tokens in a step | 512 | 256 |
| of one prompt, when others wait | 256 | no limit |
| KV preemption | off | at most 2 requests a step |
| Held prefill, held decodes | off | a reply's first 48 tokens |
| Kept prefixes | off | 3,584 tokens for the calls together, 30 s after a turn |
| Announced turn | off | holds the agents' prefill for up to 400 ms |
| Blocks before reservations | off | on |
| Late planning | off | 30 ms before the running step ends |
| The agents' queue | arrival order | a quarter to the longest wait |
| Loads from the CPU tier | the copy engine | the compute kernel, with 4 programs |

[PRODUCTION.md](PRODUCTION.md#the-configuration) gives each setting by its name.

**B. Records.** The figures and Tables 1 to 3 are computed from the committed records by `make figures` and `make
tables`. [BENCHMARKS.md](BENCHMARKS.md) lists every result with the run it comes from.

| Result | Record in [`benchmarks/results`](../benchmarks/results/README.md) |
|---|---|
| Table 1, Figures 2 and 3 | [`2026-10-24-e2-w5`](../benchmarks/results/2026-10-24-e2-w5/README.md), and [`2026-11-08-envelope`](../benchmarks/results/2026-11-08-envelope/README.md) for Flatshare |
| Table 2 | [`2026-10-28-rounds`](../benchmarks/results/2026-10-28-rounds/README.md), [`2026-11-02-opt-rounds`](../benchmarks/results/2026-11-02-opt-rounds/README.md), [`2026-11-08-envelope`](../benchmarks/results/2026-11-08-envelope/README.md) |
| Table 3 | [`2026-10-24-e2-w5`](../benchmarks/results/2026-10-24-e2-w5/README.md), [`2026-10-26-a100`](../benchmarks/results/2026-10-26-a100/README.md) |
| The 5 s and the 60 to 66 ms of §2 | [`2026-10-24-w5-probes`](../benchmarks/results/2026-10-24-w5-probes/README.md) |
| Figure 4 and the first sentences of §3.2 | [`2026-10-25-window-knee`](../benchmarks/results/2026-10-25-window-knee/README.md), [`2026-10-27-first-sentence`](../benchmarks/results/2026-10-27-first-sentence/README.md) |
| Figure 5 | [`2026-10-23-e2`](../benchmarks/results/2026-10-23-e2/README.md), [`2026-10-27-sweep`](../benchmarks/results/2026-10-27-sweep/README.md) for the gateway that lets in one request, and the records of Tables 1 and 2 |
| Figure 6 | [`2026-10-28-rounds`](../benchmarks/results/2026-10-28-rounds/README.md), and [`2026-11-08-envelope`](../benchmarks/results/2026-11-08-envelope/README.md) for Flatshare |
| Figure 7 | [`2026-12-26-queue`](../benchmarks/results/2026-12-26-queue/README.md) |
| The engine alone in §3.3 and §5.4 | [`2026-11-01-engine-points`](../benchmarks/results/2026-11-01-engine-points/README.md) |
| The M5 Max of §4, and more callers in §5.6 | [`2026-12-02-mlx`](../benchmarks/results/2026-12-02-mlx/README.md), and [`2026-11-02-opt-rounds`](../benchmarks/results/2026-11-02-opt-rounds/README.md) |
| §6 | [`2026-10-28-soak`](../benchmarks/results/2026-10-28-soak/README.md), [`2026-10-28-node-failover`](../benchmarks/results/2026-10-28-node-failover/README.md) |
