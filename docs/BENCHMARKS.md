# Benchmarks

Every number Flatshare publishes, by the question it answers, with the record it comes from. The [report](REPORT.md)
argues from those of the service, and this page is for looking one up. The records are in
[`benchmarks/results`](../benchmarks/results/README.md), one directory a study, and `make figures` and `make tables`
draw the figures and compute eight of the tables from them.

- [The talk](#the-talk)
- [How the calls and the agents are measured](#how-the-calls-and-the-agents-are-measured)
- [Two calls beside 24 agent sessions](#two-calls-beside-24-agent-sessions)
- [What an operator can deploy without Flatshare](#what-an-operator-can-deploy-without-flatshare)
- [What each part adds](#what-each-part-adds)
- [A call on the engine alone](#a-call-on-the-engine-alone)
- [The agents' queue](#the-agents-queue)
- [How many sessions one card carries](#how-many-sessions-one-card-carries)
- [Other settings](#other-settings) and [Apple silicon](#apple-silicon)
- [Two cards](#two-cards), [a day of service](#a-day-of-service) and
  [what happens when a part fails](#what-happens-when-a-part-fails)
- [What things cost](#what-things-cost)
- [What was tried and not adopted](#what-was-tried-and-not-adopted)

## The talk

How long you wait in the default mode, with a local voice and a hosted coding model. The talks are held
in silence: macOS's voices say your lines, and nobody has to listen. The machine is a MacBook Pro with an M5 Max, in use
by other programs meanwhile.

| | Median | Longest |
|---|---:|---:|
| From your last word to the voice's answer | 1.1 s | 1.7 s |
| From your last word until the agent has read it | 2.1 s | 2.7 s |
| The same at the start of a talk | 4.2 s | 6.0 s |
| From your first word over the voice until it is silent | 1.0 s | 1.1 s |

How the voice takes single remarks, each said by two of macOS's voices in a session of its own. Mostly an agent seems to
run the tests, and questions about its work come at seven other points too. What is for the agent is said once more over
the voice, a second after it has begun to tell how the work is going:

| | English | Chinese |
|---|---:|---:|
| Words for the agent, passed on | 36 of 36 | 44 of 46 |
| The same, said over the voice | 36 of 36 | 44 of 46 |
| Questions about the work, answered | 71 of 76 | 75 of 82 |
| Words for nobody, left alone | 4 of 6 | 5 of 6 |
| Letters wrong in what was passed on, as the scribe wrote it | 0.8% | 1.6% |
| Letters wrong in what was passed on, as the voice model wrote it | 1.8% | 24.5% |
| Answer after, median | 1.4 s | 1.3 s |
| Passed on after, median | 2.0 s | 2.0 s |
| Voice silent after your first word over it, median | 0.9 s | 1.0 s |

"Words for nobody" are a "thanks", an "mm-hmm", and "I was talking to someone else". That last one it passed on in three
of four cases, and an agent judges it. Of the 158 questions seven got a wrong answer, such as "No, 2 failed and 18
passed" to "Are the tests done?" Five in Chinese went to the agent, which answers them too. "What does idempotent mean?"
it answered itself in Chinese, all four times and wrongly. The agent learns of that and [puts it
right](../benchmarks/results/2026-12-28-talk/README.md#before-you-have-heard-the-question).

The voice model has 80 ms for each block of sound. In the ten talks it took 18 ms at the median, and 31 to 103 ms at the
95th percentile. Its own sound never came too late.

The [v3.0 record](../benchmarks/results/2026-12-28-talk/README.md) includes the talks and voice examination.

### Both models on the Mac

With `--local`, the same voice shares the GPU with Qwen3.5-9B in four bits. Claude Code runs the tools.
The [local record](../benchmarks/results/2026-12-29-local/README.md) separates the wait for an answer,
the moment a new instruction reached the agent and what the agent actually did.

In the [first eight shop rehearsals](../benchmarks/results/2026-12-29-local/README.md#waiting),
each scheduler ran two English and two Chinese talks with the same 256-token batch limit. The agent
used six tools and received every turn, even a question the voice could answer on its own. The table
gives median / longest in seconds for observed replies and reads. Only the spoken lines count. If a
test never reports two failures, the next question never comes.

| Scheduler | Voice replies | Wait for voice | First agent read | Later reads | Playback gaps |
|---|---:|---:|---:|---:|---:|
| Flatshare | 16/16 | 1.12 / 2.71 | 7.21 / 8.25 | 6.45 / 15.46 (12/12) | 0 |
| vLLM | 11/12 | 1.19 / 1.99 | 4.23 / 6.51 | 3.12 / 6.29 (7/8) | 1 of 240 ms |

The model chose different commands in each run. Six of eight [changed the database](../benchmarks/results/2026-12-29-local/README.md#what-happened)
before permission. One run never got past the opening cue and another left the wrong migration names.
The latter also exposed a test environment problem with SQLite. These observations use the earlier
rule that kept renewing through the pause before a voice reply. The record separates the repeats
with the corrected environment and the current rule.

In the [four repeats](../benchmarks/results/2026-12-29-local/README.md#what-happened), each scheduler
ran one talk per language. Flatshare answered all seven spoken lines, vLLM all eight. Neither had a gap.
Median voice times were 1.20 and 1.19 s respectively. Later reads took 6.27 and 4.67 s. One run wrote
early, one left an incomplete migration, one made no change and one emptied the database after a correct
migration. In that last run the 20 tests passed both before and after the agent rebuilt the file.
We checked every trial for empty or missing samples after finding this case.

To measure the scheduler alone we [repeated four remarks](../benchmarks/results/2026-12-29-local/README.md#reading-long-prompts-alongside-speech)
beside fresh prompts of about 9,000 tokens. With quick follow-ups in `policy-4`, the median wait for a
voice reply was 1.43 s with the current rule and 1.62 s with no signals. Neither had a playback gap.
The median wait for the first prompt's content went from 7.03 to 28.70 s. The effect depends on load
and how close together the remarks are.

In the [interactive page trials](../benchmarks/results/2026-12-29-local/README.md#on-the-page), a scripted operator
could inspect and refuse a command. In `web-en1` the agent acknowledged permission at 80.247 s, the operator
approved the migration at 86.204 s and the first change appeared at 86.240 s. The 20 original tests passed.
Four of five diagnostic trials passed the independent checks, two in each language. Both English
requests named `make test`. The Chinese requests asked to run the tests without naming a command.
SQLite could not open the file in `web-zh1`. With the broad request to fix the tests,
neither language reached the second cue under the same decision rules.

## How the calls and the agents are measured

The reference machine has an RTX 5060 Ti with 16 GB on PCIe 3.0 x8, in a host with two 1.7 GHz Xeon E5-2609 v4. It
serves the whole voice agent: Qwen3-4B in FP8 on vLLM 0.32.0 with a KV cache of 36,400 tokens and a CPU tier of 20 GiB,
Whisper large-v3-turbo and Kokoro-82M. A second host runs LiveKit, the gateway and the load.

**A run** is one configuration beside its load. Two scripted callers take 25 turns each and interrupt the agent in 9 of
the 50, which gives 59 replies. Voice-to-voice latency is read from the callers' recordings, and a turn that is not
answered in 30 s counts as 30 s. The agents are 24 sessions of
[recorded Claude Code work](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126), replayed by AIPerf in
a closed loop with their own pauses, at most 120 s. Token blocks are scaled down 32 times, which keeps the prefixes that
requests share. The sessions come from the 48 traces with the longest contexts, 13,900 tokens at the main agents' median
request. "Shorter contexts" means the whole corpus, 7,900 tokens.

**A round** runs every configuration on the same sample of the agents. **A reply is late** when it takes longer than the
calls alone at their 95th percentile plus 250 ms, measured in the same round where the round has calls alone, and
otherwise at the record's median. **The agents' rate** is their tokens a second, prompt and completion, over the calls'
first four minutes.

## Two calls beside 24 agent sessions

| Configuration | Runs | Voice-to-voice<br>p50 / p95 (s) | Late<br>replies | Agents'<br>tokens/s | Agents'<br>requests | Agents' wait<br>p50 / p99 (s) |
|---|---:|---:|---:|---:|---:|---:|
| Calls alone | 5 | 1.62 / 1.78 | 0.3% | none | none | none |
| vLLM (tuned) | 10 | 4.61 / 10.48 | 90% | 3,305 | 69 | 63 / 106 |
| Abort and resubmit | 5 | 2.01 / 2.52 | 44% | 3,332 | 101 | 32 / 193 |
| vLLM (tuned), Flatshare's samples | 3 | 5.18 / 11.17 | 92% | 3,399 | 65 | 67 / 109 |
| **Flatshare** | 3 | **1.69 / 1.87** | **1.7%** | **7,253** | **166** | 4.3 / 133 |

Late replies and the calls' p50 are over all replies, and the other values are the median run. The agents' requests are
those finished in the four minutes, and their wait is for a request's first token. Flatshare and the row above it ran on
three later samples. Records:
[the main comparison](../benchmarks/results/2026-10-24-e2-w5/README.md) and
[the release](../benchmarks/results/2026-11-08-envelope/README.md).

## What an operator can deploy without Flatshare

| Configuration | Runs | p95 (s) | Late<br>replies | Agents'<br>tokens/s |
|---|---:|---:|---:|---:|
| vLLM, tuned: 512-token steps, at most 256 tokens of one prompt | 5 | 10.14 | 97% | 3,552 |
| vLLM, 1,024-token steps | 5 | 8.79 | 94% | 3,888 |
| vLLM, a tenth of the KV cache kept free | 1 | 10.65 | 90% | 3,649 |
| vLLM, at most 8,192 queued tokens | 1 | 30.00 | 96% | 5,584 |
| vLLM with #54530, 12 running requests | 1 | 10.93 | 95% | 3,624 |
| SGLang, priority preemption | 1 | 12.05 | 90% | 3,577 |
| SGLang, with its host tier | 5 | 11.95 | 86% | 4,330 |
| Gateway: one agents' request at a time | 1 | 4.42 | 69% | 3,357 |
| Gateway: at most 2 | 1 | 8.57 | 92% | 3,446 |
| Gateway: at most 8 | 1 | 9.88 | 97% | 3,586 |
| Gateway: 2,048 tokens of KV cache reserved | 5 | 5.67 | 95% | 3,551 |
| Gateway: llm-d's flow control | 1 | 10.99 | 98% | 3,684 |
| Gateway: SMG | 1 | 11.05 | 98% | 3,446 |
| Gateway: agents deferred by the course of the call | 3 | 10.99 | 94% | 3,633 |
| Gateway: agents' requests aborted and resubmitted | 5 | 2.59 | 39% | 3,593 |

Beside 24 agent sessions on one sample. The limit on queued tokens left 48 of 50 turns unanswered. The gateway that
aborts requests kept a request of an agent waiting for 160 s at the 99th percentile. Except for the gateway that lets in
one request, these runs had no warm-up turn, which every later run has. Records: [every
configuration](../benchmarks/results/2026-10-23-e2/README.md), and [the
sweep](../benchmarks/results/2026-10-27-sweep/README.md) for the gateway that lets in one request.

## What each part adds

| Part added | Rounds | Late replies | Agents' tokens/s |
|---|---:|---:|---:|
| KV preemption and held prefill | 5 | 88.5% → 31.9% | 3,399 → 3,303 |
| Short steps | 5 | 31.9% → 14.9% | 3,303 → 3,067 |
| Early start | 5 | 18.6% → 5.4% | 3,010 → 2,938 |
| Held decodes, with 2, 4 and 6 callers | 2 | 7.6% → 2.2% | 2,697 → 2,590 |
| The agents' queue, with faster loads | 3 | 2.8% → 6.2% | 3,089 → 7,777 |

Each row compares a part with the configuration before it, on the same samples of the agents. Late replies are over all
rounds, and the agents' rate is the median round's. The last row ran the queue's trial version, twice on one sample and
once on another. The released version is in the table of [sessions](#how-many-sessions-one-card-carries). Records:
[the first two rows](../benchmarks/results/2026-10-28-rounds/README.md),
[the next two](../benchmarks/results/2026-11-02-opt-rounds/README.md) and
[the last](../benchmarks/results/2026-11-08-envelope/README.md).

## A call on the engine alone

A call's request is sent straight to the engine, without speech, beside agents whose next request follows the last at
once.

| Beside | vLLM (tuned) | KV preemption | and held prefill |
|---|---:|---:|---:|
| Two agents of 18,000 tokens that fill the KV cache: first token | 4.9 to 5.0 s | 0.22 to 0.29 s | 0.22 to 0.29 s |
| Three agents that prefill: between two tokens of the reply | 60 to 66 ms | 60 to 65 ms | 16 to 20 ms |
| Closed loop, fresh prompts: first token, p95 | 6.83 s | 4.11 s | 0.39 s |
| Closed loop, growing prompts: first token, p95 | 7.16 s | 1.07 s | 0.36 s |

Record: [the probes](../benchmarks/results/2026-10-24-w5-probes/README.md).

**The window.** With replies of 40 tokens, the 40th token's p95 falls from 3.76 s at a window of 16 tokens to 1.04 s at
48 and 1.02 s at 64, and the agents' prompt rate by 8% from 16 to 48 and no further. The calls' own replies ran 23
tokens at the median and 52 at most, and their first sentences 15 at the median and 39 at most. Records:
[the window](../benchmarks/results/2026-10-25-window-knee/README.md) and
[the first sentences](../benchmarks/results/2026-10-27-first-sentence/README.md).

**The shorter waits**, each added to the row above it, with 48-token replies beside 12 agents:

| Configuration | First token p50 / p95 | 48th token p95 | Agents' computed tokens/s |
|---|---:|---:|---:|
| Both rules, short steps | 175 / 354 ms | 1,226 ms | 2,718 |
| + kept prefixes | 122 / 230 ms | 1,136 ms | 2,761 |
| + late planning | 98 / 185 ms | 1,050 ms | 2,675 |
| + announced turns | 63 / 98 ms | 982 ms | 2,628 |
| + blocks before reservations | 64 / 92 ms | 998 ms | 2,625 |
| + held decodes | 66 / 88 ms | 722 ms | 2,604 |

Record: [the engine points](../benchmarks/results/2026-11-01-engine-points/README.md).

## The agents' queue

In arrival order 90% of the agents' prompt tokens were computed again at 24 sessions, and the median agent waited 76 s
for its first token. With the least left first, 20% were, and the median wait was 4.5 s.

**In simulation**, the agents alone on the reference card for half an hour, the mean of three samples and the longest
wait of all. On the card itself, beside two calls, the first two orders served 3,084 and 7,773 prompt tokens a second at
24 sessions of the third sample, where the simulator serves 3,984 and 9,494.

| The agents' queue | Sessions | Prompt<br>tokens/s | Prompt<br>computed | Mean<br>wait | Longest<br>wait |
|---|---:|---:|---:|---:|---:|
| Arrival order | 16 | 6,543 | 32% | 13 s | 77 s |
| Least left first, at most 120 s | 16 | 8,727 | 13% | 3.5 s | 139 s |
| Least left first, no bound | 16 | 8,761 | 12% | 3.4 s | 208 s |
| Least left first, a quarter to the oldest | 16 | 8,544 | 13% | 3.7 s | 124 s |
| Arrival order | 24 | 3,737 | 94% | 59 s | 130 s |
| Least left first, at most 120 s | 24 | 9,049 | 20% | 8.9 s | 162 s |
| Least left first, no bound | 24 | 9,422 | 19% | 8.1 s | 1,857 s |
| Least left first, a quarter to the oldest | 24 | 9,001 | 20% | 8.9 s | 326 s |
| Arrival order | 32 | 3,632 | 98% | 99 s | 171 s |
| Least left first, at most 120 s | 32 | 7,164 | 35% | 28 s | 199 s |
| Least left first, no bound | 32 | 10,722 | 17% | 15 s | 1,908 s |
| Least left first, a quarter to the oldest | 32 | 10,126 | 18% | 16 s | 632 s |
| Arrival order | 40 | 3,621 | 98% | 135 s | 205 s |
| Least left first, at most 120 s | 40 | 4,651 | 72% | 75 s | 242 s |
| Least left first, no bound | 40 | 10,855 | 18% | 18 s | 1,903 s |
| Least left first, a quarter to the oldest | 40 | 10,386 | 19% | 21 s | 906 s |

**On an M5 Max**, two calls beside agents with Qwen3-1.7B and a KV cache of 37,440 tokens, two runs of 130 s:

| The agents' queue | Agents | Prompt<br>tokens/s | Prompt<br>computed | Mean<br>wait | Longest<br>wait | Calls' first<br>token p95 |
|---|---:|---:|---:|---:|---:|---:|
| Arrival order | 6 | 9,178 | 23% | 0.5 s | 6 s | 198 ms |
| Least left first, a quarter to the oldest | 6 | 9,028 | 22% | 0.5 s | 6 s | 220 ms |
| Arrival order | 10 | 4,684 | 80% | 5.2 s | 13 s | 290 ms |
| Least left first, a quarter to the oldest | 10 | 6,272 | 54% | 3.4 s | 23 s | 260 ms |
| Arrival order | 14 | 4,098 | 98% | 11 s | 21 s | 257 ms |
| Least left first, a quarter to the oldest | 14 | 5,844 | 61% | 6.1 s | 46 s | 336 ms |
| Arrival order | 20 | 4,236 | 100% | 14 s | 26 s | 261 ms |
| Least left first, a quarter to the oldest | 20 | 6,456 | 56% | 9.1 s | 58 s | 250 ms |

Records: [the queue's orders](../benchmarks/results/2026-12-26-queue/README.md), simulated and on the M5 Max, and
[the reference card](../benchmarks/results/2026-11-08-envelope/README.md).

## How many sessions one card carries

| Agent sessions | vLLM (tuned): late | Agents' tokens/s | Flatshare: late | Agents' tokens/s |
|---|---:|---:|---:|---:|
| 2 | 2.3% | 2,158 | not run | not run |
| 4 | 10% | 3,374 | 2.3% | 3,278 |
| 8 | 39% | 5,836 | not run | not run |
| 12 | 54% | 6,344 | 2.3% | 6,906 |
| 24 | 92% | 3,399 | 1.7% | 7,253 |

Beside two calls, on the same three samples of the agents, 177 replies each. A configuration qualifies with at most 5%
late replies, which is 2 sessions on tuned vLLM and 24 on Flatshare. Flatshare at 4 sessions ran without the agents'
queue. Records: [vLLM](../benchmarks/results/2026-10-28-rounds/README.md) and
[Flatshare](../benchmarks/results/2026-11-08-envelope/README.md).

## Other settings

| Setting | Late replies | Voice-to-voice latency<br>p95 (s) | Agents' tokens/s |
|---|---:|---:|---:|
| RTX 5060 Ti, 16 sessions with shorter contexts | 24% → 16% | 2.52 → 2.05 | 7,131 → 6,815 |
| A100, 24 sessions | 78% → 2% | 4.99 → 1.63 | 8,633 → 8,651 |
| A100, 24 sessions, 2,048-token steps | 53% → 16% | 3.66 → 1.83 | 14,536 → 14,635 |

KV preemption and held prefill alone, vLLM (tuned) against Flatshare. Records:
[the RTX 5060 Ti](../benchmarks/results/2026-10-24-e2-w5/README.md) and
[the A100](../benchmarks/results/2026-10-26-a100/README.md).

**More callers**, beside 24 sessions. The early start ran five rounds. The held decodes ran two others, in which the
early start left 9.3%, 6.3% and 8.0% late.

| Part added | Rounds | Late replies | Agents' tokens/s |
|---|---:|---:|---:|
| KV preemption and held prefill | 5 | 88.5% → 31.9% | 3,399 → 3,303 |
| Short steps | 5 | 31.9% → 14.9% | 3,303 → 3,067 |
| Early start | 5 | 18.6% → 5.4% | 3,010 → 2,938 |
| Held decodes, with 2, 4 and 6 callers | 2 | 7.6% → 2.2% | 2,697 → 2,590 |
| The agents' queue, with faster loads | 3 | 2.8% → 6.2% | 3,089 → 7,777 |

Beside 16 sessions with shorter contexts the early start took the late replies from 7.5% to 3.4%. Record: [the early
start](../benchmarks/results/2026-11-02-opt-rounds/README.md).

### Apple silicon

On an M5 Max with 48 GiB, under vLLM-Metal 0.33 with Qwen3-1.7B, in four rounds:

| | vLLM | KV preemption and held prefill |
|---|---:|---:|
| First token when the agents fill the KV cache | 1,852 ms | 127 ms |
| 48 tokens beside agents that prefill | 1,108 ms | 658 ms |
| Closed loop: first token, p95 | 1,287 ms | 120 ms |
| Agents' requests completed | 155 | 153 |

Record: [the M5 Max](../benchmarks/results/2026-12-02-mlx/README.md), with LiveKit calls and the checks of the ROCm and
Intel builds.

## Two cards

Three rounds, before the agents' queue. Each card ran on its own, and a row adds the two. The first number of sessions
is beside the calls.

| Arrangement | Sessions | Late replies | Agents' tokens/s |
|---|---:|---:|---:|
| One card for the calls, one for the agents | 0 + 14 | 0 of 177 | 7,893 |
| Both calls on one card, tuned vLLM | 2 + 14 | 4 of 177 | 10,051 (+27%) |
| Both calls on one card, Flatshare | 4 + 14 | 5 of 177 | 10,596 (+34%) |
| The same, with the second card a warm spare | 4 + 12 | 5 of 177 | 9,652 (+22%) |
| A call on each card, Flatshare | 12 + 12 | 24 of 87 | 12,111, too many late |

Record: [the rounds](../benchmarks/results/2026-10-28-rounds/README.md).

### A day of service

Calls arrived for 24 hours, 20 an hour, beside agents on both cards. 402 calls were answered, 72 found both lines busy,
and 2 found no line although one was free. Of 5,058 replies 74 were late (1.5%), and 5.5% in the worst hour. No call
failed and nothing restarted. Record:
[the soak](../benchmarks/results/2026-10-28-soak/README.md).

### What happens when a part fails

| Failure | Requests in flight | New requests |
|---|---|---|
| The engine is killed, one card | An error event within 11 ms | Refused until the engine is back, 106 s later |
| The engine is killed, two cards | As above | The calls' next turns are answered by the spare from 0.7 s on, none of 148 failed |
| The engine is stopped, two cards | They are aborted | The same from 1.9 s on, none of 152 failed |
| The gateway is reloaded | Calls finish, agents' streams end after 5 s | None of 42 failed or waited |
| The gateway is killed | They break | None of 4 failed, and the slowest waited 1.3 s |

Records: [the drills](../benchmarks/results/2026-10-25-drills/README.md) and
[the failover](../benchmarks/results/2026-10-28-node-failover/README.md).

## What things cost

**A prompt**, by where its KV cache is, on the reference card and an A100:

| Prompt<br>tokens | Computed | From the<br>CPU tier | On the<br>GPU | A100:<br>computed | from the<br>CPU tier | on the<br>GPU |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 135 ms | 64 ms | 45 ms | 64 ms | 32 ms | 18 ms |
| 4,096 | 437 ms | 157 ms | 48 ms | 269 ms | 81 ms | 25 ms |
| 16,384 | 3,264 ms | 509 ms | 97 ms | 1,471 ms | 268 ms | 46 ms |
| 31,744 | 10,239 ms | 903 ms | 156 ms | 3,825 ms | 483 ms | 75 ms |

**A copy.** An engine step beside a load of 1.46 GB from the CPU tier takes up to 209 ms when the load uses the GPU's
copy engine and 6.1 ms when it uses the compute kernel, against 5.7 ms alone
([record](../benchmarks/results/2026-11-08-envelope/README.md#the-voice-tail-the-copy-engine-on-pcie-30-x8)).

**A scheduling call.** On a 2.1 GHz Xeon the patched scheduler takes up to 1.5 ms longer than vLLM's with its switches
on, and with them off the same within 5% ([baseline](../benchmarks/perf/make-room-schedule.json)). The queue adds at
most two counts of 1.0 to 2.5 ms to a step, and none while a call is present
([record](../benchmarks/results/2026-11-08-envelope/README.md#files)).

**The gateway** adds 0.12 ms to a call's first token at the median, paired against the engine's own socket
([record](../benchmarks/results/2026-10-29-gateway-window/README.md)).

## What was tried and not adopted

| Tried | What came of it |
|---|---|
| Protecting the calls from the gateway, by the course of the conversation | Nothing it held back freed KV cache: 10.99 s at p95, against 10.14 s without ([record](../benchmarks/results/2026-10-23-e2/README.md)) |
| Keeping or prefetching an agent's KV cache by when it will return | In simulation even perfect knowledge shortens the median resume by less than a tenth, and the 90th percentile by up to 29% at 8 to 12 sessions ([v1.28](https://github.com/StevenWang-CY/flatshare/blob/v1.28/docs/BENCHMARKS.md)) |
| Speculative decoding for the calls | 12 of 720 late replies against 16, too little to add a second model ([record](../benchmarks/results/2026-11-02-opt-rounds/README.md)) |
| A KV cache in FP8 | Twice the tokens in the same memory, and vLLM's CPU tier crashed under it ([record](../benchmarks/results/2026-10-31-fp8-crash/README.md)) |
| Speech models on the CPU | Kokoro's first sound took 991 ms against 211 to 242 ms ([record](../benchmarks/results/2026-10-27-cpu-audio/README.md)) |
| NVIDIA MPS between the engine and the speech models | A turn beside a stream of 8,000-token prefills took 1,403 ms against 1,261 ms ([v1.28](https://github.com/StevenWang-CY/flatshare/blob/v1.28/docs/BENCHMARKS.md)) |
| Admitting the next agent's request that fits, when the first does not | 19% of the prompt tokens were computed in place of 17%, and 2% fewer served ([record](../benchmarks/results/2026-12-26-queue/README.md#in-simulation)) |
| Qwen3-4B for the agents' real work | It failed 9 of 11 criteria on document questions and extraction, so check the model before the card ([record](../benchmarks/results/2026-10-27-quality/README.md)) |
