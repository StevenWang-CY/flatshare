# Architecture

Flatshare has two parts. **The talk** runs on your Mac: you speak with a coding agent while it works. **The service**
runs on a GPU server, where many calls and many agents share one engine. One rule shapes both: *whoever speaks goes
first*. Something else has to wait for that in each place, and the lowest part that can hold it back decides:

| Where | What would be in the way | What happens instead | Decided by |
|---|---|---|---|
| In the conversation | The voice, while it speaks | It listens all the same, makes room and falls silent. News waits until you have had your answer | The voice model and the [line](#the-talk) |
| In the work | The agent's next action | It does not start before the agent has read what you said | The [floor](#the-floor) |
| On the GPU | The agents' KV cache and prefill | A waiting turn takes the cache it needs, and no background prefill enters the steps of its first sentence | The [engine's scheduler](#the-engine) |

The [report](REPORT.md) has the reasons and the measurements for the service, and [PRODUCTION.md](PRODUCTION.md) the
operator's side.

## The talk

<picture>
  <source media="(max-width: 767px)" srcset="figures/talk-narrow.svg">
  <img src="figures/talk.svg" width="100%" alt="Your voice goes from the page over the line to the voice model, and the model's voice comes back the same way while you speak. The line hands your words on to Claude Code, written down. What Claude Code does is noted on the desk, whose sheet tells the voice model how the work stands. Between Claude Code and the repository stands the floor: an action waits there while you speak.">
</picture>

[`flatshare-talk`](../python/flatshare_talk/README.md) joins three programs that know nothing of each other: a browser,
a full-duplex voice model and Claude Code. The upper row of the figure is the conversation and the lower one the work.
They meet in two places. The line passes your words down to the agent, and the desk tells the voice how the work stands.

| Part | What it does | Code |
|---|---|---|
| Page | Your microphone and speaker, with the browser's echo cancelling, and the work at a glance | [`page.py`](../python/flatshare_talk/src/flatshare_talk/page.py), [`web/`](../python/flatshare_talk/src/flatshare_talk/web) |
| Line | Picks up when you begin to speak, hands each turn of yours on, and tells the news | [`line.py`](../python/flatshare_talk/src/flatshare_talk/line.py), [`ear.py`](../python/flatshare_talk/src/flatshare_talk/ear.py) |
| Voice model | Listens and speaks at once, and decides whom your words are for | [`voice.py`](../python/flatshare_talk/src/flatshare_talk/voice.py), [`speech.py`](../python/flatshare_talk/src/flatshare_talk/speech.py) |
| Scribe | Writes down what you say, for the agent, the page and the desk | [`scribe.py`](../python/flatshare_talk/src/flatshare_talk/scribe.py) |
| Floor | Holds an action back while you speak and until your words are read | [`floor.py`](../python/flatshare_talk/src/flatshare_talk/floor.py) |
| Agent | Claude Code in your repository, through its Agent SDK: what it knows of your words, what it asks you, how far its commands are | [`agent.py`](../python/flatshare_talk/src/flatshare_talk/agent.py), [`minutes.py`](../python/flatshare_talk/src/flatshare_talk/minutes.py), [`asked.py`](../python/flatshare_talk/src/flatshare_talk/asked.py), [`printout.py`](../python/flatshare_talk/src/flatshare_talk/printout.py) |
| Desk | What the voice has to know and may be asked, on one sheet | [`desk.py`](../python/flatshare_talk/src/flatshare_talk/desk.py), [`phrases.py`](../python/flatshare_talk/src/flatshare_talk/phrases.py) |
| Talk | Joins the parts. What becomes news, and which words are a mere "stop" or a mere "okay" | [`talk.py`](../python/flatshare_talk/src/flatshare_talk/talk.py), [`cues.py`](../python/flatshare_talk/src/flatshare_talk/cues.py) |

Everything that happens is one stream of events, the [journal](../python/flatshare_talk/src/flatshare_talk/journal.py).
The desk, the page and the measurements read it and nothing else. So the voice cannot say what the page does not show,
and a talk's file proves what was said and done, and when.

### One exchange

1. **You begin to speak.** The page sends the microphone in blocks of 80 ms. A small detector hears speech in two of
   them, and the floor is yours.
2. **The line picks up.** The desk writes its sheet: what you told the agent, what it has done and does now, how far its
   command is, and the sentence that answers each question about that. The voice model begins a session with the sheet
   and the half second before your first syllable.
3. **It hears you out,** answers from the sheet, or says a word and passes yours on with a tool call. It does this while
   it listens, so you can talk over it.
4. **The scribe writes your turn down** from its sound. Whatever the model has made of it, those are your words.
5. **The agent reads them** as a message for now. A command that runs meanwhile moves to the background and goes on. Its
   last output is on the next sheet.
6. **The line hangs up** a second after the answer. The model then rests, and the GPU is free.

News travels the same way: the agent has answered you or finished its work, asks you something, or needs a permission.
The line picks up when nobody speaks, tells it, word for word if it is short, and hangs up. If you begin to speak first,
the news waits. After a question it leaves you four seconds to answer, and one that you cut off is asked once more. What
the agent asks stands on the page and on the sheet until a message of yours reaches it, whatever it reports in between.
If you began to say that before you had heard the question, the agent is told so, and asks again if it leaves the
question open.

What you say over the voice, be that an answer or news, is the next exchange: the voice falls silent, and another
session hears you from your first syllable.

What you say until you hear an answer is one turn. It gets one answer, and is handed on once. If the model has passed it
on, it is a message to the agent. If not, it is an aside: a working agent gets it with its next step, with the answer
you had, and an idle one is asked whether it leaves something to do, or has decided its question. So a mistake of the
model's costs a moment and loses nothing. A cough is for nobody, and nobody answers it. The same goes for a mere "okay"
while the agent works or waits for you, unless a question is the last thing that you have heard. If the agent waits, you
then hear once more for what. So you do if you say something while one of its subagents waits for a click, for the agent
does not know of that.

The voice model and the scribe share a process at macOS's highest priority, on a thread each. The voice has 80 ms for
each block. It is [AmphionLive-1.0](https://github.com/AmphionTeam/AmphionLive) with 4 billion parameters, and Kokoro
speaks for it. The scribe is Qwen3-ASR with 0.6 billion, and takes a tenth of a second for a turn.

### The floor

An action is any call that could change something, such as a command, an edit, a tool of an MCP server or the launch of
a subagent. Reading and searching never wait.

| When | What happens to an action |
|---|---|
| You speak, or your turn has not been handed on yet | It waits, 20 s at most. After a mere "okay" it waits a second more, since people begin with one and think |
| Your words are on their way to the agent | It is turned back: the agent reads them first and decides again |
| The voice answered you itself | It is turned back once, with what you said and what the voice said |
| It is a subagent's, which gets no messages | It is turned back once, with all that was said since it began |
| It waited for your permission, and you have clicked | It starts, unless you have said something since |
| It already runs | It goes on, in the background if need be. A mere "stop" ends all that runs, there too. "Stop the tests" and "if one fails, stop" are for the agent to carry out |

## The service

The service carries two kinds of work on one GPU: voice calls, which someone is waiting for, and coding agents, which
can wait. A request goes through the parts in this order.

<picture>
  <source media="(max-width: 767px)" srcset="figures/architecture-narrow.svg">
  <img src="figures/architecture.svg" width="100%" alt="Callers talk to the voice worker over LiveKit. The worker sends speech to the speech models and the turn to the gateway, and the coding agents send their requests to the gateway. The gateway gives each request its priority and sends it to the engine on a GPU node, whose scheduler is Flatshare's. The engine holds the KV cache on the GPU and its copies in the CPU tier. A second GPU node is the warm spare.">
</picture>

Each decision has one home, the lowest place that can see what it needs:

| Decision | Made by | Because |
|---|---|---|
| Who a client is, its class, how much it may have in flight | The gateway | A client must not raise its own priority |
| Whether a call can be taken | The voice worker | It holds the call from the first ring to the last word |
| Which GPU serves a call or an agent's session | The gateway | It sees every node, and a session's KV cache stays on its node |
| Who holds KV cache, and what each step computes | The engine's scheduler | Only it sees blocks and steps |

### The engine

The engine is vLLM with a scheduler of Flatshare's. [`build.py`](../python/flatshare_vllm/src/flatshare_vllm/build.py)
reads the installed vLLM's `scheduler.py`, applies two sets of patches to a copy, and writes a module that vLLM loads
with `--scheduler-cls`. The installed package is never changed. The first set is the pair of pull requests proposed to
vLLM, in their revision of 9 November 2026, ported to 0.32, 0.33 and 0.36 ([how far 0.36 is
tested](../python/flatshare_vllm/README.md#build-it)). The second adds what has no upstream flag yet. The build fails if
a patch no longer applies, so a new vLLM version cannot change the scheduler silently.

One call of the scheduler plans one step. With Flatshare it goes through these decisions in order:

1. **Make room.** If the first waiting call is short of KV cache, preempt the latest requests of a lower priority, two
   at most, and only if that makes room.
2. **Find who is owed a first sentence.** An admitted call with fewer than 48 reply tokens holds the window open, and so
   does a turn that the voice worker has announced.
3. **Give running requests their tokens.** While a window is open, the agents' prefill is skipped, and once the call
   runs, so are their decodes.
4. **Admit waiting requests** by priority, and the agents' in the order of their queue ([report
   §3.4](REPORT.md#34-the-agents-queue)), while KV cache and tokens last.
5. **Plan the copies** to and from the CPU tier.

| Part | Setting | Code |
|---|---|---|
| KV preemption | `make_room.max_preemptions_per_step` | [`make-room/63350.patch`](../python/flatshare_vllm/src/flatshare_vllm/make-room/63350.patch) |
| Held prefill | `make_room.budget_cap`, `make_room.budget_cap_tokens` | [`make-room/63351.patch`](../python/flatshare_vllm/src/flatshare_vllm/make-room/63351.patch) |
| Held decodes | `make_room.decode_hold_tokens` | [`make-room/variant.patch`](../python/flatshare_vllm/src/flatshare_vllm/make-room/variant.patch) |
| Kept prefixes | `make_room.retain_tokens`, `make_room.retain_s` | the same |
| Blocks before reservations | `make_room.take_reservations` | the same |
| Announced turn | `make_room.hint_hold_ms` | the same |
| Late planning | `flatshare_jit` | [`serve/flatshare_jit.py`](../python/flatshare_vllm/src/flatshare_vllm/serve/flatshare_jit.py) |
| The agents' queue | `flatshare_queue.oldest_share` | [`serve/flatshare_queue.py`](../python/flatshare_vllm/src/flatshare_vllm/serve/flatshare_queue.py) |
| Faster loads from the CPU tier | `flatshare_copy.sm_load_programs` | [`serve/flatshare_copy.py`](../python/flatshare_vllm/src/flatshare_vllm/serve/flatshare_copy.py) |

Every setting is a key of vLLM's `--additional-config` and off by default. The serving module in `serve/` starts the
last three around the patched scheduler and writes the configuration that is in effect to a file, which the deployment
compares with the profile it meant to run.

The scheduler changes are independent of the device. The late planning needs the card's step times, and the faster loads
need CUDA. The [portable node](../deploy/portable/README.md) runs KV preemption, held prefill and the agents' queue, so
far on Apple's GPUs. For ROCm and Intel only the build is tested.

### The gateway

[`flatshare-gateway`](../crates/flatshare-gateway/README.md) is one Rust process in front of the engines. It speaks the
OpenAI interface and Anthropic's Messages, through which Claude Code connects. A request takes seven steps, and the
first four can refuse it before the engine sees it:

| Step | What happens |
|---|---|
| Authenticate | The key names the tenant and its class. Headers that the engine trusts are removed |
| Bound | Requests in flight are counted in all, by class and by tenant, and the body by its bytes. Past a bound the answer is an immediate refusal, with `Retry-After` where a later request can succeed |
| Sanitize | Fields that the engine trusts are removed, the reply is capped to its class, and the session is identified |
| Place | The session goes to its node, or a new one to a node with a free slot |
| Forward | The class's priority, the session and the tenant's cache salt are added |
| Relay | The reply streams through a bounded buffer, with deadlines for its first content, each next piece and the whole |
| Account | The request ends in exactly one outcome, counted once |

A client that leaves or a deadline that passes cancels the engine's work. A reload hands the open sockets to a new
process, which serves new requests while the old one finishes its own. The gateway keeps no state on disk.

### The voice worker

[`flatshare-voice`](../python/flatshare_voice/README.md) is a LiveKit Agents worker. It transcribes the caller with
Whisper, sends the turn to the gateway as a realtime request, and speaks the reply sentence by sentence with Kokoro.
When the caller stops speaking it announces the turn, so the engine's steps are short by the time the transcript
arrives. It takes a call only with a free line, and asks the gateway to reserve the node for the whole call. While it
drains, calls in progress finish and new ones are declined.

### Two GPUs

With two nodes, calls fill the first and the second is a warm spare: it serves agents and keeps its speech models
loaded. A node is healthy while its engine and both speech models answer. When the first fails, the calls' next turn is
placed on the spare, which holds its agents' new requests until those calls end, each for 120 s at most. A session's KV
cache never crosses the network, so a moved session computes its context again.

### Deployment

A hardware profile ([`deploy/profiles`](../deploy/profiles)) states what a card serves: the engine's settings, how many
calls and how many agents' sessions. [`profile.py`](../deploy/profile.py) renders the hosts' files from it. A
[release](../ops/RUNBOOK.md#deploy) is one commit, unpacked beside the ones before it, checked, and switched to by
moving a link. It drains the calls before it restarts the voice worker, checks afterwards that the running engine
matches the profile, and switches back by itself if anything fails.

**Security.** The engine and the speech models listen on Unix sockets in a directory only their user can enter, and on
no TCP port. The control host reaches them through SSH keys that can do nothing else. The gateway's loopback port is the
only listener that others on the host can reach. The exception is a node whose kernel refuses network namespaces, where
the engine's internal loopback ports are visible too. Tenants never share cached prefixes, since each has its own salt.

### When something fails

| Failure | What happens |
|---|---|
| The engine crashes | Open streams end with an error event within 11 ms, new requests are refused at once or go to the spare, and the engine is back after about 100 s |
| The gateway restarts or is reloaded | New connections wait on the open socket and none is refused |
| A GPU node is lost | Each of its sessions is placed again by its next request |
| A client reads slowly or leaves | The buffer fills, and then the engine's work is cancelled |
| Another user's work holds the GPU | The node refuses to start |

The drills behind this table are in [BENCHMARKS.md](BENCHMARKS.md#what-happens-when-a-part-fails), and the commands for
each case in the [runbook](../ops/RUNBOOK.md).

### The measurement side

- [`flatshare-bench`](../python/flatshare_bench/README.md) runs a configuration beside callers and a replay of recorded
  agent sessions, and keeps the results as a record under [`benchmarks/results`](../benchmarks/results/README.md).
- [`flatshare-sim`](../crates/flatshare-sim/README.md) replays the same sessions through a model of vLLM's scheduler,
  its KV cache and its CPU tier. The orders of the agents' queue were compared there first.
- [`flatshare-core`](../crates/flatshare-core/README.md) holds the cost models they share, and the admission policies
  that the evaluation compares Flatshare with.

## Tests

`make check` runs the Rust, Python and page tests, the build of the scheduler against vLLM 0.32, the lints and the docs'
checks, without a GPU. CI adds vLLM 0.33. [CONTRIBUTING.md](../CONTRIBUTING.md) says how to run each.

- **The talk** is tested against two stand-ins, a server that speaks the voice model's protocol and a Claude Code that
  speaks the SDK's. A [rehearsal](../python/flatshare_talk/README.md#rehearse) then holds a whole talk with the real
  two, in silence.
- **The scheduler** runs as vLLM's own on a CPU (`make test-make-room-ci`): its behavior with each part on, and step for
  step the same schedules as the first two patches alone.
- **The gateway** is tested against mock engines, and the deployment's tools against stand-in hosts.

## Decisions

[DECISIONS.md](DECISIONS.md) says what was chosen, why, and what it costs. The most consequential one: an earlier design
protected the calls from the gateway, by the course of the conversation. It could not act while running agents held the
cache, so the protection moved into the engine.
