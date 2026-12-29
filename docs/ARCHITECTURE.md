# Architecture

In **the talk**, you speak with a coding agent while it works on your Mac. **The service** runs calls and agents on
one GPU. With `./talk --local`, the talk uses the service's gateway and scheduler to run the agent's model on the
same GPU as the voice. In all three places, *whoever speaks goes first*.

| Where | What would be in the way | What happens instead | Decided by |
|---|---|---|---|
| In the conversation | The voice, while it speaks | It listens all the same, makes room and falls silent. News waits until you have had your answer | The voice model and the [line](#the-talk) |
| In the work | The agent's next action | It waits up to 20 s for speech and can be turned back while a message is in flight | The [floor](#the-floor) |
| On the Mac with `--local` | The agent reading a long prompt | A speech signal briefly suspends prefill | [Local inference](#local-inference) |
| On a server | The agents' KV cache and prefill | A waiting turn takes the cache it needs, and no background prefill enters the steps of its first sentence | The [engine's scheduler](#the-engine) |

The [report](REPORT.md) has the reasons and the measurements for the service, and [PRODUCTION.md](PRODUCTION.md) the
operator's side.

## The talk

<picture>
  <source media="(max-width: 767px)" srcset="figures/talk-narrow.svg">
  <img src="figures/talk.svg" width="100%" alt="Your voice goes from the page over the line to the voice model, and the model's voice comes back the same way while you speak. The line hands your words on to Claude Code, written down. What Claude Code does is noted on the desk, whose sheet tells the voice model how the work stands. Between Claude Code and the repository stands the floor, where an action waits while you speak. With --local, the line and Claude Code both reach the gateway. Its scheduler pauses prompt processing for speech on the Mac's GPU.">
</picture>

[`flatshare-talk`](../python/flatshare_talk/README.md) connects a browser, a full-duplex voice model and Claude Code.
The line gives the agent your words in writing. The desk keeps the voice up to date with the agent's work.
The lower panel shows how the line and the agent also share a scheduler when both models run locally.

| Part | What it does | Code |
|---|---|---|
| Page | Your microphone and speaker, with the browser's echo cancelling, and the work at a glance | [`page.py`](../python/flatshare_talk/src/flatshare_talk/page.py), [`web/`](../python/flatshare_talk/src/flatshare_talk/web) |
| Line | Picks up when you begin to speak, hands each turn of yours on, and tells the news | [`line.py`](../python/flatshare_talk/src/flatshare_talk/line.py), [`ear.py`](../python/flatshare_talk/src/flatshare_talk/ear.py) |
| Voice model | Listens and speaks at once, and decides whom your words are for | [`voice.py`](../python/flatshare_talk/src/flatshare_talk/voice.py), [`speech.py`](../python/flatshare_talk/src/flatshare_talk/speech.py) |
| Scribe | Writes down what you say, for the agent, the page and the desk | [`scribe.py`](../python/flatshare_talk/src/flatshare_talk/scribe.py) |
| Floor | Holds an action back while you speak and until your words are read | [`floor.py`](../python/flatshare_talk/src/flatshare_talk/floor.py) |
| Agent | Claude Code in your repository, through its Agent SDK: what it knows of your words, what it asks you, how far its commands are | [`agent.py`](../python/flatshare_talk/src/flatshare_talk/agent.py), [`minutes.py`](../python/flatshare_talk/src/flatshare_talk/minutes.py), [`asked.py`](../python/flatshare_talk/src/flatshare_talk/asked.py), [`printout.py`](../python/flatshare_talk/src/flatshare_talk/printout.py) |
| Desk | What the voice has to know and may be asked, on one sheet | [`desk.py`](../python/flatshare_talk/src/flatshare_talk/desk.py), [`phrases.py`](../python/flatshare_talk/src/flatshare_talk/phrases.py) |
| Node | Runs or borrows the portable node for a local agent and gives speech priority there | [`node.py`](../python/flatshare_talk/src/flatshare_talk/node.py) |
| Talk | Joins the parts. What becomes news, and which words are a mere "stop" or a mere "okay" | [`talk.py`](../python/flatshare_talk/src/flatshare_talk/talk.py), [`cues.py`](../python/flatshare_talk/src/flatshare_talk/cues.py) |

The desk and page follow the same [journal](../python/flatshare_talk/src/flatshare_talk/journal.py).
The voice answers from the desk's account. It can still say a command is running while the page
[waits for a click](../benchmarks/results/2026-12-29-local/README.md#on-the-page). Check the card
and the command's output.

If a journal write fails, live readers still get the event. Instructions and receipts still travel
between the talk and Claude Code. A tool whose start, wait or permission decision cannot be recorded
is turned back. The talk reports an incomplete journal and exits with an error when it ends.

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

What you say until you hear an answer is one turn. It is handed on once. If the voice passes it on, it is a
message to the agent. Otherwise the default agent gets it as an aside. A working agent gets it with the result
of its next step, with the answer you had. An idle one is asked whether it leaves something to do, or has decided
its question. With `--local`, even a turn the voice answered goes directly to the agent as a user message.
The next sheet keeps your words and leaves out the voice's answer to that turn. You can still see that
answer in the transcript.

A cough is for nobody, and nobody answers it. The same goes for a mere "okay"
while the agent works or waits for you, unless a question is the last thing that you have heard. If the agent waits, you
then hear once more for what. So you do if you say something while one of its subagents waits for a click, for the agent
does not know of that.

The voice model and the scribe share a process at macOS's highest priority, on a thread each. The voice has 80 ms for
each block. It is [AmphionLive-1.0](https://github.com/AmphionTeam/AmphionLive) with 4 billion parameters, and Kokoro
speaks for it. The scribe is Qwen3-ASR with 0.6 billion, and takes a tenth of a second for a turn.

### The floor

The floor lets [known read tools](../python/flatshare_talk/src/flatshare_talk/agent.py) such as `Read`, `Glob` and
`Grep` through at once. A read step can still need your permission. Once you approve it, speech does
not hold it up. Every other tool counts as an action. That includes edits, MCP tools, launching a
subagent and every shell command, even `cat`.

| When | What happens to an action |
|---|---|
| You speak, or your turn has not been handed on yet | It waits, 20 s at most. After a mere "okay" it waits a second more, since people begin with one and think |
| Your words are on their way to the agent | It is turned back while Claude Code has yet to acknowledge the message, for up to 20 s from sending it |
| The agent already proposed it and the card is still open | A new message to the agent withdraws the action and its reminder. The agent can propose it again |
| The voice answered you itself | In the default mode it is turned back once with the exchange. With `--local` the agent receives your message directly |
| It is a subagent's, which gets no messages | It is turned back once, with all that was said since it began |
| It waited for your permission, and you have clicked | It checks the floor again. A message sent during a speech wait turns back the agent's old action even if its receipt arrives first |
| It already runs | It can continue in the background. A bare "stop" interrupts the agent and asks Claude Code to stop its background tasks. A request can fail. Check the result. "Stop the tests" and "if one fails, stop" go to the agent |

Time waiting for speech before and after a click comes out of the same 20 seconds. Time waiting for the click
itself does not count. The [floor](../python/flatshare_talk/src/flatshare_talk/floor.py) gives each sent
message its own deadline because a hook can drop a message without reporting it. Once that deadline passes,
the missing acknowledgement alone cannot hold up work. The agent can still misunderstand an instruction
that did arrive. A permission check is the place to control whether a tool may run.

The [minutes](../python/flatshare_talk/src/flatshare_talk/minutes.py) remember which actions the
agent had already decided on when a message went out. A receipt cannot make an old decision current.
The talk records message and tool IDs as soon as they appear in the stream. A tool can be
withdrawn even while its arguments are arriving. Only its hook can start a step.
Calls with the same model message ID share that decision even if they arrive separately. Without
that ID the talk can group only calls it sees together. A tool hook alone identifies its own call.
If the model message arrives after the hook, the rest of its actions inherit any withdrawal.
The page also clears a pending action if the agent learns what you said through another call
in the same message.

### Local inference

The voice still runs in its own MLX process. With `--local`, Claude Code sends Messages requests to the
[portable node](../deploy/portable/README.md) on loopback. Its key permits the interactive class. The gateway gives
its requests priority 1. The engine runs Qwen3.5-9B on vLLM-Metal with the same scheduler that serves calls.

The talk can also use an existing node. It asks the running gateway on its private socket which loopback port
serves the node's own engine and what limit applies to replies. The upstream must name the real socket path
so a switch of a symlink cannot move the next request to another node. It checks the scheduler's report from this
start and the model's context before starting Claude Code. The agent and the line put the instance ID in
the base URL. Only that gateway has the route. The first pairing fixes the engine's socket file and peer
process for the life of the gateway. Paired requests use a separate pool. Before sending anything on a new
connection, the gateway checks the socket's device and inode and the process at the other end. The talk
does the same for the voice socket, starting with the unauthenticated readiness check. A replacement at
the same path cannot take over those requests.

The node keeps its own Claude Code profile and project histories. On first use it creates the directories
before comparing them to the ordinary profile on disk. This catches aliases even on a case-insensitive
volume. It refuses symlinks in the local history. It checks the ordinary history for links back to this
tree, including links to projects the CLI has yet to create. These checks use file metadata. They do not
read the contents of the other sessions.

The local CLI's supervisor listens on a loopback port for the duration of the CLI. On each new connection it
connects to the gateway and checks both ends of that connection against the gateway process's open sockets.
Only then does it forward bytes, including the agent's own key. A different program that takes the gateway's
port gets no request. This listener adds no credentials and never forwards to the private voice socket.
It tracks the process groups of long-running commands and takes another snapshot before closing the
CLI's input. It keeps following a worker after its parent exits, including any new children it observes.
A process that detaches between observations can escape cleanup.

One talk at a time can start a node in a given directory. The owner holds `talk.lock` until its children
have exited. A second talk can borrow the node once it is ready. When the owner stops it, both talks end.
A gateway the talk starts stops on SIGHUP. A borrowed one keeps
its usual reload behavior and stays up when the talk ends.

The line reads the journal. When either side starts speaking, it requests one token on the gateway's private
voice socket. A reconnect resumes the signal if the user is still speaking. Opening a connection to report
news does not reserve the GPU while the line is quiet. The gateway assigns priority 0. This tells the
scheduler a call needs time on the GPU. For one second it gives no prompt work to a lower class.
A running decode continues. A signal contains a single period, with no audio or transcript.
The line aims to renew the hold every half second for up to 19 seconds. It waits for each response.
A [slow request](../benchmarks/results/2026-12-29-local/README.md#on-the-page) can outlast the hold.
Renewal stops as soon as both speakers are silent, including the pause before an answer.
Closing or losing the line stops it too.
A reconnect or quick reply shares the remaining budget. One second of silence resets it. The scheduler's
timer expires one second after it receives the last signal. A signal already in flight can arrive later,
so the GPU hold has no exact 20-second wall-clock bound.

The [floor](#the-floor) still decides whether a tool may start. It works even when the node cannot receive a signal.
The scheduler decides when to read a prompt. It cannot stop a shell command or take one back.

An interactive local talk carries over the ordinary profile's `permissions.ask` and `permissions.deny`
from `settings.json`. For Read and Edit, a single leading slash refers to the folder of that file. The
talk makes that folder explicit before passing the rules inline, so `Read(/notes/**)` still covers the
same files. It adds `ask` for Bash, Edit and Write. Claude Code applies these alongside the
local profile and project rules. A deny still wins. Grants and hooks from the ordinary profile stay there.
When a request is pending, the agent holds the proposed inputs with
the decision. The page shows the full command or tool arguments, including the scope of a local search,
even after reconnecting. The journal keeps its usual short detail. When the request ends, the preview
goes away. If speech still holds an approved call, the page and the desk show it waiting until the
floor admits it or turns it back. The timeline and timer exclude both waits from the running time.
A call withdrawn during either check counts as turned back, including one you already approved.
An unattended rehearsal has its own tool permissions and no page.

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
