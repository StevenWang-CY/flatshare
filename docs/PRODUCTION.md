# Running Flatshare

How to run voice calls beside background work on one GPU or two: what the service promises, how to configure it, how to
watch it, and what happens when something fails. The values are the reference deployment's, two RTX 5060 Ti cards with
16 GB serving Qwen3-4B, Whisper and Kokoro. For one machine with any other GPU, start with the
[portable installation](../deploy/portable/README.md). The [runbook](../ops/RUNBOOK.md) has the commands.

## Is this for you?

Flatshare helps when background requests fill the KV cache, which is the normal state with coding agents: a few contexts
of 10,000 tokens or more fill a cache of 36,000. On vLLM the signs are `vllm:kv_cache_usage_perc` near 1 while
`vllm:num_requests_waiting` is above 0, and seconds to a call's first token. When the cache has room, Flatshare changes
little.

Sharing the card also shares the model. Check that it can do the background work before anything else. The reference
model failed our own test on document questions and extraction. Its
[record](../benchmarks/results/2026-10-27-quality/README.md) says how to run that test on another model.

## The service contract

| | One card | Two cards |
|---|---|---|
| Calls at once | 2 | 2 |
| Agents' sessions at once | 24 | 24 beside the calls, 12 on the spare |
| Late replies | At most 5% | At most 5% |
| When the calls' engine fails | No replies for about 100 s | The calls' next turn goes to the spare |

A reply is late when it takes longer than the p95 of calls alone plus 250 ms. Requests in flight beyond a bound are
refused at once with `Retry-After`. The number of sessions is enforced where the gateway places them, by `max_agents` of
a [`[[nodes]]` entry](#two-cards). A reply is protected through its first 48 tokens, so an agent that speaks long first
sentences needs a longer window. The calls are LiveKit calls with replies of one or two sentences. Real callers also
need a domain, TLS and TURN in front of LiveKit, a service that issues their tokens, and a decision about consent.

## Classes and objectives

| Class | For | Priority in the engine |
|---|---|---:|
| `realtime` | A call's turns | 0 |
| `interactive` | Agents with a person waiting | 1 |
| `background` | Agents and batch work | 2 |

The gateway gives a client its class from its key and caps it with the tenant's `max_class`, so a background client
cannot raise its own priority. Two objectives page, both over 30 days: 95% of the realtime requests have their first
content within 250 ms, and 99% of all requests spend at most 2 ms in the gateway. The voice objective itself is measured
where the caller hears it, with [`flatshare-voice bots`](../python/flatshare_voice/README.md).

## The configuration

### The engine

The values are those of [`rtx-5060-ti-serve.toml`](../deploy/profiles/rtx-5060-ti-serve.toml) and its base,
[`rtx-5060-ti.toml`](../deploy/profiles/rtx-5060-ti.toml).

| Setting | Value | Why |
|---|---|---|
| `--scheduling-policy` | `priority` | Calls before agents |
| `--kv-cache-memory` | 5 GiB | The cache does not depend on what else is loaded at the start |
| `--kv-transfer-config` | `OffloadingConnector`, 20 GiB, written through | The CPU tier, four times the KV cache. A preempted agent loads its context back |
| `--max-num-batched-tokens` | 256 | Short steps. A faster card takes longer ones |
| `make_room.max_preemptions_per_step` | 2 | KV preemption |
| `make_room.budget_cap`, `budget_cap_tokens` | `true`, 48 | Held prefill, for the first sentence at its longest |
| `make_room.decode_hold_tokens` | 48 | Held decodes, once the call runs |
| `make_room.take_reservations` | `true` | A call does not wait for blocks that agents have only reserved |
| `make_room.retain_tokens`, `retain_s` | 3,584, 30 | The calls' prefixes stay on the GPU between turns |
| `make_room.hint_hold_ms` | 400 | How long an announced turn holds the agents back |
| `flatshare_jit.margin_ms`, `step_cost` | 30, this card's step times | Late planning |
| `flatshare_queue.oldest_share` | 0.25 | The agents' queue: a quarter of the work to the longest wait |
| `flatshare_copy.sm_load_programs` | 4 | The CPU tier's loads through the compute kernel. 0 where CUDA is absent |

Settings without `--` are keys of `--additional-config`. An engine that starts with different values than the profile's
is stopped at once by [`serving-check`](../deploy/bin/serving-check).

**Three values are yours to set.** The window (`budget_cap_tokens`) covers your agent's first sentence at its longest;
when in doubt take more, since a hold ends with its reply. The step cap is the largest that keeps late replies under 5%.
The number of sessions is the largest that does the same, and it is also the agents' to judge: at 24 sessions one
request in a hundred waits over two minutes. Past about 30 on a card the longest waits exceed the gateway's 600 s, so
raise the agents' `headers_timeout_s` and `first_content_timeout_s` with them.

### Your own voice agent

Any agent that speaks the OpenAI interface can take the worker's place:

| | What to set |
|---|---|
| Endpoint | The gateway, with a tenant's key of class `realtime` |
| Session | One `X-Session-ID` for each call ([PROTOCOL.md](PROTOCOL.md#sessions)) |
| LiveKit Agents | `openai.LLM(model=..., base_url=..., api_key=..., extra_headers={...})` |
| Pipecat | `OpenAILLMService(base_url=..., api_key=..., default_headers={...})` |
| Announced turns | A one-token realtime request when the caller stops speaking, as [the worker](../python/flatshare_voice/README.md) sends it |

### The gateway and the network

[`gateway.example.toml`](../deploy/cyan/gateway.example.toml) is a complete configuration. The engine must be reachable
only through the gateway: vLLM's `--api-key` guards some of its routes, so the engine serves on a Unix socket in a
directory that only its user can enter. Run it without `VLLM_SERVER_DEV_MODE` and without KV cache events on TCP, which
send every cached prompt to whoever connects.

### What is kept

Callers' audio and transcripts stay in memory until the call ends. The KV cache's copies are in shared memory, readable
by the engine's user only. The logs hold session names, times and token counts, and no text.

## Two cards

Both calls run on the first card. The second serves agents, keeps the speech models loaded, and takes the calls over. In
`gateway.toml` each card is a `[[nodes]]` entry with `max_calls = 2` and its `max_agents`, and `[placement] calls =
"fill"` places calls on the first with a free line. Each session stays on its card, since its KV cache does. For
maintenance, set `draining = true` on a card: its calls end there, and its agents move with their next request.

## Releasing a change

`deploy/deploy.sh HOST` packs the current commit into a new release directory, verifies it, switches a link and restarts
only what changed. Before it restarts the voice worker it drains the calls. Before it restarts an engine it waits up to
60 s for the requests in flight, so drain the calls by hand first. It then compares the running engine with the profile,
and switches back by itself if anything differs. `--rollback` returns to the release before
([runbook](../ops/RUNBOOK.md#deploy)).

## What to watch

- **The calls.** The time to a realtime request's first content, from the gateway, and the voice worker's line for each
  reply, which splits a slow turn into speech recognition, the model's first sentence and synthesis.
- **The engine.** KV cache usage, running and waiting requests, and at most every ten seconds, when its counts moved,
  the scheduler's own line: steps held, preemptions, turns announced. Turns announced at 0 during calls mean that the
  worker's announcements do not arrive.
- **The agents.** Tokens a second, and the time to a first token at p99, where the cost of sharing shows.

[`ops/`](../ops/README.md) has the alert rules and a Grafana dashboard for all of these.

## How it fails

| Failure | What happens | What to do |
|---|---|---|
| The engine dies, one card | Open streams end with an error. The next request gets 502, and later ones 503 with `Retry-After`. It is back in about 100 s, or 9 minutes when its compiled kernels have to be built again | Nothing. It stays down when it would start a fourth time within 30 minutes |
| The engine dies, two cards | The calls' next turn goes to the spare within 2 s. The spare's agents wait until those calls end, or get 503 after 120 s | Nothing. New calls go to the first card once it is healthy |
| The gateway restarts | New connections wait on the open socket. Agents' streams are cut after 5 s | Clients may send those requests again |
| Calls overlap all the time | One call's window begins before the last ends, and the agents' prefill stops | Fewer calls on the card. The limit is about one reply a second |
| The compute kernel cannot take the copies | The engine refuses to start | Set `sm_load_programs` to 0 |
| Host memory runs short | `systemd-oomd` picks the engine first, since the CPU tier is counted to it | Keep the CPU tier within free memory |
| Another process uses the GPU | Every stage slows down | Keep the GPU to this service |

## Checking your own hardware

1. `flatshare-vllm-probe ENGINE kv` fills the KV cache and times one turn, and `flatshare-vllm-probe ENGINE prefill`
   does so beside long prompts. Run both with and without the scheduler.
2. `flatshare-vllm-tail ENGINE 240 pool fresh --reply 48` runs two simulated callers beside busy agents for four
   minutes.
3. `flatshare-bench e2 run` measures the whole path, from the caller's last word to the agent's first sound
   ([benchmarks/e2](../benchmarks/e2/README.md)).

`ENGINE` is the engine's address or its socket (`unix:/path/to/engine.sock`). [HARDWARE.md](HARDWARE.md) says how to
size another card.
