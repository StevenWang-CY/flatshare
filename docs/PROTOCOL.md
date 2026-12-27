# Protocol

What a client sends the gateway, and what the gateway tells the engine. The types are defined once, in
[`crates/flatshare-proto`](../crates/flatshare-proto), which also generates their
[JSON Schemas](../crates/flatshare-proto/schema/) with `make schema`.

## Sessions

A session is one conversation of a tenant. The gateway places it on a GPU node and names it to the engine. Its id comes
from the first of these that a request has:

1. `X-Session-ID`, from a trusted tenant. The voice worker sends `voice-<room SID>`, one for each call.
2. `X-Claude-Code-Session-ID`.
3. The OpenAI field `prompt_cache_key`.
4. Without any, the gateway makes one: `m-` and 32 random hex digits. No later request can name it.

An id has 1 to 128 characters from `[A-Za-z0-9._:-]`. A trusted tenant's is used as it is. Any other becomes `h-` and
the first 32 hex digits of SHA-256(tenant, NUL, id), so no tenant can name another's session.

## Headers

| A client sends | What it says |
|---|---|
| `X-Session-ID` | The session, if the tenant is trusted |
| `X-Claude-Code-Session-ID` | The session, as Claude Code names it |
| `X-Flatshare-Class` | The class, up to the tenant's `max_class`, if the tenant may choose |

| The gateway sends | What it says |
|---|---|
| `X-Session-ID` | To the engine: the session, which vLLM adds to its KV cache events |
| `X-Vllm-Priority` | To vLLM: 0 for realtime, 1 for interactive, 2 for background. The lowest runs first |
| `X-SMG-Priority` | To SMG: `system`, `interactive` or `bulk` |
| `X-Flatshare-Canary` | To the engine: `1` on the gateway's own canary requests |
| `X-Request-Id` | To both: one id for each request, which vLLM uses as its own |
| `X-Flatshare-Session-ID` | To the client: the session's id |

A tenant may choose its class with `trusted` or `allow_class_header`. `upstream_priority` lists where the priority goes:
`vllm-header`, which is the default, `smg-header`, or `body` for SGLang, which reads the body's `priority`.

**Inputs the gateway owns.** The engines trust some inputs for scheduling, caching and accounting. The gateway removes
them from every request and sets its own:

- **Headers:** the priorities, `X-Request-Id`, `X-data-parallel-rank`, every `X-Flatshare-` header, and `X-Session-ID`
  from a tenant that is not trusted.
- **vLLM's fields in the body:** `session_id`, `priority`, `kv_transfer_params`, `ec_transfer_params`, `cache_salt`,
  `request_id` and `vllm_xargs`.
- **SGLang's:** `rid`, `extra_key`, `session_params`, `custom_labels`, `routed_dp_rank`, `data_parallel_rank`,
  `disagg_prefill_dp_rank`, `bootstrap_host`, `bootstrap_port` and `bootstrap_room`.

`cache_salt` keeps the tenants' prefix caches apart. It is the first 32 hex digits of HMAC-SHA-256 of the tenant's name,
keyed by `cache_salt_secret_file`, so a client can change its key and keep its cache.

## Placement

With `[[nodes]]`, a trusted tenant can place a session before its first request, and learns which speech servers go with
it:

```http
POST /v1/sessions
{"session_id": "voice-RM_a1B2c3", "class": "realtime"}

200 OK
{"session_id": "voice-RM_a1B2c3", "class": "realtime", "node": "phastform",
 "stt": "unix:/run/user/1007/flatshare/phastform-stt.sock",
 "tts": "unix:/run/user/1007/flatshare/phastform-tts.sock"}
```

When no node can take it, the answer is 503 with `Retry-After: 1` and one of `no_healthy_node`, `no_call_slot`,
`no_agent_slot` and `placement_full`. `DELETE /v1/sessions/{id}` frees the place at once, and answers 200 also when
there was none. [The gateway's page](../crates/flatshare-gateway/README.md#nodes) says how nodes are chosen.

## Lifecycle events

The voice worker tells the gateway when a call ends, with `session_closed`, which frees the call's place on its node. In
bench mode it sends every event of the call, which the evaluation's lifecycle policy follows ([why that policy does not
serve](DECISIONS.md#the-room-for-a-call-is-made-in-the-engines-scheduler)).

A trusted tenant posts one event, or an array of them, to `POST /v1/events`:

```http
POST /v1/events
{"event_id": "voice-RM_a1B2c3-9f3c2a1b-4", "session_id": "voice-RM_a1B2c3", "at_ms": 1792650014940,
 "source": "voice-worker", "type": "interrupted", "played_ms": 1840}

202 Accepted
{"accepted": 1, "duplicates": 0}
```

- **`event_id`** makes a repeat harmless. It is unique for its tenant and `source`, which is `voice-worker`,
  `agentic-api` or `client`, and the gateway remembers the last 100,000 for 10 minutes.
- **`at_ms`** is the sender's clock, in ms since 1970. The gateway orders events by their arrival.
- An unknown field is ignored. An unknown `type` refuses the whole array with 400.

| `type` | The worker sends it when | The lifecycle policy then |
|---|---|---|
| `user_speech_started` | the caller starts to speak | keeps KV cache free, with `trigger = "onset"` |
| `user_turn_ended` | the caller has finished | limits the agents' prefill |
| `playback_started` | the reply is first heard | lifts the limit |
| `playback_ended` | the reply has ended | waits for the next turn |
| `interrupted` | the caller speaks over the reply | keeps KV cache free again |
| `session_closed` | the caller hangs up | forgets the call |

`playback_ended` and `interrupted` carry `played_ms`, how much of the reply the caller heard. `turn_started`,
`turn_finished`, `tool_wait_started` and `tool_wait_ended` are for an agent framework, as proposed in
[agentic-api#364](https://github.com/vllm-project/agentic-api/issues/364), and change nothing yet.
