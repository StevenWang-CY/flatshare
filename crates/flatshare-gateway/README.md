# flatshare-gateway

The gateway in front of the engines. It knows who a request belongs to and how much of the service it may take, puts it
on a GPU node, relays the answer byte for byte, and accounts for how it ended.
[ARCHITECTURE.md](../../docs/ARCHITECTURE.md#the-gateway) shows the path of a request, and
[PROTOCOL.md](../../docs/PROTOCOL.md) what a client sends. This page is the reference for its configuration, its errors
and its metrics.

```sh
flatshare-gateway --config ~/.config/flatshare/gateway.toml
```

[`gateway.example.toml`](../../deploy/cyan/gateway.example.toml) is the reference deployment's configuration, and the
[portable node](../../deploy/portable/README.md) writes one for a single machine.

## What it does

- **Routes.** `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages` and
  `/v1/messages/count_tokens` go to the engine, and `GET /v1/models`. The gateway itself answers `/v1/events`,
  `/v1/sessions`, `/nodes`, `/health`, `/ready` and `/metrics`. `/metrics/engine` relays the engine's.
- **Claude Code** connects with `ANTHROPIC_BASE_URL` set to the gateway and its key in `ANTHROPIC_AUTH_TOKEN`.
- **Listeners** are loopback TCP ports and Unix sockets. A Unix socket may stand for a tenant. On TCP every request
  needs a key, since every user of the host reaches loopback.
- **Classes.** A tenant's key gives its requests the tenant's `default_class`. A tenant with `trusted` or
  `allow_class_header` may choose with `X-Flatshare-Class`, up to `max_class`.
- **Inputs it owns.** It removes what the engines trust for scheduling and caching, and sets the priority, the session
  and the tenant's cache salt itself ([the list](../../docs/PROTOCOL.md#headers)).
- **Relay.** A client that reads slowly fills a buffer of `stream_buffer_frames`, and after `stall_timeout_s` its request
  ends. A client that leaves cancels the engine's work. A stream that breaks ends with vLLM's own error event, never as
  if it were complete.

### Bounds

A request beyond a bound is answered at once.

| Bound | Key | Default | Beyond it |
|---|---|---|---|
| A reply's tokens | `[classes.C] max_reply_tokens` | none | Capped, in the route's own fields |
| Choices (`n`, `best_of`) | `max_choices` | 1 | 400 |
| A body | `max_body_bytes` | 32 MiB | 413 |
| Bodies held together | `max_buffered_body_bytes` | 256 MiB | 503 |
| Requests in flight | `max_in_flight` | 1,024 | 503 |
| of a class | `[classes.C] max_in_flight` | realtime 128, interactive 256, background 512 | 503 |
| of a tenant | `[tenants.T] max_in_flight` | 512 | 429 |
| Requests that an admission policy holds back | `max_queued` | 256 | 429 |

### Deadlines

Each class has its own, in `[classes.C]`. A passed deadline cancels the engine's work.

| Wait | Key | Default | Then |
|---|---|---|---|
| The upload | `upload_timeout_s` | 60 s | 408 |
| A place on a node that covers for another | `queue_timeout_s` | 120 s | 503 |
| The engine's headers | `headers_timeout_s` | 600 s | 504 |
| The first content, since the request arrived | `first_content_timeout_s` | realtime 60 s, others 600 s | 504, or an error event |
| Each next piece | `idle_timeout_s` | realtime 30 s, others 600 s | An error event |
| The whole request | `total_timeout_s` | 300 s, 1,800 s, 3,600 s | 504, or an error event |

### Stop, reload and exit

- **SIGTERM** stops the listeners and gives requests in flight `drain_timeout_s` (30 s), background ones
  `background_drain_s` (5 s).
- **SIGHUP** reloads without a gap: a new process takes the open sockets, and the old one finishes its requests. If the
  new one cannot start, the old one serves on. Placements move with the sockets. A request that an admission policy or a
  covering node holds back gets 503 `draining`, to be sent again.
- **Exit codes:** 0 after a drain, 1 when a listener cannot bind, 2 for a configuration error, with the file and the
  cause.

## What it does not do

It has no TLS, balances no single request, keeps nothing on disk and does not bound idle connections. It sends a
request again in one case only: a call's turn whose node fails before its first content.

## Configuration

An unknown key is an error at the start.

| Key | Default | Meaning |
|---|---|---|
| `upstream` | required without `[[nodes]]` | The engine, `http://host:port` or `unix:/path` |
| `upstream_idle_timeout_s` | 4 | How long an idle connection to it is kept. Below the engine's keep-alive |
| `upstream_priority` | `["vllm-header"]` | How the priority is sent: `vllm-header`, `body` (SGLang), `smg-header`, or `[]` |
| `cache_salt_secret_file` | required | 32 random bytes in hex, mode 600. A new one empties every tenant's prefix cache |
| `metrics_key_file` | required with a TCP listener | The key that `/metrics` asks for on TCP |
| `headers_timeout_s` | 600 | What a class without its own uses |
| `stream_buffer_frames`, `stall_timeout_s` | 64, 30 | The buffer to a client, and how long it may stay full |
| `event_dedup_capacity`, `event_dedup_ttl_s` | 100,000, 600 | Which lifecycle events count as repeats |
| `log_format`, `log_level` | `text`, `info` | `text` or `json` |

| `[[listen]]` | | |
|---|---|---|
| `tcp` or `unix` | one of them | A loopback address, or an absolute path in a directory that is closed to other users |
| `tenant` | none | Whom a Unix socket stands for |

| `[tenants.NAME]` | | |
|---|---|---|
| `keys_sha256` | `[]` | The SHA-256 digests of its keys |
| `default_class`, `max_class` | `interactive`, the same | The class of its requests, and the strictest it may choose |
| `allow_class_header` | `false` | It may choose a class |
| `trusted` | `false` | It may also name sessions, place them and post events |

| `[classes.NAME]` | | |
|---|---|---|
| Bounds and deadlines | above | |
| `first_content_objective_s` | realtime 0.25 | What counts as good in the service level |

| `[canary]` | | |
|---|---|---|
| `enabled`, `interval_s`, `timeout_s`, `degraded_after` | `true`, 30, 60, 3 | [The engine's state](#the-engines-state) |

| `[[nodes]]` | | |
|---|---|---|
| `name`, `upstream`, `stt`, `tts` | the first two required | A GPU node's engine and speech servers |
| `roles` | `["realtime", "background"]` | Whether it takes calls, agents or both |
| `max_calls` | 2 | The calls on it at most |
| `max_agents` | required with both roles | The agents' sessions on it at most, or `"unbounded"` |
| `draining` | `false` | It takes no new session |

| `[placement]` | | |
|---|---|---|
| `calls` | `"spread"` | `"fill"` puts calls on the first node with a free line, which makes the next one a warm spare |
| `idle_s` | 300 | How long a session keeps its node without a request |
| `health_interval_s`, `health_timeout_s`, `unhealthy_after`, `healthy_after` | 1, 1, 3, 2 | The health checks, and how many in a row change a verdict |
| `failover_background_max_in_flight` | 0 | The agents' requests on a node that covers for another |

## Nodes

With `[[nodes]]` a session is placed once and stays, since its KV cache does not move.

- **Placing.** A session goes to a healthy node with its role and a free slot, at its first request or by
  `POST /v1/sessions`. It leaves after `idle_s`, with `DELETE /v1/sessions/{id}`, or with a `session_closed` event.
- **Health.** A node is healthy while its engine answers the canary and its speech servers answer `/health`. A request
  that finds the engine broken marks it at once.
- **Failover.** A session whose node is not healthy is placed again by its next request. A call's turn that had no
  content yet is sent once more elsewhere. After its first content it is not, since the caller would hear a second
  reply.
- **Covering.** A node that carries a call which moved to it, or, with `calls = "fill"`, any call as the second node,
  holds the agents' new requests until those calls end.
- **Draining.** With `draining = true` and a reload, a node's calls end where they are and its agents move. `/nodes` says
  when it is empty ([how](../../ops/RUNBOOK.md#drain-one-node)).

| Request, from a trusted tenant | Answer |
|---|---|
| `POST /v1/sessions` with `{"session_id": "voice-RM_a1", "class": "realtime"}` | 200 with `node`, `stt` and `tts`. The same again while the placement holds |
| `DELETE /v1/sessions/{id}` | 200 with `"ended": true`, or `false` if there was none |
| `GET /nodes` | Every node's verdict, sessions, requests in flight and limits, and whether it covers or drains |

## Errors

The engine's answers pass unchanged. The gateway's own have OpenAI's form, `{"error": {"message", "type", "code"}}`,
with `X-Request-Id`, and `Retry-After: 1` where trying again helps. Once a stream has begun the error comes as an event
in vLLM's form, with the type `upstream_unavailable`, `upstream_timeout` or `draining`.

| Status | `code` |
|---|---|
| 400 | `invalid_class`, `invalid_json`, `invalid_event`, `invalid_session`, `unreadable_body`, `duplicate_field`, `invalid_reply_limit`, `invalid_choices`, `too_many_choices`, `node_required` |
| 401, 403 | `invalid_api_key`, `untrusted_tenant` |
| 404, 405 | `not_found`, `unknown_node`, `method_not_allowed` |
| 408, 413 | `upload_timeout`, `body_too_large` |
| 429 | `tenant_in_flight_limit`, `queue_full`, `shed` |
| 502, 504 | `upstream_unavailable`, `upstream_timeout` |
| 503 | `in_flight_limit`, `class_in_flight_limit`, `body_budget_exhausted`, `queue_timeout`, `upstream_not_ready`, `no_healthy_node`, `no_call_slot`, `no_agent_slot`, `placement_full`, `draining` |

## Accounting

A request is counted as offered when its class is known, as admitted when it goes to an engine, and once at its end
with its outcome:

| Outcome | How it ended |
|---|---|
| `completed` | A 2xx answer, relayed whole. The only success |
| `upstream_client_error`, `upstream_server_error`, `transport_error` | The engine answered 4xx, or another status, or broke off |
| `cancelled`, `stalled` | The client left, or stopped reading |
| `timeout_*`, `refused_*` | A deadline, or a bound |
| `not_ready`, `drained`, `shed`, `invalid` | No engine could take it, a drain, a policy, or a malformed request |

The service level is good over valid requests. Good is `completed` with its first content within the class's objective.
Valid is every request but those that failed by the client's fault. A refusal is therefore a miss, so refusing requests
cannot improve the service level.

## The engine's state

vLLM's `/health` answers while its processes live, even when it generates nothing. The gateway judges by inference: an
engine is `warming` until a request succeeds, `serving` after that, and `degraded` after `degraded_after` canaries failed
in a row. The canary asks for one token at the lowest priority, only when nothing succeeded for `interval_s`. `/ready`
answers 200 while the engine serves and its `/health` answers. With nodes, it needs one for each role.

## Metrics and logs

[`metrics.txt`](metrics.txt) and, for several nodes, [`metrics-nodes.txt`](metrics-nodes.txt) list every metric with its
meaning, as a gateway exports them before any traffic. Each request logs one line at its end, with its session, class,
node, outcome, times and tokens. Where a name says first byte, it is the answer's first content.

## Admission

The evaluation compares Flatshare with what a gateway can do in front of an unchanged engine. Those policies are in
[`src/harness`](src/harness), and a gateway without an `[admission]` table runs none of them.

| `policy` | What it does | Keys |
|---|---|---|
| `static-cap` | At most so many background requests in flight | `background_max_in_flight` |
| `token-reservation` | Background requests leave part of the KV cache free, by an estimate of their tokens | `pool_tokens`, `reserved_tokens` |
| `flow-control` | Priority bands with ceilings, and eviction of the newest background request, as llm-d does | `ceilings` |
| `preempt-resubmit` | A call's turn drops the background requests that have no first byte, and they are sent again after it | |
| `lifecycle` | Holds background requests back by the course of each call | below |

Each class's queue holds `queue_limit` (1,024) requests, for at most `queue_timeout_s` (60 s), or with `lifecycle` for
at most `max_defer_s`.

### The lifecycle policy

It follows a call through its [events](../../docs/PROTOCOL.md#lifecycle-events) and has three switches, each on by
default. `headroom` keeps `headroom_tokens` free from the moment the caller speaks (`trigger = "onset"`) or asks
(`"request"`). `throttle` bounds the background prefill admitted during a turn to `critical_prefill_budget_ms` of
predicted time. `degrade` caps a reply that finds too little room at `degrade_max_tokens`. In front of an unchanged vLLM
none of this helped ([why](../../docs/DECISIONS.md#the-room-for-a-call-is-made-in-the-engines-scheduler)).

## What it costs

On the reference deployment it adds 0.12 ms to a call's first token at the median
([record](../../benchmarks/results/2026-10-29-gateway-window/README.md)). In one process with a stand-in engine, on a
2.1 GHz Xeon, 99.99% of requests spend less than 2 ms in it, and a 64 KiB body costs 0.35 ms:

```sh
cargo run --release -p flatshare-gateway --example overhead
```

## Tests

`cargo test -p flatshare-gateway` takes a few seconds and needs only loopback. The integration tests put the gateway
between a raw HTTP client and a stand-in engine. [`tests/fixtures`](tests/fixtures) holds what the engine's and the
worker's tests read, which `make gateway-fixtures` writes.
