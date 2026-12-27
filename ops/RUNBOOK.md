# Runbook

How to deploy, check, operate and recover the reference deployment: two GPU nodes, Phastform and Gray, and the control
host cyan. For one machine with another GPU see the [portable node](../deploy/portable/README.md), and for a rented host
the [single-host kit](../deploy/a100/README.md). When something is wrong, start at [Failures](#failures).

| Host | Units | What listens |
|---|---|---|
| Phastform, the calls' GPU | `flatshare.target`, which starts `flatshare-engine`, `flatshare-stt` and `flatshare-tts` | Unix sockets only |
| Gray, the spare | The same, started by hand, since other people use the host | Unix sockets, and the engine's loopback ports ([why](#a-node-without-user-namespaces)) |
| cyan, the control host | `flatshare-gateway`, `flatshare-voice-worker`, `flatshare-livekit`, `flatshare-voicenet`, and a `flatshare-tunnel@NODE` for each node | The gateway, on 127.0.0.1:18080 |

- **Units** are `systemd --user` units. Lingering keeps them running after a logout and starts them at boot.
- **Sockets** are in `$XDG_RUNTIME_DIR/flatshare`, which only the deploying user may enter: `engine.sock`, `stt.sock`
  and `tts.sock` on a GPU node, and on cyan `gateway.sock` and each node's through its tunnel, such as
  `phastform-engine.sock`.
- **Cores on cyan.** The gateway has 0–7, load generators 16–31 and the voice plane 32–47.

## Deploy

From a workstation with SSH to the hosts, each called by the name of its directory under `deploy/`:

```sh
export FLATSHARE_SSH="ssh -F $HOME/.ssh/flatshare_config"      # your SSH command for the hosts

deploy/deploy.sh phastform                                     # release HEAD's commit
deploy/deploy.sh gray
deploy/build-gateway.sh peacock                                # this commit's gateway, built on a Linux host with rustup
deploy/deploy.sh cyan --gateway build/flatshare-gateway-<id>

deploy/deploy.sh phastform --status                            # its releases
deploy/deploy.sh phastform --rollback                          # back to the previous one, or --to ID
```

A release that restarts an engine would break the calls on it, so drain them first:

```sh
ssh -F ~/.ssh/flatshare_config cyan python3 flatshare/src/deploy/bin/flatshare-release drain      # no new calls; waits for the others
deploy/deploy.sh phastform
ssh -F ~/.ssh/flatshare_config cyan python3 flatshare/src/deploy/bin/flatshare-release undrain
```

### What a release does

[`flatshare-release`](../deploy/bin/flatshare-release) unpacks the commit into `~/flatshare/releases/ID` and changes
nothing that runs before it has checked it:

1. **Prepare.** It checks the upload's hash, and builds the Python environments whose locks changed.
2. **Verify.** It checks every file, each environment's imports, the binaries, the serving profile's scheduler, and the
   models a unit needs.
3. **Drain.** It waits for calls to end, at most 300 s (`--drain-timeout`), and 60 s for the engine's requests.
4. **Switch.** The link `current` moves to the release. Units whose inputs changed restart, and the gateway reloads
   without a gap. A release of documents restarts nothing.
5. **Check.** It watches each restarted unit for 10 s, holds the running configuration to `serving.json`, and looks at
   what listens. If anything fails, it switches back to the release before.

| Exit status | Meaning |
|---|---|
| 0 | The release runs |
| 1 | A check failed. Nothing was switched, or it was switched back |
| 2 | Wrong use, or the host or the upload was not ready. Nothing was switched |
| 3 | Switching back failed too ([what to do](#releases)) |

- `--no-switch` stops after step 2. The newest three releases stay on the host (`--keep`).
- A lost SSH session does not stop a release. Read `--status`, or `~/flatshare/releases/release.log`.
- Without `--gateway`, a release of cyan keeps the gateway it runs, and refuses if the crates have changed.
- Release nothing to cyan while a campaign measures there.
- A unit that the repository no longer has runs until the next reboot, so stop it by hand.

### First time on a host

1. `loginctl enable-linger $USER`.
2. `deploy/deploy.sh HOST`, which needs uv 0.11.27 or newer in `~/.local/bin`. Nothing runs yet.
3. `bash ~/flatshare/src/deploy/HOST/bootstrap.sh` on the host. A GPU node fetches its models. cyan installs LiveKit and
   makes its keys and the three tunnel keys. On cyan, also write `FLATSHARE_TUNNEL_TARGET=<user>@<gpu node>` to
   `~/.config/flatshare/tunnel-NODE.env`.
4. `deploy/authorize-tunnel.sh cyan NODE`, from the workstation. Each key may only reach its node's socket, through
   `netcat-openbsd`. A soak's guard needs `deploy/authorize-guard.sh cyan NODE` as well.
5. On cyan, write `~/.config/flatshare/gateway.toml` (mode 600) from
   [`gateway.example.toml`](../deploy/cyan/gateway.example.toml). It holds each client key's digest, from
   `printf '%s' "$key" | sha256sum`.
6. On cyan, `systemctl --user enable --now flatshare-gateway.socket flatshare-gateway`.

## Start, stop, status

```sh
# on a GPU node
systemctl --user start flatshare.target                   # the three servers; ready when the engine is
systemctl --user restart flatshare-engine                 # returns once /health answers
systemctl --user list-units 'flatshare-*'
journalctl --user -u flatshare-engine -f
bash ~/flatshare/src/deploy/phastform/smoke.sh            # a voice turn end to end, GPU memory, what listens
systemctl --user stop flatshare.target flatshare-engine flatshare-stt flatshare-tts     # pause the node

# on cyan
systemctl --user start flatshare-voice-worker             # and what it needs: the tunnel, the gateway, LiveKit
sockets=unix:$XDG_RUNTIME_DIR/flatshare/phastform
bash ~/flatshare/src/deploy/phastform/smoke.sh $sockets-engine.sock $sockets-stt.sock $sockets-tts.sock
```

A unit counts as started once its server answers. [Drain a node](#drain-one-node) that the gateway names before you
pause it, or it pages.

What the engine runs is a [variant](../deploy/phastform/variants/README.md). The service runs `make-room-serve`, without
the routes that only a measurement needs:

```sh
~/flatshare/src/deploy/phastform/variant.sh use make-room-serve
~/flatshare/src/deploy/phastform/variant.sh measure off
```

**On a shared host**, look at `nvidia-smi`, `free -g` and `df -h /dev/shm` first. The CPU tier takes 20 GiB. `gpu-guard`
keeps a unit from starting while someone else's process holds the GPU, and cannot stop one that starts later.

## The gateway

```sh
systemctl --user reload flatshare-gateway                 # a changed gateway.toml or binary, without a gap
systemctl --user restart flatshare-gateway                # drains, then starts; connections wait meanwhile
journalctl --user -u flatshare-gateway -f                 # a JSON line for each request

curl -s 127.0.0.1:18080/health                            # the process is up
curl -s 127.0.0.1:18080/ready                             # 200 while the engine serves, or 503 and why
gateway() { curl -s --unix-socket $XDG_RUNTIME_DIR/flatshare/gateway.sock "localhost/$1"; }
gateway nodes | jq                                        # each node's health, calls and agents
gateway metrics
```

[Its README](../crates/flatshare-gateway/README.md) explains every key and metric.

- **A reload** starts a successor that takes the sockets while the old process drains. One that is not up within 10 s
  fails the reload and changes nothing.
- **A restart** gives calls 30 s to end (`drain_timeout_s`) and background requests 5 s. If you raise `drain_timeout_s`,
  raise `--wait` in the unit's `ExecStop` with it.
- **A change to `[[listen]]`** needs the same change to `ListenStream=` in `flatshare-gateway.socket`, and a restart of
  both units.

## The voice plane

LiveKit and the worker run in a network namespace of their own, `flatshare-voicenet`, which has no way out.
`deploy/bin/in-voicenet COMMAND` runs a command there.

The worker's unit takes every call, as a measurement needs. **To serve**, link the `serve` variant, which takes the two
calls the profile allows, and none while the engine does not serve or a release drains:

```sh
units=~/.config/systemd/user/flatshare-voice-worker.service.d
mkdir -p $units
rm -f $units/variant-vad-turns.conf
ln -s ~/flatshare/src/deploy/cyan/variants/serve/flatshare-voice-worker.conf $units/variant-serve.conf
systemctl --user daemon-reload && systemctl --user restart flatshare-voice-worker
jq < $XDG_RUNTIME_DIR/flatshare/voice-worker.json         # its state: the calls, and whether it takes another
```

| Variant | What it sets | For |
|---|---|---|
| `serve` | Serve mode, and each call placed on a node ([modes](../python/flatshare_voice/README.md#bench-and-serve-modes)) | Serving |
| `vad-turns` | A turn ends after a fixed pause | Measurements, whose callers are synthetic |
| `no-events`, `no-preemptive-generation` | The worker's events, or its early generation, off | Measurements |
| `node-binding` | Calls placed on a node outside serve mode too | Drills on two nodes |

## Two GPU nodes

The gateway sends calls to Phastform and keeps Gray as a [warm spare](../docs/ARCHITECTURE.md#two-gpus). `gateway.toml`
has a `[[nodes]]` entry for each in place of `upstream` ([every
key](../crates/flatshare-gateway/README.md#configuration)).

- **Health.** A node is unhealthy after 3 failed checks a second apart, of its engine or either speech server, and
  healthy again after 2 good ones.
- **Failover.** A failed node's sessions move to the other with their next request. While the spare carries calls, its
  agents' requests wait. Sessions that moved stay, and new ones go to the first node once it is healthy.
- **Sizes.** `max_calls` holds every call the worker takes, 2. `max_agents` is what a card serves beside them, 24 on
  Phastform and 12 on Gray.
- **Slots.** A session holds its slot until its client ends it or it is quiet for `idle_s`, 150 s. A client that starts
  sessions without ending them gets 503 `no_agent_slot` until the old ones run out.

<a id="drain-one-node"></a>**Drain one node** for maintenance, at a quiet time, so that no call fails:

1. Set `draining = true` in its `[[nodes]]` entry and reload the gateway. New calls and the agents' next requests go to
   the other node.
2. Wait until its last call has ended: `gateway nodes | jq '.nodes[] | {name, draining, drained, sessions}'`.
3. Pause the node, do the work, and start it. A draining node does not page.
4. Once it is healthy, remove `draining` and reload.

**Gray in windows.** Start its target by hand. cyan's `install.sh` enables `flatshare-tunnel@gray` while `gateway.toml`
names Gray. To end a window, drain Gray, reload without its entry, and `systemctl --user disable --now
flatshare-tunnel@gray`.

## Monitoring

1. Run Prometheus on cyan as the deploying user, with
   [`prometheus.example.yml`](prometheus/prometheus.example.yml). It scrapes the gateway's `/metrics` and, through the
   gateway, each engine's. With two nodes use the example's commented jobs, one for each node.
2. Load [`rules.yml`](prometheus/rules.yml), the alerts below and
   [the two objectives](../docs/PRODUCTION.md#classes-and-objectives). `make check-rules PROMTOOL=<promtool>` tests them.
3. Import [`flatshare.json`](grafana/flatshare.json) into Grafana.

The voice worker's own metrics are not scraped, since nothing reaches its namespace. Its journal has a line for each
session.

## Drills

A drill breaks one part of the running service from a workstation, and writes what happened to
`~/flatshare/runs/drills`. It takes the same lock on cyan as a measurement, except for `cold-start.sh`. The results of
the recorded ones are in
[BENCHMARKS.md](../docs/BENCHMARKS.md#what-happens-when-a-part-fails).

| Drill | What breaks | What should happen |
|---|---|---|
| `ops/drills/drill.sh engine-kill` | The engine, beside two calls' and four background streams | Each stream ends with an error event, and requests succeed once the engine is back |
| `ops/drills/drill.sh gateway-reload` | Nothing: a reload | No request fails, and every voice turn is whole |
| `ops/drills/drill.sh gateway-restart` | The gateway, restarted | No request fails, and answers come once the drain is over |
| `ops/drills/drill.sh gateway-kill` | The gateway, killed | Streams break, and requests succeed once it is back |
| `ops/drills/node-failover.sh kill\|stop` | The engine of the calls' node | The calls move within a turn or two, and the spare's agents wait |
| `ops/drills/cold-start.sh engine\|box` | A restart, timed. `--cold` empties the compile caches first | Each server's start time |
| `flatshare-bench drill cpu-tier --out FILE`, on cyan | The CPU tier gets twice what it holds | The oldest prompt is gone and the latest loads back |

<a id="soaks"></a>[Campaigns](../benchmarks/e2/README.md) and
[soaks](../python/flatshare_bench/README.md#hours-of-service) are measurements. `flatshare-bench e2 reset` on cyan
undoes what one changed there.

## Upgrading a component

| Component | Upgrade | Going back |
|---|---|---|
| vLLM and the Python environments | A new lock file, then a release | `--rollback` |
| The gateway, Flatshare's code, the serving profile | A release | `--rollback` |
| The models | Their revision in `engine.yaml` or `stt.yaml`, `deploy/phastform/bootstrap.sh` on each node, then a release | `--rollback`, while the old revision is in the Hugging Face cache |
| LiveKit | Its version in `deploy/cyan/bootstrap.sh` and in `flatshare-release` (`tools`), `bootstrap.sh`, then a release | `--rollback`, then the old release's `bootstrap.sh`, then restart `flatshare-livekit` |
| Kokoro-FastAPI | Its commit in `flatshare-release` (`vendor`) and both `bootstrap.sh`, then `bootstrap.sh` and a release | `--rollback`, then `git checkout` of the old commit in `~/flatshare/vendor/Kokoro-FastAPI`, then restart `flatshare-tts` |

## State and secrets

A gateway reload keeps the sessions' placements. A restart loses them, and each session's next request makes its own
again. A restart of LiveKit or the worker ends the calls, and one of the engine loses its KV cache.

| Item | Where | If lost | To change it |
|---|---|---|---|
| `gateway.toml` | cyan, `~/.config/flatshare` | Keep a copy | Edit and reload |
| The clients' keys | With the clients. `gateway.toml` has their SHA-256 | Issue new ones | Add the new digest, reload, move the client, remove the old digest, reload |
| `metrics-key`, `cache-salt-secret` | cyan, `~/.config/flatshare` | `install.sh` makes them | Replace the file and reload. A new salt starts every prefix cache cold |
| LiveKit's key and secret | cyan, `~/.config/flatshare/livekit.env` | `bootstrap.sh` makes them | Remove the file, run `bootstrap.sh`, restart LiveKit and the worker while no call runs |
| The tunnels' keys | cyan, `~/.ssh/flatshare_tunnel_*_ed25519` | `bootstrap.sh` makes them | Remove them, run `bootstrap.sh` and `deploy/authorize-tunnel.sh`, restart the tunnels |
| The tunnels' targets | cyan, `~/.config/flatshare/tunnel-NODE.env` | Keep a copy | Edit and restart the tunnel |

## A node without user namespaces

Gray's Ubuntu 24.04 refuses unprivileged user namespaces, and the deploying user has no root there. A GPU server then
cannot have a network namespace of its own. Each release asks the kernel (`deploy/bin/private-net-check`) and, where the
answer is no, runs the servers in the host's namespace. They still serve on Unix sockets alone. The engine's internal
loopback ports are then visible to the host's other users, and the check of what listens accepts exactly those.

An administrator can lift the limit with `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`. Release again
and restart the servers after that.

## Failures

When a call fails or waits, look in this order:

1. `curl 127.0.0.1:18080/health` on cyan. No answer: the gateway is [down](#flatsharegatewaydown).
2. `curl 127.0.0.1:18080/ready`. A 503 says why: [not ready](#flatshareenginenotready),
   [degraded](#flatshareenginedegraded) or [warming](#flatshareenginewarming).
3. `gateway nodes`. A node may be [unhealthy](#flatsharenodeunhealthy) or [covering](#flatsharenodecovering).
4. The gateway's journal for refusals: 503 and 429 carry their reason.
5. Otherwise it is [the voice plane](#the-voice-planes-errors): the worker's journal and LiveKit's.

### Alerts

Every alert's `runbook_url` opens its row here.

| Alert | Severity | What it means | What to do |
|---|---|---|---|
| <a id="flatsharerealtimefirstbytebudgetburn"></a>`FlatshareRealtimeFirstByteBudgetBurn` | Page | Voice requests fail, are refused, or wait over 250 ms for their first content | `flatshare:requests_terminal:rate5m` by outcome, then `gateway nodes` and the calls' node's KV cache and engine journal. With more agents than the profile allows, lower the node's `max_agents` and reload |
| <a id="flatsharerealtimefirstbytebudgetslowburn"></a>`FlatshareRealtimeFirstByteBudgetSlowBurn` | Ticket | The same, slowly | The same |
| <a id="flatshareoverheadbudgetburn"></a>`FlatshareOverheadBudgetBurn` | Page | Over 1% of requests spend over 2 ms in the gateway | Something else runs on cyan's cores 0–7. The dashboard's "The gateway's own time, p99" gives the route |
| <a id="flatshareoverheadbudgetslowburn"></a>`FlatshareOverheadBudgetSlowBurn` | Ticket | The same, slowly | The same |
| <a id="flatsharegatewaydown"></a>`FlatshareGatewayDown` | Page after 2 min | Prometheus cannot read `/metrics` | `systemctl --user status flatshare-gateway flatshare-gateway.socket`. If the gateway serves, Prometheus's metrics key is the old one |
| <a id="flatsharerequestsrefusedforcapacity"></a>`FlatshareRequestsRefusedForCapacity` | Ticket | 503 `in_flight_limit`, `class_in_flight_limit` or `body_budget_exhausted`, or 429 `tenant_in_flight_limit`: a bound is reached | `flatshare_gateway_in_flight` by class. After a reload the old process's requests count too. If the load is real, raise the bound and reload |
| <a id="flatsharedeadlinesmissed"></a>`FlatshareDeadlinesMissed` | Ticket | 504 `upstream_timeout`, its error event, or 408 `upload_timeout` | The request's log line names the deadline, `classes.CLASS.KEY`. Then the engine's waiting requests |
| <a id="flatshareenginenotready"></a>`FlatshareEngineNotReady` | Page after 1 min | 502 `upstream_unavailable`: the engine or its tunnel is down | The [tunnel's row](#tunnels-and-keys). An engine restarts by itself in about two minutes |
| <a id="flatshareenginedegraded"></a>`FlatshareEngineDegraded` | Page after 2 min | The engine answers `/health`, and three canaries in a row have failed | The engine's journal, and `flatshare_gateway_canary_probes_total`. A success clears it. Otherwise restart the engine |
| <a id="flatshareenginewarming"></a>`FlatshareEngineWarming` | Ticket after 15 min | No request has succeeded since the gateway started | An engine takes 1.5 minutes to start, and 9 with cold compile caches. If it has started, treat it as degraded |
| <a id="flatshareenginemetricsdown"></a>`FlatshareEngineMetricsDown` | Ticket after 5 min | The engine's metrics do not come through | As for not ready, then `gateway metrics/engine`, or `gateway 'metrics/engine?node=NODE'` with two nodes |
| <a id="flatsharestreamsbroken"></a>`FlatshareStreamsBroken` | Ticket | Replies ended with the `upstream_unavailable` error event | The engine died or its tunnel dropped: their journals at those times |
| <a id="flatsharekvpoolfullwithwaiting"></a>`FlatshareKvPoolFullWithWaiting` | Ticket after 10 min | The KV cache is over 95% full with requests waiting | Expected beside agents under `make-room-serve`. On plain vLLM the calls wait too, so switch the variant |
| <a id="flatsharenodeunhealthy"></a>`FlatshareNodeUnhealthy` | Page after 1 min | A node's engine or a speech server does not answer. Its calls have moved | `gateway nodes` names the part. Read its journal and the tunnel's, and restart it if it has not restarted itself |
| <a id="flatsharenodecovering"></a>`FlatshareNodeCovering` | Ticket after 5 min | A node carries calls that moved to it, and its agents wait | Expected until those calls end. `flatshare_gateway_node_failover_waiting` counts the waiting requests |
| <a id="flatsharecallsrefused"></a>`FlatshareCallsRefused` | Ticket | Calls get 503 `no_call_slot`, or 502 after their node failed | Bring the failed node back, or let the worker take fewer calls |

### The gateway's errors

| Symptom | Cause | What to do |
|---|---|---|
| 401 `invalid_api_key` | `gateway.toml` has no digest of the key | `printf '%s' "$key" \| sha256sum`, add it, reload |
| 503 `no_agent_slot` | Every node has its `max_agents` sessions, or a request without a session met a node that carries a call | `gateway nodes`. A slot frees when its session ends or goes quiet |
| 429 `queue_full`, 503 `queue_timeout` | An `[admission]` policy's queue | Only a measurement sets one |
| At start: "cannot listen", with "Address already in use" | A gateway runs outside its unit | Stop it |
| At start: "inherited sockets that no [[listen]] entry names" | `ListenStream=` and `[[listen]]` differ | Make them the same, `daemon-reload`, restart both units |
| A reload fails: "its successor did not take over" | The new process stopped at its start. The old one serves on | Its journal says why |
| `flatshare-gateway.socket`: `service-start-limit-hit` | The gateway crashed five times in 10 s | Fix what the journal says, `systemctl --user reset-failed` for both units, start both |

### The GPU servers

| Symptom | Cause | What to do |
|---|---|---|
| "Free memory on device … less than desired GPU memory utilization" | Something else holds GPU memory. The engine needs 10.83 GiB free at its start, Whisper 2.32 | `nvidia-smi`. `Restart=on-failure` tries again |
| `start-limit-hit` | A fourth start within 30 minutes, deliberate ones included | Fix what the journal says, `systemctl --user reset-failed UNIT`, start |
| "serving-check: N setting(s) differ" | The engine runs other settings than its profile, named above the line | `variant.sh use make-room-serve` without flags. A changed profile needs `make profiles UPDATE=1`, a commit and a release |
| "make_room.reserve_tokens leaves no room for a request" | The reserve and the longest request exceed the KV cache | Lower `make_room.reserve_tokens`. The service uses 0 |
| "unshare failed: Operation not permitted" | The kernel refuses user namespaces | [A node without them](#a-node-without-user-namespaces) |
| "systemd-oomd killed N process(es) in this unit" | The host ran short of memory. The CPU tier holds 20 GiB | The unit restarts. Find what else uses the memory |
| `/server_info` answers 500 | vLLM cannot find uv | The unit's `PATH` needs `~/.local/bin`, and `VIRTUAL_ENV` the engine's environment |

### Tunnels and keys

| Symptom | Cause | What to do |
|---|---|---|
| `curl --unix-socket $XDG_RUNTIME_DIR/flatshare/phastform-engine.sock localhost/health` fails on cyan | The network, the node or its server | The tunnel reconnects within 30 s, and its journal says why it ended. On the node, `ls $XDG_RUNTIME_DIR/flatshare` shows which servers are up |
| "Permission denied (publickey)" | The node does not know the key | `deploy/authorize-tunnel.sh cyan NODE` |
| The tunnel's unit fails with status 2 | `tunnel-NODE.env` names no target | Fix it and restart the unit |
| Slow first bytes, and "no more sessions" in the node's sshd | Its `MaxSessions` is below 10 | Set `FLATSHARE_TUNNEL_SESSIONS` in `tunnel-NODE.env` to it |
| A soak: "the guard cannot read NODE's GPU" | The guard's key is not authorized | `deploy/authorize-guard.sh cyan NODE`, or `--guard NODE=off` |

### The voice plane's errors

| Symptom | Cause | What to do |
|---|---|---|
| "refusing a call: …" | Both lines are busy, the engine does not serve, or a release drains | `voice-worker.json` says which. A drain left behind needs `flatshare-release undrain` |
| Transcripts are prompt and replies start seconds later | The turn detector expects the caller to go on | `voice.endpointing_max_delay_s` in the profile, tried on real pauses first ([a measurement](../benchmarks/results/2026-12-02-voice-endpointing/README.md)) |
| The worker cannot reach LiveKit | The namespace was restarted | `systemctl --user restart flatshare-voicenet flatshare-livekit` |
| A caller run: "the agent never listened" | The worker is not registered | Its journal, then restart it |
| "FLATSHARE_… must be …" or "… is not set", every 5 s | A drop-in's value ([the settings](../python/flatshare_voice/README.md#the-voice-agent)) | `systemctl --user cat flatshare-voice-worker`, fix it, `daemon-reload`, restart |
| "FLATSHARE_TURN_DETECTION=vad is the synthetic callers' fixed endpointing …" | `serve` and `vad-turns` are both linked | Unlink `variant-vad-turns.conf` |
| "lifecycle events do not reach the control plane" | The gateway is down, or `FLATSHARE_LLM_UDS` is not its socket | Check the gateway. Lost events are not sent again |

### Releases

| Symptom | Cause | What to do |
|---|---|---|
| "fails its checks (…): nothing switched" | A check of step 2, named above the line | Fetch the model, bring the gateway with `--gateway`, or fix the tree, and deploy again |
| "failed after the switch", then "the host runs OLD again" | A unit or a check failed | That unit's journal |
| "the gateway's nodes against the serving profile's envelope" | A node in `gateway.toml` allows more than the profile, such as `max_agents` over 24 beside the calls | Set the named key to what the check prints, reload, deploy again |
| "switching back to OLD failed too" (status 3) | Something outside the releases changed: the GPU, a model, a file in `~/.config` | `systemctl --user list-units 'flatshare-*'`, fix it, `flatshare-release rollback --to ID` |
| "the voice worker still has N call(s) after S s" | Calls outlasted the drain | Later, or a longer `--drain-timeout`. `--force` cuts them |
| The drain waits for a fresh status | The worker has not written `voice-worker.json` since the drain began | The worker's journal |
| "a measurement (pid N) runs on this host" | A measurement or a drill runs | Wait. `--force` releases anyway |
| "the units carry a measurement's drop-ins" | A measurement was stopped | `flatshare-bench e2 reset` on cyan |
| "the switch from A to B begun at … did not finish" | A release was killed | Deploy again |
