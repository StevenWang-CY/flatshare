# flatshare-bench

The evaluation of Flatshare: scripted calls beside a replay of recorded Claude Code sessions, the records they leave,
and the figures and tables drawn from them. [BENCHMARKS.md](../../docs/BENCHMARKS.md) has the results.

| Command | What it does |
|---|---|
| `scale-traces` | Shrinks the recorded sessions so that they fit a small context |
| `e2 run`, `e2 report`, `e2 export` | One configuration beside its load, the comparison of several, and the record to commit |
| `soak run`, `soak report`, `soak export` | The deployed service for hours, its summary, and the record to commit |
| `tiers` | What a prompt costs computed, loaded from the CPU tier, and found on the GPU |
| `voice-turn` | One voice turn, stage by stage, without a call |
| `kv-metrics` | vLLM's own figures of how long KV blocks live and wait |
| `drill` | The client's side of the failure drills in [`ops/drills`](../../ops/README.md) |
| `mock-server` | A stand-in for an engine, for trying a replay |

`flatshare-bench COMMAND --help` lists the options. `python -m flatshare_bench.figures` and `python -m
flatshare_bench.figures.tables` are `make figures` and `make tables`.

```sh
uv sync --python 3.12 --extra test     # in python/flatshare_bench. On macOS, --python 3.13
uv run pytest
```

Reading records needs none of the replay's dependencies: AIPerf, which plays the agents, is the extra `aiperf`.

## The agents' sessions

The corpus is SemiAnalysis's [393 recorded
sessions](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) of Claude Code, with their subagents and
pauses. A request is a list of hashes, one for each block of 64 tokens, and the main agents' median prompt is 254,000
tokens. `scale-traces` keeps the hashes and makes the blocks smaller:

```sh
curl -sSL --fail -o traces.jsonl \
  https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/main/traces.jsonl
flatshare-bench scale-traces traces.jsonl weka-x32 --factor 32
```

Which requests share a prefix, and how much of it, stays exactly as recorded. Prompts and replies shrink by the same
factor. At 32 the longest request is 31,144 tokens and the main agents' median 7,900, and at 64 they are half that.

[AIPerf](https://github.com/ai-dynamo/aiperf) replays the sessions with its `agentic_replay`, set up in
[`configs/agentic_replay.yaml`](configs/agentic_replay.yaml): it keeps a number of sessions running, each with its
recorded pauses, and starts another when one ends. This package gives AIPerf two plugins. `weka_trace_scaled` reads the
scaled blocks, which AIPerf 0.13 would read at 64 tokens each, and `flatshare_chat` marks each request with its session
and class.

## A run beside callers

```sh
flatshare-bench e2 run benchmarks/e2/arms/vllm-tuned.toml --out runs/vllm-tuned
flatshare-bench e2 report runs/* --out report
flatshare-bench e2 export runs/* --out benchmarks/results/DATE-NAME
```

A configuration is a file, one of [`benchmarks/e2/arms`](../../benchmarks/e2/arms). A run goes through these steps, and
one that fails is never counted:

1. **Check the engine.** Its `/server_info` must report the command line that the file asks for.
2. **Set the gateway.** The file's `[gateway]` table is merged into the host's.
3. **Empty the caches**, on the GPU and in the CPU tier.
4. **Start the agents**, and wait until they are warm.
5. **Play the calls**, and save the gateway's and the engine's metrics before and after them. The calls are the window
   that every number covers.
6. **Write the summary.** Voice-to-voice latency comes from the callers' recordings, the stages of a turn from the
   worker's journal, and the agents' tokens from AIPerf's own records. A metric that nobody exports is null, never zero.

| Key of the file | Meaning |
|---|---|
| `label` | Its name in reports |
| `[voice] callers`, `turns`, `barge_in`, `seed`, `warmup_turns` | The calls: how many, how long, how often the caller interrupts |
| `[voice] turn_hints`, `events`, `preemptive_generation` | What the worker sends: announced turns, the course of the call, LiveKit's early requests |
| `[agents] sessions`, `data`, `seed`, `think_cap`, `warmup`, `window_s` | The replay: sessions, corpus, sample, the longest pause, and the window of a run without calls |
| `[engine] variant`, `flags` | One of the [engine variants](../../deploy/phastform/variants/README.md), or `frozen` for the baseline, and more flags for it |
| `[gateway]` | Any of [the gateway's settings](../../crates/flatshare-gateway/README.md#configuration) |

A report puts runs with the same load beside each other and gives each configuration's median and range. Its latency
objective is the calls alone at p95 plus 250 ms. A turn that is not answered in 30 s counts as 30 s.

A record keeps what a report reads, about 15 kB a run, and no credential or home path. The report made from records is
the report made from the runs, byte for byte.

## Hours of service

A soak loads the service as it is deployed, for hours: calls arrive at random, 20 an hour, at the voice worker, beside
the replay. It changes nothing, and it refuses to start on a service that is not in order, with what to fix. It then
reads every metric once a minute, and stops the load while another user's work is on a GPU.

Before the first one, put the worker in [serve mode](../../ops/RUNBOOK.md#the-voice-plane), turn the engine's
measurement routes off (`variant.sh measure off`), and let the control host read the GPU nodes' processes with
`deploy/authorize-guard.sh cyan phastform`. Then measure the calls alone, whose p95 is `P95` below:

```sh
soak() { systemd-run --user --unit flatshare-soak --collect -p KillMode=mixed \
  -p TimeoutStopSec=900 ~/flatshare/venvs/bench/bin/flatshare-bench soak run "$@"; }
soak --hours 2 --agents-sessions 0 --out ~/flatshare/runs/soak/alone
soak --hours 24 --slo-reference P95 --agents-sessions 14 --agents-data weka-x32-long \
  --out ~/flatshare/runs/soak/day
journalctl --user -u flatshare-soak -f      # follow it
systemctl --user stop flatshare-soak        # end it early, with its summary
~/flatshare/venvs/bench/bin/flatshare-bench soak report ~/flatshare/runs/soak/day
```

The summary has a row for each hour. Calls refused by `capacity` are admission at work, `placement` means that no node
could take the call, and `no_agent` that LiveKit lost it. A row that stands out has its reasons in `events.jsonl` and
`units.jsonl` for that hour.
