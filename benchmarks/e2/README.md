# Calls beside agents

The main evaluation: two scripted callers beside a replay of coding-agent sessions, once for each configuration. A file
in [`arms/`](arms) is one configuration ([its keys](../../python/flatshare_bench/README.md#a-run-beside-callers)), a
file in [`campaigns/`](campaigns) lists some of them, and [`campaign.sh`](campaign.sh) measures a list from a
workstation:

```sh
export FLATSHARE_SSH="ssh -F $HOME/.ssh/flatshare_config"
benchmarks/e2/campaign.sh --dry-run --round 1 benchmarks/e2/campaigns/main.campaign
benchmarks/e2/campaign.sh --pause --round 1 benchmarks/e2/campaigns/main.campaign
```

For each configuration it switches the GPU node's engine, runs
[`flatshare-bench e2 run`](../../python/flatshare_bench/README.md#a-run-beside-callers) on the control host, and fetches
the run into `$FLATSHARE_E2_RESULTS`. A run takes about 12 minutes, and a switch of the engine two more.

- **A round is a sample.** `--round N` replays one sample of the agents to every configuration, and each round another
  one. Even rounds run the list backwards, so that no configuration always comes first. Five rounds give a comparison.
- **It resumes.** A complete run is skipped, so start a stopped campaign again. The first failure stops it, and that
  run's `run.json` says what failed.
- **It cleans up.** At the end it writes the campaign's report and puts the gateway and the worker back. `--pause` also
  stops the GPU node.
- **`--until HH:MM`** (UTC) starts nothing that would end later. **`--local`** runs a campaign on a
  [single host](../../deploy/a100/README.md#single-host-mode). `FLATSHARE_GPU=gray` runs it on the second GPU node.

Before the first campaign, [deploy both hosts](../../ops/RUNBOOK.md#deploy), link the worker's `vad-turns` variant, and
put the corpus and the callers' audio on the control host. A release has the commands in environments of their own:

```sh
export PATH=~/flatshare/venvs/bench/bin:~/flatshare/venvs/voice/bin:$PATH
flatshare-bench scale-traces traces.jsonl ~/flatshare/data/weka-x32 --factor 32
python benchmarks/e2/long_traces.py ~/flatshare/data/weka-x32 ~/flatshare/data/weka-x32-long 48
flatshare-voice render-callers ~/flatshare/data/callers --tts-url http://localhost/v1 \
  --uds "$XDG_RUNTIME_DIR/flatshare/phastform-tts.sock"
```

`long_traces.py` picks the 48 sessions with the longest contexts, which the comparisons beside 24 sessions replay.

## Campaigns

| Campaign | What it measures | In the [report](../../docs/REPORT.md) |
|---|---|---|
| `main` | The calls alone, tuned vLLM, the best alternative and Flatshare | Table 1, Figure 2 |
| `parts` | Flatshare as its parts are added, each against the one before | Table 2, Figure 3, Flatshare's marks in Figure 5 |
| `alternatives` | What else an operator can deploy: vLLM's settings, SGLang, gateways | Figure 5 |
| `sessions` | How many agent sessions fit beside the calls | Figure 6 |
| `settings` | Four and six callers, and sessions with shorter contexts | §5.6 |

## Configurations

Each has two callers beside 24 sessions with the longest contexts, unless its name says otherwise. The records are older
than these names, and the last column gives the names of the same configuration there. Records whose names begin with
`disc-` ran without the warm-up turn that every configuration has now.

| File | What runs | In the records |
|---|---|---|
| `calls-alone`, `-4`, `-6` | Two, four or six calls with the GPU to themselves | `w5-a1-voice`, `-c4`, `-c6`, `a1-voice` |
| `vllm-tuned` | vLLM with 512-token steps, the baseline | `w5-disc-frozen-s24`, `disc-frozen-s24` |
| `vllm-tuned-2-sessions` to `-12-sessions` | The baseline beside fewer sessions | `rg-disc-frozen-s2` to `-s12` |
| `vllm-1024-steps` | vLLM with 1,024-token steps | `disc-a4-b1024-t0-s24` |
| `vllm-watermark` | vLLM that keeps a tenth of the KV cache free | `disc-a5-watermark10-s24` |
| `vllm-queue-limit` | vLLM with a limit on its queue | `disc-a5-queued8192-s24` |
| `vllm-pr-54530` | vLLM #54530, which preempts at the limit of running requests | `disc-a7a-pr54530-s24` |
| `sglang` | SGLang | `disc-a7b-sglang-s24` |
| `sglang-hicache` | SGLang with its host tier | `disc-a7b-sglang-hicache-s24` |
| `gateway-cap-1` | A gateway that lets in one agent's request at a time | `sweep-disc-frozen-cap1-s24` |
| `gateway-cap-2`, `-8` | Two, and eight | `disc-a6-cap2-s24`, `-cap8-s24` |
| `gateway-reserve` | A gateway that keeps 2,048 tokens free | `disc-a6-reserve2048-s24` |
| `gateway-flow-control` | What llm-d's router does | `disc-a8a-flow-s24` |
| `gateway-smg` | SMG's router in front of the engine | `disc-a8b-smg-s24` |
| `gateway-lifecycle` | Flatshare's first design, a gateway that follows each call | `disc-a9-gateway-only-s24` |
| `gateway-resubmit` | A gateway that aborts the agents' requests and submits them again | `w5-disc-a8c-resubmit-s24`, `disc-a8c-resubmit-s24` |
| `kv-preemption` | The baseline with KV preemption | `w5-disc-pr-a-s24` |
| `held-prefill` | The same with held prefill | `w5-disc-pr-ab48-s24` |
| `short-steps` | The same with 256-token steps | `sweep-disc-pr-ab48-b256-t0-s24` |
| `early-start` | The same with the early start | `opt-disc-ret-s24` |
| `held-decodes` | The same with held decodes | `opt-disc-hold-s24` |
| `flatshare` | Every part, as the service runs it | `queue-disc-s24`, with its queue's earlier bound of 120 s |
| `flatshare-4-sessions`, `-12-`, `-40-` | The same beside fewer and more sessions | `queue-disc-s12`, and `opt-disc-hold-s4` before the queue and the faster loads |
| `flatshare-4-callers`, `flatshare-6-callers` | The same with more callers | `opt-disc-hold-c4-s24`, `-c6-s24`, before the queue and the faster loads |
| `vllm-tuned-short`, `flatshare-short` | Both beside 16 sessions of the whole corpus | `w5-std-frozen-s16`, and `opt-std-ret-s16` before the held decodes |

The other names in the records are of configurations that v1.28 has, in
[`benchmarks/e2/arms`](https://github.com/StevenWang-CY/flatshare/tree/v1.28/benchmarks/e2/arms), and each run's own
`arm.toml` has the whole configuration. The run directories, with what the compact records leave out, are in the
[releases](https://github.com/StevenWang-CY/flatshare/releases) v0.3, v1.0 and v1.3.
