# Priority scheduling on an Apple M5 Max

In four paired rounds on one M5 Max, make-room admitted a voice-sized request sooner when coding requests occupied
the KV cache. It also finished a 48-token reply sooner in the prefill workload. Background
throughput varied across rounds. The paired results include the cost to the other users of the GPU.

## What ran

| Component | Configuration |
|---|---|
| Machine | Apple M5 Max, 40 GPU cores, 48 GiB unified memory, macOS 26.6 (25G72), Metal 4 |
| Engine | CPython 3.12.13, vLLM 0.33.0+cpu, vLLM-Metal 0.33.0, MLX 0.32.4, torch 2.14.0. The runner reported `Device(gpu, 0)`. |
| Model | `mlx-community/Qwen3-1.7B-4bit` at `3b1b1768f8f8cf8351c712464f906e86c2b8269e`, context 8,192, device KV 1 GiB, 585 blocks of 16 tokens including the null block |
| Shared settings | Priority scheduling, synchronous steps, chunked prefill, prefix caching, 256 tokens per step, 32 sequences, device KV only |
| Comparison | Stock V1 Scheduler and the same scheduler with a maximum of two priority preemptions per step and a 48-token prefill-protection window |
| Revisions | Flatshare v1.28.0 (`faafd0b`) with the probes in `cbf5353` and the [engine configuration](../../../deploy/portable/engine.yaml) in `0471ca5`. Both arms used the same wheel, model revision and Unix-socket transport. |

The stock and make-room order alternated by round. Each arm started a new engine and ran the prefill probes, KV
probes and closed-loop tail workload, in that order. Both arms saw the same prompt seeds in each pair. Seeded input
controls the prompts. Autoregressive continuations and the number of turns completed by the closed-loop workload can
differ between arms. The first trial of each pressure case per arm is the warmup. All eight warmups per case are in
the raw files. Every KV trial reached the free-block threshold.

In the KV case three requests held 2,975 prompt tokens apiece and were decoding. The realtime request arrived with
at most 24 of 584 usable blocks free. In the prefill case the probe waited for three agents with 2,560 prompt
tokens apiece to be running. In round four on stock vLLM, all three had delivered a first token by the
post-reply check in every trial. The logs do not timestamp the last agent's first token relative to voice
dispatch. The [follow-up measurement](#prefill-at-dispatch) records that state directly.

The tail workload ran two simulated chat sessions and four closed-loop agents for 45 seconds per arm. Each agent
sent fresh prompts of 1,629–8,144 tokens and requested 48 output tokens with EOS disabled. The client credited
the submitted prompt length and 48 output tokens for each HTTP 200 completed during the run. The archived logs
contain aggregate rates and counts. Speech inference was idle. The workstation also ran development builds and
CPU tests during the later rounds, when absolute throughput slowed in both arms.

## Results

The pressure columns give the median of three measured trials per case per round. The tail columns give each
run's p95, with failed turns counted at 30 seconds. The final two rows take the median of each column over the four
rounds and sum the counts. These short runs characterize engine scheduling on this model and device. A voice service
level requires sustained measurements of audio arriving back at the caller.

| Round / scheduler | KV first token (ms) | Prefill 48 tokens (ms) | Tail first token p95 (ms) | Tail 48 tokens p95 (ms) | Agent req/s | Turns | Failed | Agents stopped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 stock | 1580 | 914 | 749 | 1500 | 1.07 | 13 | 0 | 0 |
| 1 room | 93 | 623 | 87 | 503 | 1 | 15 | 0 | 0 |
| 2 room | 91 | 627 | 92 | 486 | 1 | 15 | 0 | 0 |
| 2 stock | 1578 | 913 | 1384 | 2404 | 0.93 | 13 | 0 | 0 |
| 3 stock | 2123 | 1301 | 1190 | 2426 | 0.76 | 12 | 0 | 0 |
| 3 room | 168 | 688 | 147 | 862 | 0.71 | 13 | 0 | 0 |
| 4 room | 161 | 805 | 150 | 714 | 0.69 | 14 | 0 | 0 |
| 4 stock | 2200 | 1566 | 1424 | 2705 | 0.69 | 12 | 0 | 0 |
| stock | 1851.5 | 1107.5 | 1287 | 2415 | 0.845 | 50 | 0 | 0 |
| room | 127 | 657.5 | 119.5 | 608.5 | 0.855 | 57 | 0 | 0 |

The KV first token, time to 48 tokens in the prefill workload, and tail p95 all improved in every pair. The agents completed
fewer requests in two rounds, more in one, and the same number in one. Across the four equal-length windows they
completed 155 stock and 153 with make-room. These data support a latency benefit. The throughput difference is
small relative to its variation across rounds.

### Prefill at dispatch

A second collection ran the prefill case alone with the client from `fb5b282`. The engine settings, prompts
and seeds match the original four pairs. Each arm started a fresh engine. Trial zero warmed it, and trials one
through three set the round's median. Stock ran first in odd rounds and make-room first in even rounds. The
client recorded each background stream's first-token state immediately before submitting the realtime request
and again when the reply reached 48 tokens.

In 24 of 24 measured trials, two of the three background streams had delivered a first token at dispatch.

| Round | Stock 48 tokens (ms) | Make-room 48 tokens (ms) |
|---|---:|---:|
| 1 | 916 | 609 |
| 2 | 903 | 613 |
| 3 | 900 | 611 |
| 4 | 911 | 614 |

With one agent stream still waiting for its first token at dispatch, the median 48-token reply took
609–614 ms with make-room and 900–916 ms on stock. These counts describe what the client had received.
The device may already have computed a token in transit. [All 32 trials, including warmups](runs/prefill-dispatch.txt)

To repeat this check, use the arm order and seeds below, run only `prefill`, and restart the engine before each arm.
Rebuild the table with `python3 benchmarks/results/2026-12-02-mlx/table.py prefill`.

## Choosing a step cap

A second experiment brackets the portable 256-token step cap with 128 and 512, holding the two scheduling
rules, 48-token protected window, model, context, KV and workload fixed. Round one runs 128, 256, 512 and round
two reverses that order. The speech stack and repository checks finish before this experiment. Each arm starts a
new engine, warms it with one prefill probe (`--reply 48 --seed ROUND`) and runs
`tail.py ENGINE 60 4 fresh --reply 48`. Time to first content, time to all 48 tokens, failed turns and completed
agent work are the decision variables. The project's 250 ms first-content objective provides a screen on the engine
component. End-to-end gateway and voice objectives require their own measurements.

| Round | Step cap | Turns | Failed | First token p95 (ms) | 48 tokens p95 (ms) | Completed agent requests | Agent prompt tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 19 | 0 | 239 | 680 | 35 | 2703 |
| 1 | 256 | 19 | 0 | 139 | 621 | 54 | 4460 |
| 1 | 512 | 19 | 0 | 139 | 605 | 62 | 5176 |
| 2 | 512 | 19 | 0 | 131 | 611 | 63 | 5277 |
| 2 | 256 | 19 | 0 | 122 | 639 | 54 | 4467 |
| 2 | 128 | 19 | 0 | 163 | 600 | 38 | 2913 |

Across the two one-minute windows, 512 raised completed agent prompt throughput by 17% over 256 and completed
125 agent requests to 256's 108. The first-token p95 stayed within 139 ms for both settings. At 512 the
48-token p95 was lower in both rounds. At 128 the agents completed 73 requests. For this checkpoint and four
fresh-prompt agents, 512 is the best measured throughput choice within the latency screen. The full voice and
restart exercises used 256. Recompute these rows with `python3 benchmarks/results/2026-12-02-mlx/table.py steps`.

## Reproduce the comparison

Recompute the table from the eight original [run logs](runs) with
`python3 benchmarks/results/2026-12-02-mlx/table.py`. To collect a new set, install the [portable
node](../../../deploy/portable/README.md), set `node`, `model` and `revision` as there, and start each arm using the
following command. Run the probes directly on the private engine socket. The gateway's public endpoints enforce
tenant identity and limits and serve a different purpose.

```sh
# stock
scheduler=vllm.v1.core.sched.scheduler.Scheduler
# make-room
# scheduler=flatshare_make_room_scheduler.Scheduler
HF_HUB_OFFLINE=1 build/engine/bin/python deploy/portable/serve.py "$node" "$model" \
  --scheduler-cls "$scheduler" --revision "$revision" --max-model-len 8192 --kv-cache-memory 1G \
  --disable-uvicorn-access-log
```

```sh
# Set round to 1, 2, 3, 4 in turn. Restart the engine before each arm.
p=python/flatshare_vllm/src/flatshare_vllm/make-room
for case_name in prefill kv; do
  for trial in 0 1 2 3; do
    seed=$((100 * round + trial))
    if [ "$case_name" = kv ]; then seed=$((seed + 50)); fi
    build/engine/bin/python "$p/probe.py" "unix:$node/engine.sock" "$case_name" --reply 48 --seed "$seed"
  done
done
build/engine/bin/python "$p/tail.py" "unix:$node/engine.sock" 45 4 fresh --reply 48
```

The original collection used `vllm serve` with the generated module on `PYTHONPATH` and the same config and flags.
After the first completed stock arm, the following engine startup found the previous Unix socket still on disk.
No trial ran on that failed start. The remaining arms had individual socket paths. The shipped launcher claims the
directory and reclaims a stale socket.

## Voice calls and recovery

A local LiveKit Server 1.13.10 room carried a synthesized 16 kHz microphone track to the production-mode worker.
Silero and the local turn detector handled the audio. MLX Audio 0.6.9 served Whisper large-v3-turbo and Kokoro
(`af_heart`), and the gateway sent the chat to Qwen on Metal with thinking disabled. The repeated caller line was
“Please move my reservation to Friday.” The [deployment guide](../../../deploy/portable/README.md) gives the exact
speech model revisions and service configuration.

- The three voice-alone turns returned their first audio in 1,997, 1,627 and 1,587 ms. With four concurrent coding
  requests the observed values were 1,799, 1,769 and 1,670 ms. The coding client completed all 220 requests, each
  with a target of 3,072 input and 48 output tokens. It generated 10,560 tokens in 132.37 seconds. Both workloads
  entered through the gateway. These six turns check the full audio path. The short, repeated utterance gives
  insufficient coverage for an audio SLO or model-quality claim. [Caller observations and coding output](runs)
- Stopping the engine closed admission and the gateway returned 503. Supervisor restarted the engine with the same
  credentials and socket path. Readiness and admission recovered. The first turn through a cold speech process took
  5,485 ms. The portable service now synthesizes a short line and transcribes it before reporting ready.
- In the first speech-restart drill, local readiness recovered before LiveKit's periodic capacity update. One room
  got no agent and timed out before it could send a measured turn. The worker now sends availability transitions to
  LiveKit as soon as the monitor observes them. Repeating the restart kept text readiness at 200 while voice was
  closed. The first room after speech readiness returned received audio on all three turns, in 1,848, 1,629 and
  1,600 ms. These cold and warmed observations are single restart drills. [Cold turn](runs/voice-cold.jsonl) ·
  [Warmed turns](runs/voice-warmed.jsonl)

In a separate hard-kill drill on the earlier launcher, readiness returned in 11.26 seconds while the previous
GPU engine core and its resource tracker were still alive 30 seconds later. That required manual cleanup.
With process-group ownership in `e094b0e`, the supervisor restarted the same node after three independent
SIGKILLs. Killing the frontend, outer launcher and group leader emptied their old four-process groups within
1.89, 0.83 and 0.86 seconds respectively. Gateway readiness and voice admission recovered in 11.00, 10.98 and
11.01 seconds. Times run from the signal to the observation. The drill inspected the old process group as
well as both readiness surfaces. A new room on the final engine, with the updated voice telemetry dependencies,
returned audio on its warmup and both measured turns. [Recovery observations](runs/engine-recovery.txt) ·
[Call after the three crashes](runs/voice-after-crashes.jsonl)

For the repeated utterance, the caller was `flatshare-voice bots --callers 1 --turns 3 --barge-in 0 --in-order` with the same padded
16 kHz line in each turn. The single recovery turn used `--turns 1`. To reproduce the coding load, give the local
client its gateway agent key through `OPENAI_API_KEY` and point the following at its loopback address.

```sh
build/engine/bin/vllm bench serve --backend openai --base-url http://127.0.0.1:18080 --model "$model" \
  --dataset-name random --random-input-len 3072 --random-output-len 48 --max-concurrency 4 \
  --num-prompts 220 --ignore-eos --seed 42
```

### A call with varied utterances and interruptions

The supervised stack then ran the repository's restaurant caller. MLX Kokoro rendered the 48-clip corpus. Each
condition used one new room, one warmup, ten measured turns in order and the same two seeded interruptions.
The loaded run began once at least two of four concurrent coding requests were running. The voice-only room ran
first. These are two functional load tests, with one observation per condition. The gateway's concurrent agent
benchmark completed all 440 requests of 3,072 input tokens and 48 output tokens in 270.42 seconds.
[Coding client output](runs/restaurant-agents.txt)

| Restaurant calls | Turns | Interruptions | Audio replies expected | Missing | First audio p50 (ms) | First audio p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| alone | 10 | 2 | 12 | 0 | 1542.8 | 3637.5 |
| loaded | 10 | 2 | 12 | 0 | 1736 | 3679.2 |

Two measured turns in each condition spent about three seconds in end-of-turn detection. Over reported stages after
warmup, median LLM first token was 54 ms alone and 71 ms loaded. Each measured reply had a pause longer than 500 ms
in the received audio. The worker recorded no audio-buffer underruns. In the loaded call one interruption took
585 ms to stop playout. The sample shows where caller-visible latency remains even with fast model admission.
[Worker stage timings](runs/restaurant-stages.jsonl)

Recompute the voice table with `python3 benchmarks/results/2026-12-02-mlx/table.py voice`. Render once with
`flatshare-voice render-callers --uds "$FLATSHARE_TTS_UDS" --model "$FLATSHARE_TTS_MODEL" CORPUS`, then run
`flatshare-voice bots --corpus CORPUS --callers 1 --turns 10 --warmup-turns 1 --barge-in 0.25 --in-order --seed 26
--out RUN` for each condition. For the loaded room use the coding command above with `--num-prompts 440`.

These calls used the microphone profile's 3.0 s maximum endpointing delay. The
[follow-up on first audible speech](../2026-12-02-voice-endpointing/README.md) matches the caller's
two slowest replies to the worker's stage timings and repeats the load with a shorter deadline.

### Arrivals at the one-call limit

An eight-minute Poisson arrival window exercised the single call slot while four coding requests stayed in flight.
Each admitted room had one warmup and three measured turns with random restaurant utterances and interruptions.
LiveKit had eight seconds to dispatch a worker. The arrivals client recorded occupancy at the start and end of
each refused attempt. Repository tests also ran on the machine during the early part of the window.

| Attempts | Calls completed | Refused at capacity | Other outcomes | Measured turns | Audio replies expected | Missing | First audio p95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 6 | 5 | 0 | 18 | 24 | 0 | 3422.7 |

Every refusal reported the occupied slot. Later rooms were admitted and completed after earlier rooms left.
Over the 24 expected replies, including follow-ups to interruptions, first audio took 1,648 ms at p50. The caller
reported one measured reply with a pause above 500 ms. This is one arrival trace at one capacity setting. The coding client completed all 1,100 requests in 665.19 seconds.
[Coding throughput](runs/arrivals-agents.txt) · [Attempts](runs/arrivals-attempts.jsonl) · [Caller observations](runs/arrivals-turns.jsonl)

Use the coding command above with `--num-prompts 1100`. Once the engine reports at least two requests running,
start the arrival window. The client lets admitted calls finish past the window. Recompute the table with
`python3 benchmarks/results/2026-12-02-mlx/table.py arrivals`.

```sh
flatshare-voice arrivals --corpus CORPUS --duration 480 --calls-per-hour 90 --turns 3 \
  --warmup-turns 1 --barge-in 0.25 --seed 26 --dispatch-timeout 8 \
  --worker-status "$FLATSHARE_VOICE_STATUS" --out RUN
```

## Wheel compatibility

The compiler read the scheduler source, asynchronous scheduler source and distribution metadata from the released
0.33.0 macOS, Linux CUDA, ROCm 7.2, ROCm 10.0 and XPU wheels. All five produced the same module SHA-256,
`9a71ba91abaef67050cfa551fb1537e740698c1d8daa40d3ee2f71bf9f07c886`. The Linux CUDA wheel came from the vLLM 0.33.0 PyPI release. The ROCm and XPU wheels came from
the upstream release indexes at commit `4ba787ec9959e566d3b587a796dff07673324da5`. To check an installed wheel,
run its Python on `python/flatshare_vllm/src/flatshare_vllm/build.py make-room OUT` and hash
`OUT/flatshare_make_room_scheduler.py`. Cross-platform install resolution against the four Linux x86-64 locks in `0045467` selected 199 packages
for CUDA, 220 for ROCm 7.2, 253 for ROCm 10 and 192 for XPU. Only the Apple hardware executed these new experiments. NVIDIA's
[RTX and A100 records](../../../docs/HARDWARE.md) retain their original checkpoints, profiles and dates.
