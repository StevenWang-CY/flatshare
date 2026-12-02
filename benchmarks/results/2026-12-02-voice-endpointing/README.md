# Time to first audible speech on the M5 Max

With four coding requests in flight, the earlier restaurant call had a first-audio p95 of
3,679.2 ms. Two replies reached the microphone profile's three-second deadline for deciding that
the caller had finished. Their final transcripts were already available. This study changes the
deadline and measures the cost of that choice on the same machine. All new rooms ran Flatshare
`357cef6` with the worker option introduced here. The 3.0 s arm loaded that revision's original
serving profile. The other arms changed only its maximum delay.

The portable profile now uses 2.25 s. Across four pairs, with one room per setting in each pair,
caller p95 fell from 3,062.0 to 2,898.9 ms. Three of the 48 baseline replies exceeded three seconds. All 48 replies at
2.25 s arrived within 2,942.3 ms. During the calls, coding throughput was 85.70 and 85.39 output
tokens/s respectively. The pause tests below report where each setting spoke too soon.

## Where the 3.68 seconds went

The original caller recorded twelve measured replies, including two replies to interruptions.
The worker recorded each assistant message in order, including the warmup and the interrupted
messages. Matching the two streams gives the following breakdown of the eleventh and twelfth
ordered caller latencies. The inclusive p95 weights them by 0.55 and 0.45. The same caller
without coding traffic had a p95 of 3,637.5 ms in the original study.
[Caller observations](../2026-12-02-mlx/runs/restaurant-loaded.jsonl) ·
[Worker observations](../2026-12-02-mlx/runs/restaurant-stages.jsonl)

| Reply | Caller (ms) | Transcript | Wait after transcript | Other after decision | TTS first frame | Caller minus worker | LLM first token¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| turn-04 | 3665.0 | 773.8 | 2226.5 | 2.1 | 109.2 | 553.4 | 74.0 |
| turn-00 | 3696.6 | 777.7 | 2224.4 | 2.6 | 108.2 | 583.7 | 49.0 |
| p95 interpolation | 3679.2 | 775.6 | 2225.6 | 2.3 | 108.8 | 567.0 | 62.8 |

The five columns from “Transcript” through “Caller minus worker” partition the caller's time.
The transcript interval starts at the worker's estimate of the end of speech and includes VAD segmentation, recognition and delivery.
The same estimate starts the turn deadline, so the 3.0 s includes the time spent obtaining the transcript.
“Other after decision” is the worker's time to its first output frame after subtracting the
decision and synthesis intervals. The final difference includes the two speech-end estimates,
audio transport, buffering and the caller's audible-onset threshold. These records cannot
apportion that difference among them.

¹ The model starts generating from the final transcript while the turn detector can still be
waiting. Its time to the first token includes the gateway, engine queue and model computation.
Synthesis starts after the turn is confirmed. On both replies the first sentence reached the
synthesizer about 2.23 s after the model request. Adding either model timing to the five stages
would count overlapping work twice.
[Worker timing definitions](../../../python/flatshare_voice/src/flatshare_voice/events.py)

## Paired load tests

The host was an Apple M5 Max with 40 GPU cores and 48 GiB of unified memory, plugged into AC power
on macOS 26.6 (25G72). Every run used the same Qwen3-1.7B 4-bit checkpoint, vLLM 0.33.0,
vLLM-Metal 0.33.0 and MLX 0.32.4. The engine reported GPU 0. It used one GiB of KV cache,
8,192 tokens of context and the portable scheduler's 256-token step budget. MLX Audio 0.6.9
with MLX 0.32.5 served the same Whisper large-v3-turbo and Kokoro checkpoints.
[Model revisions and deployment](../../../deploy/portable/README.md)

Each run started a fresh engine, gateway, speech service, LiveKit server and voice worker.
The speech service synthesized and transcribed its warmup before it accepted calls. One room
played one warmup and ten measured turns from the previously rendered restaurant corpus,
with the same two seeded interruptions. Each arm used the microphone profile, local v1-mini
turn detector, Silero settings, echo handling and preemptive generation. The pilot shortened the
maximum silence for an unlikely turn ending from 3.0 s to 1.5 s.
The next four pairs tested 2.25 s after the 1.5 s setting produced an extra early reply in
the internal-pause test. Every setting had a 0.5 s minimum. Resumed speech cancels a pending
end-of-turn decision.
[LiveKit turn handling](https://docs.livekit.io/reference/agents/turn-handling-options/) ·
[Deadline in LiveKit Agents 1.8.8](https://github.com/livekit/agents/blob/livekit-agents@1.8.8/livekit-agents/livekit/agents/voice/audio_recognition.py#L1644-L1750)

The coding client sent 440 requests through the gateway, with four outstanding at a time,
3,072 input tokens and 48 output tokens per request. The room started after the engine
reported at least two requests running. The voice and coding seeds were 26 and 42. They fix the
input workload and the interruption schedule. The model's replies and the durations of the
rooms can vary. In each comparison, half the pairs ran the shorter deadline first. Each
comparison uses the baseline rooms from its own rounds.

| Run | Replies | Missing | Caller p50 (ms) | Caller p95 (ms) | Coding requests | Requests/s | Output tokens/s | Output tokens/s during room |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [R1, 3.0 s](runs/r1-base.jsonl) | 12 | 0 | 1621.6 | 3662.2 | 440 | 1.824 | 87.57 | 82.63 |
| [R1, 1.5 s](runs/r1-short.jsonl) | 12 | 0 | 1681.9 | 2057.9 | 440 | 1.801 | 86.43 | 88.45 |
| [R2, 1.5 s](runs/r2-short.jsonl) | 12 | 0 | 1597.2 | 1856.1 | 440 | 1.864 | 89.49 | 87.25 |
| [R2, 3.0 s](runs/r2-base.jsonl) | 12 | 0 | 1661.0 | 2719.1 | 440 | 1.798 | 86.32 | 82.75 |
| [R3, 2.25 s](runs/r3-balanced.jsonl) | 12 | 0 | 1637.5 | 2875.5 | 440 | 1.839 | 88.27 | 85.48 |
| [R3, 3.0 s](runs/r3-base.jsonl) | 12 | 0 | 1636.5 | 2705.6 | 440 | 1.872 | 89.86 | 88.88 |
| [R4, 3.0 s](runs/r4-base.jsonl) | 12 | 0 | 1660.4 | 2687.2 | 440 | 1.828 | 87.72 | 85.47 |
| [R4, 2.25 s](runs/r4-balanced.jsonl) | 12 | 0 | 1708.1 | 2907.2 | 440 | 1.855 | 89.06 | 87.17 |
| [R5, 2.25 s](runs/r5-balanced.jsonl) | 12 | 0 | 1672.7 | 2425.8 | 440 | 1.831 | 87.88 | 85.55 |
| [R5, 3.0 s](runs/r5-base.jsonl) | 12 | 0 | 1601.5 | 1849.6 | 440 | 1.863 | 89.42 | 87.52 |
| [R6, 3.0 s](runs/r6-base.jsonl) | 12 | 0 | 1648.5 | 2725.1 | 440 | 1.766 | 84.77 | 81.43 |
| [R6, 2.25 s](runs/r6-balanced.jsonl) | 12 | 0 | 1655.3 | 2345.6 | 440 | 1.797 | 86.26 | 83.37 |
| Rounds 1-2, 3.0 s | 24 | 0 | 1631.6 | 3668.0 | 880 | 1.811 | 86.94 | 82.69 |
| Rounds 1-2, 1.5 s | 24 | 0 | 1642.5 | 1969.1 | 880 | 1.832 | 87.93 | 87.88 |
| Rounds 3-6, 3.0 s | 48 | 0 | 1637.3 | 3062.0 | 1760 | 1.831 | 87.90 | 85.70 |
| Rounds 3-6, 2.25 s | 48 | 0 | 1659.0 | 2898.9 | 1760 | 1.830 | 87.86 | 85.39 |

The coding client had four requests in flight for 99.98% to 99.99% of each timed room, measured from request start and completion.

The pooled latency rows give equal weight to each expected reply. A missing reply counts at the
30 s caller timeout. Pooled coding rates divide completed work by total elapsed time. The
last column credits the output tokens of coding requests that **finished during the room**,
from the caller's start through disconnect, including warmup. This separates sustained
throughput under voice load from the whole benchmark, which continues after the call exits.
All 96 expected replies in rounds 3–6 arrived, with no early onsets during the timed requests.
The caller p50 rose by 21.7 ms. Three of four individual rooms had a higher p95 at 2.25 s.
Each room contributes just twelve replies. Pooling them estimates the tail across replies to
these repeated utterances. The per-room rows show how much the tail varied from call to call.

The worker records below cover the same four pairs, including warmup. Each row uses replies
with all four stage timings. LiveKit can omit speech-end timings when it lacks a reliable
speech boundary. These percentiles describe individual stages of the worker population.
The original caller p95 above uses matching replies for its additive breakdown.

| Maximum | Complete worker timings | Transcript p50 (ms) | Post-transcript wait p95 (ms) | First token p50 (ms) | First synthesis frame p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3.0 s | 48/52 | 746.2 | 2251.4 | 76.7 | 84.7 |
| 2.25 s | 48/52 | 742.9 | 1510.5 | 72.7 | 90.5 |

## Pauses inside requests

The pause challenge uses three utterances outside the ten timed turns. For each, the caller
replays the original waveform with one internal quiet interval extended to 0.9, 1.3 or 2.0 s.
The program selects the longest quiet interval in the middle 60% of the voiced span using
10 ms frames and preserves the audio on either side. The tenth input is the unedited
two-sentence allergy question that exposed early replies in the earlier VAD sweep.
Each room used a fresh stack, one warmup, four coding requests in flight and no scripted
interruptions. An early reply is an audible onset at the caller before the
last voiced frame of its request. The caller locates that frame within 20 dB of the clip's
loudest 10 ms frame. [Earlier pause experiment](../2026-10-28-endpointing/README.md)

A separate room tests the two questions that made up the original p95. Each recorded caller
continues with a second question in the same voice, after either 1.3 or 2.0 s of silence.
The reservation request continues with a request for a window table. The parking question
continues with a question about the patio. This tests what happens when the caller resumes
in the very cases where a shorter deadline could change the answer time. These four-turn
rooms ran with 220 coding requests and the same concurrency. Both pause challenges ran a
second time at 2.25 s and 3.0 s, with their order reversed. The counts include both rooms
for those settings and the pilot room for 1.5 s.

| Input pause | Early at 3.0 s | Early at 1.5 s | Early at 2.25 s | Missing at 3.0 / 1.5 / 2.25 s |
| --- | ---: | ---: | ---: | ---: |
| Internal, 0.9 s | 0/6 | 0/3 | 0/6 | 0 / 0 / 0 |
| Internal, 1.3 s | 5/6 | 3/3 | 6/6 | 0 / 0 / 0 |
| Internal, 2.0 s | 6/6 | 3/3 | 6/6 | 0 / 0 / 0 |
| Original allergy question | 0/2 | 0/1 | 0/2 | 0 / 0 / 0 |
| Second question, 1.3 s | 3/4 | 2/2 | 2/4 | 0 / 0 / 0 |
| Second question, 2.0 s | 1/4 | 2/2 | 1/4 | 0 / 0 / 0 |

At both 3.0 s and 2.25 s the caller heard early speech in 15 of 28 deliberately paused requests.
At 2.25 s that included one more internal pause and one fewer continuation. In the 1.5 s pilot
all four continuations were interrupted. The 2.25 s choice limits long waits on completed turns
while leaving room for a caller to resume during a two-second gap. Human turn-taking, room
noise and languages beyond this English corpus still need separate measurements.

In the 1.5 s continuation room, the worker committed the two interrupted replies during the
2.0 s gaps at 1,501.4 and 1,500.2 ms. In the first 3.0 s continuation room, the
interrupted replies committed at 729.5 and 739.6 ms. The detector had already accepted
those endings well before its deadline. The same early decisions appear during internal
pauses, which explains why a longer maximum can still leave callers talking over the agent.
[1.5 s continuation room](runs/continued-short.jsonl) · [3.0 s continuation room](runs/continued-base.jsonl)

## Reproduce

From the repository root, run the following commands to rebuild the tables from the records.

```sh
record=benchmarks/results/2026-12-02-voice-endpointing
python3 "$record/report.py" tail
python3 "$record/report.py" pairs
python3 "$record/report.py" stages
python3 "$record/report.py" pauses
```

To collect another pair, start the [portable node](../../../deploy/portable/README.md) with
the same model revisions and engine settings. Set `voice.endpointing_max_delay_s` in
the worker's serving profile for each arm and restart the stack. Render the restaurant corpus
once and reuse its WAVs for every run.

```sh
flatshare-voice render-callers --uds "$FLATSHARE_TTS_UDS" --model "$FLATSHARE_TTS_MODEL" "$CORPUS"
```

For the pause challenge, run `pauses.py SOURCE DEST` with the
voice environment's Python and use the destination as the caller corpus.
Add `--continuations` to build the four two-question inputs. From inside each corpus directory,
`shasum -a 256 *.wav | shasum -a 256` fingerprints the rendered input, including the interruption clips.

| Corpus | WAVs | SHA-256 of the sorted WAV checksums |
| --- | ---: | --- |
| Restaurant | 48 | `5e56e4b008eb769648a5a3253d8f051947ada2c3aa6ed5b1be16f636dffe705d` |
| Internal pauses | 11 | `0742412310dc8408ae55e88a4143b7ccfb251a1f189c44d7fda1449a1da670d6` |
| Two questions | 5 | `3bbfd3ec47e21fb2be8f8e9499293a37e817b81b18939eccdfa4fe75fa5be0b9` |

Run the coding command through the gateway with `OPENAI_API_KEY` set to the coding tenant key.
Set `RUN` to a new output directory and `GATEWAY` to the gateway's loopback URL.

```sh
mkdir -p "$RUN"
vllm bench serve --backend openai --base-url "$GATEWAY" --model "$FLATSHARE_LLM_MODEL" \
  --dataset-name random --random-input-len 3072 --random-output-len 48 --max-concurrency 4 \
  --num-prompts 440 --ignore-eos --seed 42 --disable-tqdm --ready-check-timeout-sec 8 \
  --save-result --save-detailed --result-dir "$RUN" --result-filename coding.json
```

In a second terminal on the same host, wait for `vllm:num_requests_running` to reach two.
The coding client records request start and duration on the performance counter. Bracket
the caller with two pairs of performance-counter and wall-clock readings to place its
room interval on that clock. Export the corpus and output paths as `CORPUS` and `RUN` in this terminal as well.

```python
import json
import os
from pathlib import Path
import subprocess
import time

run = Path(os.environ["RUN"])
command = ["flatshare-voice", "bots", "--corpus", os.environ["CORPUS"]]
command += ["--callers", "1", "--turns", "10", "--warmup-turns", "1"]
command += ["--barge-in", "0.25", "--in-order", "--seed", "26", "--out", str(run / "call")]
clocks = [[time.perf_counter(), time.time()]]
subprocess.run(command, check=True)
clocks.append([time.perf_counter(), time.time()])
(run / "clocks.json").write_text(json.dumps(clocks))
```

Use `--barge-in 0` for both pause challenges. For the two-question inputs, set `--turns 4`
and use `--num-prompts 220` on the coding client. Wait for the coding client to finish and save
the voice worker's JSON log and status file before restarting the supervisor. Export the
observations with the command below. The setup row records tool settings. A null endpointing
override inherits the microphone profile's deadline. The coding row contains the run duration, the room
duration and one array per completed coding request. Its fields are start and completion in
milliseconds relative to room start, input tokens and output tokens. The remaining rows hold
caller observations and worker stage times.

```sh
python3 "$record/collect.py" "$RUN/call" "$RUN/worker.log" "$RUN/coding.json" "$RUN/clocks.json" \
  "$RUN/voice-status.json" > "$RUN.jsonl"
```
