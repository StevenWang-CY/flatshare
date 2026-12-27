# flatshare-voice

The voice agent that Flatshare serves, on LiveKit Agents 1.8.8, and the scripted callers that measure it by the sound
they hear. [ARCHITECTURE.md](../../docs/ARCHITECTURE.md#the-voice-worker) says where the worker stands in the system.

| Module | What it holds |
|---|---|
| `worker`, `settings` | The agent, from the start of a call to its end, and what configures it |
| `admission`, `nodes` | The calls it takes, and the GPU node each call runs on |
| `hints`, `events`, `playout` | What it tells the engine and the gateway about a call, and what it logs of each turn |
| `plugins`, `protocol` | LiveKit's OpenAI clients over a Unix socket, and the headers they send |
| `bots`, `arrivals` | The callers that measure the agent, all at once or arriving at random |
| `callers`, `audio` | The callers' script, and the timing of their sound |

## The voice agent

```sh
flatshare-voice-worker start
```

A turn goes from Silero's voice activity detection through Whisper and the language model to Kokoro, sentence by
sentence. When the caller stops speaking, the worker announces the turn to the engine with a request for one token, and
the engine holds the agents' prefill back until the transcript arrives.

The environment configures it. A missing socket or a wrong value stops it at the start, with the setting's name.

| Variable | Meaning |
|---|---|
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | The LiveKit server |
| `FLATSHARE_LLM_UDS`, `FLATSHARE_STT_UDS`, `FLATSHARE_TTS_UDS` | The sockets of the gateway and the speech servers |
| `FLATSHARE_LLM_MODEL`, `FLATSHARE_STT_MODEL`, `FLATSHARE_TTS_MODEL`, `FLATSHARE_TTS_VOICE` | What they serve. Synthesis returns mono 24 kHz PCM |
| `FLATSHARE_VOICE_MODE` | `serve` takes calls by capacity, `bench` (the default) takes every call |
| `FLATSHARE_SERVING_PROFILE` | In serve mode, the profile whose `voice` table sets the calls and their audio |
| `FLATSHARE_AUDIO` | `microphone` (serve mode's default) or `synthetic` (bench mode's) |
| `FLATSHARE_TURN_HINTS` | Whether it announces turns. Serve mode takes the profile's value |
| `FLATSHARE_NODE_BINDING` | `on` asks the gateway for a node for each call, `off` keeps the sockets above |
| `FLATSHARE_VOICE_STATUS`, `FLATSHARE_VOICE_DRAIN` | The file it writes its state to every second, and the file that stops it taking calls while it exists |
| `FLATSHARE_TURN_DETECTION`, `FLATSHARE_ENDPOINTING_MIN_DELAY`, `FLATSHARE_VAD_MIN_SILENCE` | How a turn ends: LiveKit's `model` or a fixed pause (`vad`), and the pauses |
| `FLATSHARE_PREEMPTIVE_GENERATION`, `FLATSHARE_EVENTS`, `FLATSHARE_LLM_TIMEOUT`, `FLATSHARE_IDLE_PROCESSES` | LiveKit's early requests (`true`), the events (`on`), 30 s for a request, 2 processes kept ready |

### Bench and serve modes

In **serve mode** the worker takes `voice.max_calls` calls and refuses the next one. It takes none while the gateway's
`/ready` fails, while the drain file exists, or, with `voice.check_speech_health`, while a speech server is unwell. It
tells LiveKit about a free line as soon as a call ends. `deploy/bin/serving-check SERVING_JSON --voice FILE` compares
the status file with the profile.

**Microphone audio** waits for the end of a turn with LiveKit's local model, at least 0.5 s and at most
`voice.endpointing_max_delay_s` (3 s, and 2.25 s in the portable profile). It counts speech from 0.1 s and an
interruption from 0.6 s, so a click interrupts nothing, and resumes a reply when no words follow the interruption within
2 s. **Synthetic audio** is what the evaluation runs: LiveKit's defaults with a fixed pause, which gives every
configuration the same end of a turn.

### Nodes

With several GPU nodes, a call's speech and language model run on one of them. The worker asks the gateway for a node
before it takes the call, and gives the place back when the call ends. When the node fails, it ends the reply under way,
answers nothing until the caller speaks again, and then asks for a node again. The conversation is in the worker, so the
new node only computes the context once more. The worker reports a failed node and never chooses one.
[The gateway's page](../../crates/flatshare-gateway/README.md#nodes) has the requests.

## Lifecycle events and turn lines

In serve mode the worker posts one event to the gateway, `session_closed`. In bench mode it posts the whole course of
the call, which the evaluation's lifecycle policy follows ([the events](../../docs/PROTOCOL.md#lifecycle-events)). An
event that cannot be delivered within a second is dropped, since a late one would mislead.

Each reply logs a JSON line from the logger `flatshare_voice.turns` with its stages in ms:

| Field | From | To |
|---|---|---|
| `transcript_ms` | the end of speech | the transcript |
| `end_of_turn_ms` | the end of speech | the decision that the caller has finished |
| `llm_ttft_ms` | the request | the first token |
| `llm_first_sentence_ms` | the request | the first complete sentence |
| `turn_to_first_sentence_ms` | that decision | that sentence |
| `tts_first_audio_ms` | that sentence | its first sound |
| `e2e_ms` | the end of speech | the first sound the worker sends |

`audio_ms` and `played_ms` say how much was spoken and heard, and `stalls_ms` lists the gaps in the playback.

## Measurement callers

```sh
flatshare-voice render-callers ~/flatshare/data/callers \
  --tts-url http://localhost/v1 --uds "$XDG_RUNTIME_DIR/flatshare/phastform-tts.sock"
flatshare-voice bots --corpus ~/flatshare/data/callers --callers 2 --turns 25 --barge-in 0.25 \
  --out runs/bots
```

`render-callers` speaks 40 lines and 8 interruptions of a restaurant's telephone in six voices, none of them the
agent's. `bots` plays them, one caller to a room. Voice-to-voice latency runs from the end of the caller's line to the
agent's first sound in the caller's recording. On a quarter of the turns the caller interrupts, and the reply to that is
measured too. All times are from one clock.

A turn fails when no reply comes in 30 s. It counts as 30 s, so a missing reply raises the percentiles. `turns.jsonl`
has every turn and `summary.json` the percentiles, with a check that the caller itself kept up. `--save-audio` also
writes each call as a stereo WAV.

## Arriving calls

```sh
flatshare-voice arrivals --corpus ~/flatshare/data/callers --calls-per-hour 20 --turns 10 \
  --duration 3600 --out runs/calls
```

The callers of [a soak](../flatshare_bench/README.md#hours-of-service): calls arrive at random times that the seed fixes.
Every attempt has a line in `attempts.jsonl` with its outcome: `accepted`, `refused` with a reason (`capacity`,
`placement`, `engine`, `draining`, `no_agent`, `no_status`, `worker_down`), `failed`, `skipped` or `abandoned`. SIGINT
ends a run after the turns in progress.

## Tests

```sh
uv run --extra test pytest -m "not integration"
```

The integration test (`-m integration`) runs a LiveKit server, the worker and a caller in a network namespace without a
way out, and needs Linux with unprivileged user namespaces and `LIVEKIT_SERVER_BIN`. It checks that an interruption
closes the engine's stream, that the events arrive in order, and that nothing listens outside loopback. Its audio is from
LibriSpeech's dev-clean set (CC BY 4.0).
