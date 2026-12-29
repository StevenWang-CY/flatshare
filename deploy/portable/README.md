# Flatshare on one machine

The engine, the gateway and a voice agent on one computer with a GPU. The engine runs KV preemption, held prefill and
the agents' queue on whatever device its vLLM supports. The [reference deployment](../README.md) adds the CPU tier and
what is tuned to one card.

| Machine | Engine | Measured |
|---|---|---|
| Apple silicon, macOS 15 or later | vLLM 0.33 with vLLM-Metal | On an M5 Max: [the scheduler and calls](../../benchmarks/results/2026-12-02-mlx/README.md), [the queue](../../benchmarks/results/2026-12-26-queue/README.md) and [the caller's pauses](../../benchmarks/results/2026-12-02-voice-endpointing/README.md) |
| NVIDIA | vLLM 0.32 or 0.33 | On an RTX 5060 Ti and an A100, with [their own settings](../../docs/HARDWARE.md) |
| AMD or Intel | vLLM 0.33 | [The build](../../benchmarks/results/2026-12-02-mlx/README.md#wheel-compatibility) against their wheels |

For a talk on Apple silicon, [`./talk REPO --local`](../../python/flatshare_talk/README.md#local-inference) starts
the gateway and engine for you. Follow the steps below to run a separate service. If you already have a node in
`~/.flatshare-node`, set `FLATSHARE_NODE` to that path and skip initialization. Its keys and limits stay in place.

The plain installer caps replies at 2,048 tokens for interactive clients. To match the node that a talk creates,
add `--interactive-reply-tokens 32000` to the initialization command. This leaves the other classes unchanged.

The small example below is for a service on its own. To share a running service with a talk, use the current
gateway, the local `engine.sock` and a tool-calling model with the Messages API and at least 100,000 tokens of
context. Pass `--additional-config.make_room.hint_hold_ms 1000` to `serve.py`. The scheduler writes its effective
settings to `$node/scheduler/effective.json`. Leave that file in place so the talk can check them.
The configured upstream must name the real path to `$node/engine.sock`. A path through a movable symlink
could take a later connection to a different engine. The first pairing binds the gateway's local routes to
that socket file and its peer process. If you replace the engine, restart the gateway to pair a new talk.
Ordinary requests continue to use the service's usual connection pool.

## 1. Install

From the checkout. `node` is a new directory for this machine's keys and sockets. Keep its path short, since the path of
a socket may have about 100 characters.

```sh
node="${FLATSHARE_NODE:-$HOME/.flatshare/node}"
python3 deploy/portable/init.py "$node"
cargo build --release --locked -p flatshare-gateway
uv venv --python 3.12 build/engine
```

**On Apple silicon:**

```sh
uv pip sync --python build/engine/bin/python deploy/portable/requirements/metal.txt
model=mlx-community/Qwen3-1.7B-4bit
revision=3b1b1768f8f8cf8351c712464f906e86c2b8269e
build/engine/bin/hf download "$model" --revision "$revision"
```

**On Linux x86-64**, with glibc 2.39 or later and the
[driver that vLLM needs](https://docs.vllm.ai/en/v0.33.0/getting_started/installation/gpu/):

```sh
runtime=cuda  # or rocm100, which brings its ROCm, rocm72 for the system's, or xpu
uv pip sync --python build/engine/bin/python --index-strategy unsafe-best-match \
  "deploy/portable/requirements/$runtime.txt"
```

Set `model` to a chat model that fits beside its KV cache, such as `Qwen/Qwen3-4B-Instruct-2507`, and `revision` to its
commit, and download it as above.

## 2. Start

The engine and the gateway, each in a terminal where `node`, `model` and `revision` are set:

```sh
HF_HUB_OFFLINE=1 build/engine/bin/python deploy/portable/serve.py "$node" "$model" \
  --revision "$revision" --max-model-len 8192 --kv-cache-memory 1G \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

```sh
target/release/flatshare-gateway --config "$node/gateway.toml"
```

`serve.py` builds the scheduler for the installed vLLM and starts it with [`engine.yaml`](engine.yaml). What follows the
model are vLLM's own flags. `--additional-config.make_room.budget_cap_tokens 64` changes that one rule and keeps the
others. `--backend cuda` before `"$node"`, or `mlx`, `rocm` or `xpu`, tries the GPU before the model is loaded. An
engine on vLLM 0.36 also needs `--block-size 16`, except on an Intel GPU
([why](../../python/flatshare_vllm/README.md#build-it)).

The first start takes a few minutes. Then ask as an agent would:

```sh
curl --fail http://127.0.0.1:18080/ready
curl --fail http://127.0.0.1:18080/v1/chat/completions \
  -H "Authorization: Bearer $(cat "$node/agents-key")" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name a weekday."}],"max_tokens":32,"stream":true}'
```

| Who asks | How | Class |
|---|---|---|
| An agent | With `agents-key` | Background |
| An agent with a person waiting | With `interactive-key` and `X-Flatshare-Class: interactive` | Interactive |
| The voice agent | On the socket `gateway.sock`, without a key | Realtime |

With `interactive-key` an agent may choose its class anew for each request. The same `prompt_cache_key` keeps them one
session.

## 3. Add the voice agent

Its three processes read these variables, on Apple silicon:

```sh
export FLATSHARE_STT_MODEL="$node/models/whisper-large-v3-turbo-asr-fp16"
export FLATSHARE_TTS_MODEL="$node/models/Kokoro-82M-bf16"
export FLATSHARE_STT_UDS="$node/speech.sock" FLATSHARE_TTS_UDS="$node/speech.sock"
export FLATSHARE_LLM_UDS="$node/gateway.sock" FLATSHARE_LLM_MODEL="$model"
export FLATSHARE_VOICE_STATUS="$node/voice-status.json" FLATSHARE_VOICE_DRAIN="$node/drain"
export FLATSHARE_VOICE_MODE=serve FLATSHARE_SERVING_PROFILE="$PWD/deploy/portable/voice.json"
set -a; . "$node/livekit.env"; set +a
```

Install the speech models once:

```sh
uv venv --python 3.12 build/audio
uv pip sync --python build/audio/bin/python deploy/portable/requirements/audio.txt
build/audio/bin/hf download mlx-community/whisper-large-v3-turbo-asr-fp16 \
  --revision 624c19c9af5603fa73b83bce14d4aeea96156d18 --local-dir "$FLATSHARE_STT_MODEL"
build/audio/bin/hf download mlx-community/Kokoro-82M-bf16 \
  --revision a71e4d38b236d968966a2002c4c895dbd12b1c3c --local-dir "$FLATSHARE_TTS_MODEL" \
  --include '*.json' --include '*.safetensors'
```

Start the speech models, [LiveKit Server](https://github.com/livekit/livekit/releases/tag/v1.13.10) 1.13.10 and the
worker, each in its own terminal:

```sh
HF_HUB_OFFLINE=1 build/audio/bin/uvicorn --app-dir deploy/portable speech:app \
  --uds "$node/speech.sock" --no-access-log
```

```sh
livekit-server --config deploy/cyan/livekit.yaml
```

```sh
uv run --project python/flatshare_voice --locked flatshare-voice-worker start
```

The worker takes one call at a time, from when the gateway and the speech models answer. Call it from any LiveKit
client, or with the [scripted callers](../../python/flatshare_voice/README.md#measurement-callers). To use a LiveKit
server of your own, set its `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`.

**On Linux**, serve speech from any two servers with OpenAI's transcription and speech routes, and point the four
variables to them. Each listens on a Unix socket and answers `GET /health`, and the speech is mono 16-bit PCM at 24 kHz.
The reference deployment [runs](../phastform/bootstrap.sh) Whisper in vLLM and Kokoro-FastAPI.

## 4. Keep it running

[Supervisor](https://supervisord.org) starts the processes in order and restarts one that ends:

```sh
uv venv --python 3.12 build/supervision
uv pip install --python build/supervision/bin/python supervisor==4.3.0
export FLATSHARE_ROOT="$PWD" FLATSHARE_NODE="$node" HF_HUB_OFFLINE=1
export FLATSHARE_ENGINE_PYTHON="$PWD/build/engine/bin/python"
export FLATSHARE_ENGINE_ARGS="$model --revision $revision --max-model-len 8192 \
  --kv-cache-memory 1G --default-chat-template-kwargs '{\"enable_thinking\":false}'"
mkdir -p "$node/services"
```

To include the voice agent, with the variables of step 3:

```sh
uv sync --project python/flatshare_voice --locked
export FLATSHARE_AUDIO_PYTHON="$PWD/build/audio/bin/python"
export FLATSHARE_LIVEKIT="$(command -v livekit-server)"
cp deploy/portable/voice.conf "$node/services/"
```

Then:

```sh
build/supervision/bin/supervisord -c "$PWD/deploy/portable/supervisord.conf"
```

`build/supervision/bin/supervisorctl -c deploy/portable/supervisord.conf status` lists the processes, and `$node` has
their logs. `/ready` and `voice-status.json` say when the models have warmed up.

**To upgrade:**

1. Stop new calls with `touch "$node/drain"`, and wait until `active_calls` in `voice-status.json` is 0. The agents go
   on.
2. Stop the supervisor and start the new checkout's. Keep `$node`, which has the keys and the cache's salt.
3. Once `/ready` answers, take calls again with `rm "$node/drain"`.

## Compare two settings

[HARDWARE.md](../../docs/HARDWARE.md) says which settings depend on the machine. To see what one changes, start the
engine with each value in turn and run the [probes](../../python/flatshare_vllm/README.md#probe-an-engine):

```sh
flatshare-vllm-probe "unix:$node/engine.sock" kv --reply 48 --seed 1
flatshare-vllm-probe "unix:$node/engine.sock" prefill --reply 48 --seed 1
flatshare-vllm-tail "unix:$node/engine.sock" 240 pool fresh --reply 48
```

The first two time one turn against a full KV cache and against long prompts, and the third runs two callers beside busy
agents for four minutes. `--scheduler-cls vllm.v1.core.sched.scheduler.Scheduler` starts vLLM's own scheduler to compare
with. Repeat each pair in the other order, with a new seed.

On the M5 Max, steps of 512 tokens served 17% more of the agents' prompts than the 256 of `engine.yaml`. The calls'
first token came within 139 ms at the 95th percentile with both
([record](../../benchmarks/results/2026-12-02-mlx/README.md#choosing-a-step-cap)).

## The locks

`requirements/` names every version, for CPython 3.12. This writes a Linux lock anew:

```sh
uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_39 \
  --emit-index-url --index-strategy unsafe-best-match --no-annotate --no-header \
  "deploy/portable/requirements/$runtime.in" -o "deploy/portable/requirements/$runtime.txt"
```

vLLM 0.33 holds setuptools below two security fixes ([macOS](https://github.com/advisories/GHSA-h35f-9h28-mq5c),
[Windows](https://github.com/advisories/GHSA-xmj3-9gf7-h52w)), and its ROCm build holds FlashAttention below
[one](https://github.com/advisories/GHSA-7g5w-pq96-8c5w). They concern building packages and FlashAttention's own
checkpoints, so build packages elsewhere and serve safetensors that you trust.
