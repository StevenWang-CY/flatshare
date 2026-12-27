# Serve voice and coding clients on one GPU

Coding clients send requests directly to the gateway. A caller speaks through LiveKit to a worker that
transcribes the audio, requests a reply from the same gateway, and synthesizes speech. Both clients share one
vLLM engine. The gateway sets their priorities. The engine decides which requests get KV blocks and which
tokens run in the next batch.

```mermaid
---
config:
  flowchart:
    nodeSpacing: 24
    rankSpacing: 32
    padding: 10
---
flowchart TD
    L[LiveKit caller] <--> W[Voice worker]
    W <--> S[Speech models]
    W -->|realtime| G[Gateway]
    A[Coding client] -->|background| G
    G --> V[vLLM scheduler]
    V -->|token batch| R[Model runner]
    classDef default fill:#f6f8fa,stroke:#a9b0ba,color:#1f2328
    classDef realtime fill:#ecf5f0,stroke:#5fa583,color:#1f2328
    classDef scheduler fill:#eaf2ff,stroke:#2669cd,color:#1f2328
    class W realtime
    class V scheduler
```

The portable engine can preempt up to two background requests per step and hold agent prefill during the first
48 tokens of a realtime reply. It serves the agents by the least prefill left, with a quarter of the prefill for the
longest wait. Speech runs outside that scheduler. On the measured Mac, MLX Audio shares the GPU with the language
model. Size the call limit and KV pool with all three models resident.

| Host | Engine | Available evidence |
|---|---|---|
| Apple Silicon | vLLM-Metal 0.33.0 on macOS 15+ arm64 | Matched scheduler runs, LiveKit voice calls and the agents' queue on an M5 Max. [Scheduler and calls](../../benchmarks/results/2026-12-02-mlx/README.md) · [Queue](../../benchmarks/results/2026-12-26-queue/README.md) |
| NVIDIA | Native CUDA vLLM 0.32.0 or 0.33.0 | RTX 5060 Ti and A100 SXM4 records for the CUDA reference configurations. [Hardware guide](../../docs/HARDWARE.md) |
| AMD or Intel | Native ROCm or XPU vLLM 0.33.0 | Linux install plans resolve and the released wheels produce the same scheduler module. Hardware qualification remains open. [Wheel checks](../../benchmarks/results/2026-12-02-mlx/README.md#wheel-compatibility) |

## Install the engine

Run commands from the checkout. Set `node` to a short absolute path on a local filesystem. The gateway and engine
place Unix sockets in that directory. Initialize it once. Subsequent starts use its existing keys.

```sh
node="$HOME/.flatshare-node"
python3 deploy/portable/init.py "$node"
cargo build --release --locked -p flatshare-gateway
```

### Apple Silicon

The lock pairs the vLLM core with its Metal plugin. The core wheel carries a `+cpu` build label. The plugin
runs the model on the GPU through MLX. Install the pair and stage the checkpoint used in the M5 Max runs.
[vLLM-Metal release](https://github.com/vllm-project/vllm-metal/releases/tag/v0.33.0)

```sh
uv venv --python 3.12 build/engine
uv pip sync --python build/engine/bin/python deploy/portable/requirements/metal.txt
model=mlx-community/Qwen3-1.7B-4bit
revision=3b1b1768f8f8cf8351c712464f906e86c2b8269e
build/engine/bin/hf download "$model" --revision "$revision"
```

### Linux engine environments

On Linux x86-64 the release locks target CPython 3.12 and glibc 2.39. Select the runtime that matches the
device and host driver. The CUDA lock takes vLLM's default PyPI build. The ROCm 10 lock installs the ROCm SDK,
and the ROCm 7.2 lock uses system ROCm. Intel XPU needs the Level Zero runtime on the host.
[Upstream GPU and driver requirements](https://docs.vllm.ai/en/v0.33.0/getting_started/installation/gpu/)

```sh
uv venv --python 3.12 build/engine
runtime=cuda  # cuda, rocm100, rocm72 or xpu
uv pip sync --python build/engine/bin/python --index-strategy unsafe-best-match \
  "deploy/portable/requirements/$runtime.txt"
uv pip check --python build/engine/bin/python
```

The locks include the backend's package indexes and transitive versions. To regenerate one from its
`.in` file, use the command below. On other Linux architectures, install the matching upstream vLLM
build for the device, then use the same node configuration.

```sh
uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_39 \
  --emit-index-url --index-strategy unsafe-best-match --no-annotate --no-header \
  "deploy/portable/requirements/$runtime.in" -o "deploy/portable/requirements/$runtime.txt"
```

Set `model` and `revision` to a dense chat checkpoint supported by that runtime. Stage it with
`build/engine/bin/hf download "$model" --revision "$revision"`. The MLX checkpoint above uses Apple's weight
format. The CUDA reference checkpoint and its supported precision on each NVIDIA card are listed in the
[hardware guide](../../docs/HARDWARE.md).

The vLLM 0.33 wheels constrain setuptools below its fixes for macOS source-distribution assembly and legacy
Windows installs. Use the engine environment for serving and a separate build environment for publishing.
The ROCm wheels also pin FlashAttention 2.8.3. Use trusted, revision-pinned safetensors checkpoints and keep
checkpoint selection with the operator. The reported FlashAttention issue concerns its checkpoint loader.
[Setuptools source-distribution advisory](https://github.com/advisories/GHSA-h35f-9h28-mq5c) ·
[Legacy Windows installer advisory](https://github.com/advisories/GHSA-xmj3-9gf7-h52w) ·
[FlashAttention advisory](https://github.com/advisories/GHSA-7g5w-pq96-8c5w)

## Start and check the node

For a foreground run, start the engine and gateway in separate terminals. Set `node` to the same directory
in both. For a persistent deployment, use the [Supervisor configuration](#supervise-the-node) with the same
model and memory settings. The example reserves 1 GiB of device KV for an 8,192-token context on the 1.7B model.

```sh
HF_HUB_OFFLINE=1 build/engine/bin/python deploy/portable/serve.py "$node" "$model" \
  --revision "$revision" --max-model-len 8192 --kv-cache-memory 1G \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

```sh
target/release/flatshare-gateway --config "$node/gateway.toml"
```

`serve.py` builds the scheduler against the engine's interpreter and reclaims the socket on restart. SIGINT
or SIGTERM gives vLLM up to 50 seconds to drain. Its supervisor owns the node lock and shuts down the GPU
workers if the launcher or frontend exits.

To verify a runtime before loading weights, pass `--backend mlx`, `--backend cuda`, `--backend rocm`
or `--backend xpu` before `"$node"`. The launcher checks the selected platform and evaluates a matrix
product on device zero, then replaces the probe process with vLLM. A successful probe establishes
device access. Qualify the model under load separately.

Dotted `--additional-config.make_room.budget_cap_tokens 64` overrides preserve the other rules in
`engine.yaml`. A complete `--additional-config` JSON object replaces the mapping.

Check readiness, list models through the private socket, then send a streaming request as a coding client.
The loopback port defaults to 18080. Set it with `init.py --port` when creating the node.

```sh
curl --fail http://127.0.0.1:18080/ready
curl --fail --unix-socket "$node/gateway.sock" http://localhost/v1/models
curl --fail http://127.0.0.1:18080/v1/chat/completions \
  -H "Authorization: Bearer $(cat "$node/agents-key")" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name a weekday."}],"max_tokens":32,"stream":true}'
```

### An agent with a person waiting

New nodes issue a separate `interactive-key`. Keep this key and the same `prompt_cache_key` across the
agent's requests. Set `X-Flatshare-Class: interactive` while someone waits for an edit, omit it for
autonomous work, then request `interactive` again when the user returns. Changes apply to the next
request. The session and cache namespace stay the same.

```sh
curl --fail http://127.0.0.1:18080/v1/chat/completions \
  -H "Authorization: Bearer $(cat "$node/interactive-key")" \
  -H 'X-Flatshare-Class: interactive' -H 'Content-Type: application/json' \
  -d '{"prompt_cache_key":"edit-7","messages":[{"role":"user","content":"Explain this edit."}]}'
```

The gateway caps this key at priority 1. It cannot place sessions or post lifecycle events. The
original `agents-key` stays at priority 2. On an existing node, set `allow_class_header = true`
and `max_class = "interactive"` on a dedicated tenant in `gateway.toml`, then restart the gateway.
Keep the existing keys and salt.

## Speech services

### Apple Silicon

Install MLX Audio in its own environment. The two locks resolve different versions of MLX. Stage the models into
named directories so MLX Audio can identify Kokoro and find its voice locally. The voice worker accepts mono 24 kHz
signed 16-bit PCM from the synthesis endpoint, and sends WAV to the transcription endpoint.

```sh
uv venv --python 3.12 build/audio
uv pip sync --python build/audio/bin/python deploy/portable/requirements/audio.txt
export FLATSHARE_TTS_MODEL="$node/models/Kokoro-82M-bf16"
export FLATSHARE_STT_MODEL="$node/models/whisper-large-v3-turbo-asr-fp16"
build/audio/bin/hf download mlx-community/Kokoro-82M-bf16 \
  --revision a71e4d38b236d968966a2002c4c895dbd12b1c3c --local-dir "$FLATSHARE_TTS_MODEL" \
  --include '*.json' --include '*.safetensors'
build/audio/bin/hf download mlx-community/whisper-large-v3-turbo-asr-fp16 \
  --revision 624c19c9af5603fa73b83bce14d4aeea96156d18 --local-dir "$FLATSHARE_STT_MODEL"
export FLATSHARE_STT_UDS="$node/speech.sock" FLATSHARE_TTS_UDS="$node/speech.sock"
HF_HUB_OFFLINE=1 build/audio/bin/uvicorn --app-dir deploy/portable speech:app \
  --uds "$node/speech.sock" --no-access-log
```

The MLX service synthesizes a short line and transcribes it during startup. Its `/health` answers after both
finish. Coding clients can keep using the gateway during a speech restart.

### Linux

The worker also accepts separate speech servers. The measured NVIDIA deployment runs vLLM Whisper and
Kokoro-FastAPI at the model revisions in the [GPU node bootstrap](../phastform/bootstrap.sh).
On another Linux node, serve an OpenAI-compatible transcription endpoint and a synthesis endpoint producing
24 kHz mono signed 16-bit PCM. Each server must answer `GET /health` on its Unix socket. Kokoro's pinned
upstream release has separate CPU, CUDA and ROCm environments. Select one compatible with its host.
[Kokoro runtime dependencies](https://github.com/remsky/Kokoro-FastAPI/blob/ebd4ec9cc97b258b25afc39444a5e1701055db50/pyproject.toml)

```sh
export FLATSHARE_STT_MODEL=openai/whisper-large-v3-turbo FLATSHARE_TTS_MODEL=kokoro
export FLATSHARE_STT_UDS="$node/stt.sock" FLATSHARE_TTS_UDS="$node/tts.sock"
```

## Connect the voice worker

For a local call, start LiveKit Server 1.13.10 with the existing loopback configuration and the credentials
`init.py` created. Load the same environment in the worker and caller shells.

```sh
set -a
. "$node/livekit.env"
set +a
livekit-server --config deploy/cyan/livekit.yaml
```

An existing LiveKit deployment can supply `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` instead.
Start the worker in another terminal with the same LiveKit credentials, speech model names, and socket
paths. The portable profile admits one call and uses the configured speech sockets directly. The worker opens
intake when the gateway and both speech endpoints are ready. [Worker settings](../../python/flatshare_voice/README.md)

When the turn detector expects the caller to continue, the portable profile allows 2.25 s of silence
from the last speech frame. Set `voice.endpointing_max_delay_s` in the worker profile to allow a
longer pause. The earlier microphone profile used 3.0 s. The M5 Max tests replayed both complete
questions and speakers resuming after a pause under four concurrent coding requests.
[Caller latency and pause measurements](../../benchmarks/results/2026-12-02-voice-endpointing/README.md)

```sh
export FLATSHARE_LLM_UDS="$node/gateway.sock" FLATSHARE_LLM_MODEL="$model"
export FLATSHARE_VOICE_STATUS="$node/voice-status.json" FLATSHARE_VOICE_DRAIN="$node/drain"
export FLATSHARE_VOICE_MODE=serve FLATSHARE_SERVING_PROFILE="$PWD/deploy/portable/voice.json"
uv run --project python/flatshare_voice --locked flatshare-voice-worker start
```

## Supervise the node

The supplied Supervisor configuration starts the engine and gateway as the node owner. It keeps a control socket
and rotating logs in the node directory. A foreground supervisor fits a systemd or launchd service. Set that service's
working directory, absolute paths and environment explicitly. Keep the node directory across upgrades so tenant
keys and prefix-cache isolation survive a rollback. Stop any foreground copies before starting the supervisor.

```sh
uv venv --python 3.12 build/supervision
uv pip install --python build/supervision/bin/python supervisor==4.3.0
export FLATSHARE_ROOT="$PWD" FLATSHARE_NODE="$node"
export FLATSHARE_ENGINE_PYTHON="$PWD/build/engine/bin/python"
export FLATSHARE_ENGINE_ARGS="$model --revision $revision --max-model-len 8192 --kv-cache-memory 1G"
export HF_HUB_OFFLINE=1
mkdir -p "$node/services"
```

For the MLX voice example, disable Qwen3's thinking in the chat template, stage the voice environment, and include
the three voice services. Use the model, socket and serving-profile exports from the voice section above. The
LiveKit executable path must be absolute.

```sh
export FLATSHARE_ENGINE_ARGS="$FLATSHARE_ENGINE_ARGS \
  --default-chat-template-kwargs '{\"enable_thinking\":false}'"
uv sync --project python/flatshare_voice --locked
export FLATSHARE_AUDIO_PYTHON="$PWD/build/audio/bin/python"
export FLATSHARE_LIVEKIT="$(command -v livekit-server)"
set -a
. "$node/livekit.env"
set +a
cp deploy/portable/voice.conf "$node/services/"
```

```sh
build/supervision/bin/supervisord -c "$PWD/deploy/portable/supervisord.conf"
```

Run `build/supervision/bin/supervisorctl -c deploy/portable/supervisord.conf status` in the same environment
to inspect the processes. The gateway's `/ready` and the worker's status file report application readiness after
the models warm up.

To upgrade a voice node:

1. Create the drain file with `touch "$FLATSHARE_VOICE_DRAIN"`. In the worker status file, wait for
   `admitting` to be false, the reason to say `draining`, and `active_calls` to reach zero. Coding requests
   continue through the gateway during this wait.
2. Stop the supervisor and start the new checkout with its matching environments and checkpoint. Keep the
   node directory, including the drain file, keys and cache salt. To roll back, restart the previous set.
3. Check gateway readiness and both speech health endpoints, then reopen intake with
   `rm "$FLATSHARE_VOICE_DRAIN"`. Confirm that a fresh worker status shows `admitting` true before sending a call.

## Qualify a deployment

On the M5 Max with the pinned 1.7B checkpoint and four coding clients, `--max-num-batched-tokens 512` processed
17% more agent prompt tokens per second than the 256-token starting point. Both settings held engine first-token
p95 within 139 ms across the two one-minute runs. The end-to-end voice measurements used 256. Requalify the step
cap when the model, host or client mix changes. [Step-cap measurements](../../benchmarks/results/2026-12-02-mlx/README.md#choosing-a-step-cap)

1. Verify the device in the engine worker log (on Metal, `MLX device set to: Device(gpu, 0)`). Inspect the engine's
   `/metrics` over its socket for the actual pool and block size. Send one request through the gateway and a call
   through both speech endpoints.
2. Measure voice alone. Fix the checkpoint revision, context, KV bytes, precision, step cap, scheduler mode and
   offered load for a comparison. Run the same engine with
   `--scheduler-cls vllm.v1.core.sched.scheduler.Scheduler` as the stock arm. Alternate arm order across rounds.
   Run `flatshare-vllm-probe ENGINE kv --reply 48 --seed N` and repeat with `prefill`. Use the same seed
   for both arms of a pair and a new seed for the next pair.
3. Run `flatshare-vllm-tail ENGINE 240 pool fresh --reply 48` for reply latency, failed turns and completed
   agent work. `ENGINE` can be `unix:$node/engine.sock`. Then measure voice-to-voice p95 at the intended load
   with the LiveKit callers. [Probe installation](../../python/flatshare_vllm/README.md#probe-an-engine) ·
   [Measurement callers](../../python/flatshare_voice/README.md#measurement-callers)
4. Change one of the step cap, protected window or admitted concurrency at a time. A shorter step can reduce the
   wait for a newly arrived turn and can also reduce prompt throughput. A longer protected window delays agent
   prefill. Check both effects and repeat against the same baseline before adopting the setting.
