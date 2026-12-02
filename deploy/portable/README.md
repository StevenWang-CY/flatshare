# A single GPU node

The gateway assigns priority and tenant identity. One vLLM V1 engine owns the KV pool. At each scheduling step,
make-room can preempt up to two lower-priority requests to admit a waiting call and can hold agent prefill during
the first 48 tokens of its reply. The installed vLLM platform runs the resulting batch. The voice worker reaches Whisper
and Kokoro through their HTTP speech endpoints. One MLX Audio service can host both models on the Mac.

```mermaid
flowchart LR
    C[Caller] <--> L[LiveKit room]
    L <--> W[Voice worker]
    W -->|realtime| G[Gateway]
    A[Coding clients] -->|background| G
    G --> V[vLLM priority scheduler]
    V --> R[Native model runner]
    W <--> S[Whisper and Kokoro]
    R --> D[GPU]
    S --> D
```

The LLM scheduler controls its own token batches and KV pool. Speech has its own execution queue on the same
physical device. Call admission and the caller-side audio measurements account for that shared compute.

| Runtime | Installation | Evidence |
|---|---|---|
| NVIDIA CUDA | Native vLLM 0.32.0 or 0.33.0 for the driver and card | The RTX 5060 Ti and A100 SXM4 have end-to-end records in the [hardware guide](../../docs/HARDWARE.md). They used the configurations recorded there. |
| Apple Metal / MLX | CPython 3.12 on macOS 15+ arm64, vLLM-Metal 0.33.0 | [M5 Max comparison and voice calls](../../benchmarks/results/2026-12-02-mlx/README.md). |
| AMD ROCm, Intel XPU | A release-matched vLLM build for a device supported by that backend | The 0.33.0 ROCm 7.2, ROCm 10.0 and XPU wheels build the identical scheduler module as Metal. Device execution is unmeasured. |

The runtime determines which cards, checkpoints, precision and attention kernels it supports. The portable settings
use device KV, chunked prefill and synchronous scheduling. The reference profile also uses CPU offload, a copy kernel
and a fitted step-time model for its particular PCIe link. A port can enable features as measurements justify them.
See the [vLLM 0.33 hardware installation guide](https://docs.vllm.ai/en/v0.33.0/getting_started/installation/gpu/)
and the [vLLM-Metal release](https://github.com/vllm-project/vllm-metal/releases/tag/v0.33.0).

## Install the engine

Run commands from the checkout. Set `node` to a short absolute path on a local filesystem. The gateway and engine
place Unix sockets in that directory. Initialize it once. Subsequent starts use its existing keys.

```sh
node="$HOME/.flatshare-node"
python3 deploy/portable/init.py "$node"
cargo build --release --locked -p flatshare-gateway
```

On Apple Silicon the two wheel versions and their dependencies are pinned together. The core wheel's
`+cpu` suffix is its build label. The Metal plugin supplies the MLX model runner. On Linux, install the device's
vLLM build in the engine environment. For the measured Apple configuration, stage the pinned checkpoint.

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

These commands run the engine and gateway in separate foreground shells with the same `node` value. The
supervised setup below restarts a failed service. The example allocates 1 GiB of KV for an 8,192-token context on the
1.7B model. The model weights, workspaces and both speech services need additional memory. Size those together on
unified-memory systems.

```sh
HF_HUB_OFFLINE=1 build/engine/bin/python deploy/portable/serve.py "$node" "$model" \
  --revision "$revision" --max-model-len 8192 --kv-cache-memory 1G \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

```sh
target/release/flatshare-gateway --config "$node/gateway.toml"
```

`serve.py` rebuilds the scheduler with the serving interpreter, reclaims its stale socket on restart and starts vLLM
in a private process group. SIGINT or SIGTERM gives vLLM up to 50 seconds to drain. A child supervisor holds
the node lock and terminates remaining GPU workers when the launcher or frontend exits. The gateway supports
SIGTERM to drain and SIGHUP to reload. Its readiness canary issues an inference when idle. The engine socket is reserved for the gateway and operator probes. Coding
clients use the loopback listener and the key in `agents-key`. To change its port, initialize with `--port PORT`,
or edit `gateway.toml` and restart the gateway.

```sh
curl --fail http://127.0.0.1:18080/ready
curl --fail --unix-socket "$node/gateway.sock" http://localhost/v1/models
curl --fail http://127.0.0.1:18080/v1/chat/completions \
  -H "Authorization: Bearer $(cat "$node/agents-key")" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Name a weekday."}],"max_tokens":32,"stream":true}'
```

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
HF_HUB_OFFLINE=1 build/audio/bin/uvicorn --app-dir deploy/portable speech:app --uds "$node/speech.sock" --no-access-log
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
Start the worker in another shell with the same model variables as above. One admitted call is the starting capacity.
The worker's default models and voice are
documented in [flatshare-voice](../../python/flatshare_voice/README.md). The
[MLX Audio server guide](https://github.com/Blaizzy/mlx-audio/blob/main/docs/guides/web-ui-api-server.md) describes
the speech endpoints.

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
export FLATSHARE_ENGINE_ARGS="$FLATSHARE_ENGINE_ARGS --default-chat-template-kwargs '{\"enable_thinking\":false}'"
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

With the same environment, `build/supervision/bin/supervisorctl -c deploy/portable/supervisord.conf status`
lists each process. `/ready` and the voice worker's `FLATSHARE_VOICE_STATUS` report whether the node can
take work. A supervisor can have a running process while the model is warming. To deploy another revision,
drain active calls using `FLATSHARE_VOICE_DRAIN`, stop the services, and start the pinned checkout, environments
and checkpoint together. Restoring that set and the existing node configuration rolls the service back.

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
   `probe.py ENGINE kv --reply 48 --seed N` and `probe.py ENGINE prefill --reply 48 --seed N` submit matched prompts.
   Use a new seed per trial to keep prefix hits from a previous trial out of the comparison.
3. Use `tail.py ENGINE 240 pool fresh --reply 48` to check call latency, failed turns and completed agent work.
   Both probes live in [make-room](../../python/flatshare_vllm/src/flatshare_vllm/make-room). On the target speech
   stack measure voice-to-voice p95 beside the intended number of sessions, using the
   [measurement callers](../../python/flatshare_voice/README.md). Evaluate that tail and agent throughput together.
4. Change one of the step cap, protected window or admitted concurrency at a time. A shorter step can reduce the
   wait for a newly arrived turn and can also reduce prompt throughput. A longer protected window delays agent
   prefill. Check both effects and repeat against the same baseline before adopting the setting.
