# Third-party software and models

What [the talk](python/flatshare_talk/README.md), the reference service and the
[portable node](deploy/portable/README.md) run, and under which licences. Flatshare's own code is under the
[Apache License 2.0](LICENSE).

**In this repository.** The figures carry glyphs of Latin Modern Sans, whose font files and licence, the GUST Font
License, are in [`figures/fonts`](python/flatshare_bench/src/flatshare_bench/figures/fonts). The scheduler's patches
quote lines of vLLM, which is under Apache-2.0.

**Who carries the obligations.** Flatshare redistributes none of the items below. Your Mac and each host install them
from their publishers: PyPI and PyTorch's index for the Python environments, Hugging Face for the models, LiveKit's
GitHub releases for its server, and pinned commits of AmphionLive ([`models.py`][models]) and Kokoro-FastAPI
([`deploy/`](deploy)). Whoever ships them in an image or another distribution takes on their licences' obligations. For
the GPL packages below, those obligations are their licence texts and their corresponding source.

**How the licences were found** (2026-10-29):
- for the Python environments, each locked package's metadata on PyPI;
- for the models, the model cards on Hugging Face;
- for the rest, the projects' own repositories.

The reference environments are the engine's and TTS server's requirements on the GPU nodes
([`deploy/phastform/requirements`](deploy/phastform/requirements)) and the voice worker's lock
([`python/flatshare_voice/uv.lock`](python/flatshare_voice/uv.lock)). The gateway's crates are in
[`Cargo.lock`](Cargo.lock).

[models]: python/flatshare_talk/src/flatshare_talk/models.py

## The talk

[`models.py`][models] pins the voice models. [`node.py`](python/flatshare_talk/src/flatshare_talk/node.py) pins
the optional local agent model, which runs in the [portable node](#the-portable-node).

| Component | Version | Licence |
|---|---|---|
| Claude Code | The one you have installed | [Anthropic's terms](https://code.claude.com/docs/en/legal-and-compliance) |
| Claude Agent SDK for Python | 0.2.205 | MIT, and Anthropic's terms for its use |
| psutil | 7.2.2 | BSD-3-Clause |
| AmphionLive-1.0 4B, MLX 4-bit weights | `3fbc36a9441c` | [Apache-2.0](https://huggingface.co/AmphionLive/AmphionLive-1.0-4B-MLX-4bit) |
| AmphionLive's code for a Mac | `d285bb1bf9b6` | [Apache-2.0](https://github.com/AmphionTeam/AmphionLive/blob/d285bb1bf9b6ed7f1899dd7eaba28c4b0c589a0c/LICENSE) |
| Kokoro-82M, MLX BF16 weights | `a71e4d38b236` | [Apache-2.0](https://huggingface.co/mlx-community/Kokoro-82M-bf16/blob/a71e4d38b236d968966a2002c4c895dbd12b1c3c/README.md) |
| Kokoro-82M v1.1-zh, MLX weights | `4bd6c9644da3` | [Apache-2.0](https://huggingface.co/1038lab/Kokoro-82M-zh-MLX) |
| Qwen3-ASR-0.6B, MLX 8-bit weights | `89e96d92ba34` | [Apache-2.0](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit) |
| Qwen3.5-9B, MLX 4-bit weights for `--local` | `8b2b98c00a6b` | [Apache-2.0](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/blob/8b2b98c00a6b4d291155e4890773ca8f769aee53/README.md) |
| Silero VAD | 6.2.1 | MIT |
| MLX, MLX LM, MLX Audio | 0.32.5, 0.32, 0.6.9 | MIT |

## Models of the service

| Model | Where it runs | Licence |
|---|---|---|
| Qwen3-4B-Instruct-2507-FP8, at the revision [`engine.yaml`](deploy/phastform/engine.yaml) pins | The engine (vLLM) | Apache-2.0 |
| whisper-large-v3-turbo, at the revision [`stt.yaml`](deploy/phastform/stt.yaml) pins | The STT server (vLLM) | MIT |
| Kokoro-82M and its v1.0 voices, as the pinned Kokoro-FastAPI fetches them | The TTS server | Apache-2.0 |
| LiveKit's end-of-turn model, turn-detector v1-mini, inside `livekit-local-inference` 0.2.7 | The voice worker, serve mode | LiveKit Model License (below) |
| Silero VAD, inside `livekit-plugins-silero` 1.8.8 | The voice worker | MIT |

**The LiveKit Model License.** The end-of-turn model's wheel declares `Apache-2.0 AND LicenseRef-LiveKit-Model`, and its
`MODEL_LICENSE` restricts the model to LiveKit Agents:
- it may not be used on its own;
- its outputs may not be used to develop other models;
- either party may terminate the licence on immediate written notice.

Flatshare runs it only inside LiveKit Agents. Serve mode with real callers' microphones needs it, since the worker
refuses the experiments' fixed endpointing (`FLATSHARE_TURN_DETECTION=vad`) with the microphone configuration
([`settings.py`](python/flatshare_voice/src/flatshare_voice/settings.py)).

## Software of the service

| Component | Version | Licence |
|---|---|---|
| vLLM | 0.32.0 | Apache-2.0 |
| PyTorch | 2.13.0 (engine), 2.8.0 (TTS), from PyTorch's CUDA index | BSD-3-Clause, and in 2.13.0 also Apache-2.0, BSD-2-Clause, BSL-1.0 and MIT parts |
| Kokoro-FastAPI | 0.9.1-rc1, at commit `ebd4ec9` | Apache-2.0 |
| `kokoro`, `misaki` | 0.9.4 | Apache-2.0 |
| LiveKit server | 1.13.10 | Apache-2.0 |
| LiveKit Agents and its plugins | 1.8.8 | Apache-2.0 |
| Rust workspace dependencies | [`Cargo.lock`](Cargo.lock) | MIT or Apache-2.0, with BSD-3-Clause, Unicode-3.0 (`unicode-ident`) and Unlicense-or-MIT among them. `r-efi`, a UEFI crate that a Linux build does not compile, also offers LGPL-2.1-or-later |

## The portable node

It runs vLLM's own wheels for CUDA, ROCm and Intel, and on Apple silicon vLLM-Metal and, for speech, MLX Audio. Each
environment has its [lock](deploy/portable/requirements).

| On Apple silicon | Licence |
|---|---|
| vLLM-Metal 0.33.0 | [Apache-2.0](https://github.com/vllm-project/vllm-metal/blob/v0.33.0/LICENSE) |
| MLX, in both environments | [MIT](https://github.com/ml-explore/mlx/blob/v0.32.4/LICENSE) |
| MLX Audio 0.6.9 | [MIT](https://github.com/Blaizzy/mlx-audio/blob/v0.6.9/LICENSE) |
| Qwen3-1.7B, MLX 4-bit weights | [Apache-2.0](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/blob/3b1b1768f8f8cf8351c712464f906e86c2b8269e/README.md) |
| Whisper large-v3-turbo, MLX FP16 weights | [MIT](https://huggingface.co/openai/whisper-large-v3-turbo) for OpenAI's weights, and none given for [the conversion](https://huggingface.co/mlx-community/whisper-large-v3-turbo-asr-fp16/blob/624c19c9af5603fa73b83bce14d4aeea96156d18/README.md) |
| Kokoro-82M, MLX BF16 weights | [Apache-2.0](https://huggingface.co/mlx-community/Kokoro-82M-bf16/blob/a71e4d38b236d968966a2002c4c895dbd12b1c3c/README.md) |

## Packages whose licences are not permissive

Every other package in the talk's environment and the three of the service declares a permissive licence (MIT, BSD,
Apache-2.0, ISC, PSF and similar), except those below and those that declare none (next section).

Each environment is one kind of process's:
- **talk:** the talk's own process and the voice model's, on your Mac;
- **engine:** the engine's and the STT server's vLLM processes, on each GPU node;
- **TTS:** the TTS server's process, Kokoro-FastAPI, on each GPU node;
- **voice:** the voice worker's process, on cyan.

No process loads another environment's packages. The gateway and the voice worker reach the GPU nodes' servers only over
sockets, through cyan's tunnels.

The licences are SPDX ids, from each package's own metadata: its licence expression where it has one, or else its
`License` field and classifiers.

| Package | Version | Environment | Licence |
|---|---|---|---|
| `phonemizer-fork` | 3.3.2 | talk, TTS | GPL-3.0-or-later (its classifier; its `License` field is the GPL 3 text) |
| `espeakng-loader` | 0.2.4 | talk, TTS | None declared. Its wheel bundles `libespeak-ng` and `espeak-ng-data`, which espeak-ng releases under GPL-3.0-or-later |
| `praat-parselmouth` | 0.4.7 | TTS | GPL-3.0-or-later (its classifier; its `License` field says GPLv3) |
| `mutagen` | 1.48.1 | TTS | GPL-2.0-or-later |
| `pycountry` | 26.2.16 | engine | LGPL-2.1-only |
| `soxr` | 1.1.0 | engine | LGPL-2.1-or-later |
| `num2words` | 0.5.14 | talk, TTS | LGPL, with no version given (its `License` field and classifier) |
| `certifi` | 2026.11.20 (talk), 2026.10.19 (engine, TTS, voice) | talk, engine, TTS, voice | MPL-2.0 |
| `tqdm` | 4.70.2 (talk), 4.70.1 (engine), 4.67.1 (TTS) | talk, engine, TTS | MPL-2.0 AND MIT |
| `livekit-local-inference` | 0.2.7 | voice | Apache-2.0 AND LicenseRef-LiveKit-Model (above) |
| NVIDIA's CUDA libraries (`nvidia-*`, `cuda-toolkit`) | as locked | engine, TTS | LicenseRef-NVIDIA-Proprietary, or "NVIDIA Proprietary Software", where their metadata names one |

## Packages that declare no licence

None of these packages' metadata names a licence. Where a primary source gives one, it is listed:
- `nvtx` 0.2.15 (engine): Apache-2.0 with LLVM exceptions, per NVIDIA/NVTX's LICENSE.
- `quack-kernels` 0.6.5 (engine): Apache-2.0, per Dao-AILab/quack, whose `pyproject.toml` names this package.
- `unicode-segmentation-rs` 0.3.3 (TTS): Apache-2.0, per WeblateOrg/unicode-segmentation-rs.
- `oss-harmony` 0.0.11 (engine): none found. Its summary calls it a fork of `openai-harmony`, which is Apache-2.0.
- The CUDA 13 wheels in the engine (`cuda-toolkit`, `nvidia-cuda-nvcc`, `nvidia-cuda-runtime`, `nvidia-cudnn-cu13`,
  `nvidia-nccl-cu13`, `nvidia-nvshmem-cu13`, `nvidia-nvvm`): NVIDIA's.
- PyTorch's own builds from its CUDA index (`torch`, `torchaudio`, `torchcodec` and `torchvision`, `+cu130` and
  `+cu128`), which are not on PyPI: PyTorch's licences, as in the table above.

A lock change that brings in a package outside the permissive licences, or changes one of the versions above, updates
this file. A test holds the tables' versions to the locks.
