#!/usr/bin/env bash
# install.sh: builds ~/flatshare/venvs/sglang, the sglang variant's environment (SGLang 0.5.22, torch 2.14.1+cu130),
# from requirements.txt. Run it once on the GPU node before `variant.sh use sglang`. Nothing else uses it. FlashInfer's
# JIT finds the curand headers through the links that deploy/phastform/bootstrap.sh makes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
uv=${UV:-$HOME/.local/bin/uv}
venv=$HOME/flatshare/venvs/sglang
[[ -x $venv/bin/python ]] || "$uv" venv -q --python 3.12 "$venv"
# torch's CUDA 13.0 wheels come from PyTorch's index. The lock pins its one pre-release (cuda-tile) exactly, since sync
# has no flag to allow one.
"$uv" pip sync -q --python "$venv/bin/python" --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match "$here/requirements.txt"
mkdir -p "$HOME/flatshare/cache/flashinfer-sglang"
"$venv/bin/python" -c 'import sglang, torch; print("install: sglang", sglang.__version__, "torch", torch.__version__)'
