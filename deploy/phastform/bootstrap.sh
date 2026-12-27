#!/usr/bin/env bash
# bootstrap.sh: prepares a GPU node (gray runs it too). Deploy a release there first (deploy/deploy.sh): it builds the
# Python environments that this uses. It can run again. It writes
#
#   ~/flatshare/vendor/Kokoro-FastAPI  the TTS's source at its pinned commit, and its model
#   ~/flatshare/cache                  FlashInfer's JIT workspace, and links to the curand headers that it needs
#   ~/.cache/huggingface               the LLM and Whisper, at their pinned revisions
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$HOME/flatshare
for env in engine tts; do
  [[ -x $root/venvs/$env/bin/python ]] || {
    echo "bootstrap: no $root/venvs/$env: deploy a release first (deploy/deploy.sh), which builds the environments" >&2
    exit 2
  }
done
mkdir -p "$root"/{vendor,cache/flashinfer,cache/curand_include,runs}

# Kokoro-FastAPI has no tag for 0.9.1-rc1, so its commit is the pin. A release installs this checkout into the TTS
# environment and refuses one at another commit, so change the pin here and in deploy/bin/flatshare-release together.
kokoro=$root/vendor/Kokoro-FastAPI
[[ -d $kokoro/.git ]] || git clone -q https://github.com/remsky/Kokoro-FastAPI.git "$kokoro"
git -C "$kokoro" checkout -q ebd4ec9cc97b258b25afc39444a5e1701055db50
if [[ ! -f $kokoro/api/src/models/v1_0/kokoro-v1_0.pth ]]; then
  (cd "$kokoro" && "$root/venvs/tts/bin/python" docker/scripts/download_model.py --output api/src/models/v1_0)
fi

# The units run offline (HF_HUB_OFFLINE=1), so the models are downloaded here, at the revisions their configurations
# pin.
for config in "$here/engine.yaml" "$here/stt.yaml"; do
  read -r model revision < <(awk '$1 == "model:" {m = $2} $1 == "revision:" {r = $2} END {print m, r}' "$config")
  [[ -n $revision ]] || { echo "bootstrap: $config pins no revision" >&2; exit 2; }
  "$root/venvs/engine/bin/hf" download -q "$model" --revision "$revision" >/dev/null
done

# FlashInfer's JIT needs curand's headers, which /usr/local/cuda-13.0 lacks here: link the venv's.
ln -sf "$root"/venvs/engine/lib/python3.12/site-packages/nvidia/cu13/include/curand*.h "$root/cache/curand_include/"

echo "bootstrap: engine $("$root/venvs/engine/bin/python" -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__)')"
echo "bootstrap: tts $("$root/venvs/tts/bin/python" -c 'import torch; print("torch", torch.__version__)')"
