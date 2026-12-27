#!/usr/bin/env bash
# compile.sh: writes engine-cu129.txt from engine-cu129.in. Every package without a CUDA build of its own keeps its
# version in deploy/phastform/requirements/engine.txt, so that the two locks differ only in their CUDA builds. Run it
# after that file changes, on any host, with uv 0.11.27 or newer (UV names another uv).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
box=$here/../../phastform/requirements/engine.txt
uv=${UV:-uv}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
# That file's pins, without the packages that are built per CUDA version: torch's family, vLLM, the CUDA Python packages
# and NVIDIA's CUDA libraries. nvidia-ml-py and the CUTLASS DSL serve both versions, and stay.
grep -E '^[a-z0-9]' "$box" |
  grep -vE '^(torch|torchaudio|torchvision|torchcodec|vllm|cuda-bindings|cuda-python|cuda-toolkit|cuda-tile)==' |
  grep -vE '^nvidia-(cublas|cuda|cudnn|cufft|cufile|curand|cusolver|cusparse|nccl|nvjitlink|nvshmem|nvtx|nvvm)' \
    >"$scratch/box.txt"
"$uv" pip compile -q --no-header --no-annotate --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
  --torch-backend cu129 --constraint "$scratch/box.txt" --output-file "$scratch/lock.txt" "$here/engine-cu129.in"
# Which of torch's family and vLLM got another version than there, apart from the CUDA build.
differ=
for name in torch torchaudio torchvision torchcodec vllm; do
  theirs=$(sed -n "s/^$name==\([^+]*\).*/\1/p" "$box")
  ours=$(sed -n -e "s/^$name==\([^+]*\).*/\1/p" -e "s/^$name @ .*\/$name-\([^+]*\)+.*/\1/p" "$scratch/lock.txt")
  [[ $ours == "$theirs" ]] || differ+="${differ:+, }$name $ours (there $theirs)"
done
{
  echo "# The engine's environment for a GPU node with driver R525 to R579 (deploy/a100/README.md): vLLM 0.32.0+cu129 with the"
  echo "# audio extra, torch 2.13.0+cu129, and every other package at its version in deploy/phastform/requirements/engine.txt."
  echo "# compile.sh writes it from engine-cu129.in. deploy/a100/bootstrap.sh installs it: uv pip sync --torch-backend cu129"
  [[ -z $differ ]] || echo "# Another version than there, since CUDA 12.9's index has none that fits: $differ."
  cat "$scratch/lock.txt"
} >"$here/engine-cu129.txt"
echo "compile: wrote $here/engine-cu129.txt ($(grep -c '==\| @ ' "$here/engine-cu129.txt") packages)"
