#!/usr/bin/env bash
# bootstrap.sh stage|gpu|warm: sets up a rented host as both the GPU node and the control host of a campaign
# (deploy/a100/README.md). It runs from the source tree at ~/flatshare/src, which deploy/a100/push.sh copies there with
# the corpora and the callers' audio.
#
#   stage  needs no GPU, so it can run before the billed clock: uv and its Python 3.12, the host's facts, the node
#          rendered into ~/flatshare/node, the venvs, the models at their pinned revisions, LiveKit, the gateway, the
#          units, the control plane started, and FlashInfer's sampler compiled for the card
#   gpu    with the card: the facts again, now with the driver, the engine's venv again if its lock changes, and vLLM's
#          own parse of the node's configurations
#   warm   one engine start for each compile configuration (cache/warm.json), so that the campaign starts warm
#
# Each stage can run again, and skips what is done. It ends with the preflight (deploy/a100/host.py preflight) and exits
# with its status, so a refused check fails the stage. Its log is ~/flatshare/node/bootstrap.log.
#
# Environment. The node's env.sh keeps the first three for the later stages; the others are read at each stage.
#   FLATSHARE_GPU_ID      the GPU lent, by nvidia-smi's index or its UUID, on a host with several
#   FLATSHARE_SUPERVISOR  what runs the units. auto, the first stage's default: systemd's user manager where it outlives
#                         the session, and deploy/bin/flatshare-svc elsewhere. flatshare-svc: that even where systemd
#                         could. When the choice changes, the units stop under the one they leave.
#   FLATSHARE_ALLOW_MIG   1 to measure on a MIG slice, which the preflight refuses otherwise
#   FLATSHARE_PROFILE     the profile of deploy/profiles to render (a100-40gb), at stage and again at gpu
#   FLATSHARE_MODELS      further models to download at stage, as MODEL@REVISION words
#   FLATSHARE_WARM        a file of the configurations to warm (host.py warm --configs)
#
# When sourced, as a test does, it defines its functions and runs nothing.
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
root=$HOME/flatshare
node=$root/node
profile=${FLATSHARE_PROFILE:-a100-40gb}
stage=""
log() { echo "[$(date -u +%FT%TZ)] bootstrap $stage: $*"; }

choose_supervisor() { # the operator's choice, else an earlier stage's (previous), else auto
  previous=""
  [[ ! -f $node/env.sh ]] || previous=$(sed -n 's/^export FLATSHARE_SUPERVISOR=//p' "$node/env.sh")
  case ${FLATSHARE_SUPERVISOR:-} in
    "") FLATSHARE_SUPERVISOR=${previous:-auto} ;;
    auto | flatshare-svc) ;;
    *) echo "bootstrap: FLATSHARE_SUPERVISOR is auto or flatshare-svc, not '$FLATSHARE_SUPERVISOR'" >&2; exit 2 ;;
  esac
  export FLATSHARE_SUPERVISOR
}

choose_gpu() { # FLATSHARE_GPU_ID and FLATSHARE_ALLOW_MIG, an earlier stage's where unset
  if [[ -z ${FLATSHARE_GPU_ID:-} && -f $node/env.sh ]]; then
    FLATSHARE_GPU_ID=$(sed -n 's/^export FLATSHARE_GPU_ID=//p' "$node/env.sh")
  fi
  [[ -z ${FLATSHARE_GPU_ID:-} || $FLATSHARE_GPU_ID =~ ^([0-9]+|GPU-[0-9A-Za-z-]+)$ ]] ||
    {
      echo "bootstrap: FLATSHARE_GPU_ID is a GPU's index or UUID (nvidia-smi -L), not '$FLATSHARE_GPU_ID'" >&2
      exit 2
    }
  [[ -z ${FLATSHARE_GPU_ID:-} ]] || export FLATSHARE_GPU_ID
  if [[ -z ${FLATSHARE_ALLOW_MIG:-} && -f $node/env.sh ]]; then
    FLATSHARE_ALLOW_MIG=$(sed -n 's/^export FLATSHARE_ALLOW_MIG=//p' "$node/env.sh")
  fi
  [[ -z ${FLATSHARE_ALLOW_MIG:-} ]] || export FLATSHARE_ALLOW_MIG
}

choose_hub_cache() { # an earlier stage's, else as huggingface_hub resolves it from the environment
  if [[ -z ${HF_HUB_CACHE:-} && -f $node/env.sh ]]; then # sourced, since env.sh quotes the path for the shell
    HF_HUB_CACHE=$(bash -c 'unset HF_HUB_CACHE; source "$1" && printf %s "${HF_HUB_CACHE:-}"' _ "$node/env.sh")
  fi
  : "${HF_HUB_CACHE:=${HUGGINGFACE_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}}"
  export HF_HUB_CACHE
}

choose() { # what runs the units, which GPU and where the models are, checked before anything is written
  choose_supervisor
  choose_gpu
  choose_hub_cache
}

# uv 0.11.27 or newer, since 0.10.8 could not resolve the engine lock's torchcodec through --torch-backend. Its own
# Python 3.12 (--managed-python) runs the tools below and every venv: uv would prefer a system Python, and Ubuntu
# 24.04's has no Python.h without libpython3.12-dev, which Triton needs to compile its launcher.
uv=${UV:-$HOME/.local/bin/uv}
uv_new_enough() {
  [[ -x $1 ]] && [[ $(printf '%s\n' 0.11.27 "$("$1" --version | awk '{print $2}')" | sort -V | head -1) == 0.11.27 ]]
}
tools() { # uv, its Python 3.12 (py), the compilers and ss
  if ! uv_new_enough "$uv"; then
    log "uv 0.11.27 into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/0.11.27/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
    uv=$HOME/.local/bin/uv
  fi
  "$uv" python install -q 3.12
  py=$("$uv" python find --managed-python 3.12)
  # Triton needs a C compiler for its launchers, and nvcc a C++ compiler.
  if ! command -v cc >/dev/null || ! command -v c++ >/dev/null; then
    log "no C or C++ compiler: build-essential"
    apt_install build-essential || log "build-essential not installed (neither root nor sudo, or no apt): the preflight refuses"
  fi
  # deploy/bin/audit-listeners reads the host's sockets with ss.
  if ! command -v ss >/dev/null; then
    log "no ss: iproute2"
    apt_install iproute2 || log "iproute2 not installed (neither root nor sudo, or no apt): the preflight refuses"
  fi
}
host_py() { "$py" "$src/deploy/a100/host.py" "$@"; }
field() { # field FILE KEY...: a value of a JSON file
  "$py" -c 'import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    v = v.get(k) if isinstance(v, dict) else None
print("" if v is None else v)' "$@"
}
as_root() { # as_root COMMAND...: through sudo -n unless this user is root
  if (($(id -u) == 0)); then "$@"; else sudo -n "$@"; fi
}
with_sudo() { { (($(id -u) == 0)) || sudo -n true 2>/dev/null; } && command -v apt-get >/dev/null; }
apt_install() { # apt_install PACKAGE...: fails without apt, or without root or sudo
  with_sudo || return 1
  as_root apt-get update -q >/dev/null && as_root apt-get install -y -q "$@" >/dev/null
}

detect() { # the host's facts, from its own systemctl rather than flatshare-svc's shim
  PATH=${PATH//"$src"\/deploy\/bin\/shims:/} "$py" "$src/deploy/profile.py" detect --out "$node/host.json"
}

render() {
  detect
  # Lingering keeps the user manager, and so the units, past the last SSH session. Users may turn on their own (polkit's
  # set-self-linger), and the facts are then read again. Without it, flatshare-svc runs the units.
  if [[ $FLATSHARE_SUPERVISOR != flatshare-svc && $(field "$node/host.json" systemd_user) == True &&
    $(field "$node/host.json" linger) != True ]]; then
    if loginctl enable-linger "$(id -un)" 2>/dev/null; then
      detect
    elif [[ $FLATSHARE_SUPERVISOR == auto ]]; then
      log "lingering stays off (loginctl enable-linger was refused): flatshare-svc runs the units"
    else
      log "lingering stays off (loginctl enable-linger was refused): env.sh's systemd would stop with the session"
    fi
  fi
  "$py" "$src/deploy/profile.py" render "$profile" --host "$node/host.json" --out "$node"
  # On a data-center card, driver R535 or R570 runs the CUDA 13.0 lock once cuda-compat-13-0 is installed.
  if [[ $(field "$node/node.json" install path) == cu129 && $(field "$node/node.json" install compat_eligible) == True ]]; then
    log "the driver can run CUDA 13.0 through cuda-compat-13-0: installing it"
    if apt_install cuda-compat-13-0; then
      detect
      "$py" "$src/deploy/profile.py" render "$profile" --host "$node/host.json" --out "$node"
    else
      log "cuda-compat-13-0 not installed (neither root nor sudo, no apt, or no NVIDIA repository): the cu129 lock"
    fi
  fi
  log "install path: $(field "$node/node.json" install path): $(field "$node/node.json" install reason)"
  # In a container, the driver's libraries may be found only through the shell's LD_LIBRARY_PATH (Colab's
  # /usr/lib64-nvidia). The units do not get that variable, so the GPU units name the directory.
  if [[ $(field "$node/host.json" driver_libs linker) == False ]]; then
    log "the driver's libcuda.so.1 is in $(field "$node/host.json" driver_libs path), which the linker does not" \
      "search ($(field "$node/host.json" driver_libs via)): the GPU units name it on LD_LIBRARY_PATH"
  fi
}

gpu_units=(flatshare.target flatshare-engine flatshare-stt flatshare-tts)
units=("${gpu_units[@]}" flatshare-voice-worker flatshare-gateway.service flatshare-gateway.socket flatshare-livekit
  flatshare-voicenet)
stop_units() { # stop_units flatshare-svc|systemd [UNIT...]: stops the units (all by default) under that supervisor
  local supervisor=$1
  shift
  (($#)) || set -- "${units[@]}"
  if [[ $supervisor == flatshare-svc ]]; then
    # env.sh has the shims and the runtime directory that flatshare-svc started them with.
    # shellcheck source=/dev/null
    (source "$node/env.sh" && systemctl --user stop "$@") 2>/dev/null || true
  else
    local manager
    manager=$(PATH=${PATH//"$src"\/deploy\/bin\/shims:/} command -v systemctl || true)
    [[ -z $manager ]] || "$manager" --user stop "$@" 2>/dev/null || true
  fi
}

shell_env() { # writes and sources env.sh, as every command on this host does, and stops units of another supervisor
  local chosen
  chosen=$(host_py supervisor "$node")
  if [[ -n $previous && $previous != "$chosen" ]]; then
    # They stop where they ran, so that no unit runs under both.
    log "the units move from $previous to $chosen (FLATSHARE_SUPERVISOR=$FLATSHARE_SUPERVISOR): stopping them under $previous"
    stop_units "$previous"
  elif [[ $chosen == flatshare-svc && $(field "$node/host.json" systemd_user) == True ]]; then
    # The user manager may run units that no env.sh recorded, and they would hold the sockets.
    stop_units systemd
  fi
  host_py env "$node"
  # shellcheck source=/dev/null
  source "$node/env.sh"
  previous=$chosen
}

stage_facts() { # the facts and the node; a later stage's preflight compares its CPU tier with staged.json's
  render
  shell_env
  cp "$node/node.json" "$node/staged.json"
}

gpu_facts() { # the facts with the card, once the GPU units have stopped: rule R3 bounds the CPU tier by the free
  # /dev/shm and memory, and a running engine holds some of both (benchmarks/a100/run.sh starts the units again)
  [[ -z $previous ]] || stop_units "$previous" "${gpu_units[@]}"
  render
  shell_env
}

venv() { # venv DIR: from uv's own Python 3.12, and anew where the one there has no Python.h
  if [[ -x $1/bin/python ]] && ! host_py headers "$1/bin/python" >/dev/null; then
    log "$1 has no Python.h (a system Python's): making it anew from uv's own Python 3.12"
    rm -rf "$1"
  fi
  [[ -x $1/bin/python ]] || "$uv" venv -q --managed-python --python 3.12 "$1"
}

venvs() {
  local path lock backend
  path=$(field "$node/node.json" install path)
  case $path in
    cu130 | cu130-compat) lock=$src/deploy/phastform/requirements/engine.txt backend=cu130 ;;
    cu129) lock=$src/deploy/a100/requirements/engine-cu129.txt backend=cu129 ;;
    *) log "no install path in node.json"; exit 2 ;;
  esac
  venv "$root/venvs/engine"
  log "engine venv: $path, ${lock#"$src/"}"
  "$uv" pip sync -q --python "$root/venvs/engine/bin/python" --torch-backend "$backend" "$lock"
  echo "$path" >"$root/venvs/engine/flatshare-install-path"
}

compilers() { # what FlashInfer's JIT needs beside the units' compiler (units.cuda_home), and that compiler for CUDA 12
  local site=$root/venvs/engine/lib/python3.12/site-packages/nvidia cuda_home
  mkdir -p "$root"/cache/{vllm,inductor,triton,flashinfer,curand_include,cuda_lib}
  find "$root/cache/curand_include" "$root/cache/cuda_lib" -type l -delete
  if [[ -d $site/cu13 ]]; then
    ln -sf "$site"/cu13/include/curand*.h "$root/cache/curand_include/"
    # FlashInfer links -lcudart and -lcuda, and the venv's CUDA 13 has only libcudart.so.13.
    ln -sf "$site/cu13/lib/libcudart.so.13" "$root/cache/cuda_lib/libcudart.so"
  else
    ln -sf "$site"/curand/include/curand*.h "$root/cache/curand_include/"
  fi
  # A stub with the soname of the driver's library, as the toolkit has, so that linking works before the GPU is visible.
  if [[ ! -f $root/cache/cuda_lib/libcuda.so ]] && command -v cc >/dev/null; then
    cc -shared -Wl,-soname,libcuda.so.1 -o "$root/cache/cuda_lib/libcuda.so" -x c /dev/null
  fi
  cuda_home=$(field "$node/node.json" values units.cuda_home)
  if [[ $cuda_home == "%h/flatshare/cuda-12.9" && ! -x $root/cuda-12.9/bin/nvcc ]]; then
    # CUDA 12's wheels have no nvcc. NVIDIA's runfile installs the toolkit alone, in a user's directory, without root.
    log "CUDA 12.9.1's toolkit into ~/flatshare/cuda-12.9 (a 5.9 GB download, about 10 GB installed)"
    local run=$root/vendor/cuda_12.9.1_575.57.08_linux.run
    curl -fsSL -o "$run" https://developer.download.nvidia.com/compute/cuda/12.9.1/local_installers/cuda_12.9.1_575.57.08_linux.run
    mkdir -p "$root/vendor/cuda-tmp"
    sh "$run" --silent --toolkit --toolkitpath="$root/cuda-12.9" --no-man-page --override --tmpdir="$root/vendor/cuda-tmp"
    rm -rf "$run" "$root/vendor/cuda-tmp"
  fi
}

audio_and_models() {
  venv "$root/venvs/tts"
  "$uv" pip sync -q --python "$root/venvs/tts/bin/python" --torch-backend cu128 "$src/deploy/phastform/requirements/tts.txt"
  # Kokoro-FastAPI has no tag for 0.9.1-rc1, so its commit is the pin, the same as in deploy/phastform/bootstrap.sh.
  local kokoro=$root/vendor/Kokoro-FastAPI
  command -v git >/dev/null || apt_install git || { log "no git for Kokoro-FastAPI's checkout"; exit 2; }
  [[ -d $kokoro/.git ]] || git clone -q https://github.com/remsky/Kokoro-FastAPI.git "$kokoro"
  git -C "$kokoro" checkout -q ebd4ec9
  "$uv" pip install -q --python "$root/venvs/tts/bin/python" --no-deps -e "$kokoro"
  if [[ ! -f $kokoro/api/src/models/v1_0/kokoro-v1_0.pth ]]; then
    (cd "$kokoro" && "$root/venvs/tts/bin/python" docker/scripts/download_model.py --output api/src/models/v1_0)
  fi
  # The units run offline (HF_HUB_OFFLINE=1), so the models are downloaded here, at the revisions that the node pins.
  local config model revision pin
  for config in "$node/engine.yaml" "$node/stt.yaml"; do
    read -r model revision < <(awk '$1 == "model:" {m = $2} $1 == "revision:" {r = $2} END {print m, r}' "$config")
    [[ -n $revision ]] || { log "$config pins no revision"; exit 2; }
    "$root/venvs/engine/bin/hf" download -q "$model" --revision "$revision" >/dev/null
  done
  for pin in ${FLATSHARE_MODELS:-}; do
    "$root/venvs/engine/bin/hf" download -q "${pin%@*}" --revision "${pin#*@}" >/dev/null
  done
}

control_plane() {
  local venv
  for venv in voice:flatshare_voice bench:flatshare_bench; do
    UV_PROJECT_ENVIRONMENT=$root/venvs/${venv%%:*} "$uv" sync -q --locked --managed-python --python 3.12 \
      --extra test --project "$src/python/${venv#*:}"
  done
  HF_HUB_OFFLINE=1 "$root/venvs/voice/bin/python" -c \
    'from livekit.local_inference import init_eot; init_eot(); from livekit.plugins import silero; silero.VAD.load()'
  local livekit=1.13.10 arch
  case $(uname -m) in x86_64) arch=amd64 ;; aarch64) arch=arm64 ;; *) log "no LiveKit build for $(uname -m)"; exit 2 ;; esac
  if ! "$root/bin/livekit-server" --version 2>/dev/null | grep -q "$livekit"; then
    curl -fsSL "https://github.com/livekit/livekit/releases/download/v$livekit/livekit_${livekit}_linux_$arch.tar.gz" |
      tar -xz -C "$root/bin" livekit-server
  fi
  # A gateway that push.sh copied may not run here (another glibc). Then it is built, with the repository's toolchain.
  if ! "$root/bin/flatshare-gateway" --version >/dev/null 2>&1; then
    log "building flatshare-gateway"
    [[ -x $HOME/.cargo/bin/rustup ]] ||
      curl -fsSL https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain none --no-modify-path
    "$HOME/.cargo/bin/rustup" toolchain install "$(sed -n 's/^channel = "\(.*\)"/\1/p' "$src/rust-toolchain.toml")" \
      --profile minimal >/dev/null 2>&1
    (cd "$src" && "$HOME/.cargo/bin/cargo" build -q --release --locked -p flatshare-gateway)
    install -m 755 "$src/target/release/flatshare-gateway" "$root/bin/flatshare-gateway"
  fi
  host_py units "$node" >/dev/null
  host_py config "$node"
  # The voice worker's unit also starts what it wants: LiveKit, and the gateway through its socket unit.
  systemctl --user start flatshare-voice-worker.service ||
    log "the control plane did not start: journalctl --user -u flatshare-voice-worker (and flatshare-livekit, flatshare-gateway)"
}

preflight() { # preflight [--gpu]: ends the stage with the preflight's status
  local status=0
  host_py preflight "$node" "$@" || status=$?
  log "done ($([[ $status == 0 ]] && echo 'no check refused' || echo 'the preflight refuses: see above'))"
  exit "$status"
}

main() {
  stage=${1:-}
  [[ $stage == stage || $stage == gpu || $stage == warm ]] || { echo "usage: bootstrap.sh stage|gpu|warm" >&2; exit 2; }
  choose
  mkdir -p "$root"/{bin,venvs,vendor,data,runs/a100,results,cache} "$node"
  exec > >(tee -a "$node/bootstrap.log") 2>&1
  log "from $src ($(cat "$src/DEPLOYED" 2>/dev/null || echo 'no DEPLOYED'))"
  tools
  case $stage in
    stage)
      stage_facts
      venvs
      compilers
      audio_and_models
      control_plane
      host_py jit-check "$node" || log "FlashInfer's sampler did not build: the preflight refuses"
      preflight
      ;;
    gpu)
      nvidia-smi -L >/dev/null 2>&1 || { log "nvidia-smi shows no GPU"; exit 2; }
      local built
      built=$(cat "$root/venvs/engine/flatshare-install-path" 2>/dev/null || true)
      gpu_facts
      if [[ $(field "$node/node.json" install path) != "$built" ]]; then
        venvs
      fi
      compilers
      host_py units "$node" >/dev/null
      host_py config "$node"
      # Again if the staged build failed, or was for another compiler or compute capability.
      host_py jit-check "$node" --if-stale || true
      log "vLLM parses the node's configs"
      host_py with-engine-env "$node" "$root/venvs/engine/bin/python" "$src/deploy/profile.py" check-vllm "$node"
      preflight --gpu
      ;;
    warm)
      shell_env
      host_py warm "$node" ${FLATSHARE_WARM:+--configs "$FLATSHARE_WARM"} ||
        log "a configuration did not start: see warm.json"
      preflight --gpu
      ;;
  esac
}

[[ ${BASH_SOURCE[0]} != "$0" ]] || main "$@"
