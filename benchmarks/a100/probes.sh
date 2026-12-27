#!/usr/bin/env bash
# probes.sh BLOCK [--cap TOKENS]: one block of probes on the engine alone, on the host rendered at ~/flatshare/node
# (FLATSHARE_NODE_DIR names another). Each run is one text file in ~/flatshare/runs/a100/blockN, renamed from .partial
# once the probe has exited 0. A run already there is skipped, so a block that stopped resumes.
#   1  tuned vLLM at the RTX 5060 Ti's step cap: what a prompt costs (flatshare-bench tiers), kv x3, prefill x3, tail x2
#   2  vLLM's default step of 2,048 tokens: kv x3, tail x2; then --cap (1,536) with half of it as the prefill
#      threshold: kv x1, tail x2, named by both (stock1536-768-*)
#   3  both rules with a 48-token window: kv x3, prefill x3, tail x2
set -euo pipefail
usage() { echo "usage: probes.sh 1|2|3 [--cap TOKENS]" >&2; exit 2; }
block=${1:-}
[[ $block == 1 || $block == 2 || $block == 3 ]] || usage
shift
cap=1536
while (($#)); do
  case $1 in
    --cap)
      [[ ${2:-} =~ ^[1-9][0-9]*$ ]] && ((${2} % 256 == 0)) || { echo "probes: --cap is a multiple of 256" >&2; exit 2; }
      cap=$2
      shift
      ;;
    *) usage ;;
  esac
  shift
done
root=$HOME/flatshare
src=$(cd "$(dirname "$0")/../.." && pwd)
node=${FLATSHARE_NODE_DIR:-$root/node}
out=$root/runs/a100/block$block
probes=$src/python/flatshare_vllm/scripts
python=$root/venvs/engine/bin/python
mkdir -p "$out"
# shellcheck source=/dev/null
[[ ! -f $node/env.sh ]] || source "$node/env.sh"
sock=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/flatshare/engine.sock # the engine's own socket (flatshare-engine.service)
engine=unix:$sock
log() { echo "[$(date -u +%FT%TZ)] probes $block: $*" | tee -a "$out/probes.log"; }

use() { # use VARIANT [FLAG...]: the engine for the runs that follow
  log "engine: $*"
  bash "$node/variant.sh" use "$@" 2>&1 | tee -a "$out/probes.log"
}
probe() { # probe NAME PROGRAM ARG...: one run of probe.py or tail.py into NAME.txt
  local name=$1 program=$2
  shift 2
  if [[ -f $out/$name.txt ]]; then
    log "$name: done before"
    return
  fi
  log "$name: $program $*"
  "$python" "$probes/$program" "$engine" "$@" >"$out/$name.partial" 2>&1 || {
    log "$name: failed (its output stays in $name.partial)"
    exit 1
  }
  mv "$out/$name.partial" "$out/$name.txt"
  tail -1 "$out/$name.txt" | sed "s/^/  /" | tee -a "$out/probes.log"
}
tiers() { # tiers NAME: E0's cells on the running engine
  if [[ -f $out/$1/summary.json ]]; then
    log "$1: done before"
    return
  fi
  rm -rf "$out/$1"
  local model
  model=$(curl -fsS -m 10 --unix-socket "$sock" http://localhost/v1/models |
    "$python" -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')
  log "$1: flatshare-bench tiers --reps 3 ($model)"
  "$root/venvs/bench/bin/flatshare-bench" tiers --url "$engine" --model "$model" --reps 3 --out "$out/$1" 2>&1 |
    tail -3 | tee -a "$out/probes.log"
  [[ -f $out/$1/summary.json ]] || { log "$1: no summary.json"; exit 1; }
}
runs() { # runs PREFIX CASE COUNT [ARG...]
  local prefix=$1 case=$2 count=$3 i
  shift 3
  for ((i = 1; i <= count; i++)); do
    case $case in
      tail) probe "$prefix-tail-$i" tail.py 240 pool fresh --reply 40 "$@" ;;
      *) probe "$prefix-$case-$i" probe.py "$case" "$@" ;;
    esac
  done
}

case $block in
  1)
    use frozen
    tiers frozen-e0
    runs frozen kv 3
    runs frozen prefill 3
    runs frozen tail 2
    ;;
  2)
    use frozen --max-num-batched-tokens 2048 --long-prefill-token-threshold 0
    runs stock2048 kv 3
    runs stock2048 tail 2
    use frozen --max-num-batched-tokens "$cap" --long-prefill-token-threshold $((cap / 2))
    runs "stock$cap-$((cap / 2))" kv 1
    runs "stock$cap-$((cap / 2))" tail 2
    ;;
  3)
    use make-room --additional-config.make_room.reserve_tokens 0 --additional-config.make_room.budget_cap_tokens 48
    runs pr kv 3
    runs pr prefill 3
    runs pr tail 2
    ;;
esac
log "block $block complete"
