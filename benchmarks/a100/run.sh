#!/usr/bin/env bash
# run.sh [--until HH:MM] [--cap TOKENS] [--estimate BLOCK=MINUTES]... [BLOCK...]: the main comparison on a rented host,
# block by block. A finished block leaves blocks/BLOCK.done and is skipped, so a second run resumes, and a stop anywhere
# leaves whole comparisons. Started from an SSH session, it outlives the session:
#   nohup setsid bash ~/flatshare/src/benchmarks/a100/run.sh >>~/flatshare/runs/a100/run.log 2>&1 </dev/null &
#
#   0        prepare: bootstrap.sh gpu and warm, the smoke test, and one call of two turns through LiveKit
#   1-3      the probes on the engine alone (probes.sh; --cap is block 2's step cap)
#   4-8      rounds 1 to 5: the calls alone, tuned vLLM, and both rules
#   9        stop the GPU units; deploy/a100/pull.sh copies the records
#   long-steps  tuned vLLM and both rules at 2,048-token steps, on the samples of rounds 1 and 2
#
# Without BLOCK it runs 0 to 9. --until (UTC) starts no block that its estimate says would end later, and hands the
# deadline to each campaign, which then starts no point that would. --estimate replaces a block's estimate.
set -euo pipefail
usage() { echo "usage: run.sh [--until HH:MM] [--cap TOKENS] [--estimate BLOCK=MINUTES]... [BLOCK...]" >&2; exit 2; }
until="" cap=1536 estimates=""
while [[ ${1:-} == --* ]]; do
  case $1 in
    --until)
      [[ ${2:-} =~ ^([01][0-9]|2[0-3]):([0-5][0-9])$ ]] || usage
      until=$2
      ;;
    --cap)
      [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || usage
      cap=$2
      ;;
    --estimate)
      [[ ${2:-} =~ ^([0-9]|long-steps)=[1-9][0-9]*$ ]] || usage
      estimates+=" $2"
      ;;
    *) usage ;;
  esac
  shift 2
done
blocks=("$@")
((${#blocks[@]})) || blocks=(0 1 2 3 4 5 6 7 8 9)
root=$HOME/flatshare
src=$(cd "$(dirname "$0")/../.." && pwd)
here=$src/benchmarks/a100
node=$root/node
runs=$root/runs/a100
mkdir -p "$runs/blocks"
log() { echo "[$(date -u +%FT%TZ)] run: $*" | tee -a "$runs/blocks.log"; }
deadline=""
if [[ -n $until ]]; then
  now=$(date -u +%s)
  deadline=$((now - now % 86400 + 10#${until%:*} * 3600 + 10#${until#*:} * 60))
  ((deadline > now)) || deadline=$((deadline + 86400))
fi

# Each block's estimate, in minutes, for --until (block 0 assumes staging did not warm the caches), or the last
# --estimate given for the block.
minutes() {
  local pair given=""
  for pair in $estimates; do
    [[ ${pair%%=*} != "$1" ]] || given=${pair#*=}
  done
  if [[ -n $given ]]; then
    echo "$given"
    return
  fi
  case $1 in
    0) echo 44 ;; 1) echo 25 ;; 2) echo 26 ;; 3) echo 17 ;; 4) echo 29 ;; 5 | 6 | 7 | 8) echo 28 ;; 9) echo 10 ;;
    long-steps) echo 52 ;; *) echo 0 ;;
  esac
}

points_done() { # points_done CAMPAIGN ROUND: whether every point of the campaign file, as campaign.sh reads it, is complete
  local name points point
  name=$(basename "$1" .campaign)-r$2
  points=$(bash "$src/benchmarks/e2/campaign.sh" --points "$1") || return 1
  while IFS= read -r point; do
    grep -qs '"status": "complete"' "$root/runs/e2/$name/$point/run.json" || return 1
  done <<<"$points"
}

campaign() { # campaign NAME ROUND: a round of it on this host, as campaign.sh --local runs it
  local file=$here/campaigns/$1.campaign name=$1-r$2 status=0
  # The run's one deadline, as an epoch: a campaign that ends after HH:MM hands the next none 24 hours away.
  (cd "$HOME" && FLATSHARE_NODE_DIR=flatshare/node bash "$src/benchmarks/e2/campaign.sh" --local --round "$2" \
    ${deadline:+--until-epoch "$deadline"} "$file") || status=$?
  points_done "$file" "$2" && return 0
  # campaign.sh exits 0 with points left only where --until stopped it; any other status is a failure.
  if [[ -n $deadline && $status == 0 ]]; then
    log "$name stopped before its deadline ($until UTC) with points left"
    exit 0
  fi
  log "$name did not complete (campaign.sh exit status $status)"
  exit 1
}

call() { # one 2-turn call through LiveKit, as an E2 point's callers make theirs
  local cores
  cores=$(sed -n 's/^caller_cores = "\(.*\)"$/\1/p' "$HOME/.config/flatshare/e2-host.toml")
  rm -rf "$runs/block0/call"
  (
    set -a
    # shellcheck source=/dev/null
    . "$HOME/.config/flatshare/livekit.env"
    set +a
    taskset -c "$cores" "$src/deploy/bin/in-voicenet" "$root/venvs/voice/bin/flatshare-voice" bots \
      --corpus "$root/data/callers" --callers 1 --turns 2 --out "$runs/block0/call"
  )
}

block() { # block NAME: run one block unless it is done
  local name=$1 need
  if [[ -f $runs/blocks/$name.done ]]; then
    log "block $name: done ($(cat "$runs/blocks/$name.done"))"
    return
  fi
  need=$(minutes "$name")
  if [[ -n $deadline ]] && (($(date -u +%s) + need * 60 > deadline)); then
    log "block $name: about $need minutes would end after $until UTC; stopping before it"
    exit 0
  fi
  log "block $name: start"
  # shellcheck source=/dev/null
  [[ ! -f $node/env.sh ]] || source "$node/env.sh"
  case $name in
    0)
      bash "$src/deploy/a100/bootstrap.sh" gpu
      # Staging may have warmed every compile configuration already (bootstrap.sh warm before the billed clock).
      if "$root/venvs/bench/bin/python" "$src/deploy/a100/host.py" warmed "$node" >/dev/null 2>&1; then
        log "block 0: every compile configuration warm already (cache/warm.json)"
      else
        bash "$src/deploy/a100/bootstrap.sh" warm
      fi
      mkdir -p "$runs/block0"
      bash "$node/variant.sh" use frozen
      bash "$src/deploy/phastform/smoke.sh" | tee "$runs/block0/smoke.txt"
      call | tee "$runs/block0/call.txt"
      ;;
    1 | 3) bash "$here/probes.sh" "$name" ;;
    2) bash "$here/probes.sh" 2 --cap "$cap" ;;
    4 | 5 | 6 | 7 | 8) campaign main $((name - 3)) ;;
    9) systemctl --user stop flatshare.target flatshare-engine flatshare-stt flatshare-tts ;;
    long-steps) for n in 1 2; do campaign long-steps "$n"; done ;;
    *) log "no block $name"; exit 2 ;;
  esac
  date -u +%FT%TZ >"$runs/blocks/$name.done"
  log "block $name: done"
}

log "blocks ${blocks[*]}${until:+, until $until UTC}${estimates:+, estimates$estimates}"
# The control plane (the voice worker, LiveKit in the voice plane, the gateway), which a reboot leaves down (nothing
# starts it at boot: flatshare-svc is no boot-time service, and the units are not enabled): block 0's call and every E2
# point need it, and starting it where it runs is nothing.
# shellcheck source=/dev/null
[[ ! -f $node/env.sh ]] || source "$node/env.sh"
systemctl --user start flatshare-voice-worker.service ||
  { log "the control plane did not start: journalctl --user -u flatshare-voice-worker (and flatshare-livekit, flatshare-gateway)"; exit 1; }
for name in "${blocks[@]}"; do
  block "$name"
done
log "complete: ${blocks[*]}"
