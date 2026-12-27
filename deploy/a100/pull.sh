#!/usr/bin/env bash
# pull.sh [--once] [--every SECONDS] HOST [DIR]: copies a rented host's records to this workstation while they are made,
# into DIR (default ~/flatshare/hosts/HOST), every 120 s until stopped, or once:
#
#   results/  the campaigns' results
#   runs/     the other runs, and runs/journal/units.log: each round first exports the units' logs since the last one,
#             which would be lost with the host
#   node/     the host's facts, the rendered configurations and the preflight
#   cache/    warm.json and jit-check.json, the records of the warm starts and of the JIT check
#
# rsync copies only what changed, and nothing is deleted on either side. AIPerf's copies of the dataset
# (aiperf/inputs.json) stay on the host. A copy that fails is logged and tried again in the next round. With --once, the
# exit status is that of the last copy that failed. FLATSHARE_SSH is the ssh command, as in deploy/deploy.sh.
set -uo pipefail
usage() { echo "usage: pull.sh [--once] [--every SECONDS] HOST [DIR]" >&2; exit 2; }
once=false every=120
while [[ ${1:-} == --* ]]; do
  case $1 in
    --once) once=true ;;
    --every)
      [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || usage
      every=$2
      shift
      ;;
    *) usage ;;
  esac
  shift
done
(($# == 1 || $# == 2)) || usage
host=$1
dir=${2:-$HOME/flatshare/hosts/${host%%.*}}
ssh=${FLATSHARE_SSH:-ssh}
mkdir -p "$dir"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$dir/pull.log"; }
# Exports the units' logs since the last round. Where flatshare-svc runs the units, env.sh puts its journalctl first.
journal='mkdir -p flatshare/runs/journal && cd flatshare/runs/journal &&
  { [ ! -f ../../node/env.sh ] || . ../../node/env.sh; } &&
  since=$(cat .since 2>/dev/null || echo 0) && now=$(date +%s) &&
  journalctl --user -u flatshare-engine -u flatshare-stt -u flatshare-tts -u flatshare-gateway -u flatshare-voice-worker -u flatshare-livekit -u flatshare-voicenet     --since "@$since" --until "@$now" -o short-unix >>units.log && echo "$now" >.since'
pull() { # one round; returns the status of the last copy that failed
  local status=0 what
  $ssh "$host" "$journal" || log "pull: the units' logs from $host were not exported; next round"
  for what in results runs node; do
    if $ssh "$host" "test -d flatshare/$what"; then
      rsync -a -e "$ssh" --exclude aiperf/inputs.json "$host:flatshare/$what/" "$dir/$what/" ||
        { status=$?; log "pull: $what from $host failed (rsync exit $status); next round"; }
    fi
  done
  for what in warm.json jit-check.json; do
    if $ssh "$host" "test -f flatshare/cache/$what"; then
      mkdir -p "$dir/cache"
      rsync -a -e "$ssh" "$host:flatshare/cache/$what" "$dir/cache/" ||
        { status=$?; log "pull: cache/$what from $host failed (rsync exit $status); next round"; }
    fi
  done
  return "$status"
}
trap 'log "pull: stopped"; exit 0' INT TERM
while :; do
  pull
  status=$?
  ((status)) || log "pull: $host up to date in $dir"
  if $once; then exit "$status"; fi
  sleep "$every" &
  wait $!
done
