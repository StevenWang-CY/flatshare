#!/usr/bin/env bash
# campaign.sh [OPTIONS] CAMPAIGN: measure the configurations that a campaign file lists, one after another, from a
# workstation with SSH to the hosts.
#
# Each line of the file is the path of an arm file, from where the campaign is, and makes a run of the same name. `#`
# starts a comment.
#
# For each run that is not complete yet, it switches the GPU node to the arm's engine (variant.sh), measures it on the
# control host (flatshare-bench e2 run) while the GPU's clocks go to gpu.csv, and fetches the run's directory. At the
# end it writes the campaign's report and puts the control host back (flatshare-bench e2 reset). The first failure
# stops it; start it again to go on where it stopped. When a run may still be going on the control host, because the
# connection was lost, it leaves both hosts as they are.
#
# Options:
#   --round N            replay the agents' sample 10+N to every configuration, and keep the runs in NAME-rN; an even
#                        round measures the list from its end, so that no configuration always comes first
#   --dry-run            check every arm file, and list the runs with their engines
#   --points             print the runs' names, and reach no host
#   --pause              stop the GPU node's units at the end
#   --local              run on a single host, which is both the control host and the GPU node (deploy/a100/README.md)
#   --until HH:MM        start no run that would end after this time (UTC, tomorrow's once it has passed)
#   --until-epoch N      the same, in seconds since 1970
#
# Environment:
#   FLATSHARE_SSH         the ssh command for the hosts (ssh)
#   FLATSHARE_CYAN        the control host's SSH name (cyan)
#   FLATSHARE_GPU         the GPU node's SSH name (phastform); a record names the node by its first label
#   FLATSHARE_E2_RESULTS  where the runs go, in a directory for each campaign (~/flatshare/runs/e2; with --local
#                         ~/flatshare/results/e2)
#   FLATSHARE_PROFILE     the GPU node's hardware profile, when not the one of the control host's settings
#   FLATSHARE_NODE_DIR    the directory of the node's variant.sh, under its home (flatshare/src/deploy/phastform)
set -euo pipefail

usage() {
  echo "usage: campaign.sh [--round N] [--dry-run] [--pause] [--local] [--until HH:MM | --until-epoch SECONDS] CAMPAIGN" >&2
  echo "       campaign.sh --points CAMPAIGN" >&2
  exit 2
}
refuse() { echo "campaign: $*" >&2; exit 2; }

dry_run=false pause=false local=false until="" until_epoch="" list=false round=""
while [[ ${1:-} == --* ]]; do
  case $1 in
    --dry-run) dry_run=true ;;
    --points) list=true ;;
    --pause) pause=true ;;
    --local) local=true ;;
    --round)
      [[ ${2:-} =~ ^[1-9][0-9]?$ ]] || usage
      round=$2
      shift
      ;;
    --until)
      [[ ${2:-} =~ ^([01][0-9]|2[0-3]):([0-5][0-9])$ ]] || usage
      until=$2
      shift
      ;;
    --until-epoch)
      [[ ${2:-} =~ ^[0-9]+$ ]] || usage
      until_epoch=$2
      shift
      ;;
    *) usage ;;
  esac
  shift
done
(($# == 1)) || usage
[[ -f $1 ]] || refuse "no such file: $1"
[[ -z $until || -z $until_epoch ]] || refuse "--until or --until-epoch, not both"

name=$(basename "$1" .campaign)${round:+-r$round}
if $local; then
  ssh=$(cd "$(dirname "$0")/../../deploy/bin" && pwd)/flatshare-local
  control=localhost gpu=localhost
  results=${FLATSHARE_E2_RESULTS:-$HOME/flatshare/results/e2}/$name # beside the runs, not over them
else
  ssh=${FLATSHARE_SSH:-ssh}
  control=${FLATSHARE_CYAN:-cyan} gpu=${FLATSHARE_GPU:-phastform}
  results=${FLATSHARE_E2_RESULTS:-$HOME/flatshare/runs/e2}/$name
fi
[[ $gpu != *[,[:space:]]* ]] || refuse "FLATSHARE_GPU names the GPU node's host, one: '$gpu'"
node=${gpu%%.*}
node_dir=${FLATSHARE_NODE_DIR:-flatshare/src/deploy/phastform}
[[ $node_dir =~ ^[A-Za-z0-9._/-]+$ && $node_dir != /* ]] ||
  refuse "FLATSHARE_NODE_DIR is a directory under the GPU node's home: '$node_dir'"
profile=${FLATSHARE_PROFILE:-}
[[ -z $profile || $profile =~ ^[a-z0-9][a-z0-9.-]*$ ]] || refuse "FLATSHARE_PROFILE is a profile's name: '$profile'"
# On the control host, under its home, as every path given to ssh here:
runs=flatshare/runs/e2/$name
bench=flatshare/venvs/bench/bin/flatshare-bench
lock=flatshare/runs/.flatshare-bench-e2.lock

if $list; then
  log() { echo "$*" >&2; }
else
  mkdir -p "$results"
  log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$results/campaign.log"; }
fi
keep() { tee -a "$results/campaign.log"; } # a command's output, printed and logged
die() { log "campaign: $*"; exit 1; }

# The campaign file's arm files and the runs' names, in the order they are measured.
arms=() points=()
read_campaign() { # read_campaign FILE
  local here line point seen
  here=$(cd "$(dirname "$1")" && pwd)
  while read -r line || [[ -n $line ]]; do
    line=${line%%#*}
    line=${line%"${line##*[![:space:]]}"}
    [[ -n $line ]] || continue
    [[ -f $here/$line ]] || die "$1 names $line, which is not a file"
    point=$(basename "$line" .toml)
    for seen in ${points[@]+"${points[@]}"}; do
      [[ $seen != "$point" ]] || die "$1 names two points $point"
    done
    if [[ -z $round ]] || ((round % 2)); then
      arms+=("$here/$line") points+=("$point")
    else
      arms=("$here/$line" ${arms[@]+"${arms[@]}"}) points=("$point" ${points[@]+"${points[@]}"})
    fi
  done <"$1"
  ((${#points[@]})) || die "$1 names no point"
}
read_campaign "$1"
if $list; then
  printf '%s\n' "${points[@]}"
  exit 0
fi

deadline=$until_epoch
if [[ -n $until ]]; then
  now=$(date -u +%s)
  deadline=$((now - now % 86400 + 10#${until%:*} * 3600 + 10#${until#*:} * 60))
  ((deadline > now)) || deadline=$((deadline + 86400))
elif [[ -n $deadline ]]; then
  until=$(date -u -d "@$deadline" +%H:%M 2>/dev/null || date -u -r "$deadline" +%H:%M) # GNU date, else BSD's
fi

count="${#points[@]} point"
((${#points[@]} == 1)) || count+=s
# The arm files' commit: that of their checkout, or on a copied tree the one that deploy.sh wrote into its DEPLOYED.
at=$(git -C "$(dirname "$1")" describe --always --dirty 2>/dev/null ||
  head -n 1 "$(dirname "$0")/../../DEPLOYED" 2>/dev/null || true)
sample=""
[[ -z $round ]] || sample=", the agents' sample $((10 + round))"
log "campaign $name: $count, arm files at ${at:-?}$sample${deadline:+, until $until UTC (epoch $deadline)}"

complete() { # complete POINT: the command that tells whether the run is complete, by its run.json
  echo "grep -qs '\"status\": \"complete\"' $runs/$1/run.json"
}
lost="lost the connection to the control host"

# Copy the arm files to the control host, where flatshare-bench reads them, and check each one there.
$ssh "$control" mkdir -p "$runs/arms"
rsync -a -e "$ssh" "${arms[@]}" "$control:$runs/arms/"
engines=()
for point in "${points[@]}"; do
  status=0
  answer=$($ssh "$control" "$bench e2 engine $runs/arms/$point.toml &&
    { $(complete "$point") && echo complete || echo pending; }") || status=$?
  ((status != 255)) || die "$point: $lost (ssh exit status 255)"
  ((status == 0)) || die "$point: its arm file does not load (above)"
  engines+=("${answer%%$'\n'*}")
  log "$point: ${answer#*$'\n'}, engine ${answer%%$'\n'*}"
done
if $dry_run; then exit 0; fi

# The end of the campaign, however it comes.
switched=false # whether the GPU node, and maybe the control host, were changed
busy=false     # whether a run may still be going on the control host, which a reset or a pause would spoil
restored=false
sampler=""
restore() { # put the control host back and, with --pause, stop the GPU node's units
  restored=true
  $ssh "$control" "$bench e2 reset" 2>&1 | keep || { log "campaign: flatshare-bench e2 reset failed"; return 1; }
  if $pause; then
    # Naming the units makes systemctl wait until they have stopped; for the target alone it returns at once.
    $ssh "$gpu" systemctl --user stop flatshare.target flatshare-engine flatshare-stt flatshare-tts ||
      { log "campaign: the units of $node did not stop"; return 1; }
    log "$node is paused; start it again with systemctl --user start flatshare.target"
  fi
}
finish() {
  local status=$?
  [[ -z $sampler ]] || kill "$sampler" 2>/dev/null || true
  if $switched && $busy; then
    log "campaign: both hosts stay as they are: a point may still be running on the control host"
  elif $switched && ! $restored; then
    restore || true
  fi
  exit "$status"
}
trap finish EXIT

fetch() { # fetch POINT: copy its run directory here, without AIPerf's copy of the dataset
  rsync -a --delete -e "$ssh" --exclude aiperf/inputs.json "$control:$runs/$1/" "$results/$1/"
}

# The GPU's clocks, temperature and power once a second, since a consumer card's clock follows its temperature. On a
# host that lends one of its GPUs (FLATSHARE_GPU_ID in its env.sh) only that one, named in the file's first line.
gpu_query=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active,name,uuid
sample_gpu() { # sample_gpu POINT
  $ssh "$gpu" "if [ -n \"\${FLATSHARE_GPU_ID:-}\" ]; then echo \"# gpu \$FLATSHARE_GPU_ID\"; fi
    exec env TZ=UTC stdbuf -oL nvidia-smi \${FLATSHARE_GPU_ID:+-i \"\$FLATSHARE_GPU_ID\"} --query-gpu=$gpu_query --format=csv,noheader -l 1" \
    >"$results/$1.gpu.csv" 2>>"$results/campaign.log" &
  sampler=$!
}
stop_gpu() { # stop_gpu POINT: end the samples, and put them into the run's directory on the control host
  local point=${1:?}
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
  sampler=""
  if $ssh "$control" "cat >$runs/$point/gpu.csv" <"$results/$point.gpu.csv"; then
    rm "${results:?}/${point:?}.gpu.csv"
  else
    log "$point: the samples of $node's GPU stay in $results/$point.gpu.csv"
  fi
}

# How long a run takes, for --until: the longest of its kind here so far (durations.tsv has a line for each run and
# each switch of the engine, KIND SECONDS), or before one has run, what it takes on the reference host.
durations=$(dirname "$results")/durations.tsv
kind() { # kind ARM: agents:SESSIONS, or voice without agents
  awk '/^\[/ { table = $0 }
    table == "[agents]" && sub(/^sessions *= */, "") { sessions = $0 + 0 }
    END { print sessions ? "agents:" sessions : "voice" }' "$1"
}
minutes() { # minutes KIND DEFAULT: in whole minutes, rounded up
  local longest
  longest=$(awk -v kind="$1" '$1 == kind && $2 + 0 > longest { longest = $2 + 0 }
    END { if (longest) print int((longest + 59) / 60) }' "$durations" 2>/dev/null || true)
  echo "${longest:-$2}"
}
need() { # need ARM SWITCHING: the minutes until the run would end
  local kind m
  kind=$(kind "$1")
  if [[ $kind == voice ]]; then m=$(minutes "$kind" 7); else m=$(minutes "$kind" 13); fi
  if $2; then m=$((m + $(minutes switch 2))); fi
  echo "$m"
}

switch_engine() { # switch_engine POINT ENGINE: with the measurement drop-in, whose routes e2 run reads
  local variant="bash $node_dir/variant.sh"
  log "$1: $node runs $2"
  $ssh "$gpu" "$variant measure on && $variant use $2" 2>&1 | keep ||
    die "$1: $node did not start $2 (journalctl there)"
}

measure() { # measure POINT ARM
  local deployed options started status=0
  deployed=$($ssh "$gpu" cat flatshare/src/DEPLOYED 2>/dev/null) || deployed=""
  [[ $deployed =~ ^[A-Za-z0-9._+-]+$ ]] || deployed=""
  log "$1: $node has ${deployed:-no DEPLOYED}"
  options="--node $node${round:+ --agents-seed $((10 + round))}"
  options+=" --gpu-source $node=$deployed${profile:+ --profile $profile}"
  log "$1: measuring"
  started=$(date -u +%s)
  sample_gpu "$1"
  $ssh "$control" "$bench e2 run $runs/arms/$1.toml --out $runs/$1 $options" 2>&1 | keep || status=$?
  stop_gpu "$1"
  if ((status == 255)); then
    busy=true
    die "$1: $lost; the point may still be running there"
  elif ((status)); then
    fetch "$1" || true
    die "$1 failed (exit status $status); its run directory is $results/$1"
  fi
  fetch "$1"
  echo "$(kind "$2") $(($(date -u +%s) - started))" >>"$durations"
}

previous=""
for i in "${!points[@]}"; do
  point=${points[$i]} engine=${engines[$i]} status=0
  $ssh "$control" "$(complete "$point")" || status=$?
  if ((status == 255)); then
    busy=true
    die "$point: $lost (ssh exit status 255)"
  elif ((status == 0)); then
    ran_on=$($ssh "$control" "python3 -c 'import json; print(json.load(open(\"$runs/$point/run.json\")).get(\"node\") or \"\")'") ||
      ran_on=""
    [[ -z $ran_on || $ran_on == "$node" ]] ||
      die "$point is complete in $runs, measured on $ran_on: this campaign measures on $node, whose points need run directories of their own (a campaign file of another name)"
    fetch "$point"
    previous=$engine
    continue
  fi
  switching=true
  [[ $engine != "$previous" ]] || switching=false
  previous=$engine
  if [[ -n $deadline ]]; then
    m=$(need "${arms[$i]}" $switching)
    if (($(date -u +%s) + m * 60 > deadline)); then
      log "$point: $m minutes would end after $until UTC; stopping before it (--until)"
      break
    fi
  fi
  # A run whose ssh session dropped may still be going, and switching the engine would spoil it.
  status=0
  $ssh "$control" flock -n $lock true || status=$?
  if ((status)); then
    busy=true
    ((status != 255)) || die "$point: $lost (ssh exit status 255)"
    die "a point is still running on the control host (its pid is in $lock); run again once it ends"
  fi
  switched=true
  began=$(date -u +%s)
  switch_engine "$point" "$engine"
  if $switching; then echo "switch $(($(date -u +%s) - began))" >>"$durations"; fi
  measure "$point" "${arms[$i]}"
done

log "the frontier of $name"
$ssh "$control" "$bench e2 report ${points[*]/#/$runs/} --out $runs/report" 2>&1 | keep ||
  die "flatshare-bench e2 report failed"
rsync -a --delete -e "$ssh" "$control:$runs/report/" "$results/report/"
restore || exit 1
log "done: $results/report/frontier.md"
