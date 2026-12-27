#!/usr/bin/env bash
# variant.sh use NAME|frozen [FLAG...]  run variant NAME alone (frozen: none), with FLAG... as further engine flags;
#                                       restart only what that changes
# variant.sh on|off NAME                add or remove one variant; restart the GPU units
# variant.sh measure on|off             open or close vLLM's development routes (measure/flatshare-engine.conf), which
#                                       the evaluation and the drills read; restart a running engine if that changes it
#
# A variant is a directory variants/NAME of systemd drop-ins, UNIT.conf for each GPU unit that it changes
# (variants/README.md). Each is linked as ~/.config/systemd/user/UNIT.service.d/variant-NAME.conf. FLAG... go into a
# generated drop-in there, variant-flags.conf, and win over engine.yaml and the variant's own flags. A restart takes
# about 2 minutes with warm caches.
#
# This changes only the GPU units' drop-ins. On a single host the control plane's are in the same directory, and stay.
#
# Exit status: 0 when the GPU units are active.
set -euo pipefail
action=${1:?on|off|use|measure} name=${2:?variant name}
shift 2
[[ $action == on || $action == off || $action == use || $action == measure ]] ||
  { echo "variant: action must be on, off, use or measure" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
# Link through ~/flatshare/src, the current release, wherever this runs from: a later release removes old directories.
case $here in "$HOME"/flatshare/releases/*/deploy/*) here=$HOME/flatshare/src/deploy/${here#"$HOME"/flatshare/releases/*/deploy/} ;; esac
units=$HOME/.config/systemd/user
gpu=(flatshare-engine flatshare-stt flatshare-tts)
box=(flatshare.target "${gpu[@]}")

if [[ $action == measure ]]; then
  [[ $name == on || $name == off ]] || { echo "variant: measure on or measure off" >&2; exit 2; }
  drop_in=$units/flatshare-engine.service.d/measure.conf
  if [[ $name == on && $(readlink "$drop_in" || true) != "$here/measure/flatshare-engine.conf" ]]; then
    mkdir -p "$units/flatshare-engine.service.d"
    ln -sfn "$here/measure/flatshare-engine.conf" "$drop_in"
  elif [[ $name == off && ( -e $drop_in || -L $drop_in ) ]]; then
    rm -f "$drop_in"
  else
    echo "variant: the measurement drop-in is already $name"
    exit
  fi
  systemctl --user daemon-reload
  # A stopped engine takes it at its next start. A running one restarts, and the audio servers keep running.
  if systemctl --user is-active -q flatshare-engine; then
    systemctl --user reset-failed flatshare-engine 2>/dev/null || true
    systemctl --user restart flatshare-engine
  fi
  echo "variant: the measurement drop-in is $name"
  exit
fi
[[ $action == use && $name == frozen ]] || [[ -d $here/variants/$name ]] ||
  { echo "variant: no such variant: $here/variants/$name" >&2; exit 2; }

link() { # link NAME: links NAME's drop-ins into their units
  local conf unit
  for conf in "$here/variants/$1"/*.conf; do
    unit=$(basename "$conf" .conf)
    mkdir -p "$units/$unit.service.d"
    ln -sf "$conf" "$units/$unit.service.d/variant-$1.conf"
  done
}
# The units stop restarting after 3 starts in 30 minutes (StartLimitBurst). A switch is not a crash, so clear the count.
clear_start_limits() { systemctl --user reset-failed flatshare-engine flatshare-stt flatshare-tts 2>/dev/null || true; }
# Whether every named unit is active. `systemctl is-active` with several units succeeds when any one of them is.
all_active() { local u; for u; do systemctl --user is-active -q "$u" || return 1; done; }
# Prints each GPU unit's state.
states() { systemctl --user is-active "${gpu[@]}" || true; }

if [[ $action != use ]]; then
  systemctl --user stop "${box[@]}"
  if [[ $action == on ]]; then
    link "$name"
  else
    for u in "${gpu[@]}"; do rm -f "$units/$u.service.d/variant-$name.conf"; done
  fi
  systemctl --user daemon-reload
  clear_start_limits
  systemctl --user start flatshare.target
  states
  all_active "${gpu[@]}"
  exit
fi

for flag in "$@"; do
  [[ $flag =~ ^[A-Za-z0-9._:/=,+-]+$ ]] || { echo "variant: not a plain engine flag: $flag" >&2; exit 2; }
done
flags_line="Environment=\"FLATSHARE_ENGINE_FLAGS=$*\""
# The variant drop-ins as they are (current) and as NAME and FLAG... ask for (wanted), one line each: a link with its
# target, the generated flags with their line.
current() {
  local u f
  for u in "${gpu[@]}"; do
    for f in "$units/$u.service.d"/variant-*.conf; do
      if [[ -L $f ]]; then
        echo "${f#"$units/"} -> $(readlink "$f")"
      elif [[ -e $f ]]; then
        echo "${f#"$units/"}: $(grep '^Environment=' "$f")"
      fi
    done
  done
}
wanted() {
  local conf
  if [[ $name != frozen ]]; then
    for conf in "$here/variants/$name"/*.conf; do
      echo "$(basename "$conf" .conf).service.d/variant-$name.conf -> $conf"
    done
  fi
  if (($#)); then echo "flatshare-engine.service.d/variant-flags.conf: $flags_line"; fi
}
changed=$(comm -3 <(current | sort) <(wanted "$@" | sort) | sed 's/^[[:space:]]*//; s/\.service\.d\/.*//' | sort -u)
if [[ -z $changed ]] && all_active "${gpu[@]}"; then
  echo "variant: $name $* runs already"
  exit
fi
# Restart only the engine if only its drop-ins change and the audio servers run, and else all of the units.
restart=("${box[@]}")
if [[ $changed == flatshare-engine ]] && all_active flatshare-stt flatshare-tts; then restart=(flatshare-engine); fi
systemctl --user stop "${restart[@]}"
for u in "${gpu[@]}"; do rm -f "$units/$u.service.d"/variant-*.conf; done
[[ $name == frozen ]] || link "$name"
if (($#)); then
  mkdir -p "$units/flatshare-engine.service.d"
  printf '# Generated by variant.sh use: engine flags over engine.yaml and the variant flags.\n[Service]\n%s\n' \
    "$flags_line" >"$units/flatshare-engine.service.d/variant-flags.conf"
fi
systemctl --user daemon-reload
clear_start_limits
systemctl --user start "${restart[0]}" # flatshare.target or flatshare-engine; returns once /health answers
states
all_active "${gpu[@]}"
