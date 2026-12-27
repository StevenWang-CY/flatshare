#!/usr/bin/env bash
# install.sh: links the control host's units into the user manager and enables them at boot, and makes the gateway's
# cache-salt secret and metrics key where there are none. Each release runs it. Lingering must be on (`loginctl
# enable-linger`), or the user manager stops with the last SSH session.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# Link through ~/flatshare/src, the current release, wherever this runs from: a later release removes old directories.
case $here in "$HOME"/flatshare/releases/*/deploy/*) here=$HOME/flatshare/src/deploy/${here#"$HOME"/flatshare/releases/*/deploy/} ;; esac
units=$HOME/.config/systemd/user
mkdir -p "$units"
ln -sf "$here"/systemd/* "$units/"
# private FILE: writes 32 random bytes in hex to FILE, mode 600, unless it exists.
private() {
  [[ -f $1 ]] && return
  mkdir -p "$(dirname "$1")"
  (umask 077 && od -An -N32 -tx1 /dev/urandom | tr -d ' \n' >"$1.new" && echo >>"$1.new")
  mv "$1.new" "$1"
}
# gateway.toml's cache_salt_secret_file. Never replace it: a new secret changes every tenant's salt, and each loses its
# prefix cache.
private "$HOME/.config/flatshare/cache-salt-secret"
# gateway.toml's metrics_key_file: what Prometheus sends for GET /metrics on the gateway's TCP listener.
private "$HOME/.config/flatshare/metrics-key"
# Remove the links to units that the repository no longer has. One that still runs does so until the next reboot, unless
# it is stopped by hand. Disabling a linked unit may remove its link before rm does.
for link in "$units"/*; do
  [[ -L $link && ! -e $link && $(readlink "$link") == "$here"/systemd/* ]] || continue
  systemctl --user disable -q "$(basename "$link")" 2>/dev/null || true
  rm -f "$link"
done
systemctl --user daemon-reload
# Enable the tunnels that the gateway needs, so that a reboot brings them back: phastform's, and each node's whose
# sockets (NODE-engine.sock, NODE-stt.sock and NODE-tts.sock in %t/flatshare) gateway.toml names as an upstream, stt or
# tts at its top or in a [[nodes]] table. Another tunnel, such as one set up for an evaluation, is left as it is.
tunnels=(flatshare-tunnel@phastform.service)
gateway_toml=$HOME/.config/flatshare/gateway.toml
if [[ -f $gateway_toml ]]; then
  while read -r address; do
    [[ $address =~ ^unix:/.*/flatshare/([^/]+)-(engine|stt|tts)\.sock$ ]] || continue
    node=${BASH_REMATCH[1]}
    [[ " ${tunnels[*]} " == *" flatshare-tunnel@$node.service "* ]] && continue
    if [[ -e $HOME/.config/flatshare/tunnel-$node.env ]]; then
      tunnels+=("flatshare-tunnel@$node.service")
    else
      echo "install: gateway.toml reaches $node's tunnel, which has no target" \
        "(~/.config/flatshare/tunnel-$node.env): the gateway finds $node unhealthy (ops/RUNBOOK.md, Two GPU nodes)"
    fi
  done < <(awk '
    BEGIN { reached = 1 }
    /^[[:space:]]*\[/ { reached = /^[[:space:]]*\[\[[[:space:]]*nodes[[:space:]]*\]\]/; next }
    reached && /^[[:space:]]*(upstream|stt|tts)[[:space:]]*=/ && match($0, /"[^"]*"/) {
      print substr($0, RSTART + 1, RLENGTH - 2)
    }' "$gateway_toml")
fi
systemctl --user enable -q flatshare-voicenet.service flatshare-livekit.service "${tunnels[@]}" \
  flatshare-voice-worker.service
# The binary comes with the release, which checked its version. Where this runs without a release, only warn.
gateway=$HOME/flatshare/bin/flatshare-gateway
wanted=$(sed -n '/^\[workspace\.package\]/,/^\[/ s/^version *= *"\([^"]*\)".*/\1/p' "$here/../../Cargo.toml")
built=missing
if [[ -e $gateway ]]; then
  version=$("$gateway" --version 2>/dev/null | awk '{print $2}') || true
  built=${version:+version $version}
  built=${built:-not runnable}
fi
if [[ $built != "version $wanted" ]]; then
  echo "install: ~/flatshare/bin/flatshare-gateway is $built, the source version $wanted: release this commit with" \
    "its gateway as ops/RUNBOOK.md's Deploy says" >&2
fi
loginctl show-user "$(id -un)" --property=Linger
