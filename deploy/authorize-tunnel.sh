#!/usr/bin/env bash
# authorize-tunnel.sh CLIENT GPU_NODE: lets CLIENT's tunnel keys reach GPU_NODE's three servers and nothing else.
#
# CLIENT has a key for each server, ~/.ssh/flatshare_tunnel_{engine,stt,tts}_ed25519, from deploy/cyan/bootstrap.sh.
# Each gets one entry in GPU_NODE's authorized_keys:
#
#   restrict,command="exec nc -q0 -U /run/user/UID/flatshare/NAME.sock" KEY
#
# `restrict` allows no forwarding of any kind, pty, agent, X11 or ~/.ssh/rc. Whatever the client asks for, the forced
# command runs instead, and joins the session to that server's socket. deploy/bin/flatshare-tunnel opens the sessions.
#
# An entry replaces any earlier one for its key. The entries of the keys that CLIENT used before are removed:
# flatshare_tunnel_ed25519, which forwarded ports, and lh_tunnel_*, from the project's former name.
#
# GPU_NODE's nc must be OpenBSD's, for -U and -q. FLATSHARE_SSH is the ssh command, as in deploy.sh.
set -euo pipefail
client=${1:?usage: authorize-tunnel.sh CLIENT GPU_NODE}
node=${2:?usage: authorize-tunnel.sh CLIENT GPU_NODE}
ssh=${FLATSHARE_SSH:-ssh}
# One line per key, after its socket's name: "engine ssh-ed25519 AAAA... comment". The comment is optional.
keys=""
for name in engine stt tts; do
  key=$($ssh "$client" cat ".ssh/flatshare_tunnel_${name}_ed25519.pub" 2>/dev/null || true)
  read -r _ blob _ <<<"$key"
  [[ -n ${blob:-} ]] || {
    echo "authorize-tunnel: no public key in $client's .ssh/flatshare_tunnel_${name}_ed25519.pub (deploy/cyan/bootstrap.sh)" >&2
    exit 2
  }
  keys+="$name $key"$'\n'
done
formers=$($ssh "$client" cat .ssh/flatshare_tunnel_ed25519.pub .ssh/lh_tunnel_ed25519.pub \
  .ssh/lh_tunnel_engine_ed25519.pub .ssh/lh_tunnel_stt_ed25519.pub .ssh/lh_tunnel_tts_ed25519.pub 2>/dev/null || true)
while read -r former; do
  if [[ -n $former ]]; then keys+="former $former"$'\n'; fi
done <<<"$formers"
printf '%s' "$keys" | $ssh "$node" 'nc -h 2>&1 | grep -q "^OpenBSD netcat" || {
    echo "authorize-tunnel: $(hostname)'"'"'s nc is not OpenBSD netcat, which takes -U and -q" >&2; exit 2; }
  umask 077; mkdir -p .ssh; touch .ssh/authorized_keys
  socket_dir=/run/user/$(id -u)/flatshare
  cp .ssh/authorized_keys .ssh/authorized_keys.new
  : >.ssh/authorized_keys.add
  while read -r name type blob comment; do
    { grep -vF "$type $blob" .ssh/authorized_keys.new || true; } >.ssh/authorized_keys.kept
    mv .ssh/authorized_keys.kept .ssh/authorized_keys.new
    [ "$name" = former ] && continue
    printf "restrict,command=\"exec nc -q0 -U %s/%s.sock\" %s %s%s\n" "$socket_dir" "$name" "$type" "$blob" \
      "${comment:+ $comment}" >>.ssh/authorized_keys.add
  done
  cat .ssh/authorized_keys.add >>.ssh/authorized_keys.new
  rm .ssh/authorized_keys.add
  mv .ssh/authorized_keys.new .ssh/authorized_keys
  echo "authorized: engine, stt and tts on $socket_dir ($(grep -c "^restrict,command=\"exec nc -q0 -U $socket_dir/" .ssh/authorized_keys) entries)"'
