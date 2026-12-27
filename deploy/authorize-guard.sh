#!/usr/bin/env bash
# authorize-guard.sh CLIENT GPU_NODE: lets a soak on CLIENT (flatshare-bench soak) check GPU_NODE, and do nothing else
# there. The soak stops its load while another's process holds the node's GPU, and records its units' failures.
#
# CLIENT's guard key, ~/.ssh/flatshare_guard_ed25519, is made if there is none. It gets one entry in GPU_NODE's
# authorized_keys:
#
#   restrict,command="exec flatshare/src/deploy/bin/node-report" KEY
#
# `restrict` allows no forwarding of any kind, pty, agent, X11 or ~/.ssh/rc. Whatever the client asks for, the forced
# command runs instead. The entry replaces any earlier one for the key, and no other entry changes.
#
# GPU_NODE must have a release. The soak reaches it at the target in CLIENT's ~/.config/flatshare/tunnel-GPU_NODE.env.
# FLATSHARE_SSH is the ssh command, as in deploy.sh.
set -euo pipefail
client=${1:?usage: authorize-guard.sh CLIENT GPU_NODE}
node=${2:?usage: authorize-guard.sh CLIENT GPU_NODE}
ssh=${FLATSHARE_SSH:-ssh}
key=$($ssh "$client" 'key=.ssh/flatshare_guard_ed25519
  if [ ! -f "$key" ]; then
    mkdir -p .ssh && chmod 700 .ssh
    ssh-keygen -q -t ed25519 -N "" -C "flatshare-guard@$(hostname -s)" -f "$key" </dev/null >&2
  fi
  cat "$key.pub"') || true
read -r type blob comment <<<"$key"
[[ -n ${blob:-} ]] || {
  echo "authorize-guard: no public key in $client's .ssh/flatshare_guard_ed25519.pub" >&2
  exit 2
}
printf '%s %s %s\n' "$type" "$blob" "${comment:-}" | $ssh "$node" 'read -r type blob comment
  report=flatshare/src/deploy/bin/node-report
  [ -x "$report" ] || {
    echo "authorize-guard: $(hostname -s) has no ~/$report: deploy the node first" >&2; exit 2; }
  umask 077; mkdir -p .ssh; touch .ssh/authorized_keys
  { grep -vF "$type $blob" .ssh/authorized_keys || true; } >.ssh/authorized_keys.new
  printf "restrict,command=\"exec %s\" %s %s%s\n" "$report" "$type" "$blob" "${comment:+ $comment}" \
    >>.ssh/authorized_keys.new
  mv .ssh/authorized_keys.new .ssh/authorized_keys
  echo "authorized: the guard key reads what a soak reads of $(hostname -s) and nothing else"'
