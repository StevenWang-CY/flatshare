#!/usr/bin/env bash
# bootstrap.sh: prepares the control host. Deploy a release there first (deploy/deploy.sh): it builds the Python
# environments that this uses. It can run again, and replaces no key. It writes
#
#   ~/flatshare/bin/livekit-server                    LiveKit server 1.13.10
#   ~/.config/flatshare/livekit.env                   the API key pair of the LiveKit server and the voice worker
#   ~/.ssh/flatshare_tunnel_{engine,stt,tts}_ed25519  the tunnels' keys, one for each server of a GPU node, which
#                                                     deploy/authorize-tunnel.sh lets into each node
set -euo pipefail
root=$HOME/flatshare
for env in voice bench smg; do
  [[ -x $root/venvs/$env/bin/python ]] || {
    echo "bootstrap: no $root/venvs/$env: deploy a release first (deploy/deploy.sh), which builds the environments" >&2
    exit 2
  }
done
mkdir -p "$root"/{bin,data,runs} "$HOME/.config/flatshare" "$HOME/.ssh"

livekit=1.13.10
if ! "$root/bin/livekit-server" --version 2>/dev/null | grep -q "$livekit"; then
  curl -fsSL "https://github.com/livekit/livekit/releases/download/v$livekit/livekit_${livekit}_linux_amd64.tar.gz" |
    tar -xz -C "$root/bin" livekit-server
fi

# The worker's models come in its wheels (the end-of-turn model in livekit-local-inference, Silero's in its plugin).
# Check that they load offline, since flatshare-voice-worker.service has no route out.
HF_HUB_OFFLINE=1 "$root/venvs/voice/bin/python" -c \
  'from livekit.local_inference import init_eot; init_eot(); from livekit.plugins import silero; silero.VAD.load()'

env_file=$HOME/.config/flatshare/livekit.env
if [[ ! -f $env_file ]]; then
  (
    umask 077
    key=flatshare$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')
    secret=$(head -c 32 /dev/urandom | base64 | tr -d '/+=\n')
    printf 'LIVEKIT_KEYS="%s: %s"\nLIVEKIT_API_KEY=%s\nLIVEKIT_API_SECRET=%s\nLIVEKIT_URL=ws://127.0.0.1:17880\n' \
      "$key" "$secret" "$key" "$secret" >"$env_file"
  )
fi

for name in engine stt tts; do
  [[ -f $HOME/.ssh/flatshare_tunnel_${name}_ed25519 ]] ||
    ssh-keygen -q -t ed25519 -N '' -C "flatshare-tunnel-$name@$(hostname -s)" \
      -f "$HOME/.ssh/flatshare_tunnel_${name}_ed25519"
done
[[ -f $HOME/.config/flatshare/tunnel-phastform.env ]] ||
  echo "bootstrap: write FLATSHARE_TUNNEL_TARGET=<user>@<gpu node> to ~/.config/flatshare/tunnel-phastform.env" >&2
version() { "$root/venvs/$1/bin/python" -c 'import importlib.metadata as m, sys; print(sys.argv[1], m.version(sys.argv[1]))' "$2"; }
echo "bootstrap: $("$root/bin/livekit-server" --version)"
echo "bootstrap: voice $(version voice livekit-agents); its models load offline"
echo "bootstrap: bench $(version bench aiperf)"
echo "bootstrap: smg $(version smg smg)"
