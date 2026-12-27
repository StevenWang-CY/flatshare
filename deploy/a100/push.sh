#!/usr/bin/env bash
# push.sh HOST: copies to a rented host what its setup and its campaign read from this workstation:
#
#   ~/flatshare/src   this working tree, and in DEPLOYED its commit, which run records name
#   ~/flatshare/data  the corpora and the callers' audio: weka-x32, weka-x32-long and callers in FLATSHARE_DATA (default
#                     ~/flatshare/data)
#   ~/flatshare/bin   FLATSHARE_GATEWAY_BIN, if set: a flatshare-gateway to use if it runs there. Otherwise bootstrap.sh
#                     builds one.
#
# Run again, it copies only what changed. FLATSHARE_SSH is the ssh command, as in deploy/deploy.sh. Then, on the host:
#
#   bash flatshare/src/deploy/a100/bootstrap.sh stage
set -euo pipefail
host=${1:?usage: push.sh HOST}
repo=$(cd "$(dirname "$0")/../.." && pwd)
ssh=${FLATSHARE_SSH:-ssh}
data=${FLATSHARE_DATA:-$HOME/flatshare/data}
for name in weka-x32 weka-x32-long callers; do
  [[ -d $data/$name ]] ||
    { echo "push: no $data/$name (FLATSHARE_DATA names the directory that holds it)" >&2; exit 2; }
done
$ssh "$host" mkdir -p flatshare/src flatshare/data flatshare/bin
rsync -a --delete -e "$ssh" --exclude .git --exclude .claude --exclude target --exclude __pycache__ --exclude '*.egg-info' \
  --exclude .venv --exclude .pytest_cache --exclude .ruff_cache "$repo/" "$host:flatshare/src/"
rev=$(git -C "$repo" describe --always --dirty 2>/dev/null || echo unknown)
$ssh "$host" "echo $rev >flatshare/src/DEPLOYED"
# -L copies the files that links name: weka-x32-long has absolute links into this workstation's weka-x32.
for name in weka-x32 weka-x32-long callers; do
  rsync -aL -e "$ssh" "$data/$name" "$host:flatshare/data/"
done
if [[ -n ${FLATSHARE_GATEWAY_BIN:-} ]]; then
  rsync -a -e "$ssh" "$FLATSHARE_GATEWAY_BIN" "$host:flatshare/bin/flatshare-gateway"
fi
echo "push: $host has the source at $rev and the data; next, on it: bash flatshare/src/deploy/a100/bootstrap.sh stage"
