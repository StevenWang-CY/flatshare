#!/usr/bin/env bash
# deploy.sh: releases this repository's commit to a host, switches it back to an earlier release, or lists its releases.
#
#   deploy.sh HOST [--gateway FILE] [--no-switch] [--drain-timeout S] [--force] [--settle S] [--keep N]
#   deploy.sh HOST --rollback [--to ID] [--drain-timeout S] [--force] [--settle S] [--keep N]
#   deploy.sh HOST --status
#
# deploy/bin/flatshare-release does the steps on HOST, and `flatshare-release deploy --help` explains the options. A
# release that fails is undone. See ops/RUNBOOK.md#deploy.
#
# HOST is an SSH host name or alias. Its first label is the host's directory under deploy/: phastform and
# phastform.example.org both release deploy/phastform/.
#
# A release holds HEAD's commit and nothing else (git archive), so a tree with uncommitted changes is refused. DEPLOYED
# in it has the commit's `git describe`, which run records name. A host that runs the gateway also gets its binary:
# FILE, which deploy/build-gateway.sh built from this commit, or without it the binary that HOST runs, if the crates are
# the same.
#
# FLATSHARE_SSH is the ssh command for your hosts, e.g. FLATSHARE_SSH="ssh -F $HOME/.ssh/flatshare_config".
set -euo pipefail
host=${1:?usage: deploy.sh HOST [--gateway FILE] [--no-switch] [--rollback [--to ID]] [--status] [...]}
shift
name=${host%%.*}
repo=$(cd "$(dirname "$0")/.." && pwd)
ssh=${FLATSHARE_SSH:-ssh}
[[ -d $repo/deploy/$name ]] || { echo "deploy: no deploy/$name directory" >&2; exit 2; }
tool="python3 flatshare/src/deploy/bin/flatshare-release" # HOST's current release's
gateway="" mode=deploy pass=()
while (($#)); do
  case $1 in
    --gateway) gateway=${2:?--gateway FILE}; shift ;;
    --rollback) mode=rollback ;;
    --status) mode=status ;;
    --no-switch | --force) pass+=("$1") ;;
    --to | --drain-timeout | --settle | --keep) pass+=("$1" "${2:?$1 needs a value}"); shift ;;
    *) echo "deploy: unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ $mode == status ]]; then
  exec $ssh "$host" "$tool status"
fi
if [[ $mode == rollback ]]; then
  exec $ssh "$host" "$tool rollback ${pass[*]:-}"
fi
changes=$(git -C "$repo" status --porcelain --untracked-files=normal)
if [[ -n $changes ]]; then
  echo "deploy: the tree has changes the release would not carry; commit them first:" >&2
  echo "$changes" >&2
  exit 2
fi
rev=$(git -C "$repo" describe --always)
commit=$(git -C "$repo" rev-parse HEAD)
id=$(git -C "$repo" rev-parse --short=12 HEAD)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
git -C "$repo" archive HEAD | tar -x -C "$stage"
echo "$rev" >"$stage/DEPLOYED"
carry=()
if [[ -e $repo/deploy/$name/systemd/flatshare-gateway.service ]]; then
  if [[ -n $gateway ]]; then
    [[ -f $gateway && -f $gateway.json ]] ||
      { echo "deploy: $gateway and $gateway.json (deploy/build-gateway.sh writes both) are needed" >&2; exit 2; }
    built=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["commit"])' "$gateway.json")
    [[ $built == "$commit" ]] ||
      { echo "deploy: $gateway was built from $built, not from this commit, $commit" >&2; exit 2; }
    mkdir -p "$stage/bin"
    cp "$gateway" "$stage/bin/flatshare-gateway"
    chmod 755 "$stage/bin/flatshare-gateway"
    cp "$gateway.json" "$stage/bin/flatshare-gateway.json"
  else
    # The binary that HOST runs, if the crates have not changed since the commit that it was built from.
    $ssh "$host" "$tool status --json" >"$stage.status" 2>/dev/null || true
    current_id="" current_commit=""
    read -r current_id current_commit < <(python3 - "$stage.status" <<'PY'
import json, sys
try:
    status = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(1)
for release in status["releases"]:
    built = release["artifacts"].get("bin/flatshare-gateway", {}).get("built") or {}
    if release["current"] and built.get("commit"):
        print(release["id"], built["commit"])
PY
    ) || true # none that says what it was built from
    rm -f "$stage.status"
    if [[ -z ${current_commit:-} ]] || ! git -C "$repo" cat-file -e "$current_commit^{commit}" 2>/dev/null ||
      ! git -C "$repo" diff --quiet "$current_commit" HEAD -- crates Cargo.toml Cargo.lock rust-toolchain.toml; then
      echo "deploy: $host runs the gateway, and the release it runs has no binary built from these crates: build" \
        "this commit's (deploy/build-gateway.sh BUILD_HOST) and pass --gateway FILE" >&2
      exit 2
    fi
    carry=(--gateway-from "$current_id")
  fi
fi
tree=$(python3 "$repo/deploy/bin/flatshare-release" tree-hash "$stage")
upload=flatshare/releases/.upload-$id
# A deploy that stopped short may have left its upload read-only.
$ssh "$host" "mkdir -p flatshare/releases && { [ ! -d $upload ] || chmod -R u+w $upload; }"
rsync -a --delete -e "$ssh" "$stage/" "$host:$upload/"
$ssh "$host" "python3 $upload/deploy/bin/flatshare-release deploy $upload --host $name --id $id --commit $commit" \
  "--describe $rev --tree $tree ${carry[*]:-} ${pass[*]:-}"
