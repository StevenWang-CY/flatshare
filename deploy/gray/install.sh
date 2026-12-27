#!/usr/bin/env bash
# install.sh: links the GPU node's units (deploy/phastform/systemd) into gray's user manager, with gray's own drop-ins.
# Each release runs it. gray is a second GPU node that is shared with other work, so flatshare.target is not enabled at
# boot: start it for a booked window, and stop it after. Lingering must be on (`loginctl enable-linger`), or the user
# manager stops with the last SSH session.
#
# Each GPU server runs in a network namespace of its own where the kernel allows unprivileged user namespaces
# (deploy/bin/private-net-check). Where it refuses them, as Ubuntu 24.04 does by default, this links
# deploy/gray/private-net-host.conf into the servers' drop-ins, and they run in the host's namespace, still serving only
# their Unix sockets. If the check cannot tell, nothing changes. A server takes a change at its next start.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# Link through ~/flatshare/src, the current release, wherever this runs from: a later release removes old directories.
case $here in "$HOME"/flatshare/releases/*/deploy/*) here=$HOME/flatshare/src/deploy/${here#"$HOME"/flatshare/releases/*/deploy/} ;; esac
units=$HOME/.config/systemd/user
mkdir -p "$units"
ln -sf "$here"/../phastform/systemd/* "$units/"
for conf in "$here"/systemd/*.conf; do
  unit=$(basename "$conf" .conf)
  mkdir -p "$units/$unit.service.d"
  ln -sf "$conf" "$units/$unit.service.d/gray.conf"
done
servers=(flatshare-engine flatshare-stt flatshare-tts)
check=$here/../bin/private-net-check
status=2
if [[ -f $check ]]; then
  said=$(bash "$check") && status=0 || status=$?
else
  said="unknown: no $check"
fi
case $status in
  0)
    for unit in "${servers[@]}"; do rm -f "$units/$unit.service.d/private-net-host.conf"; done
    echo "install: user namespaces are allowed: each GPU server runs in a network namespace of its own"
    ;;
  1)
    for unit in "${servers[@]}"; do
      mkdir -p "$units/$unit.service.d"
      ln -sfn "$here/private-net-host.conf" "$units/$unit.service.d/private-net-host.conf"
    done
    echo "install: user namespaces are ${said}: the GPU servers run in the host's network namespace" \
      "(FLATSHARE_PRIVATE_NET=host, deploy/gray/private-net-host.conf), serving only their Unix sockets"
    ;;
  *)
    echo "install: the GPU servers' network namespaces are left as they were: private-net-check said '$said'" >&2
    ;;
esac
systemctl --user daemon-reload
loginctl show-user "$(id -un)" --property=Linger
