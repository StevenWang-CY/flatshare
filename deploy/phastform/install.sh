#!/usr/bin/env bash
# install.sh: links the GPU node's units into the user manager and enables flatshare.target at boot. Each release runs
# it. Lingering must be on (`loginctl enable-linger`), or the user manager stops with the last SSH session.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# Link through ~/flatshare/src, the current release, wherever this runs from: a later release removes old directories.
case $here in "$HOME"/flatshare/releases/*/deploy/*) here=$HOME/flatshare/src/deploy/${here#"$HOME"/flatshare/releases/*/deploy/} ;; esac
units=$HOME/.config/systemd/user
mkdir -p "$units"
ln -sf "$here"/systemd/* "$units/"
systemctl --user daemon-reload
systemctl --user enable -q flatshare.target
loginctl show-user "$(id -un)" --property=Linger
