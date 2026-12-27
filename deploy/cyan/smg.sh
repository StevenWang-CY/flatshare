#!/usr/bin/env bash
# smg.sh: runs SMG 1.13.0 with its priority scheduler between the gateway and the engine, for the evaluation's
# comparison with SMG. flatshare-smg.service runs it in the voice plane's network namespace:
#
#   the gateway -> $XDG_RUNTIME_DIR/flatshare/smg.sock -> SMG, 127.0.0.1:18090
#   SMG's worker, 127.0.0.1:18000 -> the engine's tunnel, $XDG_RUNTIME_DIR/flatshare/phastform-engine.sock
#
# SMG speaks only TCP, so a systemd-socket-proxyd on each side joins it to the sockets. Every TCP listener, SMG's
# metrics too, is on the namespace's own loopback, which no other user of the host can reach.
#
# SMG closes idle upstream connections after 55 s, before the engine's keep-alive of 60 s ends. The gateway sets
# X-SMG-Priority from each request's class, so SMG admits classes up to `system`.
#
# Leave --max-concurrent-requests out. It sizes the scheduler's pool until SMG knows its worker, and at the engine's 8,
# SMG's own reservations (system 32, interactive 128) do not fit, so the priority scheduler would not start.
set -euo pipefail
socket_dir=${XDG_RUNTIME_DIR:?}/flatshare
proxy=/usr/lib/systemd/systemd-socket-proxyd
/usr/bin/systemd-socket-activate -l 127.0.0.1:18000 "$proxy" "$socket_dir/phastform-engine.sock" &
/usr/bin/systemd-socket-activate -l "$socket_dir/smg.sock" "$proxy" 127.0.0.1:18090 &
exec "$HOME/flatshare/venvs/smg/bin/smg" launch --host 127.0.0.1 --port 18090 \
  --worker-urls http://127.0.0.1:18000 --backend openai --upstream-pool-idle-timeout-secs 55 \
  --prometheus-host 127.0.0.1 --prometheus-port 18091 \
  --priority-scheduler-enabled --priority-scheduler-default-max-class system
