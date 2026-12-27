#!/usr/bin/env bash
# bootstrap.sh: prepares gray as deploy/phastform/bootstrap.sh prepares phastform.
exec "$(cd "$(dirname "$0")" && pwd)/../phastform/bootstrap.sh"
