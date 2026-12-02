#!/bin/sh
# Launch the source checkout in isolated dev mode (override with LDC_ENV=prod); suitable as a desktop shortcut command.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
export LDC_ENV="${LDC_ENV:-dev}"
exec "$root/.venv/bin/python" -m cheetsheet "$@"
