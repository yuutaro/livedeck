#!/bin/sh
# Launch the source checkout in isolated dev mode (override with LIVEDECK_ENV=prod); suitable as a desktop shortcut command.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
export LIVEDECK_ENV="${LIVEDECK_ENV:-dev}"
exec "$root/.venv/bin/python" -m livedeck "$@"
