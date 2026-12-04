#!/bin/sh
# Launch the source checkout in isolated Developer Mode (LIVEDECK_ENV=dev).
# Override with LIVEDECK_ENV=prod to use OS-standard user directories.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
export LIVEDECK_ENV="${LIVEDECK_ENV:-dev}"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$root/.venv/bin/python" -m livedeck "$@"
