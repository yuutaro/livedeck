#!/bin/sh
# Launch the source checkout; suitable as a desktop shortcut command.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
exec "$root/.venv/bin/python" -m cheetsheet "$@"
