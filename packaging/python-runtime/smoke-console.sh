#!/usr/bin/env bash
# Runs the installed GUI headless on packaging/python-runtime/smoke-script.py and checks the
# private Python runtime answered.
#
#   smoke-console.sh <prefix-fragment> <gui command> [args...]
#
# sys.prefix must contain <prefix-fragment>. PYTHONHOME/PYTHONPATH point at nothing on purpose:
# the bundled interpreter has to ignore the environment.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fragment=${1:?prefix fragment}
shift
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
marker="$work/marker.json"

ALPHASHAPE_NO_UPDATE_CHECK=1 QT_QPA_PLATFORM=offscreen \
    PYTHONHOME=/nonexistent PYTHONPATH=/nonexistent \
    ALPHASHAPE_SMOKE_MARKER="$marker" ALPHASHAPE_SMOKE_PREFIX="$fragment" \
    "$@" -r "$here/smoke-script.py"
[ -s "$marker" ] || { echo "error: the script did not write its marker" >&2; exit 1; }
cat "$marker"; echo
