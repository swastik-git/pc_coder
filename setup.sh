#!/bin/sh
# Set up pcoder on this Linux or macOS machine, then start it. Safe to run again.
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then
    exec python3 scripts/setup.py "$@"
fi
exec python scripts/setup.py "$@"
