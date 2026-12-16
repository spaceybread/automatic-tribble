#!/bin/sh
# Starts McIDAS-V Studio and prints the link to open. Ctrl-C stops it.
cd "$(dirname "$0")" || exit 1
[ -d .venv ] || { echo "Run ./setup.sh first."; exit 1; }
[ -f studio/static/index.html ] || (cd web && npm run build)
exec ./.venv/bin/python -m studio.server "$@"
