#!/bin/sh
# Lets AI agents use Studio's data over MCP. Agents start this themselves; see README.md. --allow-python also lets them run Python here.
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first." >&2; exit 1; }
exec ./.venv/bin/python -m studio.mcp_server "$@"
