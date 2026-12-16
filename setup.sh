#!/bin/sh
# Installs the Python and web parts into this folder. Needs Python 3.11 or 3.12, Node, JDK 21, and a built McIDAS-V (ant jar) next door.
set -e
cd "$(dirname "$0")"
PY=$(command -v python3.12 || command -v python3.11) || { echo "Python 3.11 or 3.12 is needed."; exit 1; }
"$PY" -m venv .venv
./.venv/bin/pip install -r requirements.txt
(cd web && npm install && npm run build)
echo "Ready. Start it with ./studio.sh"
