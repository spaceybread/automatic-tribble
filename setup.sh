#!/bin/sh
# Installs the Python and web parts into this folder. Safe to run again. See README.md for what it needs.
set -e
cd "$(dirname "$0")"
PY=$(command -v python3.12 || command -v python3.11) || { echo "Python 3.11 or 3.12 is needed: https://www.python.org/downloads/"; exit 1; }
command -v npm >/dev/null || { echo "Node.js is needed: https://nodejs.org"; exit 1; }
"$PY" -m venv .venv
./.venv/bin/pip install -q --disable-pip-version-check -r requirements.txt
(cd web && npm ci && npm run build)
# Only the satellite and forecast readers need Java and McIDAS-V, so these are warnings
J=${STUDIO_JAVA:-java}
"$J" -version 2>&1 | grep -q 'version "2[1-9]' && command -v "${J}c" >/dev/null || echo "Note: JDK 21 or newer was not found. Satellite and forecast data need it. Radar works without it."
ls "${MCV_DIST:-../mcidasv/dist}"/mcidasv-*.jar >/dev/null 2>&1 || echo "Note: no built McIDAS-V in ${MCV_DIST:-../mcidasv/dist}. Satellite and forecast data need it (see README.md). Radar works without it."
echo "Ready. Start it with ./studio.sh"
