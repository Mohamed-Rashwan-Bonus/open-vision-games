#!/usr/bin/env bash
# Fruit Ninja - Vision Control (macOS / Linux)
set -euo pipefail
cd "$(dirname "$0")"

# ./setup.sh in the repo root creates one shared venv at ../.venv
if [ -x "../.venv/bin/python" ]; then
    PY="../.venv/bin/python"
elif [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
else
    PY="python3"
fi

echo "============================================"
echo "  Fruit Ninja - Vision Control"
echo "============================================"
echo
exec "$PY" fruit_ninja.py "$@"
