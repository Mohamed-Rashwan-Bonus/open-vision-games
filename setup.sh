#!/usr/bin/env bash
# Open Vision Games - one-time setup (macOS / Linux)
#
#   chmod +x setup.sh && ./setup.sh

set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================"
echo "  Open Vision Games - one-time setup"
echo "============================================================"
echo

if command -v python3 >/dev/null 2>&1; then
    PY=python3
elif command -v python >/dev/null 2>&1; then
    PY=python
else
    echo "  [X] Python 3 was not found. Install 3.11+ and retry." >&2
    exit 1
fi

"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 9):
    sys.exit("  [X] Python %s is too old - 3.9+ required" % sys.version.split()[0])
print("  Python found: %s  (%s)" % (sys.version.split()[0], sys.executable))
EOF

if [ -x ".venv/bin/python" ]; then
    echo "  Reusing existing virtual environment: .venv"
else
    echo "  Creating virtual environment: .venv"
    "$PY" -m venv .venv
fi

VPY=".venv/bin/python"
echo
echo "  Upgrading pip ..."
"$VPY" -m pip install --upgrade pip setuptools wheel --quiet
echo
echo "  Installing dependencies (this can take 1-3 minutes) ..."
"$VPY" -m pip install -r requirements.txt
echo
echo "  Verifying the environment ..."
echo
"$VPY" verify_env.py

echo
echo "============================================================"
echo "  Setup finished. Start a game with:"
echo "    ./fruit-ninja/run.sh   (or python fruit-ninja/fruit_ninja.py)"
echo "    ./subway-surfer/run.sh (or python subway-surfer/subway_surfer.py)"
echo "============================================================"
