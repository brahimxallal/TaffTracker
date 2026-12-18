#!/usr/bin/env bash
# One-command setup for Linux: ./setup.sh [--cpu] [--dry-run] [--yes]
# Finds 64-bit Python 3.12, then runs scripts/setup.py, which does the real work.
set -u
cd "$(dirname "$0")" || { echo "Cannot open the TaffTracker checkout." >&2; exit 1; }

is_py312() {
    "$1" -c 'import struct, sys; sys.exit(not (sys.version_info[:2] == (3, 12) and struct.calcsize("P") == 8))' >/dev/null 2>&1
}

for candidate in "${TAFF_SETUP_PYTHON:-}" python3.12 python3 python .venv/bin/python; do
    [ -n "$candidate" ] || continue
    if command -v "$candidate" >/dev/null 2>&1 && is_py312 "$candidate"; then
        exec "$candidate" -m scripts.setup "$@"
    fi
done

echo "Python 3.12 (64-bit) was not found. Install it (for example: sudo apt install python3.12 python3.12-venv), then run ./setup.sh again." >&2
exit 1
