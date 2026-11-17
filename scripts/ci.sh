#!/usr/bin/env bash
# Compatibility wrapper for the cross-platform verifier.
# Usage: bash scripts/ci.sh
set -euo pipefail

exec python "$(dirname "$0")/check.py" "$@"
