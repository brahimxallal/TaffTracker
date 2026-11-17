"""Run the same software verification locally and in CI (Python 3.12)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("src", "tests", "scripts", "tools", "firmware")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=("lint", "format", "types", "tests"))
    args = parser.parse_args(argv)
    commands = {
        "lint": ["ruff", "check", *SCOPES],
        "format": ["ruff", "format", "--check", *SCOPES],
        "types": ["mypy", "--config-file", "pyproject.toml"],
        "tests": ["pytest", "tests", "-m", "not perf"],
    }
    for name in args.only or commands:
        print(f"Running {name}", flush=True)
        result = subprocess.run([sys.executable, "-m", *commands[name]], cwd=ROOT, check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
