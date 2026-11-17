"""Lightweight desktop entry point; Qt imports stay lazy for CLI help."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    mp.freeze_support()
    parser = argparse.ArgumentParser(description="Launch the TaffTracker desktop control plane.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--serial-port", help="Override the serial port for this session only")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the real process graph with synthetic software input",
    )
    args = parser.parse_args(argv)

    try:
        from src.runtime.instance_lock import InstanceLock, shared_lock_path

        with InstanceLock(shared_lock_path("gui")):
            return _run_qt_app(args.config, demo=args.demo, serial_port=args.serial_port)
    except ImportError as exc:
        if exc.name and exc.name.startswith("PySide6"):
            print(
                "PySide6 is not installed. Install GUI extras with: pip install -e .[gui]",
                file=sys.stderr,
            )
            return 1
        raise


def _run_qt_app(config_path: Path, *, demo: bool = False, serial_port: str | None = None) -> int:
    from src.gui.main_window import _run_qt_app as run_window

    return run_window(config_path, demo=demo, serial_port=serial_port)


if __name__ == "__main__":
    raise SystemExit(main())
