"""Smoke-test an installed wheel through the real software-only process graph.

Run with the wheel environment's Python and -I, outside the repository. This
script deliberately does not add the checkout to sys.path or use pytest stubs.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path


def main() -> int:
    import src
    from src.config import CameraConfig, PipelineConfig, RuntimeFlags
    from src.demo import create_demo_processes, prepare_demo_config
    from src.runtime.graph import RuntimeGraph

    checkout = Path(__file__).resolve().parents[1]
    package = Path(src.__file__).resolve()
    if package == checkout / "src" / "__init__.py":
        raise RuntimeError("Install the wheel in an isolated environment before this check")
    config = prepare_demo_config(
        PipelineConfig(
            mode="video",
            target="human",
            source="software-demo",
            camera=CameraConfig(width=128, height=96, fps=30),
            flags=RuntimeFlags(headless=True),
        )
    )
    initial_children = {child.pid for child in mp.active_children()}
    graph = RuntimeGraph(config, validate_on_start=False, process_factory=create_demo_processes)
    frames = 0
    try:
        graph.start()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            snapshot = graph.poll()
            if not snapshot.running:
                raise RuntimeError(f"Demo stopped: {snapshot.error_summaries}")
            if snapshot.telemetry is not None:
                frames = snapshot.telemetry.lock_frames
                if frames >= 3:
                    break
            time.sleep(0.02)
        else:
            raise RuntimeError("Installed wheel did not produce tracking telemetry")
    finally:
        graph.close()
    if {child.pid for child in mp.active_children()} != initial_children:
        raise RuntimeError("Installed-wheel demo leaked child processes")
    print(
        json.dumps(
            {"installed_package": str(package), "tracked_frames": frames, "children_leaked": 0}
        )
    )
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    mp.set_start_method("spawn", force=True)
    raise SystemExit(main())
