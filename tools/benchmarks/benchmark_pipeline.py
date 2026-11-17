"""Measure CUDA/TensorRT playback of a local video with device output disabled."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "runs"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Local video file")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--target", choices=("human", "dog"))
    parser.add_argument("--mode", choices=("video",), default="video")
    parser.add_argument("--duration", type=float, default=60.0, help="Seconds after warm-up")
    parser.add_argument("--output", type=Path, help="Also save the report to a new file")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a positive, finite number")
    for path in (args.source, args.config, args.output):
        if path is not None and str(path).startswith(("//", "\\\\")):
            parser.error("Playback requires local file paths")
    for path in (args.source, args.config):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    if args.output is not None and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("--output must be a new file in an existing directory")
    return args


def _file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _revision() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "tools"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return {"git_commit": commit, "runtime_or_tools_modified": bool(changes.strip())}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "runtime_or_tools_modified": None}


def _clip_metadata(path: Path) -> dict:
    import cv2

    capture = cv2.VideoCapture(str(path.resolve()), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open the input clip with the file decoder")
        return {
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "declared_fps": capture.get(cv2.CAP_PROP_FPS),
            "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        capture.release()


def _terminate_tree(process: subprocess.Popen) -> None:
    if process.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def _stop(process: subprocess.Popen, run: Path, *, aborting: bool = False) -> None:
    code = process.poll()
    if code is not None:
        if not aborting:
            raise RuntimeError(f"Playback exited before shutdown was requested (code {code})")
        return
    try:
        if aborting:
            # An early interrupt can arrive before the child claims its empty directory.
            deadline = time.monotonic() + 5
            while not (run / ".tracker.pid").exists() and not (run / "playback.ready").exists():
                if process.poll() is not None:
                    return
                if time.monotonic() >= deadline:
                    _terminate_tree(process)
                    return
                time.sleep(0.05)
        (run / "playback.stop").touch()
        code = process.wait(timeout=35)
    except subprocess.TimeoutExpired as exc:
        _terminate_tree(process)
        raise RuntimeError("Playback did not shut down cleanly") from exc
    except KeyboardInterrupt:
        _terminate_tree(process)
        raise
    if code:
        raise RuntimeError(f"Playback exited with code {code} during shutdown")


def _measure(command: list[str], run: Path, seconds: float) -> float:
    # The child claims an empty directory before opening its logs. Preserve its
    # console output separately until that claim and the entire run have ended.
    with tempfile.TemporaryFile(dir=run.parent) as console:
        try:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=console,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            )
            try:
                start = time.monotonic()
                ready = run / "playback.ready"
                while not ready.exists():
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"Playback exited before warm-up (code {process.returncode})"
                        )
                    if time.monotonic() - start >= 120:
                        raise RuntimeError("No processed frames after 120 seconds")
                    time.sleep(0.1)
                measured = time.monotonic()
                while time.monotonic() - measured < seconds:
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"Playback exited before the deadline (code {process.returncode})"
                        )
                    time.sleep(min(0.1, seconds))
                elapsed = time.monotonic() - measured
            except BaseException:
                try:
                    _stop(process, run, aborting=True)
                except (OSError, RuntimeError, subprocess.SubprocessError) as cleanup_error:
                    console.write(f"\nShutdown error: {cleanup_error}\n".encode())
                raise
            _stop(process, run)
            return elapsed
        finally:
            console.seek(0)
            with (run / "console.log").open("wb") as log:
                shutil.copyfileobj(console, log)


def _read_metrics(run: Path) -> dict:
    with (run / "profiler_summary.csv").open(encoding="utf-8", newline="") as handle:
        stages = {}
        for row in csv.DictReader(handle):
            stage = row.pop("stage")
            stages[stage] = {k: int(v) if k == "count" else float(v) for k, v in row.items()}
    inference = json.loads((run / "inference_metrics.json").read_text(encoding="utf-8"))
    output = json.loads((run / "output_metrics.json").read_text(encoding="utf-8"))
    timing = json.loads((run / "playback_timing.json").read_text(encoding="utf-8"))
    if not stages.get("inference", {}).get("count") or not timing.get("message_count"):
        raise ValueError("No measured inference or playback samples")
    if output.get("packets_sent") != 0 or output.get("packets_failed", 0) != 0:
        raise ValueError("Unexpected transport activity during file playback")
    output["output_process_duration_s"] = output.pop("duration_s", None)
    return {
        "stages": stages,
        "playback_timing": timing,
        "inference_publish_drops": inference.get("publish_drop_count"),
        "kalman_gate_rejection_rate": inference.get("gate_rejection_rate"),
        **output,
    }


def main() -> None:
    args = _parse_args()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC)
    run = Path(tempfile.mkdtemp(prefix=stamp.strftime("%Y%m%dT%H%M%SZ-"), dir=RUNS_DIR))
    cmd = [
        sys.executable,
        "-m",
        "src.main",
        "--mode",
        "video",
        "--no-comm",
        "--headless",
        "--profile",
        "--run-dir",
        str(run),
        "--config",
        str(args.config.resolve()),
        "--source",
        str(args.source.resolve()),
    ]
    if args.target:
        cmd.extend(["--target", args.target])
    report = {
        "generated_at": stamp.isoformat(),
        "command": cmd,
        "requested_duration_s": args.duration,
        "status": "failed",
    }
    try:
        report.update(_revision())
        report["config_sha256"] = _file_hash(args.config)
        report["input_sha256"] = _file_hash(args.source)
        report["input_video"] = _clip_metadata(args.source)
        report["duration_s"] = _measure(cmd, run, args.duration)
        report.update(_read_metrics(run))
        report["status"] = "completed"
        # A living worker can stall after its first frame. Leave enough room for
        # three source frames, including playback of low-frame-rate material.
        fps = report["input_video"]["declared_fps"]
        tolerance = max(1.0, 3.0 / fps) if fps > 0 else 1.0
        delivered_span = report["playback_timing"].get("measured_elapsed_s") or 0.0
        if delivered_span + tolerance < args.duration:
            report.update(
                status="partial", error="Frame delivery stopped before the requested interval ended"
            )
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by operator")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
    finally:
        environment = run / "environment.json"
        if environment.is_file():
            try:
                report["environment"] = json.loads(environment.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                report.update(status="failed", error=f"Incomplete environment record: {exc}")
        payload = json.dumps(report, indent=2) + "\n"
        path = run / "report.json"
        path.write_text(payload, encoding="utf-8")
        print(path, flush=True)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(payload)
    if report["status"] != "completed":
        raise SystemExit(report.get("error", report["status"]))


if __name__ == "__main__":
    main()
