"""Configured scrcpy camera preview and a local, recording-free FPS check."""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

from yaml import YAMLError

from src.config import ScrcpyConfig
from src.scrcpy_options import build_preview_args, select_camera_mode

ROOT = Path(__file__).resolve().parents[1]


class FpsMonitor:
    """Guard native scrcpy's one-second decoded/display counters, after warm-up.

    A 0.5 FPS tolerance accommodates integer counters and nominal 59.94 Hz.
    These are decoder/render rates, not independently measured sensor exposure.
    """

    def __init__(self) -> None:
        self.seen = 0
        self.count = 0
        self.rendered = 0
        self.skipped = 0
        self.window: deque[int] = deque(maxlen=5)

    def observe(self, line: str) -> bool:
        sample = re.search(r"\b(\d+) fps(?: \(\+(\d+) frames skipped\))?\s*$", line)
        if sample is None:
            return False
        self.seen += 1
        if self.seen <= 3:
            return True
        rendered, skipped = int(sample[1]), int(sample[2] or 0)
        self.rendered += rendered
        self.skipped += skipped
        self.count += 1
        self.window.append(rendered + skipped)
        if len(self.window) == 5 and sum(self.window) / 5 < 59.5:
            raise ValueError(
                "Camera is below the required 60 FPS for five seconds. "
                "Use a supported high-speed mode, better lighting, or a smaller size; "
                "check Wi-Fi signal/bitrate. No 30 FPS fallback was accepted."
            )
        return True

    def summary(self) -> dict:
        count = max(self.count, 1)
        decoded = (self.rendered + self.skipped) / count
        return {
            "sample_seconds": self.count,
            "decoded_fps": round(decoded, 2),
            "rendered_fps": round(self.rendered / count, 2),
            "display_skipped_fps": round(self.skipped / count, 2),
            "minimum_met": self.count >= 5 and decoded >= 59.5,
            "minimum_fps": 60,
            "counter_tolerance_fps": 0.5,
            "measurement": "native scrcpy decoder/display counters; not sensor exposure or tracking FPS",
        }


def query(command: list[str], env: dict, *, timeout: float = 20) -> str:
    result = subprocess.run(
        command,
        env={**os.environ, **env},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stdout.strip() or f"{Path(command[0]).name} failed")
    return result.stdout


def resolve_client(config: ScrcpyConfig, root: Path) -> tuple[str, dict[str, str]]:
    configured = Path(config.scrcpy_dir) if config.scrcpy_dir else None
    if configured is not None and not configured.is_absolute():
        configured = root / configured
    directories = [configured, root / ".codex_tools/scrcpy-win64-v5.0.1"]
    executable = next(
        (
            str(directory / name)
            for directory in directories
            if directory is not None
            for name in ("scrcpy.exe", "scrcpy")
            if (directory / name).is_file()
        ),
        shutil.which("scrcpy"),
    )
    if not executable:
        raise ValueError("scrcpy was not found. Install scrcpy 5.0.1 or set scrcpy.scrcpy_dir.")
    bundle = Path(executable).parent
    adb = config.adb_path or next(
        (str(bundle / name) for name in ("adb.exe", "adb") if (bundle / name).is_file()),
        shutil.which("adb"),
    )
    if not adb:
        raise ValueError("adb was not found beside scrcpy or on PATH.")
    env = {"ADB": adb}
    if config.server_path:
        server = Path(config.server_path)
        env["SCRCPY_SERVER_PATH"] = str(server if server.is_absolute() else root / server)
    return executable, env


def select_device(adb: str, config: ScrcpyConfig, env: dict) -> str:
    def candidates() -> list[str]:
        devices = []
        for line in query([adb, "devices", "-l"], env, timeout=5).splitlines():
            parts = line.split()
            if len(parts) < 2 or parts[1] != "device":
                continue
            serial = parts[0]
            wireless = ":" in serial or "_adb-tls-connect._tcp" in serial
            if config.adb_serial:
                if serial == config.adb_serial:
                    if (config.connection_mode == "usb" and wireless) or (
                        config.connection_mode == "tcpip" and not wireless
                    ):
                        raise ValueError("Requested device conflicts with connection_mode")
                    devices.append(serial)
                continue
            if config.connection_mode == "auto" or wireless == (config.connection_mode != "usb"):
                devices.append(serial)
        if config.connection_mode == "auto" and not config.adb_serial:
            usb = [
                serial
                for serial in devices
                if ":" not in serial and "_adb-tls-connect._tcp" not in serial
            ]
            return usb or devices
        return devices

    devices = candidates()
    if not devices and config.connection_mode != "usb":
        if config.tcpip_target:
            try:
                query([adb, "connect", config.tcpip_target], env, timeout=8)
            except (ValueError, subprocess.TimeoutExpired):
                pass
            devices = candidates()
        if not devices:
            services = query([adb, "mdns", "services"], env, timeout=5)
            endpoints = {
                p[2]
                for line in services.splitlines()
                if len(p := line.split()) >= 3 and p[1].rstrip(".") == "_adb-tls-connect._tcp"
            }
            if len(endpoints) == 1:
                query([adb, "connect", endpoints.pop()], env, timeout=8)
                devices = candidates()
    if len(devices) > 1:
        raise ValueError("Multiple Android devices match. Set scrcpy.adb_serial explicitly.")
    if not devices:
        raise ValueError(
            "No matching Android device is connected. Enable Wireless debugging on the "
            "same Wi-Fi, pair with adb if needed, and connect its current IP:port. "
            "Then retry; camera mode requires Android 12+."
        )
    return devices[0]


def stop_preview(process: subprocess.Popen) -> None:
    """Reap only our child, including repeated interrupts during shutdown."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
        return
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        process.kill()
    deadline = time.monotonic() + 5
    while True:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
            return
        except KeyboardInterrupt:
            # The kill has already been issued. Finish reaping its process handle.
            continue


def run_preview(command: list[str], env: dict, *, benchmark: bool) -> tuple[int, dict]:
    monitor = FpsMonitor()
    lines: queue.Queue[str | None] = queue.Queue(maxsize=128)
    stopping = threading.Event()
    process = subprocess.Popen(
        command,
        env={**os.environ, **env},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    def collect() -> None:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                while not stopping.is_set():
                    try:
                        lines.put(line, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stopping.is_set():
                    return
        finally:
            while not stopping.is_set():
                try:
                    lines.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    reader = threading.Thread(target=collect, name="ScrcpyPreviewLog", daemon=True)
    reader.start()
    started = last_sample = time.monotonic()
    result = 1
    try:
        while True:
            try:
                line = lines.get(timeout=0.25)
            except queue.Empty:
                line = ""
            if line is None:
                result = process.wait(timeout=5)
                break
            if line:
                print(line.rstrip(), flush=True)
                if monitor.observe(line):
                    last_sample = time.monotonic()
            now = time.monotonic()
            if (monitor.seen == 0 and now - started > 20) or (
                monitor.seen > 0 and now - last_sample > 8
            ):
                raise ValueError(
                    "Camera stopped reporting frames; the 60 FPS requirement is unverified."
                )
            if benchmark and now - started > 40:
                raise ValueError("Timed camera check did not finish within 40 seconds.")
        if (
            benchmark
            and result == 0
            and (
                time.monotonic() - started < 20
                or monitor.seen < 18
                or not monitor.summary()["minimum_met"]
            )
        ):
            raise ValueError(
                "Camera check ended before the full 20-second session or without enough "
                "FPS samples. Keep the window open until it closes automatically."
            )
    except KeyboardInterrupt:
        result = 130
    except (ValueError, subprocess.TimeoutExpired) as exc:
        print(f"scrcpy camera: {exc}", flush=True)
        result = 1
    finally:
        stopping.set()
        stop_preview(process)
        reader.join(timeout=1)
        if process.stdout is not None and not reader.is_alive():
            process.stdout.close()
    report = monitor.summary()
    report["session_elapsed_s"] = round(time.monotonic() - started, 2)
    report["minimum_met"] = result == 0 and report["minimum_met"]
    return result, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", nargs="?", choices=("preview", "modes", "benchmark"), default="preview"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument(
        "--fps", type=int, help="Automatic FPS ceiling (minimum 60; e.g. 120 or 240)"
    )
    parser.add_argument("--size", help="Camera capture size, e.g. 1280x720 or 1920x1080")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        from src.config_loader import build_config_from_yaml, load_yaml_config

        config = build_config_from_yaml(
            load_yaml_config(args.config), config_path=args.config
        ).scrcpy
        if args.fps is not None:
            config = replace(config, camera_fps=args.fps, camera_auto_fps=True)
        if args.size is not None:
            config = replace(config, camera_size=args.size)
        preview = build_preview_args(config)
        if args.dry_run:
            print(
                f"scrcpy {args.operation}: automatic camera FPS 60..{config.camera_fps}"
                if config.camera_auto_fps
                else f"scrcpy {args.operation}: explicit {config.camera_fps} FPS"
            )
            print(
                "Camera modes will be queried only when starting. Options:",
                subprocess.list2cmdline(preview),
            )
            return 0
        binary, env = resolve_client(config, ROOT)
        version = query([binary, "--version"], env, timeout=5)
        if (
            re.search(rf"^scrcpy {re.escape(config.server_version)}(?:\s|$)", version, re.MULTILINE)
            is None
        ):
            raise ValueError(
                f"scrcpy binary must match configured server_version {config.server_version}."
            )
        serial = select_device(env["ADB"], config, env)
        base = [binary, f"--serial={serial}"]
        if args.operation == "modes":
            print(query([*base, "--list-camera-sizes", "--list-encoders"], env))
            return 0
        if config.camera_auto_fps:
            config = select_camera_mode(query([*base, "--list-camera-sizes"], env), config)
        print(
            f"Camera {config.camera_id or config.camera_facing}: {config.camera_size}, "
            f"requested {config.camera_fps} FPS, high-speed={config.camera_high_speed}, "
            f"{config.video_codec} {config.video_bit_rate / 1_000_000:g} Mbps. "
            "Actual FPS is checked after warm-up."
        )
        command = [*base, *build_preview_args(config)]
        if config.tunnel_mode == "forward":
            command.append("--force-adb-forward")
        if not config.cleanup:
            command.append("--no-cleanup")
        if args.operation == "benchmark":
            command.append("--time-limit=20")
        result, report = run_preview(command, env, benchmark=args.operation == "benchmark")
        if args.operation == "benchmark" and report:
            report.update(
                camera_size=config.camera_size,
                requested_fps=config.camera_fps,
                high_speed=config.camera_high_speed,
                codec=config.video_codec,
            )
            destination = ROOT / "logs/scrcpy-benchmark.json"
            destination.parent.mkdir(exist_ok=True)
            destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Camera check: {json.dumps(report)}\nReport: {destination}")
        return result
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, subprocess.SubprocessError, YAMLError) as exc:
        print(f"scrcpy camera: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
