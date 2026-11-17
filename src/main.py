from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import signal
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from src.cli import build_config, parse_args, validate_environment
from src.config import PipelineConfig
from src.process_supervisor import (
    all_processes_stopped,
    check_runtime_failures,
    cleanup_runtime_resources,
    drain_error_reports,
    log_error_reports,
    stop_processes,
)
from src.runtime.graph import RuntimeGraph
from src.runtime.instance_lock import InstanceLock, shared_lock_path
from src.shared.display_buffer import SharedDisplayBuffer
from src.shared.logging_config import configure_logging_environment, configure_process_logging
from src.shared.ring_buffer import SharedRingBuffer
from src.shared.types import ProcessErrorReport
from src.shared.windows_timer import WindowsTimerResolution
from src.ui.hotkeys import is_quit_hotkey
from src.ui.manual_keyboard import ManualKeyboardConfig, ManualKeyboardDriver
from src.ui.overlays import draw_help_overlay, draw_laser_cal_hud

# Re-export for tests/backwards compatibility: ``from src.main import validate_environment``
__all__ = [
    "build_config",
    "main",
    "parse_args",
    "validate_environment",
]

LOGGER = logging.getLogger("main")


def _setup_signal_handlers(shutdown_event: mp.synchronize.Event) -> None:
    """Setup signal handlers for graceful shutdown."""

    def signal_handler(signum, frame):
        LOGGER.info("Received signal %s, initiating shutdown...", signum)
        shutdown_event.set()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


def _log_system_info(playback_dir: Path | None = None) -> None:
    """Log system information for debugging and monitoring."""
    try:
        import platform

        import torch

        LOGGER.info("System: %s %s (%s)", platform.system(), platform.release(), platform.machine())
        LOGGER.info("Python: %s", platform.python_version())
        LOGGER.info("PyTorch: %s", torch.__version__)
        LOGGER.info("CUDA Available: %s", torch.cuda.is_available())
        if torch.cuda.is_available():
            LOGGER.info("CUDA Device: %s", torch.cuda.get_device_name(0))
            LOGGER.info(
                "CUDA Memory: %.1f GB", torch.cuda.get_device_properties(0).total_memory / 1e9
            )
            if playback_dir is not None:
                import tensorrt

                environment = {
                    "platform": platform.system(),
                    "python": platform.python_version(),
                    "gpu": torch.cuda.get_device_name(0),
                    "pytorch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "tensorrt": tensorrt.__version__,
                }
                (playback_dir / "environment.json").write_text(
                    json.dumps(environment, indent=2), encoding="utf-8"
                )
    except ImportError:
        LOGGER.debug("Optional dependencies not available for system info logging")
    except Exception as e:
        LOGGER.warning("Failed to log system info: %s", e)


def _draw_help_overlay(frame) -> None:
    """Thin alias preserved for in-file callers (see src.ui.overlays)."""
    draw_help_overlay(frame)


def _draw_laser_cal_hud(frame, text: str) -> None:
    """Thin alias preserved for in-file callers (see src.ui.overlays)."""
    draw_laser_cal_hud(frame, text)


def _is_quit_hotkey(key_code: int, no_quit: bool) -> bool:
    """Thin alias preserved for in-file callers (see src.ui.hotkeys)."""
    return is_quit_hotkey(key_code, no_quit)


# --- Back-compat underscore aliases (see src.process_supervisor) -----------
# Existing tests import these by private name from ``src.main``; keep the
# thin wrappers so refactoring does not cascade into the test suite.
def _drain_error_reports(error_queue: mp.Queue) -> list[ProcessErrorReport]:
    return drain_error_reports(error_queue)


def _log_error_reports(reports: list[ProcessErrorReport]) -> None:
    log_error_reports(reports)


def _all_processes_stopped(processes: list[mp.Process]) -> bool:
    return all_processes_stopped(processes)


def _check_runtime_failures(
    processes: list[mp.Process],
    error_queue: mp.Queue,
) -> tuple[list[ProcessErrorReport], list[mp.Process]]:
    return check_runtime_failures(processes, error_queue)


def _stop_processes(
    processes: list[mp.Process],
    join_timeout: float = 5.0,
    terminate_timeout: float = 2.0,
) -> list[str]:
    return stop_processes(processes, join_timeout=join_timeout, terminate_timeout=terminate_timeout)


def _cleanup_runtime_resources(
    ring_buffer: SharedRingBuffer,
    pid_lock_path: Path | None = Path("logs/.tracker.pid"),
    *,
    display_buffer: SharedDisplayBuffer | None = None,
) -> None:
    cleanup_runtime_resources(ring_buffer, pid_lock_path, display_buffer=display_buffer)


def _kill_previous_instance() -> InstanceLock:
    """Compatibility name: acquire ownership, never signal a PID from a file."""
    return InstanceLock(shared_lock_path("hardware")).acquire()


@contextmanager
def _claim_playback_directory(directory: Path, production_logs: Path) -> Iterator[None]:
    directory = directory.resolve()
    if directory in (production_logs.resolve(), Path("logs").resolve()):
        raise ValueError("Playback requires its own empty run directory")
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"Playback run directory must be empty: {directory}")
    pid_path = directory / ".tracker.pid"
    with pid_path.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    try:
        yield
    finally:
        pid_path.unlink(missing_ok=True)


def main() -> None:
    mp.freeze_support()
    args = parse_args()
    config = build_config(args)
    if args.run_dir is not None:
        directory = config.paths.resolved_log_dir()
        with _claim_playback_directory(directory, Path(args.config).resolve().parent / "logs"):
            _run(config, directory, no_quit=args.no_quit)
    else:
        _run(config, no_quit=args.no_quit)


def _run(
    config: PipelineConfig, playback_dir: Path | None = None, *, no_quit: bool = False
) -> None:
    resolved_log_file = (
        config.paths.resolve_path(config.flags.log_file)
        if config.flags.log_file is not None
        else None
    )
    configure_logging_environment(resolved_log_file, config.flags.log_level)
    configure_process_logging(
        log_file=resolved_log_file,
        level_name=config.flags.log_level,
        force=True,
    )
    _log_system_info(playback_dir)
    graph = RuntimeGraph(config, measure_playback=playback_dir is not None)
    timer_resolution = ExitStack()
    display_buffer = None
    try:
        timer_resolution.enter_context(WindowsTimerResolution(period_ms=1))
        graph.start()
        shutdown_event = graph._shutdown_event
        display_buffer = graph._display_buffer
        relay_flag = graph._relay_flag
        laser_enabled = graph._laser_enabled
        relock_event = graph._relock_event
        cycle_target_event = graph._cycle_target_event
        manual_mode = graph._manual_mode
        manual_pan = graph._manual_pan
        manual_tilt = graph._manual_tilt
        laser_boresight_pan = graph._laser_boresight_pan
        laser_boresight_tilt = graph._laser_boresight_tilt
        _setup_signal_handlers(shutdown_event)
        relay_pulse_s = config.relay.pulse_ms / 1000.0
        relay_off_time = 0.0
        show_help = False
        manual_keyboard = ManualKeyboardDriver(
            ManualKeyboardConfig.from_servo_control(config.servo_control)
        )
        from src.calibration.laser_boresight import LaserBoresight
        from src.calibration.laser_calibrator import LaserCalibrator

        calibration_dir = playback_dir or config.paths.resolve_path(config.paths.calibration_dir)
        laser_calibrator = LaserCalibrator(
            save_path=calibration_dir / "servo_limits.json",
            geometry={
                **({"hfov_deg": config.camera.fov} if config.camera.fov is not None else {}),
                "orientation": config.camera.orientation.value,
            },
            initial=LaserBoresight(
                pan_offset_deg=float(config.laser_boresight.pan_offset_deg),
                tilt_offset_deg=float(config.laser_boresight.tilt_offset_deg),
            ),
        )
        while graph.is_running and not shutdown_event.is_set():
            if playback_dir is not None and (playback_dir / "playback.stop").is_file():
                break
            snapshot = graph.poll()
            if not snapshot.running:
                if playback_dir is not None and snapshot.error_summaries:
                    raise RuntimeError("A playback worker failed")
                break
            # Display frames in main process (cv2.imshow requires main process on Windows)
            if display_buffer is not None:
                frame = display_buffer.read()

                import cv2

                if frame is not None:
                    if show_help:
                        _draw_help_overlay(frame)
                    if laser_calibrator.active:
                        _draw_laser_cal_hud(frame, laser_calibrator.hud_line())
                    cv2.imshow("Vision Gimbal Tracker", frame)

                key = cv2.waitKeyEx(1)
                key_low = key & 0xFF  # ASCII portion for letter keys

                # Laser boresight calibration: when active, it consumes arrow
                # keys + Enter + Esc so they do not leak into manual-jog.
                if laser_calibrator.active:
                    if laser_calibrator.handle_key(key):
                        off = laser_calibrator.current_offset()
                        laser_boresight_pan.value = off.pan_offset_deg
                        laser_boresight_tilt.value = off.tilt_offset_deg
                        key = -1
                        key_low = 0

                if _is_quit_hotkey(key_low, no_quit) and not laser_calibrator.active:
                    LOGGER.info("Quit requested via keyboard")
                    shutdown_event.set()
                    break
                if key_low == ord("k") and not laser_calibrator.active:
                    laser_calibrator.start()
                    # Seed shared offset so the first frame in cal mode reflects the saved value
                    off = laser_calibrator.current_offset()
                    laser_boresight_pan.value = off.pan_offset_deg
                    laser_boresight_tilt.value = off.tilt_offset_deg
                if key_low == ord("o"):
                    relay_flag.value = 1
                    relay_off_time = time.perf_counter() + relay_pulse_s
                    LOGGER.info("Relay pulse %dms", config.relay.pulse_ms)
                if key_low == ord("h"):
                    show_help = not show_help
                    LOGGER.info("Help overlay %s", "ON" if show_help else "OFF")
                if key_low == ord("l"):
                    relock_event.set()
                    LOGGER.info("Relock requested — releasing target lock")
                if key_low == ord("p"):
                    laser_enabled.value = 0 if laser_enabled.value else 1
                    LOGGER.info(
                        "Laser output %s",
                        "ENABLED" if laser_enabled.value else "DISABLED",
                    )
                if key_low == 9:  # Tab key
                    cycle_target_event.set()
                    LOGGER.info("Cycle target requested")
                if key_low == ord("m"):
                    if manual_mode.value:
                        # Exiting manual → back to auto: snap to nearest target
                        graph.set_manual_mode(False)
                        relock_event.set()
                        LOGGER.info("Switched to AUTO tracking (relock)")
                    else:
                        # Entering manual: seamless handoff from current position
                        graph.set_manual_mode(True)
                        LOGGER.info(
                            "Switched to MANUAL (pan=%.1f tilt=%.1f)",
                            manual_pan.value,
                            manual_tilt.value,
                        )
                    manual_keyboard.reset_clock()

                # Manual gimbal movement — diagonal + acceleration ramping
                if manual_mode.value:
                    manual_keyboard.tick(
                        key=key,
                        key_low=key_low,
                        manual_pan=manual_pan,
                        manual_tilt=manual_tilt,
                        pan_limit_deg=config.gimbal.pan_limit_deg,
                        tilt_limit_deg=config.gimbal.tilt_limit_deg,
                    )
                else:
                    manual_keyboard.reset_clock()

                # Auto-off relay after pulse duration
                if relay_flag.value and time.perf_counter() >= relay_off_time:
                    relay_flag.value = 0
                    LOGGER.info("Relay OFF")
            else:
                shutdown_event.wait(0.05)

    except KeyboardInterrupt:
        LOGGER.info("Shutdown requested by user")
    except Exception:
        LOGGER.exception("Unexpected error in main process")
        raise
    finally:
        try:
            snapshot = graph.stop()
            if display_buffer is not None:
                import cv2

                cv2.destroyAllWindows()
            if (
                snapshot.error_summaries
                or graph._forced_processes
                or any(process.exitcode for process in snapshot.process_states)
            ):
                session = "Playback" if playback_dir is not None else "Tracking"
                raise RuntimeError(f"{session} workers did not finish cleanly")
        finally:
            timer_resolution.close()


if __name__ == "__main__":
    main()
