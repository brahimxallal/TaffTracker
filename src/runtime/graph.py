from __future__ import annotations

import logging
import multiprocessing as mp
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from queue import Empty
from typing import Any

import numpy as np

from src.calibration.record import check_geometry, load_record
from src.capture.process import CaptureProcess
from src.cli import validate_environment
from src.config import PipelineConfig
from src.inference.process import InferenceProcess
from src.output.process import OutputProcess
from src.process_supervisor import (
    all_processes_stopped,
    check_runtime_failures,
    drain_error_reports,
    log_error_reports,
    stop_processes,
)
from src.runtime.instance_lock import InstanceLock, shared_lock_path
from src.sensors.process import PhoneImuProcess
from src.shared.display_buffer import SharedDisplayBuffer
from src.shared.logging_config import configure_logging_environment
from src.shared.ring_buffer import SOURCE_CLOCK_DOMAINS, SharedRingBuffer
from src.shared.run_manifest import RunRecorder, config_digest
from src.shared.telemetry import RuntimeTelemetry, TransportTelemetry
from src.shared.types import ProcessErrorReport

LOGGER = logging.getLogger("gui.runtime")


@dataclass(frozen=True, slots=True)
class ProcessState:
    name: str
    pid: int | None
    alive: bool
    exitcode: int | None
    restarts: int


@dataclass(frozen=True, slots=True)
class RuntimeSnapshot:
    running: bool
    stopping: bool
    display_available: bool
    process_states: tuple[ProcessState, ...]
    error_summaries: tuple[str, ...]
    telemetry: RuntimeTelemetry | None
    laser_enabled: bool
    manual_mode: bool
    relay_active: bool
    runtime_control_version: int
    runtime_control_ack_version: int
    auto_relay_armed: bool = False
    calibration_summary: str = ""


class RuntimeGraph:
    """Own all processes/resources for one fresh runtime graph."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        validate_on_start: bool = True,
        process_factory=None,
        process_types=None,
        measure_playback: bool = False,
    ) -> None:
        self._config = config
        self._process_factory = process_factory
        self._process_types = process_types or (
            CaptureProcess,
            InferenceProcess,
            OutputProcess,
            PhoneImuProcess,
        )
        self._measure_playback = measure_playback
        self._ownership = ExitStack()
        self._display_lock = threading.Lock()
        self._mode_generation = None
        self._startup_cancel = threading.Event()
        self._validate_on_start = validate_on_start
        self._ctx = mp.get_context()
        self._ring_buffer: SharedRingBuffer | None = None
        self._write_index: Any | None = None
        self._result_queue: mp.Queue | None = None
        self._error_queue: mp.Queue | None = None
        self._telemetry_queue: mp.Queue | None = None
        self._control_queue: mp.Queue | None = None
        self._control_ack_version: Any | None = None
        self._capture_done_event: Any | None = None
        self._shutdown_event: Any | None = None
        self._display_buffer: SharedDisplayBuffer | None = None
        self._relay_flag: Any | None = None
        self._auto_relay_armed = None
        self._laser_enabled: Any | None = None
        self._manual_mode: Any | None = None
        self._manual_pan: Any | None = None
        self._manual_tilt: Any | None = None
        self._laser_boresight_pan: Any | None = None
        self._laser_boresight_tilt: Any | None = None
        self._relock_event: Any | None = None
        self._cycle_target_event: Any | None = None
        self._processes: list[mp.Process] = []
        self._forced_processes = []
        self._process_factories: dict[str, Callable[[], mp.Process]] = {}
        self._restart_counts: dict[str, int] = {}
        self._last_errors: deque[str] = deque(maxlen=64)
        self._latest_telemetry: RuntimeTelemetry | None = None
        self._relay_off_time: float = 0.0
        self._runtime_control_version = 0
        self._calibration_summary = ""
        self._running = False
        self._stopping = False
        self._recorder = None
        self._run_dir = None
        self._recorded_frame = None
        self._recorded_acquired = False
        self._recorded_track_id = None
        self._recorded_counters = {}

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def run_dir(self):
        return self._run_dir

    def start(self) -> RuntimeSnapshot:
        if self._running:
            return self.snapshot()
        self._processes = []
        self._ownership = ExitStack()
        self._forced_processes = []
        self._recorded_frame = None
        self._recorded_acquired = False
        self._recorded_track_id = None
        self._recorded_counters = {}
        try:
            self._ownership.enter_context(
                InstanceLock(self._config.paths.resolved_log_dir() / "tracker.lock")
            )
            if self._config.mode == "camera" or self._config.comms.enabled:
                self._ownership.enter_context(InstanceLock(shared_lock_path("hardware")))
            self._recorder = RunRecorder(
                self._config.paths.resolved_log_dir(), config_hash=config_digest(self._config)
            )
            self._run_dir = self._recorder.run_dir
            if self._validate_on_start:
                validate_environment(self._config)
            record = {}
            if self._config.laser_boresight.source != "inline":
                record = load_record(
                    self._config.paths.resolve_path(self._config.paths.calibration_dir)
                    / "servo_limits.json"
                )
                mismatches = check_geometry(
                    record,
                    {
                        "hfov_deg": self._config.camera.fov,
                        "orientation": self._config.camera.orientation.value,
                    },
                )
                if mismatches:
                    raise ValueError(
                        f"Calibration geometry differs for {', '.join(mismatches)}; "
                        "recalibrate or use an explicit inline boresight"
                    )
            trim_source = record.get("provenance", {}).get(
                "center_offsets", "legacy_local_mirror" if record else "unknown"
            )
            self._calibration_summary = (
                f"Host boresight {self._config.laser_boresight.pan_offset_deg:+.2f} / "
                f"{self._config.laser_boresight.tilt_offset_deg:+.2f} deg; "
                f"firmware trim: {trim_source} (never reapplied on host)"
            )
            self._config.paths.resolved_log_dir().mkdir(parents=True, exist_ok=True)
            self._allocate_runtime_resources()
            if self._config.comms.enabled:
                # Receiver needs >2 seconds of silence to accept a fresh host epoch.
                # This runs on the lifecycle owner, never the Qt UI thread.
                if self._startup_cancel.wait(2.1):
                    raise RuntimeError("Runtime start canceled")
            if self._startup_cancel.is_set():
                raise RuntimeError("Runtime start canceled")
            if self._process_factory is not None:
                self._processes = list(self._process_factory(self))
            else:
                self._build_process_factories()
                names = ["CaptureProcess", "InferenceProcess", "OutputProcess"]
                if self._config.phone_imu.enabled:
                    names.append("PhoneImuProcess")
                for name in names:
                    self._processes.append(self._process_factories[name]())
            for process in self._processes:
                process.start()
        except BaseException:
            self._shutdown_event_set()
            try:
                stop_processes(self._processes, join_timeout=1.0, terminate_timeout=0.5)
            finally:
                self._ensure_children_stopped()
                self._cleanup_resources()
                self._running = self._stopping = False
                self._finish_recording(
                    "cancelled" if self._startup_cancel.is_set() else "failed",
                    "user_stop" if self._startup_cancel.is_set() else "startup_failure",
                )
            raise
        self._running = True
        self._stopping = False
        self._recorder.emit("started", process_count=len(self._processes))
        return self.snapshot()

    def stop(
        self,
        *,
        join_timeout: float = 2.0,
        terminate_timeout: float = 1.0,
        reason: str | None = "user_stop",
    ) -> RuntimeSnapshot:
        if not self._running and self._ring_buffer is None and self._shutdown_event is None:
            return self.snapshot()
        self._stopping = True
        self._shutdown_event_set()
        reports = self._drain_errors()
        self._record_errors(reports)
        if reports:
            log_error_reports(reports)
        try:
            self._forced_processes = stop_processes(
                self._processes,
                join_timeout=join_timeout,
                terminate_timeout=terminate_timeout,
            )
            self._record_errors(self._drain_errors())
            self._drain_telemetry()
            self._record_telemetry()
        finally:
            self._ensure_children_stopped()
            self._cleanup_resources()
            self._running = False
            self._stopping = False
            if self._recorder is not None:
                self._recorder.emit("stopped", forced_processes=len(self._forced_processes))
            if self._last_errors or self._forced_processes:
                self._finish_recording(
                    "failed", "process_failure" if self._last_errors else "cleanup_failure"
                )
            else:
                self._finish_recording("succeeded" if reason is None else "cancelled", reason)
        return self.snapshot()

    def _ensure_children_stopped(self) -> None:
        survivors = [process.name for process in self._processes if process.is_alive()]
        if survivors:
            self._running = self._stopping = True
            summary = f"Owned children still alive: {', '.join(survivors)}; resources remain owned"
            if summary not in self._last_errors:
                self._last_errors.append(summary)
            raise RuntimeError(summary)

    def emergency_stop(self) -> RuntimeSnapshot:
        self.set_laser_enabled(False)
        self.set_auto_relay_armed(False)
        if self._relay_flag is not None:
            self._relay_flag.value = 0
        self.set_manual_mode(False)
        if self._manual_pan is not None:
            self._manual_pan.value = 0.0
        if self._manual_tilt is not None:
            self._manual_tilt.value = 0.0
        self._shutdown_event_set()
        self._stopping = self._running
        return self.snapshot()

    def poll(self) -> RuntimeSnapshot:
        self._expire_relay_pulse()
        self._drain_telemetry()
        self._record_telemetry()
        if not self._running:
            return self.snapshot()

        reports, dead_processes = check_runtime_failures(self._processes, self._error_queue)
        if self._config.mode == "camera" and not self._shutdown_event.is_set():
            dead_processes = [
                process
                for process in self._processes
                if process.pid is not None and not process.is_alive()
            ]
        self._record_errors(reports)

        if reports or dead_processes:
            if self._recorder is not None:
                self._recorder.emit(
                    "process_failure", reports=len(reports), workers=len(dead_processes)
                )
            for process in dead_processes:
                self._last_errors.append(f"{process.name} exited with {process.exitcode}")
            # A worker failure invalidates this graph. Never reuse its events,
            # queues, shared-memory generations, or command epoch in place.
            return self.stop(join_timeout=1.0, terminate_timeout=0.5, reason="process_failure")
        if self._stopping or (self._shutdown_event is not None and self._shutdown_event.is_set()):
            natural_end = (
                not self._stopping
                and self._config.mode == "video"
                and self._capture_done_event.is_set()
            )
            return self.stop(
                join_timeout=1.0,
                terminate_timeout=0.5,
                reason=None if natural_end else "user_stop",
            )
        if all_processes_stopped(self._processes):
            return self.stop(join_timeout=1.0, terminate_timeout=0.5, reason=None)
        return self.snapshot()

    def snapshot(self) -> RuntimeSnapshot:
        return RuntimeSnapshot(
            running=self._running,
            stopping=self._stopping,
            display_available=self._display_buffer is not None,
            process_states=tuple(self._process_state(process) for process in self._processes),
            error_summaries=tuple(self._last_errors)[-10:],
            telemetry=self._latest_telemetry,
            laser_enabled=self._shared_bool(self._laser_enabled),
            manual_mode=self._shared_bool(self._manual_mode),
            relay_active=self._shared_bool(self._relay_flag),
            runtime_control_version=self._runtime_control_version,
            runtime_control_ack_version=self._shared_int(self._control_ack_version),
            auto_relay_armed=self._shared_bool(self._auto_relay_armed),
            calibration_summary=self._calibration_summary,
        )

    def read_display_frame(self) -> np.ndarray | None:
        with self._display_lock:
            if self._display_buffer is None:
                return None
            return self._display_buffer.read()

    def request_relock(self) -> None:
        if self._relock_event is not None:
            self._relock_event.set()
            if self._recorder is not None:
                self._recorder.emit("relock")

    def request_cycle_target(self) -> None:
        if self._cycle_target_event is not None:
            self._cycle_target_event.set()

    def set_laser_enabled(self, enabled: bool) -> None:
        if self._laser_enabled is not None:
            self._laser_enabled.value = int(enabled)

    def toggle_laser(self) -> bool:
        enabled = not self._shared_bool(self._laser_enabled)
        self.set_laser_enabled(enabled)
        return enabled

    def set_manual_mode(self, enabled: bool) -> None:
        if self._manual_mode is not None:
            with self._manual_mode.get_lock():
                self._manual_mode.value = int(enabled)
                self._mode_generation.value += 1
        if not enabled:
            self.request_relock()

    def toggle_manual_mode(self) -> bool:
        enabled = not self._shared_bool(self._manual_mode)
        self.set_manual_mode(enabled)
        return enabled

    def pulse_relay(self) -> None:
        if self._relay_flag is None:
            return
        self._relay_flag.value = 1
        self._relay_off_time = time.perf_counter() + (self._config.relay.pulse_ms / 1000.0)

    def set_auto_relay_armed(self, enabled: bool) -> bool:
        armed = bool(enabled and self._config.relay.auto_fire_enabled)
        if self._auto_relay_armed is not None:
            self._auto_relay_armed.value = int(armed)
        return armed

    def toggle_auto_relay_armed(self) -> bool:
        return self.set_auto_relay_armed(not self._shared_bool(self._auto_relay_armed))

    def close(self) -> None:
        self.stop()

    def _allocate_runtime_resources(self) -> None:
        resolved_log_file = (
            self._config.paths.resolve_path(self._config.flags.log_file)
            if self._config.flags.log_file is not None
            else None
        )
        configure_logging_environment(resolved_log_file, self._config.flags.log_level)

        self._ring_buffer, self._write_index = SharedRingBuffer.create(
            (self._config.camera.height, self._config.camera.width, 3),
            num_slots=self._config.flags.ring_buffer_slots,
            context=self._ctx,
        )
        self._result_queue = self._ctx.Queue(maxsize=1)
        self._error_queue = self._ctx.Queue(maxsize=8)
        self._telemetry_queue = self._ctx.Queue(maxsize=1)
        self._control_queue = self._ctx.Queue(maxsize=1)
        self._control_ack_version = self._ctx.Value("i", self._runtime_control_version)
        self._capture_done_event = self._ctx.Event()
        self._shutdown_event = self._ctx.Event()
        self._display_buffer = None
        if not self._config.flags.headless:
            self._display_buffer = SharedDisplayBuffer.create(
                (self._config.camera.height, self._config.camera.width, 3),
            )
        self._relay_flag = self._ctx.Value("b", 0)
        self._auto_relay_armed = self._ctx.Value("b", 0)
        self._laser_enabled = self._ctx.Value("b", 0)
        self._manual_mode = self._ctx.Value("b", 0)
        self._mode_generation = self._ctx.Value("Q", 0, lock=self._manual_mode.get_lock())
        self._manual_pan = self._ctx.Value("d", 0.0)
        self._manual_tilt = self._ctx.Value("d", 0.0)
        self._laser_boresight_pan = self._ctx.Value(
            "d", float(self._config.laser_boresight.pan_offset_deg)
        )
        self._laser_boresight_tilt = self._ctx.Value(
            "d", float(self._config.laser_boresight.tilt_offset_deg)
        )
        self._relock_event = self._ctx.Event()
        self._cycle_target_event = self._ctx.Event()
        self._restart_counts = {
            "CaptureProcess": 0,
            "InferenceProcess": 0,
            "OutputProcess": 0,
            "PhoneImuProcess": 0,
        }
        self._last_errors = deque(maxlen=64)
        self._latest_telemetry = None

    def _build_process_factories(self) -> None:
        assert self._ring_buffer is not None
        assert self._write_index is not None
        assert self._result_queue is not None
        assert self._error_queue is not None
        assert self._telemetry_queue is not None
        assert self._control_queue is not None
        assert self._control_ack_version is not None
        assert self._capture_done_event is not None
        assert self._shutdown_event is not None

        capture_type, inference_type, output_type, imu_type = self._process_types

        def make_capture() -> mp.Process:
            return capture_type(
                self._ring_buffer.layout,
                self._write_index,
                self._config.source,
                self._config.camera,
                self._capture_done_event,
                self._shutdown_event,
                self._error_queue,
                gpu_preprocess=self._config.flags.gpu_preprocess,
                phone_camera_config=self._config.phone_camera,
                droidcam_config=self._config.droidcam,
                scrcpy_config=self._config.scrcpy,
            )

        def make_inference() -> mp.Process:
            return inference_type(
                self._ring_buffer.layout,
                self._write_index,
                self._result_queue,
                self._capture_done_event,
                self._shutdown_event,
                self._error_queue,
                self._config.mode,
                self._config.target,
                self._config.camera,
                self._config.tracking,
                self._config.models,
                self._config.paths,
                self._config.laser,
                preflight_config=self._config.preflight,
                profile=self._config.flags.profile,
                relock_event=self._relock_event,
                cycle_target_event=self._cycle_target_event,
                command_pan=self._manual_pan,
                command_tilt=self._manual_tilt,
                laser_enabled=self._laser_enabled,
            )

        def make_output() -> mp.Process:
            return output_type(
                self._ring_buffer.layout,
                self._write_index,
                self._result_queue,
                self._shutdown_event,
                self._error_queue,
                self._config.mode,
                self._config.camera,
                self._config.comms,
                self._config.tracking,
                self._config.flags,
                self._config.gimbal,
                servo_control_config=self._config.servo_control,
                search_config=self._config.search,
                display_buffer_layout=(
                    self._display_buffer.layout if self._display_buffer is not None else None
                ),
                telemetry_queue=self._telemetry_queue,
                control_queue=self._control_queue,
                control_ack_version=self._control_ack_version,
                relay_flag=self._relay_flag,
                relay_config=self._config.relay,
                auto_relay_armed=self._auto_relay_armed,
                log_dir=self._config.paths.resolved_log_dir(),
                measure_playback=self._measure_playback,
                laser_enabled=self._laser_enabled,
                manual_mode=self._manual_mode,
                mode_generation=self._mode_generation,
                manual_pan=self._manual_pan,
                manual_tilt=self._manual_tilt,
                laser_boresight_pan=self._laser_boresight_pan,
                laser_boresight_tilt=self._laser_boresight_tilt,
            )

        def make_phone_imu() -> mp.Process:
            return imu_type(
                self._config.phone_imu,
                self._shutdown_event,
                self._error_queue,
            )

        self._process_factories = {
            "CaptureProcess": make_capture,
            "InferenceProcess": make_inference,
            "OutputProcess": make_output,
            "PhoneImuProcess": make_phone_imu,
        }

    def _cleanup_resources(self) -> None:
        with self._display_lock:
            if self._display_buffer is not None:
                try:
                    self._display_buffer.cleanup()
                except Exception as exc:
                    LOGGER.warning("Error during display buffer cleanup: %s", exc)
                self._display_buffer = None
        if self._ring_buffer is not None:
            try:
                self._ring_buffer.cleanup()
            except Exception as exc:
                LOGGER.warning("Error during ring buffer cleanup: %s", exc)
        self._display_buffer = None
        self._ring_buffer = None
        self._write_index = None
        for channel in (
            self._result_queue,
            self._error_queue,
            self._telemetry_queue,
            self._control_queue,
        ):
            if channel is not None:
                # Never wait for a queue feeder whose consumer has exited.
                try:
                    channel.cancel_join_thread()
                    channel.close()
                except Exception as exc:
                    LOGGER.warning("Error during queue cleanup: %s", exc)
        self._result_queue = None
        self._error_queue = None
        self._telemetry_queue = None
        self._control_queue = None
        self._control_ack_version = None
        self._capture_done_event = None
        self._shutdown_event = None
        self._relay_flag = None
        self._auto_relay_armed = None
        self._laser_enabled = None
        self._manual_mode = None
        self._mode_generation = None
        self._manual_pan = None
        self._manual_tilt = None
        self._laser_boresight_pan = None
        self._laser_boresight_tilt = None
        self._relock_event = None
        self._cycle_target_event = None
        self._process_factories = {}
        self._ownership.close()

    def _drain_errors(self) -> list[ProcessErrorReport]:
        if self._error_queue is None:
            return []
        return drain_error_reports(self._error_queue)

    def _drain_telemetry(self) -> None:
        if self._telemetry_queue is None:
            return
        while True:
            try:
                item = self._telemetry_queue.get_nowait()
                if isinstance(item, TransportTelemetry):
                    if self._recorder is not None:
                        self._recorder.emit(
                            "transport_snapshot",
                            observation_host_ns=item.host_timestamp_ns,
                            reconnects=item.reconnects,
                            safe_stops=item.safe_stop_attempts,
                            transport_counters_final=item.counters_final,
                        )
                else:
                    self._latest_telemetry = item
            except Empty:
                return

    def _finish_recording(self, status, reason):
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            recorder.finish(status, reason=reason)

    def _record_telemetry(self):
        telemetry = self._latest_telemetry
        if self._recorder is None or telemetry is None:
            return
        identity = (telemetry.frame_id, telemetry.timestamp_ns)
        if identity == self._recorded_frame:
            return
        self._recorded_frame = identity
        counters = {
            name: getattr(telemetry, name, None)
            for name in (
                "detector_runs",
                "processed_frames",
                "producer_drops",
                "consumer_skips",
                "reconnects",
                "clipping_count",
                "safe_stops",
            )
        }
        self._recorder.emit(
            "frame",
            frame_id=telemetry.frame_id,
            frame_timestamp_ns=telemetry.timestamp_ns,
            capture_age_ms=telemetry.capture_age_ms,
            total_latency_ms=telemetry.total_latency_ms,
            inference_ms=telemetry.inference_ms,
            confidence=telemetry.confidence,
            source_timestamp_ns=getattr(telemetry, "source_timestamp_ns", None),
            source_clock_domain_id=SOURCE_CLOCK_DOMAINS.index(
                getattr(telemetry, "source_clock_domain", "unknown")
            ),
            last_true_measurement_ns=getattr(telemetry, "last_true_measurement_ns", None),
            measurement_age_ms=getattr(telemetry, "measurement_age_ms", None),
            prediction_std_px=getattr(telemetry, "prediction_std_px", None),
            **counters,
        )
        if telemetry.target_acquired != self._recorded_acquired or (
            telemetry.target_acquired and telemetry.track_id != self._recorded_track_id
        ):
            self._recorder.emit(
                "lock" if telemetry.target_acquired else "unlock", track_id=telemetry.track_id
            )
            self._recorded_acquired = telemetry.target_acquired
            self._recorded_track_id = telemetry.track_id
        for name, kind in (
            ("reconnects", "reconnect"),
            ("clipping_count", "clipping"),
            ("safe_stops", "safe_stop"),
        ):
            value = counters[name]
            if value is not None and value > self._recorded_counters.get(name, 0):
                self._recorder.emit(kind, count=value - self._recorded_counters.get(name, 0))
            if value is not None:
                self._recorded_counters[name] = value

    def _record_errors(self, reports: list[ProcessErrorReport]) -> None:
        for report in reports:
            self._last_errors.append(f"{report.process_name}: {report.summary}")

    def _shutdown_event_set(self) -> None:
        if self._shutdown_event is not None:
            self._shutdown_event.set()

    def _expire_relay_pulse(self) -> None:
        if (
            self._relay_flag is not None
            and self._relay_flag.value
            and self._relay_off_time > 0.0
            and time.perf_counter() >= self._relay_off_time
        ):
            self._relay_flag.value = 0
            self._relay_off_time = 0.0

    def _process_state(self, process: mp.Process) -> ProcessState:
        return ProcessState(
            name=process.name,
            pid=getattr(process, "pid", None),
            alive=process.is_alive(),
            exitcode=getattr(process, "exitcode", None),
            restarts=self._restart_counts.get(process.name, 0),
        )

    @staticmethod
    def _shared_bool(value: Any | None) -> bool:
        return bool(value is not None and value.value)

    @staticmethod
    def _shared_int(value: Any | None) -> int:
        return int(value.value) if value is not None else 0
