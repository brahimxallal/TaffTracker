from __future__ import annotations

import logging
import multiprocessing as mp
import threading
import time
from contextlib import ExitStack
from dataclasses import replace
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from queue import Empty
from traceback import format_exc

from src.config import (
    CameraConfig,
    CommConfig,
    GimbalConfig,
    Mode,
    RelayConfig,
    RuntimeFlags,
    SearchConfig,
    ServoControlConfig,
    TrackingConfig,
)
from src.output.auto_controller import (
    AutoControllerConfig,
    AutoControllerState,
    compute_auto_command,
)
from src.output.command_smoother import BacklashCompensator, CommandSlewLimiter
from src.output.diagnostics import draw_diagnostics, get_transport_status
from src.output.manual_control import (
    ManualVelocityTracker,
    boost_manual_velocity,
)
from src.output.manual_loop import ManualLoopConfig, run_manual_tick_loop
from src.output.relock_diagnostics import RelockDiagnostics
from src.output.sender_factory import create_sender
from src.output.telemetry import write_metrics_summary
from src.output.transport_writer import TransportWriter
from src.output.visualizer import FrameSmoother, draw_overlay
from src.shared.display_buffer import DisplayBufferLayout, SharedDisplayBuffer
from src.shared.logging_config import configure_process_logging
from src.shared.profiler import StageProfiler
from src.shared.protocol import (
    FLAG_LASER_ON,
    FLAG_RELAY_ON,
    QUALITY_FLAG_MANUAL,
    QUALITY_VALUE_MASK,
    build_state_flags,
    encode_packet_v2,
)
from src.shared.ring_buffer import RingBufferLayout, SharedRingBuffer
from src.shared.runtime_control import OutputRuntimeTuning
from src.shared.telemetry import RuntimeTelemetry, TransportTelemetry, put_latest, put_terminal
from src.shared.types import ProcessErrorReport, TrackingMessage
from src.shared.windows_timer import WindowsTimerResolution

LOGGER = logging.getLogger("output")


class OutputProcess(mp.Process):
    def __init__(
        self,
        layout: RingBufferLayout,
        write_index,
        result_queue: mp.Queue,
        shutdown_event: mp.synchronize.Event,
        error_queue: mp.Queue,
        mode: Mode,
        camera_config: CameraConfig,
        comm_config: CommConfig,
        tracking_config: TrackingConfig,
        flags: RuntimeFlags | None = None,
        gimbal_config: GimbalConfig | None = None,
        servo_control_config: ServoControlConfig | None = None,
        search_config: SearchConfig | None = None,
        display_queue: mp.Queue | None = None,
        display_buffer_layout: DisplayBufferLayout | None = None,
        telemetry_queue: mp.Queue | None = None,
        control_queue: mp.Queue | None = None,
        control_ack_version: Synchronized | None = None,
        relay_flag: Synchronized | None = None,
        relay_config: RelayConfig | None = None,
        laser_enabled: Synchronized | None = None,
        manual_mode: Synchronized | None = None,
        manual_pan: Synchronized | None = None,
        manual_tilt: Synchronized | None = None,
        laser_boresight_pan: Synchronized | None = None,
        laser_boresight_tilt: Synchronized | None = None,
        log_dir: Path = Path("logs"),
        measure_playback: bool = False,
        mode_generation: Synchronized | None = None,
        auto_relay_armed: Synchronized | None = None,
    ) -> None:
        super().__init__(name="OutputProcess")
        self._layout = layout
        self._write_index = write_index
        self._result_queue = result_queue
        self._shutdown_event = shutdown_event
        self._error_queue = error_queue
        self._display_queue = display_queue
        self._display_buffer_layout = display_buffer_layout
        self._telemetry_queue = telemetry_queue
        self._control_queue = control_queue
        self._control_ack_version = control_ack_version
        self._relay_flag = relay_flag
        self._relay_config = relay_config or RelayConfig()
        self._auto_relay_armed = auto_relay_armed
        self._laser_enabled = laser_enabled
        self._manual_mode = manual_mode
        self._mode_generation = mode_generation
        self._manual_pan = manual_pan
        self._manual_tilt = manual_tilt
        self._laser_boresight_pan = laser_boresight_pan
        self._laser_boresight_tilt = laser_boresight_tilt
        self._mode = mode
        self._camera_config = camera_config
        self._comm_config = comm_config
        self._log_dir = log_dir
        self._measure_playback = measure_playback
        self._tracking_config = tracking_config
        self._flags = flags or RuntimeFlags()
        self._gimbal_config = gimbal_config or GimbalConfig()
        self._servo_control_config = servo_control_config or ServoControlConfig()
        self._search_config = search_config or SearchConfig()
        self._frames_processed = 0
        self._encoder_clipping_count = 0
        self._transport_snapshot = None
        self._terminal_telemetry_queued = None
        self._last_log_time = time.perf_counter()
        self._center_pixel = (camera_config.width / 2.0, camera_config.height / 2.0)
        # Auto-mode controller state lives in a dedicated dataclass so
        # the integrator + derivative history can be unit-tested as a
        # plain step function (see src/output/auto_controller.py).
        self._auto_controller_state = AutoControllerState()
        self._auto_controller_config = AutoControllerConfig.from_configs(
            self._gimbal_config, self._servo_control_config, self._search_config
        )
        # Manual-mode velocity history is owned by ManualVelocityTracker.
        self._manual_velocity_tracker = ManualVelocityTracker()
        self._manual_command_limiter = CommandSlewLimiter()
        self._manual_command_limiter_timestamp_ns: int | None = None
        self._auto_output_command_limiter = CommandSlewLimiter()
        self._backlash_compensator = BacklashCompensator()
        self._last_auto_output_pan_deg: float | None = None
        self._last_auto_output_tilt_deg: float | None = None
        self._last_auto_output_timestamp_ns: int | None = None
        self._auto_relay_until_ns = 0
        self._auto_fire_previous_target_acquired = False
        self._relock_diagnostics = RelockDiagnostics(
            logger=LOGGER,
            micro_loss_window_s=self._servo_control_config.micro_relock_window_s,
        )

    # --- Backward-compat properties for existing tests that reach into
    # the per-frame controller state. New code should use
    # self._auto_controller_state directly.
    @property
    def _pi_integral_pan(self) -> float:
        return self._auto_controller_state.pi_integral_pan

    @_pi_integral_pan.setter
    def _pi_integral_pan(self, value: float) -> None:
        self._auto_controller_state.pi_integral_pan = value

    @property
    def _pi_integral_tilt(self) -> float:
        return self._auto_controller_state.pi_integral_tilt

    @_pi_integral_tilt.setter
    def _pi_integral_tilt(self, value: float) -> None:
        self._auto_controller_state.pi_integral_tilt = value

    def _read_laser_boresight_pan(self) -> float:
        if self._laser_boresight_pan is None:
            return 0.0
        return float(self._laser_boresight_pan.value)

    def _read_laser_boresight_tilt(self) -> float:
        if self._laser_boresight_tilt is None:
            return 0.0
        return float(self._laser_boresight_tilt.value)

    def _drain_runtime_controls(self) -> None:
        if self._control_queue is None:
            return
        latest: OutputRuntimeTuning | None = None
        while True:
            try:
                command = self._control_queue.get_nowait()
            except Empty:
                break
            if isinstance(command, OutputRuntimeTuning):
                latest = command
        if latest is not None:
            self._apply_runtime_tuning(latest)

    def _apply_runtime_tuning(self, command: OutputRuntimeTuning) -> None:
        self._tracking_config = replace(
            self._tracking_config,
            hold_time_s=command.hold_time_s,
        )
        self._gimbal_config = replace(
            self._gimbal_config,
            kp=command.gimbal_kp,
            ki=command.gimbal_ki,
            kd=command.gimbal_kd,
            deadband_deg=command.gimbal_deadband_deg,
            slew_limit_dps=command.gimbal_slew_limit_dps,
            kp_near=command.gimbal_kp_near,
            kp_far=command.gimbal_kp_far,
            predictive_lead_s=command.gimbal_predictive_lead_s,
        )
        self._auto_controller_config = AutoControllerConfig.from_configs(
            self._gimbal_config,
            self._servo_control_config,
            self._search_config,
        )
        if self._control_ack_version is not None:
            self._control_ack_version.value = command.version

    def _is_laser_enabled(self) -> bool:
        return self._laser_enabled is None or bool(self._laser_enabled.value)

    def _is_auto_relay_active(self, message: TrackingMessage) -> bool:
        if self._auto_relay_armed is not None and not self._auto_relay_armed.value:
            self._auto_fire_previous_target_acquired = False
            self._auto_relay_until_ns = 0
            return False
        if not self._relay_config.auto_fire_enabled:
            self._auto_fire_previous_target_acquired = message.target_acquired
            return False

        if message.target_acquired and not self._auto_fire_previous_target_acquired:
            pulse_ns = self._relay_config.auto_fire_pulse_ms * 1_000_000
            self._auto_relay_until_ns = max(
                self._auto_relay_until_ns,
                message.timestamp_ns + pulse_ns,
            )
        self._auto_fire_previous_target_acquired = message.target_acquired
        return message.timestamp_ns < self._auto_relay_until_ns

    def _boost_manual_velocity(self, velocity_dps: float) -> float:
        # Thin wrapper around src.output.manual_control.boost_manual_velocity;
        # keeps existing call sites unchanged.
        return boost_manual_velocity(
            velocity_dps,
            self._servo_control_config.manual_response_velocity_floor_dps,
        )

    def _manual_tick_loop(
        self,
        sender,
        send_lock: threading.Lock,
        shutdown_event: mp.synchronize.Event,
    ) -> None:
        """100 Hz manual packet producer, decoupled from inference frame rate.

        Thin delegate over :func:`src.output.manual_loop.run_manual_tick_loop`.
        Production publishes to TransportWriter. The direct-sender delegate
        remains available for the standalone manual-loop API.
        """

        def _get_next_sequence() -> int:
            with send_lock:
                seq = self._manual_sequence
                self._manual_sequence = (seq + 1) & 0xFFFF
            return seq

        writer = sender if isinstance(sender, TransportWriter) else None

        with WindowsTimerResolution(period_ms=1):
            run_manual_tick_loop(
                sender=sender,
                shutdown_event=shutdown_event,
                manual_mode=self._manual_mode,
                manual_pan=self._manual_pan,
                manual_tilt=self._manual_tilt,
                relay_flag=self._relay_flag,
                laser_enabled=self._laser_enabled,
                loop_config=ManualLoopConfig.from_configs(
                    self._gimbal_config, self._servo_control_config
                ),
                get_next_sequence=_get_next_sequence,
                submit_packet=(
                    lambda packet, generation: writer.submit(
                        packet, manual=True, generation=generation
                    )
                )
                if writer is not None
                else None,
                get_mode_generation=(lambda: writer.mode_snapshot()[1])
                if writer is not None
                else None,
            )

    def run(self) -> None:
        import sys

        def _excepthook(etype, value, tb):
            import traceback

            LOGGER.error(
                "Uncaught exception in OutputProcess: %s",
                "".join(traceback.format_exception(etype, value, tb)),
            )

        sys.excepthook = _excepthook
        configure_process_logging()
        sender = None
        writer = None
        writer_started = False
        display_buffer = None
        profiler = None
        timing = None
        _display_drops = _display_total = 0
        run_start = 0.0
        resources = ExitStack()

        def close_transport():
            if writer_started:
                if not writer.stop():
                    LOGGER.warning(
                        "Transport writer retains close ownership until its write finishes"
                    )
            elif sender is not None:
                sender.close()

        resources.callback(close_transport)
        try:
            sender = (
                self._create_sender()
                if self._mode == "camera" and self._comm_config.enabled
                else None
            )
            ring_buffer = SharedRingBuffer.attach(self._layout, self._write_index)
            resources.callback(ring_buffer.close)
            if self._display_buffer_layout is not None:
                display_buffer = SharedDisplayBuffer.attach(self._display_buffer_layout)
                resources.callback(display_buffer.close)
            use_display = not self._flags.headless and (
                display_buffer is not None or self._display_queue is not None
            )
            profiler = StageProfiler(window_size=256, enabled=self._flags.profile)
            timing = None
            if self._measure_playback:
                from src.output.playback_timing import PlaybackTiming

                timing = PlaybackTiming(self._log_dir)
            _frame_smoother = FrameSmoother()
            run_start = time.perf_counter()

            writer = (
                TransportWriter(
                    sender,
                    manual_mode=self._manual_mode,
                    mode_generation=self._mode_generation,
                    shutdown_event=self._shutdown_event,
                    profiler=profiler,
                )
                if sender is not None
                else None
            )
            if writer is not None:
                writer.start()
                writer_started = True
            last_valid_message: TrackingMessage | None = None

            # Manual tick thread: emits packets at 100 Hz independent of inference
            self._manual_sequence = 0
            send_lock = threading.Lock()
            manual_thread = threading.Thread(
                target=self._manual_tick_loop,
                args=(writer, send_lock, self._shutdown_event),
                name="ManualTick",
                daemon=True,
            )
            manual_thread.start()
            resources.callback(manual_thread.join, timeout=1.0)
            _display_drops = 0
            _display_total = 0
            _display_drop_window_count = 0
            _display_drop_window_total = 0
            _display_drop_window_start = time.perf_counter()
            # Display throttle: render every Nth frame. Use every frame so the live
            # preview matches the 60 FPS tracker instead of looking artificially choppy.
            _DISPLAY_RENDER_DIVISOR = 1
            _display_frame_counter = -1  # starts at -1 so first frame (→0) always renders
            # Diagnostic HUD accumulators
            _diag_lock_frames = 0
            _diag_total_frames = 0
            _diag_latency_sum = 0.0
            _diag_latency_max = 0.0
            _last_telemetry_time = 0.0
            _TELEMETRY_INTERVAL_S = 1.0 / 20.0

            resources.enter_context(WindowsTimerResolution(period_ms=1))
            while not self._shutdown_event.is_set():
                self._drain_runtime_controls()
                try:
                    message = self._result_queue.get(timeout=0.05)
                except Empty:
                    continue

                if message is None:
                    break
                if timing is not None:
                    timing.observe(message.frame_id, time.perf_counter_ns())

                outbound = self._apply_fail_safe(message, last_valid_message)
                if outbound.target_acquired:
                    last_valid_message = outbound

                # Diagnostic accumulators
                _diag_total_frames += 1
                if outbound.target_acquired:
                    _diag_lock_frames += 1
                _diag_latency_sum += outbound.total_latency_ms
                _diag_latency_max = max(_diag_latency_max, outbound.total_latency_ms)

                if writer is not None:
                    is_manual_now, generation = writer.mode_snapshot()
                    if not is_manual_now:
                        writer.submit(
                            self._encode_packet(outbound, 0), manual=False, generation=generation
                        )

                if use_display:
                    _display_frame_counter += 1
                    # Throttle: only render + enqueue every Nth frame
                    if _display_frame_counter % _DISPLAY_RENDER_DIVISOR == 0:
                        record = ring_buffer.read_frame(outbound.frame_id, copy=True)
                        if record is None:
                            record = ring_buffer.read_latest(copy=True)
                        if record is not None:
                            is_manual = self._manual_mode is not None and bool(
                                self._manual_mode.value
                            )
                            frame = draw_overlay(
                                record.frame,
                                outbound,
                                manual_mode=is_manual,
                                laser_enabled=self._is_laser_enabled(),
                                smoother=_frame_smoother,
                            )
                            # Diagnostic HUD (bottom-left)
                            transport_label, transport_color = get_transport_status(sender)
                            draw_diagnostics(
                                frame,
                                _diag_lock_frames,
                                _diag_total_frames,
                                _diag_latency_sum,
                                _diag_latency_max,
                                _display_drops,
                                _display_total,
                                transport_label,
                                transport_color,
                            )
                            if display_buffer is not None:
                                display_buffer.write(frame)
                            elif self._display_queue is not None:
                                try:
                                    self._display_queue.put_nowait(frame)
                                except Exception:
                                    try:
                                        self._display_queue.get_nowait()
                                    except Exception:
                                        pass
                                    try:
                                        self._display_queue.put_nowait(frame)
                                    except Exception:
                                        pass
                                    _display_drops += 1
                                    _display_drop_window_count += 1
                            _display_drop_window_total += 1
                            _display_total += 1

                            now = time.perf_counter()
                            if now - _display_drop_window_start >= 1.0:
                                if _display_drop_window_count > 0:
                                    drop_pct = (
                                        _display_drop_window_count
                                        / max(1, _display_drop_window_total)
                                    ) * 100.0
                                    LOGGER.warning(
                                        "Display backpressure: dropped %d/%d frames in the last %.1fs (%.1f%%)",
                                        _display_drop_window_count,
                                        _display_drop_window_total,
                                        now - _display_drop_window_start,
                                        drop_pct,
                                    )
                                _display_drop_window_count = 0
                                _display_drop_window_total = 0
                                _display_drop_window_start = now
                # Performance monitoring
                self._frames_processed += 1
                if self._frames_processed % 300 == 0:
                    current_time = time.perf_counter()
                    elapsed = current_time - self._last_log_time
                    fps = self._frames_processed / elapsed if elapsed > 0 else 0
                    drop_pct = (_display_drops / max(1, _display_total)) * 100.0
                    LOGGER.info(
                        "Output FPS: %.1f | display drops: %d/%d (%.1f%%)",
                        fps,
                        _display_drops,
                        _display_total,
                        drop_pct,
                    )
                    self._frames_processed = 0
                    self._last_log_time = current_time
                    _display_drops = 0
                    _display_total = 0
                    _diag_latency_max = 0.0

                now = time.perf_counter()
                if (
                    self._telemetry_queue is not None
                    and now - _last_telemetry_time >= _TELEMETRY_INTERVAL_S
                ):
                    transport_label, _transport_color = get_transport_status(sender)
                    transport_snapshot = writer.telemetry_snapshot() if writer is not None else None
                    put_latest(
                        self._telemetry_queue,
                        RuntimeTelemetry(
                            frame_id=outbound.frame_id,
                            timestamp_ns=outbound.timestamp_ns,
                            target_kind=outbound.target_kind,
                            target_acquired=outbound.target_acquired,
                            state_source=outbound.state_source,
                            track_id=outbound.track_id,
                            confidence=outbound.confidence,
                            filtered_pixel=outbound.filtered_pixel,
                            filtered_angles=outbound.filtered_angles,
                            fps=outbound.fps,
                            inference_ms=outbound.inference_ms,
                            tracking_ms=outbound.tracking_ms,
                            postprocess_ms=outbound.postprocess_ms,
                            wait_ms=outbound.wait_ms,
                            total_latency_ms=outbound.total_latency_ms,
                            transport_status=transport_label,
                            packet_sequence=writer.next_sequence if writer is not None else 0,
                            lock_frames=_diag_lock_frames,
                            total_frames=_diag_total_frames,
                            display_drops=_display_drops,
                            display_total=_display_total,
                            capture_age_ms=outbound.capture_age_ms,
                            skipped_frames=outbound.skipped_frames,
                            source_timestamp_ns=outbound.source_timestamp_ns,
                            source_clock_domain=outbound.source_clock_domain,
                            detector_runs=outbound.detector_runs,
                            processed_frames=outbound.processed_frames,
                            producer_drops=outbound.producer_drops,
                            consumer_skips=outbound.consumer_skips,
                            last_true_measurement_ns=outbound.last_true_measurement_ns,
                            measurement_age_ms=outbound.measurement_age_ms,
                            prediction_std_px=outbound.prediction_std_px,
                            clipping_count=self._encoder_clipping_count,
                            reconnects=transport_snapshot["reconnects"]
                            if transport_snapshot is not None
                            else None,
                            safe_stops=transport_snapshot["safe_stop_attempts"]
                            if transport_snapshot is not None
                            else None,
                        ),
                    )
                    _last_telemetry_time = now
        except BaseException as exc:
            LOGGER.exception("Output process failed")
            self._report_error(exc)
            self._shutdown_event.set()
        finally:
            self._shutdown_event.set()
            try:
                # Stop/join the packet owner before sampling terminal counters or
                # performing shutdown-only file I/O. No delivery is inferred.
                resources.close()
            finally:
                if writer is not None:
                    self._transport_snapshot = writer.telemetry_snapshot()
                    self._terminal_telemetry_queued = put_terminal(
                        self._telemetry_queue, TransportTelemetry(**self._transport_snapshot)
                    )
                    if not self._terminal_telemetry_queued:
                        LOGGER.warning(
                            "Terminal transport telemetry was not queued within shutdown budget"
                        )
                if profiler is not None:
                    self._write_metrics_summary(
                        profiler, sender, run_start, _display_drops, _display_total
                    )
                if timing is not None:
                    timing.write_summary()

    def _write_metrics_summary(
        self,
        profiler: StageProfiler,
        sender,
        run_start: float,
        display_drops: int,
        display_total: int,
    ) -> None:
        # Thin wrapper around src.output.telemetry.write_metrics_summary.
        # Kept as an instance method so existing call sites stay unchanged.
        write_metrics_summary(
            profiler,
            sender,
            run_start,
            display_drops,
            display_total,
            log_dir=self._log_dir,
            transport_snapshot=self._transport_snapshot,
            encoder_clipping_count=self._encoder_clipping_count,
            terminal_telemetry_queued=self._terminal_telemetry_queued,
        )

    def _reset_manual_command_history(self) -> None:
        self._manual_velocity_tracker.reset()
        self._manual_command_limiter.reset()
        self._manual_command_limiter_timestamp_ns = None

    def _reset_auto_output_history(self) -> None:
        self._auto_output_command_limiter.reset()
        self._backlash_compensator.reset()
        self._last_auto_output_pan_deg = None
        self._last_auto_output_tilt_deg = None
        self._last_auto_output_timestamp_ns = None

    def _auto_output_dt_s(self, message: TrackingMessage) -> float:
        fallback = 1.0 / max(message.fps, 1.0) if message.fps > 0 else 1.0 / 60.0
        if (
            self._last_auto_output_timestamp_ns is None
            or message.timestamp_ns <= self._last_auto_output_timestamp_ns
        ):
            return fallback
        return min((message.timestamp_ns - self._last_auto_output_timestamp_ns) / 1e9, 0.1)

    def _limit_and_measure_auto_output_command(
        self,
        pan_deg: float,
        tilt_deg: float,
        message: TrackingMessage,
    ) -> tuple[float, float, float, float]:
        if message.state_source == "center":
            self._reset_auto_output_history()

        dt_s = self._auto_output_dt_s(message)
        pan_deg, tilt_deg = self._backlash_compensator.compensate(
            pan_deg,
            tilt_deg,
            dt_s=dt_s,
            enabled=self._servo_control_config.backlash_compensation_enabled,
            pan_deg_amount=self._servo_control_config.backlash_pan_deg,
            tilt_deg_amount=self._servo_control_config.backlash_tilt_deg,
            min_step_deg=self._servo_control_config.backlash_min_step_deg,
            pulse_decay_dps=self._servo_control_config.backlash_pulse_decay_dps,
        )
        pan_deg, tilt_deg = self._auto_output_command_limiter.limit(
            pan_deg,
            tilt_deg,
            dt_s=dt_s,
            limit_dps=self._servo_control_config.auto_command_slew_limit_dps,
        )

        if (
            self._last_auto_output_timestamp_ns is None
            or self._last_auto_output_pan_deg is None
            or self._last_auto_output_tilt_deg is None
            or message.timestamp_ns <= self._last_auto_output_timestamp_ns
        ):
            pan_vel_dps = 0.0
            tilt_vel_dps = 0.0
        else:
            pan_vel_dps = (pan_deg - self._last_auto_output_pan_deg) / dt_s if dt_s > 0 else 0.0
            tilt_vel_dps = (tilt_deg - self._last_auto_output_tilt_deg) / dt_s if dt_s > 0 else 0.0

        self._last_auto_output_pan_deg = pan_deg
        self._last_auto_output_tilt_deg = tilt_deg
        self._last_auto_output_timestamp_ns = message.timestamp_ns
        return pan_deg, tilt_deg, pan_vel_dps, tilt_vel_dps

    def _record_auto_command(
        self,
        pan_deg: float,
        tilt_deg: float,
        pan_sign: float,
        tilt_sign: float,
    ) -> None:
        """Mirror the latest auto command into the shared manual values.

        Ensures a smooth handoff when the user toggles manual mode on —
        the gimbal resumes from where auto tracking left it.
        """
        if self._manual_pan is not None:
            self._manual_pan.value = pan_deg * pan_sign
        if self._manual_tilt is not None:
            self._manual_tilt.value = tilt_deg * tilt_sign

    def _compute_manual_velocity_dps(
        self,
        pan_deg: float,
        tilt_deg: float,
        timestamp_ns: int,
    ) -> tuple[float, float]:
        return self._manual_velocity_tracker.compute_velocity_dps(pan_deg, tilt_deg, timestamp_ns)

    def _create_sender(self):
        # Thin wrapper around src.output.sender_factory.create_sender.
        return create_sender(self._comm_config)

    def _apply_fail_safe(
        self, message: TrackingMessage, last_valid_message: TrackingMessage | None
    ) -> TrackingMessage:
        if message.target_acquired:
            return message
        if last_valid_message is None:
            return self._center_message(message)

        hold_elapsed_s = (message.timestamp_ns - last_valid_message.timestamp_ns) / 1_000_000_000.0
        hold_time = (
            message.hold_time_s
            if message.hold_time_s is not None
            else self._tracking_config.hold_time_s
        )
        if message.filtered_angles is not None and (
            hold_elapsed_s <= hold_time or self._search_config.enabled
        ):
            return message
        return self._center_message(message)

    def _center_message(self, message: TrackingMessage) -> TrackingMessage:
        return replace(
            message,
            state_source="center",
            track_id=None,
            confidence=0.0,
            raw_pixel=None,
            filtered_pixel=self._center_pixel,
            raw_angles=None,
            filtered_angles=(0.0, 0.0),
            servo_angles=(0.0, 0.0),
            servo_angular_velocity=(0.0, 0.0),
            filtered_velocity=None,
            angular_velocity=None,
        )

    def _encode_packet(self, message: TrackingMessage, sequence: int) -> bytes:
        pan_sign = -1.0 if self._gimbal_config.invert_pan else 1.0
        tilt_sign = -1.0 if self._gimbal_config.invert_tilt else 1.0
        pan_lim = self._gimbal_config.pan_limit_deg
        tilt_lim = self._gimbal_config.tilt_limit_deg
        is_manual = self._manual_mode is not None and bool(self._manual_mode.value)
        laser_enabled = self._is_laser_enabled()
        packet_clipped = False

        # --- Manual mode: bypass all controllers, send absolute angles ---
        if is_manual:
            manual_pan_deg = self._manual_pan.value if self._manual_pan is not None else 0.0
            manual_tilt_deg = self._manual_tilt.value if self._manual_tilt is not None else 0.0
            packet_clipped = abs(manual_pan_deg) > pan_lim or abs(manual_tilt_deg) > tilt_lim
            manual_pan_deg = max(-pan_lim, min(pan_lim, manual_pan_deg))
            manual_tilt_deg = max(-tilt_lim, min(tilt_lim, manual_tilt_deg))
            if self._manual_pan is not None:
                self._manual_pan.value = manual_pan_deg
            if self._manual_tilt is not None:
                self._manual_tilt.value = manual_tilt_deg

            pan_deg = manual_pan_deg * pan_sign
            tilt_deg = manual_tilt_deg * tilt_sign
            if self._manual_command_limiter_timestamp_ns is None:
                manual_dt_s = 1.0 / max(message.fps, 1.0) if message.fps > 0 else 0.01
            else:
                manual_dt_s = min(
                    max(
                        (message.timestamp_ns - self._manual_command_limiter_timestamp_ns) / 1e9,
                        0.0,
                    ),
                    0.1,
                )
            self._manual_command_limiter_timestamp_ns = message.timestamp_ns
            pan_deg, tilt_deg = self._manual_command_limiter.limit(
                pan_deg,
                tilt_deg,
                dt_s=manual_dt_s,
                limit_dps=self._servo_control_config.manual_command_slew_limit_dps,
            )
            pan_vel_dps, tilt_vel_dps = self._compute_manual_velocity_dps(
                pan_deg,
                tilt_deg,
                message.timestamp_ns,
            )
            pan_vel_dps = self._boost_manual_velocity(pan_vel_dps)
            tilt_vel_dps = self._boost_manual_velocity(tilt_vel_dps)
            self._auto_controller_state.reset()
            self._reset_auto_output_history()
            confidence_value = 0.0
            vel_mag_dps = (pan_vel_dps * pan_vel_dps + tilt_vel_dps * tilt_vel_dps) ** 0.5
            state = build_state_flags(
                state_source="measurement",
                target_acquired=False,
                confidence=0.0,
                velocity_magnitude_dps=vel_mag_dps,
                is_occlusion_recovery=False,
            )
            quality = QUALITY_FLAG_MANUAL
            pan_vel_cdps = int(round(pan_vel_dps * 100.0))
            tilt_vel_cdps = int(round(tilt_vel_dps * 100.0))
        elif not is_manual:
            self._reset_manual_command_history()
            pan_deg, tilt_deg = compute_auto_command(
                message=message,
                state=self._auto_controller_state,
                config=self._auto_controller_config,
                now_ns=time.perf_counter_ns(),
            )

        # Laser boresight offset: physical angular offset between the laser
        # emitter and the camera lens. Applied to auto-tracking commands only —
        # manual mode honours the user's explicit angle, not a tracking aim.
        if not is_manual:
            pan_deg += self._read_laser_boresight_pan() * pan_sign
            tilt_deg += self._read_laser_boresight_tilt() * tilt_sign

        packet_clipped |= abs(pan_deg) > pan_lim or abs(tilt_deg) > tilt_lim
        pan_deg = max(-pan_lim, min(pan_lim, pan_deg))
        tilt_deg = max(-tilt_lim, min(tilt_lim, tilt_deg))
        if not is_manual:
            pan_deg, tilt_deg, pan_vel_dps, tilt_vel_dps = (
                self._limit_and_measure_auto_output_command(pan_deg, tilt_deg, message)
            )
            packet_clipped |= abs(pan_deg) > pan_lim or abs(tilt_deg) > tilt_lim
            pan_deg = max(-pan_lim, min(pan_lim, pan_deg))
            tilt_deg = max(-tilt_lim, min(tilt_lim, tilt_deg))
            self._record_auto_command(pan_deg, tilt_deg, pan_sign, tilt_sign)
        self._encoder_clipping_count += int(packet_clipped)

        pan_centideg = int(round(pan_deg * 100.0))
        tilt_centideg = int(round(tilt_deg * 100.0))
        confidence = int(
            max(0.0, min(1.0, confidence_value if is_manual else message.confidence)) * 255.0
        )

        if not is_manual:
            pan_vel_cdps = int(round(pan_vel_dps * 100.0))
            tilt_vel_cdps = int(round(tilt_vel_dps * 100.0))

            vel_mag_dps = (pan_vel_dps**2 + tilt_vel_dps**2) ** 0.5
            state = build_state_flags(
                state_source=message.state_source,
                target_acquired=message.target_acquired,
                confidence=message.confidence,
                velocity_magnitude_dps=vel_mag_dps,
                is_occlusion_recovery=message.is_occlusion_recovery,
            )
            quality = int(max(0.0, min(1.0, message.confidence)) * QUALITY_VALUE_MASK)
        if laser_enabled and (is_manual or message.target_acquired):
            state |= FLAG_LASER_ON
        manual_relay_active = self._relay_flag is not None and self._relay_flag.value
        auto_relay_active = not is_manual and self._is_auto_relay_active(message)
        if manual_relay_active or auto_relay_active:
            state |= FLAG_RELAY_ON
        if not is_manual:
            self._relock_diagnostics.observe(
                message,
                command_deg=(pan_deg, tilt_deg),
                velocity_dps=(pan_vel_dps, tilt_vel_dps),
                state_flags=state,
            )
        latency = int(min(255, max(0, round(message.total_latency_ms))))

        return encode_packet_v2(
            sequence=sequence,
            timestamp_ms=(message.timestamp_ns // 1_000_000) & 0xFFFFFFFF,
            pan=pan_centideg,
            tilt=tilt_centideg,
            pan_vel=pan_vel_cdps,
            tilt_vel=tilt_vel_cdps,
            confidence=confidence,
            state=state,
            quality=quality,
            latency=latency,
        )

    def _report_error(self, exc: BaseException) -> None:
        report = ProcessErrorReport(
            process_name=self.name,
            summary=str(exc) or exc.__class__.__name__,
            traceback_text=format_exc(),
            timestamp_ns=time.perf_counter_ns(),
            severity="error",
        )
        try:
            self._error_queue.put_nowait(report)
        except Exception:
            LOGGER.error("Failed to publish output error report")
