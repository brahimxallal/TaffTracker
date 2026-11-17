from __future__ import annotations

import gc
import logging
import multiprocessing as mp
import time
from collections import deque
from dataclasses import replace
from multiprocessing.sharedctypes import Synchronized
from time import perf_counter_ns
from traceback import format_exc

from src.calibration.camera_model import CameraModel, FrameGeometry
from src.config import (
    CameraConfig,
    LaserConfig,
    Mode,
    ModelConfig,
    PreflightConfig,
    RuntimePaths,
    TargetKind,
    TrackingConfig,
)
from src.inference.bootstrap import (
    compute_dt,
    load_camera_model,
    load_pose_schema,
    resolve_engine_path,
)
from src.inference.motion_guard import TargetMotionGuard
from src.inference.pipeline import TrackingPipeline
from src.inference.postprocess import (
    KeypointStabilizer,
    parse_yolo_output,
)
from src.inference.result_publisher import ResultPublisher
from src.inference.scheduler import DetectorScheduler
from src.inference.stages.centroid import CentroidStage
from src.inference.stages.servo import ServoStage
from src.inference.stages.tracker import TrackerStage
from src.inference.telemetry import format_profiler_summary, write_profiler_summary
from src.shared.logging_config import configure_process_logging
from src.shared.pose_schema import PoseSchema
from src.shared.profiler import StageProfiler
from src.shared.ring_buffer import SOURCE_CLOCK_DOMAINS, RingBufferLayout, SharedRingBuffer
from src.shared.types import ProcessErrorReport, TrackingMessage
from src.tracking.adaptive import AdaptiveController
from src.tracking.botsort import BoTSORT
from src.tracking.kalman import KalmanFilter
from src.tracking.reid import ReIDBuffer

LOGGER = logging.getLogger("inference")


class InferenceProcess(mp.Process):
    def __init__(
        self,
        layout: RingBufferLayout,
        write_index,
        result_queue: mp.Queue,
        capture_done_event: mp.synchronize.Event,
        shutdown_event: mp.synchronize.Event,
        error_queue: mp.Queue,
        mode: Mode,
        target: TargetKind,
        camera_config: CameraConfig,
        tracking_config: TrackingConfig,
        model_config: ModelConfig,
        runtime_paths: RuntimePaths,
        laser_config: LaserConfig | None = None,
        preflight_config: PreflightConfig | None = None,
        profile: bool = False,
        relock_event: mp.synchronize.Event | None = None,
        cycle_target_event: mp.synchronize.Event | None = None,
        command_pan: Synchronized | None = None,
        command_tilt: Synchronized | None = None,
        laser_enabled: Synchronized | None = None,
        engine_factory=None,
    ) -> None:
        super().__init__(name="InferenceProcess")
        self._layout = layout
        self._write_index = write_index
        self._result_queue = result_queue
        self._capture_done_event = capture_done_event
        self._shutdown_event = shutdown_event
        self._error_queue = error_queue
        self._mode = mode
        self._target = target
        self._camera_config = camera_config
        self._tracking_config = tracking_config
        self._model_config = model_config
        self._runtime_paths = runtime_paths
        self._laser_config = laser_config
        self._preflight_config = preflight_config or PreflightConfig()
        self._profile = profile
        self._relock_event = relock_event
        self._cycle_target_event = cycle_target_event
        self._command_pan = command_pan
        self._command_tilt = command_tilt
        self._laser_enabled = laser_enabled
        self._engine_factory = engine_factory
        self._frames_processed = 0
        self._last_log_time = time.perf_counter()
        self._fps_window: deque[float] = deque(maxlen=30)
        self._publisher = ResultPublisher(result_queue, logger=LOGGER, latest_only=True)

    def run(self) -> None:
        import sys

        def _excepthook(etype, value, tb):
            import traceback

            LOGGER.error(
                "Uncaught exception in InferenceProcess: %s",
                "".join(traceback.format_exception(etype, value, tb)),
            )

        sys.excepthook = _excepthook
        configure_process_logging()

        # ── Component construction (child process) ──
        ring_buffer = SharedRingBuffer.attach(self._layout, self._write_index)
        engine_factory = self._engine_factory
        if engine_factory is None:
            # Production imports stay in the child; software demo never imports CUDA/TRT.
            from src.inference.trt_engine import TRTEngine

            engine_factory = TRTEngine
        engine = engine_factory(self._resolve_engine_path())
        camera_model = self._load_camera_model()
        pose_schema = self._load_pose_schema()
        num_keypoints = pose_schema.keypoint_count
        profiler = StageProfiler(window_size=128, enabled=self._profile)

        tracker = BoTSORT(
            track_thresh=self._tracking_config.tracker_track_threshold,
            match_thresh=self._tracking_config.tracker_match_threshold,
            max_lost=self._tracking_config.max_lost_frames,
            birth_min_hits=self._tracking_config.tracker_birth_min_hits,
        )
        kalman = KalmanFilter(
            process_noise=self._tracking_config.process_noise,
            measurement_noise=self._tracking_config.measurement_noise,
            config=self._tracking_config.kalman,
            fps_ratio=self._camera_config.fps / 60.0,
        )
        stabilizer = KeypointStabilizer(alpha=self._tracking_config.postprocess.conf_ema_alpha)
        adaptive = AdaptiveController(self._tracking_config)
        reid_spatial = 150.0 if self._target == "dog" else 200.0
        reid_buffer = ReIDBuffer(max_spatial_distance_px=reid_spatial)

        from src.tracking.one_euro import OneEuroFilter2D

        sm = self._tracking_config.smoothing
        ema_pixel = OneEuroFilter2D(
            mincutoff=sm.display_mincutoff, beta=sm.display_beta, dcutoff=sm.dcutoff
        )
        servo_ema_pixel = OneEuroFilter2D(
            mincutoff=sm.servo_mincutoff, beta=sm.servo_beta, dcutoff=sm.dcutoff
        )

        # Laser detector (overlay only — no closed-loop PID)
        laser_detector = None
        if self._laser_config is not None and self._laser_config.enabled:
            from src.laser.detector import LaserDetector

            laser_detector = LaserDetector(self._laser_config)
            LOGGER.info(
                "Laser detector enabled (HSV red, ROI=%.0fpx)", self._laser_config.roi_radius_px
            )

        # ── Assemble stages and pipeline ──
        tracker_stage = TrackerStage(
            tracker=tracker,
            kalman=kalman,
            stabilizer=stabilizer,
            reid_buffer=reid_buffer,
            max_lost_frames=self._tracking_config.max_lost_frames,
        )
        centroid_stage = CentroidStage(
            camera_model=camera_model,
            target=self._target,
        )
        servo_stage = ServoStage(
            laser_detector=laser_detector,
            laser_roi_radius=self._laser_config.roi_radius_px if self._laser_config else 150.0,
            laser_enabled=self._laser_enabled,
        )
        pipeline = TrackingPipeline(
            tracker_stage=tracker_stage,
            centroid_stage=centroid_stage,
            servo_stage=servo_stage,
            adaptive=adaptive,
            tracking_config=self._tracking_config,
            pose_schema=pose_schema,
            ema_pixel=ema_pixel,
            servo_ema_pixel=servo_ema_pixel,
        )
        detector_scheduler = DetectorScheduler(self._tracking_config.inference_schedule)
        motion_guard = TargetMotionGuard(self._tracking_config.inference_schedule)
        detector_runs = 0
        processed_frames = 0
        consumer_skips = 0

        # ── Loop state ──
        last_frame_id = 0
        last_timestamp_ns: int | None = None
        last_source_context: tuple[str, bool] | None = None
        last_source_timestamp_ns: int | None = None
        was_lost = False
        prev_locked_id: int | None = None
        prev_locked_bbox: tuple[float, ...] | None = None
        force_detector = False
        frame_geometry: FrameGeometry | None = None

        from src.shared.preflight import FrameHealthMonitor

        health_monitor = FrameHealthMonitor(self._preflight_config)
        if self._preflight_config.enabled:
            LOGGER.info(
                "Preflight health monitor enabled (window=%d)", self._preflight_config.window_size
            )

        frame_drop_count = 0
        frame_total_count = 0
        frames_since_gc = 0
        # Rolling drop-rate telemetry: flushes every _DROP_WINDOW frames.
        _DROP_WINDOW = max(1, int(self._preflight_config.frame_drop_sample_window))
        _FRAME_TIMEOUT_NS = int(6.0 / max(self._camera_config.fps, 1) * 1_000_000_000)
        _last_frame_received_ns = perf_counter_ns()
        _run_start_ns = _last_frame_received_ns
        _WARMUP_NS = 3_000_000_000

        gc.collect()
        gc.disable()

        try:
            while not self._shutdown_event.is_set():
                lease = ring_buffer.acquire_latest(after_frame_id=last_frame_id)
                if lease is None:
                    if self._capture_done_event.is_set():
                        break
                    now_ns = perf_counter_ns()
                    if (now_ns - _last_frame_received_ns) > _FRAME_TIMEOUT_NS:
                        elapsed_ms = (now_ns - _last_frame_received_ns) / 1_000_000.0
                        if now_ns - _run_start_ns <= _WARMUP_NS:
                            LOGGER.info(
                                "Capture warmup: no frame received for %.1f ms",
                                elapsed_ms,
                            )
                        else:
                            LOGGER.warning(
                                "Capture stall: no frame received for %.1f ms",
                                elapsed_ms,
                            )
                        if self._capture_done_event.is_set():
                            break
                        _last_frame_received_ns = now_ns
                    time.sleep(0.0005)
                    continue
                with lease as record:
                    _last_frame_received_ns = perf_counter_ns()

                    # Frame drop tracking
                    skipped_frames = 0
                    if last_frame_id > 0:
                        skipped_frames = max(0, record.frame_id - last_frame_id - 1)
                        if skipped_frames > 0:
                            frame_drop_count += skipped_frames
                    frame_total_count += 1
                    if frame_total_count % _DROP_WINDOW == 0:
                        profiler.add_sample("frame_drops", frame_drop_count)
                        frame_drop_count = 0
                        frame_total_count = 0

                    last_frame_id = record.frame_id
                    source_context = (
                        record.source_clock_domain,
                        record.source_timestamp_ns is not None,
                    )
                    source_clock_changed = (
                        record.source_clock_domain not in SOURCE_CLOCK_DOMAINS
                        or (
                            last_source_context is not None
                            and source_context != last_source_context
                        )
                    )
                    if (
                        record.source_clock_domain != "unknown"
                        and record.source_timestamp_ns is not None
                        and last_source_timestamp_ns is not None
                        and source_context == last_source_context
                    ):
                        source_delta_ns = record.source_timestamp_ns - last_source_timestamp_ns
                        source_clock_changed |= (
                            source_delta_ns <= 0
                            or source_delta_ns / 1e6
                            >= self._tracking_config.inference_schedule.detector_max_prediction_age_ms
                        )
                    last_source_context = source_context
                    last_source_timestamp_ns = (
                        record.source_timestamp_ns
                        if record.source_clock_domain != "unknown"
                        else None
                    )
                    if source_clock_changed:
                        # Source and host clocks remain distinct. Invalidate visual
                        # evidence without feeding source deltas to the Kalman filter.
                        detector_scheduler.reset()
                        motion_guard.reset()
                        force_detector = True
                    if record.geometry != frame_geometry:
                        geometry_changed = last_timestamp_ns is not None
                        pipeline.update_camera_model(
                            self._load_camera_model(record.geometry),
                            reset_tracking=geometry_changed,
                        )
                        frame_geometry = record.geometry
                        detector_scheduler.reset()
                        motion_guard.reset()
                        if geometry_changed:
                            prev_locked_id = None
                            prev_locked_bbox = None
                            was_lost = True
                            last_timestamp_ns = None
                            force_detector = True
                    if last_timestamp_ns is not None and (
                        record.timestamp_ns <= last_timestamp_ns
                        or (record.timestamp_ns - last_timestamp_ns) / 1e6
                        >= self._tracking_config.inference_schedule.detector_max_prediction_age_ms
                    ):
                        detector_scheduler.reset()
                        motion_guard.reset()
                        force_detector = True
                        if record.timestamp_ns <= last_timestamp_ns:
                            # A new clock epoch invalidates coordinate-dependent history.
                            pipeline.update_camera_model(
                                centroid_stage.camera_model, reset_tracking=True
                            )
                            prev_locked_id = None
                            prev_locked_bbox = None
                            was_lost = True
                            last_timestamp_ns = None
                        elif (
                            record.timestamp_ns - last_timestamp_ns
                        ) / 1e9 > self._tracking_config.hold_time_s:
                            # Expired motion is unusable, but retain association/birth state.
                            tracker_stage.kalman.reset()
                            last_timestamp_ns = None
                    dt = self._compute_dt(record.timestamp_ns, last_timestamp_ns)
                    last_timestamp_ns = record.timestamp_ns
                    centroid_stage.update_commanded_camera_motion(
                        record.timestamp_ns,
                        self._command_pan,
                        self._command_tilt,
                    )

                    # Check relock signal
                    if self._relock_event is not None and self._relock_event.is_set():
                        self._relock_event.clear()
                        tracker_stage.request_relock()
                        detector_scheduler.reset()
                        motion_guard.reset()
                        prev_locked_id = None
                        force_detector = True
                        LOGGER.info("Relock requested by user — releasing target lock")

                    # Check cycle target signal
                    if self._cycle_target_event is not None and self._cycle_target_event.is_set():
                        self._cycle_target_event.clear()
                        tracker_stage.request_cycle()
                        detector_scheduler.reset()
                        motion_guard.reset()
                        force_detector = True
                        LOGGER.info("Cycle target requested by user")

                    frame = record.frame

                    for warning in health_monitor.check(frame):
                        LOGGER.warning(warning)

                    wait_ms = (perf_counter_ns() - record.timestamp_ns) / 1_000_000.0
                    capture_age_ms = wait_ms
                    profiler.add_sample("wait", int(wait_ms * 1_000_000))
                    profiler.add_sample("capture_age", int(capture_age_ms * 1_000_000))
                    if skipped_frames > 0 and perf_counter_ns() - _run_start_ns > _WARMUP_NS:
                        LOGGER.warning(
                            "Capture frame skip: skipped=%d frame_id=%d age=%.1f ms",
                            skipped_frames,
                            record.frame_id,
                            capture_age_ms,
                        )

                    # Rolling FPS
                    now_s = time.perf_counter()
                    self._fps_window.append(now_s)
                    fps_val = 0.0
                    if len(self._fps_window) > 1:
                        fps_val = (len(self._fps_window) - 1) / (
                            self._fps_window[-1] - self._fps_window[0]
                        )

                    has_predictable_lock = (
                        tracker_stage.locked_track_id is not None
                        and tracker_stage.kalman.initialized
                    )
                    forecast = None
                    motion_trustworthy = False
                    if (
                        detector_scheduler.adaptive_enabled
                        and has_predictable_lock
                        and record.geometry is not None
                        and not force_detector
                    ):
                        forecast = pipeline.forecast_for_detector(dt)
                        if forecast is not None:
                            with profiler.stage("motion_guard"):
                                motion_trustworthy = motion_guard.validate(
                                    frame=frame,
                                    predicted_position=forecast.position,
                                    timestamp_ns=record.timestamp_ns,
                                    target_id=tracker_stage.locked_track_id,
                                ).trustworthy
                    detector_decision = detector_scheduler.should_run_detector(
                        frame_id=record.frame_id,
                        timestamp_ns=record.timestamp_ns,
                        has_predictable_lock=has_predictable_lock,
                        force_detector=force_detector or record.geometry is None,
                        target_id=tracker_stage.locked_track_id,
                        prediction_uncertainty_deg=forecast.uncertainty_deg if forecast else None,
                        motion_trustworthy=motion_trustworthy,
                    )
                    force_detector = False

                    if detector_decision.run_detector:
                        detector_runs += 1
                        inference_start_ns = perf_counter_ns()
                        with profiler.stage("inference"):
                            raw_output = engine.infer(frame)
                        inference_ms = (perf_counter_ns() - inference_start_ns) / 1_000_000.0

                        with profiler.stage("tracking"):
                            postprocess_start_ns = perf_counter_ns()
                            detections = parse_yolo_output(
                                raw_output,
                                conf_threshold=adaptive.confidence_threshold,
                                num_keypoints=num_keypoints,
                            )
                            tracks = tracker.update(
                                detections,
                                timestamp_ns=record.timestamp_ns,
                                frame=record.frame,
                                angular_velocity=centroid_stage.last_camera_angular_velocity,
                            )
                            postprocess_ms = (
                                perf_counter_ns() - postprocess_start_ns
                            ) / 1_000_000.0
                            profiler.add_sample("postprocess", int(postprocess_ms * 1_000_000))

                            message, was_lost, current_locked, prev_locked_bbox = (
                                pipeline.process_frame(
                                    record=record,
                                    frame=frame,
                                    tracks=tracks,
                                    prev_locked_id=prev_locked_id,
                                    was_lost=was_lost,
                                    dt=dt,
                                    fps=fps_val,
                                    wait_ms=wait_ms,
                                    inference_ms=inference_ms,
                                    postprocess_ms=postprocess_ms,
                                )
                            )
                            accepted_measurement = (
                                message.target_acquired
                                and message.state_source == "measurement"
                                and tracker_stage.kalman.last_measurement_accepted
                                and message.last_true_measurement_ns == record.timestamp_ns
                            )
                            detector_scheduler.mark_detector_result(
                                frame_id=record.frame_id,
                                timestamp_ns=record.timestamp_ns,
                                confidence=message.confidence if message.target_acquired else 0.0,
                                accepted_measurement=accepted_measurement,
                                target_id=current_locked,
                            )
                            if detector_scheduler.adaptive_enabled:
                                if accepted_measurement and record.geometry is not None:
                                    state = tracker_stage.kalman.current_state()
                                    motion_guard.seed(
                                        frame=frame,
                                        bbox=prev_locked_bbox,
                                        position=state.position,
                                        timestamp_ns=record.timestamp_ns,
                                        target_id=current_locked,
                                    )
                                else:
                                    motion_guard.reset()
                            prev_locked_id = current_locked
                    else:
                        profiler.add_sample("inference", 0)
                        profiler.add_sample("postprocess", 0)
                        with profiler.stage("tracking"):
                            message, was_lost, current_locked, prev_locked_bbox = (
                                pipeline.process_prediction_frame(
                                    record=record,
                                    frame=frame,
                                    prev_locked_id=prev_locked_id,
                                    was_lost=was_lost,
                                    dt=dt,
                                    fps=fps_val,
                                    wait_ms=wait_ms,
                                    prediction_confidence=detector_scheduler.last_detector_confidence,
                                )
                            )
                            prev_locked_id = current_locked
                        LOGGER.debug(
                            "Detector skipped: frame=%d reason=%s",
                            record.frame_id,
                            detector_decision.reason,
                        )

                    processed_frames += 1
                    consumer_skips += skipped_frames
                    message = replace(
                        message,
                        capture_age_ms=capture_age_ms,
                        skipped_frames=skipped_frames,
                        source_timestamp_ns=record.source_timestamp_ns,
                        source_clock_domain=record.source_clock_domain,
                        detector_runs=detector_runs,
                        processed_frames=processed_frames,
                        producer_drops=ring_buffer.dropped_input_count,
                        consumer_skips=consumer_skips,
                    )

                    self._publish(message)
                    profiler.add_sample("total_latency", int(message.total_latency_ms * 1_000_000))
                    self._frames_processed += 1
                    frames_since_gc += 1
                    if self._frames_processed % 300 == 0:
                        current_time = time.perf_counter()
                        elapsed = current_time - self._last_log_time
                        fps = self._frames_processed / elapsed if elapsed > 0 else 0
                        self._log_profiler_summary(profiler, pipeline, fps)
                        self._frames_processed = 0
                        self._last_log_time = current_time
                    if frames_since_gc >= 5000:
                        gc.collect()
                        frames_since_gc = 0
        except BaseException as exc:
            LOGGER.exception("Inference process failed")
            self._report_error(exc)
            self._shutdown_event.set()
        finally:
            gc.enable()
            self._publish(None)
            self._write_profiler_summary(profiler, pipeline)
            engine.close()
            ring_buffer.close()

    # ── Helpers (kept in process shell) ──

    def _resolve_engine_path(self):
        return resolve_engine_path(self._target, self._model_config)

    def _load_camera_model(self, geometry: FrameGeometry | None = None) -> CameraModel:
        return load_camera_model(
            self._mode, self._camera_config, self._runtime_paths, LOGGER, geometry=geometry
        )

    def _load_pose_schema(self) -> PoseSchema:
        return load_pose_schema(self._target, self._runtime_paths, LOGGER)

    def _compute_dt(self, current_timestamp_ns: int, last_timestamp_ns: int | None) -> float:
        return compute_dt(current_timestamp_ns, last_timestamp_ns, self._camera_config.fps)

    def _publish(self, message: TrackingMessage | None) -> None:
        self._publisher.publish(message)

    def _log_profiler_summary(
        self, profiler: StageProfiler, pipeline: TrackingPipeline, fps: float
    ) -> None:
        line = format_profiler_summary(
            profiler,
            pipeline,
            fps=fps,
            publish_drop_count=self._publisher.total_drop_count,
        )
        if line is not None:
            LOGGER.info("Profiler summary | %s", line)

    def _write_profiler_summary(self, profiler: StageProfiler, pipeline: TrackingPipeline) -> None:
        csv_path = self._runtime_paths.profiler_csv_path(self._mode, self._target)
        summary_path = self._runtime_paths.profiler_summary_path()
        metrics_path = self._runtime_paths.inference_metrics_path()
        write_profiler_summary(
            profiler,
            pipeline,
            csv_path=csv_path,
            summary_path=summary_path,
            metrics_path=metrics_path,
            publish_drop_count=self._publisher.total_drop_count,
        )
        LOGGER.info("Profiler summaries saved to %s and %s", csv_path, summary_path)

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
            LOGGER.error("Failed to publish inference error report")
