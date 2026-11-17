"""Tests for InferenceProcess helper methods that don't require TensorRT."""

from __future__ import annotations

import multiprocessing as mp
from contextlib import nullcontext
from math import degrees, isclose

import numpy as np
import pytest

from src.calibration.camera_model import CameraModel, FrameGeometry
from src.config import (
    CameraConfig,
    InferenceScheduleConfig,
    ModelConfig,
    RuntimePaths,
    TrackingConfig,
)
from src.inference.process import InferenceProcess
from src.shared.ring_buffer import FrameRecord, SharedRingBuffer


def _build_inference_proc(**overrides) -> InferenceProcess:
    ring_buffer, write_index = SharedRingBuffer.create((4, 4, 3), num_slots=2)
    ring_buffer.cleanup()
    command_pan = mp.Value("d", 0.0)
    command_tilt = mp.Value("d", 0.0)
    defaults = dict(
        layout=ring_buffer.layout,
        write_index=write_index,
        result_queue=mp.Queue(),
        capture_done_event=mp.Event(),
        shutdown_event=mp.Event(),
        error_queue=mp.Queue(),
        mode="camera",
        target="human",
        camera_config=CameraConfig(width=640, height=640, fps=60, fov=72.0),
        tracking_config=TrackingConfig(),
        model_config=ModelConfig(),
        runtime_paths=RuntimePaths(),
        command_pan=command_pan,
        command_tilt=command_tilt,
    )
    defaults.update(overrides)
    return InferenceProcess(**defaults)


# --- _load_camera_model ---


@pytest.mark.unit
def test_load_camera_model_from_fov() -> None:
    proc = _build_inference_proc(camera_config=CameraConfig(width=640, height=640, fov=72.0))
    model = proc._load_camera_model()
    assert model.image_size == (640, 640)
    assert model.focal_length_px > 0


@pytest.mark.unit
def test_load_camera_model_rejects_missing_intrinsics_in_camera_mode() -> None:
    proc = _build_inference_proc(camera_config=CameraConfig(width=640, height=640, fov=None))

    with pytest.raises(ValueError, match="camera.fov must be set"):
        proc._load_camera_model()


@pytest.mark.unit
def test_load_camera_model_identity_fallback_in_video_mode() -> None:
    proc = _build_inference_proc(
        mode="video",
        camera_config=CameraConfig(width=640, height=640, fov=None),
    )

    model = proc._load_camera_model()

    assert model.image_size == (640, 640)
    # Identity model has focal_length = width
    assert isclose(model.focal_length_px, 640.0, rel_tol=1e-5)


# --- _compute_dt ---


@pytest.mark.unit
def test_compute_dt_first_call() -> None:
    proc = _build_inference_proc(camera_config=CameraConfig(fps=60))
    dt = proc._compute_dt(1_000_000_000, None)
    assert isclose(dt, 1.0 / 60.0, rel_tol=1e-5)


@pytest.mark.unit
def test_compute_dt_normal() -> None:
    proc = _build_inference_proc()
    # 10ms apart
    dt = proc._compute_dt(1_010_000_000, 1_000_000_000)
    assert isclose(dt, 0.01, rel_tol=1e-5)


@pytest.mark.unit
def test_compute_dt_clamps_minimum() -> None:
    proc = _build_inference_proc()
    # Same timestamp → clamps to 1e-3
    dt = proc._compute_dt(1_000_000_000, 1_000_000_000)
    assert dt >= 1e-3


@pytest.mark.unit
def test_update_commanded_camera_motion_tracks_shared_command_velocity() -> None:
    from src.calibration.camera_model import CameraModel
    from src.inference.stages.centroid import CentroidStage

    stage = CentroidStage(
        camera_model=CameraModel.from_fov(72.0, 640, 640),
        target="human",
    )
    command_pan = mp.Value("d", 0.0)
    command_tilt = mp.Value("d", 0.0)

    stage.update_commanded_camera_motion(1_000_000_000, command_pan, command_tilt)
    command_pan.value = degrees(0.03)
    command_tilt.value = degrees(-0.01)
    stage.update_commanded_camera_motion(1_100_000_000, command_pan, command_tilt)

    assert stage._last_camera_angular_velocity is not None
    assert isclose(stage._last_camera_angular_velocity[0], 0.3, rel_tol=1e-5)
    assert isclose(stage._last_camera_angular_velocity[1], -0.1, rel_tol=1e-5)


# --- _load_pose_schema ---


@pytest.mark.unit
def test_load_pose_schema_human() -> None:
    proc = _build_inference_proc(target="human")
    schema = proc._load_pose_schema()
    assert schema.target_kind == "human"
    assert schema.keypoint_count == 17


@pytest.mark.unit
def test_load_pose_schema_dog() -> None:
    proc = _build_inference_proc(target="dog")
    schema = proc._load_pose_schema()
    assert schema.target_kind == "dog"


# --- _resolve_engine_path ---


@pytest.mark.unit
def test_resolve_engine_path_human() -> None:
    proc = _build_inference_proc(target="human")
    path = proc._resolve_engine_path()
    assert "person" in str(path).lower() or "human" in str(path).lower()


@pytest.mark.unit
def test_resolve_engine_path_dog() -> None:
    proc = _build_inference_proc(target="dog")
    path = proc._resolve_engine_path()
    assert "dog" in str(path).lower()


def test_inference_run_applies_geometry_before_aiming_and_reacquires_after_change(monkeypatch):
    geometries = [
        FrameGeometry.letterbox((640, 480), (640, 640), portrait_mode=True),
        FrameGeometry.letterbox((1280, 720), (640, 640), portrait_mode=True),
    ]
    source_pixels = [(400.0, 280.0), (800.0, 420.0)]
    records = [
        FrameRecord(
            np.zeros((640, 640, 3), dtype=np.uint8), 1_000_000_000 + i * 20_000_000, i + 1, geometry
        )
        for i, geometry in enumerate(geometries)
    ]
    proc = _build_inference_proc(
        camera_config=CameraConfig(fov=66.2),
        tracking_config=TrackingConfig(tracker_birth_min_hits=1),
    )

    class FakeRing:
        dropped_input_count = 0

        def acquire_latest(self, **kwargs):
            if records:
                return nullcontext(records.pop(0))
            proc._capture_done_event.set()
            return None

        def close(self):
            pass

    class FakeEngine:
        def __init__(self, path):
            self.index = 0

        def infer(self, frame):
            point = geometries[self.index].transform_point(*source_pixels[self.index])
            self.index += 1
            raw = np.zeros((1, 56, 1), dtype=np.float32)
            raw[0, :5, 0] = [*point, 80, 120, 0.95]
            raw[0, 5:, 0] = [*point, 0.95] * 17
            return raw

        def close(self):
            pass

    monkeypatch.setattr("src.inference.process.SharedRingBuffer.attach", lambda *args: FakeRing())
    monkeypatch.setattr("src.inference.trt_engine.TRTEngine", FakeEngine)
    messages = []
    monkeypatch.setattr(proc, "_publish", messages.append)
    monkeypatch.setattr(proc, "_write_profiler_summary", lambda *args: None)
    proc.run()

    messages = [message for message in messages if message is not None]
    assert len(messages) == 2
    for message, geometry, pixel in zip(messages, geometries, source_pixels, strict=True):
        reference = CameraModel.from_fov(66.2, *geometry.source_size)
        assert message.target_acquired
        assert message.raw_angles == pytest.approx(reference.pixel_to_angle(*pixel), abs=1e-6)
        assert message.servo_angles == pytest.approx(reference.pixel_to_angle(*pixel), abs=1e-6)


@pytest.mark.parametrize("failure_stage", ["infer", "health"])
def test_inference_releases_borrowed_frame_when_processing_fails(monkeypatch, failure_stage):
    buffer, write_index = SharedRingBuffer.create((4, 4, 3), num_slots=1)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    buffer.write(frame, 1)
    proc = _build_inference_proc(layout=buffer.layout, write_index=write_index)

    class FailingEngine:
        def __init__(self, path):
            pass

        def infer(self, frame):
            raise RuntimeError("synthetic processing error")

        def close(self):
            pass

    monkeypatch.setattr("src.inference.trt_engine.TRTEngine", FailingEngine)
    monkeypatch.setattr(proc, "_write_profiler_summary", lambda *args: None)
    if failure_stage == "health":

        def fail_health(*args):
            raise RuntimeError("synthetic health error")

        monkeypatch.setattr("src.shared.preflight.FrameHealthMonitor.check", fail_health)
    try:
        proc.run()
        assert proc._shutdown_event.is_set()
        report = proc._error_queue.get(timeout=2)
        expected_error = (
            "synthetic processing error" if failure_stage == "infer" else "synthetic health error"
        )
        assert report.summary == expected_error
        assert buffer.write(frame, 2) == 2
    finally:
        buffer.cleanup()


def test_inference_uses_injected_engine_without_constructing_tensorrt(monkeypatch):
    buffer, write_index = SharedRingBuffer.create((4, 4, 3), num_slots=1)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    buffer.write(frame, 1)

    class InjectedEngine:
        def __init__(self, path):
            pass

        def infer(self, frame):
            raise RuntimeError("injected engine reached")

        def close(self):
            pass

    try:
        proc = _build_inference_proc(
            layout=buffer.layout,
            write_index=write_index,
            engine_factory=InjectedEngine,
        )
        monkeypatch.setattr(
            "src.inference.trt_engine.TRTEngine", lambda *a: pytest.fail("TensorRT")
        )
        monkeypatch.setattr(proc, "_write_profiler_summary", lambda *args: None)
        proc.run()
        assert proc._error_queue.get(timeout=2).summary == "injected engine reached"
        assert buffer.write(frame, 2) == 2
    finally:
        buffer.cleanup()


@pytest.mark.parametrize(
    "disruption",
    [
        "none",
        "blank",
        "geometry",
        "missing_geometry",
        "clock",
        "forward_clock",
        "equal_clock",
        "relock",
        "uncertainty",
        "gated",
        "lowfps_stride1",
        "lowfps_adaptive",
        "lowfps_disabled",
        "source_clock",
        "source_equal",
        "source_gap",
        "source_missing",
        "source_domain",
    ],
)
def test_inference_adaptive_schedule_checks_live_images_and_resets_context(monkeypatch, disruption):
    from src.inference.pipeline import TrackingPipeline

    rng = np.random.default_rng(204)
    frame = np.zeros((640, 640, 3), np.uint8)
    frame[200:440, 240:400] = rng.integers(0, 256, (240, 160, 3), dtype=np.uint8)
    geometry = FrameGeometry.letterbox((640, 640), (640, 640))
    records = [
        FrameRecord(frame.copy(), 1_000_000_000 + i * 20_000_000, i + 1, geometry) for i in range(5)
    ]
    lowfps = disruption.startswith("lowfps")
    if lowfps:
        records = [
            FrameRecord(r.frame, 1_000_000_000 + i * 200_000_000, r.frame_id, geometry)
            for i, r in enumerate(records)
        ]
    if disruption == "none":
        import cv2

        records = [
            FrameRecord(
                cv2.warpAffine(frame, np.float32([[1, 0, i], [0, 1, 0]]), (640, 640)),
                r.timestamp_ns,
                r.frame_id,
                geometry,
            )
            for i, r in enumerate(records)
        ]
    elif disruption == "gated":
        records.append(FrameRecord(frame.copy(), 1_100_000_000, 6, geometry))
    # A permissive angular threshold isolates motion/context gates in this synthetic loop.
    schedule = InferenceScheduleConfig(
        detector_locked_stride=1 if disruption == "lowfps_stride1" else 4,
        detector_skip_enabled=disruption != "lowfps_disabled",
        prediction_max_uncertainty_deg=30.0,
    )
    relock = mp.Event()
    proc = _build_inference_proc(
        tracking_config=TrackingConfig(
            tracker_birth_min_hits=2 if lowfps else 1, inference_schedule=schedule
        ),
        relock_event=relock,
    )
    if disruption == "blank":
        records[2] = FrameRecord(np.zeros_like(frame), 1_040_000_000, 3, geometry)
    elif disruption == "geometry":
        changed = FrameGeometry.letterbox((640, 640), (640, 640), reflected=True)
        records[2:] = [
            FrameRecord(r.frame, r.timestamp_ns, r.frame_id, changed) for r in records[2:]
        ]
    elif disruption == "missing_geometry":
        records[2:] = [FrameRecord(r.frame, r.timestamp_ns, r.frame_id, None) for r in records[2:]]
    elif disruption == "clock":
        records[2:] = [
            FrameRecord(r.frame, 990_000_000 + i * 20_000_000, r.frame_id, geometry)
            for i, r in enumerate(records[2:])
        ]
    elif disruption == "forward_clock":
        records[2:] = [
            FrameRecord(r.frame, 2_000_000_000 + i * 20_000_000, r.frame_id, geometry)
            for i, r in enumerate(records[2:])
        ]
    elif disruption == "equal_clock":
        records[2] = FrameRecord(frame.copy(), 1_020_000_000, 3, geometry)
    elif disruption == "uncertainty":
        original = TrackingPipeline.forecast_for_detector

        def missing_forecast(self, dt):
            return None if len(messages) == 2 else original(self, dt)

        monkeypatch.setattr(TrackingPipeline, "forecast_for_detector", missing_forecast)
    if disruption.startswith("source_"):
        records = [
            FrameRecord(
                r.frame,
                r.timestamp_ns,
                r.frame_id,
                geometry,
                1_000_000_000 + i * 20_000_000,
                "android_camera_sensor",
            )
            for i, r in enumerate(records)
        ]
        for i in range(2, len(records)):
            current = records[i]
            source_ns = current.source_timestamp_ns
            domain = current.source_clock_domain
            if disruption == "source_clock":
                source_ns = 100_000_000 + (i - 2) * 20_000_000
            elif disruption == "source_equal" and i == 2:
                source_ns = records[1].source_timestamp_ns
            elif disruption == "source_gap":
                source_ns = 2_000_000_000 + (i - 2) * 20_000_000
            elif disruption == "source_missing":
                source_ns, domain = None, "unknown"
            elif disruption == "source_domain":
                domain = "android_media_presentation"
            records[i] = FrameRecord(
                current.frame, current.timestamp_ns, current.frame_id, geometry, source_ns, domain
            )

    class FakeRing:
        dropped_input_count = 0

        def acquire_latest(self, **kwargs):
            if records:
                if disruption == "relock" and len(records) == 3:
                    relock.set()
                return nullcontext(records.pop(0))
            proc._capture_done_event.set()
            return None

        def close(self):
            pass

    class FakeEngine:
        def __init__(self, path):
            pass

        def infer(self, frame):
            detector_frames.append(len(messages) + 1)
            raw = np.zeros((1, 56, 1), dtype=np.float32)
            x = 320 + len(messages) if disruption == "none" else 320
            raw[0, :5, 0] = [x, 320, 160, 240, 0.95]
            centroid_x = 630 if disruption == "gated" and len(messages) == 4 else x
            raw[0, 5:, 0] = [centroid_x, 320, 0.95] * 17
            return raw

        def close(self):
            pass

    messages, detector_frames = [], []
    monkeypatch.setattr("src.inference.process.SharedRingBuffer.attach", lambda *args: FakeRing())
    monkeypatch.setattr("src.inference.trt_engine.TRTEngine", FakeEngine)
    monkeypatch.setattr(
        proc, "_publish", lambda message: messages.append(message) if message else None
    )
    monkeypatch.setattr(proc, "_write_profiler_summary", lambda *args: None)
    proc.run()
    assert not proc._shutdown_event.is_set()
    assert len(messages) == (6 if disruption == "gated" else 5)
    if lowfps:
        assert detector_frames == [1, 2, 3, 4, 5]
        assert not messages[0].target_acquired
        assert all(message.target_acquired for message in messages[1:])
        assert len({message.track_id for message in messages[1:]}) == 1
        return
    assert messages[1].state_source == "prediction"
    assert messages[1].last_true_measurement_ns == messages[0].timestamp_ns
    assert messages[1].measurement_age_ms == 20.0
    if disruption == "none":
        assert detector_frames == [1, 5]
        assert messages[3].last_true_measurement_ns == messages[0].timestamp_ns
        assert messages[3].measurement_age_ms == 60.0
        assert messages[4].last_true_measurement_ns == messages[4].timestamp_ns
        assert {message.track_id for message in messages} == {messages[0].track_id}
    elif disruption == "gated":
        assert detector_frames == [1, 5, 6]
        assert messages[4].last_true_measurement_ns == messages[0].timestamp_ns
        assert messages[4].measurement_age_ms == 80.0
    else:
        assert 3 in detector_frames


def test_stride_one_does_no_optical_flow_or_covariance_forecast_work(monkeypatch):
    from src.inference.pipeline import TrackingPipeline

    monkeypatch.setattr(
        TrackingPipeline,
        "forecast_for_detector",
        lambda *args: pytest.fail("forecast on stride one"),
    )
    monkeypatch.setattr(
        "src.inference.motion_guard.TargetMotionGuard.seed",
        lambda *args, **kwargs: pytest.fail("flow seed on stride one"),
    )
    monkeypatch.setattr(
        "src.inference.motion_guard.TargetMotionGuard.validate",
        lambda *args, **kwargs: pytest.fail("flow on stride one"),
    )
    test_inference_run_applies_geometry_before_aiming_and_reacquires_after_change(monkeypatch)
