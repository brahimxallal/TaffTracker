from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest


def test_true_measurement_timestamp_does_not_refresh_on_prediction_or_gating():
    from src.config import PipelineConfig
    from src.shared.types import Track
    from tools.validation.tracking_suite import _pipeline

    pipeline = _pipeline(PipelineConfig(mode="video", target="human", source="synthetic"))
    frame = np.zeros((640, 640, 3), np.uint8)
    track = Track(1, [290, 270, 350, 370], 0.95)
    message, lost, locked, _ = pipeline.process_frame(
        record=SimpleNamespace(frame_id=1, timestamp_ns=1_000_000_000, frame=frame),
        frame=frame,
        tracks=[track],
        prev_locked_id=None,
        was_lost=True,
        dt=0.02,
        fps=50,
        wait_ms=0.0,
        inference_ms=0.0,
        postprocess_ms=0.0,
    )
    assert message.last_true_measurement_ns == 1_000_000_000
    first_std = message.prediction_std_px
    predicted, *_ = pipeline.process_prediction_frame(
        record=SimpleNamespace(frame_id=2, timestamp_ns=1_100_000_000, frame=frame),
        frame=frame,
        prev_locked_id=locked,
        was_lost=lost,
        dt=0.1,
        fps=10,
        wait_ms=0.0,
        prediction_confidence=0.9,
    )
    assert predicted.last_true_measurement_ns == message.last_true_measurement_ns
    assert predicted.measurement_age_ms == 100.0
    assert predicted.prediction_std_px >= first_std
    # Force an outlier through the real Kalman gate, retaining the same lock.
    outlier = replace(track, bbox=np.array([500.0, 500.0, 560.0, 600.0]))
    rejected, *_ = pipeline.process_frame(
        record=SimpleNamespace(frame_id=3, timestamp_ns=1_120_000_000, frame=frame),
        frame=frame,
        tracks=[outlier],
        prev_locked_id=locked,
        was_lost=False,
        dt=0.02,
        fps=50,
        wait_ms=0.0,
        inference_ms=0.0,
        postprocess_ms=0.0,
    )
    assert not pipeline.tracker_stage.kalman.last_measurement_accepted
    assert rejected.last_true_measurement_ns == message.last_true_measurement_ns
    assert rejected.measurement_age_ms == 120.0


def test_uncertainty_summary_is_finite_and_resets_without_claiming_measurement():
    from src.tracking.kalman import KalmanFilter

    kalman = KalmanFilter()
    assert kalman.position_std_px is None
    kalman.update((10, 20), 0.02)
    assert kalman.last_measurement_accepted
    assert kalman.position_std_px > 0
    kalman.predict(0.02)
    assert not kalman.last_measurement_accepted
    kalman.reset()
    assert kalman.position_std_px is None
    assert not kalman.last_measurement_accepted


@pytest.mark.parametrize(
    ("alternative_bbox", "accepted"),
    [([540, 540, 600, 640], False), ([300, 280, 360, 380], True)],
)
def test_alternative_identity_never_inherits_the_previous_targets_measurement_age(
    alternative_bbox, accepted
):
    from src.config import PipelineConfig
    from src.shared.types import Track
    from tools.validation.tracking_suite import _pipeline

    pipeline = _pipeline(PipelineConfig(mode="video", target="human", source="synthetic"))
    frame = np.zeros((640, 640, 3), np.uint8)
    original = Track(1, [290, 270, 350, 370], 0.95)
    common = dict(frame=frame, dt=0.02, fps=50, wait_ms=0.0, inference_ms=0.0, postprocess_ms=0.0)
    initial, *_ = pipeline.process_frame(
        **common,
        record=SimpleNamespace(frame_id=1, timestamp_ns=1_000_000_000, frame=frame),
        tracks=[original],
        prev_locked_id=None,
        was_lost=True,
    )
    assert initial.last_true_measurement_ns == 1_000_000_000
    message, _, current_locked, seed_bbox = pipeline.process_frame(
        **common,
        record=SimpleNamespace(frame_id=2, timestamp_ns=1_020_000_000, frame=frame),
        tracks=[replace(original, score=0.1), Track(2, alternative_bbox, 0.95)],
        prev_locked_id=1,
        was_lost=False,
    )
    assert message.track_id == 2
    assert current_locked == 2
    np.testing.assert_array_equal(seed_bbox, alternative_bbox)
    assert pipeline.tracker_stage.kalman.last_measurement_accepted is accepted
    assert message.last_true_measurement_ns == (1_020_000_000 if accepted else None)
    assert message.measurement_age_ms == (0.0 if accepted else None)


def test_pipeline_forecast_exposes_angular_covariance_without_advancing_state():
    from math import degrees, sqrt

    from src.config import PipelineConfig
    from tools.validation.tracking_suite import _pipeline

    pipeline = _pipeline(PipelineConfig(mode="video", target="human", source="synthetic"))
    assert pipeline.forecast_for_detector(0.02) is None
    kalman = pipeline.tracker_stage.kalman
    kalman.update((320, 300), 0.02)
    before = kalman.snapshot()
    forecast = pipeline.forecast_for_detector(0.02)
    assert forecast.position == pytest.approx((320, 300))
    _, covariance = kalman.forecast_position(0.02)
    focal = pipeline.centroid_stage.camera_model.focal_length_px
    expected = degrees(3.0 * sqrt(np.trace(covariance)) / focal)
    assert forecast.uncertainty_deg == pytest.approx(expected)
    np.testing.assert_array_equal(before["covariance"], kalman.snapshot()["covariance"])
    assert kalman.last_measurement_accepted


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -500.0])
def test_pipeline_forecast_rejects_nonfinite_or_invalid_covariance(bad_value):
    from src.config import PipelineConfig
    from tools.validation.tracking_suite import _pipeline

    pipeline = _pipeline(PipelineConfig(mode="video", target="human", source="synthetic"))
    pipeline.tracker_stage.kalman.update((320, 300), 0.02)
    snapshot = pipeline.tracker_stage.kalman.snapshot()
    snapshot["covariance"][0, 0] = bad_value
    pipeline.tracker_stage.kalman.restore(snapshot)
    assert pipeline.forecast_for_detector(0.02) is None


def test_pipeline_forecast_uses_transformed_camera_geometry():
    from src.calibration.camera_model import CameraModel, FrameGeometry
    from src.config import PipelineConfig
    from tools.validation.tracking_suite import _pipeline

    pipeline = _pipeline(PipelineConfig(mode="video", target="human", source="synthetic"))
    source = CameraModel.from_fov(66.2, 640, 480)
    rotated = source.with_geometry(
        FrameGeometry.letterbox(
            (640, 480),
            (320, 240),
            rotation_quarter_turns=1,
            reflected=True,
        )
    )
    pipeline.update_camera_model(source, reset_tracking=False)
    pipeline.tracker_stage.kalman.update((320, 240), 0.02)
    original = pipeline.forecast_for_detector(0.02)
    pipeline.update_camera_model(rotated, reset_tracking=False)
    assert pipeline.forecast_for_detector(0.02).uncertainty_deg > original.uncertainty_deg
