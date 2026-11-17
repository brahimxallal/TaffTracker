from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.config import InferenceScheduleConfig


def _textured_frame():
    rng = np.random.default_rng(802)
    frame = np.zeros((240, 320, 3), np.uint8)
    patch = rng.integers(0, 256, (100, 100), dtype=np.uint8)
    frame[70:170, 110:210] = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    return frame


def _guard(frame=None):
    from src.inference.motion_guard import TargetMotionGuard

    guard = TargetMotionGuard(InferenceScheduleConfig(detector_locked_stride=4))
    guard.seed(
        frame=_textured_frame() if frame is None else frame,
        bbox=(110, 70, 210, 170),
        position=(160, 120),
        timestamp_ns=1_000_000_000,
        target_id=7,
    )
    return guard


def _validate(guard, frame, **overrides):
    arguments = dict(
        frame=frame,
        predicted_position=(162, 121),
        timestamp_ns=1_020_000_000,
        target_id=7,
    )
    return guard.validate(**(arguments | overrides))


def test_sparse_flow_validates_matching_translation_and_retains_only_small_arrays():
    frame = _textured_frame()
    guard = _guard(frame)
    translated = cv2.warpAffine(frame, np.float32([[1, 0, 2], [0, 1, 1]]), (320, 240))
    result = _validate(guard, translated)
    assert result.trustworthy
    assert result.residual_px < 0.5
    frame[:] = 0
    next_frame = cv2.warpAffine(_textured_frame(), np.float32([[1, 0, 4], [0, 1, 2]]), (320, 240))
    assert _validate(
        guard,
        next_frame,
        predicted_position=(164, 122),
        timestamp_ns=1_040_000_000,
    ).trustworthy


@pytest.mark.parametrize("dx", [14, -14])
def test_sparse_flow_rejects_motion_inconsistent_with_prediction(dx):
    frame = cv2.warpAffine(_textured_frame(), np.float32([[1, 0, dx], [0, 1, 0]]), (320, 240))
    assert not _validate(_guard(), frame).trustworthy


@pytest.mark.parametrize("kind", ["blank", "noise", "shape", "identity", "clock", "nonfinite"])
def test_sparse_flow_fails_closed_for_untrustworthy_images_or_context(kind):
    guard = _guard()
    frame = _textured_frame()
    overrides = {}
    if kind == "blank":
        frame[:] = 0
    elif kind == "noise":
        frame = np.random.default_rng(400).integers(0, 256, frame.shape, dtype=np.uint8)
    elif kind == "shape":
        frame = frame[:200]
    elif kind == "identity":
        overrides["target_id"] = 8
    elif kind == "clock":
        overrides["timestamp_ns"] = 1_000_000_000
    else:
        overrides["predicted_position"] = (float("nan"), 100)
    assert not _validate(guard, frame, **overrides).trustworthy
    assert not _validate(guard, _textured_frame()).trustworthy


def test_textureless_target_and_reset_require_fresh_detector_seed():
    guard = _guard(np.zeros((240, 320, 3), np.uint8))
    assert not _validate(guard, _textured_frame()).trustworthy


@pytest.mark.parametrize(
    "bbox", [(-30, 50, 350, 350), (300, 50, 670, 350), (50, -30, 450, 250), (50, 250, 450, 510)]
)
def test_clipped_downsampled_roi_uses_one_fixed_crop_and_scale(bbox):
    from src.inference.motion_guard import TargetMotionGuard

    rng = np.random.default_rng(91)
    frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    guard = TargetMotionGuard(InferenceScheduleConfig(detector_locked_stride=4))
    guard.seed(frame=frame, bbox=bbox, position=(320, 240), timestamp_ns=1_000_000_000, target_id=7)
    moved = cv2.warpAffine(frame, np.float32([[1, 0, 2], [0, 1, 1]]), (640, 480))
    result = _validate(guard, moved, predicted_position=(322, 241))
    assert result.trustworthy
    assert result.residual_px < 1.0
    assert guard._gray.nbytes <= 160 * 160
    assert not np.shares_memory(guard._gray, frame)


def test_periodic_stripes_cannot_validate_target_motion():
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[:] = ((np.arange(320) // 4) % 2 * 255)[None, :, None]
    guard = _guard(frame)
    moved = cv2.warpAffine(frame, np.float32([[1, 0, 8], [0, 1, 0]]), (320, 240))
    assert not _validate(guard, moved, predicted_position=(160, 120)).trustworthy
    guard = _guard()
    guard.reset()
    assert not _validate(guard, _textured_frame()).trustworthy


def test_feature_attrition_never_lowers_agreement_below_original_detector_seed(monkeypatch):
    guard = _guard()

    def dropping_flow(previous, current, points, output, **kwargs):
        status = np.zeros((len(points), 1), np.uint8)
        status[: (len(points) * 3 + 4) // 5] = 1
        return points.copy(), status, np.zeros((len(points), 1), np.float32)

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", dropping_flow)
    assert _validate(guard, _textured_frame(), predicted_position=(160, 120)).trustworthy
    assert not _validate(
        guard,
        _textured_frame(),
        predicted_position=(160, 120),
        timestamp_ns=1_040_000_000,
    ).trustworthy
