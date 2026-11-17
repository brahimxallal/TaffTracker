"""Small image-motion checks; never semantic detections or filter measurements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor

import cv2
import numpy as np

from src.config import InferenceScheduleConfig


@dataclass(frozen=True, slots=True)
class MotionValidation:
    trustworthy: bool
    residual_px: float | None = None


class TargetMotionGuard:
    """Check bounded sparse flow against model motion on a detector-seeded ROI.

    Stores only a reduced grayscale target patch and at most 48 feature points.
    Forward/backward consistency, photometric error and motion agreement must all
    pass. This checks image motion, without establishing target identity.
    """

    def __init__(self, config: InferenceScheduleConfig) -> None:
        self._config = config
        self.reset()

    def reset(self) -> None:
        self._gray: np.ndarray | None = None
        self._points: np.ndarray | None = None
        self._roi: tuple[int, int, int, int] | None = None
        self._size: tuple[int, int] | None = None
        self._scale: np.ndarray | None = None
        self._frame_shape: tuple[int, ...] | None = None
        self._position: tuple[float, float] | None = None
        self._timestamp_ns: int | None = None
        self._target_id: int | None = None
        self._seed_point_count = 0

    def _gray_roi(self, frame: np.ndarray) -> np.ndarray:
        assert self._roi is not None and self._size is not None
        x1, y1, x2, y2 = self._roi
        # Resize before conversion: no full-resolution grayscale copy is made.
        small = cv2.resize(frame[y1:y2, x1:x2], self._size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def seed(
        self,
        *,
        frame: np.ndarray,
        bbox: Sequence[float] | None,
        position: tuple[float, float],
        timestamp_ns: int,
        target_id: int | None,
    ) -> None:
        self.reset()
        if (
            target_id is None
            or bbox is None
            or len(bbox) != 4
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
            or not np.all(np.isfinite((*bbox, *position)))
        ):
            return
        height, width = frame.shape[:2]
        x1, y1 = max(0, floor(bbox[0])), max(0, floor(bbox[1]))
        x2, y2 = min(width, ceil(bbox[2])), min(height, ceil(bbox[3]))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return
        ratio = min(1.0, self._config.motion_roi_max_size_px / max(x2 - x1, y2 - y1))
        self._roi = x1, y1, x2, y2
        self._size = max(1, round((x2 - x1) * ratio)), max(1, round((y2 - y1) * ratio))
        self._scale = np.array([self._size[0] / (x2 - x1), self._size[1] / (y2 - y1)])
        try:
            gray = self._gray_roi(frame)
            # Restrict features to the interior, reducing box-edge/background influence.
            mask = np.zeros_like(gray)
            margin_y, margin_x = max(2, gray.shape[0] // 10), max(2, gray.shape[1] // 10)
            mask[margin_y:-margin_y, margin_x:-margin_x] = 255
            points = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=48,
                qualityLevel=0.03,
                minDistance=5,
                mask=mask,
            )
        except cv2.error:
            self.reset()
            return
        if points is None or len(points) < self._config.motion_min_points:
            self.reset()
            return
        self._gray, self._points = gray, points
        self._seed_point_count = len(points)
        self._frame_shape = frame.shape
        self._position, self._timestamp_ns, self._target_id = position, timestamp_ns, target_id

    def validate(
        self,
        *,
        frame: np.ndarray,
        predicted_position: tuple[float, float],
        timestamp_ns: int,
        target_id: int | None,
    ) -> MotionValidation:
        if (
            self._gray is None
            or self._points is None
            or self._position is None
            or self._scale is None
            or target_id != self._target_id
            or frame.shape != self._frame_shape
            or frame.dtype != np.uint8
            or self._timestamp_ns is None
            or timestamp_ns <= self._timestamp_ns
            or (timestamp_ns - self._timestamp_ns) / 1e6
            >= self._config.detector_max_prediction_age_ms
            or not np.all(np.isfinite(predicted_position))
        ):
            self.reset()
            return MotionValidation(False)
        try:
            gray = self._gray_roi(frame)
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03)
            # With flags=0 these tiny nextPts arrays are output storage, not a model seed.
            forward, valid, error = cv2.calcOpticalFlowPyrLK(
                self._gray,
                gray,
                self._points,
                np.empty_like(self._points),
                winSize=(15, 15),
                maxLevel=2,
                criteria=criteria,
                flags=0,
            )
            if forward is None or valid is None or error is None:
                self.reset()
                return MotionValidation(False)
            backward, back_valid, back_error = cv2.calcOpticalFlowPyrLK(
                gray,
                self._gray,
                forward,
                np.empty_like(forward),
                winSize=(15, 15),
                maxLevel=2,
                criteria=criteria,
                flags=0,
            )
        except cv2.error:
            self.reset()
            return MotionValidation(False)
        if backward is None or back_valid is None or back_error is None:
            self.reset()
            return MotionValidation(False)
        origin, moved, returned = (
            values.reshape(-1, 2) for values in (self._points, forward, backward)
        )
        good = (
            valid.ravel().astype(bool)
            & back_valid.ravel().astype(bool)
            & np.isfinite(moved).all(axis=1)
            & np.isfinite(returned).all(axis=1)
            & (error.ravel() < 20.0)
            & (back_error.ravel() < 20.0)
            & (np.linalg.norm(returned - origin, axis=1) <= 1.0)
            & (moved[:, 0] >= 2)
            & (moved[:, 0] < gray.shape[1] - 2)
            & (moved[:, 1] >= 2)
            & (moved[:, 1] < gray.shape[0] - 2)
        )
        minimum = max(self._config.motion_min_points, ceil(self._seed_point_count * 0.6))
        if np.count_nonzero(good) < minimum:
            self.reset()
            return MotionValidation(False)
        displacement = (moved[good] - origin[good]) / self._scale
        expected = np.subtract(predicted_position, self._position)
        residual = np.linalg.norm(displacement - expected, axis=1)
        # Anchor agreement to the detector seed; feature attrition cannot relax it.
        inliers = residual <= self._config.motion_max_residual_px
        if np.count_nonzero(inliers) < minimum:
            self.reset()
            return MotionValidation(False)
        self._gray = gray
        self._points = np.ascontiguousarray(moved[good][inliers].reshape(-1, 1, 2))
        self._position, self._timestamp_ns = predicted_position, timestamp_ns
        return MotionValidation(True, float(np.median(residual[inliers])))
