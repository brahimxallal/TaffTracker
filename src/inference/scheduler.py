from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from src.config import InferenceScheduleConfig


@dataclass(frozen=True)
class DetectorScheduleDecision:
    run_detector: bool
    reason: str


class DetectorScheduler:
    """Permit bounded predictions only with fresh semantic and visual evidence."""

    def __init__(self, config: InferenceScheduleConfig) -> None:
        self._config = config
        self._last_detector_frame_id: int | None = None
        self._last_detector_timestamp_ns: int | None = None
        self._last_detector_confidence: float = 0.0
        self._target_id: int | None = None
        self._last_frame_id: int | None = None
        self._last_timestamp_ns: int | None = None

    @property
    def adaptive_enabled(self) -> bool:
        return self._config.detector_skip_enabled and self._config.detector_locked_stride > 1

    def reset(self) -> None:
        self._last_detector_frame_id = None
        self._last_detector_timestamp_ns = None
        self._last_detector_confidence = 0.0
        self._target_id = None
        self._last_frame_id = None
        self._last_timestamp_ns = None

    @property
    def last_detector_confidence(self) -> float:
        return self._last_detector_confidence

    def mark_detector_result(
        self,
        *,
        frame_id: int,
        timestamp_ns: int,
        confidence: float,
        accepted_measurement: bool,
        target_id: int | None,
    ) -> None:
        # A detector miss, Kalman gate rejection or flow result is not a new observation.
        if not accepted_measurement or target_id is None:
            self._last_detector_confidence = 0.0
            return
        self._last_detector_frame_id = int(frame_id)
        self._last_detector_timestamp_ns = int(timestamp_ns)
        self._last_detector_confidence = (
            max(0.0, min(1.0, float(confidence))) if isfinite(confidence) else 0.0
        )
        self._target_id = target_id

    def should_run_detector(
        self,
        *,
        frame_id: int,
        timestamp_ns: int,
        has_predictable_lock: bool,
        force_detector: bool,
        target_id: int | None = None,
        prediction_uncertainty_deg: float | None = None,
        motion_trustworthy: bool | None = None,
    ) -> DetectorScheduleDecision:
        cfg = self._config
        if not cfg.detector_skip_enabled:
            return DetectorScheduleDecision(True, "disabled")
        if cfg.detector_locked_stride <= 1:
            return DetectorScheduleDecision(True, "stride")
        previous_frame = self._last_frame_id
        previous_timestamp = self._last_timestamp_ns
        self._last_frame_id = frame_id
        self._last_timestamp_ns = timestamp_ns
        if (
            (previous_frame is not None and frame_id <= previous_frame)
            or (previous_timestamp is not None and timestamp_ns <= previous_timestamp)
            or (
                self._last_detector_timestamp_ns is not None
                and self._last_detector_frame_id is not None
                and (
                    timestamp_ns <= self._last_detector_timestamp_ns
                    or frame_id <= self._last_detector_frame_id
                )
            )
        ):
            self.reset()
            return DetectorScheduleDecision(True, "clock_discontinuity")
        if force_detector:
            return DetectorScheduleDecision(True, "forced")
        if not has_predictable_lock or target_id is None:
            return DetectorScheduleDecision(True, "search")
        if self._last_detector_frame_id is None or self._last_detector_timestamp_ns is None:
            return DetectorScheduleDecision(True, "cold_start")
        if target_id != self._target_id:
            return DetectorScheduleDecision(True, "target_changed")

        frames_since_detector = int(frame_id) - self._last_detector_frame_id
        if frames_since_detector >= max(1, int(cfg.detector_locked_stride)):
            return DetectorScheduleDecision(True, "stride")

        age_ms = (int(timestamp_ns) - self._last_detector_timestamp_ns) / 1_000_000.0
        if age_ms >= cfg.detector_max_prediction_age_ms:
            return DetectorScheduleDecision(True, "prediction_age")
        if self._last_detector_confidence < cfg.detector_min_skip_confidence:
            return DetectorScheduleDecision(True, "low_confidence")
        if (
            prediction_uncertainty_deg is None
            or not isfinite(prediction_uncertainty_deg)
            or prediction_uncertainty_deg < 0.0
        ):
            return DetectorScheduleDecision(True, "uncertainty_unavailable")
        if prediction_uncertainty_deg > cfg.prediction_max_uncertainty_deg:
            return DetectorScheduleDecision(True, "uncertainty")
        if motion_trustworthy is not True:
            return DetectorScheduleDecision(True, "motion")

        return DetectorScheduleDecision(False, "predict")
