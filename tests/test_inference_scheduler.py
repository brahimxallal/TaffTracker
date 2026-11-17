from __future__ import annotations

import pytest

from src.config import InferenceScheduleConfig
from src.inference.scheduler import DetectorScheduler


def _scheduler(**overrides) -> DetectorScheduler:
    scheduler = DetectorScheduler(InferenceScheduleConfig(detector_locked_stride=4, **overrides))
    scheduler.mark_detector_result(
        frame_id=1,
        timestamp_ns=1_000_000_000,
        confidence=0.9,
        accepted_measurement=True,
        target_id=7,
    )
    return scheduler


def _decide(scheduler, **overrides):
    arguments = dict(
        frame_id=2,
        timestamp_ns=1_020_000_000,
        has_predictable_lock=True,
        force_detector=False,
        target_id=7,
        prediction_uncertainty_deg=0.2,
        motion_trustworthy=True,
    )
    return scheduler.should_run_detector(**(arguments | overrides))


def test_default_schedule_never_skips_even_with_good_evidence():
    assert InferenceScheduleConfig().detector_locked_stride == 1
    scheduler = DetectorScheduler(InferenceScheduleConfig())
    assert _decide(scheduler).run_detector


def test_scheduler_skips_only_inside_stride_and_true_measurement_age_bounds():
    scheduler = _scheduler()
    assert not _decide(scheduler).run_detector
    assert not _decide(scheduler, frame_id=3, timestamp_ns=1_040_000_000).run_detector
    result = _decide(scheduler, frame_id=5, timestamp_ns=1_060_000_000)
    assert result.run_detector and result.reason == "stride"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"has_predictable_lock": False}, "search"),
        ({"force_detector": True}, "forced"),
        ({"target_id": 8}, "target_changed"),
        ({"target_id": None}, "search"),
        ({"prediction_uncertainty_deg": None}, "uncertainty_unavailable"),
        ({"prediction_uncertainty_deg": float("nan")}, "uncertainty_unavailable"),
        ({"prediction_uncertainty_deg": float("inf")}, "uncertainty_unavailable"),
        ({"prediction_uncertainty_deg": -1.0}, "uncertainty_unavailable"),
        ({"prediction_uncertainty_deg": 2.0}, "uncertainty"),
        ({"motion_trustworthy": False}, "motion"),
        ({"motion_trustworthy": None}, "motion"),
        ({"timestamp_ns": 1_120_000_000}, "prediction_age"),
        ({"timestamp_ns": 999_000_000}, "clock_discontinuity"),
        ({"timestamp_ns": 1_000_000_000}, "clock_discontinuity"),
        ({"frame_id": 1}, "clock_discontinuity"),
    ],
)
def test_scheduler_fails_closed_when_any_skip_evidence_is_untrustworthy(overrides, reason):
    result = _decide(_scheduler(), **overrides)
    assert result.run_detector and result.reason == reason


def test_scheduler_detects_a_clock_regression_between_prediction_frames():
    scheduler = _scheduler()
    assert not _decide(scheduler).run_detector
    result = _decide(scheduler, frame_id=3, timestamp_ns=1_010_000_000)
    assert result.run_detector and result.reason == "clock_discontinuity"
    assert _decide(scheduler, frame_id=4, timestamp_ns=1_030_000_000).run_detector


@pytest.mark.parametrize("confidence", [0.5, float("nan"), float("inf")])
def test_low_or_nonfinite_detector_confidence_forces_another_detector(confidence):
    scheduler = _scheduler()
    scheduler.mark_detector_result(
        frame_id=1,
        timestamp_ns=1_000_000_000,
        confidence=confidence,
        accepted_measurement=True,
        target_id=7,
    )
    assert _decide(scheduler).reason == "low_confidence"


def test_rejected_detection_never_renews_true_measurement_age():
    scheduler = _scheduler(detector_max_prediction_age_ms=50.0)
    scheduler.mark_detector_result(
        frame_id=2,
        timestamp_ns=1_040_000_000,
        confidence=0.95,
        accepted_measurement=False,
        target_id=7,
    )
    result = _decide(scheduler, frame_id=3, timestamp_ns=1_060_000_000)
    assert result.run_detector and result.reason == "prediction_age"


def test_reset_requires_new_detector_measurement_before_predictions_resume():
    scheduler = _scheduler()
    scheduler.reset()
    assert _decide(scheduler).reason == "cold_start"
    scheduler.mark_detector_result(
        frame_id=2,
        timestamp_ns=1_020_000_000,
        confidence=0.9,
        accepted_measurement=True,
        target_id=7,
    )
    assert not _decide(scheduler, frame_id=3, timestamp_ns=1_040_000_000).run_detector
