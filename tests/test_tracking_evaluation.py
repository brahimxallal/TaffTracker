from __future__ import annotations

from dataclasses import replace

import pytest


def test_fixed_suite_repeats_through_real_tracking_and_controller():
    from src.config import InferenceScheduleConfig, PipelineConfig, TrackingConfig
    from tools.validation.tracking_suite import evaluate_suite

    config = PipelineConfig(
        mode="video",
        target="human",
        source="synthetic",
        tracking=TrackingConfig(
            inference_schedule=InferenceScheduleConfig(detector_locked_stride=4)
        ),
    )
    first = evaluate_suite(config, frames=65)
    second = evaluate_suite(config, frames=65)
    assert first == second
    assert {s["name"] for s in first["scenarios"]} == {
        "crossing_targets",
        "partial_occlusion",
        "full_occlusion",
        "fast_turns",
        "camera_motion",
        "variable_intervals",
        "stale_sensors",
    }
    assert len(first["input_hash"]) == len(first["environment_hash"]) == 64
    assert first["implementation"] == "BoTSORT/TrackingPipeline/compute_auto_command"
    assert any(s["metrics"]["detector_duty"] < 1 for s in first["scenarios"])
    assert any(s["metrics"]["angular_rms_deg"] > 0 for s in first["scenarios"])
    assert any(s["metrics"]["source_duplicates"] > 0 for s in first["scenarios"])
    assert first["physical_gain_claim"] is False


def test_default_suite_keeps_detector_on_every_frame():
    from src.config import PipelineConfig
    from tools.validation.tracking_suite import evaluate_suite

    config = PipelineConfig(mode="video", target="human", source="synthetic")
    report = evaluate_suite(config, frames=30, scenarios=("fast_turns",))
    assert report["scenarios"][0]["metrics"]["detector_duty"] == 1.0


def test_duplicate_source_frames_refresh_detector_without_dropping_samples(monkeypatch):
    from src.config import InferenceScheduleConfig, PipelineConfig, TrackingConfig
    from tools.validation import tracking_suite as suite

    observed_rows = []
    summarize = suite.summarize_rows

    def record_rows(rows):
        observed_rows.extend(rows)
        return summarize(rows)

    monkeypatch.setattr(suite, "summarize_rows", record_rows)
    config = PipelineConfig(
        mode="video",
        target="human",
        source="synthetic",
        tracking=TrackingConfig(
            inference_schedule=InferenceScheduleConfig(detector_locked_stride=4)
        ),
    )
    report = suite.evaluate_suite(config, frames=30, scenarios=("variable_intervals",))
    duplicates = [(index + 1, row) for index, row in enumerate(observed_rows) if row["duplicate"]]
    assert [frame_id for frame_id, _ in duplicates] == [14, 27]
    assert all(row["detector"] for _, row in duplicates)
    assert any(not row["detector"] for row in observed_rows)
    assert len(observed_rows) == 30
    assert report["scenarios"][0]["metrics"]["evaluated_frames"] == 20
    assert report["scenarios"][0]["metrics"]["source_duplicates"] == 2


@pytest.mark.parametrize(
    "disruption", ["backwards", "gap", "domain", "presence", "invalid_domain", "stable_absent"]
)
def test_suite_qualifies_source_metadata_without_changing_truth_or_coverage(
    monkeypatch, disruption
):
    from src.config import InferenceScheduleConfig, PipelineConfig, TrackingConfig
    from tools.validation import tracking_suite as suite

    generate = suite.synthetic_inputs
    summarize = suite.summarize_rows
    observed_rows = []

    def source_inputs(name, frames):
        samples = generate(name, frames)
        for index, sample in enumerate(samples):
            # Delivered metadata is separate from the fixture's source-image truth.
            sample["source_timestamp_ns"] = sample["t_ns"] - 1_000_000_000
            if disruption == "stable_absent":
                sample["source_clock_domain"] = "unknown"
                sample["source_timestamp_ns"] = None
            elif index >= 13:
                if disruption == "backwards":
                    sample["source_timestamp_ns"] -= 100_000_000
                elif disruption == "gap":
                    sample["source_timestamp_ns"] += 200_000_000
                elif disruption == "domain":
                    sample["source_clock_domain"] = "android_media_presentation"
                elif disruption == "presence":
                    sample["source_timestamp_ns"] = None
                elif disruption == "invalid_domain":
                    sample["source_clock_domain"] = "unqualified_clock"
        return samples

    def record_rows(rows):
        observed_rows.extend(rows)
        return summarize(rows)

    monkeypatch.setattr(suite, "synthetic_inputs", source_inputs)
    monkeypatch.setattr(suite, "summarize_rows", record_rows)
    config = PipelineConfig(
        mode="video",
        target="human",
        source="synthetic",
        tracking=TrackingConfig(
            inference_schedule=InferenceScheduleConfig(detector_locked_stride=4)
        ),
    )
    report = suite.evaluate_suite(config, frames=30, scenarios=("variable_intervals",))
    assert observed_rows[13]["detector"] is (disruption != "stable_absent")
    assert len(observed_rows) == 30
    assert report["scenarios"][0]["metrics"]["evaluated_frames"] == 20
    assert report["scenarios"][0]["metrics"]["source_duplicates"] == 2


def test_metrics_count_identity_failure_reacquisition_and_nonzero_errors():
    from tools.validation.tracking_suite import summarize_rows

    rows = [
        dict(
            t_ns=0,
            warmup=False,
            visible=True,
            acquired=True,
            identity=0,
            track_id=1,
            error_deg=1.0,
            command=(0.0, 0.0),
            clipped=False,
            age_ms=10.0,
            detector=True,
            duplicate=False,
            source_ns=0,
        ),
        dict(
            t_ns=20_000_000,
            warmup=False,
            visible=False,
            acquired=False,
            identity=None,
            track_id=1,
            error_deg=None,
            command=(0.0, 0.0),
            clipped=False,
            age_ms=20.0,
            detector=False,
            duplicate=False,
            source_ns=20_000_000,
        ),
        dict(
            t_ns=40_000_000,
            warmup=False,
            visible=True,
            acquired=True,
            identity=1,
            track_id=2,
            error_deg=3.0,
            command=(1.0, 0.0),
            clipped=True,
            age_ms=30.0,
            detector=True,
            duplicate=True,
            source_ns=20_000_000,
        ),
        dict(
            t_ns=60_000_000,
            warmup=False,
            visible=True,
            acquired=True,
            identity=0,
            track_id=3,
            error_deg=2.0,
            command=(1.5, 0.0),
            clipped=False,
            age_ms=40.0,
            detector=True,
            duplicate=False,
            source_ns=60_000_000,
        ),
    ]
    metrics = summarize_rows(rows)
    assert metrics["id_switches"] == 1
    assert metrics["false_relocks"] == 1
    assert metrics["reacquisition_ms"] == [20.0]
    assert metrics["angular_rms_deg"] == pytest.approx((14 / 3) ** 0.5)
    assert metrics["clipping_frames"] == 1
    assert metrics["capture_age_ms"]["p95"] == 40.0


def test_identity_metrics_use_measured_track_bbox_not_lagging_filtered_aim():
    from src.shared.types import Track
    from tools.validation.tracking_suite import measurement_identities

    tracks = [Track(7, [295.0, 275.0, 345.0, 365.0], 0.95)]
    truths = [(320.0, 320.0, 0.95, 0), (325.0, 340.0, 0.82, 1)]
    assert measurement_identities(tracks, truths) == {7: 0}


def test_real_config_changes_are_hashed_and_warmup_is_excluded():
    from src.config import PipelineConfig
    from tools.validation.tracking_suite import evaluate_suite

    config = PipelineConfig(mode="video", target="human", source="synthetic")
    changed = replace(config, gimbal=replace(config.gimbal, kp=2.0))
    a = evaluate_suite(config, frames=30, scenarios=("fast_turns",))
    b = evaluate_suite(changed, frames=30, scenarios=("fast_turns",))
    assert a["input_hash"] == b["input_hash"]
    assert a["config_hash"] != b["config_hash"]
    assert a["scenarios"][0]["metrics"]["evaluated_frames"] == 20


def test_firmware_model_uses_transmitted_command_velocity_for_fast_flag(sample_tracking_message):
    from tools.validation.firmware_model import FirmwareSmoothingModel

    model = FirmwareSmoothingModel()
    message = replace(sample_tracking_message, servo_angular_velocity=(0.0, 0.0))
    model.advance((0.0, 0.0), message=message, dt=0.005)
    model.advance((1.0, 0.0), message=message, dt=0.005)
    # A 200 deg/s command is FAST even if Kalman pixel velocity is zero.
    assert model.smoothed[0] == pytest.approx(0.9)


def test_clipping_metric_observes_real_controller_mechanical_limit():
    from src.config import PipelineConfig
    from tools.validation.tracking_suite import evaluate_suite

    config = PipelineConfig(mode="video", target="human", source="synthetic")
    config = replace(config, gimbal=replace(config.gimbal, pan_limit_deg=0.1, tilt_limit_deg=0.1))
    report = evaluate_suite(config, frames=30, scenarios=("fast_turns",))
    assert report["scenarios"][0]["metrics"]["clipping_frames"] > 0
