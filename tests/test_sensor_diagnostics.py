from __future__ import annotations

import pytest


def test_offline_alignment_estimates_drift_but_never_validates_android_clock():
    from tools.diagnostics.sensor_diagnostics import diagnose_clock

    pairs = [(i * 10_000_000, 9_000_000_000 + int(i * 10_000_000 * 1.0001)) for i in range(20)]
    report = diagnose_clock(pairs, source_clock="android_camera_sensor")
    assert report["drift_ppm"] == pytest.approx(100, abs=0.1)
    assert report["fusion_allowed"] is False
    assert report["hardware_clock_validated"] is False
    assert "one_way" in report["offset_interpretation"]


def test_sensor_diagnostics_rejects_reset_and_reports_stale_bias_without_cross_clock_age():
    from tools.diagnostics.sensor_diagnostics import diagnose_clock, diagnose_gyro

    reset = diagnose_clock([(10, 100), (20, 110), (1, 120)], source_clock="android_camera_sensor")
    assert reset["source_resets"] == 1
    assert reset["drift_ppm"] is None
    report = diagnose_gyro(
        [
            {"source_ns": 1_000, "host_received_ns": 10_000, "gyro_rad_s": (0.1, -0.2, 0.3)},
            {"source_ns": 2_000, "host_received_ns": 20_000, "gyro_rad_s": (0.1, -0.2, 0.3)},
        ],
        now_host_ns=200_000_000,
        stationary=True,
    )
    assert report["stale"] is True
    assert report["host_arrival_age_ms"] == pytest.approx(199.98)
    assert report["stationary_bias_rad_s"] == pytest.approx([0.1, -0.2, 0.3])
    assert report["sensor_age_ms"] is None
    assert report["fusion_allowed"] is False


def test_clock_alignment_requires_enough_finite_ordered_pairs():
    from tools.diagnostics.sensor_diagnostics import diagnose_clock

    with pytest.raises(ValueError):
        diagnose_clock([(1, 2)], source_clock="android_camera_sensor")
