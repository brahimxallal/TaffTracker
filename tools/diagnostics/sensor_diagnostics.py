"""Offline diagnostics only: one-way arrivals cannot validate an Android clock."""

from __future__ import annotations

import math

import numpy as np


def diagnose_clock(pairs: list[tuple[int, int]], *, source_clock: str) -> dict:
    """Fit host arrival = scale * source + offset; offset contains network delay."""
    if len(pairs) < 2 or source_clock not in {
        "android_camera_sensor",
        "android_media_presentation",
        "synthetic_android_monotonic",
    }:
        raise ValueError("at least two pairs and an explicit supported source clock required")
    if any(not all(isinstance(v, int) and v >= 0 for v in p) for p in pairs):
        raise ValueError("clock pairs must contain nonnegative integer nanoseconds")
    source = np.asarray([p[0] for p in pairs], dtype=np.float64)
    host = np.asarray([p[1] for p in pairs], dtype=np.float64)
    resets = int(np.sum(np.diff(source) < 0))
    duplicates = int(np.sum(np.diff(source) == 0))
    host_backwards = int(np.sum(np.diff(host) <= 0))
    drift, residual_ms = None, None
    if not resets and not host_backwards and np.ptp(source) > 0:
        x, y = source - source[0], host - host[0]
        scale = float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean()))
        residual = y - (scale * x + float(np.mean(y - scale * x)))
        drift = (scale - 1.0) * 1e6
        residual_ms = float(np.sqrt(np.mean(residual**2))) / 1e6
    return {
        "source_clock": source_clock,
        "pairs": len(pairs),
        "source_resets": resets,
        "source_duplicates": duplicates,
        "host_nonmonotonic": host_backwards,
        "drift_ppm": drift,
        "arrival_fit_rms_ms": residual_ms,
        "offset_interpretation": "one_way_arrival_fit_contains_unknown_transport_delay",
        "hardware_clock_validated": False,
        "fusion_allowed": False,
        "gate": "requires device clock-domain negotiation and independent synchronization validation",
    }


def diagnose_gyro(
    samples: list[dict],
    *,
    now_host_ns: int,
    stationary: bool = False,
    stale_after_ms: float = 100.0,
) -> dict:
    if not math.isfinite(stale_after_ms) or stale_after_ms <= 0:
        raise ValueError("staleness bound must be positive and finite")
    age = None
    bias = None
    future = False
    if samples:
        values = np.asarray([s["gyro_rad_s"] for s in samples], dtype=np.float64)
        if values.shape != (len(samples), 3) or not np.all(np.isfinite(values)):
            raise ValueError("gyro values must be finite triples")
        elapsed = now_host_ns - samples[-1]["host_received_ns"]
        future = elapsed < 0
        age = max(0.0, elapsed / 1e6)
        if stationary:
            bias = np.mean(values, axis=0).tolist()
    return {
        "sample_count": len(samples),
        "host_arrival_age_ms": age,
        "sensor_age_ms": None,
        "future_host_arrival": future,
        "stale": age is None or future or age > stale_after_ms,
        "stationary_bias_rad_s": bias,
        "bias_assumes_stationary": stationary,
        "fusion_allowed": False,
        "fallback": "vision_only",
    }
