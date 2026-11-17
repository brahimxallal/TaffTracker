from __future__ import annotations

import math
import time
from dataclasses import dataclass
from queue import Empty, Full
from typing import Any


@dataclass(frozen=True, slots=True)
class RuntimeTelemetry:
    frame_id: int
    timestamp_ns: int
    target_kind: str
    target_acquired: bool
    state_source: str
    track_id: int | None
    confidence: float
    filtered_pixel: tuple[float, float] | None
    filtered_angles: tuple[float, float] | None
    fps: float
    inference_ms: float
    tracking_ms: float
    postprocess_ms: float
    wait_ms: float
    total_latency_ms: float
    transport_status: str
    packet_sequence: int
    lock_frames: int
    total_frames: int
    display_drops: int
    display_total: int
    capture_age_ms: float = 0.0
    skipped_frames: int = 0
    source_timestamp_ns: int | None = None
    source_clock_domain: str = "unknown"
    detector_runs: int = 0
    processed_frames: int = 0
    producer_drops: int = 0
    consumer_skips: int = 0
    reconnects: int | None = None
    clipping_count: int | None = None
    safe_stops: int | None = None
    watchdog_observations: int | None = None
    last_true_measurement_ns: int | None = None
    measurement_age_ms: float | None = None
    prediction_std_px: float | None = None


@dataclass(frozen=True, slots=True)
class TransportTelemetry:
    host_timestamp_ns: int
    reconnects: int
    safe_stop_attempts: int
    counters_final: bool


def put_latest(queue: Any | None, item: Any) -> None:
    """Publish only the newest telemetry item without blocking the hot path."""
    if queue is None:
        return
    try:
        queue.put_nowait(item)
        return
    except Full:
        pass

    try:
        queue.get_nowait()
    except Empty:
        pass

    try:
        queue.put_nowait(item)
    except Full:
        pass


def put_terminal(queue: Any | None, item: TransportTelemetry, *, timeout_s: float = 0.1) -> bool:
    """Shutdown-only bounded delivery, allowing an mp.Queue feeder to become visible.

    A full multiprocessing queue may still look empty to get_nowait while its
    feeder owns the previous item. Wait briefly for that item before replacing
    it; hot frame telemetry continues to use put_latest without waiting.
    """
    if not math.isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("terminal telemetry timeout must be finite and nonnegative")
    if queue is None:
        return False
    deadline = time.perf_counter() + timeout_s
    while True:
        try:
            queue.put_nowait(item)
            return True
        except Full:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return False
            try:
                queue.get(timeout=min(remaining, 0.01))
            except Empty:
                pass
            except (EOFError, OSError, ValueError):
                return False
        except (OSError, ValueError):
            return False
