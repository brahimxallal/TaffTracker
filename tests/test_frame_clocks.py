from __future__ import annotations

import multiprocessing as mp

import numpy as np


def test_ring_preserves_source_timestamp_as_separate_clock():
    from src.shared.ring_buffer import SharedRingBuffer

    buffer, _ = SharedRingBuffer.create((4, 4, 3), num_slots=2)
    try:
        buffer.write(
            np.zeros((4, 4, 3), np.uint8),
            1000,
            source_timestamp_ns=9_000_000,
            source_clock_domain="android_camera_sensor",
        )
        record = buffer.read_latest()
        assert record.timestamp_ns == 1000
        assert record.source_timestamp_ns == 9_000_000
        assert record.source_clock_domain == "android_camera_sensor"
        buffer.write(np.zeros((4, 4, 3), np.uint8), 2000)
        assert buffer.read_latest().source_timestamp_ns is None
        assert buffer.read_latest().source_clock_domain == "unknown"
    finally:
        buffer.cleanup()


def test_capture_timestamp_is_read_completion_before_resize(monkeypatch):
    import src.capture.process as module
    from src.config import CameraConfig
    from src.shared.ring_buffer import SharedRingBuffer

    clock = [1000]
    shutdown = mp.Event()
    frame = np.zeros((8, 16, 3), np.uint8)

    class Capture:
        frame_timing = (9_000_000, "android_camera_sensor")

        def read(self):
            clock[0] = 2000
            shutdown.set()
            return True, frame

        def release(self):
            pass

    original_resize = module.cv2.resize

    def resize(*args, **kwargs):
        clock[0] += 50_000_000
        return original_resize(*args, **kwargs)

    buffer, write_index = SharedRingBuffer.create((4, 4, 3), num_slots=2)
    process = module.CaptureProcess(
        layout=buffer.layout,
        write_index=write_index,
        source="0",
        camera_config=CameraConfig(width=4, height=4),
        capture_done_event=mp.Event(),
        shutdown_event=shutdown,
        error_queue=None,
    )
    monkeypatch.setattr(process, "_open_capture", lambda: Capture())
    monkeypatch.setattr(module.time, "perf_counter_ns", lambda: clock[0])
    monkeypatch.setattr(module.cv2, "resize", resize)
    try:
        process.run()
        record = buffer.read_latest()
        assert record is not None
        assert record.timestamp_ns == 2000
        assert record.source_timestamp_ns == 9_000_000
        assert record.source_clock_domain == "android_camera_sensor"
    finally:
        buffer.cleanup()


def test_tracking_and_telemetry_keep_clock_and_cumulative_counter_metadata(sample_tracking_message):
    from dataclasses import replace

    from src.shared.telemetry import RuntimeTelemetry

    message = replace(
        sample_tracking_message,
        source_timestamp_ns=9000,
        source_clock_domain="android_camera_sensor",
        detector_runs=2,
        processed_frames=5,
        producer_drops=1,
        consumer_skips=3,
    )
    assert message.timestamp_ns != message.source_timestamp_ns
    assert message.detector_runs / message.processed_frames == 0.4
    assert RuntimeTelemetry.__dataclass_fields__["watchdog_observations"].default is None
