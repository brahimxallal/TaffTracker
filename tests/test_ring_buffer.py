from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pytest

from src.calibration.camera_model import FrameGeometry
from src.shared.ring_buffer import SharedRingBuffer


def _read_from_attached_buffer(layout, write_index, result_queue) -> None:
    buffer = SharedRingBuffer.attach(layout, write_index)
    try:
        record = buffer.read_latest(copy=True)
        if record is None:
            result_queue.put(None)
            return
        result_queue.put((record.frame_id, record.timestamp_ns, int(record.frame[0, 0, 0])))
    finally:
        buffer.close()


@pytest.mark.unit
def test_ring_buffer_default_slot_count_is_eight() -> None:
    buffer, _ = SharedRingBuffer.create((2, 2, 3))

    try:
        assert buffer.layout.num_slots == 8
    finally:
        buffer.cleanup()


@pytest.mark.unit
def test_ring_buffer_round_trip() -> None:
    buffer, write_index = SharedRingBuffer.create((4, 4, 3), num_slots=3)
    frame = np.full((4, 4, 3), 17, dtype=np.uint8)

    try:
        frame_id = buffer.write(frame, timestamp_ns=42)
        record = buffer.read_latest(copy=True)

        assert frame_id == 1
        assert record is not None
        assert record.frame_id == 1
        assert record.timestamp_ns == 42
        assert np.array_equal(record.frame, frame)
        assert record.frame is not frame
    finally:
        buffer.cleanup()


@pytest.mark.integration
def test_ring_buffer_attach_in_spawned_process() -> None:
    context = mp.get_context("spawn")
    buffer, write_index = SharedRingBuffer.create((2, 2, 3), num_slots=3, context=context)
    frame = np.full((2, 2, 3), 9, dtype=np.uint8)
    result_queue = context.Queue()

    try:
        buffer.write(frame, timestamp_ns=99)
        process = context.Process(
            target=_read_from_attached_buffer,
            args=(buffer.layout, write_index, result_queue),
        )
        process.start()
        process.join(10)

        assert process.exitcode == 0
        assert result_queue.get(timeout=1) == (1, 99, 9)
    finally:
        buffer.cleanup()


@pytest.mark.unit
def test_ring_buffer_reads_specific_frame_before_overwrite() -> None:
    buffer, _ = SharedRingBuffer.create((2, 2, 3), num_slots=3)

    try:
        for frame_id, value in enumerate((11, 22, 33), start=1):
            buffer.write(np.full((2, 2, 3), value, dtype=np.uint8), timestamp_ns=frame_id)

        record = buffer.read_frame(2, copy=True)

        assert record is not None
        assert record.frame_id == 2
        assert record.timestamp_ns == 2
        assert int(record.frame[0, 0, 0]) == 22
    finally:
        buffer.cleanup()


@pytest.mark.unit
def test_ring_buffer_returns_none_for_overwritten_frame() -> None:
    buffer, _ = SharedRingBuffer.create((2, 2, 3), num_slots=3)

    try:
        for frame_id, value in enumerate((1, 2, 3, 4), start=1):
            buffer.write(np.full((2, 2, 3), value, dtype=np.uint8), timestamp_ns=frame_id)

        assert buffer.read_frame(1, copy=True) is None
    finally:
        buffer.cleanup()


def test_ring_geometry_travels_with_each_frame_and_is_visible_when_attached():
    buffer, write_index = SharedRingBuffer.create((8, 8, 3), num_slots=3)
    attached = SharedRingBuffer.attach(buffer.layout, write_index)
    first = FrameGeometry.letterbox((16, 9), (8, 8))
    second = FrameGeometry.letterbox((9, 16), (8, 8))
    try:
        buffer.write(np.full((8, 8, 3), 17, dtype=np.uint8), 42, geometry=first)
        buffer.write(np.full((8, 8, 3), 23, dtype=np.uint8), 43, geometry=second)
        record = attached.read_frame(1, copy=True)
        assert record.geometry == first
        assert int(record.frame[0, 0, 0]) == 17
        record = attached.read_latest(copy=True)
        assert record.geometry == second
        assert int(record.frame[0, 0, 0]) == 23
        # Stable metadata reuses the same immutable geometry object.
        assert attached.read_latest().geometry is record.geometry
    finally:
        attached.close()
        buffer.cleanup()


def test_ring_write_without_geometry_clears_overwritten_slot_metadata():
    buffer, _ = SharedRingBuffer.create((8, 8, 3), num_slots=1)
    try:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        buffer.write(frame, 1, geometry=FrameGeometry.letterbox((16, 9), (8, 8)))
        buffer.write(frame, 2)
        assert buffer.read_latest().geometry is None
    finally:
        buffer.cleanup()


def test_ring_rejects_geometry_for_different_output_dimensions():
    buffer, _ = SharedRingBuffer.create((8, 8, 3), num_slots=1)
    try:
        with pytest.raises(ValueError, match="geometry.output_size"):
            buffer.write(
                np.zeros((8, 8, 3), dtype=np.uint8),
                1,
                geometry=FrameGeometry.letterbox((16, 9), (10, 10)),
            )
        assert buffer.is_empty()
    finally:
        buffer.cleanup()


def test_lease_keeps_pixels_and_metadata_stable_and_producer_drops_without_waiting():
    import time

    buffer, _ = SharedRingBuffer.create((32, 32, 3), num_slots=1)
    geometry = FrameGeometry.letterbox((64, 36), (32, 32))
    try:
        buffer.write(np.full((32, 32, 3), 17, dtype=np.uint8), 42, geometry=geometry)
        lease = buffer.acquire_latest()
        assert lease is not None
        with lease as record:
            assert np.shares_memory(record.frame, buffer._frames)
            assert not record.frame.flags.writeable
            started = time.perf_counter()
            for _ in range(100):
                assert buffer.write(np.full((32, 32, 3), 99, dtype=np.uint8), 43) is None
            assert time.perf_counter() - started < 0.5
            assert buffer.dropped_input_count == 100
            assert record.timestamp_ns == 42
            assert record.geometry == geometry
            assert np.all(record.frame == 17)
        assert buffer.write(np.full((32, 32, 3), 99, dtype=np.uint8), 44) == 2
        assert buffer.read_frame(1) is None
    finally:
        buffer.cleanup()


def test_lease_release_is_idempotent_and_context_error_releases_slot():
    buffer, _ = SharedRingBuffer.create((2, 2, 3), num_slots=1)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    try:
        buffer.write(frame, 1)
        lease = buffer.acquire_latest()
        with pytest.raises(RuntimeError, match="processing failed"):
            with lease:
                raise RuntimeError("processing failed")
        lease.release()
        assert buffer.write(frame, 2) == 2
        assert buffer.acquire_frame(1) is None
        assert buffer.acquire_latest(after_frame_id=2) is None
    finally:
        buffer.cleanup()


def test_copied_reads_release_the_slot_and_do_not_change_after_overwrite():
    buffer, _ = SharedRingBuffer.create((2, 2, 3), num_slots=1)
    try:
        buffer.write(np.full((2, 2, 3), 7, dtype=np.uint8), 1)
        record = buffer.read_latest(copy=True)
        assert buffer.write(np.full((2, 2, 3), 9, dtype=np.uint8), 2) == 2
        assert np.all(record.frame == 7)
        with pytest.raises(ValueError, match="acquire"):
            buffer.read_latest(copy=False)
    finally:
        buffer.cleanup()


def _hold_spawned_lease(layout, write_index, acquired, release, results):
    buffer = SharedRingBuffer.attach(layout, write_index)
    try:
        with buffer.acquire_latest() as record:
            acquired.set()
            release.wait(10)
            results.put((record.frame_id, record.timestamp_ns, bool(np.all(record.frame == 23))))
    finally:
        buffer.close()


@pytest.mark.integration
def test_spawned_slow_consumer_lease_survives_fast_producer_wraparound():
    context = mp.get_context("spawn")
    buffer, write_index = SharedRingBuffer.create((128, 128, 3), num_slots=2, context=context)
    acquired, release = context.Event(), context.Event()
    results = context.Queue()
    process = context.Process(
        target=_hold_spawned_lease,
        args=(buffer.layout, write_index, acquired, release, results),
    )
    try:
        buffer.write(np.full((128, 128, 3), 23, dtype=np.uint8), 42)
        process.start()
        assert acquired.wait(10)
        assert buffer.write(np.full((128, 128, 3), 55, dtype=np.uint8), 43) == 2
        for _ in range(500):
            assert buffer.write(np.full((128, 128, 3), 99, dtype=np.uint8), 44) is None
        assert buffer.dropped_input_count == 500
        release.set()
        assert results.get(timeout=10) == (1, 42, True)
        process.join(10)
        assert process.exitcode == 0
        assert buffer.write(np.zeros((128, 128, 3), dtype=np.uint8), 45) == 3
        assert buffer.read_frame(1) is None
    finally:
        release.set()
        if process.is_alive():
            process.terminate()
        if process.pid is not None:
            process.join(10)
            process.close()
        results.close()
        results.join_thread()
        buffer.cleanup()


def test_ring_reflection_round_trip_and_rejects_reserved_transform_bits():
    buffer, _ = SharedRingBuffer.create((8, 8, 3), num_slots=1)
    try:
        geometry = FrameGeometry.letterbox(
            (16, 9),
            (8, 8),
            rotation_quarter_turns=3,
            reflected=True,
        )
        buffer.write(np.zeros((8, 8, 3), dtype=np.uint8), 1, geometry=geometry)
        assert buffer.read_latest().geometry == geometry
        buffer._meta[0]["geometry"][4] = 8
        with pytest.raises(ValueError, match="transform"):
            buffer.read_latest()
        assert buffer._meta[0]["readers"] == 0
    finally:
        buffer.cleanup()


def _write_pattern_frames(layout, write_index, done):
    import time

    buffer = SharedRingBuffer.attach(layout, write_index)
    frame = np.empty(layout.frame_shape, dtype=np.uint8)
    geometries = (
        FrameGeometry.letterbox((512, 256), (256, 256)),
        FrameGeometry.letterbox((256, 512), (256, 256), reflected=True),
    )
    try:
        for frame_id in range(1, 201):
            frame.fill(frame_id % 251)
            while buffer.write(frame, frame_id * 10, geometry=geometries[frame_id % 2]) is None:
                time.sleep(0.0001)
            time.sleep(0.0002)
    finally:
        done.set()
        buffer.close()


@pytest.mark.integration
def test_spawned_producer_copied_reads_remain_coherent_during_wraparound():
    context = mp.get_context("spawn")
    buffer, write_index = SharedRingBuffer.create((256, 256, 3), num_slots=2, context=context)
    done = context.Event()
    process = context.Process(target=_write_pattern_frames, args=(buffer.layout, write_index, done))
    records = 0
    last_frame_id = 0
    try:
        process.start()
        while not done.wait(0.0001):
            record = buffer.read_latest(after_frame_id=last_frame_id)
            if record is None:
                continue
            records += 1
            last_frame_id = record.frame_id
            assert np.all(record.frame == record.frame_id % 251)
            assert record.timestamp_ns == record.frame_id * 10
            assert record.geometry.reflected is bool(record.frame_id % 2)
        process.join(10)
        assert process.exitcode == 0
        assert records >= 5
    finally:
        if process.is_alive():
            process.terminate()
        if process.pid is not None:
            process.join(10)
            process.close()
        buffer.cleanup()


def test_malformed_geometry_is_rejected_on_every_read_without_leaking_a_lease():
    buffer, _ = SharedRingBuffer.create((8, 8, 3), num_slots=1)
    try:
        geometry = FrameGeometry.letterbox((16, 9), (8, 8))
        buffer.write(np.zeros((8, 8, 3), dtype=np.uint8), 1, geometry=geometry)
        assert buffer.read_latest().geometry == geometry
        buffer._meta[0]["geometry"][2] = 0
        for _ in range(2):
            with pytest.raises(ValueError, match="dimensions"):
                buffer.read_latest()
            assert buffer._meta[0]["readers"] == 0
    finally:
        buffer.cleanup()
