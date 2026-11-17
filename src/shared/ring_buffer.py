from __future__ import annotations

import ctypes
import multiprocessing as mp
from contextlib import ExitStack
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.sharedctypes import Synchronized
from typing import Self

import numpy as np

from src.calibration.camera_model import FrameGeometry

SOURCE_CLOCK_DOMAINS = (
    "unknown",
    "android_camera_sensor",
    "android_media_presentation",
    "droidcam_pts",
)

_META_DTYPE = np.dtype(
    [
        ("timestamp_ns", np.int64),
        ("source_timestamp_ns", np.int64),
        ("source_clock_domain", np.uint8),
        ("frame_id", np.int64),
        ("geometry", np.int32, (13,)),
        ("generation", np.uint64),
        ("readers", np.uint32),
    ]
)


@dataclass(frozen=True)
class RingBufferLayout:
    data_name: str
    meta_name: str
    frame_shape: tuple[int, ...]
    frame_dtype: str
    num_slots: int
    slot_locks: tuple[object, ...]
    dropped_inputs: Synchronized


@dataclass(frozen=True)
class FrameRecord:
    frame: np.ndarray
    timestamp_ns: int
    frame_id: int
    geometry: FrameGeometry | None = None
    source_timestamp_ns: int | None = None
    source_clock_domain: str = "unknown"


class FrameLease:
    """A borrowed frame, valid only until release or context-manager exit."""

    def __init__(self, buffer: SharedRingBuffer, slot: int, record: FrameRecord) -> None:
        self.record = record
        self._buffer = buffer
        self._slot = slot
        self._released = False

    def __enter__(self) -> FrameRecord:
        if self._released:
            raise RuntimeError("frame lease has already been released")
        return self.record

    def __exit__(self, *_exc) -> None:
        self.release()

    def release(self) -> None:
        if not self._released:
            with self._buffer._layout.slot_locks[self._slot]:
                self._buffer._meta[self._slot]["readers"] -= 1
            self._released = True
            self._buffer._leases.discard(self)


class SharedRingBuffer:
    def __init__(
        self,
        layout: RingBufferLayout,
        write_index: Synchronized,
        data_shm: SharedMemory,
        meta_shm: SharedMemory,
        *,
        owner: bool,
    ) -> None:
        self._layout = layout
        self._write_index = write_index
        self._data_shm = data_shm
        self._meta_shm = meta_shm
        self._owner = owner
        self._dtype = np.dtype(layout.frame_dtype)
        self._frames = np.ndarray(
            (layout.num_slots, *layout.frame_shape), dtype=self._dtype, buffer=self._data_shm.buf
        )
        self._meta = np.ndarray((layout.num_slots,), dtype=_META_DTYPE, buffer=self._meta_shm.buf)
        self._write_geometry: FrameGeometry | None = None
        self._write_geometry_values = (0,) * 13
        self._read_geometry_values: tuple[int, ...] | None = None
        self._read_geometry: FrameGeometry | None = None
        self._leases: set[FrameLease] = set()

    @classmethod
    def create(
        cls,
        frame_shape: tuple[int, ...],
        *,
        num_slots: int = 8,
        frame_dtype: np.dtype | type[np.generic] = np.uint8,
        context: mp.context.BaseContext | None = None,
    ) -> tuple[Self, Synchronized]:
        if num_slots < 1:
            raise ValueError("num_slots must be positive")
        dtype = np.dtype(frame_dtype)
        ctx = context if context is not None else mp
        frame_bytes = int(np.prod(frame_shape, dtype=np.int64)) * dtype.itemsize
        with ExitStack() as rollback:
            data_shm = SharedMemory(create=True, size=num_slots * frame_bytes)
            rollback.callback(data_shm.unlink)
            rollback.callback(data_shm.close)
            meta_shm = SharedMemory(create=True, size=num_slots * _META_DTYPE.itemsize)
            rollback.callback(meta_shm.unlink)
            rollback.callback(meta_shm.close)
            layout = RingBufferLayout(
                data_name=data_shm.name,
                meta_name=meta_shm.name,
                frame_shape=frame_shape,
                frame_dtype=dtype.str,
                num_slots=num_slots,
                slot_locks=tuple(ctx.Lock() for _ in range(num_slots)),
                dropped_inputs=ctx.Value(ctypes.c_ulonglong, 0),
            )
            write_index: Synchronized = ctx.Value(ctypes.c_ulonglong, 0)
            buffer = cls(layout, write_index, data_shm, meta_shm, owner=True)
            buffer._meta[:] = np.zeros((), dtype=_META_DTYPE)
            buffer._frames[:] = 0
            rollback.pop_all()
            return buffer, write_index

    @classmethod
    def attach(cls, layout: RingBufferLayout, write_index: Synchronized) -> Self:
        with ExitStack() as rollback:
            data_shm = SharedMemory(name=layout.data_name)
            rollback.callback(data_shm.close)
            meta_shm = SharedMemory(name=layout.meta_name)
            rollback.callback(meta_shm.close)
            buffer = cls(layout, write_index, data_shm, meta_shm, owner=False)
            rollback.pop_all()
            return buffer

    @property
    def layout(self) -> RingBufferLayout:
        return self._layout

    def is_empty(self) -> bool:
        return self._write_index.value == 0

    @property
    def dropped_input_count(self) -> int:
        """Producer inputs dropped by occupied slots; excludes consumer skips."""
        return int(self._layout.dropped_inputs.value)

    def write(
        self,
        frame: np.ndarray,
        timestamp_ns: int,
        *,
        geometry: FrameGeometry | None = None,
        source_timestamp_ns: int | None = None,
        source_clock_domain: str = "unknown",
    ) -> int | None:
        source_clock = SOURCE_CLOCK_DOMAINS.index(source_clock_domain)
        if source_timestamp_ns is not None and source_timestamp_ns < 0:
            raise ValueError("source timestamp must be nonnegative")
        if frame.shape != self._layout.frame_shape:
            raise ValueError(f"expected frame shape {self._layout.frame_shape}, got {frame.shape}")
        if frame.dtype != self._dtype:
            raise ValueError(f"expected frame dtype {self._dtype}, got {frame.dtype}")
        if geometry is not None and geometry.output_size != (
            self._layout.frame_shape[1],
            self._layout.frame_shape[0],
        ):
            raise ValueError("geometry.output_size must match ring frame dimensions")
        if geometry is not self._write_geometry:
            self._write_geometry = geometry
            self._write_geometry_values = (
                (
                    *geometry.source_size,
                    *geometry.output_size,
                    geometry.rotation_quarter_turns | (4 if geometry.reflected else 0),
                    *geometry.crop_rect,
                    *geometry.scaled_size,
                    *geometry.padding,
                )
                if geometry is not None
                else (0,) * 13
            )

        next_frame_id = int(self._write_index.value) + 1
        slot_index = (next_frame_id - 1) % self._layout.num_slots
        slot_lock = self._layout.slot_locks[slot_index]
        if not slot_lock.acquire(False):
            self._layout.dropped_inputs.value += 1
            return None
        try:
            if self._meta[slot_index]["readers"]:
                self._layout.dropped_inputs.value += 1
                return None
            current_generation = int(self._meta[slot_index]["generation"])
            write_generation = (
                current_generation + 1 if current_generation % 2 == 0 else current_generation + 2
            )
            self._meta[slot_index]["generation"] = write_generation
            np.copyto(self._frames[slot_index], frame, casting="no")
            self._meta[slot_index]["timestamp_ns"] = int(timestamp_ns)
            self._meta[slot_index]["source_timestamp_ns"] = (
                int(source_timestamp_ns) if source_timestamp_ns is not None else -1
            )
            self._meta[slot_index]["source_clock_domain"] = source_clock
            self._meta[slot_index]["frame_id"] = next_frame_id
            self._meta[slot_index]["geometry"] = self._write_geometry_values
            # Commit only after both pixels and their coordinate metadata are ready.
            self._meta[slot_index]["generation"] = write_generation + 1
            self._write_index.value = next_frame_id
            return next_frame_id
        finally:
            slot_lock.release()

    def read_latest(
        self, *, after_frame_id: int | None = None, copy: bool = True
    ) -> FrameRecord | None:
        latest_frame_id = int(self._write_index.value)
        if latest_frame_id == 0:
            return None
        if after_frame_id is not None and latest_frame_id <= after_frame_id:
            return None

        return self.read_frame(latest_frame_id, copy=copy)

    def read_frame(self, frame_id: int, *, copy: bool = True) -> FrameRecord | None:
        if not copy:
            raise ValueError("borrowed frames require acquire_frame/acquire_latest and release")
        lease = self.acquire_frame(frame_id)
        if lease is None:
            return None
        with lease as record:
            return FrameRecord(
                frame=record.frame.copy(),
                timestamp_ns=record.timestamp_ns,
                frame_id=record.frame_id,
                geometry=record.geometry,
                source_timestamp_ns=record.source_timestamp_ns,
                source_clock_domain=record.source_clock_domain,
            )

    def acquire_latest(self, *, after_frame_id: int | None = None) -> FrameLease | None:
        latest_frame_id = int(self._write_index.value)
        if after_frame_id is not None and latest_frame_id <= after_frame_id:
            return None
        return self.acquire_frame(latest_frame_id)

    def acquire_frame(self, frame_id: int) -> FrameLease | None:
        latest_frame_id = int(self._write_index.value)
        if frame_id <= 0 or frame_id > latest_frame_id:
            return None
        if latest_frame_id - frame_id >= self._layout.num_slots:
            return None

        slot_index = (frame_id - 1) % self._layout.num_slots
        slot_lock = self._layout.slot_locks[slot_index]
        if not slot_lock.acquire(False):
            return None
        try:
            generation_before = int(self._meta[slot_index]["generation"])
            if generation_before % 2 == 1:
                return None

            timestamp_ns = int(self._meta[slot_index]["timestamp_ns"])
            source_timestamp = int(self._meta[slot_index]["source_timestamp_ns"])
            source_clock = int(self._meta[slot_index]["source_clock_domain"])
            meta_frame_id = int(self._meta[slot_index]["frame_id"])
            geometry_values = tuple(int(value) for value in self._meta[slot_index]["geometry"])
            frame = self._frames[slot_index].view()
            frame.flags.writeable = False
            generation_after = int(self._meta[slot_index]["generation"])

            if (
                generation_before == generation_after
                and generation_after % 2 == 0
                and meta_frame_id == frame_id
            ):
                if geometry_values != self._read_geometry_values:
                    transform = geometry_values[4]
                    if transform < 0 or transform & ~7:
                        raise ValueError("invalid frame geometry transform bits")
                    geometry = (
                        FrameGeometry(
                            source_size=geometry_values[:2],
                            output_size=geometry_values[2:4],
                            rotation_quarter_turns=transform & 3,
                            crop_rect=geometry_values[5:9],
                            scaled_size=geometry_values[9:11],
                            padding=geometry_values[11:13],
                            reflected=bool(transform & 4),
                        )
                        if geometry_values[0]
                        else None
                    )
                    self._read_geometry = geometry
                    self._read_geometry_values = geometry_values
                record = FrameRecord(
                    frame=frame,
                    timestamp_ns=timestamp_ns,
                    frame_id=meta_frame_id,
                    geometry=self._read_geometry,
                    source_timestamp_ns=source_timestamp if source_timestamp >= 0 else None,
                    source_clock_domain=SOURCE_CLOCK_DOMAINS[source_clock],
                )
                self._meta[slot_index]["readers"] += 1
                lease = FrameLease(self, slot_index, record)
                self._leases.add(lease)
                return lease
        finally:
            slot_lock.release()
        return None

    def close(self, *, unlink: bool = False) -> None:
        for lease in tuple(self._leases):
            lease.release()
        self._data_shm.close()
        self._meta_shm.close()
        if unlink and self._owner:
            self._data_shm.unlink()
            self._meta_shm.unlink()

    def cleanup(self) -> None:
        self.close(unlink=True)
