"""Receive-side timing for isolated local-file playback runs."""

from __future__ import annotations

import json
from pathlib import Path

from src.shared.profiler import StageProfiler

_WARMUP_NS = 1_000_000_000
_WINDOW_SIZE = 256


class PlaybackTiming:
    def __init__(self, run_dir: Path) -> None:
        self._run_dir = run_dir
        self._first_arrival_ns: int | None = None
        self._measured_start_ns: int | None = None
        self._last_arrival_ns: int | None = None
        self._first_frame_id: int | None = None
        self._last_frame_id: int | None = None
        self._warmup_messages = 0
        self._messages = 0
        self._seen_ids: set[int] = set()
        self._intervals = StageProfiler(window_size=_WINDOW_SIZE)

    def observe(self, frame_id: int, now_ns: int) -> None:
        """Count a delivered message using the output process's monotonic clock."""
        if self._first_arrival_ns is None:
            self._first_arrival_ns = now_ns
        if now_ns - self._first_arrival_ns < _WARMUP_NS:
            self._warmup_messages += 1
            return

        if self._last_arrival_ns is None:
            self._measured_start_ns = now_ns
            self._first_frame_id = frame_id
            (self._run_dir / "playback.ready").touch()
        else:
            self._intervals.add_sample("arrival", now_ns - self._last_arrival_ns)
        self._last_arrival_ns = now_ns
        self._last_frame_id = frame_id
        self._messages += 1
        self._seen_ids.add(frame_id)

    def write_summary(self) -> None:
        """Save the available observations even when playback ended during warm-up."""
        intervals = self._intervals.get_snapshot("arrival")
        unique_ids = len(self._seen_ids)
        skipped = 0
        if self._seen_ids:
            skipped = max(self._seen_ids) - min(self._seen_ids) + 1 - unique_ids
        elapsed_s = None
        if self._last_arrival_ns is not None and self._measured_start_ns is not None:
            elapsed_s = (self._last_arrival_ns - self._measured_start_ns) / 1e9
        summary = {
            "warmup_seconds": _WARMUP_NS / 1e9,
            "warmup_messages": self._warmup_messages,
            "message_count": self._messages,
            "first_frame_id": self._first_frame_id,
            "last_frame_id": self._last_frame_id,
            "unique_frame_ids": unique_ids,
            "duplicate_frame_ids": self._messages - unique_ids,
            "skipped_frame_ids": skipped,
            "measured_elapsed_s": elapsed_s,
            "arrival_interval_count": max(self._messages - 1, 0),
            "arrival_window_size": _WINDOW_SIZE,
            "arrival_window_samples": intervals.count if intervals else 0,
            # A nearest-rank percentile needs at least one sample in its upper tail.
            "arrival_p50_ms": intervals.p50_ms if intervals and intervals.count >= 2 else None,
            "arrival_p95_ms": intervals.p95_ms if intervals and intervals.count >= 20 else None,
            "arrival_p99_ms": intervals.p99_ms if intervals and intervals.count >= 100 else None,
        }
        destination = self._run_dir / "playback_timing.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
