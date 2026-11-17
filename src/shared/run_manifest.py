"""Bounded local metadata recording; callers never perform per-event disk I/O."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import threading
import time
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from queue import Empty, Full, Queue

from src.shared.ring_buffer import SOURCE_CLOCK_DOMAINS


def config_digest(config) -> str:
    """Hash effective configuration without persisting URLs or device identifiers."""
    payload = asdict(config) if is_dataclass(config) else config
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


class RunRecorder:
    """One writer thread, a bounded queue and a finite on-disk event budget.

    An interrupted process leaves status ``running``; only ``finish`` records a
    terminal state. Unknown physical watchdog observations remain unavailable.
    Event values are numeric metadata only, never free-form source/config text.
    """

    KINDS = frozenset(
        {
            "frame",
            "lock",
            "unlock",
            "relock",
            "reconnect",
            "clipping",
            "safe_stop",
            "watchdog",
            "process_failure",
            "started",
            "stopped",
            "transport_snapshot",
        }
    )

    def __init__(
        self, parent_dir: Path, *, config_hash: str, queue_size: int = 256, max_events: int = 20_000
    ) -> None:
        if queue_size < 1 or max_events < 1:
            raise ValueError("recording limits must be positive")
        if str(parent_dir).startswith(("//", "\\\\")):
            raise ValueError("run metadata requires a local directory")
        self.run_dir = Path(parent_dir) / "runs" / uuid.uuid4().hex
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self._queue: Queue = Queue(maxsize=queue_size)
        self._max_events = max_events
        self._written = 0
        self._dropped = 0
        self._closed = threading.Event()
        self._state_lock = threading.Lock()
        self._write_error: OSError | None = None
        self._terminal_event: dict | None = None
        self._manifest = {
            "schema_version": 1,
            "run_id": self.run_dir.name,
            "status": "running",
            "config_hash": config_hash,
            "environment": {"python": platform.python_version(), "system": platform.system()},
            "started_host_ns": time.perf_counter_ns(),
            "ended_host_ns": None,
            "clocks": {
                "event_timestamp": "host_perf_counter_ns",
                "frame_timestamp": "host_perf_counter_ns_read_complete",
                "source_timestamp": "separate_unvalidated_source_clock",
                "capture_age_ms": "host_read_complete_to_inference_start",
                "total_latency_ms": "host_read_complete_to_tracking_result",
                "sensor_to_actuator": "unavailable",
            },
            "limits": {
                "queue_size": queue_size,
                "max_events": max_events,
                "reserved_terminal_events": 1,
            },
            "events_written": 0,
            "events_dropped": 0,
            "watchdog_observations": None,
            "source_clock_domains": list(SOURCE_CLOCK_DOMAINS),
            "clipping_scope": "observed packet_encoder_clamps_only; not physical saturation",
            "safe_stop_scope": "local_send_attempts; no device delivery or acknowledgement observed",
            "reconnect_scope": "observed disconnected_to_connected transport status transitions",
        }
        self._write_manifest()
        self._thread = threading.Thread(target=self._write_events, name="run-metadata", daemon=True)
        self._thread.start()

    def emit(self, kind: str, **values: int | float | bool | None) -> bool:
        if kind not in self.KINDS:
            raise ValueError("unknown run event kind")
        if any(
            not isinstance(v, (int, float, bool, type(None)))
            or (isinstance(v, float) and not math.isfinite(v))
            for v in values.values()
        ):
            raise ValueError("run events accept finite numeric metadata only")
        event = {"kind": kind, "host_timestamp_ns": time.perf_counter_ns(), **values}
        with self._state_lock:
            if self._closed.is_set():
                return False
            if kind == "transport_snapshot":
                # One reserved latest snapshot survives queue/event saturation.
                self._terminal_event = event
                return True
            try:
                self._queue.put_nowait(event)
                return True
            except Full:
                self._dropped += 1
                return False

    def finish(self, status: str, *, reason: str | None = None) -> None:
        if status not in {"succeeded", "failed", "cancelled"}:
            raise ValueError("invalid terminal run status")
        if reason not in {
            None,
            "process_failure",
            "startup_failure",
            "user_stop",
            "cleanup_failure",
        }:
            raise ValueError("invalid run reason code")
        with self._state_lock:
            if self._closed.is_set():
                return
            self._closed.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            # Never claim successful persistence if a filesystem write is stuck.
            raise TimeoutError("run metadata writer did not stop")
        if self._write_error is not None:
            raise self._write_error
        self._manifest.update(
            status=status,
            reason=reason,
            ended_host_ns=time.perf_counter_ns(),
            events_written=self._written,
            events_dropped=self._dropped,
        )
        self._write_manifest()

    def _write_events(self) -> None:
        try:
            with (self.run_dir / "events.jsonl").open("w", encoding="utf-8") as handle:
                while not self._closed.is_set() or not self._queue.empty():
                    try:
                        event = self._queue.get(timeout=0.05)
                    except Empty:
                        continue
                    if self._written >= self._max_events - 1:
                        with self._state_lock:
                            self._dropped += 1
                        continue
                    handle.write(json.dumps(event, sort_keys=True) + "\n")
                    self._written += 1
                if self._terminal_event is not None:
                    handle.write(json.dumps(self._terminal_event, sort_keys=True) + "\n")
                    self._written += 1
        except OSError as exc:
            self._write_error = exc

    def _write_manifest(self) -> None:
        temporary = self.run_dir / "manifest.tmp"
        temporary.write_text(json.dumps(self._manifest, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.run_dir / "manifest.json")
