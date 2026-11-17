"""Single packet/sequence owner with a one-slot, latest-command mailbox."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import nullcontext

from src.output.manual_control import rewrite_packet_sequence
from src.shared.protocol import STATE_LOST, decode_packet_v2, encode_packet_v2

LOGGER = logging.getLogger("output")


class TransportWriter:
    def __init__(
        self,
        sender,
        *,
        manual_mode=None,
        mode_generation=None,
        shutdown_event=None,
        profiler=None,
        initial_sequence: int = 0,
        maintain_transport: bool = True,
    ) -> None:
        self._sender = sender
        self._manual_mode = manual_mode
        self._mode_generation = mode_generation
        self._shutdown_event = shutdown_event
        self._profiler = profiler
        self._sequence = initial_sequence & 0xFFFF
        self._condition = threading.Condition()
        self._pending: tuple[bytes, bool, int] | None = None
        self._stopping = threading.Event()
        self._last_packet: bytes | None = None
        self._telemetry_lock = threading.Lock()
        self._safe_stop_attempts = 0
        self._reconnects = 0
        self._thread = threading.Thread(target=self._run, name="TransportWriter", daemon=True)
        self._maintenance = (
            threading.Thread(target=self._maintain, name="TransportMaintenance", daemon=True)
            if maintain_transport
            else None
        )

    @property
    def next_sequence(self) -> int:
        return self._sequence

    def telemetry_snapshot(self) -> dict:
        """Local observations only; a send attempt does not establish delivery."""
        with self._telemetry_lock:
            return {
                "host_timestamp_ns": time.perf_counter_ns(),
                "safe_stop_attempts": self._safe_stop_attempts,
                "reconnects": self._reconnects,
                "counters_final": not self._thread.is_alive()
                and (self._maintenance is None or not self._maintenance.is_alive()),
            }

    def mode_snapshot(self) -> tuple[bool, int]:
        # Callers update mode + generation using this same shared lock. Never
        # hold it during encoding, serial writes, probes, or socket operations.
        lock = self._manual_mode.get_lock() if self._manual_mode is not None else nullcontext()
        with lock:
            manual = self._manual_mode is not None and bool(self._manual_mode.value)
            generation = (
                int(self._mode_generation.value) if self._mode_generation is not None else 0
            )
            return manual, generation

    def submit(self, packet: bytes, *, manual: bool, generation: int | None = None) -> bool:
        current_manual, current_generation = self.mode_snapshot()
        if current_manual != manual or (
            generation is not None and generation != current_generation
        ):
            return False
        with self._condition:
            if self._should_stop():
                return False
            self._pending = (packet, manual, current_generation)
            self._condition.notify()
        return True

    def start(self) -> None:
        self._thread.start()
        if self._maintenance is not None:
            self._maintenance.start()

    def stop(self, timeout: float = 1.0) -> bool:
        deadline = time.perf_counter() + timeout
        self._stopping.set()
        with self._condition:
            self._pending = None
            self._condition.notify_all()
        self._thread.join(timeout)
        if self._maintenance is not None:
            self._maintenance.join(max(0.0, deadline - time.perf_counter()))
        return not self._thread.is_alive()

    def _should_stop(self) -> bool:
        return self._stopping.is_set() or (
            self._shutdown_event is not None and self._shutdown_event.is_set()
        )

    def _run(self) -> None:
        try:
            while not self._should_stop():
                with self._condition:
                    if self._pending is None:
                        self._condition.wait(timeout=0.01)
                    pending, self._pending = self._pending, None
                if pending is None:
                    continue
                packet, manual, generation = pending
                packet = rewrite_packet_sequence(packet, self._sequence)
                # Final check after preparation. A write already entered in the
                # OS cannot be revoked; switches never wait for that write.
                if not getattr(self._sender, "can_send", self._sender.is_connected):
                    continue  # Drop: reconnect never replays old motion.
                if self._should_stop() or self.mode_snapshot() != (manual, generation):
                    continue
                started = time.perf_counter_ns()
                # A send may raise after a partial write. Never reuse that
                # sequence for the safe command or firmware may discard it.
                self._last_packet = packet
                self._sequence = (self._sequence + 1) & 0xFFFF
                self._sender.send(packet)
                if self._profiler is not None:
                    self._profiler.add_sample("packet_send", time.perf_counter_ns() - started)
        except Exception:
            LOGGER.exception("Transport writer failed")
            if self._shutdown_event is not None:
                self._shutdown_event.set()
        finally:
            self._stopping.set()
            with self._condition:
                self._pending = None
            self._send_safe_stop()
            self._sender.close()

    def _send_safe_stop(self) -> None:
        previous = decode_packet_v2(self._last_packet) if self._last_packet is not None else None
        packet = encode_packet_v2(
            self._sequence,
            time.perf_counter_ns() // 1_000_000,
            previous.pan if previous is not None else 0,
            previous.tilt if previous is not None else 0,
            0,
            0,
            0,
            STATE_LOST,
            0,
            0,
        )
        try:
            with self._telemetry_lock:
                self._safe_stop_attempts += 1
            self._sender.send(packet)  # One best-effort command; no reconnect/ACK/retry.
            self._sequence = (self._sequence + 1) & 0xFFFF
        except Exception:
            LOGGER.debug("Best-effort safe stop could not be sent", exc_info=True)

    def _maintain(self) -> None:
        while not self._should_stop():
            try:
                was_connected = bool(self._sender.is_connected)
                self._sender.reconnect()
                if not was_connected and bool(self._sender.is_connected):
                    with self._telemetry_lock:
                        self._reconnects += 1
            except Exception:
                LOGGER.debug("Transport maintenance failed", exc_info=True)
            self._stopping.wait(0.05)
