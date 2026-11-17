from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Literal, Protocol

from src.config import CommConfig
from src.output.serial_comm import SerialComm
from src.output.udp_comm import UDPComm

LOGGER = logging.getLogger("auto_comm")

CommSenderChannel = Literal["serial", "udp"]


class CommSender(Protocol):
    @property
    def is_connected(self) -> bool: ...

    @property
    def packets_sent(self) -> int: ...

    @property
    def packets_failed(self) -> int: ...

    def send(self, packet: bytes) -> None: ...

    def reconnect(self) -> bool: ...

    def health_check(self) -> dict[str, object]: ...

    def close(self) -> None: ...


class AutoCommTransport:
    _SERIAL_FAILURE_THRESHOLD = 20
    _SERIAL_PROBE_INTERVAL_S = 0.5
    _SERIAL_STABILITY_WINDOW_S = 1.0
    _RESTORE_INTERVAL_S = 0.5

    def __init__(
        self,
        comm_config: CommConfig,
        *,
        serial_factory: Callable[[str, int], CommSender] = SerialComm,
        udp_factory: Callable[[str, int, int], CommSender] = UDPComm,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._comm_config = comm_config
        self._serial_factory = serial_factory
        self._udp_factory = udp_factory
        self._clock = clock
        self._lock = threading.Lock()
        self._maintenance_lock = threading.Lock()
        self._generation = 0
        self._closed = False
        self._fallback_requested = False
        self._active_sender: CommSender | None = None
        self._active_channel: CommSenderChannel | None = None
        self._packets_sent = 0
        self._packets_failed = 0
        self._consecutive_serial_failures = 0
        self._serial_unproven = False
        self._serial_failback_delay_s = 0.0
        self._serial_failback_not_before = float("-inf")
        self._serial_candidate_since: float | None = None
        self._last_serial_probe_attempt = float("-inf")
        self._last_restore_attempt = float("-inf")
        self._last_fallback_attempt = float("-inf")
        self._restore_transport(force=True)

    @property
    def is_connected(self) -> bool:
        sender = self._active_sender
        return sender is not None and sender.is_connected

    @property
    def can_send(self) -> bool:
        sender = self._active_sender
        return sender is not None and bool(getattr(sender, "can_send", sender.is_connected))

    @property
    def packets_sent(self) -> int:
        return self._packets_sent

    @property
    def packets_failed(self) -> int:
        return self._packets_failed

    @property
    def active_channel(self) -> CommSenderChannel | None:
        return self._active_channel

    def send(self, packet: bytes) -> None:
        # Only nonblocking emission here. Opening/probing/closing transports
        # belongs to maintenance and must never delay a control packet.
        with self._lock:
            if self._closed or self._active_sender is None:
                return
            active_sender = self._active_sender
            prev_sent = active_sender.packets_sent
            prev_failed = active_sender.packets_failed
            active_sender.send(packet)
            sent_delta = max(0, active_sender.packets_sent - prev_sent)
            failed_delta = max(0, active_sender.packets_failed - prev_failed)
            self._packets_sent += sent_delta
            self._packets_failed += failed_delta
            if self._active_channel == "serial":
                if failed_delta > 0:
                    self._consecutive_serial_failures += failed_delta
                    # Failed-link recovery stays on probation until a write succeeds.
                    threshold = 1 if self._serial_unproven else self._SERIAL_FAILURE_THRESHOLD
                    if self._consecutive_serial_failures >= threshold:
                        self._fallback_requested = True
                        self._serial_unproven = True
                elif sent_delta > 0:
                    self._consecutive_serial_failures = 0
                    self._fallback_requested = False
                    self._serial_unproven = False
                    self._serial_failback_delay_s = 0.0
                    self._serial_failback_not_before = float("-inf")

    def reconnect(self) -> bool:
        with self._maintenance_lock:
            if self._closed:
                return False
            if self._fallback_requested:
                now = self._clock()
                if now - self._last_fallback_attempt >= self._RESTORE_INTERVAL_S:
                    self._last_fallback_attempt = now
                    if self._switch_to_udp():
                        return self.is_connected
            if self._active_channel == "serial" and self.is_connected:
                return True
            elif self._active_channel == "udp":
                self._maybe_promote_serial()
            else:
                self._restore_transport(allow_udp=not self._fallback_requested)
            return self.is_connected

    def health_check(self) -> dict[str, object]:
        sender = self._active_sender
        return {
            "connected": sender is not None and sender.is_connected,
            "active_channel": self._active_channel,
            "packets_sent": self._packets_sent,
            "packets_failed": self._packets_failed,
            "sender": sender.health_check() if sender is not None else None,
        }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._generation += 1
            sender = self._active_sender
            self._active_sender = None
            self._active_channel = None
            self._serial_candidate_since = None
        if sender is not None:
            sender.close()

    def _restore_transport(self, *, force: bool = False, allow_udp: bool = True) -> bool:
        if self._closed:
            return False
        now = self._clock()
        if not force and now - self._last_restore_attempt < self._RESTORE_INTERVAL_S:
            return self.is_connected
        self._last_restore_attempt = now

        if self._try_activate_serial():
            return True
        if allow_udp and self._try_activate_udp():
            return True
        return False

    def _maybe_promote_serial(self) -> None:
        generation = self._generation
        now = self._clock()
        if now < self._serial_failback_not_before:
            return
        if now - self._last_serial_probe_attempt < self._SERIAL_PROBE_INTERVAL_S:
            return
        self._last_serial_probe_attempt = now

        probe_sender = self._create_serial_sender()
        if probe_sender is None or not probe_sender.is_connected:
            if probe_sender is not None:
                probe_sender.close()
            self._serial_candidate_since = None
            return

        try:
            if self._closed or generation != self._generation:
                return
            if self._serial_candidate_since is None:
                self._serial_candidate_since = now
                LOGGER.info(
                    "Auto transport: serial detected on %s, waiting %.1fs before failback",
                    self._comm_config.serial_port,
                    self._SERIAL_STABILITY_WINDOW_S,
                )
                return
            if now - self._serial_candidate_since < self._SERIAL_STABILITY_WINDOW_S:
                return

            LOGGER.info(
                "Auto transport: promoting back to serial on %s",
                self._comm_config.serial_port,
            )
            self._set_active_sender("serial", probe_sender, generation)
            probe_sender = None
        finally:
            if probe_sender is not None:
                probe_sender.close()

    def _switch_to_udp(self) -> bool:
        generation = self._generation
        udp_sender = self._create_udp_sender()
        if udp_sender is None:
            LOGGER.warning(
                "Auto transport: UDP fallback unavailable after %d serial send failures",
                self._consecutive_serial_failures,
            )
            return False
        LOGGER.warning(
            "Auto transport: switching to UDP %s:%s after %d serial send failures",
            self._comm_config.udp_host,
            self._comm_config.udp_port,
            self._consecutive_serial_failures,
        )
        return self._set_active_sender("udp", udp_sender, generation)

    def _try_activate_serial(self) -> bool:
        generation = self._generation
        serial_sender = self._create_serial_sender()
        if serial_sender is None or not serial_sender.is_connected:
            if serial_sender is not None:
                serial_sender.close()
            return False
        LOGGER.info("Auto transport: using serial on %s", self._comm_config.serial_port)
        return self._set_active_sender("serial", serial_sender, generation)

    def _try_activate_udp(self) -> bool:
        generation = self._generation
        udp_sender = self._create_udp_sender()
        if udp_sender is None:
            return False
        LOGGER.info(
            "Auto transport: using UDP output on %s:%s",
            self._comm_config.udp_host,
            self._comm_config.udp_port,
        )
        return self._set_active_sender("udp", udp_sender, generation)

    def _set_active_sender(
        self, channel: CommSenderChannel, sender: CommSender, generation: int
    ) -> bool:
        with self._lock:
            accepted = not self._closed and generation == self._generation
            if accepted:
                retired = self._active_sender
                if channel != self._active_channel:
                    if channel == "udp" and self._active_channel == "serial":
                        # An exclusive port can force UDP after its first failed
                        # write, before the normal failure threshold is reached.
                        self._serial_unproven |= self._consecutive_serial_failures > 0
                        if self._serial_unproven:
                            self._serial_failback_delay_s = min(
                                30.0, max(1.0, 2.0 * self._serial_failback_delay_s)
                            )
                            self._serial_failback_not_before = (
                                self._clock() + self._serial_failback_delay_s
                            )
                    self._consecutive_serial_failures = 0
                    self._fallback_requested = False
                self._active_sender = sender
                self._active_channel = channel
                self._generation += 1
                # Serial reopen preserves its write-failure history and probation.
                self._serial_candidate_since = None
            else:
                retired = sender
        # The swap waited for any active write. Slow close/join stays outside
        # the emission lock, and late candidates cannot resurrect a closed link.
        if retired is not None and (not accepted or retired is not sender):
            retired.close()
        return accepted

    def _create_serial_sender(self) -> CommSender | None:
        try:
            return self._serial_factory(self._comm_config.serial_port, self._comm_config.baud_rate)
        except Exception as exc:
            LOGGER.info(
                "Auto transport: serial unavailable on %s (%s)",
                self._comm_config.serial_port,
                exc,
            )
            return None

    def _create_udp_sender(self) -> CommSender | None:
        try:
            return self._udp_factory(
                self._comm_config.udp_host,
                self._comm_config.udp_port,
                self._comm_config.udp_redundancy,
            )
        except Exception as exc:
            LOGGER.warning(
                "Auto transport: UDP unavailable on %s:%s (%s)",
                self._comm_config.udp_host,
                self._comm_config.udp_port,
                exc,
            )
            return None
