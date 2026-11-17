from __future__ import annotations

import threading

import pytest

from src.config import CommConfig
from src.output.auto_comm import AutoCommTransport


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, delta_s: float) -> None:
        self.now += delta_s


class FakeSender:
    def __init__(
        self,
        *,
        connected: bool = True,
        send_failures: list[bool] | None = None,
        reconnect_results: list[bool] | None = None,
        label: str = "sender",
    ) -> None:
        self._connected = connected
        self._send_failures = list(send_failures or [])
        self._reconnect_results = list(reconnect_results or [])
        self.label = label
        self.closed = False
        self._packets_sent = 0
        self._packets_failed = 0

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def packets_sent(self) -> int:
        return self._packets_sent

    @property
    def packets_failed(self) -> int:
        return self._packets_failed

    def send(self, packet: bytes) -> None:
        del packet
        if not self._connected:
            self._packets_failed += 1
            return
        should_fail = self._send_failures.pop(0) if self._send_failures else False
        if should_fail:
            self._packets_failed += 1
            self._connected = False
            return
        self._packets_sent += 1

    def reconnect(self) -> bool:
        if self._connected:
            return True
        if self._reconnect_results:
            self._connected = self._reconnect_results.pop(0)
        return self._connected

    def health_check(self) -> dict[str, object]:
        return {
            "connected": self._connected,
            "label": self.label,
            "packets_sent": self._packets_sent,
            "packets_failed": self._packets_failed,
        }

    def close(self) -> None:
        self.closed = True
        self._connected = False


class SenderFactory:
    def __init__(self, senders: list[FakeSender | Exception]) -> None:
        self._senders = list(senders)
        self.calls: list[tuple[object, ...]] = []

    def __call__(self, *args: object) -> FakeSender:
        self.calls.append(args)
        next_sender = self._senders.pop(0)
        if isinstance(next_sender, Exception):
            raise next_sender
        return next_sender


def _make_config() -> CommConfig:
    return CommConfig(
        channel="auto",
        serial_port="COM99",
        udp_host="1.2.3.4",
        udp_port=9999,
        udp_redundancy=1,
    )


@pytest.mark.unit
def test_auto_comm_prefers_serial_at_startup() -> None:
    serial_sender = FakeSender(label="serial")
    serial_factory = SenderFactory([serial_sender])
    udp_factory = SenderFactory([])

    transport = AutoCommTransport(
        _make_config(),
        serial_factory=serial_factory,
        udp_factory=udp_factory,
        clock=FakeClock(),
    )

    assert transport.active_channel == "serial"
    assert transport.is_connected is True
    assert len(serial_factory.calls) == 1
    assert udp_factory.calls == []


@pytest.mark.unit
def test_auto_comm_falls_back_to_udp_at_startup() -> None:
    serial_sender = FakeSender(connected=False, label="serial")
    udp_sender = FakeSender(label="udp")
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=SenderFactory([serial_sender]),
        udp_factory=SenderFactory([udp_sender]),
        clock=FakeClock(),
    )

    assert transport.active_channel == "udp"
    assert serial_sender.closed is True


@pytest.mark.unit
def test_auto_comm_switches_to_udp_after_repeated_serial_failures() -> None:
    serial_sender = FakeSender(connected=True, send_failures=[True], label="serial")
    udp_sender = FakeSender(label="udp")
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=SenderFactory([serial_sender]),
        udp_factory=SenderFactory([udp_sender]),
        clock=FakeClock(),
    )

    for _ in range(transport._SERIAL_FAILURE_THRESHOLD):
        transport.send(b"packet")

    assert transport.active_channel == "serial"  # maintenance owns handover
    transport.reconnect()

    assert transport.active_channel == "udp"
    assert transport.packets_failed == transport._SERIAL_FAILURE_THRESHOLD
    assert serial_sender.closed is True


@pytest.mark.unit
@pytest.mark.parametrize("exclusive_serial", [False, True])
def test_writer_falls_back_after_serial_reopens_but_every_write_fails(exclusive_serial) -> None:
    from src.output.transport_writer import TransportWriter
    from src.shared.protocol import decode_packet_v2, encode_packet_v2

    completed = threading.Event()

    class ObservedTransport(AutoCommTransport):
        def send(self, packet: bytes) -> None:
            super().send(packet)
            completed.set()

    class RecordingSender(FakeSender):
        def __init__(self, *, fails: bool = False):
            super().__init__(send_failures=[fails])
            self.commands: list[int] = []

        def send(self, packet: bytes) -> None:
            self.commands.append(decode_packet_v2(packet).pan)
            super().send(packet)

    clock = FakeClock()
    serial_senders: list[RecordingSender] = []
    serial_recovers = False

    def open_serial(*_args):
        if exclusive_serial and serial_senders and not serial_senders[-1].closed:
            raise OSError("serial port already open")
        sender = RecordingSender(fails=not serial_recovers)
        serial_senders.append(sender)
        return sender

    udp_senders: list[RecordingSender] = []

    def open_udp(*_args):
        sender = RecordingSender()
        udp_senders.append(sender)
        return sender

    transport = ObservedTransport(
        _make_config(), serial_factory=open_serial, udp_factory=open_udp, clock=clock
    )
    writer = TransportWriter(transport, maintain_transport=False)
    writer.start()
    try:
        initial_failures = 1 if exclusive_serial else transport._SERIAL_FAILURE_THRESHOLD
        for pan in range(initial_failures):
            completed.clear()
            assert writer.submit(
                encode_packet_v2(0, 1000, pan, 0, 0, 0, 255, 0xCE, 127, 0), manual=False
            )
            assert completed.wait(2.0)
            clock.advance(0.6)
            transport.reconnect()

        assert transport.active_channel == "udp"
        assert transport.packets_failed == initial_failures
        assert len(serial_senders) == initial_failures
        assert [sender.commands for sender in serial_senders] == [
            [pan] for pan in range(initial_failures)
        ]
        assert udp_senders[-1].commands == []  # Failover never replays failed motion.
        completed.clear()
        writer.submit(encode_packet_v2(0, 1000, 999, 0, 0, 0, 255, 0xCE, 127, 0), manual=False)
        assert completed.wait(2.0)
        assert udp_senders[-1].commands == [999]
        assert transport.packets_sent == 1

        for cycle, cooldown in enumerate((1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0)):
            opens_before = len(serial_senders)
            clock.advance(cooldown - 0.1)
            transport.reconnect()
            assert transport.active_channel == "udp"
            assert len(serial_senders) == opens_before  # No probe IO during cooldown.
            clock.advance(0.1)
            transport.reconnect()  # First recovery probe.
            clock.advance(1.0)
            transport.reconnect()  # Existing stability window.
            assert transport.active_channel == "serial"

            completed.clear()
            failures_before = transport.packets_failed
            pan = 1000 + cycle
            writer.submit(encode_packet_v2(0, 1000, pan, 0, 0, 0, 255, 0xCE, 127, 0), manual=False)
            assert completed.wait(2.0)
            transport.reconnect()
            assert transport.active_channel == "udp"
            assert transport.packets_failed == failures_before + 1
            assert serial_senders[-1].commands == [pan]
            assert udp_senders[-1].commands == []

        serial_recovers = True
        clock.advance(30.0)
        transport.reconnect()
        clock.advance(1.0)
        transport.reconnect()
        assert transport.active_channel == "serial"
        completed.clear()
        writer.submit(encode_packet_v2(0, 1000, 2000, 0, 0, 0, 255, 0xCE, 127, 0), manual=False)
        assert completed.wait(2.0)
        assert not transport._serial_unproven
        assert transport._serial_failback_delay_s == 0.0

        # Successful recovery restores the normal failure allowance.
        serial_senders[-1]._send_failures.append(True)
        completed.clear()
        writer.submit(encode_packet_v2(0, 1000, 2001, 0, 0, 0, 255, 0xCE, 127, 0), manual=False)
        assert completed.wait(2.0)
        clock.advance(0.6)
        transport.reconnect()
        if exclusive_serial:
            assert transport.active_channel == "udp"
            assert transport._serial_unproven
            assert transport._serial_failback_delay_s == 1.0
        else:
            assert transport.active_channel == "serial"
            assert transport._consecutive_serial_failures == 1
    finally:
        assert writer.stop()


@pytest.mark.unit
def test_health_snapshot_survives_close_between_sender_reads() -> None:
    class CloseDuringSnapshot(AutoCommTransport):
        def __getattribute__(self, name):
            value = super().__getattribute__(name)
            if name == "_active_sender" and self.__dict__.get("arm_close", False):
                self.snapshot_reads += 1
                if self.snapshot_reads == 2:
                    self.arm_close = False
                    self.close()
            return value

    transport = CloseDuringSnapshot(
        _make_config(),
        serial_factory=SenderFactory([FakeSender()]),
        udp_factory=SenderFactory([]),
        clock=FakeClock(),
    )
    transport.snapshot_reads = 0
    transport.arm_close = True
    snapshot = transport.health_check()
    assert transport.snapshot_reads == 1
    assert isinstance(snapshot["sender"], dict)
    transport.arm_close = False
    transport.close()


@pytest.mark.unit
def test_sender_health_call_allows_concurrent_transport_close() -> None:
    closed = threading.Event()

    class ClosingSender(FakeSender):
        def health_check(self):
            def close_transport():
                transport.close()
                closed.set()

            closer = threading.Thread(target=close_transport)
            closer.start()
            assert closed.wait(1.0), "health callback held the emission lock"
            closer.join(1.0)
            return super().health_check()

    transport = AutoCommTransport(
        _make_config(),
        serial_factory=SenderFactory([ClosingSender()]),
        udp_factory=SenderFactory([]),
        clock=FakeClock(),
    )
    snapshot = transport.health_check()
    assert snapshot["sender"]["connected"] is False


@pytest.mark.unit
def test_serial_failure_streak_resets_only_after_successful_write() -> None:
    clock = FakeClock()
    first = FakeSender(send_failures=[True])
    recovered = FakeSender(send_failures=[False, True])
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=SenderFactory([first, recovered]),
        udp_factory=SenderFactory([]),
        clock=clock,
    )
    transport.send(b"first failure")
    clock.advance(0.6)
    transport.reconnect()
    assert transport._consecutive_serial_failures == 1
    transport.send(b"successful fresh command")
    assert transport._consecutive_serial_failures == 0
    transport.send(b"next failure")
    assert transport._consecutive_serial_failures == 1


@pytest.mark.unit
@pytest.mark.parametrize("serial_recovers", [False, True])
def test_unavailable_udp_preserves_serial_failures_and_backs_off_maintenance(serial_recovers):
    clock = FakeClock()
    recovered = FakeSender()
    udp = FakeSender()
    udp_factory = SenderFactory([OSError("udp down"), udp])
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=SenderFactory(
            [FakeSender(send_failures=[True]), FakeSender(send_failures=[True]), recovered]
        ),
        udp_factory=udp_factory,
        clock=clock,
    )
    transport._SERIAL_FAILURE_THRESHOLD = 2
    for _ in range(2):
        transport.send(b"fresh command")
        clock.advance(0.6)
        transport.reconnect()

    assert transport.active_channel == "serial"
    assert transport._consecutive_serial_failures == 2
    assert len(udp_factory.calls) == 1
    for _ in range(10):
        transport.reconnect()
    assert len(udp_factory.calls) == 1

    if serial_recovers:
        transport.send(b"successful fresh serial command")
    clock.advance(0.6)
    transport.reconnect()
    assert transport.active_channel == ("serial" if serial_recovers else "udp")
    assert len(udp_factory.calls) == (1 if serial_recovers else 2)


@pytest.mark.unit
def test_auto_comm_does_not_retry_udp_failover_every_packet_when_udp_is_down() -> None:
    serial_sender = FakeSender(connected=True, send_failures=[True], label="serial")
    udp_factory = SenderFactory([OSError("udp down")])
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=SenderFactory([serial_sender]),
        udp_factory=udp_factory,
        clock=FakeClock(),
    )

    for _ in range(transport._SERIAL_FAILURE_THRESHOLD + 1):
        transport.send(b"packet")

    transport.reconnect()

    assert transport.active_channel == "serial"
    assert transport.packets_failed == transport._SERIAL_FAILURE_THRESHOLD + 1
    assert len(udp_factory.calls) == 1


@pytest.mark.unit
def test_auto_comm_promotes_udp_back_to_serial_after_stability_window() -> None:
    clock = FakeClock()
    startup_serial = FakeSender(connected=False, label="serial-startup")
    missed_probe = FakeSender(connected=False, label="serial-missed-probe")
    first_good_probe = FakeSender(label="serial-probe-1")
    second_good_probe = FakeSender(label="serial-probe-2")
    promoted_serial = FakeSender(label="serial-promoted")
    udp_sender = FakeSender(label="udp")
    serial_factory = SenderFactory(
        [startup_serial, missed_probe, first_good_probe, second_good_probe, promoted_serial]
    )
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=serial_factory,
        udp_factory=SenderFactory([udp_sender]),
        clock=clock,
    )

    transport.reconnect()
    assert transport.active_channel == "udp"

    clock.advance(0.6)
    transport.reconnect()
    assert transport.active_channel == "udp"

    clock.advance(0.8)
    transport.reconnect()
    assert transport.active_channel == "udp"

    clock.advance(0.6)
    transport.reconnect()

    assert transport.active_channel == "serial"
    assert udp_sender.closed is True
    assert first_good_probe.closed is True
    assert second_good_probe.closed is True


@pytest.mark.unit
def test_auto_comm_recovers_when_no_transport_is_available_at_startup() -> None:
    clock = FakeClock()
    startup_serial = FakeSender(connected=False, label="serial-startup")
    retry_serial = FakeSender(connected=False, label="serial-retry")
    udp_sender = FakeSender(label="udp-recovered")
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=SenderFactory([startup_serial, retry_serial]),
        udp_factory=SenderFactory([OSError("udp down"), udp_sender]),
        clock=clock,
    )

    assert transport.active_channel is None
    assert transport.is_connected is False

    clock.advance(0.6)
    assert transport.reconnect() is True
    assert transport.active_channel == "udp"


@pytest.mark.unit
def test_serial_probe_does_not_block_packet_emission_or_reactivate_after_close() -> None:
    entered, release = threading.Event(), threading.Event()
    probe = FakeSender(label="late-probe")
    calls = 0

    def serial_factory(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            return FakeSender(connected=False)
        entered.set()
        assert release.wait(2.0)
        return probe

    udp = FakeSender(label="udp")
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=serial_factory,
        udp_factory=SenderFactory([udp]),
        clock=FakeClock(),
    )
    transport._serial_candidate_since = -2.0
    maintenance = threading.Thread(target=transport.reconnect)
    maintenance.start()
    assert entered.wait(2.0)
    emitted = threading.Event()
    writer = threading.Thread(target=lambda: (transport.send(b"packet"), emitted.set()))
    writer.start()
    try:
        assert emitted.wait(0.5), "serial probe held the emission lock"
        transport.close()
    finally:
        release.set()
        maintenance.join(2.0)
        writer.join(2.0)
    assert probe.closed
    assert transport.active_channel is None
    assert udp.packets_sent == 1


@pytest.mark.unit
def test_close_waits_for_inflight_write_before_closing_active_sender() -> None:
    entered, release = threading.Event(), threading.Event()

    class BlockingSender(FakeSender):
        def send(self, packet):
            entered.set()
            assert release.wait(2.0)
            assert not self.closed
            super().send(packet)

    sender = BlockingSender()
    transport = AutoCommTransport(
        _make_config(),
        serial_factory=SenderFactory([sender]),
        udp_factory=SenderFactory([]),
        clock=FakeClock(),
    )
    writer = threading.Thread(target=transport.send, args=(b"packet",))
    writer.start()
    assert entered.wait(2.0)
    closer = threading.Thread(target=transport.close)
    closer.start()
    try:
        assert not sender.closed
    finally:
        release.set()
        writer.join(2.0)
        closer.join(2.0)
    assert sender.closed
