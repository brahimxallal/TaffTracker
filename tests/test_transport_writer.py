from __future__ import annotations

import multiprocessing as mp
import threading

import pytest

from src.output.manual_control import build_manual_packet
from src.shared.protocol import FLAG_LASER_ON, FLAG_RELAY_ON, decode_packet_v2, encode_packet_v2


class RecordingSender:
    is_connected = True

    def __init__(self) -> None:
        self.packets: list[bytes] = []
        self.threads: set[int] = set()
        self.changed = threading.Condition()
        self.closed = False

    def send(self, packet: bytes) -> None:
        with self.changed:
            assert not self.closed
            self.threads.add(threading.get_ident())
            self.packets.append(packet)
            self.changed.notify_all()

    def wait_packets(self, count: int) -> None:
        with self.changed:
            assert self.changed.wait_for(lambda: len(self.packets) >= count, timeout=2.0)

    def reconnect(self) -> bool:
        return self.is_connected

    def close(self) -> None:
        self.closed = True


def auto_packet(pan: int = 100) -> bytes:
    return encode_packet_v2(0, 1000, pan, -200, 50, -60, 255, 0xCE, 127, 0)


def make_writer(sender, **kwargs):
    from src.output.transport_writer import TransportWriter

    return TransportWriter(sender, maintain_transport=False, **kwargs)


@pytest.mark.unit
def test_writer_keeps_latest_only_and_owns_sequence_wrap_and_safe_stop() -> None:
    sender = RecordingSender()
    writer = make_writer(sender, initial_sequence=65535)
    for pan in range(1000):
        assert writer.submit(auto_packet(pan), manual=False)
    writer.start()
    sender.wait_packets(1)
    assert writer.stop()
    assert writer.stop()  # idempotent, no second safe command
    packets = [decode_packet_v2(packet) for packet in sender.packets]
    assert len(packets) == 2
    assert packets[0].pan == 999
    assert [packet.sequence for packet in packets] == [65535, 0]
    assert packets[1].pan == 999 and packets[1].tilt == -200
    assert packets[1].pan_vel == packets[1].tilt_vel == 0
    assert not (packets[1].state & (FLAG_LASER_ON | FLAG_RELAY_ON))
    assert packets[1].quality == packets[1].confidence == 0
    assert len(sender.threads) == 1
    assert sender.closed
    assert not writer.submit(auto_packet(), manual=False)


def test_writer_snapshot_records_safe_stop_attempt_without_delivery_claim():
    sender = RecordingSender()
    writer = make_writer(sender)
    writer.start()
    assert writer.stop()
    snapshot = writer.telemetry_snapshot()
    assert snapshot["safe_stop_attempts"] == 1
    assert snapshot["reconnects"] == 0
    assert snapshot["counters_final"] is True
    assert "delivered" not in snapshot


def test_reconnect_counter_observes_disconnected_to_connected_only():
    from src.output.transport_writer import TransportWriter

    class ReconnectingSender(RecordingSender):
        is_connected = False
        repeated_connection = threading.Event()

        def reconnect(self):
            if self.is_connected:
                self.repeated_connection.set()
            self.is_connected = True
            return True

    sender = ReconnectingSender()
    writer = TransportWriter(sender)
    writer.start()
    assert sender.repeated_connection.wait(2.0)
    assert writer.stop()
    assert writer.telemetry_snapshot()["reconnects"] == 1


def test_safe_stop_attempt_count_survives_send_failure():
    class FailedSender(RecordingSender):
        def send(self, packet):
            raise OSError("synthetic failure")

    writer = make_writer(FailedSender())
    writer.start()
    assert writer.stop()
    assert writer.telemetry_snapshot()["safe_stop_attempts"] == 1


@pytest.mark.unit
@pytest.mark.parametrize("rapid_round_trip", [False, True])
def test_writer_rejects_prepared_auto_after_mode_generation_change(
    monkeypatch, rapid_round_trip: bool
) -> None:
    from src.output import transport_writer

    mode = mp.Value("b", 0)
    epoch = mp.Value("Q", 0, lock=mode.get_lock())
    sender = RecordingSender()
    writer = make_writer(sender, manual_mode=mode, mode_generation=epoch)
    entered, release = threading.Event(), threading.Event()
    original = transport_writer.rewrite_packet_sequence

    def blocked_rewrite(packet, sequence):
        entered.set()
        assert release.wait(2.0)
        return original(packet, sequence)

    monkeypatch.setattr(transport_writer, "rewrite_packet_sequence", blocked_rewrite)
    writer.submit(auto_packet(), manual=False)
    writer.start()
    assert entered.wait(2.0)
    with mode.get_lock():
        mode.value = 1
        epoch.value += 1
        if rapid_round_trip:
            mode.value = 0
            epoch.value += 1
    release.set()
    # A fresh packet is the only motion command allowed after the switch.
    monkeypatch.setattr(transport_writer, "rewrite_packet_sequence", original)
    if rapid_round_trip:
        writer.submit(auto_packet(300), manual=False)
    else:
        writer.submit(build_manual_packet(3, 0, 0, 0, 1_000_000_000, False, False), manual=True)
    sender.wait_packets(1)
    assert writer.stop()
    decoded = [decode_packet_v2(packet) for packet in sender.packets]
    assert len(decoded) == 2
    assert decoded[0].pan == 300
    assert decoded[0].sequence == 0


@pytest.mark.unit
def test_stop_discards_prepared_auto_and_never_closes_during_send(monkeypatch) -> None:
    from src.output import transport_writer

    entered, release = threading.Event(), threading.Event()
    original = transport_writer.rewrite_packet_sequence

    def blocked_rewrite(packet, sequence):
        entered.set()
        assert release.wait(2.0)
        return original(packet, sequence)

    monkeypatch.setattr(transport_writer, "rewrite_packet_sequence", blocked_rewrite)
    sender = RecordingSender()
    writer = make_writer(sender)
    writer.submit(auto_packet(), manual=False)
    writer.start()
    assert entered.wait(2.0)
    assert not writer.stop(timeout=0.0)
    assert not sender.closed
    release.set()
    assert writer.stop()
    assert len(sender.packets) == 1  # safe command only
    assert sender.closed


@pytest.mark.unit
def test_writer_drops_disconnected_sample_instead_of_replaying_on_reconnect() -> None:
    checked = threading.Event()

    class DisconnectedSender(RecordingSender):
        connected = False

        @property
        def is_connected(self):
            checked.set()
            return self.connected

    sender = DisconnectedSender()
    writer = make_writer(sender)
    writer.submit(auto_packet(100), manual=False)
    writer.start()
    assert checked.wait(2)
    sender.connected = True
    writer.submit(auto_packet(200), manual=False)
    sender.wait_packets(1)
    assert writer.stop()
    assert [decode_packet_v2(p).pan for p in sender.packets] == [200, 200]


@pytest.mark.unit
def test_safe_stop_uses_fresh_sequence_after_partial_send_exception() -> None:
    class PartialSender(RecordingSender):
        def send(self, packet):
            super().send(packet)
            if len(self.packets) == 1:
                raise OSError("write result unknown")

    sender = PartialSender()
    writer = make_writer(sender)
    writer.submit(auto_packet(), manual=False)
    writer.start()
    sender.wait_packets(2)
    assert writer.stop()
    assert [decode_packet_v2(p).sequence for p in sender.packets] == [0, 1]
    assert decode_packet_v2(sender.packets[-1]).state == 0


@pytest.mark.unit
def test_udp_send_capability_does_not_depend_on_ping_reachability() -> None:
    sender = RecordingSender()
    sender.is_connected = False
    sender.can_send = True
    writer = make_writer(sender)
    writer.submit(auto_packet(), manual=False)
    writer.start()
    try:
        sender.wait_packets(1)
    finally:
        writer.stop()
    assert decode_packet_v2(sender.packets[0]).state != 0
