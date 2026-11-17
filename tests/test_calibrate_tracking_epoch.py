from __future__ import annotations

from scripts import calibrate
from src.shared.protocol import FLAG_LASER_ON, FLAG_RELAY_ON, STATE_LOST, decode_packet_v2


def recording_transport(monkeypatch):
    now_ns = [5_000_000_000]
    monkeypatch.setattr(calibrate.time, "perf_counter_ns", lambda: now_ns[0])
    monkeypatch.setattr(calibrate.time, "perf_counter", lambda: now_ns[0] / 1e9)
    monkeypatch.setattr(
        calibrate.time,
        "sleep",
        lambda seconds: now_ns.__setitem__(0, now_ns[0] + round(seconds * 1e9)),
    )
    monkeypatch.setattr(
        calibrate.time, "time", lambda: (_ for _ in ()).throw(AssertionError("wall clock used"))
    )

    class RecordingTransport(calibrate.Transport):
        def __init__(self):
            super().__init__()
            self.packets = []
            self.send_times = []

        def write(self, data):
            self.packets.append(decode_packet_v2(data))
            self.send_times.append(now_ns[0])

    return RecordingTransport(), now_ns


def test_calibration_starts_one_quiet_monotonic_epoch_with_auxiliaries_off(monkeypatch):
    transport, clock = recording_transport(monkeypatch)
    started = clock[0]
    calibrate.send_angles(transport, 1, 2, 999, laser_on=True)
    assert transport.send_times[0] - started >= 2_100_000_000
    assert [packet.sequence for packet in transport.packets] == [0, 1, 2]
    assert [packet.timestamp_ms for packet in transport.packets] == [7100, 7116, 7116]
    for packet in transport.packets[:2]:
        assert packet.state == STATE_LOST
        assert not packet.state & (FLAG_LASER_ON | FLAG_RELAY_ON)
    assert transport.packets[-1].state & FLAG_LASER_ON
    assert transport.packets[-1].pan == 100


def test_hold_and_later_helpers_share_sequence_despite_legacy_reset_argument(monkeypatch):
    transport, _ = recording_transport(monkeypatch)
    calibrate.send_angles(transport, 3, 4, 0)
    calibrate.hold_position(transport, 0, 0, duration_ms=33, seq=0)
    calibrate.send_angles(transport, 5, 6, 0, laser_on=False)
    sequences = [packet.sequence for packet in transport.packets]
    assert sequences == list(range(len(sequences)))
    assert transport.next_sequence == len(sequences)


def test_tracking_sequence_wraps_once_in_transport_owner(monkeypatch):
    transport, _ = recording_transport(monkeypatch)
    calibrate.send_angles(transport, 0, 0, laser_on=False)
    transport._sequence = 65535
    assert calibrate.send_angles(transport, 0, 0, seq=0, laser_on=False) == 0
    assert calibrate.send_angles(transport, 0, 0, seq=0, laser_on=False) == 1
    assert [packet.sequence for packet in transport.packets[-2:]] == [65535, 0]
