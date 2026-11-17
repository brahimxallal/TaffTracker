from __future__ import annotations

import logging
import socket
import struct
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from src.capture import scrcpy
from src.capture.scrcpy import PyAvScrcpyDecoder, ScrcpyCaptureSource, ScrcpyRuntimeConfig


def _packet(pts: int, value: int = 1) -> bytes:
    return struct.pack(">QI", pts, 1) + bytes([value])


class _VideoFrame:
    def __init__(self, value, pts, time_base=Fraction(1, 1_000_000)):
        self.value = value
        self.pts = pts
        self.time_base = time_base
        self.conversions = 0

    def to_ndarray(self, *, format):
        assert format == "bgr24"
        self.conversions += 1
        return np.full((4, 6, 3), self.value, dtype=np.uint8)


class _Packet:
    def __init__(self, payload):
        self.payload = payload
        self.pts = None
        self.time_base = None


@pytest.fixture
def codec(monkeypatch):
    class Codec:
        def __init__(self):
            self.outputs = []
            self.packets = []
            self.closed = False

        def decode(self, packet):
            self.packets.append(packet)
            if self.outputs:
                result = self.outputs.pop(0)
                if isinstance(result, Exception):
                    raise result
                return result
            return [_VideoFrame(packet.payload[0], packet.pts)]

        def close(self):
            self.closed = True

    result = Codec()
    module = SimpleNamespace(Packet=_Packet, CodecContext=SimpleNamespace(create=lambda *_: result))
    original_import = scrcpy.importlib.import_module
    monkeypatch.setattr(
        scrcpy.importlib,
        "import_module",
        lambda name: module if name == "av" else original_import(name),
    )
    return result


@pytest.fixture
def stream(codec):
    left, right = socket.socketpair()
    source = ScrcpyCaptureSource.from_socket(
        left,
        ScrcpyRuntimeConfig(read_timeout_s=0.01, low_light_boost=False),
        decoder=PyAvScrcpyDecoder("h264"),
    )
    try:
        yield source, right
    finally:
        source.release()
        right.close()


@pytest.mark.parametrize("clock_step", [0.0, 0.001])
def test_continuously_readable_producer_cannot_starve_read(monkeypatch, codec, clock_step):
    now = 0.0

    class ProducerSocket:
        receives = 0

        def settimeout(self, _timeout):
            pass

        def recv(self, _size):
            nonlocal now
            self.receives += 1
            assert self.receives < 100, "read never yielded to the capture process"
            now += clock_step
            return _packet(self.receives, self.receives)

        def shutdown(self, _how):
            pass

        def close(self):
            pass

    producer = ProducerSocket()
    monkeypatch.setattr(scrcpy.select, "select", lambda *_: ([producer], [], []))
    monkeypatch.setattr(scrcpy.time, "monotonic", lambda: now)
    source = ScrcpyCaptureSource.from_socket(
        producer,
        ScrcpyRuntimeConfig(read_timeout_s=0.01, low_light_boost=False),
        decoder=PyAvScrcpyDecoder("h264"),
    )
    try:
        success, frame = source.read()

        assert success
        assert 1 < producer.receives < 100
        assert frame[0, 0, 0] == producer.receives
        if clock_step:
            assert now < 0.01, "catch-up exceeded its wall-time budget"
    finally:
        source.release()


def test_only_latest_decoded_output_is_converted_to_bgr(stream, codec):
    source, sender = stream
    outputs = [_VideoFrame(value, value * 100) for value in (1, 2, 3)]
    codec.outputs = [[outputs[0], outputs[1]], [outputs[2]]]
    sender.sendall(_packet(100) + _packet(300))

    success, frame = source.read()

    assert success
    assert frame[0, 0, 0] == 3
    assert [output.conversions for output in outputs] == [0, 0, 1]


def test_buffered_decoder_uses_output_pts_and_preserves_repeated_or_regressing_times(stream, codec):
    source, sender = stream
    codec.outputs = [[], [_VideoFrame(2, 100)]]
    sender.sendall(_packet(100) + _packet(200))

    success, frame = source.read()

    assert success
    assert frame[0, 0, 0] == 2
    assert source.frame_timing == (100_000, "android_media_presentation")
    assert all(packet.time_base == Fraction(1, 1_000_000) for packet in codec.packets)

    for packet_pts, output_pts in [(300, 100), (400, 90)]:
        codec.outputs = [[_VideoFrame(3, output_pts)]]
        sender.sendall(_packet(packet_pts))
        assert source.read()[0]
        assert source.frame_timing == (output_pts * 1_000, "android_media_presentation")


@pytest.mark.parametrize("pts,time_base", [(None, Fraction(1, 1_000_000)), (100, None)])
def test_missing_decoded_timing_is_unknown_instead_of_using_packet_pts(
    stream, codec, pts, time_base
):
    source, sender = stream
    codec.outputs = [[_VideoFrame(1, pts, time_base)]]
    sender.sendall(_packet(999))

    assert source.read()[0]
    assert source.frame_timing == (None, "unknown")


def test_decoder_time_base_is_rescaled_to_nanoseconds(stream, codec):
    source, sender = stream
    codec.outputs = [[_VideoFrame(1, 3, Fraction(1, 90_000))]]
    sender.sendall(_packet(999))

    assert source.read()[0]
    assert source.frame_timing == (33_333, "android_media_presentation")


def test_injected_numpy_decoder_keeps_its_contract_with_unknown_timing():
    class Decoder:
        def decode(self, *, pts, payload, is_config):
            return [np.full((4, 6, 3), 7, dtype=np.uint8)]

        def close(self):
            pass

    left, right = socket.socketpair()
    source = ScrcpyCaptureSource.from_socket(left, decoder=Decoder())
    try:
        right.sendall(_packet(123))
        success, frame = source.read()
        assert success
        assert frame[0, 0, 0] == 7
        assert source.frame_timing == (None, "unknown")
    finally:
        source.release()
        right.close()


def test_stream_stats_count_delivered_frames_instead_of_decoded_packets(
    stream, caplog, monkeypatch
):
    source, sender = stream
    monkeypatch.setattr(scrcpy, "_STATS_LOG_INTERVAL_FRAMES", 2)
    with caplog.at_level(logging.INFO, logger=scrcpy.__name__):
        sender.sendall(_packet(1) + _packet(2) + _packet(3))
        assert source.read()[0]
        assert not any("delivered_fps=" in message for message in caplog.messages)

        sender.sendall(_packet(4))
        assert source.read()[0]
        assert sum("delivered_fps=" in message for message in caplog.messages) == 1


@pytest.mark.parametrize("failure", ["empty", "oversized", "session", "decode", "reset", "eof"])
def test_failed_read_clears_frame_timing_and_releases_failed_stream(
    stream, codec, monkeypatch, failure
):
    source, sender = stream
    sender.sendall(_packet(100))
    assert source.read()[0]

    if failure == "empty":
        sender.sendall(struct.pack(">QI", 200, 0))
    elif failure == "oversized":
        sender.sendall(struct.pack(">QI", 200, source._config.max_packet_bytes + 1))
    elif failure == "session":
        sender.sendall(struct.pack(">III", 1 << 31, 1280, 720) + _packet(200))
    elif failure == "decode":
        codec.outputs = [ValueError("invalid encoded packet")]
        sender.sendall(_packet(200))
    elif failure == "eof":
        sender.shutdown(socket.SHUT_WR)
    else:

        def reset(*, timeout_s):
            raise ConnectionResetError("connection reset")

        monkeypatch.setattr(source, "_recv_into_buffer", reset)

    assert source.read() == (False, None)
    assert source.frame_timing == (None, "unknown")
    assert not source.isOpened()
    assert source._stream_failures == 1
    assert source._decoder is None
    assert codec.closed


def test_partial_packet_survives_read_timeout_without_stale_timing(stream):
    source, sender = stream
    sender.sendall(_packet(100))
    assert source.read()[0]

    packet = _packet(200, 9)
    sender.sendall(packet[:8])
    assert source.read() == (False, None)
    assert source.frame_timing == (None, "unknown")
    assert source.isOpened()

    sender.sendall(packet[8:])
    success, frame = source.read()
    assert success
    assert frame[0, 0, 0] == 9
    assert source.frame_timing == (200_000, "android_media_presentation")


@pytest.fixture
def rate_clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(scrcpy.time, "monotonic", lambda: now[0])
    return now


def _deliver_at_rate(stream, clock, index, delivery_fps, unique_fps=None):
    source, sender = stream
    clock[0] = index / delivery_fps
    if unique_fps is None:
        pts = int(index * 1_000_000 / delivery_fps)
    else:
        unique_index = int(index * unique_fps / delivery_fps)
        pts = int(unique_index * 1_000_000 / unique_fps)
    sender.sendall(_packet(pts))
    return source.read()


def test_camera_rejects_30_fps_after_warmup_and_sustained_observation(stream, rate_clock):
    for index in range(240):
        assert _deliver_at_rate(stream, rate_clock, index, 30)[0]

    with pytest.raises(RuntimeError, match=r"60 FPS minimum.*delivered_fps=30.0"):
        _deliver_at_rate(stream, rate_clock, 240, 30)

    source, _ = stream
    assert source._stream_failures == 0, "low FPS must stop capture rather than trigger reconnect"


@pytest.mark.parametrize("delivery_fps", [59.94, 60, 120])
def test_camera_accepts_sustained_60_or_120_fps_with_timing_tolerance(
    stream, rate_clock, delivery_fps
):
    # Exercise more than one sustained window after warm-up.
    for index in range(int(delivery_fps * 14)):
        assert _deliver_at_rate(stream, rate_clock, index, delivery_fps)[0]


def test_camera_does_not_count_duplicate_pts_as_unique_source_frames(stream, rate_clock):
    for index in range(960):
        assert _deliver_at_rate(stream, rate_clock, index, 120, unique_fps=30)[0]

    with pytest.raises(RuntimeError, match=r"delivered_fps=120.0.*unique_pts_fps=30.0"):
        _deliver_at_rate(stream, rate_clock, 960, 120, unique_fps=30)


def test_display_source_bypasses_camera_rate_requirement(stream, rate_clock):
    source, _ = stream
    source._config = replace(source._config, video_source="display")
    for index in range(300):
        assert _deliver_at_rate(stream, rate_clock, index, 30)[0]


def test_camera_stops_when_relative_backlog_grows_despite_80_fps_delivery(stream, rate_clock):
    source, sender = stream
    for index in range(300):
        rate_clock[0] = index / 80
        sender.sendall(_packet(index * 1_000_000 // 120))
        assert source.read()[0]

    with pytest.raises(RuntimeError, match=r"backlog.*250 ms"):
        for index in range(300, 303):
            rate_clock[0] = index / 80
            sender.sendall(_packet(index * 1_000_000 // 120))
            source.read()

    assert rate_clock[0] < 5
    assert source._stream_failures == 0


def test_camera_accepts_skipping_source_frames_when_source_progress_keeps_pace(stream, rate_clock):
    source, sender = stream
    for index in range(1120):
        rate_clock[0] = index / 80
        source_frame_index = index * 3 // 2
        sender.sendall(_packet(source_frame_index * 1_000_000 // 120))
        assert source.read()[0]


class _OneChunkSocket:
    def __init__(self, data):
        self.data = data

    def settimeout(self, _timeout):
        pass

    def recv(self, _size):
        if not self.data:
            raise TimeoutError
        data, self.data = self.data, b""
        return data

    def shutdown(self, _how):
        pass

    def close(self):
        pass


@pytest.mark.parametrize("first_is_config", [True, False], ids=["config-budget", "media-budget"])
def test_decode_budget_expiry_still_consumes_complete_buffered_media(
    monkeypatch, codec, first_is_config
):
    now = [0.0]
    first_packet = struct.pack(">QI", 1 << 62, 3) + b"sps" if first_is_config else _packet(100, 1)
    sock = _OneChunkSocket(first_packet + _packet(200, 2))
    monkeypatch.setattr(scrcpy.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(scrcpy.select, "select", lambda *_: ([sock] if sock.data else [], [], []))
    decoder = PyAvScrcpyDecoder("h264")
    original_decode = decoder.decode

    def decode(*, pts, payload, is_config):
        frames = original_decode(pts=pts, payload=payload, is_config=is_config)
        if is_config or pts == 100:
            now[0] += 0.006  # Expire the 4 ms decode budget on the first packet.
        return frames

    monkeypatch.setattr(decoder, "decode", decode)
    source = ScrcpyCaptureSource.from_socket(sock, decoder=decoder)
    try:
        success, frame = source.read()

        assert success, "complete media remained buffered while read waited for socket data"
        assert frame[0, 0, 0] == 2, "read skipped newer complete media already in its buffer"
        assert source.frame_timing == (200_000, "android_media_presentation")
        assert sock.data == b""
    finally:
        source.release()
