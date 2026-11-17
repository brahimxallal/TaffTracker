"""Host-only framing/lifecycle tests; no camera, ADB, or phone is contacted."""

from __future__ import annotations

import socket
import struct
import threading

import numpy as np
import pytest

from src.capture.droidcam import DroidCamDirectCaptureSource, DroidCamRuntimeConfig
from src.capture.encoded_protocol import EncodedAccessUnitHeader, pack_access_unit_packet
from src.capture.phone_mpeg import PhoneMpegCaptureSource, PhoneMpegRuntimeConfig
from src.capture.phone_protocol import FrameHeader, pack_frame_header
from src.capture.phone_yuv import PhoneCameraRuntimeConfig, PhoneYuvCaptureSource


class Decoder:
    def decode(self, *args, **kwargs):
        return [np.zeros((2, 2, 3), dtype=np.uint8)]

    def close(self):
        pass


@pytest.mark.parametrize("kind", ["yuv", "mpeg"])
@pytest.mark.parametrize("channel", ["frame", "control"])
def test_late_phone_accept_after_release_closes_unadopted_socket(kind, channel, monkeypatch):
    sender, receiver = socket.socketpair()
    source = make_source(kind, receiver)
    source._close_frame_socket()
    accepted, peer = socket.socketpair()
    entered, resume = threading.Event(), threading.Event()

    class Listener:
        def accept(self):
            entered.set()
            assert resume.wait(2)
            return accepted, ("127.0.0.1", 1)

        def shutdown(self, *args):
            pass

        def close(self):
            pass

    listener = Listener()
    setattr(source, f"_{channel}_listener", listener)
    monkeypatch.setattr(source, "_ensure_listening", lambda: None)
    monkeypatch.setattr(source, "_send_startup_controls", lambda: None)
    if channel == "frame":
        monkeypatch.setattr(source, "_accept_control_socket", lambda: None)
        target = source._ensure_frame_socket
    else:
        monkeypatch.setattr("select.select", lambda *args: ([listener], [], []))
        target = source._accept_control_socket
    errors = []

    def run():
        try:
            target()
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(2)
        source.release()
        resume.set()
        thread.join(2)
        assert not thread.is_alive() and not errors
        assert getattr(source, f"_{channel}_sock") is None
        assert accepted.fileno() == -1
    finally:
        resume.set()
        thread.join(2)
        source.release()
        sender.close()
        accepted.close()
        peer.close()


@pytest.mark.parametrize("kind", ["yuv", "mpeg"])
@pytest.mark.parametrize("channel", ["frame", "control"])
def test_late_listener_creation_after_release_closes_unadopted_socket(kind, channel, monkeypatch):
    if kind == "yuv":
        source = PhoneYuvCaptureSource(start_listening=False)
    else:
        source = PhoneMpegCaptureSource(decoder=Decoder(), start_listening=False)
    listener = socket.socket()
    if channel == "control":
        source._frame_listener = socket.socket()

    def open_listener(host, port):
        source.release()
        return listener

    monkeypatch.setattr(source, "_open_listener", open_listener)
    try:
        source._ensure_listening()
        assert source._frame_listener is source._control_listener is None
        assert listener.fileno() == -1
    finally:
        source.release()
        listener.close()


def test_released_yuv_source_cannot_start_background_reader():
    sender, receiver = socket.socketpair()
    source = PhoneYuvCaptureSource.from_socket(receiver)
    source._released = True
    try:
        source._start_background_reader()
        assert source._reader_thread is None
    finally:
        source._released = False
        source.release()
        sender.close()


@pytest.mark.parametrize("kind", ["yuv", "mpeg"])
def test_release_between_socket_timeout_and_receive_returns_closed_read(kind):
    if kind == "yuv":
        source = PhoneYuvCaptureSource(start_listening=False)
    else:
        source = PhoneMpegCaptureSource(decoder=Decoder(), start_listening=False)

    class ReleasingSocket:
        def settimeout(self, timeout):
            source.release()

        def recv(self, size):
            raise OSError("closed during release")

        def shutdown(self, how):
            pass

        def close(self):
            pass

    source._frame_sock = ReleasingSocket()
    try:
        assert source.read() == (False, None)
    finally:
        source.release()


def test_yuv_background_frame_header_pair_survives_older_frame_delivery(monkeypatch):
    sender, receiver = socket.socketpair()
    source = PhoneYuvCaptureSource(
        PhoneCameraRuntimeConfig(background_reader=True, read_timeout_s=0.005),
        start_listening=False,
    )
    source._frame_sock = receiver
    header1 = FrameHeader(1, 56, 1, 1000, 2, 2, 1, 0, 0, 0, 0.0, 6)
    header2 = FrameHeader(1, 56, 2, 2000, 2, 2, 1, 0, 0, 0, 0.0, 6)
    source._recv_buffer.extend(pack_frame_header(header1) + b"\x30" * 4 + b"\x80\x80")
    source._latest_frame = source._read_latest_frame()
    source._latest_header = header1
    source._recv_buffer.extend(pack_frame_header(header2) + b"\xd0" * 4 + b"\x80\x80")
    produced, resume, published, finish = (threading.Event() for _ in range(4))
    read_latest = source._read_latest_frame
    calls = 0

    def paused_read():
        nonlocal calls
        calls += 1
        if calls == 1:
            frame = read_latest()
            produced.set()
            assert resume.wait(2)
            return frame
        published.set()
        assert finish.wait(2)
        return None

    monkeypatch.setattr(source, "_read_latest_frame", paused_read)
    source._reader_thread = threading.Thread(target=source._background_reader_loop)
    source._reader_thread.start()
    try:
        assert produced.wait(2)
        assert source.read()[0]
        assert source.last_header.sequence == 1
        resume.set()
        assert published.wait(2)
        ok, frame = source.read()
        assert ok, "frame 2 must not inherit frame 1's sequence and be dropped as a duplicate"
        assert frame.mean() > 150
        assert source.last_header.sequence == 2
        assert source.frame_timing == (2000, "android_camera_sensor")
    finally:
        source._reader_stop.set()
        resume.set()
        finish.set()
        source.release()
        sender.close()


def make_source(kind, sock):
    if kind == "yuv":
        return PhoneYuvCaptureSource.from_socket(
            sock, PhoneCameraRuntimeConfig(read_timeout_s=0.005, max_payload_bytes=64)
        )
    if kind == "mpeg":
        return PhoneMpegCaptureSource.from_socket(
            sock,
            PhoneMpegRuntimeConfig(read_timeout_s=0.005, max_payload_bytes=64),
            decoder=Decoder(),
        )
    return DroidCamDirectCaptureSource.from_socket(
        sock, DroidCamRuntimeConfig(read_timeout_s=0.005, max_frame_bytes=64), decoder=Decoder()
    )


def make_packet(kind, *, oversize=False):
    payload = b"\x50" * 4 + b"\x80\x80"
    if kind == "yuv":
        header = FrameHeader(
            1,
            56,
            1,
            1234567890123,
            2,
            2,
            1,
            0,
            8000000,
            100,
            1.25,
            65 if oversize else len(payload),
        )
        return pack_frame_header(header) + (b"" if oversize else payload)
    if kind == "mpeg":
        header = EncodedAccessUnitHeader(
            1,
            56,
            1,
            1234567890123,
            2,
            2,
            2,
            1,
            8000000,
            100,
            1.25,
            65 if oversize else len(payload),
        )
        if oversize:
            from src.capture.encoded_protocol import pack_access_unit_header

            return struct.pack("<I", 56 + 65) + pack_access_unit_header(header)
        return pack_access_unit_packet(header, payload)
    return struct.pack(">QI", 1, 65 if oversize else len(payload)) + (b"" if oversize else payload)


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["yuv", "mpeg", "droidcam"])
@pytest.mark.parametrize("split", [1, 5, 13])
def test_partial_headers_survive_read_timeout(kind, split):
    sender, receiver = socket.socketpair()
    source = make_source(kind, receiver)
    try:
        packet = make_packet(kind)
        sender.sendall(packet[:split])
        assert source.read() == (False, None)
        sender.sendall(packet[split:])
        ok, frame = source.read()
        assert ok and frame is not None
        expected = {
            "yuv": (1234567890123, "android_camera_sensor"),
            "mpeg": (1234567890123, "android_media_presentation"),
            "droidcam": (None, "droidcam_pts"),
        }[kind]
        assert getattr(source, "frame_timing", None) == expected
        # Reader-side metadata may change after a return; the delivered pair must not.
        if kind != "droidcam":
            source._last_header = None
        assert source.frame_timing == expected
    finally:
        source.release()
        sender.close()


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["yuv", "mpeg", "droidcam"])
def test_partial_payload_eof_closes_connection_and_clears_buffer(kind):
    sender, receiver = socket.socketpair()
    source = make_source(kind, receiver)
    sender.sendall(make_packet(kind)[:-1])
    sender.close()
    try:
        assert source.read() == (False, None)
        assert receiver.fileno() == -1
        assert source._recv_buffer == bytearray()
    finally:
        source.release()


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["yuv", "mpeg", "droidcam"])
def test_oversized_payload_rejected_before_waiting_for_body(kind):
    sender, receiver = socket.socketpair()
    source = make_source(kind, receiver)
    try:
        sender.sendall(make_packet(kind, oversize=True))
        assert source.read() == (False, None)
        assert receiver.fileno() == -1
    finally:
        source.release()
        sender.close()


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["yuv", "mpeg"])
def test_phone_listener_accepts_new_stream_after_eof(kind):
    options = dict(frame_port=0, control_port=0, read_timeout_s=0.005)
    if kind == "yuv":
        source = PhoneYuvCaptureSource(PhoneCameraRuntimeConfig(**options))
    else:
        source = PhoneMpegCaptureSource(PhoneMpegRuntimeConfig(**options), decoder=Decoder())
    try:
        address = source._frame_listener.getsockname()
        with socket.create_connection(address, timeout=1) as peer:
            peer.sendall(make_packet(kind))
            assert source.read()[0]
        assert source.read() == (False, None)
        with socket.create_connection(address, timeout=1) as peer:
            peer.sendall(make_packet(kind))
            assert source.read()[0]
    finally:
        source.release()


@pytest.mark.unit
def test_release_during_droidcam_connect_does_not_install_late_socket():
    class LateSocket:
        closed = False

        def settimeout(self, timeout):
            pass

        def sendall(self, payload):
            pass

        def close(self):
            self.closed = True

    late = LateSocket()

    def connector(address, timeout):
        source.release()
        return late

    source = DroidCamDirectCaptureSource(decoder=Decoder(), connector=connector)
    source._connect()
    assert late.closed
    assert source._sock is None
