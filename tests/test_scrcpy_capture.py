from __future__ import annotations

import socket
import struct

import cv2
import numpy as np
import pytest

from src.capture.scrcpy import (
    _FLAG_KEYFRAME_MASK,
    AdbDevice,
    ScrcpyCaptureSource,
    ScrcpyRuntimeConfig,
    ScrcpyStreamError,
    apply_scrcpy_orientation,
    build_low_light_lut,
    build_scrcpy_server_args,
    parse_adb_devices,
    parse_adb_mdns_services,
    parse_scrcpy_frame_header,
    parse_scrcpy_size,
    parse_scrcpy_stream_header,
    resolve_scrcpy_tools,
    select_adb_device,
)
from src.config import ScrcpyConfig


class _FakeDecoder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, bytes, bool]] = []
        self.closed = False

    def decode(self, *, pts: int, payload: bytes, is_config: bool):
        self.calls.append((pts, payload, is_config))
        if is_config:
            return []
        value = payload[0] if payload else 0
        return [np.full((4, 6, 3), value, dtype=np.uint8)]

    def close(self) -> None:
        self.closed = True


@pytest.mark.unit
def test_parse_adb_devices_distinguishes_usb_and_tcpip() -> None:
    sample = (
        "List of devices attached\n"
        "R58M123456A            device product:a51 model:SM_A515F transport_id:2\n"
        "192.168.100.29:36273   device product:selene_global model:21061119AG transport_id:1\n"
        "192.168.100.99:5555    offline transport_id:3\n"
    )

    devices = parse_adb_devices(sample)

    assert devices == [
        AdbDevice("R58M123456A", "device", False, "product:a51 model:SM_A515F transport_id:2"),
        AdbDevice(
            "192.168.100.29:36273",
            "device",
            True,
            "product:selene_global model:21061119AG transport_id:1",
        ),
        AdbDevice("192.168.100.99:5555", "offline", True, "transport_id:3"),
    ]


@pytest.mark.unit
def test_select_adb_device_respects_connection_mode() -> None:
    devices = [
        AdbDevice("192.168.100.29:36273", "device", True),
        AdbDevice("USB1234", "device", False),
        AdbDevice("192.168.100.50:5555", "offline", True),
    ]

    assert select_adb_device(devices, connection_mode="auto") == "USB1234"
    assert select_adb_device(devices, connection_mode="tcpip") == "192.168.100.29:36273"
    assert select_adb_device(devices, connection_mode="usb") == "USB1234"
    assert select_adb_device(devices, adb_serial="192.168.100.29:36273") == "192.168.100.29:36273"


@pytest.mark.unit
def test_select_adb_device_raises_when_requested_mode_missing() -> None:
    tcpip_only = [AdbDevice("192.168.100.29:36273", "device", True)]

    with pytest.raises(ScrcpyStreamError, match="No USB ADB device"):
        select_adb_device(tcpip_only, connection_mode="usb")

    with pytest.raises(ScrcpyStreamError, match="No online ADB devices"):
        select_adb_device([], connection_mode="auto")


@pytest.mark.unit
def test_build_scrcpy_server_args_includes_camera_upgrades() -> None:
    cfg = ScrcpyRuntimeConfig.from_config(
        ScrcpyConfig(
            camera_id="0",
            camera_size="1280x720",
            camera_fps=120,
            camera_high_speed=True,
            max_fps=60.0,
            camera_torch=True,
            camera_zoom=1.5,
            video_codec="h265",
            video_bit_rate=10_000_000,
            video_codec_options="i-frame-interval=1",
            cleanup=False,
        )
    )

    args = build_scrcpy_server_args(cfg, scid="12345678", tunnel_forward=True)

    assert "scid=12345678" in args
    assert "video_source=camera" in args
    assert "camera_id=0" in args
    assert "camera_size=1280x720" in args
    assert "camera_fps=120" in args
    assert "camera_high_speed=true" in args
    assert "max_fps=60" in args
    assert "camera_torch=true" in args
    assert "camera_zoom=1.5" in args
    assert "video_codec=h265" in args
    assert "video_bit_rate=10000000" in args
    assert "video_codec_options=i-frame-interval=1" in args
    assert "cleanup=false" in args
    assert "tunnel_forward=true" in args
    assert all(not a.startswith("camera_facing=") for a in args)


@pytest.mark.unit
def test_build_scrcpy_server_args_uses_facing_when_camera_id_none() -> None:
    cfg = ScrcpyRuntimeConfig.from_config(
        ScrcpyConfig(
            camera_id=None,
            camera_facing="front",
            camera_high_speed=False,
            capture_orientation="flip0",
        )
    )

    args = build_scrcpy_server_args(cfg, scid="00000001", tunnel_forward=False)

    assert "camera_facing=front" in args
    assert all(not a.startswith("camera_id=") for a in args)
    assert "tunnel_forward=true" not in args
    assert "capture_orientation=flip0" in args


@pytest.mark.unit
def test_build_scrcpy_server_args_omits_orientation_when_high_speed_camera() -> None:
    cfg = ScrcpyRuntimeConfig.from_config(
        ScrcpyConfig(
            camera_high_speed=True,
            capture_orientation="flip0",
        )
    )

    args = build_scrcpy_server_args(cfg, scid="abcdef01", tunnel_forward=False)

    assert "camera_high_speed=true" in args
    assert all(not a.startswith("capture_orientation=") for a in args)


@pytest.mark.unit
def test_parse_scrcpy_stream_and_frame_headers() -> None:
    stream_hdr = struct.pack(">4sIII", b"h264", 0x80000000, 1280, 720)
    assert parse_scrcpy_stream_header(stream_hdr) == ("h264", 0x80000000, 1280, 720)

    hevc_hdr = struct.pack(">4sIII", b"h265", 0, 1920, 1080)
    assert parse_scrcpy_stream_header(hevc_hdr) == ("hevc", 0, 1920, 1080)

    cfg_hdr = struct.pack(">QI", 1 << 62, 31)
    assert parse_scrcpy_frame_header(cfg_hdr) == (0, True, False, 31)

    session_hdr = struct.pack(">III", 1 << 31, 1280, 720)
    with pytest.raises(ScrcpyStreamError, match="session changed"):
        parse_scrcpy_frame_header(session_hdr)

    key_hdr = struct.pack(">QI", _FLAG_KEYFRAME_MASK | 12345, 500)
    assert parse_scrcpy_frame_header(key_hdr) == (12345, False, True, 500)


@pytest.mark.unit
def test_parse_scrcpy_stream_header_rejects_bad_codec_or_size() -> None:
    with pytest.raises(ScrcpyStreamError, match="Unsupported scrcpy codec"):
        parse_scrcpy_stream_header(struct.pack(">4sIII", b"nope", 0, 1280, 720))

    with pytest.raises(ScrcpyStreamError, match="Invalid scrcpy stream dimensions"):
        parse_scrcpy_stream_header(struct.pack(">4sIII", b"h264", 0, 0, 720))


@pytest.mark.unit
def test_scrcpy_from_socket_handles_config_and_drains_to_latest_frame() -> None:
    left, right = socket.socketpair()
    decoder = _FakeDecoder()
    try:
        cfg_pkt = struct.pack(">QI", 1 << 62, 3) + b"sps"
        pkt_a = struct.pack(">QI", _FLAG_KEYFRAME_MASK | 100, 1) + b"\x11"
        pkt_b = struct.pack(">QI", 200, 1) + b"\x22"
        right.sendall(cfg_pkt + pkt_a + pkt_b)

        source = ScrcpyCaptureSource.from_socket(
            left,
            ScrcpyRuntimeConfig(read_timeout_s=0.01, max_fps=60.0, low_light_boost=False),
            decoder=decoder,
            stream_width=1280,
            stream_height=720,
        )

        assert source.isOpened() is True
        assert source.getBackendName() == "SCRCPY_SERVER"
        assert source.get(cv2.CAP_PROP_FRAME_WIDTH) == 1280.0
        assert source.get(cv2.CAP_PROP_FRAME_HEIGHT) == 720.0
        assert source.get(cv2.CAP_PROP_FPS) == 60.0
        assert source.get(cv2.CAP_PROP_BUFFERSIZE) == 1.0

        ok, frame = source.read()

        assert ok is True
        assert frame is not None
        assert frame.shape == (4, 6, 3)
        assert int(frame[0, 0, 0]) == 0x22
        assert decoder.calls == [
            (0, b"sps", True),
            (100, b"\x11", False),
            (200, b"\x22", False),
        ]
        assert source.get(cv2.CAP_PROP_FRAME_WIDTH) == 6.0
        assert source.get(cv2.CAP_PROP_FRAME_HEIGHT) == 4.0

        source.release()
        assert decoder.closed is True
        assert source.isOpened() is False
    finally:
        right.close()


@pytest.mark.unit
def test_resolve_scrcpy_tools_finds_explicit_files(tmp_path) -> None:
    adb = tmp_path / "adb.exe"
    srv = tmp_path / "scrcpy-server"
    adb.write_text("", encoding="utf-8")
    srv.write_text("", encoding="utf-8")

    cfg = ScrcpyRuntimeConfig(scrcpy_dir=str(tmp_path))
    resolved_adb, resolved_srv = resolve_scrcpy_tools(cfg)

    assert resolved_adb == str(adb)
    assert resolved_srv == srv


@pytest.mark.unit
def test_parse_scrcpy_size() -> None:
    assert parse_scrcpy_size("1280x720") == (1280, 720)
    assert parse_scrcpy_size(None) == (0, 0)
    assert parse_scrcpy_size("invalid") == (0, 0)


@pytest.mark.unit
def test_apply_scrcpy_orientation_all_variants() -> None:
    src = np.array(
        [
            [[1, 0, 0], [2, 0, 0]],
            [[3, 0, 0], [4, 0, 0]],
        ],
        dtype=np.uint8,
    )

    assert np.array_equal(apply_scrcpy_orientation(src, None), src)
    assert np.array_equal(apply_scrcpy_orientation(src, "0"), src)
    assert apply_scrcpy_orientation(src, "flip0")[:, :, 0].tolist() == [[2, 1], [4, 3]]
    assert apply_scrcpy_orientation(src, "180")[:, :, 0].tolist() == [[4, 3], [2, 1]]
    assert apply_scrcpy_orientation(src, "flip180")[:, :, 0].tolist() == [[3, 4], [1, 2]]
    assert apply_scrcpy_orientation(src, "90")[:, :, 0].tolist() == [[2, 4], [1, 3]]
    assert apply_scrcpy_orientation(src, "270")[:, :, 0].tolist() == [[3, 1], [4, 2]]
    assert apply_scrcpy_orientation(src, "flip90")[:, :, 0].tolist() == [[1, 3], [2, 4]]
    assert apply_scrcpy_orientation(src, "flip270")[:, :, 0].tolist() == [[4, 2], [3, 1]]

    with pytest.raises(ScrcpyStreamError, match="Unsupported scrcpy capture_orientation"):
        apply_scrcpy_orientation(src, "diagonal")


@pytest.mark.unit
def test_build_low_light_lut_brightens_dark_values_without_overflow() -> None:
    lut = build_low_light_lut(gain=18.0, gamma=0.65)
    assert lut.shape == (256,)
    assert lut.dtype == np.uint8
    assert int(lut[0]) == 0
    assert 100 <= int(lut[6]) <= 165
    assert int(lut[255]) == 255


@pytest.mark.unit
def test_scrcpy_low_light_boost_brightens_dark_and_skips_bright_frames() -> None:
    left, right = socket.socketpair()
    decoder = _FakeDecoder()
    try:
        right.sendall(struct.pack(">QI", _FLAG_KEYFRAME_MASK | 10, 1) + b"\x06")
        source = ScrcpyCaptureSource.from_socket(
            left,
            ScrcpyRuntimeConfig(
                read_timeout_s=0.01,
                camera_high_speed=True,
                capture_orientation="flip0",
                low_light_boost=True,
                low_light_target_mean=130.0,
                low_light_max_gain=18.0,
                low_light_gamma=0.65,
            ),
            decoder=decoder,
        )

        ok, dark_out = source.read()
        assert ok is True and dark_out is not None
        assert 95.0 <= float(dark_out.mean()) <= 155.0

        # Fresh bright stream should pass through unchanged (skip LUT when sample mean >= 75)
        left_b, right_b = socket.socketpair()
        decoder_b = _FakeDecoder()
        try:
            right_b.sendall(struct.pack(">QI", _FLAG_KEYFRAME_MASK | 20, 1) + b"\x78")
            bright_src = ScrcpyCaptureSource.from_socket(
                left_b,
                ScrcpyRuntimeConfig(
                    read_timeout_s=0.01,
                    camera_high_speed=True,
                    low_light_boost=True,
                ),
                decoder=decoder_b,
            )
            ok_b, bright_out = bright_src.read()
            assert ok_b is True and bright_out is not None
            assert int(bright_out[0, 0, 0]) == 0x78
            bright_src.release()
        finally:
            right_b.close()

        source.release()
    finally:
        right.close()


@pytest.mark.unit
def test_scrcpy_host_orientation_updates_frame_shape_when_high_speed() -> None:
    class _CornerDecoder:
        def decode(self, *, pts: int, payload: bytes, is_config: bool):
            frame = np.zeros((4, 6, 3), dtype=np.uint8)
            frame[0, 0, 0] = 99
            return [frame]

        def close(self) -> None:
            pass

    left, right = socket.socketpair()
    try:
        right.sendall(struct.pack(">QI", _FLAG_KEYFRAME_MASK | 10, 1) + b"\x01")
        source = ScrcpyCaptureSource.from_socket(
            left,
            ScrcpyRuntimeConfig(
                read_timeout_s=0.01,
                camera_high_speed=True,
                capture_orientation="90",
                low_light_boost=False,
            ),
            decoder=_CornerDecoder(),
        )
        ok, frame = source.read()
        assert ok is True and frame is not None
        assert frame.shape == (6, 4, 3)
        assert int(frame[5, 0, 0]) == 99
        assert source.get(cv2.CAP_PROP_FRAME_WIDTH) == 4.0
        assert source.get(cv2.CAP_PROP_FRAME_HEIGHT) == 6.0
        source.release()
    finally:
        right.close()


@pytest.mark.unit
def test_parse_adb_mdns_services_prefers_tls_connect_and_skips_pairing() -> None:
    sample = (
        "List of discovered mdns services\n"
        "adb-12345-pair\t_adb-tls-pairing._tcp.\t192.168.100.29:37000\n"
        "adb-12345-abc\t_adb._tcp.\t192.168.100.30:5555\n"
        "adb-12345-xyz\t_adb-tls-connect._tcp.\t192.168.100.29:36273\n"
        "adb-12345-dup\t_adb-tls-connect._tcp\t192.168.100.29:36273\n"
    )

    assert parse_adb_mdns_services(sample) == [
        "192.168.100.29:36273",
        "192.168.100.30:5555",
    ]


@pytest.mark.parametrize(
    "orientation,rotation,reflected",
    [
        ("0", 0, False),
        ("90", 3, False),
        ("180", 2, False),
        ("270", 1, False),
        ("flip0", 0, True),
        ("flip90", 3, True),
        ("flip180", 2, True),
        ("flip270", 1, True),
    ],
)
@pytest.mark.parametrize("host_orientation", [False, True])
def test_scrcpy_exposes_original_source_geometry_for_server_and_host_orientation(
    orientation,
    rotation,
    reflected,
    host_orientation,
):
    class Decoder:
        def decode(self, **kwargs):
            frame = np.zeros((4, 6, 3), dtype=np.uint8)
            if not host_orientation:
                frame = apply_scrcpy_orientation(frame, orientation)
            return [frame]

        def close(self):
            pass

    left, right = socket.socketpair()
    source = None
    try:
        right.sendall(struct.pack(">QI", _FLAG_KEYFRAME_MASK | 10, 1) + b"\x01")
        source = ScrcpyCaptureSource.from_socket(
            left,
            ScrcpyRuntimeConfig(
                read_timeout_s=0.01,
                camera_high_speed=host_orientation,
                capture_orientation=orientation,
            ),
            decoder=Decoder(),
        )
        success, frame = source.read()
        assert success
        geometry = source.frame_geometry
        assert geometry.source_size == (6, 4)
        assert geometry.output_size == (frame.shape[1], frame.shape[0])
        assert geometry.rotation_quarter_turns == rotation
        assert geometry.reflected is reflected
    finally:
        if source is not None:
            source.release()
        right.close()
