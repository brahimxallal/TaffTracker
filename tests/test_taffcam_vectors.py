"""The same fixed wire packets are asserted by the Android JVM tests."""

from pathlib import Path

import pytest

from src.capture.encoded_protocol import parse_access_unit_packet
from src.capture.phone_protocol import parse_frame_header
from src.sensors.phone_imu_protocol import parse_imu_sample


@pytest.mark.unit
def test_android_fixed_wire_vectors_decode_in_python():
    vectors = {
        key: bytes.fromhex(value)
        for line in (Path(__file__).parents[1] / "android/taffcam/test-vectors.properties")
        .read_text(encoding="ascii")
        .splitlines()
        if line and not line.startswith("#")
        for key, value in [line.split("=", 1)]
    }
    yuv = parse_frame_header(vectors["yuv"])
    encoded, payload = parse_access_unit_packet(vectors["encoded"])
    imu = parse_imu_sample(vectors["imu"])
    assert yuv.sequence == encoded.sequence == 0x0102030405060708
    assert yuv.timestamp_ns == encoded.timestamp_ns == imu.timestamp_ns == 1234567890123
    assert yuv.width == yuv.height == encoded.width == encoded.height == 2
    assert yuv.focus_diopters == encoded.focus_diopters == 1.25
    assert vectors["yuv"][yuv.header_size :] == bytes.fromhex("102030408080")
    assert payload == bytes.fromhex("0000000165")
    assert encoded.codec_name == "h264" and encoded.flags == 1
    assert imu.sequence == 42 and imu.sensor_type == 4 and imu.accuracy == -1
    assert imu.values == (1.25, -2.5, 3.75)
