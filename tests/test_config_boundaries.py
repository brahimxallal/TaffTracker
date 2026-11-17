from __future__ import annotations

import pytest

from src.config_loader import build_config_from_yaml


@pytest.mark.parametrize(
    ("data", "field"),
    [
        ({"tracking": {"kalman": {"oru_cache_size": -1}}}, "oru_cache_size"),
        ({"tracking": {"kalman": {"adaptive_r_speed_thresh": 0}}}, "adaptive_r_speed_thresh"),
        ({"tracking": {"smoothing": {"display_beta": -1}}}, "display_beta"),
        ({"tracking": {"smoothing": {"servo_beta": -1}}}, "servo_beta"),
        ({"gimbal": {"kp_far": -1}}, "kp_far"),
        ({"gimbal": {"kp_near": -1}}, "kp_near"),
        ({"comms": {"udp_port": 70000}}, "udp_port"),
        ({"comms": {"udp_host": False}}, "udp_host"),
        ({"comms": {"udp_redundancy": 0}}, "udp_redundancy"),
        ({"phone_camera": {"width": 0}}, "phone_camera.width"),
        ({"phone_imu": {"sensor_port": -1}}, "phone_imu.sensor_port"),
        ({"droidcam": {"fps": 0}}, "droidcam.fps"),
        ({"scrcpy": {"port": 65536}}, "scrcpy.port"),
        ({"camera": {"source_backend": "scrcpy"}, "scrcpy": {"angle": 20}}, "scrcpy.angle"),
    ],
)
def test_invalid_boundary_is_rejected_before_runtime(data, field):
    with pytest.raises(ValueError, match=field):
        build_config_from_yaml(data)


def test_cli_boolean_fov_cannot_be_coerced_into_a_number():
    with pytest.raises(ValueError, match="camera.fov"):
        build_config_from_yaml({}, {"fov": True})


def test_scrcpy_automatic_port_and_unset_optional_gains_remain_valid():
    config = build_config_from_yaml({"scrcpy": {"port": 0}, "gimbal": {"kp_far": None}})
    assert config.scrcpy.port == 0
    assert config.gimbal.kp_far is None
