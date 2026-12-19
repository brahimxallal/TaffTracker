from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.capture.camera_probe import find_camera
from src.rig_profile import (
    apply_rig_profile,
    load_rig_profile,
    load_runtime_yaml,
    profile_path,
    save_rig_profile,
)

CONFIG = (
    "mode: camera\nsource: '0'\ncamera:\n  fov: 66.2\ngimbal:\n  invert_pan: false\n"
    "  invert_tilt: true\ncomms:\n  channel: auto\n  serial_port: COM4\n"
)


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def test_without_a_profile_config_yaml_is_used_unchanged(config):
    data = load_runtime_yaml(config)
    assert data["camera"]["fov"] == 66.2 and data["gimbal"]["invert_tilt"] is True


def test_measured_values_replace_shipped_ones(config):
    save_rig_profile(
        profile_path(config),
        {
            "camera_fov_deg": 58.4,
            "invert_pan": True,
            "invert_tilt": False,
            "source": "2",
            "serial_port": "COM7",
        },
    )
    data = load_runtime_yaml(config)
    assert data["camera"]["fov"] == 58.4
    assert data["gimbal"] == {"invert_pan": True, "invert_tilt": False}
    assert data["source"] == "2" and data["comms"]["serial_port"] == "COM7"
    assert data["comms"]["channel"] == "auto"
    # config.yaml itself is never edited
    assert config.read_text(encoding="utf-8") == CONFIG


def test_launcher_and_cli_options_still_win(config):
    launcher = importlib.import_module("scripts.launcher")
    save_rig_profile(profile_path(config), {"camera_fov_deg": 58.4, "invert_tilt": False})
    app = launcher.Launcher(config.parent)
    assert app.load_config().camera.fov == 58.4
    assert app.load_config().gimbal.invert_tilt is False
    assert app.load_config({"fov": 70.0}).camera.fov == 70.0


def test_partial_profile_keeps_other_values(config):
    save_rig_profile(profile_path(config), {"serial_port": "COM9"})
    data = load_runtime_yaml(config)
    assert data["camera"]["fov"] == 66.2 and data["comms"]["serial_port"] == "COM9"


def test_updates_merge_and_record_the_time(config):
    path = profile_path(config)
    save_rig_profile(path, {"serial_port": "COM9"})
    save_rig_profile(path, {"camera_fov_deg": 60.0})
    stored = load_rig_profile(path)
    assert stored["serial_port"] == "COM9" and stored["camera_fov_deg"] == 60.0
    assert "measured_at" in stored


@pytest.mark.parametrize(
    "bad",
    [
        {"camera_fov_deg": 200.0},
        {"camera_fov_deg": "60"},
        {"invert_pan": 1},
        {"source": "0\nrm"},
        {"unknown": 1},
        [],
    ],
)
def test_invalid_profile_is_ignored_with_a_warning(config, bad, caplog):
    path = profile_path(config)
    path.parent.mkdir()
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_rig_profile(path)
    assert load_runtime_yaml(config)["camera"]["fov"] == 66.2
    assert "Ignoring rig profile" in caplog.text


def test_apply_creates_missing_sections():
    assert apply_rig_profile({}, {"camera_fov_deg": 50.0}) == {"camera": {"fov": 50.0}}


class FakeCapture:
    def __init__(self, frames):
        self.frames = list(frames)
        self.released = False

    def isOpened(self):  # noqa: N802
        return self.frames is not None

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


def test_camera_probe_prefers_the_configured_camera_then_the_first_working_one():
    image = np.zeros((4, 4, 3), np.uint8)
    working = {"1": [image] * 3, "3": [image] * 3}
    opened = []

    def opener(source):
        opened.append(source)
        return FakeCapture(working.get(source, []))

    assert find_camera(opener, preferred="3") == "3"
    opened.clear()
    assert find_camera(opener, preferred="auto") == "1"
    assert opened == ["0", "1"]
    assert find_camera(lambda source: FakeCapture([])) is None


def test_serial_detection_accepts_one_usb_uart_bridge():
    launcher = importlib.import_module("scripts.launcher")

    def port(name, vid):
        return SimpleNamespace(device=name, vid=vid, description="")

    assert launcher.choose_serial_port("COM4", [port("COM3", None), port("COM5", 0x1A86)]) == "COM5"
    # a native ESP32 still wins over a bridge
    assert (
        launcher.choose_serial_port("COM4", [port("COM5", 0x10C4), port("COM6", 0x303A)]) == "COM6"
    )
    with pytest.raises(launcher.LauncherError, match="Several USB serial adapters"):
        launcher.choose_serial_port("COM4", [port("COM5", 0x10C4), port("COM6", 0x0403)])
