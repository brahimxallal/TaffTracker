from __future__ import annotations

import importlib
from types import SimpleNamespace

import numpy as np
import pytest

from src.capture.camera_probe import find_camera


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


def test_launcher_keeps_a_working_configured_camera_and_replaces_a_dead_one(tmp_path, monkeypatch):
    launcher = importlib.import_module("scripts.launcher")
    (tmp_path / "config.yaml").write_text(
        "mode: camera\nsource: '0'\ncamera:\n  source_backend: opencv\n", encoding="utf-8"
    )
    app = launcher.Launcher(tmp_path)
    config = app.load_config()
    image = np.zeros((4, 4, 3), np.uint8)
    probe = importlib.import_module("src.capture.camera_probe")
    working = {"0": [image] * 3}
    monkeypatch.setattr(
        probe, "opencv_opener", lambda backend: lambda s: FakeCapture(list(working.get(s, [])))
    )
    assert app.working_camera(config) == "0"
    working = {"2": [image] * 3}
    assert app.working_camera(config) == "2"
    working = {}
    with pytest.raises(launcher.LauncherError, match="DroidCam desktop client"):
        app.working_camera(config)
    phone = app.load_config({"source_backend": "scrcpy"})
    assert app.working_camera(phone) is None
