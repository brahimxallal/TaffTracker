"""Verification builds must never load local Wi-Fi credentials or flash hardware."""

from __future__ import annotations

import configparser
import importlib.util
import subprocess
from pathlib import Path


def _load_builder():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_firmware.py"
    spec = importlib.util.spec_from_file_location("firmware_builder", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_preserves_board_settings_and_disables_local_loader(tmp_path, monkeypatch):
    builder = _load_builder()
    (tmp_path / "platformio.ini").write_text(
        "[env:esp32s3]\nplatform = espressif32@6.13.0\n"
        "board = esp32-s3-devkitc-1-n16r8\nextra_scripts = pre:load_secrets.py\n"
        "build_flags =\n  -DTAFFF_CONTROL_HZ=200\n"
    )
    monkeypatch.setattr(builder, "PROJECT", tmp_path)
    monkeypatch.setenv("TAFFF_WIFI_SSID", "synthetic-test-network")
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(builder.subprocess, "run", run)
    assert builder.main(["--pio", "fake-pio"]) == 0
    command, kwargs = calls[0]
    assert command == [
        "fake-pio",
        "run",
        "--project-dir",
        str(tmp_path),
        "--project-conf",
        str(tmp_path / ".pio" / "verification-platformio.ini"),
        "-e",
        "esp32s3",
    ]
    assert "TAFFF_WIFI_SSID" not in kwargs["env"]
    assert kwargs["env"]["PYTHONUTF8"] == "1"
    config = configparser.ConfigParser(interpolation=None)
    config.read(tmp_path / ".pio" / "verification-platformio.ini")
    assert config["env:esp32s3"]["extra_scripts"] == ""
    assert config["env:esp32s3"]["platform"] == "espressif32@6.13.0"
    assert config["env:esp32s3"]["board"] == "esp32-s3-devkitc-1-n16r8"
    assert "TAFFF_CONTROL_HZ=200" in config["env:esp32s3"]["build_flags"]


def test_build_propagates_compiler_failure(monkeypatch, tmp_path):
    builder = _load_builder()
    (tmp_path / "platformio.ini").write_text("[env:esp32s3]\nextra_scripts = pre:local.py\n")
    monkeypatch.setattr(builder, "PROJECT", tmp_path)
    monkeypatch.setattr(
        builder.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 9)
    )
    assert builder.main([]) == 9
