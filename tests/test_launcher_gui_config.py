from __future__ import annotations

from contextlib import nullcontext

import pytest

from src.gui import app
from src.gui.runtime_session import load_runtime_config
from src.runtime import instance_lock


def test_gui_entrypoint_forwards_detected_port(monkeypatch):
    calls = []
    monkeypatch.setattr(instance_lock, "InstanceLock", lambda _: nullcontext())
    monkeypatch.setattr(
        app, "_run_qt_app", lambda path, **kwargs: calls.append((path, kwargs)) or 0
    )
    assert app.main(["--serial-port", "COM14"]) == 0
    assert calls[0][1]["serial_port"] == "COM14"


@pytest.mark.parametrize("enabled", [True, False])
def test_gui_port_override_preserves_transport_and_enabled_state(tmp_path, enabled):
    path = tmp_path / "config.yaml"
    path.write_text(
        f"comms:\n  channel: auto\n  serial_port: COM4\n  enabled: {str(enabled).lower()}\n"
    )
    original = path.read_bytes()
    config = load_runtime_config(path, for_editing=True, serial_port="COM14")
    assert config.comms.serial_port == "COM14"
    assert config.comms.channel == "auto"
    assert config.comms.enabled is enabled
    assert path.read_bytes() == original
