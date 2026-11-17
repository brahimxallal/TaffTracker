from dataclasses import replace

import pytest

from src.capture import scrcpy


def test_wireless_mdns_names_are_recognized_and_ambiguous_devices_rejected():
    devices = scrcpy.parse_adb_devices(
        "List of devices attached\nadb-test._adb-tls-connect._tcp device\n192.0.2.5:5555 device\n"
    )
    assert all(device.is_tcpip for device in devices)
    with pytest.raises(scrcpy.ScrcpyStreamError, match="Multiple"):
        scrcpy.select_adb_device(devices, connection_mode="tcpip")


def test_explicit_serial_cannot_silently_change_connection_type():
    with pytest.raises(scrcpy.ScrcpyStreamError, match="connection_mode"):
        scrcpy.select_adb_device(
            [scrcpy.AdbDevice("usb-device", "device", False)],
            adb_serial="usb-device",
            connection_mode="tcpip",
        )


def test_camera_modes_are_selected_before_server_start_and_usb_ignores_stale_wifi(
    monkeypatch, tmp_path
):
    source = scrcpy.ScrcpyCaptureSource(
        scrcpy.ScrcpyRuntimeConfig(connection_mode="usb", tcpip_target="192.0.2.99:5555"),
        connect_on_init=False,
    )
    calls = []
    monkeypatch.setattr(scrcpy, "resolve_scrcpy_tools", lambda _: ("adb", tmp_path / "server"))
    monkeypatch.setattr(scrcpy.subprocess, "run", lambda *a, **k: pytest.fail("unexpected process"))

    def adb(_, args, **kwargs):
        calls.append(args)
        if args == ["devices", "-l"]:
            return "List of devices attached\nusb-device device\n"
        if args[-3:] == ["shell", "getprop", "ro.serialno"]:
            return "PHONE_A"
        if args[-3:] == ["shell", "getprop", "ro.build.version.sdk"]:
            return "34"
        if args[-4:] == ["shell", "pm", "list", "features"]:
            return "feature:android.hardware.camera.any"
        if "shell" in args:
            assert "list_camera_sizes=true" in args[-1]
            return (
                "--camera-id=0 (back, 4000x3000, fps={30})\n"
                "  - 1280x720\n High speed capture (--camera-high-speed):\n"
                "  - 1280x720 (fps={120})\n"
            )
        return ""

    monkeypatch.setattr(source, "_run_adb", adb)
    monkeypatch.setattr(source, "_connect_via_reverse", lambda *a: object())
    monkeypatch.setattr(source, "_finish_handshake", lambda *a, **k: None)
    source._connect()
    assert source._config.camera_fps == 120
    assert source._config.camera_high_speed
    assert source._discovery_state.selected.identity == "PHONE_A"
    assert not any("connect" in args or "pkill" in str(args) for args in calls)


def test_server_args_reject_sub_60_without_adb():
    with pytest.raises(ValueError, match="60 FPS"):
        scrcpy.build_scrcpy_server_args(
            replace(scrcpy.ScrcpyRuntimeConfig(), camera_fps=30),
            scid="01234567",
            tunnel_forward=True,
        )


def test_wireless_discovery_runs_even_when_usb_is_online(monkeypatch, tmp_path):
    source = scrcpy.ScrcpyCaptureSource(
        scrcpy.ScrcpyRuntimeConfig(connection_mode="tcpip", camera_auto_fps=False),
        connect_on_init=False,
    )
    discovered = []
    monkeypatch.setattr(scrcpy, "resolve_scrcpy_tools", lambda _: ("adb", tmp_path / "server"))
    monkeypatch.setattr(scrcpy.subprocess, "run", lambda *a, **k: pytest.fail("no real process"))

    def adb(_, args, **kwargs):
        if args == ["devices", "-l"]:
            return "usb-device device\n" + ("192.0.2.1:5555 device\n" if discovered else "")
        if args == ["mdns", "services"]:
            return "phone _adb-tls-connect._tcp 192.0.2.1:5555"
        if args[0] == "connect":
            discovered.append(True)
        if args[-3:] == ["shell", "getprop", "ro.serialno"]:
            return "PHONE_A"
        if args[-3:] == ["shell", "getprop", "ro.build.version.sdk"]:
            return "34"
        if args[-4:] == ["shell", "pm", "list", "features"]:
            return "feature:android.hardware.camera.any"
        return ""

    monkeypatch.setattr(source, "_run_adb", adb)
    monkeypatch.setattr(source, "_connect_via_reverse", lambda *a: object())
    monkeypatch.setattr(source, "_finish_handshake", lambda *a, **k: None)
    source._connect()
    assert discovered and source._active_serial == "192.0.2.1:5555"


def test_reverse_failure_restores_private_jar_before_forward_retry(monkeypatch, tmp_path):
    source = scrcpy.ScrcpyCaptureSource(
        scrcpy.ScrcpyRuntimeConfig(connection_mode="usb", camera_auto_fps=False),
        connect_on_init=False,
    )
    commands = []
    monkeypatch.setattr(scrcpy, "resolve_scrcpy_tools", lambda _: ("adb", tmp_path / "server"))

    def adb(_, args, **kwargs):
        commands.append(args)
        if args[-3:] == ["shell", "getprop", "ro.build.version.sdk"]:
            return "34"
        if args[-4:] == ["shell", "pm", "list", "features"]:
            return "feature:android.hardware.camera.any"
        return "usb-device device\n" if args == ["devices", "-l"] else ""

    def reverse(*args):
        raise scrcpy.ScrcpyStreamError("reverse unavailable")

    def forward(*args):
        assert source._active_scid is not None
        assert sum("push" in cmd for cmd in commands) == 2
        return object()

    monkeypatch.setattr(source, "_run_adb", adb)
    monkeypatch.setattr(source, "_connect_via_reverse", reverse)
    monkeypatch.setattr(source, "_connect_via_forward", forward)
    monkeypatch.setattr(source, "_finish_handshake", lambda *a, **k: None)
    monkeypatch.setattr(scrcpy.subprocess, "run", lambda cmd, **kwargs: commands.append(cmd))
    source._connect()
    cleanups = [cmd[-1] for cmd in commands if "shell" in cmd and "pkill" in cmd[-1]]
    assert len(cleanups) == 1
    assert f"scid={source._active_scid}" in cleanups[0]
    assert source._remote_server_path in cleanups[0]
