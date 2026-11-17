import pytest

from scripts import scrcpy_camera
from src.config import ScrcpyConfig


def adb_query(devices):
    def query(command, *args, **kwargs):
        if command == ["adb", "devices", "-l"]:
            return devices
        if command[-3:] == ["shell", "getprop", "ro.serialno"]:
            return command[2]
        if command[-3:] == ["shell", "getprop", "ro.build.version.sdk"]:
            return "34"
        if command[-4:] == ["shell", "pm", "list", "features"]:
            return "feature:android.hardware.camera.any"
        pytest.fail(f"Unexpected ADB query: {command}")

    return query


def test_fps_guard_ignores_startup_but_rejects_sustained_30():
    monitor = scrcpy_camera.FpsMonitor()
    for _ in range(3):
        monitor.observe("INFO: 0 fps")
    for _ in range(4):
        monitor.observe("INFO: 30 fps")
    with pytest.raises(ValueError, match="60 FPS"):
        monitor.observe("INFO: 30 fps")


def test_high_rate_decoding_is_separate_from_display_refresh():
    monitor = scrcpy_camera.FpsMonitor()
    for _ in range(12):
        monitor.observe("INFO: 60 fps (+60 frames skipped)")
    result = monitor.summary()
    assert result["decoded_fps"] == 120
    assert result["rendered_fps"] == 60
    assert result["display_skipped_fps"] == 60
    assert result["minimum_met"]


def test_no_samples_cannot_pass_benchmark():
    monitor = scrcpy_camera.FpsMonitor()
    monitor.observe("[server] fps={30, 60, 120}")
    assert not monitor.summary()["minimum_met"]


def test_benchmark_early_successful_process_exit_is_not_a_full_check():
    import sys

    code = "for _ in range(8): print('INFO: 60 fps', flush=True)"
    result, report = scrcpy_camera.run_preview([sys.executable, "-c", code], {}, benchmark=True)
    assert result == 1 and not report["minimum_met"]


def test_benchmark_requires_full_duration_and_frame_samples(monkeypatch):
    import sys

    clock = [0.0]
    original = scrcpy_camera.FpsMonitor.observe

    def observe(self, line):
        clock[0] += 1.0  # Model twenty one-second native counter samples, without sleeping.
        return original(self, line)

    monkeypatch.setattr(scrcpy_camera.FpsMonitor, "observe", observe)
    monkeypatch.setattr(scrcpy_camera.time, "monotonic", lambda: clock[0])
    code = "for _ in range(20): print('INFO: 60 fps', flush=True)"
    result, report = scrcpy_camera.run_preview([sys.executable, "-c", code], {}, benchmark=True)
    assert result == 0 and report["minimum_met"]
    assert report["session_elapsed_s"] == 20


def test_tools_use_configured_bundle_and_matching_adb(tmp_path, monkeypatch):
    bundle = tmp_path / "scrcpy"
    bundle.mkdir()
    for name in ("scrcpy.exe", "adb.exe", "scrcpy-server"):
        (bundle / name).touch()
    monkeypatch.setattr(scrcpy_camera.shutil, "which", lambda _: None)
    binary, env = scrcpy_camera.resolve_client(ScrcpyConfig(scrcpy_dir="scrcpy"), tmp_path)
    assert binary == str(bundle / "scrcpy.exe")
    assert env["ADB"] == str(bundle / "adb.exe")


def test_multiple_wireless_devices_are_selected_deterministically(monkeypatch):
    monkeypatch.setattr(
        scrcpy_camera,
        "query",
        adb_query("List of devices attached\n192.0.2.1:5555 device\n192.0.2.2:5555 device\n"),
    )
    assert (
        scrcpy_camera.select_device("adb", ScrcpyConfig(tcpip_target=None), {}) == "192.0.2.1:5555"
    )


@pytest.mark.parametrize("mode,serial", [("tcpip", "usb-device"), ("usb", "192.0.2.1:5555")])
def test_explicit_device_respects_transport(monkeypatch, mode, serial):
    monkeypatch.setattr(scrcpy_camera, "query", lambda *a, **k: f"{serial} device\n")
    with pytest.raises(ValueError, match="connection_mode"):
        scrcpy_camera.select_device(
            "adb", ScrcpyConfig(connection_mode=mode, adb_serial=serial), {}
        )


@pytest.mark.parametrize("wireless", ["", "192.0.2.5:5555 device\n"])
def test_auto_transport_prefers_usb_like_tracking_without_discovery(monkeypatch, wireless):
    monkeypatch.setattr(scrcpy_camera, "query", adb_query("USB123 device\n" + wireless))
    assert scrcpy_camera.select_device("adb", ScrcpyConfig(), {}) == "USB123"


def test_auto_transport_selects_multiple_usb_devices_without_prompt(monkeypatch):
    monkeypatch.setattr(scrcpy_camera, "query", adb_query("USB1 device\nUSB2 device\n"))
    assert scrcpy_camera.select_device("adb", ScrcpyConfig(), {}) == "USB1"


def test_repeated_interrupts_during_cleanup_still_reap_owned_child():
    from types import SimpleNamespace

    calls = []

    def wait(**kwargs):
        calls.append("wait")
        if calls.count("wait") <= 2:
            raise KeyboardInterrupt
        return 0

    child = SimpleNamespace(
        poll=lambda: None,
        wait=wait,
        terminate=lambda: calls.append("terminate"),
        kill=lambda: calls.append("kill"),
    )
    scrcpy_camera.stop_preview(child)
    assert calls == ["terminate", "wait", "kill", "wait", "wait"]


def test_benchmark_dry_run_starts_nothing(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("scrcpy:\n  camera_fps: 120\n", encoding="utf-8")
    monkeypatch.setattr(scrcpy_camera, "query", lambda *a, **k: pytest.fail("no hardware query"))
    monkeypatch.setattr(scrcpy_camera, "run_preview", lambda *a, **k: pytest.fail("no preview"))
    assert scrcpy_camera.main(["benchmark", "--config", str(config), "--dry-run"]) == 0
    assert "60..120" in capsys.readouterr().out


def test_failed_native_benchmark_is_not_saved_as_success(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("scrcpy:\n  camera_auto_fps: false\n  camera_fps: 60\n", encoding="utf-8")
    monkeypatch.setattr(scrcpy_camera, "resolve_client", lambda *a: ("scrcpy", {"ADB": "adb"}))
    monkeypatch.setattr(scrcpy_camera, "select_device", lambda *a: "test-device")
    monkeypatch.setattr(scrcpy_camera, "query", lambda *a, **k: "scrcpy 5.0.1")
    monkeypatch.setattr(scrcpy_camera, "run_preview", lambda *a, **k: (1, {}))
    assert scrcpy_camera.main(["benchmark", "--config", str(config)]) == 1


def test_runtime_configuration_rejects_sub_60_caps():
    from src.config_loader import build_config_from_yaml

    with pytest.raises(ValueError, match="60 FPS"):
        build_config_from_yaml({"scrcpy": {"camera_fps": 30}})
    with pytest.raises(ValueError, match="60 FPS"):
        build_config_from_yaml({"scrcpy": {"max_fps": 30}})
