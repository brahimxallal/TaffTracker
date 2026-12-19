from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher():
    return importlib.import_module("scripts.launcher")


def port(name: str, vid: int | None = None):
    return SimpleNamespace(device=name, vid=vid, description="Test serial adapter")


@pytest.fixture
def app(tmp_path, launcher):
    (tmp_path / "config.yaml").write_text(
        "mode: camera\nsource: '0'\ncomms:\n  channel: auto\n  serial_port: COM4\n",
        encoding="utf-8",
    )
    return launcher.Launcher(tmp_path)


def test_detects_only_native_esp32_without_opening_port(launcher):
    assert launcher.choose_serial_port("COM4", [port("COM1"), port("COM14", 0x303A)]) == "COM14"


def test_scrcpy_preview_and_benchmark_share_config_without_gpu(app, monkeypatch):
    commands = []
    monkeypatch.setattr(app, "run", lambda cmd: commands.append(cmd) or 0)
    assert app.scrcpy("benchmark", fps=240, size="1280x720") == 0
    command = commands[0]
    assert command[command.index("-m") + 1] == "scripts.scrcpy_camera"
    assert "benchmark" in command
    assert command[command.index("--config") + 1] == str(app.config_path)
    assert command[command.index("--fps") + 1] == "240"
    assert command[command.index("--size") + 1] == "1280x720"


def test_scrcpy_sub_60_request_starts_nothing(app, monkeypatch):
    monkeypatch.setattr(app, "run", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(ValueError, match="60 FPS"):
        app.scrcpy(fps=30)


def test_cli_direct_tracking_accepts_scrcpy_backend(launcher, monkeypatch):
    seen = []
    monkeypatch.setattr(launcher.Launcher, "track", lambda self, options: seen.append(options) or 0)
    assert launcher.main(["dog", "--source-backend", "scrcpy", "--no-comm"]) == 0
    assert seen[0].source_backend == "scrcpy" and seen[0].comm == "none"


def test_configured_and_explicit_present_ports_take_precedence(launcher):
    ports = [port("COM4", 0x10C4), port("COM14", 0x303A)]
    assert launcher.choose_serial_port("com4", ports) == "COM4"
    assert launcher.choose_serial_port("COM4", ports, explicit="COM14") == "COM14"


def test_ambiguous_devices_require_selection(launcher):
    with pytest.raises(launcher.LauncherError, match="Multiple"):
        launcher.choose_serial_port("COM4", [port("COM14", 0x303A), port("COM15", 0x303A)])
    with pytest.raises(launcher.LauncherError, match="COM99"):
        launcher.choose_serial_port("COM4", [port("COM14", 0x303A)], explicit="COM99")


def test_auto_without_usb_keeps_udp_fallback(app, launcher):
    app.config_path.write_text("comms:\n  channel: serial\n  serial_port: COM4\n", encoding="utf-8")
    command = app.tracking_command(launcher.LaunchOptions(comm="auto"), ports=[])
    assert command[command.index("--comm") + 1] == "auto"
    assert "--serial-port" not in command


def test_quick_launch_uses_detected_port_without_rewriting_config(app, launcher):
    before = app.config_path.read_bytes()
    command = app.tracking_command(launcher.LaunchOptions(), ports=[port("COM14", 0x303A)])
    assert command[command.index("--serial-port") + 1] == "COM14"
    assert app.config_path.read_bytes() == before


def test_disabled_comms_never_reenabled_by_detection(app, launcher, monkeypatch):
    app.config_path.write_text("comms:\n  enabled: false\n  channel: auto\n", encoding="utf-8")
    monkeypatch.setattr(launcher, "discover_ports", lambda: pytest.fail("must not probe ports"))
    assert "--serial-port" not in app.tracking_command(launcher.LaunchOptions())


def test_video_is_offline_and_overrides_phone_capture(app, launcher):
    clip = app.root / "clip & ! test.avi"
    clip.touch()
    app.config_path.write_text("camera:\n  source_backend: phone_h264\n", encoding="utf-8")
    command = app.tracking_command(launcher.LaunchOptions(mode="video", source=str(clip)), ports=[])
    assert "--no-comm" in command
    assert command[command.index("--source-backend") + 1] == "opencv"
    assert command[command.index("--backend") + 1] == "auto"
    assert command[command.index("--source") + 1] == str(clip)


def test_source_shell_characters_remain_one_argument(app, launcher):
    source = "https://example.invalid/camera?one=1&two=!value!&three=%PATH%"
    command = app.tracking_command(launcher.LaunchOptions(source=source, comm="none"), ports=[])
    assert command[command.index("--source") + 1] == source
    assert "--no-comm" in command


def test_configured_engine_directory_is_used(app):
    app.config_path.write_text("models:\n  engine_dir: custom-engines\n", encoding="utf-8")
    assert (
        app.engine_path(app.load_config(), "human")
        == app.root / "custom-engines/yolo26n-person-17pose.engine"
    )


def test_saved_settings_are_structured_and_reject_unknown_commands(tmp_path, launcher):
    state = tmp_path / "logs/last-launch.json"
    options = launcher.LaunchOptions(source="clip ! &.avi", fov=72.5, comm="none")
    launcher.save_options(state, options)
    assert launcher.load_options(state) == options
    state.write_text(json.dumps({"source": "0", "EXTRA_ARGS": "& arbitrary command"}))
    with pytest.raises(launcher.LauncherError):
        launcher.load_options(state)


@pytest.mark.parametrize(
    "values",
    [{"fov": float("nan")}, {"fov": 180}, {"udp_port": -1}, {"debug": "yes"}, {"mode": "invalid"}],
)
def test_saved_settings_validate_values(tmp_path, launcher, values):
    state = tmp_path / "last.json"
    state.write_text(json.dumps(values))
    with pytest.raises(launcher.LauncherError):
        launcher.load_options(state)


def test_firmware_uses_vscode_task_environment_and_port(app, launcher):
    tasks = app.root / ".vscode/tasks.json"
    tasks.parent.mkdir()
    tasks.write_bytes(Path(".vscode/tasks.json").read_bytes())
    command, cwd, env = launcher.firmware_command(app.root, "upload", "pio.exe", "COM14")
    assert command == ["pio.exe", "run", "-e", "esp32s3", "-t", "upload", "--upload-port", "COM14"]
    assert cwd == app.root / "firmware/esp32s3_gimbal"
    assert env["PLATFORMIO_CORE_DIR"] == r"C:\PIO"
    assert env["PYTHONUTF8"] == "1"
    command, _, _ = launcher.firmware_command(app.root, "monitor", "pio.exe", "COM14")
    assert command[-2:] == ["--monitor-port", "COM14"]


def test_rebuild_stops_if_clean_fails(app, launcher, monkeypatch):
    tasks = app.root / ".vscode/tasks.json"
    tasks.parent.mkdir()
    tasks.write_bytes(Path(".vscode/tasks.json").read_bytes())
    monkeypatch.setattr(launcher, "find_platformio", lambda *_: "pio.exe")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return 17

    monkeypatch.setattr(app, "run", run)
    assert app.firmware("rebuild") == 17
    assert len(calls) == 1
    assert calls[0][-2:] == ["-t", "clean"]


@pytest.mark.parametrize(("choice", "flag"), [("1", None), ("2", "--manual"), ("3", "--reset")])
def test_calibration_menu_dispatches_selected_action(app, launcher, monkeypatch, choice, flag):
    answers = iter([choice])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    called = []
    monkeypatch.setattr(app, "calibrate", lambda option=None: called.append(option) or 0)
    app.calibration_menu()
    assert called == [flag]


@pytest.mark.parametrize(("choice", "target"), [("1", "human"), ("2", "dog"), ("3", "all")])
def test_export_menu_dispatches_selected_target(app, monkeypatch, choice, target):
    monkeypatch.setattr("builtins.input", lambda _: choice)
    called = []
    monkeypatch.setattr(app, "export", lambda selected: called.append(selected) or 0)
    app.export_menu()
    assert called == [target]


def test_subprocess_execution_preserves_arguments_and_failure(launcher, tmp_path):
    import sys

    output = tmp_path / "arguments.json"
    value = "spaces ! %PATH% & parentheses ()"
    code = "import json,sys;from pathlib import Path;Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]));sys.exit(23)"
    assert (
        launcher.run_command([sys.executable, "-c", code, str(output), value], cwd=tmp_path) == 23
    )
    assert json.loads(output.read_text()) == [value]


def test_camera_preview_failure_closes_capture(app, monkeypatch):
    import cv2

    events = []
    capture = SimpleNamespace(isOpened=lambda: False, release=lambda: events.append("release"))
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: events.append("close"))
    with pytest.raises(importlib.import_module("scripts.launcher").LauncherError, match="camera"):
        app.camera_preview("0")
    assert events == ["release", "close"]


def test_invalid_yaml_does_not_block_the_menu(app, monkeypatch):
    app.config_path.write_text("camera: [\n", encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda _: "0")
    assert app.menu() == 0


def test_dry_run_does_not_report_a_tracker_start(app, launcher, monkeypatch, capsys):
    app.dry_run = True
    monkeypatch.setattr(launcher, "discover_ports", lambda: [])
    monkeypatch.setattr(
        app, "ensure_engine", lambda *_args, **_kwargs: pytest.fail("GPU must stay idle")
    )
    monkeypatch.setattr(
        launcher, "run_command", lambda *_args, **_kwargs: pytest.fail("must not spawn")
    )
    assert app.track(launcher.LaunchOptions(comm="none")) == 0
    output = capsys.readouterr().out
    assert "Command:" in output
    assert "Starting tracker" not in output
    assert "Tracker exited" not in output


@pytest.mark.parametrize("action", ["gui", "firmware", "export", "demo"])
def test_non_tracking_actions_reject_ignored_runtime_flags(launcher, action, monkeypatch):
    # A missing parser guard must never run the real GUI, firmware or exporter.
    for method in ("gui", "firmware", "export"):
        monkeypatch.setattr(launcher.Launcher, method, lambda *_args, **_kwargs: 0)
    operation = {"firmware": ["build"], "export": ["human"]}.get(action, [])
    with pytest.raises(SystemExit) as result:
        launcher.main([action, *operation, "--no-comm"])
    assert result.value.code == 2


def test_export_refuses_to_replace_a_custom_model_with_the_default(app, launcher, monkeypatch):
    app.config_path.write_text("models:\n  person_model: models/custom.pt\n", encoding="utf-8")
    monkeypatch.setattr(app, "gpu_check", lambda: pytest.fail("must reject before starting GPU"))
    with pytest.raises(launcher.LauncherError, match="custom"):
        app.export("human")


def test_missing_or_incompatible_engine_fails_without_implicit_export(app, monkeypatch):
    monkeypatch.setattr(app, "gpu_check", lambda: 0)
    monkeypatch.setattr(app, "export", lambda _: pytest.fail("export needs an explicit action"))
    assert not app.ensure_engine(app.load_config(), "human")
    path = app.engine_path(app.load_config(), "human")
    path.parent.mkdir()
    path.touch()
    monkeypatch.setattr(app, "run", lambda *_args, **_kwargs: 1)
    assert not app.ensure_engine(app.load_config(), "human")


@pytest.mark.parametrize(("target", "keypoints"), [("human", "17"), ("dog", "24")])
def test_existing_engine_uses_real_manifest_aware_preflight(app, monkeypatch, target, keypoints):
    path = app.engine_path(app.load_config(), target)
    path.parent.mkdir()
    path.touch()
    calls = []
    monkeypatch.setattr(app, "gpu_check", lambda: 0)
    monkeypatch.setattr(app, "run", lambda command: calls.append(command) or 0)
    assert app.ensure_engine(app.load_config(), target)
    assert calls[0][-2:] == [str(path), keypoints]
    assert "validate_tensorrt_engine_compatibility" in calls[0][-3]
    assert "expected_num_keypoints" in calls[0][-3]


@pytest.mark.parametrize(
    "waiting",
    [
        ("interrupt", 0),
        ("interrupt", "interrupt", "interrupt", 0),
        ("interrupt", "timeout", "timeout", 0),
    ],
)
def test_child_interrupt_cleanup_escalates_without_leaking(
    launcher, monkeypatch, tmp_path, waiting
):
    outcomes = iter(waiting)
    events = []

    class Child:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def wait(self, timeout=None):
            result = next(outcomes)
            if result == "interrupt":
                raise KeyboardInterrupt
            if result == "timeout":
                raise launcher.subprocess.TimeoutExpired("owned-child", timeout)
            events.append("reaped")
            return result

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")

    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *_args, **_kwargs: Child())
    assert launcher.run_command(["owned-child"], cwd=tmp_path) == 130
    assert events[-1] == "reaped"
    assert ("kill" in events) is (len(waiting) > 2)


def test_direct_action_eof_reports_that_the_action_did_not_run(launcher, monkeypatch):
    def closed_input(*_args, **_kwargs):
        raise EOFError

    monkeypatch.setattr(launcher.Launcher, "calibrate", closed_input)
    assert launcher.main(["calibrate"]) == 1


def test_launched_tools_disable_model_telemetry_and_dependency_auto_install(
    launcher, monkeypatch, tmp_path
):
    import sys

    monkeypatch.setenv("YOLO_OFFLINE", "false")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "true")
    output = tmp_path / "child-options.json"
    script = (
        "import json,os,sys;from pathlib import Path;"
        "Path(sys.argv[1]).write_text(json.dumps({k:os.getenv(k) for k in "
        "('YOLO_OFFLINE','YOLO_AUTOINSTALL','PLATFORMIO_CORE_DIR')}))"
    )
    assert (
        launcher.run_command(
            [sys.executable, "-c", script, str(output)],
            cwd=tmp_path,
            env={"PLATFORMIO_CORE_DIR": r"C:\PIO"},
        )
        == 0
    )
    assert json.loads(output.read_text()) == {
        "YOLO_OFFLINE": "true",
        "YOLO_AUTOINSTALL": "false",
        "PLATFORMIO_CORE_DIR": r"C:\PIO",
    }


def test_calibrate_runs_automatic_mode_without_asking_for_a_camera(app, launcher, monkeypatch):
    monkeypatch.setattr(launcher, "discover_ports", lambda: [port("COM9", 0x303A)])
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not prompt"))
    commands = []
    monkeypatch.setattr(app, "run", lambda command, **_: commands.append(command) or 0)
    assert app.calibrate() == 0 and app.calibrate("--manual") == 0
    automatic, manual = commands
    assert automatic[automatic.index("--port") + 1] == "COM9"
    assert automatic[automatic.index("--config") + 1] == str(app.config_path)
    assert "--manual" not in automatic and "--source" not in automatic
    assert manual[-1] == "--manual"


def test_first_gimbal_run_offers_calibration_once(app, launcher, monkeypatch):
    monkeypatch.setattr(launcher, "discover_ports", lambda: [port("COM9", 0x303A)])
    monkeypatch.setattr("builtins.input", lambda _: "")
    calls = []
    monkeypatch.setattr(app, "calibrate", lambda flag=None: calls.append(flag) or 0)
    options = launcher.LaunchOptions()
    app.offer_calibration(options)
    assert calls == [None]
    from src.rig_profile import profile_path, save_rig_profile

    save_rig_profile(profile_path(app.config_path), {"serial_port": "COM9"})
    app.offer_calibration(options)
    assert calls == [None]


def test_no_calibration_offer_without_a_gimbal_or_with_no_comm(app, launcher, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("must not prompt"))
    monkeypatch.setattr(launcher, "discover_ports", lambda: [])
    app.offer_calibration(launcher.LaunchOptions())
    monkeypatch.setattr(launcher, "discover_ports", lambda: [port("COM9", 0x303A)])
    app.offer_calibration(launcher.LaunchOptions(comm="none"))


def test_declined_calibration_keeps_config_values(app, launcher, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "discover_ports", lambda: [port("COM9", 0x303A)])
    monkeypatch.setattr("builtins.input", lambda _: "n")
    monkeypatch.setattr(app, "calibrate", lambda flag=None: pytest.fail("declined"))
    app.offer_calibration(launcher.LaunchOptions())
    assert "Skipped" in capsys.readouterr().out
