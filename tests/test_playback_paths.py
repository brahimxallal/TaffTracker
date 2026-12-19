import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from src.cli import build_config, parse_args, validate_environment
from src.config_loader import prepare_file_playback
from src.gui.runtime_session import load_runtime_config
from src.gui.view_model import apply_launch_settings, launch_settings_from_config


@pytest.fixture
def playback(tmp_path, monkeypatch):
    rig = tmp_path / "rig with spaces"
    caller = tmp_path / "caller"
    caller.mkdir()
    engine_dir = rig / "local engines"
    engine_dir.mkdir(parents=True)
    engine = engine_dir / "yolo26n-person-17pose.engine"
    engine.touch()
    (rig / "configured clip.mp4").touch()
    (caller / "selected clip.mp4").touch()
    path = rig / "config.local.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "mode": "video",
                "source": "configured clip.mp4",
                "comms": {"enabled": False},
                "models": {"engine_dir": "local engines", "dog_model": str(tmp_path / "dog.pt")},
                "camera": {"backend": "msmf", "source_backend": "phone_h264"},
                "phone_imu": {"enabled": True},
                "droidcam": {"remote_enabled": True},
                "runtime": {"log_file": str(tmp_path / "outside.log")},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(caller)
    return path, caller, engine


def cli_config(monkeypatch, path, *args):
    monkeypatch.setattr(sys, "argv", ["tracker", "--config", str(path), *map(str, args)])
    return build_config(parse_args())


def test_offline_cli_and_gui_resolve_assets_from_config(playback, monkeypatch):
    path, caller, engine = playback
    cli = cli_config(
        monkeypatch, path, "--mode", "video", "--no-comm", "--source", "selected clip.mp4"
    )
    gui = load_runtime_config(path)
    for config in (cli, gui):
        assert config.models.person_engine_path == engine
        assert config.models.person_model_path.parent == path.parent / "models"
        assert config.models.dog_model_path == caller.parent / "dog.pt"
        assert (
            config.paths.resolved_dog_pose_schema_path() == path.parent / "models" / "dog-pose.yaml"
        )
        assert (
            config.paths.resolve_path(config.paths.calibration_dir)
            == path.parent / "calibration_data"
        )
    assert Path(cli.source) == caller / "selected clip.mp4"
    assert Path(gui.source) == path.parent / "configured clip.mp4"
    monkeypatch.chdir(path.parent)
    assert cli_config(monkeypatch, path, "--mode", "video", "--no-comm").models == cli.models
    assert load_runtime_config(path).models == gui.models


def test_camera_configuration_keeps_existing_path_and_backend(playback, monkeypatch):
    path, caller, _ = playback
    cfg = cli_config(monkeypatch, path, "--mode", "camera", "--comm", "serial")
    assert cfg.paths.workspace_root == caller
    assert cfg.models.engine_dir == Path("local engines")
    assert cfg.camera.source_backend == "phone_h264"
    assert cfg.phone_imu.enabled and cfg.droidcam.remote_enabled


def test_gui_can_change_source_or_return_to_camera_mode(playback):
    path, caller, engine = playback
    editor = load_runtime_config(path, for_editing=True)
    settings = launch_settings_from_config(editor)
    selected = apply_launch_settings(editor, replace(settings, source="selected clip.mp4"))
    session = prepare_file_playback(selected, path.parent)
    assert session.models.person_engine_path == engine
    assert Path(session.source) == caller / "selected clip.mp4"
    assert session.camera.source_backend == "opencv" and not session.phone_imu.enabled

    selected = apply_launch_settings(editor, replace(settings, mode="camera", comms_enabled=True))
    camera = prepare_file_playback(selected, path.parent)
    assert camera.models.engine_dir == Path("local engines")
    assert camera.camera.source_backend == "phone_h264" and camera.phone_imu.enabled


@pytest.mark.parametrize(
    "flags", [[], ["--mode", "camera", "--no-comm"], ["--mode", "video"], ["--no-comm"]]
)
def test_run_dir_requires_explicit_video_and_no_comm(playback, monkeypatch, flags):
    path, _, _ = playback
    with pytest.raises(ValueError, match="--mode video --no-comm"):
        cli_config(monkeypatch, path, *flags, "--run-dir", "run")


def test_run_dir_redirects_configured_log_and_disables_hardware(playback, monkeypatch):
    path, caller, _ = playback
    cfg = cli_config(monkeypatch, path, "--mode", "video", "--no-comm", "--run-dir", "one run")
    assert cfg.paths.resolved_log_dir() == caller / "one run"
    assert cfg.flags.log_file == caller / "one run" / "tracker.log"
    assert cfg.camera.source_backend == "opencv" and cfg.camera.backend == "auto"
    assert not cfg.phone_imu.enabled and not cfg.droidcam.remote_enabled
    assert not cfg.phone_camera.start_app_on_open and not cfg.phone_camera.adb_reverse_enabled
    assert not cfg.comms.enabled


@pytest.mark.parametrize("source", ["0", "https://example.invalid/camera", ".", "missing.mp4"])
def test_run_dir_only_accepts_file_inputs(playback, monkeypatch, source):
    path, _, _ = playback
    with pytest.raises(ValueError, match="local video file"):
        cli_config(
            monkeypatch,
            path,
            "--mode",
            "video",
            "--no-comm",
            "--run-dir",
            "run",
            "--source",
            source,
        )


@pytest.mark.parametrize("failure", ["missing", "incompatible"])
def test_preflight_gives_local_target_export_command(playback, monkeypatch, failure):
    path, _, engine = playback
    cfg = cli_config(monkeypatch, path, "--mode", "video", "--no-comm")
    if failure == "missing":
        engine.unlink()
    else:
        import tensorrt as trt

        monkeypatch.setattr(trt, "Runtime", lambda logger: None)
    with pytest.raises((FileNotFoundError, RuntimeError)) as exc:
        validate_environment(cfg)
    message = str(exc.value)
    assert str(engine) in message
    assert "export_engines.py --target human" in message
    assert ".venv" not in message


def test_incompatible_int8_help_uses_offline_calibration_images(playback, monkeypatch):
    path, _, engine = playback
    config = cli_config(monkeypatch, path, "--mode", "video", "--no-comm")
    int8_engine = engine.with_stem(engine.stem + "-int8")
    int8_engine.touch()
    config = replace(config, models=replace(config.models, precision="int8"))
    import tensorrt as trt

    monkeypatch.setattr(trt, "Runtime", lambda logger: None)
    with pytest.raises(RuntimeError) as exc:
        validate_environment(config)
    assert str(int8_engine) in str(exc.value)
    assert "--precision int8 --calib-images" in str(exc.value)


def test_network_run_directory_is_rejected_before_config_io(playback, monkeypatch):
    path, _, _ = playback
    import src.cli as cli

    def unexpected_read(*args, **kwargs):
        pytest.fail("checked configuration before rejecting the remote run directory")

    monkeypatch.setattr(cli, "load_runtime_yaml", unexpected_read)
    with pytest.raises(ValueError, match="local"):
        cli_config(
            monkeypatch,
            path,
            "--mode",
            "video",
            "--no-comm",
            "--run-dir",
            r"\\host.invalid\share\run",
        )
