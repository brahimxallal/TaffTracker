from dataclasses import replace

import pytest

from src.config import Orientation
from src.config_loader import build_config_from_yaml
from src.gui.view_model import apply_launch_settings, launch_settings_from_config
from src.runtime.graph import RuntimeGraph


def calibrated_config(tmp_path, *, source="auto"):
    path = tmp_path / "calibration_data" / "servo_limits.json"
    path.parent.mkdir()
    path.write_text(
        '{"laser_pan_offset_deg":1.25,"laser_tilt_offset_deg":-0.5,'
        '"provenance":{"geometry":{"hfov_deg":90,"orientation":"landscape_native"}}}',
        encoding="utf-8",
    )
    return build_config_from_yaml(
        {
            "mode": "video",
            "source": "sample.avi",
            "camera": {"fov": 90, "width": 32, "height": 24},
            "comms": {"enabled": False},
            "laser_boresight": {"source": source, "pan_offset_deg": 0.25},
        },
        config_path=tmp_path / "config.yaml",
    )


@pytest.mark.parametrize("change", ["hfov_deg", "orientation"])
def test_final_start_rechecks_persisted_geometry_after_gui_change(tmp_path, change):
    config = calibrated_config(tmp_path)
    assert config.laser_boresight.pan_offset_deg == 1.25
    if change == "hfov_deg":
        settings = replace(launch_settings_from_config(config), camera_fov=60)
        config = apply_launch_settings(config, settings)
    else:
        config = replace(config, camera=replace(config.camera, orientation=Orientation.PORTRAIT))
    graph = RuntimeGraph(config, validate_on_start=False, process_factory=lambda _: [])
    try:
        with pytest.raises(ValueError, match=f"Calibration geometry differs for {change}"):
            graph.start()
        assert graph._ring_buffer is None
    finally:
        graph.close()


def test_final_start_honors_explicit_inline_boresight_override(tmp_path):
    config = calibrated_config(tmp_path, source="inline")
    assert config.laser_boresight.source == "inline"
    config = replace(config, camera=replace(config.camera, fov=60))
    graph = RuntimeGraph(config, validate_on_start=False, process_factory=lambda _: [])
    try:
        assert graph.start().running
        assert config.laser_boresight.pan_offset_deg == 0.25
    finally:
        graph.close()
