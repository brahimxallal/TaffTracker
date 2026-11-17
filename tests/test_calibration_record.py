from __future__ import annotations

import json

import pytest


def test_legacy_record_is_preserved_and_versioned_on_write(tmp_path):
    from src.calibration.record import load_record, update_record

    path = tmp_path / "servo_limits.json"
    path.write_text(
        json.dumps({"pan_min_deg": -90, "custom": "keep", "center_pan_offset_deg": 2.0})
    )
    update_record(path, {"laser_pan_offset_deg": 0.0}, source="host_boresight")
    result = load_record(path)
    assert result["schema_version"] == 1
    assert result["center_pan_offset_deg"] == 2.0
    assert result["pan_min_deg"] == -90
    assert result["custom"] == "keep"
    assert result["laser_pan_offset_deg"] == 0.0
    assert result["provenance"]["center_offsets"] == "legacy_local_mirror"
    assert result["provenance"]["boresight"] == "host"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "false"])
def test_record_rejects_nonfinite_or_nonnumeric_offsets(tmp_path, value):
    from src.calibration.record import update_record

    with pytest.raises(ValueError, match="laser_pan_offset_deg"):
        update_record(
            tmp_path / "record.json", {"laser_pan_offset_deg": value}, source="host_boresight"
        )


def test_atomic_failure_keeps_previous_calibration(tmp_path, monkeypatch):
    from src.calibration import record

    path = tmp_path / "record.json"
    path.write_text('{"pan_min_deg": -90}')
    original = path.read_bytes()

    def fail(source, destination):
        raise OSError("atomic replacement failed")

    monkeypatch.setattr(record.os, "replace", fail)
    with pytest.raises(OSError):
        record.update_record(path, {"laser_pan_offset_deg": 1.0}, source="host_boresight")
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_geometry_mismatch_is_explicit(tmp_path):
    from src.calibration.record import check_geometry, load_record, update_record

    path = tmp_path / "record.json"
    geometry = {
        "hfov_deg": 90.0,
        "orientation": "landscape_native",
        "source_width": 640,
        "source_height": 480,
    }
    update_record(path, {}, source="host_boresight", geometry=geometry)
    loaded = load_record(path)
    assert check_geometry(loaded, {"hfov_deg": 90.0}) == ()
    assert check_geometry(loaded, {"hfov_deg": 60.0}) == ("hfov_deg",)
    assert loaded["provenance"]["center_offsets"] == "legacy_local_mirror"


def test_confirming_firmware_trim_does_not_revalidate_old_host_boresight(tmp_path):
    from src.calibration.record import check_geometry, load_record, update_record

    path = tmp_path / "record.json"
    update_record(
        path, {"laser_pan_offset_deg": 1.0}, source="host_boresight", geometry={"hfov_deg": 90.0}
    )
    update_record(
        path,
        {"center_pan_offset_deg": 2.0},
        source="firmware_nvs_confirmed",
        geometry={"hfov_deg": 60.0},
    )
    record = load_record(path)
    assert check_geometry(record, {"hfov_deg": 60.0}) == ("hfov_deg",)
    assert record["provenance"]["center_offsets"] == "firmware_nvs_confirmed"


def test_saved_zero_boresight_overrides_inline_value(tmp_path):
    from src.config import RuntimePaths
    from src.config_loader import _build_laser_boresight

    directory = tmp_path / "calibration_data"
    directory.mkdir()
    (directory / "servo_limits.json").write_text(
        '{"laser_pan_offset_deg": 0.0, "laser_tilt_offset_deg": 0.0}'
    )
    result = _build_laser_boresight(
        {"source": "auto", "pan_offset_deg": 2.0}, RuntimePaths(calibration_dir=directory)
    )
    assert result.pan_offset_deg == 0.0


@pytest.mark.parametrize(
    "yaml_text", ["camera:\n  fov: false\n", "gimbal:\n  invert_pan: 'false'\n"]
)
def test_calibration_tool_uses_strict_config_values(tmp_path, monkeypatch, yaml_text):
    from scripts import calibrate

    config = tmp_path / "config.yaml"
    config.write_text(yaml_text)
    monkeypatch.setattr(calibrate, "CONFIG_PATH", config)
    with pytest.raises(ValueError):
        calibrate.load_config_values()
