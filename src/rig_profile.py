"""Measured rig settings that sit on top of ``config.yaml``.

Automatic calibration writes what it measured on this rig (camera FOV, servo
directions, the camera and serial port it used) to
``calibration_data/rig_profile.json`` next to the config file. Entry points
that start the real tracker load the YAML through :func:`load_runtime_yaml`,
so those values replace the shipped ones without anyone editing
``config.yaml``. Command-line arguments still win over both.

Delete the file to go back to the values in ``config.yaml``.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from copy import deepcopy
from math import isfinite
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

PROFILE_NAME = "rig_profile.json"
MAX_PROFILE_BYTES = 16_384

# profile key -> (yaml section or None for top level, yaml key, accepted types)
FIELDS: dict[str, tuple[str | None, str, tuple[type, ...]]] = {
    "camera_fov_deg": ("camera", "fov", (int, float)),
    "invert_pan": ("gimbal", "invert_pan", (bool,)),
    "invert_tilt": ("gimbal", "invert_tilt", (bool,)),
    "source": (None, "source", (str,)),
    "serial_port": ("comms", "serial_port", (str,)),
}
INFO_FIELDS = {"measured_at", "frame_width", "frame_height", "notes"}


def profile_path(config_path: Path) -> Path:
    return Path(config_path).resolve().parent / "calibration_data" / PROFILE_NAME


def _check(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("rig profile must be a JSON object")
    unknown = set(data) - set(FIELDS) - INFO_FIELDS
    if unknown:
        raise ValueError(f"rig profile has unsupported fields: {', '.join(sorted(unknown))}")
    for key, (_, _, types) in FIELDS.items():
        if key not in data:
            continue
        value = data[key]
        if type(value) not in types:
            raise ValueError(f"rig profile {key} has the wrong type")
        if key == "camera_fov_deg" and not (isfinite(value) and 0 < value < 180):
            raise ValueError("rig profile camera_fov_deg must be between 0 and 180")
        if isinstance(value, str) and (not value.strip() or any(c in value for c in "\x00\r\n")):
            raise ValueError(f"rig profile {key} must be one line of text")
    return data


def load_rig_profile(path: Path) -> dict[str, Any]:
    """Return the validated profile, or an empty dict when there is none."""
    try:
        if path.stat().st_size > MAX_PROFILE_BYTES:
            raise ValueError("rig profile is too large")
        return _check(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return {}


def save_rig_profile(path: Path, updates: dict[str, Any]) -> dict[str, Any]:
    """Merge ``updates`` into the profile and write it atomically."""
    try:
        current = load_rig_profile(path)
    except (OSError, ValueError, json.JSONDecodeError):
        current = {}
    merged = _check({**current, **updates, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".rig_profile.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(merged, handle, indent=2, allow_nan=False)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return merged


def apply_rig_profile(yaml_data: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``yaml_data`` with the measured values applied."""
    merged = deepcopy(yaml_data)
    for key, (section, yaml_key, _) in FIELDS.items():
        if key not in profile:
            continue
        if section is None:
            merged[yaml_key] = profile[key]
        else:
            block = merged.get(section)
            merged[section] = {**(block if isinstance(block, dict) else {}), yaml_key: profile[key]}
    return merged


def load_runtime_yaml(config_path: Path) -> dict[str, Any]:
    """Load ``config.yaml`` plus this rig's measured profile, if there is one."""
    from src.config_loader import load_yaml_config

    data = load_yaml_config(Path(config_path))
    path = profile_path(Path(config_path))
    try:
        profile = load_rig_profile(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.warning("Ignoring rig profile %s: %s", path, exc)
        return data
    if profile:
        applied = ", ".join(k for k in FIELDS if k in profile)
        LOGGER.info("Using measured rig settings from %s (%s)", path, applied)
    return apply_rig_profile(data, profile)
