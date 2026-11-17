"""Versioned local calibration mirrors, compatible with legacy flat JSON."""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_NUMERIC_KEYS = (
    "center_pan_offset_deg",
    "center_tilt_offset_deg",
    "laser_pan_offset_deg",
    "laser_tilt_offset_deg",
    "pan_min_deg",
    "pan_max_deg",
    "tilt_min_deg",
    "tilt_max_deg",
)


def _validate(data: dict[str, Any]) -> None:
    if data.get("schema_version", 1) != 1:
        raise ValueError("Unsupported calibration schema_version")
    for key in _NUMERIC_KEYS:
        if key in data:
            value = data[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid calibration {key}; expected a finite number")
    for axis in ("pan", "tilt"):
        low, high = f"{axis}_min_deg", f"{axis}_max_deg"
        if low in data and high in data and data[low] >= data[high]:
            raise ValueError(f"Invalid calibration {low}; expected less than {high}")
    provenance = data.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("Invalid calibration provenance; expected an object")
    for section in ("geometry", "firmware_calibration_geometry"):
        geometry = provenance.get(section, {})
        if not isinstance(geometry, dict):
            raise ValueError(f"Invalid calibration {section}; expected an object")
        for key in ("hfov_deg", "source_width", "source_height"):
            if key in geometry:
                value = geometry[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid calibration {section}.{key}")
        if "hfov_deg" in geometry and geometry["hfov_deg"] >= 180:
            raise ValueError(f"Invalid calibration {section}.hfov_deg")


def load_record(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Calibration record is too large")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Calibration record must be an object")
    _validate(data)
    return data


def update_record(
    path: Path,
    values: dict[str, Any],
    *,
    source: str,
    geometry: dict[str, Any] | None = None,
    hardware_id: str | None = None,
) -> None:
    """Atomically merge a host correction or an acknowledged firmware trim mirror.

    Center offsets describe firmware NVS and are never a second host correction.
    Unknown legacy keys are retained. Malformed existing records are not replaced.
    """
    if source not in ("host_boresight", "firmware_nvs_confirmed"):
        raise ValueError(f"Unknown calibration source: {source}")
    data = load_record(path)
    data.update(values)
    data["schema_version"] = 1
    provenance = dict(data.get("provenance", {}))
    provenance.setdefault("center_offsets", "legacy_local_mirror")
    provenance.setdefault("boresight", "host")
    if source == "firmware_nvs_confirmed":
        provenance["center_offsets"] = source
        provenance["firmware_confirmed_utc"] = datetime.now(UTC).isoformat()
    if geometry is not None:
        section = "geometry" if source == "host_boresight" else "firmware_calibration_geometry"
        provenance[section] = dict(geometry)
    if hardware_id is not None:
        provenance["hardware_id"] = hardware_id
    else:
        provenance.setdefault("hardware_id", None)
    data["provenance"] = provenance
    data["updated_utc"] = datetime.now(UTC).isoformat()
    _validate(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump(data, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def check_geometry(record: dict[str, Any], expected: dict[str, Any]) -> tuple[str, ...]:
    """Return incompatible known fields; legacy unknown fields remain unknown."""
    stored = record.get("provenance", {}).get("geometry", {})
    mismatches = []
    for key, actual in expected.items():
        if key not in stored or actual is None:
            continue
        previous = stored[key]
        equal = (
            math.isclose(previous, actual, rel_tol=1e-6, abs_tol=1e-6)
            if type(previous) in (int, float) and type(actual) in (int, float)
            else previous == actual
        )
        if not equal:
            mismatches.append(key)
    return tuple(mismatches)
