"""Local provenance for machine-specific TensorRT artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
import tempfile
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def export_environment() -> dict[str, Any]:
    packages = {}
    for name in ("ultralytics", "torch", "tensorrt-cu13", "tensorrt-cu12", "cuda-python"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    result: dict[str, Any] = {"python": platform.python_version(), "packages": packages}
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        result["gpu_driver_inventory"] = probe.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        result["gpu_driver_inventory"] = None
    return result


def write_engine_manifest(
    engine_path: Path,
    model_path: Path,
    *,
    target: str,
    input_shape: tuple[int, ...],
    precision: str,
    export_arguments: dict[str, Any],
    environment: dict[str, Any] | None = None,
) -> Path:
    destination = engine_path.with_suffix(engine_path.suffix + ".json")
    data = {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "engine_sha256": file_sha256(engine_path),
        "model_file": model_path.name,
        "model_sha256": file_sha256(model_path),
        "target": target,
        "input_shape": input_shape,
        "precision": precision,
        "export_arguments": export_arguments,
        "environment": export_environment() if environment is None else environment,
    }
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".tmp", dir=destination.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump(data, output, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def validate_engine_manifest(engine_path: Path) -> dict[str, Any] | None:
    manifest = engine_path.with_suffix(engine_path.suffix + ".json")
    if not manifest.exists():
        LOGGER.warning("Legacy engine has no provenance manifest: %s", engine_path)
        return None
    if manifest.stat().st_size > 1024 * 1024:
        raise ValueError(f"Engine manifest is too large: {manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"Unsupported engine manifest: {manifest}")
    if data.get("engine_sha256") != file_sha256(engine_path):
        raise ValueError(f"Engine hash does not match provenance manifest: {engine_path}")
    return data
