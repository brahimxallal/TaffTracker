from __future__ import annotations

import hashlib
import json

import pytest


def test_manifest_records_exact_artifacts_and_export_arguments(tmp_path):
    from src.inference.engine_manifest import write_engine_manifest

    model = tmp_path / "model.pt"
    engine = tmp_path / "model.engine"
    model.write_bytes(b"model-data")
    engine.write_bytes(b"engine-data")
    path = write_engine_manifest(
        engine,
        model,
        target="human",
        input_shape=(1, 3, 640, 640),
        precision="fp16",
        export_arguments={"half": True, "dynamic": False},
        environment={"gpu": "synthetic", "driver": "test"},
    )
    data = json.loads(path.read_text())
    assert data["schema_version"] == 1
    assert data["engine_sha256"] == hashlib.sha256(b"engine-data").hexdigest()
    # The sidecar follows the engine; no embedded filename becomes stale on move.
    assert "engine_file" not in data
    assert data["model_sha256"] == hashlib.sha256(b"model-data").hexdigest()
    assert data["input_shape"] == [1, 3, 640, 640]
    assert data["target"] == "human"
    assert data["export_arguments"] == {"half": True, "dynamic": False}
    assert data["environment"]["gpu"] == "synthetic"


def test_manifest_rejects_modified_engine_but_allows_legacy_absence(tmp_path):
    from src.inference.engine_manifest import validate_engine_manifest, write_engine_manifest

    model = tmp_path / "model.pt"
    engine = tmp_path / "model.engine"
    model.write_bytes(b"model")
    engine.write_bytes(b"original")
    assert validate_engine_manifest(engine) is None
    write_engine_manifest(
        engine,
        model,
        target="human",
        input_shape=(1, 3, 640, 640),
        precision="fp16",
        export_arguments={},
        environment={},
    )
    assert validate_engine_manifest(engine)["precision"] == "fp16"
    engine.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        validate_engine_manifest(engine)


def test_failed_manifest_write_preserves_previous_record(tmp_path, monkeypatch):
    from src.inference import engine_manifest

    model = tmp_path / "model.pt"
    engine = tmp_path / "model.engine"
    model.write_bytes(b"model")
    engine.write_bytes(b"engine")
    destination = engine.with_suffix(".engine.json")
    destination.write_text("previous")

    def fail(source, target):
        raise OSError("replace failed")

    monkeypatch.setattr(engine_manifest.os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        engine_manifest.write_engine_manifest(
            engine,
            model,
            target="human",
            input_shape=(1, 3, 640, 640),
            precision="fp16",
            export_arguments={},
            environment={},
        )
    assert destination.read_text() == "previous"
    assert not list(tmp_path.glob("*.tmp"))
