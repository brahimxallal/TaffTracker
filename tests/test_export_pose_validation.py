from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def exporter(monkeypatch):
    ultralytics = ModuleType("ultralytics")
    ultralytics.YOLO = lambda path: None
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    path = Path(__file__).resolve().parents[1] / "scripts/export_engines.py"
    spec = importlib.util.spec_from_file_location("pose_export_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("target", "shape"),
    [("dog", (17, 3)), ("human", (24, 3)), ("dog", (24, 2)), ("dog", None)],
)
def test_incompatible_pose_weights_fail_before_export(exporter, monkeypatch, target, shape):
    calls = []
    head = SimpleNamespace() if shape is None else SimpleNamespace(kpt_shape=shape)
    model = SimpleNamespace(
        model=SimpleNamespace(model=[head]),
        export=lambda **kwargs: calls.append("export") or "synthetic.engine",
    )
    monkeypatch.setattr(exporter, "YOLO", lambda path: model)
    monkeypatch.setattr(
        exporter, "write_engine_manifest", lambda *a, **kw: calls.append("manifest")
    )

    with pytest.raises(ValueError, match=rf"{target}.*keypoint"):
        exporter.export_model(Path("synthetic.pt"), 640, "0", target=target)
    assert calls == []


@pytest.mark.parametrize(("target", "shape"), [("human", (17, 3)), ("dog", [24, 3])])
def test_matching_pose_weights_keep_export_and_manifest_contract(
    exporter, monkeypatch, target, shape
):
    calls = []
    engine = Path("synthetic.engine")
    model = SimpleNamespace(
        model=SimpleNamespace(model=[SimpleNamespace(kpt_shape=shape)]),
        export=lambda **kwargs: calls.append(kwargs) or engine,
    )
    monkeypatch.setattr(exporter, "YOLO", lambda path: model)
    monkeypatch.setattr(
        exporter, "write_engine_manifest", lambda *args, **kwargs: calls.append(kwargs)
    )

    assert exporter.export_model(Path("synthetic.pt"), 320, "0", target=target) == engine
    assert calls[0]["format"] == "engine"
    assert calls[0]["imgsz"] == 320
    assert calls[0]["nms"] is True
    assert calls[1]["target"] == target


def test_unspecified_target_keeps_legacy_models_without_pose_metadata(exporter, monkeypatch):
    model = SimpleNamespace(export=lambda **kwargs: "synthetic.engine")
    monkeypatch.setattr(exporter, "YOLO", lambda path: model)
    monkeypatch.setattr(exporter, "write_engine_manifest", lambda *args, **kwargs: None)

    assert exporter.export_model(Path("synthetic.pt"), 640, "0") == Path("synthetic.engine")
