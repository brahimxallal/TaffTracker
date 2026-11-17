from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from src.inference import trt_engine as module


@pytest.fixture(autouse=True)
def isolated_hardware_modules(monkeypatch):
    # Dynamic attributes on a shared MagicMock can be deleted by monkeypatch
    # teardown. Keep fault-injection doubles local to each lifecycle test.
    monkeypatch.setattr(module, "trt", MagicMock())
    monkeypatch.setattr(module, "cudart", MagicMock())


def _empty_engine():
    engine = object.__new__(module.TRTEngine)
    engine._bindings = {}
    engine._stream = 11
    engine._cuda_graph = None
    engine._cuda_graph_exec = None
    engine._closed = False
    engine._device_ptrs = []
    engine._host_ptrs = []
    return engine


def test_partial_initialization_releases_stream(monkeypatch, tmp_path):
    path = tmp_path / "model.engine"
    path.write_bytes(b"RAW_PLAN")
    context = Mock()
    raw_engine = SimpleNamespace(create_execution_context=lambda: context)
    monkeypatch.setattr(
        module.trt,
        "Runtime",
        lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda data: raw_engine),
    )
    monkeypatch.setattr(module.TRTEngine, "_resolve_input_name", lambda self: "images")
    monkeypatch.setattr(module.TRTEngine, "_set_input_shape", lambda self, shape: None)

    def fail(self):
        raise RuntimeError("allocation failed")

    monkeypatch.setattr(module.TRTEngine, "_allocate_bindings", fail)
    monkeypatch.setattr(module.cudart, "cudaStreamCreate", lambda: (0, 11))
    destroyed = Mock(return_value=(0,))
    monkeypatch.setattr(module.cudart, "cudaStreamDestroy", destroyed)
    monkeypatch.setattr(module.cudart, "cudaStreamSynchronize", lambda stream: (0,))
    with pytest.raises(RuntimeError, match="allocation failed"):
        module.TRTEngine(path)
    destroyed.assert_called_once_with(11)


def test_close_twice_destroys_resources_once(monkeypatch):
    engine = _empty_engine()
    destroyed = Mock(return_value=(0,))
    monkeypatch.setattr(module.cudart, "cudaStreamDestroy", destroyed)
    monkeypatch.setattr(module.cudart, "cudaStreamSynchronize", lambda stream: (0,))
    engine.close()
    engine.close()
    destroyed.assert_called_once_with(11)


def test_cleanup_continues_after_a_resource_release_fails(monkeypatch):
    engine = _empty_engine()
    engine._device_ptrs = [21]
    engine._host_ptrs = [31]
    monkeypatch.setattr(module.cudart, "cudaStreamSynchronize", lambda stream: (0,))
    monkeypatch.setattr(module.cudart, "cudaFree", lambda ptr: (1,))
    host_free = Mock(return_value=(0,))
    destroy = Mock(return_value=(0,))
    monkeypatch.setattr(module.cudart, "cudaFreeHost", host_free)
    monkeypatch.setattr(module.cudart, "cudaStreamDestroy", destroy)
    with pytest.raises(RuntimeError, match="cudaFree"):
        engine.close()
    host_free.assert_called_once_with(31)
    destroy.assert_called_once_with(11)
    engine.close()


@pytest.mark.parametrize("frame", [np.zeros((2, 2, 3), np.float32), np.zeros((3, 2, 3), np.uint8)])
def test_input_validation_precedes_any_cuda_copy(frame):
    engine = _empty_engine()
    engine._input_name = "images"
    engine._bindings = {"images": SimpleNamespace(shape=(1, 3, 2, 2), dtype=np.dtype("float32"))}
    with pytest.raises(ValueError, match="frame"):
        engine.infer(frame)


def test_failed_capture_is_ended_before_eager_fallback(monkeypatch):
    engine = _empty_engine()
    engine._use_cuda_graph = True
    monkeypatch.setattr(module.cudart, "cudaStreamBeginCapture", lambda *args: (0,))
    ended = Mock(return_value=(0, 41))
    destroyed = Mock(return_value=(0,))
    monkeypatch.setattr(module.cudart, "cudaStreamEndCapture", ended)
    monkeypatch.setattr(module.cudart, "cudaGraphDestroy", destroyed)
    engine._execute_inference_and_d2h = Mock(side_effect=RuntimeError("execute failed"))
    engine._capture_cuda_graph()
    ended.assert_called_once_with(11)
    destroyed.assert_called_once_with(41)
    assert not engine._use_cuda_graph
