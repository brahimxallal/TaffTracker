from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from src.inference.engine_validation import validate_tensorrt_engine_compatibility


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    tensors = {"images": ("input", (1, 3, 640, 640)), "poses": ("output", (1, 300, 78))}

    class Engine:
        @property
        def num_io_tensors(self):
            return len(tensors)

        def get_tensor_name(self, index):
            return tuple(tensors)[index]

        def get_tensor_mode(self, name):
            return tensors[name][0]

        def get_tensor_shape(self, name):
            return tensors[name][1]

        def create_execution_context(self):
            pytest.fail("Preflight must not create a GPU execution context")

    class Logger:
        WARNING = 1

        def __init__(self, severity):
            pass

    engine = Engine()
    fake_trt = ModuleType("tensorrt")
    fake_trt.__version__ = "synthetic"
    fake_trt.Logger = Logger
    fake_trt.TensorIOMode = SimpleNamespace(INPUT="input", OUTPUT="output")
    fake_trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda data: engine)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    path = tmp_path / "synthetic.engine"
    path.write_bytes(b"\xff\xff\xff\xffSYNTHETIC_PLAN")
    return path, tensors, fake_trt


@pytest.mark.parametrize("count", [17, 24])
@pytest.mark.parametrize("base", [5, 6])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_pose_output_layouts_match_production_parser(runtime, count, base, batched, transposed):
    path, tensors, _ = runtime
    shape = (base + 3 * count, 300) if transposed else (300, base + 3 * count)
    tensors["poses"] = ("output", (1, *shape) if batched else shape)
    validate_tensorrt_engine_compatibility(path, expected_num_keypoints=count)


@pytest.mark.parametrize(
    "shape",
    [(1, 300, 57), (1, 56, 8400), (2, 300, 78), (1, 1, 300, 78), (78,), (1, -1, 78)],
)
def test_wrong_keypoint_or_unresolved_output_layout_fails_preflight(runtime, shape):
    path, tensors, _ = runtime
    tensors["poses"] = ("output", shape)
    with pytest.raises(RuntimeError, match="24 keypoints"):
        validate_tensorrt_engine_compatibility(path, expected_num_keypoints=24)


@pytest.mark.parametrize("extra_output", [False, True])
def test_production_parser_requires_exactly_one_output(runtime, extra_output):
    path, tensors, _ = runtime
    if extra_output:
        tensors["other"] = ("output", (1, 300, 78))
    else:
        tensors.pop("poses")
    with pytest.raises(RuntimeError, match="one output"):
        validate_tensorrt_engine_compatibility(path, expected_num_keypoints=24)


def test_empty_detection_axis_remains_a_supported_parser_layout(runtime):
    path, tensors, _ = runtime
    tensors["poses"] = ("output", (0, 78))
    validate_tensorrt_engine_compatibility(path, expected_num_keypoints=24)


def test_omitted_expected_count_preserves_deserialization_only_validation(runtime):
    path, _, trt = runtime
    trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda data: object())
    validate_tensorrt_engine_compatibility(path)
