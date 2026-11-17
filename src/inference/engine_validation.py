from __future__ import annotations

from pathlib import Path

from src.inference.engine_format import read_serialized_engine
from src.inference.engine_manifest import validate_engine_manifest


def _read_serialized_engine(engine_path: Path) -> bytes:
    return read_serialized_engine(engine_path)


def validate_tensorrt_engine_compatibility(
    engine_path: Path, expected_num_keypoints: int | None = None
) -> None:
    """Verify deserialization and optionally the production pose parser's layout.

    This intentionally stops after deserialization. Full ``TRTEngine`` startup
    allocates CUDA buffers and imports torch; the CLI preflight only needs the
    early incompatibility signal that catches wrong TensorRT/runtime versions.
    An expected keypoint count also checks tensor metadata without creating an
    execution context or allocating GPU buffers. Omit it for legacy callers.
    """
    validate_engine_manifest(engine_path)
    try:
        import tensorrt as trt
    except Exception as exc:  # pragma: no cover - depends on host environment
        raise RuntimeError(
            "TensorRT is not importable in the selected Python environment; "
            f"cannot validate engine {engine_path}."
        ) from exc

    trt_version = getattr(trt, "__version__", "unknown")
    try:
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(_read_serialized_engine(engine_path))
    except Exception as exc:
        raise RuntimeError(
            "Selected Python/TensorRT runtime cannot deserialize "
            f"{engine_path} (TensorRT {trt_version})."
        ) from exc

    if engine is None:
        raise RuntimeError(
            "Selected Python/TensorRT runtime cannot deserialize "
            f"{engine_path} (TensorRT {trt_version})."
        )

    if expected_num_keypoints is None:
        return
    try:
        outputs = [
            engine.get_tensor_name(index)
            for index in range(engine.num_io_tensors)
            if engine.get_tensor_mode(engine.get_tensor_name(index)) == trt.TensorIOMode.OUTPUT
        ]
        shapes = [tuple(int(dim) for dim in engine.get_tensor_shape(name)) for name in outputs]
    except Exception as exc:
        raise RuntimeError(
            f"Cannot inspect TensorRT output layout for {engine_path}; "
            f"expected a pose output with {expected_num_keypoints} keypoints."
        ) from exc
    if len(shapes) != 1:
        raise RuntimeError(
            f"TensorRT engine {engine_path} must have exactly one output for the pose parser; "
            f"found {len(shapes)} outputs for {expected_num_keypoints} keypoints."
        )
    shape = shapes[0]
    matrix_shape = shape[1:] if len(shape) == 3 and shape[0] == 1 else shape
    attrs = (5 + 3 * expected_num_keypoints, 6 + 3 * expected_num_keypoints)
    if (
        len(matrix_shape) != 2
        or any(dim < 0 for dim in matrix_shape)
        or not any(dim in attrs for dim in matrix_shape)
    ):
        raise RuntimeError(
            f"TensorRT engine {engine_path} output shape {shape} is incompatible with "
            f"{expected_num_keypoints} keypoints. Expected a 2D or single-batch 3D output "
            f"with attribute dimension {attrs[0]} (raw) or {attrs[1]} (NMS). "
            "Export matching pose weights for the selected target."
        )
