from __future__ import annotations

from pathlib import Path

from src.inference.engine_format import read_serialized_engine
from src.inference.engine_manifest import validate_engine_manifest


def _read_serialized_engine(engine_path: Path) -> bytes:
    return read_serialized_engine(engine_path)


def validate_tensorrt_engine_compatibility(engine_path: Path) -> None:
    """Verify the selected TensorRT runtime can deserialize an engine file.

    This intentionally stops after deserialization. Full ``TRTEngine`` startup
    allocates CUDA buffers and imports torch; the CLI preflight only needs the
    early incompatibility signal that catches wrong TensorRT/runtime versions.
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
