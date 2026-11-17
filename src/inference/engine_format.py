"""Read raw TensorRT plans and bounded Ultralytics JSON envelopes."""

from __future__ import annotations

import json
from pathlib import Path

MAX_METADATA_BYTES = 1024 * 1024


def read_serialized_engine(engine_path: str | Path) -> bytes:
    """Strip a valid metadata envelope; reject recognizable damaged envelopes.

    Raw plans have no metadata length. A small prefix or a JSON opening after
    the prefix identifies an envelope; other binary prefixes remain raw. The
    TensorRT deserializer remains the authority on the serialized plan itself.
    """
    path = Path(engine_path)
    with path.open("rb") as source:
        prefix = source.read(4)
        if len(prefix) != 4:
            raise ValueError(f"Truncated TensorRT engine: {path}")
        length = int.from_bytes(prefix, "little")
        opening = source.read(32).lstrip()[:1]
        envelope = length <= MAX_METADATA_BYTES or opening in (b"{", b"[")
        if not envelope:
            source.seek(0)
            return source.read()
        if not 2 <= length <= MAX_METADATA_BYTES:
            raise ValueError(f"Invalid TensorRT metadata length {length}: {path}")
        if length >= path.stat().st_size - 4:
            raise ValueError(f"Truncated TensorRT metadata or missing plan: {path}")
        source.seek(4)
        try:
            metadata = json.loads(source.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid TensorRT metadata JSON: {path}") from exc
        if not isinstance(metadata, dict):
            raise ValueError(f"TensorRT metadata must be an object: {path}")
        return source.read()
