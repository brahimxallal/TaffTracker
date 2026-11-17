from __future__ import annotations

import json

import pytest

from src.inference.engine_validation import _read_serialized_engine


def test_raw_engine_is_not_interpreted_as_a_metadata_allocation(tmp_path):
    path = tmp_path / "raw.engine"
    data = b"\xff\xff\xff\xffRAW_PLAN"
    path.write_bytes(data)
    assert _read_serialized_engine(path) == data


def test_ultralytics_envelope_returns_only_the_plan(tmp_path):
    metadata = json.dumps({"imgsz": [640, 640]}).encode()
    path = tmp_path / "wrapped.engine"
    path.write_bytes(len(metadata).to_bytes(4, "little") + metadata + b"PLAN")
    assert _read_serialized_engine(path) == b"PLAN"


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x01\x00",
        (100).to_bytes(4, "little") + b'{"truncated":',
        (5).to_bytes(4, "little") + b"{bad}" + b"PLAN",
        (2).to_bytes(4, "little") + b"[]" + b"PLAN",
        (2).to_bytes(4, "little") + b"{}",
        (2**31).to_bytes(4, "little") + b'{"huge":true}PLAN',
    ],
)
def test_malformed_or_truncated_envelope_fails_before_deserialization(tmp_path, data):
    path = tmp_path / "bad.engine"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        _read_serialized_engine(path)
