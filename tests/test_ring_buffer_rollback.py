from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.shared import ring_buffer


def test_create_metadata_allocation_failure_releases_owned_data_segment(monkeypatch):
    data = MagicMock()
    monkeypatch.setattr(
        ring_buffer, "SharedMemory", MagicMock(side_effect=[data, OSError("metadata failed")])
    )
    with pytest.raises(OSError, match="metadata failed"):
        ring_buffer.SharedRingBuffer.create((8, 8, 3))
    data.close.assert_called_once()
    data.unlink.assert_called_once()


def test_attach_metadata_open_failure_closes_data_without_unlinking_owner(monkeypatch):
    data = MagicMock()
    monkeypatch.setattr(
        ring_buffer, "SharedMemory", MagicMock(side_effect=[data, OSError("metadata failed")])
    )
    layout = SimpleNamespace(data_name="owned-data", meta_name="owned-metadata")
    with pytest.raises(OSError, match="metadata failed"):
        ring_buffer.SharedRingBuffer.attach(layout, None)
    data.close.assert_called_once()
    data.unlink.assert_not_called()


def test_create_later_setup_failure_releases_both_owned_segments(monkeypatch):
    data, metadata = MagicMock(), MagicMock()
    monkeypatch.setattr(ring_buffer, "SharedMemory", MagicMock(side_effect=[data, metadata]))
    context = MagicMock()
    context.Lock.side_effect = RuntimeError("lock setup failed")
    with pytest.raises(RuntimeError, match="lock setup failed"):
        ring_buffer.SharedRingBuffer.create((8, 8, 3), context=context)
    for segment in (data, metadata):
        segment.close.assert_called_once()
        segment.unlink.assert_called_once()
