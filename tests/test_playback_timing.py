import json

import pytest

from src.output.playback_timing import PlaybackTiming


@pytest.mark.parametrize("warmup_arrivals", [[], [0, 999_999_999]])
def test_partial_run_without_steady_state(tmp_path, warmup_arrivals):
    timing = PlaybackTiming(tmp_path)
    for frame_id, now_ns in enumerate(warmup_arrivals):
        timing.observe(frame_id, now_ns)
    timing.write_summary()

    assert not (tmp_path / "playback.ready").exists()
    summary = json.loads((tmp_path / "playback_timing.json").read_text())
    assert summary["warmup_messages"] == len(warmup_arrivals)
    assert summary["message_count"] == summary["arrival_interval_count"] == 0
    assert summary["first_frame_id"] is summary["last_frame_id"] is None
    assert summary["measured_elapsed_s"] is summary["arrival_p50_ms"] is None


def test_first_measured_delivery_marks_ready_and_excludes_warmup(tmp_path):
    timing = PlaybackTiming(tmp_path)
    start = 9_500_000_000
    timing.observe(80, start)
    timing.observe(81, start + 999_999_999)
    assert not (tmp_path / "playback.ready").exists()
    timing.observe(100, start + 1_000_000_000)
    assert (tmp_path / "playback.ready").is_file()
    for frame_id, offset_ms in [(104, 10), (100, 30), (102, 60), (105, 100)]:
        timing.observe(frame_id, start + 1_000_000_000 + offset_ms * 1_000_000)
    timing.write_summary()

    summary = json.loads((tmp_path / "playback_timing.json").read_text())
    assert summary["warmup_seconds"] == 1
    assert summary["warmup_messages"] == 2
    assert summary["message_count"] == 5
    assert summary["measured_elapsed_s"] == 0.1
    assert (summary["first_frame_id"], summary["last_frame_id"]) == (100, 105)
    assert summary["unique_frame_ids"] == 4
    assert summary["duplicate_frame_ids"] == 1
    assert summary["skipped_frame_ids"] == 2
    assert summary["arrival_interval_count"] == summary["arrival_window_samples"] == 4
    assert summary["arrival_p50_ms"] == 20
    assert summary["arrival_p95_ms"] is summary["arrival_p99_ms"] is None


def test_percentiles_use_the_latest_window_while_totals_cover_the_whole_run(tmp_path):
    timing = PlaybackTiming(tmp_path)
    timing.observe(0, 0)
    now_ns = 1_000_000_000
    timing.observe(1, now_ns)
    for frame_id in range(2, 514):
        now_ns += 90_000_000 if frame_id < 258 else 2_000_000
        timing.observe(frame_id, now_ns)
    timing.write_summary()

    summary = json.loads((tmp_path / "playback_timing.json").read_text())
    assert summary["message_count"] == summary["unique_frame_ids"] == 513
    assert summary["arrival_interval_count"] == 512
    assert summary["arrival_window_samples"] == summary["arrival_window_size"] == 256
    assert summary["arrival_p50_ms"] == summary["arrival_p95_ms"] == summary["arrival_p99_ms"] == 2
