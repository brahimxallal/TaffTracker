from __future__ import annotations

import json
from queue import Queue

import pytest


def test_local_run_recorder_bounds_events_and_distinguishes_failed_runs(tmp_path):
    from src.shared.run_manifest import RunRecorder

    recorder = RunRecorder(tmp_path, config_hash="abc", queue_size=2, max_events=3)
    for i in range(100):
        recorder.emit("frame", frame_id=i, capture_age_ms=float(i))
    recorder.finish("failed", reason="process_failure")
    manifest = json.loads((recorder.run_dir / "manifest.json").read_text())
    events = (recorder.run_dir / "events.jsonl").read_text().splitlines()
    assert manifest["schema_version"] == 1
    assert manifest["status"] == "failed"
    assert manifest["events_dropped"] > 0
    assert len(events) <= 3
    assert manifest["clocks"]["frame_timestamp"] == "host_perf_counter_ns_read_complete"
    assert manifest["clocks"]["sensor_to_actuator"] == "unavailable"


def test_run_report_regenerates_clock_safe_json_csv_and_unknown_observations(tmp_path):
    from src.shared.run_manifest import RunRecorder
    from tools.diagnostics.run_report import write_report

    recorder = RunRecorder(tmp_path, config_hash="abc")
    recorder.emit(
        "frame",
        frame_id=1,
        capture_age_ms=10.0,
        detector_runs=1,
        processed_frames=1,
        producer_drops=2,
        consumer_skips=3,
    )
    recorder.emit(
        "frame",
        frame_id=2,
        capture_age_ms=30.0,
        detector_runs=1,
        processed_frames=2,
        producer_drops=2,
        consumer_skips=4,
    )
    recorder.emit("lock", track_id=1)
    recorder.finish("succeeded")
    report = write_report(recorder.run_dir)
    assert report["status"] == "succeeded"
    assert report["detector_duty"] == 0.5
    assert report["producer_drops"] == 2
    assert report["consumer_skips"] == 4
    assert report["capture_age_ms"]["p95"] == 30.0
    assert report["watchdog_observations"] is None
    assert report["event_counts"]["lock"] == 1
    first = (recorder.run_dir / "report.json").read_bytes()
    assert write_report(recorder.run_dir) == report
    assert (recorder.run_dir / "report.json").read_bytes() == first
    assert (recorder.run_dir / "report.csv").read_text().startswith("metric,value")


def test_manifest_rejects_arbitrary_string_metadata_and_raw_config(tmp_path):
    from src.shared.run_manifest import RunRecorder

    recorder = RunRecorder(tmp_path, config_hash="abc")
    with pytest.raises(ValueError, match="numeric"):
        recorder.emit("frame", source="http://user:password@device")
    recorder.finish("cancelled")


def test_put_latest_remains_bounded():
    from src.shared.telemetry import put_latest

    queue = Queue(maxsize=1)
    for i in range(10):
        put_latest(queue, i)
    assert queue.get_nowait() == 9


def test_run_recording_refuses_network_paths():
    from src.shared.run_manifest import RunRecorder

    with pytest.raises(ValueError, match="local"):
        RunRecorder("\\\\remote\\share", config_hash="abc")


def test_runtime_recording_keeps_source_clock_age_and_acquired_identity_changes():
    from types import SimpleNamespace

    from src.config import PipelineConfig
    from src.runtime.graph import RuntimeGraph

    graph = RuntimeGraph(PipelineConfig(mode="video", target="human", source="synthetic"))
    events = []
    graph._recorder = SimpleNamespace(emit=lambda kind, **kw: events.append((kind, kw)))
    telemetry = SimpleNamespace(
        frame_id=1,
        timestamp_ns=1_000,
        capture_age_ms=1.0,
        total_latency_ms=2.0,
        inference_ms=0.5,
        confidence=0.9,
        target_acquired=True,
        track_id=1,
        source_timestamp_ns=9_000,
        source_clock_domain="android_camera_sensor",
        measurement_age_ms=10.0,
        last_true_measurement_ns=500,
        prediction_std_px=3.0,
    )
    graph._latest_telemetry = telemetry
    graph._record_telemetry()
    telemetry.frame_id = 2
    telemetry.track_id = 2
    graph._record_telemetry()
    assert [kind for kind, _ in events].count("lock") == 2
    frame = events[0][1]
    assert frame["source_timestamp_ns"] == 9_000
    assert frame["source_clock_domain_id"] == 1
    assert frame["measurement_age_ms"] == 10.0
    for i in range(200):
        graph._last_errors.append(str(i))
    assert len(graph._last_errors) <= 64


def test_terminal_transport_snapshot_is_recorded_without_a_new_frame(tmp_path):
    from queue import Queue

    from src.config import PipelineConfig
    from src.runtime.graph import RuntimeGraph
    from src.shared.run_manifest import RunRecorder
    from src.shared.telemetry import TransportTelemetry
    from tools.diagnostics.run_report import write_report

    graph = RuntimeGraph(PipelineConfig(mode="video", target="human", source="synthetic"))
    graph._recorder = RunRecorder(tmp_path, config_hash="abc")
    graph._telemetry_queue = Queue(maxsize=1)
    graph._telemetry_queue.put(
        TransportTelemetry(
            host_timestamp_ns=10, reconnects=2, safe_stop_attempts=1, counters_final=True
        )
    )
    graph._drain_telemetry()
    graph._recorder.finish("succeeded")
    report = write_report(graph._recorder.run_dir)
    assert report["safe_stop_attempts"] == 1
    assert report["reconnects"] == 2
    assert report["transport_counters_final"] is True
    assert report["watchdog_observations"] is None


def test_report_keeps_final_safe_stop_unknown_without_terminal_delivery(tmp_path):
    from src.shared.run_manifest import RunRecorder
    from tools.diagnostics.run_report import write_report

    recorder = RunRecorder(tmp_path, config_hash="abc")
    recorder.emit("frame", safe_stops=0)
    recorder.finish("succeeded")
    report = write_report(recorder.run_dir)
    assert report["transport_counters_final"] is None
    assert report["safe_stop_attempts"] is None
    assert report["safe_stops"] is None
    assert report["observed_safe_stop_attempts"] == 0


def test_terminal_transport_observation_survives_a_full_event_budget(tmp_path):
    from src.shared.run_manifest import RunRecorder
    from tools.diagnostics.run_report import write_report

    recorder = RunRecorder(tmp_path, config_hash="abc", max_events=2, queue_size=1)
    for i in range(100):
        recorder.emit("frame", frame_id=i)
    recorder.emit("transport_snapshot", reconnects=2, safe_stops=1, transport_counters_final=True)
    recorder.finish("succeeded")
    assert len((recorder.run_dir / "events.jsonl").read_text().splitlines()) <= 2
    assert write_report(recorder.run_dir)["safe_stop_attempts"] == 1


def test_finish_serializes_with_an_inflight_accepted_event(tmp_path, monkeypatch):
    import threading

    from src.shared.run_manifest import RunRecorder

    recorder = RunRecorder(tmp_path, config_hash="abc")
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = recorder._queue.put_nowait

    def delayed(event):
        entered.set()
        assert release.wait(2.0)
        original(event)

    monkeypatch.setattr(recorder._queue, "put_nowait", delayed)
    producer = threading.Thread(target=lambda: recorder.emit("lock", track_id=1))
    finalizer = threading.Thread(target=lambda: (recorder.finish("succeeded"), finished.set()))
    producer.start()
    assert entered.wait(2.0)
    finalizer.start()
    try:
        assert not finished.wait(0.1)
    finally:
        release.set()
        producer.join(2.0)
        finalizer.join(2.0)
    assert finished.is_set()
    assert len((recorder.run_dir / "events.jsonl").read_text().splitlines()) == 1
