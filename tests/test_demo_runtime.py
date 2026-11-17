from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import replace
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import pytest

from src.config import CameraConfig, PipelineConfig, RuntimeFlags
from src.demo import (
    SyntheticCaptureSource,
    SyntheticPoseEngine,
    create_demo_processes,
    prepare_demo_config,
)
from src.runtime.graph import RuntimeGraph


def test_demo_configuration_forces_all_hardware_paths_off_and_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr("src.demo._DEMO_LOG_ROOT", tmp_path)
    config = PipelineConfig(mode="camera", target="dog", source="0")
    config = replace(
        config,
        camera=replace(config.camera, source_backend="scrcpy"),
        laser=replace(config.laser, enabled=True),
        relay=replace(config.relay, auto_fire_enabled=True),
        phone_imu=replace(config.phone_imu, enabled=True),
        flags=replace(config.flags, gpu_preprocess=True),
    )
    demo = prepare_demo_config(config)
    assert demo.mode == "video" and demo.target == "human" and demo.source == "software-demo"
    assert not demo.comms.enabled and not demo.laser.enabled and not demo.relay.auto_fire_enabled
    assert not demo.phone_imu.enabled and not demo.flags.gpu_preprocess
    assert demo.laser_boresight.source == "inline"
    assert demo.laser_boresight.pan_offset_deg == demo.laser_boresight.tilt_offset_deg == 0
    assert demo.camera.source_backend == "opencv" and demo.camera.fov is not None
    assert demo.paths.log_dir.parent == tmp_path
    assert demo.flags.log_file is None
    assert prepare_demo_config(demo) == demo
    assert config.comms.enabled and config.laser.enabled


def test_synthetic_detection_follows_pixels_and_bounded_source_stops():
    stop = mp.Event()
    source = SyntheticCaptureSource(CameraConfig(width=96, height=64, fps=60), stop)
    engine = SyntheticPoseEngine(None)
    try:
        ok, frame = source.read()
        assert ok and frame.shape == (64, 96, 3)
        raw = engine.infer(frame)
        assert raw.shape == (1, 56, 1)
        assert raw[0, 4, 0] > 0.9
        assert 0 < raw[0, 0, 0] < 96 and 0 < raw[0, 1, 0] < 64
        assert np.all(engine.infer(np.zeros_like(frame)) == 0)
        stop.set()
        assert source.read() == (False, None)
    finally:
        source.release()
        engine.close()


@pytest.mark.integration
def test_demo_spawn_graph_tracks_and_repeated_close_leaks_no_children_or_shared_memory(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("src.demo._DEMO_LOG_ROOT", tmp_path)
    config = prepare_demo_config(
        PipelineConfig(
            mode="camera",
            target="human",
            source="0",
            camera=CameraConfig(width=128, height=96, fps=30),
            flags=RuntimeFlags(headless=False, profile=True, gpu_preprocess=True),
        )
    )
    graph = RuntimeGraph(config, validate_on_start=False, process_factory=create_demo_processes)
    initial_children = {child.pid for child in mp.active_children()}
    seen_names = []
    try:
        for _ in range(2):
            graph.start()
            assert len(graph._processes) == 3
            assert all(process.pid for process in graph._processes)
            graph.set_laser_enabled(True)
            graph._relay_flag.value = 1
            graph._auto_relay_armed.value = 1
            assert graph._processes[2]._laser_enabled.value == 0
            assert graph._processes[2]._relay_flag.value == 0
            assert graph._processes[2]._auto_relay_armed.value == 0
            seen_names.append(
                (
                    graph._ring_buffer.layout.data_name,
                    graph._ring_buffer.layout.meta_name,
                    graph._display_buffer.layout.data_name,
                    graph._display_buffer.layout.meta_name,
                )
            )
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                snapshot = graph.poll()
                assert snapshot.running, snapshot.error_summaries
                if snapshot.telemetry is not None and snapshot.telemetry.lock_frames >= 3:
                    break
                time.sleep(0.02)
            else:
                pytest.fail("demo never produced tracking/output telemetry")
            telemetry = snapshot.telemetry
            assert telemetry.target_acquired and telemetry.confidence > 0.9
            assert telemetry.frame_id >= 3 and telemetry.total_frames >= 3
            assert telemetry.transport_status == "LINK OFFLINE" and telemetry.packet_sequence == 0
            assert graph.read_display_frame() is not None
            graph.close()
            graph.close()
            assert not graph.is_running and graph._ring_buffer is None
            assert {child.pid for child in mp.active_children()} == initial_children
            for name in seen_names[-1]:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)
        assert seen_names[0] != seen_names[1]
        inference = json.loads(config.paths.inference_metrics_path().read_text())
        output = json.loads(config.paths.output_metrics_path().read_text())
        assert inference["measurement_update_count"] >= 1
        assert inference["stages"]["inference"]["count"] >= 3
        assert output["packets_sent"] == output["packets_failed"] == 0
        assert output["display_total"] >= 3
    finally:
        graph.close()
