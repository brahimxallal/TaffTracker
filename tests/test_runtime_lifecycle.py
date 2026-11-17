from __future__ import annotations

import pytest

from src.config_loader import build_config_from_yaml
from src.gui import runtime_session
from src.gui.runtime_session import RuntimeSession


class FakeProcess:
    def __init__(self, name="Worker", *, start_error=False):
        self.name = name
        self.pid = None
        self.exitcode = None
        self.alive = False
        self.start_error = start_error

    def start(self):
        if self.start_error:
            raise RuntimeError("start failed")
        self.pid = 123
        self.alive = True

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.alive = False
        self.exitcode = 0

    def terminate(self):
        self.alive = False
        self.exitcode = -15


def config(tmp_path):
    return build_config_from_yaml(
        {
            "mode": "video",
            "source": "sample.avi",
            "camera": {"width": 32, "height": 24},
            "comms": {"enabled": False},
            "paths": {"log_dir": str(tmp_path)},
        }
    )


def patch_workers(monkeypatch):
    for name in ("CaptureProcess", "InferenceProcess", "OutputProcess"):
        monkeypatch.setattr(runtime_session, name, lambda *a, _name=name, **kw: FakeProcess(_name))


def test_allocation_failure_cleans_partial_resources(tmp_path, monkeypatch):
    session = RuntimeSession(config(tmp_path), validate_on_start=False)
    original = session._allocate_runtime_resources
    captured = []

    def fail_after_allocate():
        original()
        captured.append(session._ring_buffer)
        raise RuntimeError("allocation failed")

    monkeypatch.setattr(session, "_allocate_runtime_resources", fail_after_allocate)
    with pytest.raises(RuntimeError, match="allocation failed"):
        session.start()
    assert session._ring_buffer is None
    assert session._shutdown_event is None
    assert not session.is_running
    assert captured


def test_constructor_failure_cleans_allocated_resources(tmp_path, monkeypatch):
    patch_workers(monkeypatch)
    monkeypatch.setattr(
        runtime_session,
        "InferenceProcess",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("construct failed")),
    )
    session = RuntimeSession(config(tmp_path), validate_on_start=False)
    with pytest.raises(RuntimeError, match="construct failed"):
        session.start()
    assert session._ring_buffer is None
    assert session._result_queue is None


def test_failed_child_stops_graph_and_restart_allocates_fresh_state(tmp_path, monkeypatch):
    patch_workers(monkeypatch)
    session = RuntimeSession(config(tmp_path), validate_on_start=False)
    session.start()
    old_event = session._shutdown_event
    old_processes = list(session._processes)
    old_processes[1].alive = False
    old_processes[1].exitcode = 1
    snapshot = session.poll()
    assert not snapshot.running
    assert all(not process.alive for process in old_processes)
    assert old_event.is_set()
    session.start()
    try:
        assert session._shutdown_event is not old_event
        assert not session._shutdown_event.is_set()
        assert all(process not in old_processes for process in session._processes)
        assert session.snapshot().error_summaries == ()
    finally:
        session.stop(join_timeout=0, terminate_timeout=0)


def test_manual_changes_increment_shared_generation_atomically(tmp_path, monkeypatch):
    patch_workers(monkeypatch)
    session = RuntimeSession(config(tmp_path), validate_on_start=False)
    session.start()
    try:
        assert session._mode_generation.get_lock() is session._manual_mode.get_lock()
        session.set_manual_mode(True)
        session.toggle_manual_mode()
        session.emergency_stop()
        assert session._mode_generation.value == 3
        assert not session._manual_mode.value
    finally:
        session.stop(join_timeout=0, terminate_timeout=0)


def test_instance_lock_never_trusts_pid_or_unlinks_lock_path(tmp_path):
    from src.runtime.instance_lock import InstanceAlreadyRunning, InstanceLock

    path = tmp_path / "hardware.lock"
    path.write_text("1", encoding="utf-8")  # stale/unrelated PID has no authority
    first = InstanceLock(path)
    first.acquire()
    with pytest.raises(InstanceAlreadyRunning):
        InstanceLock(path).acquire()
    first.release()
    first.release()
    assert path.exists()
    with InstanceLock(path):
        assert path.exists()


def test_legacy_cleanup_does_not_delete_an_unowned_pid_path(tmp_path):
    from src.process_supervisor import cleanup_runtime_resources

    path = tmp_path / ".tracker.pid"
    path.write_text("1", encoding="utf-8")

    class Buffer:
        def cleanup(self):
            pass

    cleanup_runtime_resources(Buffer(), path)
    assert path.exists()


def test_runtime_start_is_disarmed_and_relay_can_be_explicitly_armed(tmp_path, monkeypatch):
    from dataclasses import replace

    patch_workers(monkeypatch)
    cfg = config(tmp_path)
    cfg = replace(cfg, relay=replace(cfg.relay, auto_fire_enabled=True))
    session = RuntimeSession(cfg, validate_on_start=False)
    try:
        snapshot = session.start()
        assert not snapshot.laser_enabled
        assert not snapshot.auto_relay_armed
        assert session.set_auto_relay_armed(True)
        assert session.snapshot().auto_relay_armed
        session.emergency_stop()
        assert not session.snapshot().auto_relay_armed
    finally:
        session.stop(join_timeout=0, terminate_timeout=0)


def test_display_second_allocation_failure_releases_first_segment(monkeypatch):
    from unittest.mock import MagicMock

    from src.shared import display_buffer

    segment = MagicMock()
    allocate = MagicMock(side_effect=[segment, OSError("allocation failed")])
    monkeypatch.setattr(display_buffer, "SharedMemory", allocate)
    with pytest.raises(OSError, match="allocation failed"):
        display_buffer.SharedDisplayBuffer.create((8, 8, 3))
    segment.close.assert_called_once()
    segment.unlink.assert_called_once()


def test_camera_clean_worker_exit_stops_remaining_graph(tmp_path, monkeypatch):
    from dataclasses import replace

    patch_workers(monkeypatch)
    session = RuntimeSession(replace(config(tmp_path), mode="camera"), validate_on_start=False)
    session.start()
    session._processes[1].alive = False
    session._processes[1].exitcode = 0
    try:
        assert not session.poll().running
    finally:
        session.stop(join_timeout=0, terminate_timeout=0)


def test_snapshot_describes_host_correction_and_firmware_trim_provenance(tmp_path, monkeypatch):
    from dataclasses import replace

    patch_workers(monkeypatch)
    cfg = config(tmp_path)
    cfg = replace(cfg, paths=replace(cfg.paths, workspace_root=tmp_path))
    record = tmp_path / "calibration_data" / "servo_limits.json"
    record.parent.mkdir()
    record.write_text(
        '{"provenance":{"center_offsets":"firmware_nvs_confirmed"}}', encoding="utf-8"
    )
    session = RuntimeSession(cfg, validate_on_start=False)
    try:
        snapshot = session.start()
        assert "Host boresight" in snapshot.calibration_summary
        assert "firmware_nvs_confirmed" in snapshot.calibration_summary
    finally:
        session.stop(join_timeout=0, terminate_timeout=0)


@pytest.mark.integration
def test_killed_demo_inference_stops_graph_and_next_start_uses_fresh_memory(tmp_path, monkeypatch):
    import multiprocessing as mp
    import time
    from multiprocessing.shared_memory import SharedMemory

    from src.demo import create_demo_processes, prepare_demo_config
    from src.runtime.graph import RuntimeGraph

    monkeypatch.setattr("src.demo._DEMO_LOG_ROOT", tmp_path)
    graph = RuntimeGraph(
        prepare_demo_config(config(tmp_path)),
        validate_on_start=False,
        process_factory=create_demo_processes,
    )
    initial_children = {process.pid for process in mp.active_children()}
    try:
        graph.start()
        old_event = graph._shutdown_event
        old_memory = graph._ring_buffer.layout.data_name
        inference = next(
            process for process in graph._processes if process.name == "InferenceProcess"
        )
        inference.terminate()  # Only the owned child object can be terminated.
        inference.join(timeout=3)
        assert inference.exitcode not in (None, 0)
        assert not graph.poll().running
        assert old_event.is_set()
        assert {process.pid for process in mp.active_children()} == initial_children
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=old_memory)
        graph.start()
        assert graph._shutdown_event is not old_event
        assert graph._ring_buffer.layout.data_name != old_memory
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            snapshot = graph.poll()
            assert snapshot.running, snapshot.error_summaries
            if snapshot.telemetry is not None:
                break
            time.sleep(0.02)
        else:
            pytest.fail("fresh graph did not produce telemetry after killed inference")
    finally:
        graph.close()
    assert {process.pid for process in mp.active_children()} == initial_children


def test_communications_enabled_video_owns_hardware_and_waits_for_fresh_epoch(tmp_path):
    from dataclasses import replace

    from src.runtime.graph import RuntimeGraph
    from src.runtime.instance_lock import InstanceAlreadyRunning, InstanceLock, shared_lock_path

    cfg = config(tmp_path)
    cfg = replace(cfg, comms=replace(cfg.comms, enabled=True))
    delays = []

    class StartupWait:
        def wait(self, timeout):
            delays.append(timeout)
            return False

        def is_set(self):
            return False

    graph = RuntimeGraph(cfg, validate_on_start=False, process_factory=lambda _: [FakeProcess()])
    graph._startup_cancel = StartupWait()
    try:
        graph.start()
        assert delays == [2.1]
        assert not graph.snapshot().laser_enabled
        with pytest.raises(InstanceAlreadyRunning):
            InstanceLock(shared_lock_path("hardware")).acquire()
    finally:
        graph.close()
    with InstanceLock(shared_lock_path("hardware")):
        pass


def test_unstopped_child_retains_graph_resources_and_instance_ownership(tmp_path, monkeypatch):
    from src.runtime import graph as runtime_graph
    from src.runtime.instance_lock import InstanceAlreadyRunning, InstanceLock

    patch_workers(monkeypatch)
    session = RuntimeSession(config(tmp_path), validate_on_start=False)
    session.start()
    try:
        with monkeypatch.context() as local:
            local.setattr(runtime_graph, "stop_processes", lambda *args, **kwargs: [])
            with pytest.raises(RuntimeError, match="still alive"):
                session.stop(join_timeout=0, terminate_timeout=0)
            assert session._ring_buffer is not None
            assert session.snapshot().stopping
            with pytest.raises(InstanceAlreadyRunning):
                InstanceLock(session._config.paths.resolved_log_dir() / "tracker.lock").acquire()
    finally:
        session.stop(join_timeout=0, terminate_timeout=0)


def test_graph_manifest_records_failed_start_without_raw_configuration(tmp_path):
    import json

    from src.runtime.graph import RuntimeGraph

    def fail(_graph):
        raise RuntimeError("construction failed")

    graph = RuntimeGraph(config(tmp_path), validate_on_start=False, process_factory=fail)
    with pytest.raises(RuntimeError, match="construction failed"):
        graph.start()
    manifest = json.loads((graph.run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["reason"] == "startup_failure"
    assert "config_hash" in manifest and "source" not in manifest


def test_graph_manifest_distinguishes_natural_completion_and_user_stop(tmp_path):
    import json

    from src.runtime.graph import RuntimeGraph

    graph = RuntimeGraph(
        config(tmp_path), validate_on_start=False, process_factory=lambda _: [FakeProcess()]
    )
    graph.start()
    first_run = graph.run_dir
    graph.stop(join_timeout=0, terminate_timeout=0)
    first = json.loads((first_run / "manifest.json").read_text(encoding="utf-8"))
    assert first["status"] == "cancelled" and first["reason"] == "user_stop"
    graph.start()
    try:
        assert graph.run_dir != first_run
        graph._processes[0].alive = False
        graph._processes[0].exitcode = 0
        assert not graph.poll().running
        second = json.loads((graph.run_dir / "manifest.json").read_text(encoding="utf-8"))
        assert second["status"] == "succeeded"
    finally:
        graph.close()
