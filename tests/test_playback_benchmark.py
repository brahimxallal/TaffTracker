import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from src import main as tracker


def test_playback_owns_only_its_pid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    live = tmp_path / "logs"
    live.mkdir()
    live_pid = live / ".tracker.pid"
    live_pid.write_text("12345")
    monkeypatch.setattr(tracker.os, "kill", Mock(side_effect=AssertionError("sent a signal")))
    for run in (tmp_path / "run A", tmp_path / "run B"):
        with tracker._claim_playback_directory(run, live):
            assert (run / ".tracker.pid").is_file()
            with pytest.raises((ValueError, FileExistsError)):
                with tracker._claim_playback_directory(run, live):
                    pytest.fail("claimed the same directory twice")
        assert not (run / ".tracker.pid").exists()
    with pytest.raises(ValueError):
        with tracker._claim_playback_directory(live, live):
            pytest.fail("claimed the production directory")
    assert live_pid.read_text() == "12345"


def test_pipeline_benchmark_preserves_production_artifacts(tmp_path, monkeypatch):
    from tools.benchmarks import benchmark_pipeline as bench

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(bench, "_revision", lambda: {"git_commit": "fixture"})
    monkeypatch.setattr(bench, "_clip_metadata", lambda path: {"declared_fps": 30})
    logs = tmp_path / "logs"
    logs.mkdir()
    for name in ("profiler_summary.csv", "inference_metrics.json", "output_metrics.json"):
        (logs / name).write_text("production")
    video = tmp_path / "numbered.avi"
    video.touch()
    config = tmp_path / "config.yaml"
    config.touch()
    monkeypatch.setattr(sys, "argv", ["benchmark", "--source", str(video), "--duration", "0.01"])
    called = []

    class Child:
        def __init__(self, cmd, **_kwargs):
            self.run = Path(cmd[cmd.index("--run-dir") + 1])
            called.append(self.run)
            assert cmd[cmd.index("--mode") + 1] == "video" and "--no-comm" in cmd
            assert Path(cmd[cmd.index("--source") + 1]) == video.resolve()
            (self.run / "playback.ready").touch()

        def poll(self):
            return 0 if (self.run / "playback.stop").exists() else None

        def wait(self, timeout):
            assert self.poll() == 0
            (self.run / "profiler_summary.csv").write_text("stage,count\ninference,4\n")
            (self.run / "inference_metrics.json").write_text('{"publish_drop_count": 0}')
            (self.run / "output_metrics.json").write_text('{"packets_sent": 0}')
            (self.run / "playback_timing.json").write_text('{"message_count": 4}')
            return 0

    monkeypatch.setattr(bench.subprocess, "Popen", Child)
    for _ in range(2):
        bench.main()
    assert called[0] != called[1]
    for run in called:
        assert json.loads((run / "report.json").read_text())["status"] == "completed"
    assert all(p.read_text() == "production" for p in logs.iterdir())


def test_early_clean_exit_is_a_failed_partial_run(tmp_path, monkeypatch):
    from tools.benchmarks import benchmark_pipeline as bench

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(bench, "_revision", lambda: {"git_commit": "fixture"})
    monkeypatch.setattr(bench, "_clip_metadata", lambda path: {"declared_fps": 30})
    (tmp_path / "frame.avi").touch()
    (tmp_path / "config.yaml").touch()
    monkeypatch.setattr(sys, "argv", ["bench", "--source", "frame.avi"])
    monkeypatch.setattr(bench.subprocess, "Popen", Mock(return_value=Mock(poll=lambda: 0)))
    with pytest.raises(SystemExit):
        bench.main()
    [report] = (tmp_path / "runs").glob("*/report.json")
    assert json.loads(report.read_text())["status"] == "failed"


def test_worker_exit_right_at_deadline_fails_the_measurement(tmp_path, monkeypatch):
    from tools.benchmarks import benchmark_pipeline as bench

    (tmp_path / "playback.ready").touch()
    process = Mock()
    process.poll.side_effect = [None, 1]
    clock = Mock()
    clock.monotonic.side_effect = [0.0, 1.0, 1.0, 2.0, 2.0]
    monkeypatch.setattr(bench, "time", clock)
    monkeypatch.setattr(bench.subprocess, "Popen", Mock(return_value=process))
    with pytest.raises(RuntimeError, match="exited"):
        bench._measure([], tmp_path, 0.001)


def test_interruption_survives_shutdown_failure(tmp_path, monkeypatch):
    from tools.benchmarks import benchmark_pipeline as bench

    process = Mock()
    process.poll.side_effect = KeyboardInterrupt
    monkeypatch.setattr(bench.subprocess, "Popen", Mock(return_value=process))
    cleanup = Mock(side_effect=RuntimeError("failed to finish cleanly"))
    monkeypatch.setattr(bench, "_stop", cleanup)
    with pytest.raises(KeyboardInterrupt):
        bench._measure([], tmp_path, 0.01)
    cleanup.assert_called_once()


def test_interruption_during_wait_stops_own_process_tree(tmp_path, monkeypatch):
    from tools.benchmarks import benchmark_pipeline as bench

    child = Mock()
    child.poll.return_value = None
    child.wait.side_effect = KeyboardInterrupt
    terminate = Mock()
    monkeypatch.setattr(bench, "_terminate_tree", terminate)
    with pytest.raises(KeyboardInterrupt):
        bench._stop(child, tmp_path)
    terminate.assert_called_once_with(child)


def test_alive_but_stalled_playback_is_partial(tmp_path, monkeypatch):
    from tools.benchmarks import benchmark_pipeline as bench

    monkeypatch.chdir(tmp_path)
    (tmp_path / "clip.avi").touch()
    (tmp_path / "config.yaml").touch()
    monkeypatch.setattr(sys, "argv", ["bench", "--source", "clip.avi", "--duration", "60"])
    monkeypatch.setattr(bench, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(bench, "_revision", lambda: {})
    monkeypatch.setattr(bench, "_clip_metadata", lambda path: {"declared_fps": 30})
    monkeypatch.setattr(bench, "_measure", lambda cmd, run, duration: duration)
    monkeypatch.setattr(
        bench, "_read_metrics", lambda run: {"playback_timing": {"measured_elapsed_s": 0.5}}
    )
    with pytest.raises(SystemExit, match="Frame delivery stopped"):
        bench.main()
    [report] = bench.RUNS_DIR.glob("*/report.json")
    assert json.loads(report.read_text())["status"] == "partial"


@pytest.mark.parametrize("option", ["--source", "--config", "--output"])
def test_share_paths_are_rejected_before_any_network_file_check(tmp_path, monkeypatch, option):
    from tools.benchmarks import benchmark_pipeline as bench

    local = tmp_path / "local"
    local.touch()
    options = {"--source": str(local), "--config": str(local), "--output": str(tmp_path / "copy")}
    options[option] = r"\\example.invalid\share\file"
    args = [x for key, value in options.items() for x in (key, value)]
    monkeypatch.setattr(sys, "argv", ["benchmark", *args])
    for name in ("exists", "is_dir", "is_file"):
        original = getattr(Path, name)

        def guarded(self, original=original):
            assert not str(self).startswith(("\\\\", "//")), "attempted remote filesystem access"
            return original(self)

        monkeypatch.setattr(Path, name, guarded)
    with pytest.raises(SystemExit):
        bench._parse_args()


def test_numbered_fixture_can_be_recreated_without_overwriting_inputs(tmp_path):
    import cv2

    from tools.benchmarks.make_numbered_clip import make_clip

    clip = tmp_path / "numbered.avi"
    make_clip(clip)
    cap = cv2.VideoCapture(str(clip))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 360
        assert cap.get(cv2.CAP_PROP_FPS) == 30
        assert cap.read()[1].shape[:2] == (480, 640)
    finally:
        cap.release()
    with pytest.raises(FileExistsError):
        make_clip(clip)
