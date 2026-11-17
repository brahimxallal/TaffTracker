from __future__ import annotations

import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.config import PipelineConfig, RuntimeFlags


@pytest.fixture
def cli_runtime(monkeypatch):
    from src import main

    class FakeGraph:
        def __init__(self):
            self.is_running = True
            self._shutdown_event = threading.Event()
            self._display_buffer = None
            self._forced_processes = []
            for name in (
                "_relay_flag",
                "_laser_enabled",
                "_manual_mode",
                "_manual_pan",
                "_manual_tilt",
                "_laser_boresight_pan",
                "_laser_boresight_tilt",
            ):
                setattr(self, name, SimpleNamespace(value=0))
            self._relock_event = threading.Event()
            self._cycle_target_event = threading.Event()
            self.errors = ()
            self.exitcode = 0
            self.interrupted = False
            self.user_stop = False
            self.stops = 0

        def start(self):
            pass

        def poll(self):
            if self.interrupted:
                raise KeyboardInterrupt
            if self.user_stop:
                self._shutdown_event.set()
            else:
                self.is_running = False
            return SimpleNamespace(running=self.is_running, error_summaries=self.errors)

        def stop(self):
            self.stops += 1
            self.is_running = False
            return SimpleNamespace(
                error_summaries=self.errors,
                process_states=(SimpleNamespace(exitcode=self.exitcode),),
            )

    graph = FakeGraph()
    monkeypatch.setattr(main, "RuntimeGraph", lambda *args, **kwargs: graph)
    monkeypatch.setattr(main, "WindowsTimerResolution", lambda **kwargs: nullcontext())
    monkeypatch.setattr(main, "configure_logging_environment", lambda *args, **kwargs: None)
    monkeypatch.setattr(main, "configure_process_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(main, "_log_system_info", lambda *args: None)
    monkeypatch.setattr(main, "_setup_signal_handlers", lambda *args: None)
    return main, graph


@pytest.mark.parametrize("mode", ["camera", "video"])
@pytest.mark.parametrize("failure", ["worker_error", "nonzero_exit", "forced_stop"])
def test_cli_raises_for_failed_workers_without_playback_directory(cli_runtime, mode, failure):
    main, graph = cli_runtime
    if failure == "worker_error":
        graph.errors = ("InferenceProcess: synthetic worker failure",)
    elif failure == "nonzero_exit":
        graph.exitcode = 1
    else:
        graph._forced_processes = ["OutputProcess"]

    config = PipelineConfig(
        mode=mode, target="human", source="synthetic", flags=RuntimeFlags(headless=True)
    )
    with pytest.raises(RuntimeError, match="workers did not finish cleanly"):
        main._run(config)
    assert graph.stops == 1


@pytest.mark.parametrize("mode", ["camera", "video"])
@pytest.mark.parametrize("stop", ["natural_end", "user_stop", "keyboard_interrupt"])
def test_cli_keeps_clean_stop_successful(cli_runtime, mode, stop):
    main, graph = cli_runtime
    graph.user_stop = stop == "user_stop"
    graph.interrupted = stop == "keyboard_interrupt"
    config = PipelineConfig(
        mode=mode, target="human", source="synthetic", flags=RuntimeFlags(headless=True)
    )

    assert main._run(config) is None
    assert graph.stops == 1
