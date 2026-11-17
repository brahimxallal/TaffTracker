from __future__ import annotations

import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QTimer  # noqa: E402


def test_delayed_start_stop_keeps_qt_heartbeat_and_serializes_session_calls():
    from src.gui.lifecycle_controller import LifecycleController

    app = QCoreApplication.instance() or QCoreApplication([])
    calls = []
    owner_threads = set()

    class Session:
        def __init__(self, config):
            self.is_running = False

        def start(self):
            owner_threads.add(threading.get_ident())
            calls.append("start")
            time.sleep(2.0)
            self.is_running = True
            return self.snapshot()

        def stop(self, **kwargs):
            owner_threads.add(threading.get_ident())
            calls.append("stop")
            time.sleep(2.0)
            self.is_running = False
            return self.snapshot()

        def poll(self):
            owner_threads.add(threading.get_ident())
            return self.snapshot()

        def snapshot(self):
            from types import SimpleNamespace

            return SimpleNamespace(running=self.is_running, stopping=False)

    controller = LifecycleController(session_factory=Session)
    ticks = []
    closed = []
    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start()
    controller.closed.connect(lambda: closed.append(True))
    controller.start(object())
    controller.stop()
    controller.shutdown()
    deadline = time.monotonic() + 6
    while not closed and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    timer.stop()
    assert closed
    assert calls == ["start", "stop"]
    assert len(owner_threads) == 1
    assert threading.get_ident() not in owner_threads
    assert len(ticks) >= 80
    assert max(b - a for a, b in zip(ticks, ticks[1:], strict=False)) < 0.2


def test_close_window_waits_asynchronously_for_owned_runtime():
    from PySide6.QtWidgets import QApplication

    # Window behavior is exercised in a subprocess smoke test: QApplication
    # cannot replace QCoreApplication in this process. This test guards the
    # close protocol independent of the platform window system.
    from src.gui.lifecycle_controller import LifecycleController

    assert QApplication is not None
    controller = LifecycleController(session_factory=lambda config: None)
    done = []
    controller.closed.connect(lambda: done.append(True))
    controller.shutdown()
    app = QCoreApplication.instance()
    deadline = time.monotonic() + 1
    while not done and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert done


def test_close_does_not_report_closed_while_session_retains_live_children():
    from types import SimpleNamespace

    from src.gui.lifecycle_controller import LifecycleController

    app = QCoreApplication.instance() or QCoreApplication([])
    started = threading.Event()
    releasable = threading.Event()

    class Session:
        is_running = True

        def __init__(self, config):
            pass

        def start(self):
            started.set()
            return self.snapshot()

        def stop(self, **kwargs):
            if not releasable.is_set():
                raise RuntimeError("owned child still alive")
            self.is_running = False
            return self.snapshot()

        def poll(self):
            return self.stop()

        def snapshot(self):
            return SimpleNamespace(running=self.is_running, stopping=self.is_running)

    controller = LifecycleController(session_factory=Session)
    done = []
    controller.closed.connect(lambda: done.append(True))
    controller.start(None)
    assert started.wait(1)
    controller.shutdown()
    deadline = time.monotonic() + 0.15
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert not done
    assert controller.has_session
    releasable.set()
    deadline = time.monotonic() + 1
    while not done and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert done
    assert controller.wait_closed()


def test_dashboard_launches_and_closes_offscreen():
    import subprocess
    import sys

    script = """
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QPushButton
from src.gui.app import _run_qt_app
from src.gui.main_window import RuntimeMainWindow
app = QApplication([])
failures = []
def check_window():
    windows = [w for w in app.topLevelWidgets() if isinstance(w, RuntimeMainWindow)]
    try:
        assert len(windows) == 1
        window = windows[0]
        assert window.isVisible()
        buttons = {b.text() for b in window.findChildren(QPushButton) if b.isVisible()}
        assert {'Start', 'Stop', 'E-Stop'} <= buttons
        for button in window.findChildren(QPushButton):
            if button.text() in {'Start', 'Stop', 'E-Stop'}:
                assert not button.visibleRegion().isEmpty(), button.text() + ' requires scrolling'
    except Exception as exc:
        failures.append(repr(exc))
    finally:
        for window in windows:
            window.close()
QTimer.singleShot(300, check_window)
assert _run_qt_app(Path('config.yaml')) == 0
assert not failures, failures
"""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-X", "faulthandler", "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_demo_runs_real_graph_and_renders_a_frame(tmp_path):
    import subprocess
    import sys

    script = """
import multiprocessing as mp
import sys
import time
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QLabel, QPushButton
from src.gui.app import _run_qt_app
import src.gui.main_window as dashboard
from src.gui.main_window import RuntimeMainWindow
from PySide6.QtCore import QThread
import src.demo as demo
demo._DEMO_LOG_ROOT = Path(sys.argv[1])
app = QApplication([])
for method_name in ('_set_status_label', '_populate_process_table', '_populate_table', '_frame_to_pixmap'):
    original = getattr(dashboard, method_name)
    def checked(*args, _original=original, **kwargs):
        assert QThread.currentThread() == app.thread(), 'widget method off Qt thread'
        return _original(*args, **kwargs)
    setattr(dashboard, method_name, checked)
observed = {'started':False, 'ready':False, 'ticks':0}
failures = []
timer = QTimer()
timer.setInterval(20)
def tick():
    observed['ticks'] += 1
    windows = [w for w in app.topLevelWidgets() if isinstance(w, RuntimeMainWindow)]
    if not windows:
        return
    window = windows[0]
    if not observed['started']:
        observed['started'] = True
        def snapshot(value):
            if value.running and value.telemetry is not None:
                observed['snapshot'] = value
        window._controller.snapshot_ready.connect(snapshot)
        next(b for b in window.findChildren(QPushButton) if b.text() == 'Start').click()
    snapshot = observed.get('snapshot')
    if snapshot is not None:
        rendered = any(label.pixmap() is not None and not label.pixmap().isNull()
                       for label in window.findChildren(QLabel))
        if rendered and len(snapshot.process_states) == 3:
            observed['ready'] = True
            assert not snapshot.laser_enabled and not snapshot.relay_active
            timer.stop()
            window.close()
def timeout():
    if not observed['ready']:
        failures.append('Demo did not produce telemetry and a rendered frame')
        timer.stop()
        for window in app.topLevelWidgets():
            if isinstance(window, RuntimeMainWindow):
                window.close()
timer.timeout.connect(tick)
timer.start()
QTimer.singleShot(12000, timeout)
assert _run_qt_app(Path('config.yaml'), demo=True) == 0
assert not [w for w in app.topLevelWidgets() if isinstance(w, RuntimeMainWindow)]
assert not failures, failures
assert observed['ready'] and observed['ticks'] >= 3
assert not mp.active_children(), mp.active_children()
"""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-X", "faulthandler", "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
