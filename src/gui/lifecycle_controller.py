"""One serialized lifecycle owner; Qt receives metadata only."""

from __future__ import annotations

import queue
import threading
import time

from PySide6.QtCore import QObject, Signal

from src.gui.runtime_session import RuntimeSession


class LifecycleController(QObject):
    snapshot_ready = Signal(object)
    operation_failed = Signal(str)
    closed = Signal()

    def __init__(self, *, session_factory=RuntimeSession, parent=None):
        super().__init__(parent)
        self._session_factory = session_factory
        self._commands = queue.Queue(maxsize=32)
        self._lock = threading.Lock()
        self._session = None
        self._present = False
        self._closing = False
        self._cancel_start = threading.Event()
        self._thread = threading.Thread(target=self._run, name="RuntimeLifecycle", daemon=True)
        self._thread.start()

    @property
    def has_session(self) -> bool:
        with self._lock:
            return self._present

    def start(self, config) -> None:
        with self._lock:
            if self._present or self._closing:
                return
            self._present = True
            self._cancel_start.clear()
        self._submit("start", config)

    def stop(self) -> None:
        self._cancel_start.set()
        self._submit("stop")

    def emergency_stop(self) -> None:
        self._cancel_start.set()
        self._submit("emergency_stop")

    def request_relock(self) -> None:
        self._submit("request_relock")

    def request_cycle_target(self) -> None:
        self._submit("request_cycle_target")

    def toggle_laser(self) -> None:
        self._submit("toggle_laser")

    def toggle_manual_mode(self) -> None:
        self._submit("toggle_manual_mode")

    def toggle_auto_relay_armed(self) -> None:
        self._submit("toggle_auto_relay_armed")

    def apply_runtime_tuning(self, settings) -> None:
        self._submit("apply_runtime_tuning", settings)

    def read_display_frame(self):
        # Called only by the Qt thread. The graph guards read vs cleanup with
        # a narrow buffer lock; no lifecycle operation holds this lock.
        with self._lock:
            session = self._session
        return session.read_display_frame() if session is not None else None

    def shutdown(self) -> None:
        with self._lock:
            if self._closing:
                return
            self._closing = True
        self._cancel_start.set()
        self._submit("close")

    def _submit(self, name, *args):
        try:
            self._commands.put_nowait((name, args))
        except queue.Full:
            if name in {"close", "stop", "emergency_stop"}:
                # Stop/close cannot be lost behind repeated button presses.
                while True:
                    try:
                        self._commands.get_nowait()
                    except queue.Empty:
                        break
                self._commands.put_nowait((name, args))
                return
            self.operation_failed.emit("Runtime command queue is busy")

    def wait_closed(self, timeout=10.0) -> bool:
        """Join only after the Qt event loop has exited (never from a UI slot)."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _set_session(self, session):
        with self._lock:
            self._session = session
            self._present = session is not None

    def _stop_session(self):
        session = self._session
        if session is not None:
            snapshot = session.stop(join_timeout=1.0, terminate_timeout=0.5)
            self.snapshot_ready.emit(snapshot)
            self._set_session(None)

    def _run(self):
        next_poll = 0.0
        while True:
            try:
                name, args = self._commands.get(timeout=0.05)
            except queue.Empty:
                name, args = "poll", ()
            try:
                if name == "close":
                    self._stop_session()
                    self.closed.emit()
                    return
                if name == "start":
                    session = self._session_factory(*args)
                    self._set_session(session)
                    if hasattr(session, "_startup_cancel"):
                        session._startup_cancel = self._cancel_start
                    self.snapshot_ready.emit(session.start())
                elif name == "stop":
                    self._stop_session()
                elif self._session is not None:
                    if name == "poll":
                        if time.monotonic() < next_poll:
                            continue
                        next_poll = time.monotonic() + 0.1
                    result = getattr(self._session, name)(*args)
                    snapshot = result if hasattr(result, "running") else self._session.snapshot()
                    self.snapshot_ready.emit(snapshot)
                    if not snapshot.running and not snapshot.stopping:
                        self._set_session(None)
                if self._closing and self._session is None:
                    self.closed.emit()
                    return
            except Exception as exc:
                self.operation_failed.emit(f"{name}: {exc}")
                try:
                    self._stop_session()
                except Exception as cleanup_exc:
                    self.operation_failed.emit(f"Runtime cleanup failed: {cleanup_exc}")
                finally:
                    if self._session is None or not self._session.is_running:
                        self._set_session(None)
