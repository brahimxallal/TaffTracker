from __future__ import annotations

from queue import Empty, Full, Queue

from src.shared.telemetry import RuntimeTelemetry, put_latest


def _telemetry(frame_id: int) -> RuntimeTelemetry:
    return RuntimeTelemetry(
        frame_id=frame_id,
        timestamp_ns=frame_id * 1_000_000,
        target_kind="human",
        target_acquired=True,
        state_source="measurement",
        track_id=1,
        confidence=0.9,
        filtered_pixel=(10.0, 20.0),
        filtered_angles=(0.1, 0.2),
        fps=60.0,
        inference_ms=4.0,
        tracking_ms=1.0,
        postprocess_ms=0.5,
        wait_ms=0.1,
        total_latency_ms=8.0,
        transport_status="LINK OFFLINE",
        packet_sequence=frame_id,
        lock_frames=frame_id,
        total_frames=frame_id,
        display_drops=0,
        display_total=frame_id,
    )


def test_put_latest_replaces_stale_telemetry_without_blocking():
    queue: Queue[RuntimeTelemetry] = Queue(maxsize=1)

    put_latest(queue, _telemetry(1))
    put_latest(queue, _telemetry(2))

    assert queue.get_nowait().frame_id == 2
    assert queue.empty()


def test_terminal_delivery_retries_full_empty_full_feeder_window():
    from src.shared.telemetry import TransportTelemetry, put_terminal

    terminal = TransportTelemetry(10, 2, 1, True)

    class FeederWindow:
        puts = 0
        gets = 0
        delivered = None

        def put_nowait(self, item):
            self.puts += 1
            if self.puts <= 2:
                raise Full
            self.delivered = item

        def get(self, timeout):
            self.gets += 1
            if self.gets == 1:
                raise Empty
            return _telemetry(1)

    queue = FeederWindow()
    assert put_terminal(queue, terminal, timeout_s=0.1)
    assert queue.puts == 3 and queue.gets == 2
    assert queue.delivered is terminal


def test_terminal_delivery_has_a_bounded_deadline_and_returns_failure(monkeypatch):
    import src.shared.telemetry as module

    clock = [0.0]
    monkeypatch.setattr(module.time, "perf_counter", lambda: clock[0])

    class NeverVisible:
        def put_nowait(self, item):
            raise Full

        def get(self, timeout):
            clock[0] += timeout
            raise Empty

    assert module.put_terminal(NeverVisible(), object(), timeout_s=0.1) is False
    assert 0.1 <= clock[0] <= 0.101
    assert module.put_terminal(None, object()) is False


def test_terminal_delivery_replaces_an_actual_multiprocessing_queue_frame():
    import multiprocessing as mp

    from src.shared.telemetry import TransportTelemetry, put_terminal

    queue = mp.Queue(maxsize=1)
    terminal = TransportTelemetry(10, 2, 1, True)
    try:
        queue.put_nowait(_telemetry(1))
        assert put_terminal(queue, terminal)
        assert queue.get(timeout=1.0) == terminal
    finally:
        queue.close()
        queue.join_thread()
