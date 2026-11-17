"""Software-only inputs for the normal three-process tracking graph."""

from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from math import cos, sin
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from src.capture.process import CaptureProcess
from src.config import CameraConfig, Orientation, PipelineConfig
from src.inference.process import InferenceProcess
from src.output.process import OutputProcess

_DEMO_LOG_ROOT = Path(tempfile.gettempdir()) / "TaffTracker"
_DEMO_SOURCE = "software-demo"


def prepare_demo_config(config: PipelineConfig) -> PipelineConfig:
    """Force synthetic inputs and disabled actuators before graph allocation."""
    log_dir = config.paths.resolved_log_dir()
    if not (
        config.source == _DEMO_SOURCE
        and log_dir.parent == _DEMO_LOG_ROOT
        and log_dir.name.startswith("demo-")
    ):
        log_dir = _DEMO_LOG_ROOT / f"demo-{uuid4().hex}"
    return replace(
        config,
        mode="video",
        target="human",
        source=_DEMO_SOURCE,
        camera=replace(
            config.camera,
            source_backend="opencv",
            fps=min(60, max(5, config.camera.fps)),
            fov=config.camera.fov if config.camera.fov is not None else 72.0,
            orientation=Orientation.LANDSCAPE_NATIVE,
        ),
        comms=replace(config.comms, enabled=False),
        laser=replace(config.laser, enabled=False),
        laser_boresight=replace(
            config.laser_boresight, source="inline", pan_offset_deg=0.0, tilt_offset_deg=0.0
        ),
        relay=replace(config.relay, auto_fire_enabled=False),
        phone_imu=replace(config.phone_imu, enabled=False),
        preflight=replace(config.preflight, enabled=False),
        flags=replace(config.flags, gpu_preprocess=False, log_file=None),
        paths=replace(config.paths, log_dir=log_dir),
    )


class SyntheticCaptureSource:
    """A paced, reusable frame containing a moving green tracking marker."""

    def __init__(self, camera: CameraConfig, shutdown_event) -> None:
        self._camera = camera
        self._shutdown = shutdown_event
        self._frame = np.empty((camera.height, camera.width, 3), dtype=np.uint8)
        self._index = 0
        self._next_frame = time.perf_counter()
        self._released = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        delay = max(0.0, self._next_frame - time.perf_counter())
        if self._shutdown.wait(delay) or self._released:
            return False, None
        self._next_frame = max(self._next_frame, time.perf_counter()) + 1.0 / self._camera.fps
        width, height = self._camera.width, self._camera.height
        phase = self._index / self._camera.fps
        x = round(width * (0.5 + 0.25 * sin(phase * 0.8)))
        y = round(height * (0.42 + 0.14 * cos(phase * 0.6)))
        self._frame[:] = (35, 29, 23)
        radius = max(2, min(width, height) // 24)
        cv2.rectangle(
            self._frame,
            (x - radius * 2, y + radius),
            (x + radius * 2, y + radius * 5),
            (60, 110, 65),
            -1,
        )
        cv2.circle(self._frame, (x, y), radius, (0, 255, 0), -1)
        self._index += 1
        return True, self._frame

    def release(self) -> None:
        self._released = True


class SyntheticPoseEngine:
    """Convert the visible marker into the same YOLO pose output as production."""

    def __init__(self, _engine_path) -> None:
        pass

    def infer(self, frame: np.ndarray) -> np.ndarray:
        raw = np.zeros((1, 56, 1), dtype=np.float32)
        moments = cv2.moments(cv2.inRange(frame, (0, 240, 0), (20, 255, 20)))
        if moments["m00"]:
            x, y = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
            size = max(8.0, min(frame.shape[:2]) / 4.0)
            raw[0, :5, 0] = (x, y, size, size * 1.5, 0.98)
            raw[0, 5:, 0] = [x, y, 0.98] * 17
        return raw

    def close(self) -> None:
        pass


def create_demo_processes(graph) -> list:
    """Use real capture, inference pipeline and output with spawn-safe factories."""
    config = prepare_demo_config(graph._config)
    ring = graph._ring_buffer
    if ring is None:
        raise RuntimeError("demo factory requires an allocated runtime graph")
    # These values belong only to the children. UI toggles cannot arm demo outputs.
    disabled = graph._ctx.Value("b", 0)
    for flag in (graph._laser_enabled, graph._relay_flag, graph._auto_relay_armed):
        if flag is not None:
            flag.value = 0
    capture = CaptureProcess(
        ring.layout,
        graph._write_index,
        config.source,
        config.camera,
        graph._capture_done_event,
        graph._shutdown_event,
        graph._error_queue,
        capture_factory=SyntheticCaptureSource,
    )
    inference = InferenceProcess(
        ring.layout,
        graph._write_index,
        graph._result_queue,
        graph._capture_done_event,
        graph._shutdown_event,
        graph._error_queue,
        config.mode,
        config.target,
        config.camera,
        config.tracking,
        config.models,
        config.paths,
        config.laser,
        preflight_config=config.preflight,
        profile=config.flags.profile,
        relock_event=graph._relock_event,
        cycle_target_event=graph._cycle_target_event,
        laser_enabled=disabled,
        engine_factory=SyntheticPoseEngine,
    )
    output = OutputProcess(
        ring.layout,
        graph._write_index,
        graph._result_queue,
        graph._shutdown_event,
        graph._error_queue,
        config.mode,
        config.camera,
        config.comms,
        config.tracking,
        config.flags,
        config.gimbal,
        servo_control_config=config.servo_control,
        search_config=config.search,
        display_buffer_layout=graph._display_buffer.layout if graph._display_buffer else None,
        telemetry_queue=graph._telemetry_queue,
        control_queue=graph._control_queue,
        control_ack_version=graph._control_ack_version,
        relay_flag=disabled,
        relay_config=config.relay,
        auto_relay_armed=disabled,
        laser_enabled=disabled,
        manual_mode=graph._manual_mode,
        mode_generation=graph._mode_generation,
        manual_pan=graph._manual_pan,
        manual_tilt=graph._manual_tilt,
        laser_boresight_pan=graph._laser_boresight_pan,
        laser_boresight_tilt=graph._laser_boresight_tilt,
        log_dir=config.paths.resolved_log_dir(),
    )
    return [capture, inference, output]
