from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from src.capture.process import CaptureProcess
from src.config import PipelineConfig
from src.gui.view_model import TuningSettings, apply_tuning_settings
from src.inference.process import InferenceProcess
from src.output.process import OutputProcess
from src.runtime.graph import ProcessState, RuntimeGraph, RuntimeSnapshot
from src.sensors.process import PhoneImuProcess
from src.shared.runtime_control import OutputRuntimeTuning
from src.shared.telemetry import put_latest

__all__ = ["ProcessState", "RuntimeSession", "RuntimeSnapshot", "load_runtime_config"]


class RuntimeSession(RuntimeGraph):
    """Desktop configuration/tuning adapter around the shared runtime graph."""

    def __init__(self, config: PipelineConfig, **kwargs):
        kwargs.setdefault(
            "process_types", (CaptureProcess, InferenceProcess, OutputProcess, PhoneImuProcess)
        )
        super().__init__(config, **kwargs)
        self._pending_runtime_tuning = None

    def start(self) -> RuntimeSnapshot:
        if not self.is_running:
            self._pending_runtime_tuning = None
        return super().start()

    def poll(self) -> RuntimeSnapshot:
        snapshot = super().poll()
        if snapshot.running and not snapshot.stopping:
            self._publish_pending_runtime_tuning()
        return snapshot

    def _publish_pending_runtime_tuning(self) -> None:
        command = self._pending_runtime_tuning
        if command is None or self._control_queue is None:
            return
        if self._shared_int(self._control_ack_version) >= command.version:
            self._pending_runtime_tuning = None
            return
        # mp.Queue can report Full before its feeder makes the old item readable.
        # Keep exactly one latest request and retry on bounded lifecycle polling.
        put_latest(self._control_queue, command)

    def apply_runtime_tuning(self, settings: TuningSettings) -> int:
        self._config = apply_tuning_settings(self._config, settings)
        if self._laser_boresight_pan is not None:
            self._laser_boresight_pan.value = float(settings.boresight_pan_offset_deg)
        if self._laser_boresight_tilt is not None:
            self._laser_boresight_tilt.value = float(settings.boresight_tilt_offset_deg)
        if not self._running or self._control_queue is None:
            return self._runtime_control_version

        self._runtime_control_version += 1
        command = OutputRuntimeTuning(
            version=self._runtime_control_version,
            hold_time_s=settings.tracking_hold_time_s,
            gimbal_kp=settings.gimbal_kp,
            gimbal_ki=settings.gimbal_ki,
            gimbal_kd=settings.gimbal_kd,
            gimbal_deadband_deg=settings.gimbal_deadband_deg,
            gimbal_slew_limit_dps=settings.gimbal_slew_limit_dps,
            gimbal_kp_near=settings.gimbal_kp_near,
            gimbal_kp_far=settings.gimbal_kp_far,
            gimbal_predictive_lead_s=settings.gimbal_predictive_lead_s,
        )
        self._pending_runtime_tuning = command
        self._publish_pending_runtime_tuning()
        return self._runtime_control_version


def load_runtime_config(
    config_path: Path, *, for_editing: bool = False, serial_port: str | None = None
) -> PipelineConfig:
    from src.config_loader import build_config_from_yaml
    from src.rig_profile import load_runtime_yaml

    # The GUI never writes YAML, so its runs use this rig's measured profile too.
    data = load_runtime_yaml(config_path)
    selected = build_config_from_yaml(data, config_path=config_path)
    if for_editing and selected.mode == "video" and not selected.comms.enabled:
        # Keep camera/phone settings available if the operator later changes modes.
        editable = build_config_from_yaml(data)
        selected = replace(
            editable, source=selected.source, laser_boresight=selected.laser_boresight
        )
    if serial_port is not None:
        if not serial_port.strip():
            raise ValueError("Serial port must not be blank")
        selected = replace(selected, comms=replace(selected.comms, serial_port=serial_port))
    return selected
