"""Nominal 200 Hz firmware EMA/dead-zone/velocity/acceleration simulation.

Mirrors control_task.c nominal tracking path with config.h defaults. Excludes
watchdog, packet timing, offsets, NVS overrides and electromechanical dynamics.
"""

from __future__ import annotations

import math

from src.shared.protocol import FLAG_FAST_MOTION, build_state_flags


class FirmwareSmoothingModel:
    def __init__(self) -> None:
        self.current = [0.0, 0.0]
        self.smoothed = [0.0, 0.0]
        self.previous_step = [0.0, 0.0]
        self._remainder = 0.0
        self._squared_error = 0.0
        self._ticks = 0
        self._previous_command = (0.0, 0.0)

    def advance(self, command: tuple[float, float], *, message, dt: float) -> None:
        self._remainder += dt
        velocity = tuple(
            (v - old) / dt for v, old in zip(command, self._previous_command, strict=True)
        )
        self._previous_command = command
        speed = math.hypot(*velocity)
        alpha = 0.20 if speed < 5 else 0.45 if speed < 30 else 0.70 if speed < 90 else 0.90
        prediction = message.state_source == "prediction"
        alpha *= 0.7 if prediction else 1.0
        alpha *= 0.5 if message.is_occlusion_recovery else 1.0
        flags = build_state_flags(
            message.state_source,
            message.target_acquired,
            message.confidence,
            speed,
            message.is_occlusion_recovery,
        )
        fast = bool(flags & FLAG_FAST_MOTION)
        if fast:
            alpha = max(alpha, 0.7)
        while self._remainder >= 0.005 - 1e-12:
            self._remainder -= 0.005
            for axis in range(2):
                target = max(-90.0, min(90.0, command[axis]))
                deadzone = 0.0 if fast else 0.30 if prediction else 0.15
                if abs(target - self.current[axis]) < deadzone:
                    target = self.current[axis]
                self.smoothed[axis] = alpha * target + (1 - alpha) * self.smoothed[axis]
                max_step = 300 * (1.5 if fast else 1.0) * 0.005
                step = max(-max_step, min(max_step, self.smoothed[axis] - self.current[axis]))
                max_change = 500 * (2.0 if fast else 1.0) * 0.005
                step = self.previous_step[axis] + max(
                    -max_change, min(max_change, step - self.previous_step[axis])
                )
                self.previous_step[axis] = step
                self.current[axis] += step
                self._squared_error += (command[axis] - self.current[axis]) ** 2
            self._ticks += 1

    def summary(self) -> dict:
        return {
            "label": "nominal_firmware_smoothing_simulation_not_encoder_feedback",
            "ticks": self._ticks,
            "command_follow_rms_deg": math.sqrt(self._squared_error / (2 * self._ticks))
            if self._ticks
            else None,
            "warmup_included": True,
            "excluded": ["watchdog", "transport_delay", "NVS_overrides", "mechanical_dynamics"],
        }
