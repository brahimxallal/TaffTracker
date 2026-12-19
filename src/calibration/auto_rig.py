"""Automatic rig calibration from laser-dot observations.

The camera is fixed and the laser rides on the gimbal. Moving the gimbal by a
known command and watching where the dot lands gives everything the aiming
math needs, with no ruler and no hand-set signs:

* the sign of each axis (``gimbal.invert_pan`` / ``gimbal.invert_tilt``),
* the command that puts the dot on the image centre (firmware centre trim),
* an effective horizontal FOV from the pan sweep.

The FOV measured this way folds in any servo scale error, which is the value
the pinhole ``pixel_to_angle`` mapping needs to put the laser on a target.

Everything here is pure logic around a ``measure(pan, tilt)`` callback that
returns the dot's pixel position (or ``None``). The hardware loop lives in
``scripts/calibrate.py``; tests drive this module with a simulated rig.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import atan, degrees, isfinite, radians, tan

Point = tuple[float, float]
Measure = Callable[[float, float], "Point | None"]

PROBE_STEP_DEG = 3.0
MIN_MOVE_PX = 4.0
CENTER_TOLERANCE_PX = 3.0
CENTER_MAX_ITER = 25
CENTER_GAIN = 0.8
SWEEP_POINTS = 5
MIN_FIT_POINTS = 4
MIN_R2 = 0.98
MIN_HFOV_DEG = 20.0
MAX_HFOV_DEG = 160.0
AXIS_MISMATCH_WARN = 0.15


class AutoCalibrationError(RuntimeError):
    """The rig could not be calibrated; the message says what to fix."""


@dataclass(frozen=True)
class AxisFit:
    """Linear fit of dot position against ``tan(command)`` for one axis."""

    slope_px: float
    intercept_px: float
    r2: float
    points: int

    @property
    def inverted(self) -> bool:
        return self.slope_px < 0

    @property
    def focal_px(self) -> float:
        return abs(self.slope_px)


@dataclass
class RigCalibration:
    center_pan_deg: float
    center_tilt_deg: float
    invert_pan: bool
    invert_tilt: bool
    hfov_deg: float
    frame_width: int
    frame_height: int
    pan_fit: AxisFit
    tilt_fit: AxisFit | None
    notes: list[str] = field(default_factory=list)


def fit_axis(commands_deg: list[float], pixels: list[float]) -> AxisFit:
    """Least-squares fit of ``pixel = intercept + slope * tan(command)``."""
    pairs = [
        (tan(radians(c)), p)
        for c, p in zip(commands_deg, pixels, strict=True)
        if isfinite(c) and isfinite(p)
    ]
    if len(pairs) < 2:
        raise AutoCalibrationError("Not enough laser readings to fit the axis.")
    n = len(pairs)
    mean_x = sum(x for x, _ in pairs) / n
    mean_y = sum(y for _, y in pairs) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in pairs)
    if sxx <= 0:
        raise AutoCalibrationError("The sweep did not move the gimbal.")
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    ss_tot = sum((y - mean_y) ** 2 for _, y in pairs)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in pairs)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return AxisFit(slope_px=slope, intercept_px=intercept, r2=r2, points=n)


def hfov_from_focal(width_px: float, focal_px: float) -> float:
    if width_px <= 0 or focal_px <= 0:
        raise AutoCalibrationError("Invalid frame width or focal length.")
    return degrees(2.0 * atan((width_px / 2.0) / focal_px))


def sweep_amplitude(width_px: float, focal_px: float) -> float:
    """Largest symmetric sweep (deg) that keeps the dot in the middle 70 % of the frame."""
    half_span = 0.35 * width_px
    return max(2.0, min(10.0, degrees(atan(half_span / max(focal_px, 1e-6)))))


def _probe(measure: Measure, pan: float, tilt: float, axis: str) -> float:
    """Return pixels moved per degree of command along ``axis`` (signed)."""
    step = PROBE_STEP_DEG
    for _ in range(3):
        if axis == "pan":
            a, b = measure(pan - step, tilt), measure(pan + step, tilt)
        else:
            a, b = measure(pan, tilt - step), measure(pan, tilt + step)
        if a is None or b is None:
            step /= 2.0
            continue
        moved = (b[0] - a[0]) if axis == "pan" else (b[1] - a[1])
        if abs(moved) >= MIN_MOVE_PX:
            return moved / (2.0 * step)
        step *= 2.0
    raise AutoCalibrationError(
        f"The laser dot did not move clearly when the {axis} servo moved. "
        "Check the servo power and wiring, then try again."
    )


def _center(
    measure: Measure,
    pan: float,
    tilt: float,
    target: Point,
    pan_px_per_deg: float,
    tilt_px_per_deg: float,
) -> tuple[float, float]:
    for _ in range(CENTER_MAX_ITER):
        dot = measure(pan, tilt)
        if dot is None:
            raise AutoCalibrationError(
                "Lost the laser dot while centring. Dim the room or move the laser "
                "onto a plain wall, then try again."
            )
        ex, ey = dot[0] - target[0], dot[1] - target[1]
        if (ex * ex + ey * ey) ** 0.5 <= CENTER_TOLERANCE_PX:
            return pan, tilt
        pan -= CENTER_GAIN * ex / pan_px_per_deg
        tilt -= CENTER_GAIN * ey / tilt_px_per_deg
    raise AutoCalibrationError("The laser dot did not settle on the image centre.")


def _sweep(
    measure: Measure, pan: float, tilt: float, axis: str, amplitude: float
) -> AxisFit | None:
    offsets = [amplitude * (2.0 * i / (SWEEP_POINTS - 1) - 1.0) for i in range(SWEEP_POINTS)]
    commands: list[float] = []
    pixels: list[float] = []
    for offset in offsets:
        dot = measure(pan + offset, tilt) if axis == "pan" else measure(pan, tilt + offset)
        if dot is None:
            continue
        commands.append(offset)
        pixels.append(dot[0] if axis == "pan" else dot[1])
    if len(commands) < MIN_FIT_POINTS:
        return None
    return fit_axis(commands, pixels)


def _fit_offset(fit: AxisFit, target_px: float) -> float:
    """Command offset (deg) from the sweep centre that the fit puts on ``target_px``."""
    offset = degrees(atan((target_px - fit.intercept_px) / fit.slope_px))
    return offset if abs(offset) <= 2.0 else 0.0


def calibrate_rig(
    measure: Measure,
    frame_width: int,
    frame_height: int,
    *,
    start: Point = (0.0, 0.0),
) -> RigCalibration:
    """Find axis signs, the centre command and the effective FOV.

    ``measure(pan, tilt)`` must command the gimbal to the given raw angles
    (degrees, before any inversion), wait for it to settle and return the
    laser dot's pixel position in the uncropped camera frame.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise AutoCalibrationError("The camera did not report a frame size.")
    pan, tilt = start
    if measure(pan, tilt) is None:
        raise AutoCalibrationError(
            "Could not see the laser dot. Point the gimbal at a plain wall, dim the "
            "room a little and keep the dot inside the camera view, then try again."
        )
    pan_rate = _probe(measure, pan, tilt, "pan")
    tilt_rate = _probe(measure, pan, tilt, "tilt")
    target = (frame_width / 2.0, frame_height / 2.0)
    pan, tilt = _center(measure, pan, tilt, target, pan_rate, tilt_rate)

    rough_focal = abs(pan_rate) * degrees(1.0)
    amplitude = sweep_amplitude(frame_width, rough_focal)
    pan_fit = _sweep(measure, pan, tilt, "pan", amplitude)
    if pan_fit is None or pan_fit.r2 < MIN_R2:
        raise AutoCalibrationError(
            "The pan sweep was too noisy to measure the field of view. Keep the "
            "camera still and the dot on a flat surface, then try again."
        )
    tilt_amplitude = sweep_amplitude(frame_height, abs(tilt_rate) * degrees(1.0))
    tilt_fit = _sweep(measure, pan, tilt, "tilt", tilt_amplitude)

    hfov = hfov_from_focal(frame_width, pan_fit.focal_px)
    if not MIN_HFOV_DEG <= hfov <= MAX_HFOV_DEG:
        raise AutoCalibrationError(
            f"Measured a field of view of {hfov:.1f} degrees, which is not plausible. "
            "Check that the camera is fixed and the laser moves with the gimbal."
        )
    notes: list[str] = []
    # The sweep fits average out pixel noise, so they place the centre more
    # precisely than the last step of the feedback loop.
    pan += _fit_offset(pan_fit, target[0])
    invert_tilt = tilt_rate < 0
    if tilt_fit is not None and tilt_fit.r2 >= MIN_R2:
        invert_tilt = tilt_fit.inverted
        tilt += _fit_offset(tilt_fit, target[1])
        ratio = tilt_fit.focal_px / pan_fit.focal_px
        if abs(ratio - 1.0) > AXIS_MISMATCH_WARN:
            notes.append(
                f"Tilt moves the dot {ratio:.2f}x as far as pan per degree; the tilt "
                "servo may be geared or scaled differently."
            )
    else:
        notes.append("The tilt sweep was noisy; tilt direction comes from the first probe.")
    return RigCalibration(
        center_pan_deg=pan,
        center_tilt_deg=tilt,
        invert_pan=pan_fit.inverted,
        invert_tilt=invert_tilt,
        hfov_deg=hfov,
        frame_width=frame_width,
        frame_height=frame_height,
        pan_fit=pan_fit,
        tilt_fit=tilt_fit,
        notes=notes,
    )
