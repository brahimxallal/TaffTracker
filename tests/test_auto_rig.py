from __future__ import annotations

import random
from math import atan, degrees, radians, tan

import pytest

from src.calibration.auto_rig import (
    AutoCalibrationError,
    calibrate_rig,
    fit_axis,
    hfov_from_focal,
)

WIDTH, HEIGHT = 640, 480


class SimRig:
    """A fixed camera watching a gimbal-mounted laser on a flat wall."""

    def __init__(
        self,
        *,
        hfov=62.0,
        invert_pan=False,
        invert_tilt=True,
        pan_zero=4.3,
        tilt_zero=-2.1,
        servo_scale=1.0,
        noise_px=0.3,
        seed=7,
    ):
        self.focal = (WIDTH / 2) / tan(radians(hfov / 2))
        self.pan_sign = -1.0 if invert_pan else 1.0
        self.tilt_sign = -1.0 if invert_tilt else 1.0
        self.pan_zero, self.tilt_zero = pan_zero, tilt_zero
        self.scale = servo_scale
        self.noise = noise_px
        self.random = random.Random(seed)
        self.moves = 0

    def __call__(self, pan, tilt):
        self.moves += 1
        a = radians(self.scale * (pan - self.pan_zero))
        b = radians(self.scale * (tilt - self.tilt_zero))
        x = WIDTH / 2 + self.pan_sign * self.focal * tan(a)
        y = HEIGHT / 2 + self.tilt_sign * self.focal * tan(b)
        if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
            return None
        return (
            x + self.random.gauss(0, self.noise),
            y + self.random.gauss(0, self.noise),
        )


@pytest.mark.parametrize("invert_pan", [False, True])
@pytest.mark.parametrize("invert_tilt", [False, True])
def test_finds_directions_centre_and_fov(invert_pan, invert_tilt):
    rig = SimRig(invert_pan=invert_pan, invert_tilt=invert_tilt)
    result = calibrate_rig(rig, WIDTH, HEIGHT)
    assert result.invert_pan is invert_pan
    assert result.invert_tilt is invert_tilt
    assert result.center_pan_deg == pytest.approx(4.3, abs=0.15)
    assert result.center_tilt_deg == pytest.approx(-2.1, abs=0.15)
    assert result.hfov_deg == pytest.approx(62.0, abs=0.5)
    assert result.pan_fit.r2 > 0.999
    assert result.notes == []
    assert rig.moves < 60


def test_fov_includes_servo_scale_error():
    # A servo that turns 10 % further than commanded needs a narrower effective FOV.
    rig = SimRig(servo_scale=1.10)
    result = calibrate_rig(rig, WIDTH, HEIGHT)
    expected = degrees(2 * atan((WIDTH / 2) / (rig.focal * 1.10)))
    assert result.hfov_deg == pytest.approx(expected, abs=1.0)
    assert result.hfov_deg < 62.0


def test_wide_and_narrow_lenses():
    for hfov in (40.0, 100.0):
        result = calibrate_rig(SimRig(hfov=hfov, pan_zero=1.0, tilt_zero=0.5), WIDTH, HEIGHT)
        assert result.hfov_deg == pytest.approx(hfov, rel=0.03)


def test_missing_dot_says_what_to_do():
    with pytest.raises(AutoCalibrationError, match="Could not see the laser dot"):
        calibrate_rig(lambda pan, tilt: None, WIDTH, HEIGHT)


def test_servo_that_does_not_move_is_reported():
    with pytest.raises(AutoCalibrationError, match="pan servo"):
        calibrate_rig(lambda pan, tilt: (100.0, 100.0), WIDTH, HEIGHT)


def test_noisy_sweep_is_refused_instead_of_guessed():
    rig = SimRig(noise_px=25.0, seed=3)
    with pytest.raises(AutoCalibrationError):
        calibrate_rig(rig, WIDTH, HEIGHT)


def test_tilt_axis_scale_mismatch_is_noted():
    class Geared(SimRig):
        def __call__(self, pan, tilt):
            return super().__call__(pan, self.tilt_zero + 1.4 * (tilt - self.tilt_zero))

    result = calibrate_rig(Geared(), WIDTH, HEIGHT)
    assert any("Tilt moves the dot" in note for note in result.notes)


def test_fit_axis_and_fov_math():
    fit = fit_axis(
        [-5.0, 0.0, 5.0], [100.0 - 500 * tan(radians(5)), 100.0, 100.0 + 500 * tan(radians(5))]
    )
    assert fit.focal_px == pytest.approx(500.0)
    assert not fit.inverted and fit.r2 == pytest.approx(1.0)
    assert hfov_from_focal(1000, 500) == pytest.approx(90.0)
    with pytest.raises(AutoCalibrationError):
        fit_axis([1.0, 1.0], [5.0, 6.0])
