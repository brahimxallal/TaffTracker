from __future__ import annotations

from dataclasses import dataclass
from math import atan2, hypot, radians, tan

import numpy as np


@dataclass(frozen=True, slots=True)
class FrameGeometry:
    """Source-to-inference transform in continuous image coordinates.

    ``source_size`` is the actual frame returned by the capture backend; FOV
    describes that frame before these operations. Optional horizontal reflection
    precedes clockwise quarter turns, crop, rounded resize and left/top padding.
    Pixel coordinates use image edges (centre = width/2, height/2), as do YOLO
    keypoints and the existing pinhole model. This is metadata, never pixels.
    """

    source_size: tuple[int, int]
    output_size: tuple[int, int]
    rotation_quarter_turns: int
    crop_rect: tuple[int, int, int, int]
    scaled_size: tuple[int, int]
    padding: tuple[int, int]
    reflected: bool = False

    def __post_init__(self) -> None:
        if any(value <= 0 for value in (*self.source_size, *self.output_size, *self.scaled_size)):
            raise ValueError("FrameGeometry dimensions must be positive")
        if self.rotation_quarter_turns not in (0, 1, 2, 3):
            raise ValueError("FrameGeometry.rotation_quarter_turns must be 0, 1, 2 or 3")
        if not isinstance(self.reflected, bool):
            raise ValueError("FrameGeometry.reflected must be a boolean")
        rw, rh = self.source_size
        if self.rotation_quarter_turns % 2:
            rw, rh = rh, rw
        x, y, width, height = self.crop_rect
        if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > rw or y + height > rh:
            raise ValueError("FrameGeometry.crop_rect must fit inside the rotated source")
        left, top = self.padding
        if (
            left < 0
            or top < 0
            or left + self.scaled_size[0] > self.output_size[0]
            or top + self.scaled_size[1] > self.output_size[1]
        ):
            raise ValueError("FrameGeometry.padding and scaled_size must fit inside output_size")

    @classmethod
    def letterbox(
        cls,
        source_size: tuple[int, int],
        output_size: tuple[int, int],
        *,
        rotation_quarter_turns: int = 0,
        reflected: bool = False,
        crop_rect: tuple[int, int, int, int] | None = None,
        portrait_mode: bool = False,
    ) -> FrameGeometry:
        width, height = source_size
        if rotation_quarter_turns % 2:
            width, height = height, width
        if width <= 0 or height <= 0 or min(output_size) <= 0:
            raise ValueError("FrameGeometry dimensions must be positive")
        if crop_rect is None:
            # Preserve the legacy DroidCam portrait strip exactly.
            active_width = (
                max(1, int(height * (height / width)))
                if portrait_mode and width > height
                else width
            )
            crop_rect = ((width - active_width) // 2, 0, active_width, height)
        _, _, crop_width, crop_height = crop_rect
        if crop_width <= 0 or crop_height <= 0:
            raise ValueError("FrameGeometry.crop_rect dimensions must be positive")
        scale = min(output_size[0] / crop_width, output_size[1] / crop_height)
        scaled_size = (max(1, round(crop_width * scale)), max(1, round(crop_height * scale)))
        padding = ((output_size[0] - scaled_size[0]) // 2, (output_size[1] - scaled_size[1]) // 2)
        return cls(
            source_size,
            output_size,
            rotation_quarter_turns,
            crop_rect,
            scaled_size,
            padding,
            reflected,
        )

    @property
    def scale_xy(self) -> tuple[float, float]:
        return self.scaled_size[0] / self.crop_rect[2], self.scaled_size[1] / self.crop_rect[3]

    def transform_vector(self, x: float, y: float) -> tuple[float, float]:
        if self.reflected:
            x = -x
        if self.rotation_quarter_turns == 1:
            x, y = -y, x
        elif self.rotation_quarter_turns == 2:
            x, y = -x, -y
        elif self.rotation_quarter_turns == 3:
            x, y = y, -x
        sx, sy = self.scale_xy
        return x * sx, y * sy

    def transform_point(self, x: float, y: float) -> tuple[float, float]:
        width, height = self.source_size
        if self.reflected:
            x = width - x
        if self.rotation_quarter_turns == 1:
            x, y = height - y, x
        elif self.rotation_quarter_turns == 2:
            x, y = width - x, height - y
        elif self.rotation_quarter_turns == 3:
            x, y = y, width - x
        sx, sy = self.scale_xy
        return (
            (x - self.crop_rect[0]) * sx + self.padding[0],
            (y - self.crop_rect[1]) * sy + self.padding[1],
        )

    def transform_matrix(self) -> np.ndarray:
        """Return the affine image transform; computed only on geometry changes."""
        origin_x, origin_y = self.transform_point(0, 0)
        xx, xy = self.transform_vector(1, 0)
        yx, yy = self.transform_vector(0, 1)
        return np.array([[xx, yx, origin_x], [xy, yy, origin_y], [0, 0, 1]], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    camera_matrix: np.ndarray
    image_size: tuple[int, int]


class CameraModel:
    """Pinhole camera model used for pixel <-> angle conversion.

    Built from a single FOV value (preferred) or as an identity fallback
    for video-mode tests. Lens distortion correction has been removed —
    the deployed phone-camera-on-gimbal mount does not produce visible
    distortion at the working distances, and the prior checkerboard
    calibration path was never reliably reproducible.
    """

    def __init__(self, calibration: CameraCalibration) -> None:
        self._calibration = calibration
        # Cache the inverse once, including any axis swaps/signs from rotation.
        matrix = calibration.camera_matrix
        self._projection = tuple(float(value) for value in matrix[:2, :2].flat)
        self._inverse_projection = tuple(
            float(value) for value in np.linalg.inv(matrix[:2, :2]).flat
        )

    def with_geometry(self, geometry: FrameGeometry) -> CameraModel:
        if self.image_size != geometry.source_size:
            raise ValueError("FrameGeometry.source_size must match camera calibration image_size")
        return CameraModel(
            CameraCalibration(
                geometry.transform_matrix() @ self._calibration.camera_matrix,
                geometry.output_size,
            )
        )

    @classmethod
    def identity(cls, width: int, height: int) -> CameraModel:
        camera_matrix = np.array(
            [
                [float(width), 0.0, width / 2.0],
                [0.0, float(height), height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        return cls(CameraCalibration(camera_matrix, (width, height)))

    @classmethod
    def from_fov(cls, hfov_degrees: float, width: int, height: int) -> CameraModel:
        """Create camera model from horizontal field-of-view in degrees."""
        fx = (width / 2.0) / tan(radians(hfov_degrees / 2.0))
        fy = fx  # square pixels assumed
        camera_matrix = np.array(
            [[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return cls(CameraCalibration(camera_matrix, (width, height)))

    @property
    def image_size(self) -> tuple[int, int]:
        return self._calibration.image_size

    @property
    def focal_length_px(self) -> float:
        """Return horizontal focal length in pixels."""
        return self.focal_lengths_px[0]

    @property
    def focal_lengths_px(self) -> tuple[float, float]:
        """Return horizontal and vertical focal lengths in pixels."""
        a, b, c, d = self._projection
        return hypot(a, b), hypot(c, d)

    def pixel_to_angle(self, px: float, py: float) -> tuple[float, float]:
        # Pinhole projection maps image offsets directly into angular
        # offsets; homography would be incorrect for pan/tilt motion.
        cx = float(self._calibration.camera_matrix[0, 2])
        cy = float(self._calibration.camera_matrix[1, 2])
        a, b, c, d = self._inverse_projection
        x, y = px - cx, py - cy
        return atan2(a * x + b * y, 1.0), atan2(c * x + d * y, 1.0)

    def pixel_velocity_to_angular(self, vx_pps: float, vy_pps: float) -> tuple[float, float]:
        """Convert pixel velocity (px/sec) to angular velocity (rad/sec) using focal length."""
        a, b, c, d = self._inverse_projection
        return a * vx_pps + b * vy_pps, c * vx_pps + d * vy_pps

    def angular_velocity_to_pixel_velocity(
        self,
        omega_pan_rad_s: float,
        omega_tilt_rad_s: float,
        dt_s: float,
    ) -> tuple[float, float]:
        """Convert camera angular velocity into image-plane pixel delta over ``dt_s``.

        Positive camera pan/tilt rotates the camera in the same positive sense
        as ``pixel_to_angle``. A world-stationary target therefore appears to
        move in the opposite image direction, so the returned delta is the raw
        image motion induced by camera ego-motion.
        """
        if dt_s <= 0.0:
            return 0.0, 0.0
        a, b, c, d = self._projection
        return (
            -(a * omega_pan_rad_s + b * omega_tilt_rad_s) * dt_s,
            -(c * omega_pan_rad_s + d * omega_tilt_rad_s) * dt_s,
        )
