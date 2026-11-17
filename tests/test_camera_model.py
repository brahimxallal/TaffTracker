from math import degrees, isclose, radians, tan

import pytest

from src.calibration import camera_model
from src.calibration.camera_model import CameraModel


@pytest.mark.unit
def test_identity_camera_model_maps_center_to_zero_angle() -> None:
    model = CameraModel.identity(640, 640)

    angle_x, angle_y = model.pixel_to_angle(320.0, 320.0)

    assert isclose(angle_x, 0.0, abs_tol=1e-9)
    assert isclose(angle_y, 0.0, abs_tol=1e-9)


@pytest.mark.unit
def test_identity_camera_model_maps_right_edge_to_positive_angle() -> None:
    model = CameraModel.identity(640, 640)

    angle_x, _ = model.pixel_to_angle(640.0, 320.0)

    assert angle_x > 0.0


# --- from_fov tests ---


@pytest.mark.unit
def test_from_fov_center_maps_to_zero_angle() -> None:
    model = CameraModel.from_fov(66.2, 640, 640)

    angle_x, angle_y = model.pixel_to_angle(320.0, 320.0)

    assert isclose(angle_x, 0.0, abs_tol=1e-9)
    assert isclose(angle_y, 0.0, abs_tol=1e-9)


@pytest.mark.unit
def test_from_fov_computes_correct_focal_length() -> None:
    """For 66.2 deg HFOV at 640px, fx should be ~491.7."""
    model = CameraModel.from_fov(66.2, 640, 640)
    fx = float(model._calibration.camera_matrix[0, 0])
    expected_fx = 320.0 / tan(radians(66.2 / 2.0))

    assert isclose(fx, expected_fx, rel_tol=1e-6)
    assert isclose(fx, 491.7, rel_tol=0.01)


@pytest.mark.unit
def test_from_fov_edge_angle_matches_half_fov() -> None:
    """Right edge of frame should map to approximately half the FOV."""
    hfov = 66.2
    model = CameraModel.from_fov(hfov, 640, 640)

    angle_x, _ = model.pixel_to_angle(640.0, 320.0)

    assert isclose(degrees(angle_x), hfov / 2.0, rel_tol=0.01)


@pytest.mark.unit
def test_from_fov_wider_fov_gives_larger_angles() -> None:
    """Wider FOV → same pixel offset produces larger angle."""
    narrow = CameraModel.from_fov(50.0, 640, 640)
    wide = CameraModel.from_fov(90.0, 640, 640)

    narrow_angle, _ = narrow.pixel_to_angle(480.0, 320.0)
    wide_angle, _ = wide.pixel_to_angle(480.0, 320.0)

    assert wide_angle > narrow_angle


@pytest.mark.unit
def test_from_fov_velocity_scaling() -> None:
    """Wider FOV → same px/s velocity produces larger angular velocity."""
    narrow = CameraModel.from_fov(50.0, 640, 640)
    wide = CameraModel.from_fov(90.0, 640, 640)

    narrow_vx, _ = narrow.pixel_velocity_to_angular(100.0, 0.0)
    wide_vx, _ = wide.pixel_velocity_to_angular(100.0, 0.0)

    assert wide_vx > narrow_vx


@pytest.mark.unit
def test_angular_velocity_to_pixel_velocity_round_trip() -> None:
    model = CameraModel.from_fov(72.0, 640, 640)

    dx_px, dy_px = model.angular_velocity_to_pixel_velocity(0.2, -0.1, 0.5)

    vx_rad_s, vy_rad_s = model.pixel_velocity_to_angular(dx_px / 0.5, dy_px / 0.5)

    assert isclose(vx_rad_s, -0.2, rel_tol=1e-6)
    assert isclose(vy_rad_s, 0.1, rel_tol=1e-6)


@pytest.mark.unit
def test_positive_pan_velocity_moves_stationary_target_left_in_image() -> None:
    model = CameraModel.from_fov(72.0, 640, 640)

    dx_px, dy_px = model.angular_velocity_to_pixel_velocity(0.1, 0.0, 0.2)

    assert dx_px < 0.0
    assert isclose(dy_px, 0.0, abs_tol=1e-9)


# --- load() tests ---


# --- image_size and focal_length_px ---


@pytest.mark.unit
def test_image_size_property() -> None:
    model = CameraModel.from_fov(72.0, 1280, 720)
    assert model.image_size == (1280, 720)


@pytest.mark.unit
def test_focal_length_px_from_fov() -> None:
    model = CameraModel.from_fov(90.0, 640, 640)
    expected_fx = (640 / 2.0) / tan(radians(45.0))
    assert isclose(model.focal_length_px, expected_fx, rel_tol=1e-5)


@pytest.mark.unit
def test_focal_lengths_px_returns_both_axes() -> None:
    model = CameraModel.from_fov(90.0, 640, 480)

    assert model.focal_lengths_px == pytest.approx((320.0, 320.0))


def test_landscape_letterbox_preserves_existing_square_aiming():
    geometry = camera_model.FrameGeometry.letterbox((640, 480), (640, 640))
    model = CameraModel.from_fov(66.2, 640, 480).with_geometry(geometry)
    legacy = CameraModel.from_fov(66.2, 640, 640)

    assert geometry.crop_rect == (0, 0, 640, 480)
    assert geometry.padding == (0, 80)
    assert model.image_size == (640, 640)
    for point in ((320, 320), (500, 240), (100, 400)):
        assert model.pixel_to_angle(*point) == pytest.approx(legacy.pixel_to_angle(*point))


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_rotated_cropped_letterbox_preserves_source_aiming_and_velocity(rotation):
    source = CameraModel.from_fov(72.0, 1280, 720)
    rotated_size = (1280, 720) if rotation % 2 == 0 else (720, 1280)
    rw, rh = rotated_size
    geometry = camera_model.FrameGeometry.letterbox(
        (1280, 720),
        (640, 640),
        rotation_quarter_turns=rotation,
        crop_rect=(80, 50, rw - 120, rh - 100),
    )
    model = source.with_geometry(geometry)
    # Optical centre plus a known ray offset remains the same physical aim
    # after software rotation, crop, rounded resize and padding.
    source_pixel = (800.0, 420.0)
    processed_pixel = geometry.transform_point(*source_pixel)
    assert model.pixel_to_angle(*processed_pixel) == pytest.approx(
        source.pixel_to_angle(*source_pixel), abs=1e-7
    )
    dx, dy = source.angular_velocity_to_pixel_velocity(0.2, -0.1, 0.5)
    expected_delta = geometry.transform_vector(dx, dy)
    delta = model.angular_velocity_to_pixel_velocity(0.2, -0.1, 0.5)
    assert delta == pytest.approx(expected_delta, abs=1e-5)
    assert model.pixel_velocity_to_angular(delta[0] / 0.5, delta[1] / 0.5) == pytest.approx(
        (-0.2, 0.1), abs=1e-7
    )


def test_portrait_crop_uses_raw_frame_intrinsics():
    geometry = camera_model.FrameGeometry.letterbox((640, 480), (640, 640), portrait_mode=True)
    source = CameraModel.from_fov(66.2, 640, 480)
    model = source.with_geometry(geometry)

    assert geometry.crop_rect == (140, 0, 360, 480)
    assert geometry.scaled_size == (480, 640)
    assert geometry.padding == (80, 0)
    assert model.pixel_to_angle(*geometry.transform_point(400, 300)) == pytest.approx(
        source.pixel_to_angle(400, 300), abs=1e-7
    )


def test_letterbox_uses_actual_rounded_scale_per_axis():
    geometry = camera_model.FrameGeometry.letterbox((853, 480), (640, 640))
    source = CameraModel.from_fov(66.2, 853, 480)
    model = source.with_geometry(geometry)
    fx, fy = source.focal_lengths_px

    assert geometry.scale_xy == pytest.approx((640 / 853, 360 / 480))
    assert model.focal_lengths_px == pytest.approx((fx * 640 / 853, fy * 360 / 480))


def test_geometry_rejects_crop_outside_rotated_source():
    with pytest.raises(ValueError, match="crop_rect"):
        camera_model.FrameGeometry.letterbox((640, 480), (640, 640), crop_rect=(600, 0, 100, 480))


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_reflected_rotated_geometry_preserves_physical_aiming_and_velocity(rotation):
    geometry = camera_model.FrameGeometry.letterbox(
        (1280, 720),
        (640, 640),
        rotation_quarter_turns=rotation,
        reflected=True,
    )
    source = CameraModel.from_fov(72.0, 1280, 720)
    model = source.with_geometry(geometry)
    pixel = (800.0, 420.0)
    assert model.pixel_to_angle(*geometry.transform_point(*pixel)) == pytest.approx(
        source.pixel_to_angle(*pixel), abs=1e-7
    )
    source_delta = source.angular_velocity_to_pixel_velocity(0.2, -0.1, 0.5)
    delta = model.angular_velocity_to_pixel_velocity(0.2, -0.1, 0.5)
    assert delta == pytest.approx(geometry.transform_vector(*source_delta), abs=1e-5)
    assert model.pixel_velocity_to_angular(delta[0] / 0.5, delta[1] / 0.5) == pytest.approx(
        (-0.2, 0.1), abs=1e-7
    )
