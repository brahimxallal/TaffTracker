from dataclasses import replace

import pytest

from src.config import ScrcpyConfig
from src.scrcpy_options import build_preview_args, select_camera_mode

CAMERAS = """[server] INFO: List of cameras:
    --camera-id=0    (back, 4000x3000, fps={15, 30, 60}, zoom-range=[1.0, 10.0])
        - 1920x1080
        - 1280x720
      High speed capture (--camera-high-speed):
        - 1280x720 (fps={120, 240})
    --camera-id=1    (front, 3200x2400, fps={15, 30})
        - 1280x720
"""


def test_auto_prefers_120_and_can_request_240_without_changing_lens_or_size():
    config = ScrcpyConfig()
    mode = select_camera_mode(CAMERAS, config)
    assert (mode.camera_id, mode.camera_size, mode.camera_fps, mode.camera_high_speed) == (
        "0",
        "1280x720",
        120,
        True,
    )
    assert not mode.camera_auto_fps
    assert select_camera_mode(CAMERAS, replace(config, camera_fps=240)).camera_fps == 240


def test_auto_uses_regular_60_when_high_speed_not_available_at_configured_size():
    mode = select_camera_mode(CAMERAS, ScrcpyConfig(camera_size="1920x1080"))
    assert (mode.camera_fps, mode.camera_high_speed) == (60, False)


def test_high_speed_source_can_be_capped_to_60_without_a_regular_60_mode():
    listing = CAMERAS.replace("fps={15, 30, 60}", "fps={15, 30}")
    mode = select_camera_mode(listing, ScrcpyConfig(max_fps=60))
    assert mode.camera_fps == 120 and mode.max_fps == 60


def test_auto_never_falls_back_to_30_or_another_camera():
    with pytest.raises(ValueError, match="60 FPS"):
        select_camera_mode(CAMERAS, ScrcpyConfig(camera_id="1"))
    with pytest.raises(ValueError, match="camera"):
        select_camera_mode(CAMERAS, ScrcpyConfig(camera_id="missing"))


def test_facing_selection_stays_on_first_matching_lens():
    with pytest.raises(ValueError, match="60 FPS"):
        select_camera_mode(CAMERAS, ScrcpyConfig(camera_id=None, camera_facing="front"))


def test_unknown_listing_does_not_claim_a_supported_mode():
    with pytest.raises(ValueError, match="camera"):
        select_camera_mode("[server] camera access denied", ScrcpyConfig())


def test_explicit_manual_mode_allows_vendor_modes_missing_from_listing():
    config = ScrcpyConfig(camera_auto_fps=False, camera_fps=120, camera_high_speed=True)
    assert select_camera_mode("", config) == config


def test_preview_shares_settings_and_rotates_on_client_for_high_speed():
    config = ScrcpyConfig(
        camera_auto_fps=False,
        camera_fps=120,
        camera_high_speed=True,
        camera_id="0",
        camera_facing="front",
        capture_orientation="flip90",
        video_bit_rate=12_000_000,
        video_encoder="c2.vendor.avc.encoder",
        camera_torch=True,
        camera_zoom=1.5,
    )
    args = build_preview_args(config)
    assert "--camera-fps=120" in args
    assert "--camera-high-speed" in args
    assert "--camera-id=0" in args
    assert not any(arg.startswith("--camera-facing=") for arg in args)
    assert "--orientation=flip90" in args
    assert not any(arg.startswith("--capture-orientation=") for arg in args)
    assert "--video-bit-rate=12000000" in args
    assert "--video-encoder=c2.vendor.avc.encoder" in args
    assert "--camera-torch" in args
    assert "--camera-zoom=1.5" in args
    assert "--video-buffer=0" in args
    assert "--hwdec=auto" in args
    assert "--no-downsize-on-error" in args
    assert "--no-audio" in args and "--no-control" in args


@pytest.mark.parametrize("changes", [{"camera_fps": 30}, {"max_fps": 30.0}])
def test_preview_rejects_sub_60_configuration(changes):
    with pytest.raises(ValueError, match="60 FPS"):
        build_preview_args(replace(ScrcpyConfig(), **changes))


def test_size_and_aspect_ratio_are_not_combined():
    args = build_preview_args(ScrcpyConfig(camera_ar="16:9"))
    assert "--camera-size=1280x720" in args
    assert not any(arg.startswith("--camera-ar=") for arg in args)
