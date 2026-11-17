"""Shared scrcpy camera policy; no camera, GPU or subprocess imports."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

from src.config import ScrcpyConfig

if TYPE_CHECKING:
    from src.capture.scrcpy import ScrcpyRuntimeConfig

MIN_CAMERA_FPS = 60


def validate_camera_rate(config: ScrcpyConfig | ScrcpyRuntimeConfig) -> None:
    if config.video_source != "camera":
        return
    if config.camera_fps < MIN_CAMERA_FPS or (
        config.max_fps is not None and config.max_fps < MIN_CAMERA_FPS
    ):
        raise ValueError("scrcpy camera requires at least 60 FPS; remove any lower FPS cap.")


def select_camera_mode[ConfigT: (ScrcpyConfig, ScrcpyRuntimeConfig)](
    listing: str,
    config: ConfigT,
) -> ConfigT:
    """Choose a reported mode on the requested lens/size, never below 60 FPS.

    Camera2 declarations are advisory (including scrcpy's per-size high-speed
    listings). A successful selection must still be checked on the real stream.
    Explicit manual settings allow devices with incomplete capability reports.
    """
    validate_camera_rate(config)
    if config.video_source != "camera" or not config.camera_auto_fps:
        return config
    if not config.camera_size:
        raise ValueError("Automatic scrcpy FPS selection requires an explicit camera_size.")
    selected_id = (config.camera_id or "").strip() or None
    active_id = None
    regular_fps: list[int] = []
    high_speed = False
    candidates: list[tuple[int, bool]] = []
    for line in listing.splitlines():
        header = re.search(r"--camera-id=(\S+)\s+\((\w+),", line)
        if header:
            active_id, facing = header.groups()
            if selected_id is None and facing == config.camera_facing:
                selected_id = active_id
            rates = re.search(r"fps=\{([\d, ]+)\}", line)
            regular_fps = [int(n) for n in rates[1].split(",")] if rates else []
            high_speed = False
            continue
        if active_id != selected_id or active_id is None:
            continue
        if "High speed capture" in line:
            high_speed = True
            continue
        size = re.search(r"^\s*- (\d+x\d+)(?:\s+\(fps=\{([\d, ]+)\}\))?", line)
        if size is None or size[1] != config.camera_size:
            continue
        rates_for_size = (
            [int(n) for n in size[2].split(",")] if high_speed and size[2] else regular_fps
        )
        if high_speed and not size[2]:
            continue
        candidates.extend(
            (fps, high_speed)
            for fps in rates_for_size
            if MIN_CAMERA_FPS <= fps <= config.camera_fps
        )
    if not candidates:
        raise ValueError(
            f"No reported camera mode at 60 FPS or higher for camera "
            f"{selected_id or config.camera_facing}, {config.camera_size}. "
            "Run 'launch.bat scrcpy modes' to inspect sizes/rates. "
            "For a known vendor mode, set camera_auto_fps: false with its FPS/high-speed settings."
        )
    # Prefer regular Camera2 when both session types advertise the same rate.
    fps, high_speed = max(candidates, key=lambda item: (item[0], not item[1]))
    return replace(
        config,
        camera_id=selected_id,
        camera_fps=fps,
        camera_high_speed=high_speed,
        camera_auto_fps=False,
    )


def build_preview_args(config: ScrcpyConfig) -> list[str]:
    """Use the same camera/codec configuration as direct tracking capture."""
    validate_camera_rate(config)
    if config.video_source != "camera":
        raise ValueError("Wireless camera preview requires scrcpy.video_source: camera.")
    args = [
        "--video-source=camera",
        f"--camera-fps={config.camera_fps}",
        f"--video-codec={config.video_codec}",
        f"--video-bit-rate={config.video_bit_rate}",
        "--video-buffer=0",
        "--hwdec=auto",
        "--no-audio",
        "--no-control",
        "--no-downsize-on-error",
        "--print-fps",
        "--window-title=Wireless phone camera",
    ]
    if config.camera_id:
        args.append(f"--camera-id={config.camera_id}")
    else:
        args.append(f"--camera-facing={config.camera_facing}")
    if config.camera_size:
        args.append(f"--camera-size={config.camera_size}")
    elif config.camera_ar:
        args.append(f"--camera-ar={config.camera_ar}")
    if config.camera_high_speed:
        args.append("--camera-high-speed")
    if config.camera_torch:
        args.append("--camera-torch")
    for name in ("max_fps", "camera_zoom", "video_encoder", "video_codec_options"):
        value = getattr(config, name)
        if value is not None:
            args.append(f"--{name.replace('_', '-')}={value}")
    if config.capture_orientation:
        # Keep Camera2's encoder surface direct, including in high-speed sessions.
        args.append(f"--orientation={config.capture_orientation}")
    if config.angle not in (None, 0.0):
        raise ValueError("scrcpy.angle must be unset/0 for the calibrated camera path.")
    if config.stay_awake:
        args.append("--stay-awake")
    if not config.power_on:
        args.append("--no-power-on")
    return args
