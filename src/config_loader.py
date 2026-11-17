"""Load runtime configuration from config.yaml with CLI overrides."""

from __future__ import annotations

import argparse
import logging
from dataclasses import fields, is_dataclass, replace
from functools import cache
from math import isfinite
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

import yaml

from src.calibration.laser_boresight import load_boresight
from src.calibration.record import check_geometry, load_record
from src.config import (
    CameraConfig,
    CommConfig,
    DroidCamConfig,
    GimbalConfig,
    LaserBoresightConfig,
    LaserConfig,
    ModelConfig,
    Orientation,
    PhoneCameraConfig,
    PhoneImuConfig,
    PipelineConfig,
    PreflightConfig,
    RelayConfig,
    RuntimeFlags,
    RuntimePaths,
    ScrcpyConfig,
    SearchConfig,
    ServoControlConfig,
    adapt_tracking_for_fps,
    default_tracking_config,
)

LOGGER = logging.getLogger("config")


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load config.yaml and return as a dict. Returns empty dict if missing."""
    if not config_path.exists():
        return {}
    with open(config_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Invalid config; expected a YAML mapping")
    return data


def _parse_orientation(cam_cfg: dict[str, Any]) -> Orientation:
    """Resolve camera.orientation from YAML, honouring the legacy portrait_mode bool.

    Precedence: explicit ``orientation`` string > legacy ``portrait_mode`` bool >
    default (LANDSCAPE_NATIVE). Unknown values retain the legacy warning and
    fallback for direct callers; the config boundary rejects them first.
    """
    raw = cam_cfg.get("orientation")
    if raw is not None:
        try:
            return Orientation(str(raw).lower())
        except ValueError:
            valid = ", ".join(o.value for o in Orientation)
            LOGGER.warning(
                "Unknown camera.orientation '%s' (valid: %s); using landscape_native",
                raw,
                valid,
            )
            return Orientation.LANDSCAPE_NATIVE
    if "portrait_mode" in cam_cfg:
        return (
            Orientation.PORTRAIT if bool(cam_cfg["portrait_mode"]) else Orientation.LANDSCAPE_NATIVE
        )
    return Orientation.LANDSCAPE_NATIVE


def _overlay_dataclass(base, yaml_dict: dict[str, Any]):
    """Override fields on a frozen dataclass from a YAML dict, casting types."""
    if not yaml_dict:
        return base
    valid_keys = {f.name for f in fields(base)}
    hints = get_type_hints(type(base))
    overrides = {}
    for key, val in yaml_dict.items():
        if key not in valid_keys:
            LOGGER.warning("Unknown config key '%s' (ignored)", key)
            continue
        current = getattr(base, key)
        if val is None and type(None) in get_args(hints.get(key)):
            overrides[key] = None
        elif current is None:
            overrides[key] = val
        else:
            overrides[key] = type(current)(val)
    return replace(base, **overrides) if overrides else base


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"Invalid {field_name}={value!r}; expected true or false")


@cache
def _field_hints(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _validate_values(values: Any, cls: type, prefix: str = "") -> None:
    """Check declared types before YAML coercion and after GUI replacements."""
    if is_dataclass(values):
        values = {item.name: getattr(values, item.name) for item in fields(values)}
    if not isinstance(values, dict):
        raise ValueError(f"Invalid {prefix or 'config'}; expected a mapping")
    for key, hint in _field_hints(cls).items():
        if key not in values:
            continue
        name = f"{prefix}.{key}" if prefix else key
        # The public YAML section is named runtime, while PipelineConfig uses flags.
        if name == "flags":
            name = "runtime"
        value = values[key]
        args = get_args(hint)
        if value is None and type(None) in args:
            continue
        if type(None) in args:
            hint = next(arg for arg in args if arg is not type(None))
        if is_dataclass(hint):
            _validate_values(value, hint, name)
        elif hint is bool:
            _parse_bool(value, name)
        elif (
            hint is str
            and not isinstance(value, str)
            and not (name == "source" and type(value) is int)
        ):
            raise ValueError(f"Invalid {name}; expected a string")
        elif hint in (int, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid {name}; expected a finite {hint.__name__}")
            if not isfinite(value):
                raise ValueError(f"Invalid {name}; expected a finite number")
            if hint is int and not isinstance(value, int):
                raise ValueError(f"Invalid {name}; expected an integer")
        elif get_origin(hint) is Literal and value not in get_args(hint):
            raise ValueError(f"Invalid {name}={value!r}; expected one of {get_args(hint)}")
        elif hint is Orientation and str(value).lower() not in {o.value for o in Orientation}:
            # Enum instances are already normalized by _parse_orientation.
            if not isinstance(value, Orientation):
                raise ValueError(f"Invalid {name}={value!r}; expected a camera orientation")


def validate_config(config: PipelineConfig) -> None:
    """Shared validation boundary for YAML, CLI and GUI configuration changes."""
    _validate_values(config, PipelineConfig)

    def value_at(path: str):
        value = config
        for part in path.split("."):
            value = getattr(value, part)
        return value

    def require(path: str, condition: bool, expected: str) -> None:
        if not condition:
            name = path.replace("flags.", "runtime.")
            raise ValueError(f"Invalid {name}; expected {expected}")

    positive = (
        "camera.width",
        "camera.height",
        "camera.capture_width",
        "camera.capture_height",
        "camera.fps",
        "camera.buffer_size",
        "models.image_size",
        "comms.baud_rate",
        "tracking.process_noise",
        "tracking.measurement_noise",
        "tracking.tracker_birth_min_hits",
        "tracking.kalman.adaptive_r_min",
        "tracking.kalman.adaptive_r_max",
        "tracking.kalman.adaptive_r_speed_thresh",
        "comms.udp_redundancy",
        "tracking.smoothing.display_mincutoff",
        "tracking.smoothing.servo_mincutoff",
        "tracking.smoothing.dcutoff",
        "tracking.adaptive.detection_window",
        "tracking.adaptive.speed_window",
        "tracking.adaptive.min_detection_samples",
        "tracking.adaptive.min_speed_samples",
        "tracking.inference_schedule.detector_locked_stride",
        "tracking.inference_schedule.detector_max_prediction_age_ms",
        "tracking.inference_schedule.prediction_sigma_multiplier",
        "tracking.inference_schedule.prediction_max_uncertainty_deg",
        "tracking.inference_schedule.motion_max_residual_px",
        "preflight.window_size",
        "preflight.check_interval_frames",
        "preflight.frame_drop_sample_window",
        "relay.auto_fire_pulse_ms",
        "scrcpy.low_light_target_mean",
        "scrcpy.low_light_gamma",
    )
    nonnegative = (
        "tracking.hold_time_s",
        "tracking.max_lost_frames",
        "tracking.low_confidence_grace_frames",
        "tracking.adaptive.hold_time_min_s",
        "tracking.adaptive.hold_time_max_s",
        "tracking.kalman.max_consecutive_predictions",
        "tracking.kalman.max_consecutive_gated",
        "tracking.kalman.prediction_decay_start",
        "tracking.kalman.oru_cache_size",
        "tracking.smoothing.display_beta",
        "tracking.smoothing.servo_beta",
        "gimbal.kp",
        "gimbal.ki",
        "gimbal.kd",
        "gimbal.deadband_deg",
        "gimbal.slew_limit_dps",
        "gimbal.predictive_lead_s",
        "gimbal.predictive_lead_max_s",
        "gimbal.predictive_lead_max_measurement_age_ms",
        "gimbal.predictive_lead_max_std_px",
        "gimbal.pan_limit_deg",
        "gimbal.tilt_limit_deg",
        "servo_control.manual_accel_time_s",
        "servo_control.micro_relock_min_loss_s",
        "servo_control.micro_relock_window_s",
        "servo_control.manual_command_slew_limit_dps",
        "servo_control.auto_command_slew_limit_dps",
        "relay.pulse_ms",
        "search.start_after_s",
        "search.prediction_horizon_s",
        "preflight.warn_cooldown_s",
    )
    unit_interval = (
        "tracking.confidence_threshold",
        "tracking.lock_keep_confidence",
        "tracking.lock_acquire_confidence",
        "tracking.tracker_match_threshold",
        "tracking.tracker_track_threshold",
        "tracking.kalman.prediction_velocity_decay",
        "tracking.adaptive.reliability_low",
        "tracking.adaptive.reliability_high",
        "tracking.adaptive.conf_floor",
        "tracking.adaptive.conf_ceiling",
        "tracking.inference_schedule.detector_min_skip_confidence",
        "servo_control.derivative_filter_alpha",
        "servo_control.velocity_smoother_alpha",
        "servo_control.micro_relock_gain",
    )
    for path in positive:
        require(path, value_at(path) > 0, "> 0")
    for path in nonnegative:
        require(path, value_at(path) >= 0, ">= 0")
    for path in unit_interval:
        require(path, 0 <= value_at(path) <= 1, "0 <= value <= 1")
    require(
        "tracking.inference_schedule.motion_roi_max_size_px",
        32 <= config.tracking.inference_schedule.motion_roi_max_size_px <= 256,
        "32 <= value <= 256",
    )
    require(
        "tracking.inference_schedule.motion_min_points",
        4 <= config.tracking.inference_schedule.motion_min_points <= 32,
        "4 <= value <= 32",
    )
    for path in ("gimbal.kp_far", "gimbal.kp_near"):
        require(path, value_at(path) is None or value_at(path) >= 0, "unset or >= 0")
    for path in (
        "comms.udp_port",
        "phone_camera.frame_port",
        "phone_camera.control_port",
        "phone_imu.sensor_port",
        "droidcam.port",
    ):
        require(path, 1 <= value_at(path) <= 65535, "1 <= port <= 65535")
    require("scrcpy.port", 0 <= config.scrcpy.port <= 65535, "0 (automatic) or 1..65535")
    if config.scrcpy.video_source == "camera":
        require("scrcpy.camera_fps", config.scrcpy.camera_fps >= 60, ">= 60 FPS")
        require(
            "scrcpy.max_fps",
            config.scrcpy.max_fps is None or config.scrcpy.max_fps >= 60,
            "unset or >= 60 FPS",
        )
    for section in ("phone_camera", "droidcam"):
        for name in ("width", "height", "fps"):
            path = f"{section}.{name}"
            require(path, value_at(path) > 0, "> 0")
    for path in (
        "phone_imu.requested_rate_hz",
        "phone_camera.bitrate_bps",
        "scrcpy.camera_fps",
        "scrcpy.video_bit_rate",
    ):
        require(path, value_at(path) > 0, "> 0")
    for path in (
        "phone_camera.zoom_ratio",
        "phone_camera.exposure_ns",
        "phone_camera.iso",
        "scrcpy.camera_zoom",
        "scrcpy.max_fps",
    ):
        require(path, value_at(path) is None or value_at(path) > 0, "unset or > 0")
    require(
        "scrcpy.angle",
        config.camera.source_backend != "scrcpy" or config.scrcpy.angle in (None, 0.0),
        "0 or unset for calibrated aiming; arbitrary-angle geometry is unsupported",
    )
    for section in ("phone_camera", "phone_imu", "droidcam", "scrcpy"):
        for key, value in vars(getattr(config, section)).items():
            if value is not None and (key.endswith("timeout_s") or key == "keyframe_interval_s"):
                require(f"{section}.{key}", value > 0, "> 0")
            elif key == "app_start_delay_s":
                require(f"{section}.{key}", value >= 0, ">= 0")
    require(
        "camera.fov",
        config.camera.fov is None or 0 < config.camera.fov < 180,
        "0 < FOV < 180 degrees",
    )
    require("models.image_size", config.models.image_size % 32 == 0, "a positive multiple of 32")
    require("flags.ring_buffer_slots", config.flags.ring_buffer_slots >= 3, ">= 3")
    require("scrcpy.low_light_max_gain", config.scrcpy.low_light_max_gain >= 1, ">= 1")
    require(
        "tracking.lock_keep_confidence",
        config.tracking.lock_keep_confidence <= config.tracking.lock_acquire_confidence,
        "lock_keep_confidence <= lock_acquire_confidence",
    )
    for section, low, high in (
        ("adaptive", "hold_time_min_s", "hold_time_max_s"),
        ("adaptive", "conf_floor", "conf_ceiling"),
        ("adaptive", "reliability_low", "reliability_high"),
        ("kalman", "adaptive_r_min", "adaptive_r_max"),
    ):
        path = f"tracking.{section}.{low}"
        require(path, value_at(path) <= value_at(f"tracking.{section}.{high}"), f"{low} <= {high}")


def build_launcher_env(
    config_path: Path,
    cli_overrides: dict[str, Any] | None = None,
) -> dict[str, str]:
    config = build_config_from_yaml(load_yaml_config(config_path), cli_overrides)
    if config.comms.channel == "serial":
        comm_detail = config.comms.serial_port
    elif config.comms.channel == "udp":
        comm_detail = f"{config.comms.udp_host}:{config.comms.udp_port}"
    else:
        comm_detail = "serial->udp fallback"

    return {
        "CFG_MODE": config.mode,
        "CFG_TARGET": config.target,
        "CFG_SOURCE": config.source,
        "CFG_CHANNEL": config.comms.channel,
        "CFG_SERIAL_PORT": config.comms.serial_port,
        "CFG_BAUD_RATE": str(config.comms.baud_rate),
        "CFG_BACKEND": config.camera.backend,
        "CFG_UDP_HOST": config.comms.udp_host,
        "CFG_UDP_PORT": str(config.comms.udp_port),
        "CFG_FOV": "?" if config.camera.fov is None else f"{config.camera.fov:g}",
        "CFG_COMM_DETAIL": comm_detail,
    }


def print_launcher_env(config_path: Path, cli_overrides: dict[str, Any] | None = None) -> None:
    for key, value in build_launcher_env(config_path, cli_overrides).items():
        print(f"{key}={value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Config loader utilities")
    parser.add_argument(
        "--launcher-env",
        action="store_true",
        help="Print launch.bat environment variables derived from config.yaml",
    )
    parser.add_argument(
        "config_path",
        nargs="?",
        default="config.yaml",
        help="Path to the YAML configuration file",
    )
    args = parser.parse_args()
    if args.launcher_env:
        print_launcher_env(Path(args.config_path))
        return
    parser.error("No action requested")


def build_config_from_yaml(
    yaml_data: dict[str, Any],
    cli_overrides: dict[str, Any] | None = None,
    *,
    config_path: Path | None = None,
) -> PipelineConfig:
    """Build PipelineConfig from YAML data, applying CLI overrides on top."""
    # Validate raw YAML first: bool("false") and int(1.5) must never hide bad input.
    _validate_values({**yaml_data, "flags": yaml_data.get("runtime", {})}, PipelineConfig)
    if "tracking_dog" in yaml_data:
        _validate_values(
            yaml_data["tracking_dog"], _field_hints(PipelineConfig)["tracking"], "tracking_dog"
        )
    if "portrait_mode" in yaml_data.get("camera", {}):
        _parse_bool(yaml_data["camera"]["portrait_mode"], "camera.portrait_mode")
    cli = cli_overrides or {}
    _validate_values(
        {
            key: cli[key]
            for key in ("width", "height", "fps", "fov", "backend", "source_backend")
            if cli.get(key) is not None
        },
        CameraConfig,
        "camera",
    )
    _validate_values(
        {
            key: cli[key]
            for key in ("serial_port", "baud_rate", "udp_host", "udp_port")
            if cli.get(key) is not None
        },
        CommConfig,
        "comms",
    )
    _validate_values(
        {
            field: cli[key]
            for key, field in (("confidence", "confidence_threshold"), ("hold_time", "hold_time_s"))
            if cli.get(key) is not None
        },
        _field_hints(PipelineConfig)["tracking"],
        "tracking",
    )
    for key in (
        "no_comm",
        "debug",
        "headless",
        "profile",
        "gpu_preprocess",
        "invert_pan",
        "invert_tilt",
    ):
        if key in cli:
            _parse_bool(cli[key], f"cli.{key}")
    run_dir = cli.get("run_dir")
    if run_dir is not None and (cli.get("mode") != "video" or not cli.get("no_comm")):
        raise ValueError("--run-dir requires --mode video --no-comm")

    mode = cli.get("mode") or yaml_data.get("mode", "camera")
    target = cli.get("target") or yaml_data.get("target", "human")
    source = cli.get("source") or str(yaml_data.get("source", "0"))

    cam_cfg = yaml_data.get("camera", {})
    fov_raw = cli.get("fov") if cli.get("fov") is not None else cam_cfg.get("fov")
    orientation = _parse_orientation(cam_cfg)
    camera = CameraConfig(
        width=cli.get("width") if cli.get("width") is not None else cam_cfg.get("width", 640),
        height=cli.get("height") if cli.get("height") is not None else cam_cfg.get("height", 640),
        fps=cli.get("fps") if cli.get("fps") is not None else cam_cfg.get("fps", 60),
        backend=cli.get("backend") or cam_cfg.get("backend", "auto"),
        source_backend=cli.get("source_backend") or cam_cfg.get("source_backend", "opencv"),
        buffer_size=int(cam_cfg.get("buffer_size", 1)),
        orientation=orientation,
        fov=float(fov_raw) if fov_raw is not None else None,
        capture_width=int(cam_cfg.get("capture_width", 1920)),
        capture_height=int(cam_cfg.get("capture_height", 1080)),
    )

    comm_cfg = yaml_data.get("comms", {})
    cli_comm_selected = any(
        cli.get(key) is not None
        for key in ("comm", "serial_port", "baud_rate", "udp_host", "udp_port")
    )
    comms = CommConfig(
        channel=cli.get("comm") or comm_cfg.get("channel", "serial"),
        serial_port=cli.get("serial_port") or comm_cfg.get("serial_port", "COM4"),
        baud_rate=(
            cli.get("baud_rate")
            if cli.get("baud_rate") is not None
            else comm_cfg.get("baud_rate", 921600)
        ),
        udp_host=cli.get("udp_host") or comm_cfg.get("udp_host", "192.168.4.1"),
        udp_port=(
            cli.get("udp_port")
            if cli.get("udp_port") is not None
            else comm_cfg.get("udp_port", 6000)
        ),
        udp_redundancy=int(comm_cfg.get("udp_redundancy", 2)),
        enabled=(
            False
            if cli.get("no_comm", False)
            else (True if cli_comm_selected else comm_cfg.get("enabled", True))
        ),
    )

    mdl_cfg = yaml_data.get("models", {})
    models = ModelConfig(
        person_model_path=Path(mdl_cfg.get("person_model", "models/yolo26n-person-17pose.pt")),
        dog_model_path=Path(mdl_cfg.get("dog_model", "models/Enhanceddog/best.pt")),
        engine_dir=Path(mdl_cfg.get("engine_dir", "engines")),
        image_size=mdl_cfg.get("image_size", 640),
        precision=mdl_cfg.get("precision", "fp16"),
    )

    tracking = default_tracking_config(target)
    trk_cfg = yaml_data.get("tracking", {})
    # Dog-specific YAML overrides: merge tracking_dog on top of tracking for dog target
    if target == "dog":
        dog_cfg = yaml_data.get("tracking_dog", {})
        if dog_cfg:
            # Merge dog overrides into tracking section (dog values win)
            merged = dict(trk_cfg)
            for key, val in dog_cfg.items():
                if isinstance(val, dict) and isinstance(merged.get(key), dict):
                    merged[key] = {**merged[key], **val}
                else:
                    merged[key] = val
            trk_cfg = merged
    if trk_cfg:
        # Generic sub-config loader: reads all fields from the dataclass defaults
        kalman = _overlay_dataclass(tracking.kalman, trk_cfg.get("kalman", {}))
        smoothing = _overlay_dataclass(tracking.smoothing, trk_cfg.get("smoothing", {}))
        postprocess = _overlay_dataclass(tracking.postprocess, trk_cfg.get("postprocess", {}))
        adaptive = _overlay_dataclass(tracking.adaptive, trk_cfg.get("adaptive", {}))
        inference_schedule = _overlay_dataclass(
            tracking.inference_schedule,
            trk_cfg.get("inference_schedule", {}),
        )

        # Top-level tracking overrides
        tracking_overrides = {
            "kalman": kalman,
            "smoothing": smoothing,
            "postprocess": postprocess,
            "adaptive": adaptive,
            "inference_schedule": inference_schedule,
        }
        for key in (
            "confidence_threshold",
            "lock_acquire_confidence",
            "lock_keep_confidence",
            "low_confidence_grace_frames",
            "hold_time_s",
            "max_lost_frames",
            "process_noise",
            "measurement_noise",
            "tracker_match_threshold",
            "tracker_track_threshold",
            "tracker_birth_min_hits",
            "egomotion_compensation_enabled",
        ):
            if key in trk_cfg:
                tracking_overrides[key] = type(getattr(tracking, key))(trk_cfg[key])
        tracking = replace(tracking, **tracking_overrides)

    if cli.get("confidence") is not None:
        tracking = replace(tracking, confidence_threshold=cli["confidence"])
    if cli.get("hold_time") is not None:
        tracking = replace(tracking, hold_time_s=cli["hold_time"])

    rt_cfg = yaml_data.get("runtime", {})
    debug = cli.get("debug", False) or rt_cfg.get("debug", False)
    flags = RuntimeFlags(
        debug=debug,
        headless=cli.get("headless", False) or rt_cfg.get("headless", False),
        profile=cli.get("profile", False) or rt_cfg.get("profile", False),
        log_file=(
            Path(cli["log_file"])
            if cli.get("log_file")
            else (Path(rt_cfg["log_file"]) if rt_cfg.get("log_file") else None)
        ),
        log_level="DEBUG" if debug else (cli.get("log_level") or rt_cfg.get("log_level", "INFO")),
        ring_buffer_slots=int(rt_cfg.get("ring_buffer_slots", 8)),
        gpu_preprocess=bool(
            cli.get("gpu_preprocess", False) or rt_cfg.get("gpu_preprocess", False)
        ),
    )

    gimbal_cfg = yaml_data.get("gimbal", {})

    gimbal = GimbalConfig(
        invert_pan=cli.get("invert_pan", False) or gimbal_cfg.get("invert_pan", False),
        invert_tilt=cli.get("invert_tilt", False) or gimbal_cfg.get("invert_tilt", False),
        pan_limit_deg=float(gimbal_cfg.get("pan_limit_deg", 90.0)),
        tilt_limit_deg=float(gimbal_cfg.get("tilt_limit_deg", 90.0)),
        kp=float(gimbal_cfg.get("kp", 1.2)),
        ki=float(gimbal_cfg.get("ki", 0.0)),
        kd=float(gimbal_cfg.get("kd", 0.6)),
        deadband_deg=float(gimbal_cfg.get("deadband_deg", 1.2)),
        integral_decay_rate=float(gimbal_cfg.get("integral_decay_rate", 1.0)),
        slew_limit_dps=float(gimbal_cfg.get("slew_limit_dps", 25.0)),
        tilt_scale=float(gimbal_cfg.get("tilt_scale", 0.45)),
        # ARIA: Load all controller tuning keys so config.yaml matches runtime behavior.
        velocity_feedforward_gain=float(gimbal_cfg.get("velocity_feedforward_gain", 0.0)),
        kp_far=(float(gimbal_cfg["kp_far"]) if gimbal_cfg.get("kp_far") is not None else None),
        kp_near=(float(gimbal_cfg["kp_near"]) if gimbal_cfg.get("kp_near") is not None else None),
        gain_schedule_threshold_deg=float(gimbal_cfg.get("gain_schedule_threshold_deg", 3.0)),
        predictive_lead_s=float(gimbal_cfg.get("predictive_lead_s", 0.0)),
        predictive_lead_mode=gimbal_cfg.get("predictive_lead_mode", "fixed"),
        predictive_lead_max_s=float(gimbal_cfg.get("predictive_lead_max_s", 0.1)),
        predictive_lead_max_measurement_age_ms=float(
            gimbal_cfg.get("predictive_lead_max_measurement_age_ms", 120.0)
        ),
        predictive_lead_max_std_px=float(gimbal_cfg.get("predictive_lead_max_std_px", 30.0)),
    )

    paths = RuntimePaths(workspace_root=Path.cwd())

    laser_cfg = yaml_data.get("laser", {})
    laser = LaserConfig(
        enabled=laser_cfg.get("enabled", True),
        hue_low_upper=laser_cfg.get("hue_low_upper", 5),
        hue_high_lower=laser_cfg.get("hue_high_lower", 175),
        sat_min=laser_cfg.get("sat_min", 120),
        val_min=laser_cfg.get("val_min", 160),
        min_area=float(laser_cfg.get("min_area", 2.0)),
        max_area=float(laser_cfg.get("max_area", 800.0)),
        min_circularity=float(laser_cfg.get("min_circularity", 0.1)),
        roi_radius_px=float(laser_cfg.get("roi_radius_px", 150.0)),
        max_jump_px=float(laser_cfg.get("max_jump_px", 50.0)),
        min_brightness=int(laser_cfg.get("min_brightness", 200)),
    )

    relay_cfg = yaml_data.get("relay", {})
    relay = RelayConfig(
        pulse_ms=int(relay_cfg.get("pulse_ms", 500)),
        auto_fire_enabled=_parse_bool(
            relay_cfg.get("auto_fire_enabled", False), "relay.auto_fire_enabled"
        ),
        auto_fire_pulse_ms=int(relay_cfg.get("auto_fire_pulse_ms", 100)),
    )

    servo_ctrl_cfg = yaml_data.get("servo_control", {})
    servo_control = _overlay_dataclass(ServoControlConfig(), servo_ctrl_cfg)

    phone_camera_cfg = yaml_data.get("phone_camera", {})
    phone_camera = _overlay_dataclass(PhoneCameraConfig(), phone_camera_cfg)

    phone_imu_cfg = yaml_data.get("phone_imu", {})
    phone_imu = _overlay_dataclass(PhoneImuConfig(), phone_imu_cfg)

    droidcam_cfg = yaml_data.get("droidcam", {})
    droidcam = _overlay_dataclass(DroidCamConfig(), droidcam_cfg)

    scrcpy_cfg = yaml_data.get("scrcpy", {})
    scrcpy = _overlay_dataclass(ScrcpyConfig(), scrcpy_cfg)

    search_cfg = yaml_data.get("search", {})
    search = _overlay_dataclass(SearchConfig(), search_cfg)

    pf_cfg = yaml_data.get("preflight", {})
    preflight = _overlay_dataclass(PreflightConfig(), pf_cfg)

    config = PipelineConfig(
        mode=mode,
        target=target,
        source=source,
        camera=camera,
        comms=comms,
        tracking=tracking,
        models=models,
        paths=paths,
        flags=flags,
        gimbal=gimbal,
        laser=laser,
        preflight=preflight,
        relay=relay,
        servo_control=servo_control,
        phone_camera=phone_camera,
        phone_imu=phone_imu,
        droidcam=droidcam,
        scrcpy=scrcpy,
        search=search,
    )
    if config_path is not None or run_dir is not None:
        config = prepare_file_playback(
            config,
            config_path.parent.resolve() if config_path is not None else Path.cwd(),
            source_from_config=not cli.get("source"),
            run_dir=Path(run_dir).resolve() if run_dir is not None else None,
        )
    config = replace(
        config,
        laser_boresight=_build_laser_boresight(
            yaml_data.get("laser_boresight", {}),
            config.paths,
            {"hfov_deg": config.camera.fov, "orientation": config.camera.orientation.value},
        ),
    )
    validate_config(config)
    return replace(config, tracking=adapt_tracking_for_fps(config.tracking, camera.fps))


def prepare_file_playback(
    config: PipelineConfig,
    config_dir: Path,
    *,
    source_from_config: bool = False,
    run_dir: Path | None = None,
) -> PipelineConfig:
    """Resolve an offline file session and select its file-only capture settings."""
    source = config.source.strip()
    local_file = (
        config.mode == "video"
        and not config.comms.enabled
        and bool(source)
        and not source.isdigit()
        and "://" not in source
        and not source.startswith(("//", "\\\\"))
    )
    if not local_file:
        if run_dir is not None:
            raise ValueError("--run-dir requires a local video file")
        return config

    source_dir = config_dir if source_from_config else Path.cwd()
    clip = (source_dir / source).resolve()
    if run_dir is not None and not clip.is_file():
        raise ValueError(f"--run-dir requires a local video file: {clip}")

    paths = replace(
        config.paths,
        dog_pose_schema_path=config_dir / config.paths.dog_pose_schema_path,
        calibration_dir=config_dir / config.paths.calibration_dir,
    )
    flags = config.flags
    if run_dir is not None:
        paths = replace(paths, log_dir=run_dir)
        if flags.log_file is not None:
            flags = replace(flags, log_file=run_dir / "tracker.log")
    return replace(
        config,
        source=str(clip),
        paths=paths,
        flags=flags,
        models=replace(
            config.models,
            engine_dir=config_dir / config.models.engine_dir,
            person_model_path=config_dir / config.models.person_model_path,
            dog_model_path=config_dir / config.models.dog_model_path,
        ),
        camera=replace(config.camera, source_backend="opencv", backend="auto"),
        phone_imu=replace(config.phone_imu, enabled=False),
        phone_camera=replace(
            config.phone_camera, start_app_on_open=False, adb_reverse_enabled=False
        ),
        droidcam=replace(config.droidcam, remote_enabled=False),
    )


def _build_laser_boresight(
    yaml_section: dict[str, Any],
    paths: RuntimePaths,
    expected_geometry: dict[str, Any] | None = None,
) -> LaserBoresightConfig:
    """Resolve the laser boresight offset from YAML + servo_limits.json.

    ``source: auto`` (default) reads ``calibration_data/servo_limits.json`` and
    falls back to inline values on miss.  ``source: inline`` always uses the
    YAML values (useful for reproducible tests).
    """
    source = str(yaml_section.get("source", "auto")).lower()
    inline = LaserBoresightConfig(
        pan_offset_deg=float(yaml_section.get("pan_offset_deg", 0.0)),
        tilt_offset_deg=float(yaml_section.get("tilt_offset_deg", 0.0)),
        source=source,
    )
    if source == "inline":
        return inline
    if source != "auto":
        raise ValueError("Invalid laser_boresight.source; expected auto or inline")
    json_path = paths.resolve_path(paths.calibration_dir) / "servo_limits.json"
    try:
        record = load_record(json_path)
    except (ValueError, OSError) as exc:
        LOGGER.warning("Ignoring invalid calibration record %s: %s", json_path, exc)
        return inline
    if expected_geometry is not None:
        mismatches = check_geometry(record, expected_geometry)
        if mismatches:
            raise ValueError(
                f"Calibration geometry differs for {', '.join(mismatches)}; recalibrate or use an explicit inline boresight"
            )
    persisted = load_boresight(json_path)
    if not any(key in record for key in ("laser_pan_offset_deg", "laser_tilt_offset_deg")):
        return inline
    return LaserBoresightConfig(
        pan_offset_deg=persisted.pan_offset_deg,
        tilt_offset_deg=persisted.tilt_offset_deg,
    )


if __name__ == "__main__":
    main()
