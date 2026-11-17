"""CPU-only fixed synthetic detections through the production tracking/control code.

No video, camera, model, communications or hardware is opened. Perception error
is measured against synthetic image-space truth; servo response is a separately
labeled software model, never encoder feedback or a physical performance claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import scipy

from src.calibration.camera_model import CameraModel
from src.config import PipelineConfig
from src.inference.motion_guard import TargetMotionGuard
from src.inference.pipeline import TrackingPipeline
from src.inference.postprocess import KeypointStabilizer
from src.inference.scheduler import DetectorScheduler
from src.inference.stages.centroid import CentroidStage
from src.inference.stages.servo import ServoStage
from src.inference.stages.tracker import TrackerStage
from src.output.auto_controller import (
    AutoControllerConfig,
    AutoControllerState,
    compute_auto_command,
)
from src.shared.pose_schema import get_pose_schema
from src.shared.ring_buffer import SOURCE_CLOCK_DOMAINS
from src.shared.run_manifest import config_digest
from src.shared.types import Detection
from src.tracking.adaptive import AdaptiveController
from src.tracking.botsort import BoTSORT
from src.tracking.kalman import KalmanFilter
from src.tracking.one_euro import OneEuroFilter2D
from src.tracking.reid import ReIDBuffer
from tools.diagnostics.run_report import percentiles
from tools.diagnostics.sensor_diagnostics import diagnose_clock, diagnose_gyro
from tools.validation.firmware_model import FirmwareSmoothingModel

SCENARIOS = (
    "crossing_targets",
    "partial_occlusion",
    "full_occlusion",
    "fast_turns",
    "camera_motion",
    "variable_intervals",
    "stale_sensors",
)
ROOT = Path(__file__).resolve().parents[2]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def synthetic_inputs(name: str, frames: int) -> list[dict]:
    if name not in SCENARIOS or frames < 11:
        raise ValueError("known scenario and at least 11 frames required")
    result = []
    timestamp = 1_000_000_000
    for i in range(frames):
        interval_ns = (
            (12_000_000, 30_000_000, 16_000_000, 55_000_000)[i % 4]
            if (name == "variable_intervals")
            else 16_666_667
        )
        timestamp += interval_ns
        motion = 55 * math.sin(i / 14)
        camera_shift = 35 * math.sin(i / 8) if name == "camera_motion" else 0
        x = 240 + motion - camera_shift
        if name == "crossing_targets":
            x = 180 + 3.5 * i
        if name == "fast_turns":
            x = 320 + 130 * math.sin(i / 5)
        y = 320 + 20 * math.sin(i / 17)
        visible = not (name == "full_occlusion" and 25 <= i < 45)
        score = 0.38 if name == "partial_occlusion" and 25 <= i < 42 else 0.95
        # Fixed deterministic observation noise, including partially occluded bias.
        noise = 2 * math.sin(i * 2.7) + (12 if score < 0.5 else 0)
        detections = [(x + noise, y + math.cos(i * 1.7), score, 0)] if visible else []
        if name in {"crossing_targets", "full_occlusion"}:
            detections.append(
                (460 - 3.5 * i if name == "crossing_targets" else 500.0, 340.0, 0.82, 1)
            )
        duplicate = i > 0 and i % 13 == 0
        source_ns = result[-1]["source_ns"] if duplicate else timestamp - 1_000_000_000
        sample = {
            "t_ns": timestamp,
            "dt_ns": interval_ns,
            "truth": (x, y),
            "visible": visible,
            "detections": detections,
            "source_ns": source_ns,
            "source_timestamp_ns": source_ns,
            "source_clock_domain": "android_camera_sensor",
            "duplicate": duplicate,
            "age_ms": 3.0 + (i % 7) * 1.5,
            "camera_shift": camera_shift,
            "sensor_stale": name == "stale_sensors" and i >= 20,
        }
        if duplicate:
            for key in ("truth", "visible", "detections", "camera_shift"):
                sample[key] = result[-1][key]
        result.append(sample)
    return result


def _pipeline(config: PipelineConfig) -> TrackingPipeline:
    cfg, sm = config.tracking, config.tracking.smoothing
    tracker = BoTSORT(
        track_thresh=cfg.tracker_track_threshold,
        match_thresh=cfg.tracker_match_threshold,
        max_lost=cfg.max_lost_frames,
        birth_min_hits=cfg.tracker_birth_min_hits,
    )
    return TrackingPipeline(
        tracker_stage=TrackerStage(
            tracker,
            KalmanFilter(
                cfg.process_noise,
                cfg.measurement_noise,
                cfg.kalman,
                fps_ratio=config.camera.fps / 60.0,
            ),
            KeypointStabilizer(alpha=cfg.postprocess.conf_ema_alpha),
            ReIDBuffer(max_spatial_distance_px=150 if config.target == "dog" else 200),
            cfg.max_lost_frames,
        ),
        centroid_stage=CentroidStage(
            CameraModel.from_fov(config.camera.fov or 66.2, 640, 640), config.target
        ),
        servo_stage=ServoStage(),
        adaptive=AdaptiveController(cfg),
        tracking_config=cfg,
        pose_schema=get_pose_schema(config.target),
        ema_pixel=OneEuroFilter2D(sm.display_mincutoff, sm.display_beta, sm.dcutoff),
        servo_ema_pixel=OneEuroFilter2D(sm.servo_mincutoff, sm.servo_beta, sm.dcutoff),
    )


def summarize_rows(rows: list[dict]) -> dict:
    selected = [r for r in rows if not r["warmup"]]
    identities: dict[int, int] = {}
    switches = false_relocks = false_lock_frames = 0
    previous_identity = None
    previous_acquired = False
    occluded = False
    reacquire_start = None
    reacquisitions = []
    errors, commands, ages = [], [], []
    for row in selected:
        identity, track_id = row["identity"], row["track_id"]
        if row["acquired"] and identity is not None:
            if identity in identities and identities[identity] != track_id:
                switches += 1
            identities[identity] = track_id
            if identity != 0:
                false_lock_frames += 1
                if not previous_acquired or identity != previous_identity:
                    false_relocks += 1
        if not row["visible"]:
            occluded = True
        elif occluded and reacquire_start is None:
            reacquire_start = row["t_ns"]
            occluded = False
        if reacquire_start is not None and row["acquired"] and identity == 0:
            reacquisitions.append((row["t_ns"] - reacquire_start) / 1e6)
            reacquire_start = None
        if row["error_deg"] is not None:
            errors.append(row["error_deg"])
        commands.append(row["command"])
        ages.append(row["age_ms"])
        previous_acquired, previous_identity = row["acquired"], identity
    command_jitter = np.diff(np.asarray(commands), n=2, axis=0)
    unique_sources = len({r["source_ns"] for r in selected})
    duration_s = (selected[-1]["t_ns"] - selected[0]["t_ns"]) / 1e9
    return {
        "evaluated_frames": len(selected),
        "id_switches": switches,
        "false_relocks": false_relocks,
        "false_lock_frames": false_lock_frames,
        "reacquisition_ms": reacquisitions,
        "unreacquired_intervals": int(occluded or reacquire_start is not None),
        "angular_rms_deg": math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else None,
        "angular_error_samples": len(errors),
        "angular_coverage_hash": _digest([r["error_deg"] is not None for r in selected]),
        "command_step_jitter_deg_rms": float(np.sqrt(np.mean(command_jitter**2)))
        if len(command_jitter)
        else None,
        "clipping_frames": sum(r["clipped"] for r in selected),
        "capture_age_ms": percentiles(ages),
        "detector_duty": sum(r["detector"] for r in selected) / len(selected),
        "source_duplicates": sum(r["duplicate"] for r in selected),
        "unique_source_rate_hz": (unique_sources - 1) / duration_s if duration_s else None,
    }


def measurement_identities(tracks, truth_detections: list[tuple]) -> dict[int, int]:
    """Attribute measured track bboxes to cached detections, independent of aim lag."""
    identities = {}
    for track in tracks:
        if track.lost_frames != 0:
            continue
        cx, cy = track.centroid
        distances = sorted((math.hypot(cx - d[0], cy - d[1]), d[3]) for d in truth_detections)
        if (
            distances
            and distances[0][0] < 0.1
            and (len(distances) == 1 or distances[1][0] - distances[0][0] > 1e-5)
        ):
            identities[track.track_id] = distances[0][1]
    return identities


def evaluate_suite(
    config: PipelineConfig,
    *,
    frames: int = 120,
    scenarios: tuple[str, ...] = SCENARIOS,
) -> dict:
    inputs = {name: synthetic_inputs(name, frames) for name in scenarios}
    reports = []
    # A deterministic textured background gives production BoTSORT CMC real features.
    yy, xx = np.indices((640, 640))
    background = np.repeat(
        (((xx // 19 + yy // 23) % 2) * 100 + 40).astype(np.uint8)[..., None], 3, 2
    )
    for name, samples in inputs.items():
        pipeline = _pipeline(config)
        scheduler = DetectorScheduler(config.tracking.inference_schedule)
        motion_guard = TargetMotionGuard(config.tracking.inference_schedule)
        controller = AutoControllerState()
        ctrl_config = AutoControllerConfig.from_configs(
            config.gimbal, config.servo_control, config.search
        )
        firmware = FirmwareSmoothingModel()
        rows = []
        last_lock, was_lost = None, True
        last_source_context = None
        last_source_timestamp_ns = None
        track_identities: dict[int, int] = {}
        for i, sample in enumerate(samples):
            timestamp, dt = sample["t_ns"], sample["dt_ns"] / 1e9
            source_timestamp_ns = sample["source_timestamp_ns"]
            source_clock_domain = sample["source_clock_domain"]
            source_context = (source_clock_domain, source_timestamp_ns is not None)
            source_clock_changed = source_clock_domain not in SOURCE_CLOCK_DOMAINS or (
                last_source_context is not None and source_context != last_source_context
            )
            if (
                source_clock_domain != "unknown"
                and source_timestamp_ns is not None
                and last_source_timestamp_ns is not None
                and source_context == last_source_context
            ):
                source_delta_ns = source_timestamp_ns - last_source_timestamp_ns
                source_clock_changed |= (
                    source_delta_ns <= 0
                    or source_delta_ns / 1e6
                    >= config.tracking.inference_schedule.detector_max_prediction_age_ms
                )
            last_source_context = source_context
            last_source_timestamp_ns = (
                source_timestamp_ns if source_clock_domain != "unknown" else None
            )
            if source_clock_changed:
                scheduler.reset()
                motion_guard.reset()
            frame = np.roll(background, int(round(sample["camera_shift"])), axis=1)
            detections = []
            for x, y, score, identity in sample["detections"]:
                color = (30, 80, 220) if identity == 0 else (210, 90, 30)
                cv2.rectangle(
                    frame, (int(x - 25), int(y - 45)), (int(x + 25), int(y + 45)), color, -1
                )
                # Target-local texture provides repeatable evidence to sparse flow.
                for dx in (-15, 0, 15):
                    for dy in (-30, -15, 0, 15, 30):
                        cv2.rectangle(
                            frame,
                            (int(x + dx - 2), int(y + dy - 2)),
                            (int(x + dx + 2), int(y + dy + 2)),
                            (240, 240, 240),
                            -1,
                        )
                # All synthetic landmark truth is the same aim point; this avoids
                # confusing a target-specific bbox head fallback with center truth.
                keypoints = np.tile([x, y, score], (pipeline._pose_schema.keypoint_count, 1))
                detections.append(Detection([x - 25, y - 45, x + 25, y + 45], score, keypoints))
            has_predictable_lock = (
                last_lock is not None and pipeline.tracker_stage.kalman.initialized
            )
            forecast = None
            motion_trustworthy = False
            if scheduler.adaptive_enabled and has_predictable_lock and not source_clock_changed:
                forecast = pipeline.forecast_for_detector(dt)
                if forecast is not None:
                    motion_trustworthy = motion_guard.validate(
                        frame=frame,
                        predicted_position=forecast.position,
                        timestamp_ns=timestamp,
                        target_id=last_lock,
                    ).trustworthy
            decision = scheduler.should_run_detector(
                frame_id=i + 1,
                timestamp_ns=timestamp,
                has_predictable_lock=has_predictable_lock,
                force_detector=source_clock_changed,
                target_id=last_lock,
                prediction_uncertainty_deg=forecast.uncertainty_deg if forecast else None,
                motion_trustworthy=motion_trustworthy,
            )
            common = dict(
                record=SimpleNamespace(
                    frame_id=i + 1,
                    timestamp_ns=timestamp,
                    frame=frame,
                    source_timestamp_ns=source_timestamp_ns,
                    source_clock_domain=source_clock_domain,
                ),
                frame=frame,
                prev_locked_id=last_lock,
                was_lost=was_lost,
                dt=dt,
                fps=1 / dt,
                wait_ms=sample["age_ms"],
            )
            if decision.run_detector:
                tracks = pipeline.tracker_stage.tracker.update(
                    detections, timestamp_ns=timestamp, frame=frame
                )
                track_identities.update(measurement_identities(tracks, sample["detections"]))
                message, was_lost, last_lock, locked_bbox = pipeline.process_frame(
                    **common, tracks=tracks, inference_ms=0.0, postprocess_ms=0.0
                )
                accepted_measurement = (
                    message.target_acquired
                    and message.state_source == "measurement"
                    and pipeline.tracker_stage.kalman.last_measurement_accepted
                    and message.last_true_measurement_ns == timestamp
                )
                scheduler.mark_detector_result(
                    frame_id=i + 1,
                    timestamp_ns=timestamp,
                    confidence=message.confidence if message.target_acquired else 0.0,
                    accepted_measurement=accepted_measurement,
                    target_id=last_lock,
                )
                if scheduler.adaptive_enabled:
                    if accepted_measurement:
                        motion_guard.seed(
                            frame=frame,
                            bbox=locked_bbox,
                            position=pipeline.tracker_stage.kalman.current_state().position,
                            timestamp_ns=timestamp,
                            target_id=last_lock,
                        )
                    else:
                        motion_guard.reset()
            else:
                message, was_lost, last_lock, _ = pipeline.process_prediction_frame(
                    **common, prediction_confidence=scheduler.last_detector_confidence
                )
            command = compute_auto_command(
                message=message,
                state=controller,
                config=ctrl_config,
                now_ns=timestamp + int(sample["age_ms"] * 1e6),
            )
            firmware.advance(command, message=message, dt=dt)
            estimate = message.servo_angles
            truth_angles = pipeline.centroid_stage.camera_model.pixel_to_angle(*sample["truth"])
            error = (
                math.degrees(
                    math.hypot(estimate[0] - truth_angles[0], estimate[1] - truth_angles[1])
                )
                if estimate
                else None
            )
            identity = track_identities.get(message.track_id)
            rows.append(
                dict(
                    t_ns=timestamp,
                    warmup=i < 10,
                    visible=sample["visible"],
                    acquired=message.target_acquired,
                    identity=identity,
                    track_id=message.track_id,
                    error_deg=error,
                    command=command,
                    clipped=abs(command[0]) >= config.gimbal.pan_limit_deg
                    or abs(command[1]) >= config.gimbal.tilt_limit_deg,
                    age_ms=sample["age_ms"],
                    detector=decision.run_detector,
                    duplicate=sample["duplicate"],
                    source_ns=sample["source_ns"],
                )
            )
        metrics = summarize_rows(rows)
        sensor_samples = [
            {
                "source_ns": s["source_ns"],
                "host_received_ns": s["t_ns"],
                "gyro_rad_s": (0.01, -0.02, 0.005),
            }
            for s in samples
            if not s["sensor_stale"]
        ]
        reports.append(
            {
                "name": name,
                "metrics": metrics,
                "firmware_simulation": firmware.summary(),
                "sensor_stale_frames": sum(s["sensor_stale"] for s in samples),
                "sensor_diagnostics": {
                    "clock": diagnose_clock(
                        [(s["source_ns"], s["t_ns"]) for s in samples],
                        source_clock="synthetic_android_monotonic",
                    ),
                    "gyro": diagnose_gyro(
                        sensor_samples, now_host_ns=samples[-1]["t_ns"], stationary=True
                    ),
                },
                "sensor_policy": "vision_only; unvalidated sensor clock never fused",
            }
        )
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "system": platform.system(),
        "machine": platform.machine(),
    }
    code_files = (
        "src/inference/pipeline.py",
        "src/inference/stages/tracker.py",
        "src/tracking/kalman.py",
        "src/tracking/botsort.py",
        "src/tracking/bytetrack.py",
        "src/output/auto_controller.py",
        "tools/validation/tracking_suite.py",
        "tools/validation/firmware_model.py",
        "tools/diagnostics/sensor_diagnostics.py",
        "tools/diagnostics/run_report.py",
        "src/inference/stages/centroid.py",
        "src/inference/stages/servo.py",
        "src/inference/postprocess.py",
        "src/inference/scheduler.py",
        "src/inference/motion_guard.py",
        "src/tracking/reid.py",
        "src/tracking/one_euro.py",
        "src/tracking/adaptive.py",
        "src/calibration/camera_model.py",
        "src/shared/protocol.py",
        "src/shared/pose_schema.py",
        "src/config.py",
        "src/output/command_smoother.py",
        "src/output/velocity_smoother.py",
        "firmware/esp32s3_gimbal/src/control_task.c",
        "firmware/esp32s3_gimbal/include/config.h",
    )
    return {
        "schema_version": 1,
        "implementation": "BoTSORT/TrackingPipeline/compute_auto_command",
        "config_hash": config_digest(config),
        "input_hash": _digest(inputs),
        "environment": environment,
        "environment_hash": _digest(environment),
        "code_hash": _digest(
            {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in code_files}
        ),
        "warmup_frames": 10,
        "frames_per_scenario": frames,
        "clocks": {
            "input": "synthetic_host_monotonic_ns",
            "age": "injected_host_read_to_inference_start; not measured hardware latency",
            "source": "synthetic image-truth clock; duplicates retained separately from delivered metadata",
        },
        "metric_scope": "synthetic image-space perception and open-loop command smoothness",
        "geometry": "fixed synthetic 640x640 on-axis pinhole with configured horizontal FOV",
        "metric_definitions": {
            "id_switches": "selected synthetic identity changes its tracker ID after warmup",
            "false_relocks": "acquisition or identity transition to a distractor (truth identity != 0)",
            "reacquisition_ms": "first visible frame after full occlusion to correct acquired lock; censored misses counted separately",
            "angular_rms_deg": "radial servo-angle estimate error against synthetic target aim point; includes predictions",
            "command_step_jitter_deg_rms": "RMS second difference of commanded degrees across both axes",
            "clipping_frames": "command at configured mechanical bound; not physical actuator saturation",
            "capture_age_ms": "injected host-read-to-inference-start age; not sensor-to-actuator latency",
            "sensor_diagnostics": "synthetic one-way pairs and stationary bias fixture; does not validate a device clock",
            "source_duplicates": "duplicate source images in fixture truth; delivered metadata may be unavailable",
        },
        "scenarios": reports,
        "physical_gain_claim": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args(argv)
    if any(p is not None and str(p).startswith(("//", "\\\\")) for p in (args.output, args.config)):
        parser.error("evaluation requires local paths")
    if args.config:
        from src.config_loader import build_config_from_yaml, load_yaml_config

        config = build_config_from_yaml(load_yaml_config(args.config), config_path=args.config)
    else:
        config = PipelineConfig(mode="video", target="human", source="synthetic")
    report = evaluate_suite(config, frames=args.frames)
    count = len(report["scenarios"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Evaluated {count} fixed synthetic scenarios locally")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
