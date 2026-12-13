"""Generate golden vectors from the Python host so the Rust port is checked
against the real implementation. Run from the repository root:

    python rust/tools/gen_golden.py > rust/taff-core/tests/golden.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from src.config import PostprocessConfig  # noqa: E402
from src.inference.postprocess import KeypointStabilizer, compute_stabilized_centroid  # noqa: E402
from src.shared.pose_schema import get_pose_schema  # noqa: E402
from src.shared.protocol import build_state_flags, encode_packet_v2  # noqa: E402
from src.shared.types import Detection  # noqa: E402

import importlib.util  # noqa: E402

# Load one_euro.py directly: src/tracking/__init__ pulls in scipy.
_spec = importlib.util.spec_from_file_location(
    "one_euro", Path(__file__).resolve().parents[2] / "src/tracking/one_euro.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # type: ignore[union-attr]
OneEuroFilter2D = _mod.OneEuroFilter2D

rng = random.Random(1234)
out: dict = {"packets": [], "flags": [], "centroids": [], "one_euro": []}

for _ in range(200):
    args = dict(
        sequence=rng.randrange(0, 1 << 16),
        timestamp_ms=rng.randrange(0, 1 << 32),
        pan=rng.randrange(-32768, 32768),
        tilt=rng.randrange(-32768, 32768),
        pan_vel=rng.randrange(-32768, 32768),
        tilt_vel=rng.randrange(-32768, 32768),
        confidence=rng.randrange(0, 256),
        state=rng.randrange(0, 64),
        quality=rng.randrange(0, 256),
        latency=rng.randrange(0, 256),
    )
    out["packets"].append({"args": args, "bytes": list(encode_packet_v2(**args))})

for src in ("lost", "prediction", "measurement", "center"):
    for acq in (False, True):
        for conf in (0.5, 0.71):
            for vel in (10.0, 61.0):
                for occ in (False, True):
                    out["flags"].append(
                        {"src": src, "acq": acq, "conf": conf, "vel": vel, "occ": occ,
                         "flags": build_state_flags(src, acq, conf, vel, occ)}
                    )

import yaml  # noqa: E402

def _find(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None

# Use the shipped config.yaml values, which is what the Rust defaults mirror.
_yaml = yaml.safe_load((Path(__file__).resolve().parents[2] / "config.yaml").read_text())
cfg = PostprocessConfig(**_find(_yaml, "postprocess"))
for kind in ("human", "dog"):
    schema = get_pose_schema(kind)
    k = len(schema.keypoint_names)
    stab = KeypointStabilizer(cfg.conf_ema_alpha)
    for _ in range(150):
        x1, y1 = rng.uniform(0, 400), rng.uniform(0, 300)
        w, h = rng.uniform(40, 200), rng.uniform(80, 300)
        kps = np.zeros((k, 3), dtype=np.float32)
        for j in range(k):
            kps[j] = (rng.uniform(x1, x1 + w), rng.uniform(y1, y1 + h),
                      rng.choice([0.0, 0.1, 0.35, 0.5, 0.9, rng.random()]))
        if rng.random() < 0.15:
            kps[rng.randrange(k)][:2] = (rng.uniform(0, 640), rng.uniform(0, 640))
        bbox = np.array([x1, y1, x1 + w, y1 + h], dtype=np.float32)
        det = Detection(bbox=bbox, score=0.9, keypoints=kps)
        use_stab = rng.random() < 0.5
        cx, cy = compute_stabilized_centroid(det, schema, stab if use_stab else None, cfg)
        out["centroids"].append({"kind": kind, "bbox": bbox.tolist(), "kps": kps.tolist(),
                                 "stab": use_stab, "x": cx, "y": cy})

f = OneEuroFilter2D(mincutoff=10.0, beta=0.2, dcutoff=1.0)
t = 0.0
for _ in range(300):
    t += rng.uniform(0.008, 0.02)
    x = (rng.uniform(-200, 200), rng.uniform(-200, 200))
    y = f(x, t)
    out["one_euro"].append({"t": t, "x": list(x), "y": list(y)})

# Phone wire formats (TaffCam app -> host), packed by the Python host code.
# Loaded by path: the package __init__ files import cv2.
def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[2] / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


_yuv = _load("phone_protocol", "src/capture/phone_protocol.py")
_imu = _load("phone_imu_protocol", "src/sensors/phone_imu_protocol.py")
YUV_HEADER_SIZE, FrameHeader, pack_frame_header = _yuv.HEADER_SIZE, _yuv.FrameHeader, _yuv.pack_frame_header
IMU_SIZE, ImuSample, pack_imu_sample = _imu.HEADER_SIZE, _imu.ImuSample, _imu.pack_imu_sample

out["yuv_headers"] = []
for i, (w, h, fmt) in enumerate([(480, 360, 1), (640, 480, 2), (1280, 720, 3)]):
    hdr = FrameHeader(
        version=1, header_size=YUV_HEADER_SIZE, sequence=1000 + i, timestamp_ns=987_654_321_000 + i,
        width=w, height=h, pixel_format=fmt, flags=i, exposure_ns=16_000_000 + i, iso=1600 + i,
        focus_diopters=0.25 * i, payload_len=w * h * 3 // 2,
    )
    out["yuv_headers"].append({"bytes": list(pack_frame_header(hdr)), "w": w, "h": h, "fmt": fmt,
                               "seq": 1000 + i, "ts": 987_654_321_000 + i, "exp": 16_000_000 + i,
                               "iso": 1600 + i, "focus": 0.25 * i})
out["imu_packets"] = []
for i, vals in enumerate([(0.1, -0.2, 0.3), (1.5, 0.0, -2.25)]):
    smp = ImuSample(version=1, header_size=IMU_SIZE, sequence=i, timestamp_ns=123_000_000 + i,
                    sensor_type=4, accuracy=3, values=tuple(vals) + (0.0,) * 13, values_count=3, flags=0)
    out["imu_packets"].append({"bytes": list(pack_imu_sample(smp)), "ts": 123_000_000 + i,
                               "values": list(vals)})

json.dump(out, sys.stdout)
