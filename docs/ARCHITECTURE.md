# Architecture

This document is the public-facing architecture overview of **Vision Gimbal Tracker**. For day-to-day contributor guidance and pitfalls, see [`AGENTS.md`](../AGENTS.md).

The system is a low-latency vision-guided pan/tilt tracker. A PC runs YOLO + TensorRT pose detection and produces angular setpoints, an ESP32-S3 runs a 200 Hz servo control loop, and a small binary protocol bridges the two.

---

## 1. System View

```
┌─────────────────────────── PC ─────────────────────────────┐         ┌───────── ESP32-S3 ─────────┐
│                                                             │ Serial  │                            │
│  ┌──────────────┐  ring   ┌────────────────┐  mp.Queue      │ /UDP    │  comm_task (USB+UDP)       │
│  │ CaptureProc  │ ──buf──▶│ InferenceProc  │ ──results────▶│────────▶│  control_task (200 Hz)     │
│  │ OpenCV grab  │ 8 slots │ YOLO + tracker │                │ packets │  servo_driver (LEDC PWM)   │
│  │ + letterbox  │ seqlock │ + Kalman + ORU │                │         │  watchdog + soft-home      │
│  └──────────────┘         └────────────────┘                │         └────────────────────────────┘
│         ▲                          │                        │                       │
│         │                          ▼                        │                       │
│         │                    ┌──────────────┐               │              ┌────────▼────────┐
│         │                    │  OutputProc  │               │              │  MG996R x 2     │
│         │                    │ pkt encoder  │               │              │  (pan + tilt)   │
│         │                    │ + comms TX   │               │              └─────────────────┘
│         │                    └──────────────┘               │
│         │                          │                        │
│         │                          ▼                        │
│         │                ┌────────────────────┐             │
│         │                │ Main process       │             │
│         │                │ cv2.imshow + keys  │             │
│         │                └────────────────────┘             │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

Performance must be measured for the actual source, engine and host. Host frame
processing age excludes unknown sensor/decode delays; commanded servo angles
are not measured physical position or sensor-to-actuator latency.

---

## 2. Process Boundaries

The runtime is **three OS-level processes** plus the main process for display.
`src/runtime/graph.py` owns the same resource/process graph for CLI and GUI.
The GUI serializes lifecycle work on one worker; widget/QPixmap work stays on
the main thread. Failure stops the graph; explicit restart creates fresh resources.

| Process | Owns | Hot-path budget |
|---|---|---|
| `CaptureProcess` | OpenCV `VideoCapture`, letterbox, ring-buffer writes | < 2 ms / frame |
| `InferenceProcess` | TensorRT engine, tracker (BoTSORT), Kalman filter, centroid, pixel→angle | < 10 ms / frame |
| `OutputProcess` | Protocol encoding, serial / UDP TX, manual-mode joystick blend, fail-safe state | < 1 ms / frame |
| Main process | Display, hotkeys, graph supervision; GUI lifecycle worker | display refresh is independent of lifecycle joins |

Inter-process plumbing:

- **Capture → Inference** uses a shared-memory ring buffer with generation counters
  and explicit `FrameLease` lifetime. A nonblocking producer drops input if its
  slot is leased; consumers release in `finally`/context exit. Pixels and source
  geometry stay coherent. The inference path adds no full-frame copy. Default
  `runtime.ring_buffer_slots` is eight. Copied reads also synchronize with leases.
- **Inference → Output**: a standard `multiprocessing.Queue[TrackingMessage]`. Bounded depth; backpressure drops the oldest, never the newest.
- **Any → Main**: an error queue. The graph reports failures and shuts down all
  owned workers. A failed consumer's lease is discarded with the whole graph.

---

## 3. Inference Pipeline

```
frame ──▶ TensorRT YOLO ──▶ postprocess ──▶ BoTSORT ──▶ Kalman + ORU ──▶ centroid ──▶ 1€ filter ──▶ (optional) laser ──▶ TrackingMessage
```

Notable stages:

- **TensorRT YOLO** (`src/inference/trt_engine.py`): FP16, static 640×640, end-to-end NMS, CUDA graph captured after 5 warmup frames. Graceful fallback if graph capture fails.
- **Postprocess** (`src/inference/postprocess.py`): cascading centroid — head keypoints → body keypoints (dogs only) → smart bbox top-portion fallback. MAD outlier rejection, conf-weighted blending, temporal `KeypointStabilizer`.
- **Tracker**: BoTSORT for multi-object association; per-track Kalman state (`src/tracking/kalman.py`) with adaptive R/Q, 8σ Mahalanobis innovation gating, OC-SORT observation re-update, prediction capping (30 max).
- **Lock policy** (`src/inference/process.py`): single-source `_select_primary_track` per frame. Spatial-proximity re-lock when a recent target reappears nearby. Per-track state cache (8 entries, evict oldest) snapshots Kalman + stabilizer + EMA across lock transitions so the gimbal doesn't snap.
- **Adaptive controller** (`src/tracking/adaptive.py`): rolling 120-frame detection-reliability window and 60-frame speed window auto-tune confidence thresholds and hold-time at runtime, in addition to FPS-driven Q / `max_lost` adaptation.
- **Detector scheduling**: stride one runs the detector every frame. Higher strides require a fresh accepted detection, bounded angular covariance forecast, consistent lock/geometry/timestamps and trustworthy sparse image motion. Sparse optical flow validates predicted motion; it does not update semantic tracking measurements or refresh their age.
- **Pinhole geometry** (`src/calibration/camera_model.py`): `pixel_to_angle` via `atan2`, `pixel_velocity_to_angular` for lead. Focal length is derived from `camera.fov` in `config.yaml` (FOV-only — checkerboard intrinsics removed).

The output is a `TrackingMessage` (`src/shared/types.py`) carrying servo angles, angular velocity, hold-time, latency totals, and tracker state.

---

## 4. Output Pipeline

`OutputProcess` (`src/output/process.py`) is intentionally fire-and-forget:

- No retransmission, no blocking ack — keeps the loop deterministic.
- Auto-mode controller (`src/output/auto_controller.py`) is a pure function over `(message, state, config)`: gain-scheduled PD, predictive lead, slew cap, integral decay, deadband, mechanical-limit clamp.
- Predictive lead defaults to a fixed horizon. The opt-in `measured_host` mode adds measured host-read-to-encode age to residual actuator delay, subject to measurement freshness, pixel uncertainty and horizon limits. Unknown sensor exposure/decode age is excluded.
- Manual-mode controller (`src/ui/manual_keyboard.py`) uses ZQSD = fine speed, arrows = coarse speed, with deterministic acceleration ramping and a clock injection point for unit tests.
- Transport selection (`src/output/sender_factory.py`): `serial`, `udp`, or `auto` with health probing. Both transports report health so the main process can flip between them transparently.
- Protocol v2 (`src/shared/protocol.py`): 21-byte little-endian frame with sync byte 0xBB, target angles, angular velocity, tracker state flags, quality, latency. CRC checksum over the body.
- `TransportWriter` owns the sole sequence stream and physical sends. Automatic
  and manual producers publish to one latest-command slot. Mode generations
  invalidate queued stale work; maintenance probes/opening run separately.
  Stop attempts one safe packet and closes from the writer. An already-entered
  OS write cannot be revoked; no UI mode lock is held across it.
- Quality bits 0–6 encode 0–127; bit 7 exclusively means manual. Confidence
  retains its separate 0–255 byte. Corrected filtering requires rig validation.

Sign inversion is applied **only at output encoding**, not in the Kalman state, so the internal pipeline stays sign-agnostic and the same models work on flipped mounts.

---

## 5. Firmware

The ESP32-S3 firmware (`firmware/esp32s3_gimbal/`) is small and disciplined:

- `comm_task.c` — receives packets over USB-CDC and WiFi UDP in parallel, parses, validates, and stores into a spinlock-protected `tracking_command_t` shared structure.
- `control_task.c` — `esp_timer` at 200 Hz, pinned to Core 1. Applies its own EMA chain (stat / slow / mod / fast alphas selected by motion magnitude), velocity + acceleration limits, dead-zone, prediction-decay penalty, and soft-home on watchdog timeout.
- `servo_driver.c` — LEDC 14-bit PWM at 50 Hz; converts target angle → duty cycle with mechanical limits.
- `main.c` — init order: servos → USB → WiFi → control loop. WiFi credentials come from `wifi_secrets.env` (gitignored).

Pure `protocol.c` and `safety_policy.c` are compiled by host tests. USB framing
is bounded and resynchronizes malformed input; USB/UDP share modulo sequence
and timestamp freshness. Duplicate/old packets do not renew the watchdog.
Restart requires more than 2 seconds of tracking silence followed by two
progressing packets within 100 ms; host physical startup waits 2.1 seconds.
CRC/freshness do not authenticate LAN control.

Laser and relay boot off and clear at the first control callback after command
age exceeds 100 ms. Relay activation is capped locally at 500 ms and requires
a fresh OFF before rearming. Existing servo coast/hold/home remains. Host
sessions require explicit auxiliary arming; saved settings do not rearm a restart.

---

## 6. Configuration

All tuning is data-driven:

```
config.yaml ──▶ src/config_loader.load_yaml_config()
                      │
                      ▼
                CLI overrides (src/cli.py argparse)
                      │
                      ▼
                build_config_from_yaml() ──▶ frozen PipelineConfig ──▶ each process
```

`src/config.py` defines frozen dataclasses (`CameraConfig`, `GimbalConfig`, `KalmanConfig`, `AdaptiveConfig`, `PreflightConfig`, …). Frozen-by-default keeps process boundaries safe — no process can mutate config that another process is reading.

Calibration artifacts (`calibration_data/`), TensorRT engines (`engines/`), and YOLO weights (`models/`) are all gitignored. The repo ships only the recipe to produce them.

During local video playback with communications disabled, the CLI and GUI
resolve relative engine and model paths from the directory containing the
selected YAML file. A relative video path in that YAML uses the same directory.
A video path supplied on the CLI is relative to the caller's working directory.

Ordinary tracker runs use owned OS locks. Hardware sessions and calibration
share a per-user hardware lock; numeric PID file contents never authorize
signalling another process. Lock files remain on disk to avoid inode races.
The offline pipeline benchmark gives each child a fresh directory
under `runs/` for its PID state, telemetry, and benchmark report.
This allows two benchmark runs to coexist with the ordinary tracker. Only the
checkout provides `tools/`. The installed `src/` package runs independently.

---

## 7. Failure Modes & Fail-Safes

| Fault | Detection | Recovery |
|---|---|---|
| Camera disconnect | Capture reports failure/exits | Whole graph stops; explicit restart allocates fresh resources |
| GPU / TRT crash | Inference proc reports failure/dies | Whole graph stops, including capture and output |
| Serial-port unplug | `OSError` on write | Output proc reconnects with exponential backoff (0.5 → 5 s) |
| WiFi loss | UDP probe (ping) fails | Background monitor flips `is_connected`; sender drops to serial if available |
| ESP32 packet timeout | Firmware watchdog | Auxiliaries off, servo coast/hold/home; only fresh accepted traffic renews it |
| Target lost | Kalman `prediction_count` exceeds cap | Hold last commanded angle for `hold_time_s`, then re-acquire |

Shared memory is a lifecycle contract, not fault isolation by itself. Owned
workers get bounded graceful stop, terminate and kill escalation. If a worker
still survives, retain resources and hardware ownership; do not launch another
command writer against the same rig.

---

## 8. Testing Strategy

- **Unit** (`pytest -m unit`) — pure functions, dataclasses, controllers, filters.
- **Integration** (`pytest -m integration`) — multi-process boundaries with stubbed hardware.
- **Performance** (`pytest -m perf`) — microbenchmarks excluded from the Windows and Linux software CI jobs.

`tests/conftest.py` stubs TensorRT and CUDA Python bindings at collection time.
File playback with a real engine is a separate NVIDIA-host check.
`python scripts/check.py` is the shared local/CI entry point. The real software
demo runs the production process graph with synthetic factories and forced-off
transports/auxiliaries; GUI heartbeat/shutdown checks exercise that graph.

---

## 9. Where to Start Reading

If you want to follow the data end-to-end, read in this order:

1. `src/runtime/graph.py`, then `src/main.py` — ownership/lifecycle and CLI display.
2. `src/cli.py` — config plumbing.
3. `src/capture/process.py` → `src/shared/ring_buffer.py` — frame in.
4. `src/inference/process.py` → `src/inference/postprocess.py` → `src/tracking/kalman.py` — frame out as angles.
5. `src/output/process.py` → `src/output/auto_controller.py` → `src/shared/protocol.py` — angles to wire.
6. `firmware/esp32s3_gimbal/src/control_task.c` — wire to servo PWM.

The contributor-focused [`AGENTS.md`](../AGENTS.md) lists every key file and the current pitfalls you should know about before editing.
