# Project Guidelines

This repository is a low-latency vision-guided gimbal tracker with a Python multi-process pipeline and ESP32-S3 firmware. Prefer code and tests over documentation changes. Do not add new Markdown files unless the user explicitly asks for them.

## Build And Test

- Python dependencies: isolated Python 3.12, `uv sync --locked --extra dev --extra gui`, or generated `requirements-dev.txt` plus `pip install --no-deps -e .`. Keep working GPU environments until replacement playback is verified.
- For offline playback, use `python -m src.main --mode video --source videos/numbered.avi --config config.yaml --no-comm` with a local clip and a compatible TensorRT engine.
- Use `launch.bat` for the interactive launcher. It preserves the project venv, supports an explicit `TAFF_PYTHON` override, and validates Python 3.12 64-bit before falling back to other environments. `launch.bat check` is read-only; `launch.bat demo` is the hardware-free desktop entry point. Commands and device selection live in `scripts/launcher.py`.
- TensorRT engines are required before first run. Export them with `python scripts/export_engines.py --target all` or a single target.
- Run `python scripts/check.py` for shared local/CI lint, format, typed-boundary and software checks. Performance-marked tests and hardware gates are separate.
- Run maintained tools as modules from the repository root. The playback benchmark stores its report, telemetry, and PID state under a unique `runs/` directory. Use `python scripts/check.py` for the same source, test, script, tool and firmware scopes as CI.
- Run focused tests first when touching a subsystem, then broaden if needed.
- Firmware tasks already exist in VS Code: `Firmware: Build`, `Firmware: Rebuild`, `Firmware: Upload`, `Firmware: Monitor`.
- PlatformIO must use `PLATFORMIO_CORE_DIR=C:\PIO`; builds are known to fail when the core path contains spaces.

## Architecture

- The runtime pipeline is three isolated processes: `CaptureProcess` -> shared ring buffer -> `InferenceProcess` -> result queue -> `OutputProcess`.
- The main process owns display work; keep `cv2.imshow()` and UI event handling there on Windows.
- Shared memory is performance-critical. Use explicit FrameLease acquisition/context release for borrowed reads; generation counters and slot ownership protect pixels/geometry. The producer drops occupied-slot input without waiting. Avoid extra frame copies.
- Inference flow is: leased frame -> source geometry -> TensorRT YOLO -> postprocess -> BoTSORT -> Kalman -> centroid selection -> 1 Euro filtering -> optional laser detection -> `TrackingMessage`.
- Detector skipping is opt-in through a stride above one. Require a fresh accepted detection, bounded angular covariance forecast and trustworthy sparse image motion; optical flow never renews semantic measurement age. Keep sparse motion work bounded by the configured ROI and point limits.
- CLI and GUI share RuntimeGraph. Failed workers stop the whole graph; restart creates fresh events, queues and shared memory. Never signal a process based only on a saved PID.
- One TransportWriter owns packet sequence, sends and closure. Queued mode epochs invalidate stale packets; no ACK/retry loops. Auxiliaries start disarmed and require explicit commands.
- Output flow is intentionally fire-and-forget over serial or UDP. Do not add retransmission or blocking acknowledgements in the control path.
- `gimbal.predictive_lead_mode` defaults to `fixed`. `measured_host` adds host-read-to-encode age to residual actuator delay with freshness, uncertainty and horizon limits. It does not measure exposure-to-actuator latency.
- Firmware runs a 200 Hz control loop on ESP32-S3 and applies its own watchdog, smoothing, and home behavior.

## Conventions

- Configuration is modeled with frozen dataclasses in `src/config.py`, loaded from `config.yaml`, then overridden by CLI arguments.
- Keep dependencies one-way. Checkout-only modules in `tools/` may import `src/`. The installed tracker must run independently of tools and their results. Keep deterministic software validation in `tools/validation/` and production regression coverage in `tests/`.
- Camera geometry uses a pinhole model with `atan2`-based pixel-to-angle conversion. Do not replace it with homography-style mapping for pan/tilt aiming.
- The camera is assumed to be effectively on-axis with the gimbal pivot. Parallax compensation and pose-based depth estimation have been removed; angles come straight from the pinhole `pixel_to_angle` mapping.
- Camera intrinsics derive from source-camera `camera.fov`, then frame geometry handles crop/rotation/letterbox. Checkerboard `intrinsics.npz` is not a runtime input. Versioned calibration records distinguish host boresight from mirrored firmware NVS trims; never apply trim twice.
- Keep latency-sensitive code simple: avoid blocking I/O, avoid unnecessary allocations, and preserve the existing multiprocessing separation.
- Tests are written to run without CUDA or TensorRT hardware. `tests/conftest.py` stubs hardware-only modules during collection.
- Keep changes narrow. Do not collapse process boundaries or remove fail-safe behavior unless the user explicitly asks for that architectural change.

## Desktop GUI Rules

- TaffTracker uses PySide6. Apply PyQt6 UI-development guidance through the PySide6 equivalents: `Signal`, `Slot`, `QObject`, `QThread`, `QThreadPool`, QSS, and Qt layout managers.
- Keep strict separation between UI widgets, view-model/config transforms, runtime orchestration, and hot tracking logic. UI widgets should emit commands or call narrow controller/session APIs, not own business logic.
- Never block the Qt UI thread with camera, TensorRT, serial/UDP, subprocess, filesystem-heavy, or model-loading work. Use the existing multiprocessing runtime, `QThread`, `QThreadPool`, timers, or bounded polling.
- Apply theme rules centrally at the `QApplication` or main-window level. Avoid scattered per-widget inline styling except object names needed by QSS.
- Do not use absolute widget coordinates. Use `QVBoxLayout`, `QHBoxLayout`, `QGridLayout`, `QFormLayout`, stretch factors, size policies, and scroll areas for responsive desktop layouts.
- For cross-thread UI updates, emit lightweight metadata/signals only. Never emit `QPixmap` from a worker thread, and never send full video frames through Qt signals or queues.
- Preserve high-DPI/cross-platform behavior: avoid hardcoded text clipping, verify fonts and controls on Windows first, and use layouts/size policies instead of fixed pixel placement.
- For custom widgets, keep painting inside `paintEvent`, avoid expensive allocations per paint, and request updates with Qt mechanisms rather than tight loops.
- Add focused tests around view-model/config transforms and runtime-session boundaries. GUI smoke checks should verify that windows launch, controls are visible, and software-only demo mode works without CUDA/camera/ESP32.

## Important Pitfalls

- The checked-in TensorRT engine may exist for one model while another target still needs export. Check the requested target before assuming runtime is ready.
- GPU locks are candidate environments until deserialization/playback is verified on the target GPU. Generated engine sidecars record hashes, versions and export arguments.
- `sdkconfig.esp32s3` is the authoritative ESP-IDF config for firmware behavior. Do not assume `sdkconfig.defaults` alone controls the build.
- For ESP-IDF 5.5.3, `CONFIG_ESP_TIMER_SHOW_EXPERIMENTAL=y` must be enabled before CPU affinity settings for the timer take effect.
- Ultralytics TensorRT exports in this repo include a metadata prefix before the serialized plan; custom engine loaders must account for that.

## Key Files

- `src/runtime/graph.py`: shared resource/process lifecycle and explicit session controls
- `src/main.py`: CLI entry and the main display/hotkey loop
- `src/cli.py`: argparse, YAML + CLI config assembly, and `validate_environment`
- `src/process_supervisor.py`: error-queue drain, dead-process detection, graceful stop, cleanup
- `src/ui/overlays.py`: pure OpenCV renderers for the help panel and laser-cal HUD
- `src/ui/hotkeys.py`: keyboard-event dispatch rules for the main display loop
- `src/capture/process.py`: frame capture and ring-buffer writes
- `src/inference/process.py`: TensorRT inference, tracking, smoothing, and pinhole pixel→angle generation
- `src/inference/telemetry.py`: `format_profiler_summary` + `write_profiler_summary` — per-run profiler log line and shutdown-time CSV/JSON metrics dump
- `src/inference/postprocess.py`: YOLO parsing and centroid selection logic
- `src/output/process.py`: protocol encoding, comms, and output fail-safe behavior
- `src/output/diagnostics.py`: `draw_diagnostics` + `get_transport_status` HUD helpers for the output process
- `src/output/sender_factory.py`: `create_sender(comm_config)` — chooses Serial/UDP/Auto transport
- `src/output/telemetry.py`: `write_metrics_summary` — shutdown-time JSON snapshot of packet + display stats
- `src/output/manual_control.py`: `ManualVelocityTracker` + `boost_manual_velocity` + `build_manual_packet` + `rewrite_packet_sequence` — manual-mode velocity differentiator, response-floor helper, v2 packet builder, and post-lock sequence/CRC rewriter
- `src/shared/ring_buffer.py`: shared-memory transport implementation
- `src/shared/protocol.py`: binary packet format used by firmware
- `src/shared/preflight.py`: `FrameHealthMonitor` AE/AWB/AF-drift detector (consumed by the inference process)
- `src/calibration/camera_model.py`: camera geometry and pixel-to-angle conversion
- `config.yaml`: runtime tuning and hardware alignment source of truth
- `scripts/export_engines.py`: required TensorRT export step
- `scripts/calibrate.py`: USB-confirmed firmware center trims; `laser_calibrator.py` manages separate host boresight
- `tests/conftest.py`: test-time hardware stubs and common fixtures

## Practical Defaults For Agents

- When debugging Python logic, start with targeted `pytest` runs.
- When debugging firmware behavior, use the existing VS Code tasks instead of ad hoc PlatformIO commands.
- When touching aiming math, inspect both `src/inference/process.py` and `src/calibration/camera_model.py` together.
- When touching tracking behavior, verify interactions across postprocess, ByteTrack, Kalman, and output fail-safe paths.
