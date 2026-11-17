# Vision Gimbal Tracker

Low-latency YOLO + TensorRT pose tracking for an ESP32-S3 pan/tilt gimbal,
with a hardware-free desktop demo and reproducible software checks.
Measure performance on the actual camera, engine, driver and rig; host
processing age does not establish sensor-to-actuator latency or servo travel.

## Features

- Three-process pipeline (Capture → Inference → Output) with leased zero-copy frames
- Ultralytics YOLO26n pose models (human 17-kp, dog 24-kp) exported to TensorRT FP16
- Adaptive Kalman filter with innovation gating and OC-SORT observation-replay
- Optional detector skipping bounded by covariance, measurement age and image-motion checks
- Fixed or measured-host predictive lead with explicit freshness and horizon limits
- Optional laser boresight calibration and laser-dot overlay
- ESP32-S3 firmware: 200 Hz FreeRTOS control loop, USB + WiFi UDP transports
- One packet writer across manual/automatic modes; bounded latest-command delivery
- Shared CLI/GUI lifecycle, responsive desktop controls and explicit auxiliary arming
- Strict configuration, source-aware crop/rotation geometry and atomic calibration records

## Hardware

- NVIDIA GPU with TensorRT-compatible drivers for real inference (development rig: GTX 1650 SUPER)
- USB camera or phone-as-webcam (1080p60 recommended)
- ESP32-S3 board + two MG996R servos + power supply
- Optional: laser diode for boresight calibration

## Quick start

For the software demo and tests, use Python 3.12 in a new project environment:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pip install --no-deps -e .
.venv\Scripts\python scripts/check.py
.venv\Scripts\python -m src.gui.app --demo
```

On Linux, use `python3.12` and `.venv/bin/python`. The demo exercises the actual
three-process tracking graph with synthetic input and forces transports and
auxiliaries off. Run `--help` for supported options. Locked `uv` profiles and the separate GPU installation
are documented in [INSTALL](docs/INSTALL.md).

On Windows, run `launch.bat` for the menu, or use a direct action from PowerShell:

```powershell
.\launch.bat human                 # Live human tracking
.\launch.bat gui                   # Desktop controls; press Start when ready
.\launch.bat demo                  # Software demo without camera or ESP32
.\launch.bat check                 # Read-only environment and serial-port checks
.\launch.bat firmware upload --dry-run  # Inspect the upload command without flashing
```

The launcher preserves the project `.venv`, validates Python 3.12 64-bit, and
checks GPU dependencies only for tracking/export. Set `$env:TAFF_PYTHON` to an
existing interpreter to override selection. Launched tools disable Ultralytics
telemetry and automatic package installation. When the configured serial port is
absent, a single connected native Espressif USB device is selected for that run;
use `--serial-port COM14` to choose explicitly. Configuration files are not
rewritten. Custom video playback disables hardware output, and custom options
are saved as validated JSON under `logs/`. Firmware actions use the VS Code task
definitions and their `C:\PIO` setting. `launch.bat --help` lists direct actions.
Engine checks also validate the target's keypoint layout. Dog tracking needs
24-keypoint pose weights; a 17-keypoint model cannot be substituted by renaming it.

On Windows, connect one Android 12+ phone with wireless ADB and run
`launch.bat scrcpy` from the checkout, or choose **9 – Wireless phone camera**
in the launcher. Preview and direct tracking share the `scrcpy` section of
`config.yaml`. The default is 1280×720, H.264 at 16 Mbps, zero added display
buffering, and automatic selection of the highest reported camera rate from
60 to 120 FPS at that size. Native preview uses scrcpy 5.0.1 hardware decoding
when available. It requires Python 3.12 and the project configuration dependencies,
but does not load CUDA, TensorRT or a tracking model.
Both paths automatically discover local wireless ADB connection services and
retry for up to `connect_timeout_s` (15 seconds by default). They connect
advertised phones concurrently, then use only an authorized online device;
`tcpip_target` is an optional fallback rather than a required fixed IP/port.
Camera discovery checks for Android 12+ and camera hardware, skipping devices
such as TV boxes that cannot supply a camera stream.
Enable Wireless debugging and pair the phone with this PC once. Discovery
requires the phone's mDNS announcements to reach the PC on the local network.

`connection_mode: auto` prefers USB if connected, `tcpip` requires wireless,
and `usb` skips network discovery. With several available phones, selection is
stable by physical serial/transport; `adb_serial` overrides it. Tracking pins
the chosen phone for the session and verifies its physical serial when its IP
or port changes, including when the capture source is reopened. If that phone
disappears, it waits for that phone instead of switching cameras. No device
credentials are read or stored by the tracker, and pairing is handled by ADB.

```powershell
.\launch.bat scrcpy modes                         # Cameras, sizes, rates, hardware encoders
.\launch.bat scrcpy benchmark                     # 20-second FPS check; no video recording
.\launch.bat scrcpy --fps 240                      # Raise the automatic ceiling to 240 FPS
.\launch.bat scrcpy --fps 60 --size 1920x1080       # Prefer a reported 1080p60 mode
.\launch.bat dog --source-backend scrcpy --no-comm  # Direct phone capture without gimbal output
```

Camera capability declarations are advisory; the phone must sustain the mode
over the actual link. Preview rejects a five-second decoded-rate average below
59.5 FPS after three warm-up samples (60 nominal, with integer-counter/59.94 Hz
tolerance). It never accepts a 30 FPS fallback. The benchmark saves only local
numeric results to `logs/scrcpy-benchmark.json`, separating decoded, rendered
and display-skipped FPS. These counters do not prove unique sensor exposures,
end-to-end latency, tracking throughput, or superiority over DroidCam.

High-speed sessions need adequate lighting and a supported resolution. Use
`camera_auto_fps: false` only for a known mode missing from the phone's report;
then set `camera_fps` and `camera_high_speed` explicitly. Codec, bitrate, encoder,
camera ID, torch, zoom and orientation also come from the same YAML section.
The `--fps` and `--size` preview overrides do not rewrite it. Tracking consumes
the YAML settings, keeps source presentation timestamps separate from host
time, and bounds catch-up work so continuous high-rate input cannot starve
frame delivery. After warm-up, tracking stops on sustained sub-60 delivery or
more than 250 ms of newly accumulated stream backlog. The latter compares
elapsed host/source durations, not absolute exposure-to-host latency.
Select `camera.source_backend: scrcpy` to use it by default;
the existing OpenCV/DroidCam default is preserved until a phone benchmark is
available. Close preview before starting tracking on the same phone camera.
See the official [camera modes](https://github.com/Genymobile/scrcpy/blob/v5.0.1/doc/camera.md)
and [video settings](https://github.com/Genymobile/scrcpy/blob/v5.0.1/doc/video.md).

For offline playback, use Python 3.12, the NVIDIA runtime, local human-model
weights, and a video file. Run these commands from the checkout with the
project environment active.

```bash
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps -e .
python scripts/export_engines.py --target human
python -m src.main --mode video --target human --source "videos/numbered.avi" --config config.yaml --no-comm
```

Supply your own clip at the example path or pass its actual path. The tracker
uses TensorRT for playback and disables serial and UDP output with `--no-comm`.
See the [installation guide](docs/INSTALL.md) for environment and asset setup,
the [architecture guide](docs/ARCHITECTURE.md) for process boundaries, and
the [tuning guide](docs/TUNING.md) for repeatable playback benchmarks.

## Project layout

```
src/
  main.py              orchestrator, hotkey loop
  runtime/             shared graph, lifecycle and owned instance locks
  demo.py              synthetic factories using the production process graph
  config.py            frozen-dataclass config schema
  config_loader.py     YAML → PipelineConfig + CLI override
  capture/             camera read + letterbox
  inference/           TRT YOLO + tracker + Kalman
  output/              serial / UDP transport + visualizer
  tracking/            Kalman, ByteTrack, BoT-SORT, 1€ filter
  calibration/         pinhole model and laser boresight
  laser/               HSV laser-dot detector
  shared/              ring buffer, display buffer, protocol, types
  gui/ ui/             PySide6 controls and OpenCV overlays
firmware/esp32s3_gimbal/   ESP-IDF firmware (200 Hz control loop)
android/taffcam/        Android app
tests/                 pytest suite (unit / integration / perf markers)
scripts/               operator commands, calibration, export and shared checks
tools/benchmarks/      offline playback, preprocessing and filter measurements
tools/diagnostics/     local run reports and sensor clock diagnostics
tools/validation/      deterministic tracking and firmware-model regression suite
runs/                  local benchmark output, separated by run and ignored by Git
models/ engines/       local weights and generated TensorRT plans
videos/ logs/          local clips and ordinary runtime output
config.yaml            shared configuration
config.local.yaml      optional complete per-rig configuration, ignored by Git
```

## Testing

```bash
python scripts/check.py  # lint, Ruff format, enforced typed boundaries, software tests
pytest -m "not perf"     # software suite without scheduler-sensitive measurements
pytest -m unit           # fast unit tests
pytest -m integration    # cross-process tests
pytest --cov=src         # coverage report
```

`tests/conftest.py` stubs TensorRT/CUDA at collection time, so the suite
runs without CUDA. Compiled firmware contract tests require GCC or Clang;
native GUI, Android device, GPU parity and electrical timing are separate gates.

Automatic quality now uses bits 0–6; bit 7 exclusively selects manual mode.
Validate control filtering on the rig after upgrading the host/firmware pair.
Auxiliaries start disarmed, stale commands turn them off, and a new command
epoch waits for the firmware's quiet restart interval. CRC and freshness checks
do not authenticate a sender.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, commit convention, and PR
checklist. `AGENTS.md` documents the internal architecture and pitfalls in
more depth.

## License

Repository code: see [LICENSE](LICENSE). Dependencies and model assets retain
their own terms; this repository's license does not replace them. Review the
[Ultralytics licensing terms](https://www.ultralytics.com/license) for its code
and models before distribution or deployment.
