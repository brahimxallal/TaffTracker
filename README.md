# TaffTracker

TaffTracker uses YOLO pose estimation to guide an ESP32-S3 pan/tilt gimbal.
The host runs TensorRT inference and sends angular setpoints over USB serial
or Wi-Fi UDP. The firmware applies them in a 200 Hz control loop.

**Start with the [desktop demo](#try-the-desktop-demo).** It runs the same
capture, inference, and output process graph with synthetic input. You need
Python 3.12 and a desktop, and the demo disables physical outputs.

## Try the desktop demo

Clone the repo and use a new environment in the checkout. Keep any existing
GPU environment. The commands below use the locked Windows AMD64 and Linux
x86_64 dependency profiles.

```powershell
git clone https://github.com/brahimxallal/TaffTracker.git
cd TaffTracker
py -3.12 -m venv .venv-software
.\.venv-software\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv-software\Scripts\python.exe -m pip install --no-deps -e .
.\.venv-software\Scripts\python.exe -m src.gui.app --demo
```

On Linux, use `python3.12 -m venv .venv-software` and
`.venv-software/bin/python` for the remaining commands. The
[installation guide](docs/INSTALL.md#2-clone-and-set-up-python) also covers
`uv sync --locked`.

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Inspect a Windows setup | `launch.bat check` or `launch.bat --help` |
| Run TensorRT on a local clip | [GPU setup and engine export](docs/INSTALL.md#4-export-tensorrt-engines-on-the-playback-host), then [video playback](docs/INSTALL.md#7-local-video-playback) |
| Track from a camera | [Live camera and desktop controls](docs/INSTALL.md#live-camera-and-desktop-controls) |
| Use an Android phone as a camera | [Android camera via scrcpy](docs/INSTALL.md#android-camera-via-scrcpy) |
| Build or flash the ESP32-S3 | [Firmware setup](docs/INSTALL.md#6-firmware-build-and-flash) |
| Measure or tune the tracker | [Tuning and validation](docs/TUNING.md) |

Live tracking and GPU playback require an NVIDIA GPU, a compatible runtime,
and a locally exported TensorRT engine for the chosen model. Human tracking
uses 17-keypoint YOLO pose weights. Dog tracking uses custom 24-keypoint
weights. Bring your own weights and video clips.

## How it works

Capture publishes frames to a shared-memory ring. Inference leases each
frame, runs pose estimation and tracking, and converts image coordinates to
pan/tilt angles. Output handles command shaping, packet encoding, and
transport. The desktop and CLI share lifecycle management. See
[Architecture](docs/ARCHITECTURE.md).

The benchmark reports host processing and playback timing for the tested
source, engine, and host. Sensor-to-actuator latency requires an external
measurement on the rig. See [offline playback and benchmarks](docs/TUNING.md#offline-playback-and-benchmarks).

## Verify and contribute

Run the shared software checks from the checkout with the development
environment's Python. The suite uses hardware doubles and requires GCC or
Clang for the compiled firmware host tests.

```powershell
.\.venv-software\Scripts\python.exe scripts/check.py
```

On Linux, use `.venv-software/bin/python scripts/check.py`.

[Contributing](CONTRIBUTING.md) covers the test scopes, package checks,
and changes to runtime boundaries. Use [Security policy](SECURITY.md) to
report a vulnerability privately.

## License

TaffTracker's code is available under the [MIT License](LICENSE).
Dependencies and model assets retain their own terms, including the
[Ultralytics licensing terms](https://www.ultralytics.com/license).
