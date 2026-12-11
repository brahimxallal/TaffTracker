# TaffTracker

TaffTracker is a vision-guided pan/tilt gimbal. A PC runs YOLO pose
estimation with TensorRT and sends angular setpoints over USB serial or
Wi-Fi UDP. ESP32-S3 firmware, written in C on ESP-IDF and FreeRTOS, turns
them into smooth servo motion in a 200 Hz control loop and keeps the
gimbal safe when commands stop arriving.

<!-- Demo: put a 5-10 second GIF of the gimbal following a person here,
     for example docs/media/demo.gif, and link the full demo video below it. -->

## Hardware

| Part | Notes |
| --- | --- |
| ESP32-S3 board | Tested on ESP32-S3-DevKitC-1 N16R8 |
| 2 x MG996R servos | Pan and tilt, powered by an external 5-6 V supply |
| Camera | USB camera, or an Android phone through scrcpy |
| PC with an NVIDIA GPU | Runs capture, TensorRT inference and output |
| Optional outputs | Laser diode for boresight calibration, status lamp, relay |

```mermaid
flowchart LR
    Camera[Camera or phone] --> PC[PC: YOLO pose + TensorRT]
    PC -- USB serial or Wi-Fi UDP --> ESP[ESP32-S3]
    ESP -- GPIO 12 PWM --> Pan[Pan servo]
    ESP -- GPIO 11 PWM --> Tilt[Tilt servo]
    ESP -- GPIO 14 --> Laser[Laser]
    ESP -- GPIO 6 --> Lamp[Status lamp]
    ESP -- GPIO 4 --> Relay[Relay]
    PSU[5-6 V servo supply] --> Pan
    PSU --> Tilt
```

Power the servos from the external supply, not from the board, and connect
the supply ground to the ESP32-S3 ground. Pin assignments live in
`firmware/esp32s3_gimbal/include/config.h`. Keep the laser off around people.

## Firmware

- **Control loop:** a 200 Hz `esp_timer` callback pinned to core 1 smooths
  each setpoint and limits servo speed to 300 deg/s and acceleration to
  500 deg/s^2, using ESP-DSP for the vector math.
- **Servo output:** 14-bit LEDC PWM at 50 Hz, 500-2500 us pulses, with
  pan and tilt calibration offsets stored in NVS.
- **Protocol:** versioned binary packets with a sequence number, timestamp
  and CRC-16/CCITT. The stream parser resynchronizes after corrupt bytes,
  and the same packets travel over USB CDC or Wi-Fi UDP.
- **Fail-safe:** when no fresh command arrives, the gimbal coasts after
  100 ms, holds after 500 ms and drives home at 10 deg/s after 2 s. The
  laser, lamp and relay switch on only from a fresh command, and a relay
  pulse is capped at 500 ms.
- **Tests:** the protocol, stream and safety logic compile and run as host C
  tests inside the Python test suite, and CI compiles the firmware on every
  firmware change.

The firmware sources are in `firmware/esp32s3_gimbal/src`. Build and flash
steps are in the [firmware setup](docs/INSTALL.md#6-firmware-build-and-flash).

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
