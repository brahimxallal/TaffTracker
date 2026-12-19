# Installation Guide

Set up the TaffTracker desktop demo, TensorRT runtime, cameras, and ESP32-S3
firmware.

The software demo and tests run without a GPU, camera or ESP32. Real inference
and hardware validation use separate installation profiles and checks.

---

## 1. Prerequisites

### PC side
| Component | Version | Notes |
|---|---|---|
| OS | Windows AMD64 or Linux x86_64 | Locked dependency profiles |
| GPU | NVIDIA, compute 7.5+ | Tested on GTX 1650 SUPER |
| CUDA | Match the selected TensorRT and PyTorch builds | Required for real inference/playback, not the demo |
| TensorRT | 10.x | `python -c "import tensorrt; print(tensorrt.__version__)"` |
| Python | 3.12 exactly | See `.python-version` |
| Git | | Required to clone the checkout |
| C compiler | GCC or Clang on PATH | Required by firmware host tests in the software suite |

On Debian or Ubuntu, install `libegl1` and `libopengl0` if Qt reports missing
OpenGL libraries. The interactive demo also needs a desktop session.

### Hardware
- USB camera or phone-as-webcam (1080p60 recommended)
- ESP32-S3 board (tested: ESP32-S3-N16R8)
- Two MG996R servos (pan + tilt) + external 5–6 V power supply
- Optional: red laser diode for boresight calibration

### Firmware toolchain
- [PlatformIO Core](https://docs.platformio.org/en/latest/core/installation/index.html); the project pins Espressif32 6.13.0 and uses ESP-IDF 5.5.3
- USB serial driver for the ESP32-S3 (CP210x or native CDC)

---

## 2. Clone and set up Python

Follow the [desktop demo quick start](../README.md#try-the-desktop-demo) for
the pip setup. To sync directly from `uv.lock`, clone the repository and run
these PowerShell commands from its root. The tooling environment keeps the
pinned version of `uv` independent of your system tools.

```powershell
py -3.12 -m venv .codex_tools/tooling
.\.codex_tools\tooling\Scripts\python.exe -m pip install uv==0.13.9
$env:UV_PROJECT_ENVIRONMENT = '.venv-software'
.\.codex_tools\tooling\Scripts\uv.exe sync --locked --extra dev --extra gui
Remove-Item Env:UV_PROJECT_ENVIRONMENT
.\.venv-software\Scripts\python.exe -m src.gui.app --demo
```

On Linux, run the equivalent commands from the checkout.

```bash
python3.12 -m venv .codex_tools/tooling
.codex_tools/tooling/bin/python -m pip install uv==0.13.9
UV_PROJECT_ENVIRONMENT=.venv-software .codex_tools/tooling/bin/uv sync --locked --extra dev --extra gui
.venv-software/bin/python -m src.gui.app --demo
```

The software profile runs separately from any existing GPU installation.
Core dependencies omit CUDA, TensorRT, PyTorch, and Ultralytics. The
`gui` extra adds Qt, `export` adds CPU model and ONNX tooling, and
`gpu` enables TensorRT runtime and engine export. Choose one of `export`
and `gpu` per environment.

`pyproject.toml` declares dependencies, `uv.lock` pins resolved artifacts,
and `requirements*.txt` are generated pip exports. The legacy
`requirements.lock` points to the GPU export. See
[maintaining dependencies](../CONTRIBUTING.md#maintaining-dependencies) for the
regeneration commands.

---

## 3. Download / place YOLO weights

The repo does **not** ship model weights. Drop them here:

```
models/
├── yolo26n-person-17pose.pt         # 17-keypoint human pose
└── Enhanceddog/
    └── best.pt                       # 24-keypoint dog pose (custom-trained)
```

Use Ultralytics-compatible pose weights for the selected target. Match the
keypoint layout and ordering as well as the count.

---

## 4. Export TensorRT engines on the playback host

Create a separate GPU environment and retain any working installation. The
lock pins the GPU stack. Verify that the selected build can deserialize the
engine and play a local clip on the target GPU. See NVIDIA's
[TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html).

For PowerShell, select a separate environment before syncing:

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.codex_tools/gpu-venv'
.\.codex_tools\tooling\Scripts\uv.exe sync --locked --extra gpu --extra gui
Remove-Item Env:UV_PROJECT_ENVIRONMENT
. .\.codex_tools\gpu-venv\Scripts\Activate.ps1
```

Use the tooling environment from [the Python setup](#2-clone-and-set-up-python).
On Linux, set `UV_PROJECT_ENVIRONMENT=.codex_tools/gpu-venv` for the tooling
`uv sync` command, then run `source .codex_tools/gpu-venv/bin/activate`.
Alternatively, install `requirements-gpu.txt` in a separate Python 3.12
environment and run `python -m pip install --no-deps -e .` there.
Check the active interpreter before exporting.

```bash
python -c "import torch, tensorrt; print(torch.cuda.is_available(), torch.version.cuda, tensorrt.__version__)"
```

The first value should be `True`. From the repository root, export the
target you intend to use. The default export uses the local weights above.

```bash
python scripts/export_engines.py --target human
python scripts/export_engines.py --target dog
```

Output lands in `engines/` (gitignored). Defaults are FP16 at 640×640,
end-to-end NMS and a 4 GB builder workspace limit. Export duration and memory
requirements depend on the model and GPU. Each engine has a JSON sidecar with
model/engine hashes, shape, precision, versions and export arguments. A missing
legacy sidecar warns; a mismatched hash fails validation.

Re-export when you change:
- GPU (engines are not portable across GPUs)
- TensorRT version
- Model weights

### Live camera and desktop controls

On Windows, use `launch.bat` for the menu. With the PowerShell GPU
environment from the previous section, select its interpreter and run one of
the actions below.

```powershell
$env:TAFF_PYTHON = (Resolve-Path .\.codex_tools\gpu-venv\Scripts\python.exe).Path
.\launch.bat check                           # Check the environment and serial ports
.\launch.bat human --no-comm                 # Preview live human tracking
.\launch.bat human --comm serial --serial-port COM4  # USB serial only
.\launch.bat gui                             # Open desktop controls, then press Start
```

Replace `COM4` with your device's port. With automatic selection, the
launcher can use a single connected native Espressif USB device when the
configured port is unavailable. Live tracking actions check GPU imports,
CUDA availability, and the selected model's engine before starting. Use
`launch.bat demo` for synthetic input. The launcher checks
`TAFF_PYTHON` before the checkout's `.venv` and keeps that environment intact.
Run `Remove-Item Env:TAFF_PYTHON` to clear the override in PowerShell.

On Linux, with the GPU environment active, preview a camera by passing its
index. Add `--source-backend scrcpy` to use the scrcpy config instead.

```bash
python -m src.main --mode camera --target human --source 0 --no-comm
```

Set up your camera, servo power, and USB or Wi-Fi transport before enabling
gimbal output. Auxiliaries start disarmed. Use `--no-comm` while checking
the camera and tracking. To keep rig-specific settings local, copy the full
`config.yaml` to `config.local.yaml`, edit the copy, and pass
`--config config.local.yaml`.

### Android camera via scrcpy

For Windows preview, download `scrcpy-win64-v5.0.1.zip` from the
[scrcpy 5.0.1 Windows bundle](https://github.com/Genymobile/scrcpy/releases/tag/v5.0.1)
and extract its `scrcpy-win64-v5.0.1` directory into `.codex_tools` in the
checkout. Keep the client, `adb.exe`, and `scrcpy-server` directly in that
directory. If installed elsewhere, set
`scrcpy.scrcpy_dir` in your local config. Direct tracking uses ADB and the
matching server and decodes the stream with PyAV. Native preview needs the
software Python environment and uses hardware decoding when available.

Use an Android 12+ phone with camera support. For wireless operation, enable
Wireless debugging and [pair the phone with ADB](https://developer.android.com/tools/adb#connect-to-a-device-over-wi-fi).
Discovery uses the phone's mDNS service on the local network and waits up to
`scrcpy.connect_timeout_s` (15 seconds by default). Use
`scrcpy.tcpip_target` for an explicit IP and port if mDNS is unavailable.
The default `connection_mode: auto` prefers USB. Use `tcpip` to require
wireless or `usb` to skip network discovery. Use `adb_serial` to choose
between connected phones. If the connection drops during tracking, TaffTracker
tries to reconnect to the same phone.

```powershell
$env:TAFF_PYTHON = (Resolve-Path .\.venv-software\Scripts\python.exe).Path
.\launch.bat scrcpy modes
.\launch.bat scrcpy benchmark
.\launch.bat scrcpy --fps 60 --size 1920x1080

$env:TAFF_PYTHON = (Resolve-Path .\.codex_tools\gpu-venv\Scripts\python.exe).Path
.\launch.bat human --source-backend scrcpy --no-comm
Remove-Item Env:TAFF_PYTHON
```

Set the interpreter paths to match your environments. If using a local
config, pass `--config config.local.yaml` to both preview and tracking. The
`scrcpy` section configures both paths. The shipped profile selects the
highest reported mode from 60 to 120 FPS at 1280×720 with H.264 at 16 Mbps.
The `--fps` and `--size` switches apply to preview only. Use
`camera_auto_fps: false`, `camera_fps`, and `camera_high_speed` for a known
mode your phone omits from its report. Close the preview before tracking
with the same phone camera.

The 20-second preview benchmark saves numeric results in
`logs/scrcpy-benchmark.json`, including decoded, rendered, and display-skipped
FPS. After warm-up, preview rejects a five-second decoded average below
59.5 FPS. Direct tracking also stops on sustained sub-60 delivery or more
than 250 ms of newly accumulated backlog. Use hardware measurements for
unique sensor exposures or end-to-end latency.
See the upstream [camera modes](https://github.com/Genymobile/scrcpy/blob/v5.0.1/doc/camera.md)
and [video options](https://github.com/Genymobile/scrcpy/blob/v5.0.1/doc/video.md).

---

## 5. Camera calibration

### 5.0 Automatic calibration
`launch.bat calibrate` (or `python scripts/calibrate.py` on Linux) needs the
laser and USB serial. It finds the ESP32 port and a working camera, learns the
servo directions from small moves, centres the laser, saves the centre trim to
the ESP32, and sweeps pan and tilt to fit an effective FOV. It writes
`camera_fov_deg`, `invert_pan`, `invert_tilt`, `source` and `serial_port` to
`calibration_data/rig_profile.json`. The launcher, the CLI and the GUI apply
that file on top of `config.yaml`; command-line options still win. It keeps
the FOV and directions from `config.yaml` when tracking uses a phone path or a
rotated orientation, because it calibrates through the OpenCV camera. It
refuses to save when the dot is lost or the sweep is too noisy. Delete the file
to go back to `config.yaml`. The sections below are the manual way.

### 5.1 Camera FOV
The aiming math uses a pinhole model derived from a single horizontal
field-of-view value. Automatic calibration measures it for you. To set it by
hand, measure your camera's HFOV once (a ruler at a known distance is fine,
see ["Measuring camera HFOV"](#measuring-camera-hfov)) and set it in
`config.yaml`:
```yaml
camera:
  fov: 66.2           # phone camera example; set to your camera's value
```
`CameraModel.from_fov()` computes focal length as `fx = (width/2) / tan(hfov/2)`.
HFOV describes the physical source image before host cropping, rotation and
letterboxing. Per-frame geometry transforms those intrinsics into processing
coordinates while preserving physical camera pan/tilt axes. scrcpy quarter-turns
and flips are supported; arbitrary `scrcpy.angle` is rejected for calibrated aiming.

> Earlier versions supported intrinsic checkerboard calibration via
> `intrinsics.npz`. That path was removed — the printed-checkerboard
> workflow is not part of the current runtime. Validate aiming error on the
> actual lens, crop, camera mounting and working distance.

### 5.2 Laser boresight
During an explicitly armed tracking session, press `k` to enter host boresight
calibration, use the displayed controls, and press Enter to save. This host
correction is distinct from the firmware center trim below.
`scripts/laser_capture.py` is only a diagnostic helper that saves `logs/laser_frame.png` and prints HSV values for threshold tuning.

### 5.3 Gimbal center calibration
Align the laser with the optical center and persist servo offsets to ESP32 NVS:
```bash
python scripts/calibrate.py --manual --port COM4
```
Saves `calibration_data/servo_limits.json` and pushes the offsets to
firmware so the next boot uses them automatically.
The versioned local record distinguishes acknowledged firmware NVS trims from
host boresight corrections. Firmware trims are a local mirror and are never
added a second time on the PC. Writes are atomic; legacy flat records remain
readable. Recorded geometry mismatches require explicit recalibration or an
inline correction. Boot and runtime restart leave auxiliaries disarmed.

#### Measuring camera HFOV
Place an object of known width `W` (e.g. a 30 cm ruler) at a known
distance `D` (e.g. 1.0 m) perpendicular to the camera. Note the pixel
width `w` it spans in the frame, then:

```
hfov_deg = 2 * degrees(atan((W / (2 * D)) * (image_width_px / w)))
```

Use the same units for `W` and `D`, and measure `w` in the uncropped source
image. For example, W=0.30 m, D=1 m, image width=1920 px and w=480 px give
about 61.93°. Select and calibrate the lens used during tracking.

---

## 6. Firmware build and flash

### Optional Wi-Fi configuration

For Wi-Fi, copy `wifi_secrets.env.example` to `wifi_secrets.env` in the
firmware directory and fill in the values locally. The destination is
gitignored. USB serial works without Wi-Fi configuration.

### Compile and upload

Run `python scripts/build_firmware.py` from the repository root with
PlatformIO 6.2.0 on PATH, or pass `--pio /path/to/pio`. The compile-only check
skips local Wi-Fi loading and uses `C:\PIO` as PlatformIO's core directory
on Windows.

On Windows, use the VS Code **Firmware: Build**, **Firmware: Upload**, and
**Firmware: Monitor** tasks. The launcher uses those same task definitions.
With the board connected, run `.\launch.bat firmware upload --dry-run` to
inspect the command and confirm the port before uploading. For a command
preview without a board, use `.\launch.bat firmware build --dry-run`.
Keep the checkout path free of spaces for ESP-IDF.

On Linux, run `pio run -t upload --upload-port /dev/ttyACM0` from
`firmware/esp32s3_gimbal`, replacing the device path with your serial device.
Use `pio device monitor --port /dev/ttyACM0` to check USB, Wi-Fi, and
control-loop startup. On boot the firmware loads saved NVS offsets when
present.

**Troubleshooting:**
- `Error: Unable to find platform 'espressif32'` → `pio pkg install -g --platform espressif32`
- For manual PlatformIO commands on Windows, set `PLATFORMIO_CORE_DIR` to
  `C:\PIO`, `PYTHONUTF8` to `1`, and `PYTHONIOENCODING` to `utf-8`.
- ESP32 reboots in a loop → check servo power supply is separate from the USB 5 V rail.

---

## 7. Local video playback

After exporting the engine, use a local clip or generate a synthetic input
from the checkout. The generator requires a new output path. Use the synthetic
clip to check playback and timing. Use a clip with the target visible to
evaluate detection and tracking.

```bash
python -m tools.benchmarks.make_numbered_clip
python -m src.main --mode video --target human --source "videos/pacing-numbered-30fps.avi" --config config.yaml --no-comm
```

This command uses the selected TensorRT engine, opens the local video,
and disables serial and UDP output. Add `--headless` to omit the window.

For host-specific settings, copy the full `config.yaml` to the adjacent
ignored `config.local.yaml` and select it with `--config`. During local video
playback with `--no-comm`, relative engine, model, and YAML video paths start
at the selected YAML file's directory. A relative `--source` argument starts
at the caller's working directory. Quote paths with spaces.

To use the CLI from another directory, install the checkout with
`python -m pip install -e .` from its root, then use the installed command.
For the optional GUI entry point, install `python -m pip install -e ".[gui]"`.
Both entry points accept `--config`.

```powershell
tracker --config "C:\Tracking Lab\TaffTracker\config.local.yaml" --mode video --target human --source "clips\numbered.avi" --no-comm
```

On a second NVIDIA host, place the same input and configuration locally,
export or validate the selected engine there, and run the same clip with
`--no-comm`. Record that host's GPU, runtime versions, and playback outcome
before reporting compatibility.

Useful flags:
| Flag | Purpose |
|---|---|
| `--target dog` | Switch to 24-keypoint dog model |
| `--mode video --source path/to/video.mp4 --no-comm` | Local video playback with transport disabled |
| `--headless` | Skip the OpenCV window (for benchmarking / logging runs) |
| `--profile` | Enable profiler output |
| `--config path/to/config.yaml` | Override the default config file |
| `--debug` / `--log-level DEBUG` | Verbose logs |

---

## 8. Verify tests pass

```bash
python -m pytest tests -m "not perf"
```

`tests/conftest.py` supplies test doubles for CUDA and TensorRT. Actual engine
compatibility requires playback on the target NVIDIA host.

### Android capture build

Use JDK 17, Android SDK platform 35 and build-tools 34.0.0. Set `JAVA_HOME` and
`ANDROID_HOME` to those local installations. The checked-in Gradle 8.9 wrapper
verifies its distribution checksum; `gradle/wrapper/gradle-wrapper.jar.sha256`
records the wrapper JAR checksum. From `android/taffcam` run:

```powershell
.\gradlew.bat --no-daemon --console=plain :protocol-tests:test :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
```

On Linux use `bash ./gradlew` with the same tasks. The pure JVM tests and Python
tests share fixed wire vectors. These checks build an APK without connecting a
phone. Camera2/vendor controls, device lifecycle and camera/IMU clock alignment
still require separate device measurements.

---

## 9. Common next steps

- **Tune for your scene:** edit `config.yaml` — thresholds, Kalman R/Q, smoothing alphas, gimbal limits.
- **Add a new target class:** define a `PoseSchema` in `src/shared/pose_schema.py`, add weights + engine, extend `default_tracking_config()`.
- **Swap transport:** set `comms.channel: auto` / `serial` / `udp` in `config.yaml`.

For architecture details see [AGENTS.md](../AGENTS.md). For contribution guidelines see [CONTRIBUTING.md](../CONTRIBUTING.md).
