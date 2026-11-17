# Installation Guide

End-to-end setup for **Vision Gimbal Tracker**: Python/TensorRT pipeline + ESP32-S3 firmware + camera calibration.

The software demo and tests run without a GPU, camera or ESP32. Real inference
and hardware validation use separate installation profiles and checks.

---

## 1. Prerequisites

### PC side
| Component | Version | Notes |
|---|---|---|
| OS | Windows 10/11 or Linux x86_64 | Developed on Windows 10 |
| GPU | NVIDIA, compute 7.5+ | Tested on GTX 1650 SUPER |
| CUDA | Match the selected TensorRT and PyTorch builds | Required for real inference/playback, not the demo |
| TensorRT | 10.x | `python -c "import tensorrt; print(tensorrt.__version__)"` |
| Python | 3.12 exactly | See `.python-version` |
| Git | 2.40+ | |
| C compiler | GCC or Clang on PATH | Required by firmware host tests in the software suite |

### Hardware
- USB camera or phone-as-webcam (1080p60 recommended)
- ESP32-S3 board (tested: ESP32-S3-N16R8)
- Two MG996R servos (pan + tilt) + external 5–6 V power supply
- Optional: red laser diode for boresight calibration

### Firmware toolchain
- [PlatformIO Core](https://docs.platformio.org/en/latest/core/installation/index.html); the project pins Espressif32 6.13.0 and uses ESP-IDF 5.5.3
- USB serial driver for the ESP32-S3 (CP210x or native CDC)

---

## 2. Clone & Python environment

```bash
git clone https://github.com/brahimxallal/TaffTracker.git
cd TaffTracker
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux
source .venv/bin/activate

pip install -r requirements-dev.txt
pip install --no-deps -e .
pre-commit install        # optional: auto-format on commit
```

Verify the environment:
```bash
python scripts/check.py
python -m src.gui.app --demo
```

For distribution checks, `python -m build` creates the wheel and source
distribution. Install the wheel with `requirements.txt` in a separate Python
3.12 environment. From outside the checkout, run that environment's Python
with `-I /absolute/path/to/checkout/scripts/verify_package.py` to verify the
installed package through its actual software demo process graph.

`requirements*.txt` are generated compatibility exports. `pyproject.toml` and
`uv.lock` are authoritative. To manage locked environments without a global tool
install, create a separate tooling environment (Python 3.12):

```powershell
python -m venv .codex_tools/tooling
.codex_tools/tooling/Scripts/python -m pip install uv==0.13.9
.codex_tools/tooling/Scripts/uv sync --locked --extra dev --extra gui
.codex_tools/tooling/Scripts/uv run --no-sync python scripts/check.py
```

On Linux substitute `bin/` for `Scripts/`. Core software dependencies do not
include CUDA, TensorRT, PyTorch or Ultralytics. `gui` adds PySide6. `export` adds
CPU model/ONNX tooling; TensorRT engine export requires `gpu`. Those accelerator
profiles are mutually exclusive. Do not enable system site packages.

If `.venv` already contains a working GPU installation, keep it and use a separate
software environment:

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-software'
.codex_tools/tooling/Scripts/uv sync --locked --extra dev --extra gui
Remove-Item Env:UV_PROJECT_ENVIRONMENT
.venv-software/Scripts/python scripts/check.py
.venv-software/Scripts/python -m src.gui.app --demo
```

After intentionally changing dependencies, run `uv lock` and regenerate the
compatibility exports (use the tooling executable above when it is not on PATH):

```bash
uv export --locked --no-dev --no-hashes --no-emit-project -o requirements.txt
uv export --locked --no-dev --extra dev --extra gui --no-hashes --no-emit-project -o requirements-dev.txt
uv export --locked --no-dev --extra gpu --extra gui --no-hashes --no-emit-project --emit-index-url -o requirements-gpu.txt
```

The `uv.lock` contains artifact hashes; pip exports pin versions. The locked
platforms are Windows AMD64 and Linux x86_64 with Python 3.12.
The legacy `requirements.lock` filename forwards to the GPU export; it is no
longer a separately maintained package snapshot.

---

## 3. Download / place YOLO weights

The repo does **not** ship model weights. Drop them here:

```
models/
├── yolo26n-person-17pose.pt         # 17-keypoint human pose
└── Enhanceddog/
    └── best.pt                       # 24-keypoint dog pose (custom-trained)
```

Use your own Ultralytics-exported weights. Any `.pt` file with a matching keypoint schema works.

---

## 4. Export TensorRT engines on the playback host

Create a separate GPU environment and retain any working installation. The
initial candidate pins PyTorch 2.12.0/cu132, TensorRT 10.16.1.11/cu13 and
cuda-python 13.2.0, matching the inspected rig's installed versions. Resolution
is reproducible; compatibility still requires actual deserialization and playback
on the target GPU. Check NVIDIA's [support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html).

For PowerShell, select a separate environment before syncing:

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.codex_tools/gpu-venv'
.codex_tools/tooling/Scripts/uv sync --locked --extra gpu --extra gui
Remove-Item Env:UV_PROJECT_ENVIRONMENT
.codex_tools/gpu-venv/Scripts/python -m src.main --help
```

Alternatively, create an isolated venv and install `requirements-gpu.txt`, then
install this project with `pip install --no-deps -e .`. Check the selected
interpreter's GPU access before exporting:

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

---

## 5. Camera calibration

### 5.1 Camera FOV
The aiming math uses a pinhole model derived from a single horizontal
field-of-view value. Measure your camera's HFOV once (a ruler at a
known distance is fine — see ["Measuring camera HFOV"](#measuring-camera-hfov))
and set it in `config.yaml`:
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
python scripts/calibrate.py --port COM4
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

## 6. Firmware: flash the ESP32-S3

### 6.1 WiFi credentials
```bash
cp firmware/esp32s3_gimbal/wifi_secrets.env.example firmware/esp32s3_gimbal/wifi_secrets.env
# then edit the two lines
```
`wifi_secrets.env` is gitignored. Keep it local and review what any build or
deployment service receives; Git ignore rules alone are not a privacy boundary.

### 6.2 Build + flash

For a compile-only check from the repository root, run
`python scripts/build_firmware.py` with PlatformIO 6.2.0 on PATH, or pass
`--pio /path/to/pio`. This check skips local Wi-Fi loading, never uploads,
and sets `PLATFORMIO_CORE_DIR=C:\PIO` on Windows. The VS Code firmware tasks
remain the normal interactive build/upload/monitor entry points.

```bash
cd firmware/esp32s3_gimbal
pio run -t upload --upload-port COM4        # Windows
pio run -t upload --upload-port /dev/ttyACM0  # Linux
```
On boot the firmware loads saved NVS offsets when present, otherwise it uses compile-time defaults. Watch the serial console (`pio device monitor`) to confirm USB/WiFi startup and control-loop health.

**Troubleshooting:**
- `Error: Unable to find platform 'espressif32'` → `pio pkg install -g --platform espressif32`
- Use `PLATFORMIO_CORE_DIR=C:\PIO`, `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8` on Windows. ESP-IDF also requires a project path without spaces; changing only the core directory does not repair a spaced project path.
- ESP32 reboots in a loop → check servo power supply is separate from the USB 5 V rail.

---

## 7. Local video playback

Use a local clip you can identify again, such as a synthetic video with a
visible frame counter. Replace the sample filename with its actual path.

```bash
python -m src.main --mode video --target human --source "videos/numbered.avi" --config config.yaml --no-comm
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
