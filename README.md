<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/tafftracker-banner-dark.svg">
  <img src="docs/media/tafftracker-banner-light.svg" alt="TaffTracker: a pose skeleton held in a green lock box, its earlier positions fading behind it" width="100%">
</picture>

<br>

[![tests][tests-shield]][tests-url]
[![firmware][firmware-shield]][firmware-url]
[![Python][python-shield]][python-url]
[![ESP-IDF][espidf-shield]][espidf-url]
[![TensorRT][tensorrt-shield]][tensorrt-url]
[![License: MIT][license-shield]][license-url]

🎯 [How it works](#how-it-works) &nbsp;&middot;&nbsp;
⚡ [Install](#install) &nbsp;&middot;&nbsp;
📐 [Architecture](docs/ARCHITECTURE.md)

</div>

TaffTracker points a two-servo gimbal at a person or a dog and keeps it there. A camera streams to a PC, a YOLO26 pose model on TensorRT finds the target, and an ESP32-S3 drives the servos in a 200 Hz loop. On my rig it runs at about **59 FPS** on a 1080p60 source with about **10 ms** of processing latency on the PC side.

I've been building robots since 2018. I made this one end to end: the vision pipeline, the firmware, the binary protocol between them and the rig itself.

<!-- TODO(Brahim): add a short GIF of the real gimbal following someone, or of the OpenCV
     tracking window, as docs/media/rig.gif (under 10 MB), and uncomment the line below. -->
<!-- ![TaffTracker following a person](docs/media/rig.gif) -->

## How it works

```mermaid
flowchart LR
    Cam[Camera or phone] --> Cap[Capture process]
    Cap -- shared-memory ring --> Inf["Inference process<br/>TensorRT YOLO26 pose<br/>BoT-SORT + Kalman"]
    Inf -- latest result only --> Out["Output process<br/>angles to CRC16 packets"]
    Out -- USB serial or Wi-Fi UDP --> FW["ESP32-S3 firmware<br/>200 Hz control loop"]
    FW --> Servos[Pan and tilt servos]
```

The PC side runs as three separate processes, so a slow frame never holds up the servo commands.

- **Capture** writes frames into a shared-memory ring buffer. If a slot is still in use, it drops the frame instead of waiting.
- **Inference** runs the pose model, matches detections to tracks with BoT-SORT, smooths the target with a Kalman filter and a 1 Euro filter, and turns pixels into angles with a pinhole camera model.
- **Output** packs the angles into a small binary packet with a CRC16 checksum. There are no ACKs or retries, so a newer packet always replaces an older one.

The firmware applies its own smoothing and speed limits. When packets stop arriving, it steps down in stages:

| Time since the last valid packet | What the gimbal does |
| --- | --- |
| Over 100 ms | Coasts on its last motion, laser off |
| Over 500 ms | Holds its position |
| Over 2 s | Returns home at 10°/s |

Only a fresh, valid packet moves it back to tracking. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the rest.

## Hardware

| Part | Notes |
| --- | --- |
| ESP32-S3 | Tested on ESP32-S3-N16R8 |
| 2 × MG996R servos | Pan and tilt, on their own 5 to 6 V supply |
| Camera | USB webcam or an Android phone (DroidCam, scrcpy or the TaffCam app) |
| NVIDIA GPU | Compute 7.5 or newer, tested on a GTX 1650 SUPER |
| Laser diode (optional) | Used for boresight calibration |

| ESP32-S3 pin | Connected to |
| --- | --- |
| GPIO 12 | Pan servo signal |
| GPIO 11 | Tilt servo signal |
| GPIO 14 | Laser |
| GPIO 6 | Lamp (on while a target is locked) |
| GPIO 4 | Relay |

<!-- TODO(Brahim): add a photo of the rig and its wiring, for example docs/media/rig.jpg -->

> [!WARNING]
> If you fit the laser, keep it away from people's eyes. The firmware turns it off when the link drops, but that does not make it safe to aim at anyone.

## Install

One command sets up everything on Windows:

```powershell
git clone https://github.com/brahimxallal/TaffTracker.git
cd TaffTracker
.\setup.bat
```

On Linux, run `./setup.sh` instead.

Setup finds 64-bit Python 3.12 and offers to install it if it's missing. Then it checks the GPU. With an NVIDIA card of compute 7.5 or newer and driver 580 or newer, it installs the GPU packages into `.venv`, downloads the public YOLO26n pose weights and builds a TensorRT engine for that card. Without one, it sets up `.venv-software` so you can run the tests. It ends with a readiness check, and running it again only redoes what's missing.

| Option | What it does |
| --- | --- |
| `--dry-run` | Shows the plan and changes nothing |
| `--cpu` | Skips the GPU packages and sets up the tests only |
| `--yes` | Answers yes to every question |

On a GPU machine, setup also installs PlatformIO 6.2.0 into `.codex_tools` so the launcher can flash the ESP32-S3. On Windows it downloads scrcpy 5.0.1 for phone cameras and checks it against the SHA-256 that scrcpy publishes.

For dog tracking, put your dog weights at `models/Enhanceddog/best.pt` before you run setup. [docs/INSTALL.md](docs/INSTALL.md) covers manual setup and the phone camera.

### Calibration

The first time you track with the gimbal plugged in, the launcher offers to calibrate it. Press Enter and it does the rest by itself, in about a minute:

- finds the ESP32 (native USB, or a CP210x, CH34x or FTDI adapter when there is only one) and the camera
- moves each servo a little and watches the laser dot to learn which way each axis turns
- centres the dot and saves that trim to the ESP32
- sweeps pan and tilt to measure the camera's field of view, including any servo scale error

The results go to `calibration_data/rig_profile.json`, which the tracker reads on top of `config.yaml`. Your `config.yaml` is never edited, and deleting the file brings its values back. Calibration needs the laser, because the camera has to see where the gimbal points. Run it again any time with `.\launch.bat calibrate`.

## Usage

`launch.bat` opens a menu for tracking, calibration, engine export and firmware. You can also run each action on its own:

```powershell
.\launch.bat check                       # read-only check of Python, engines and ports
.\launch.bat human --no-comm             # track a person, gimbal not connected
.\launch.bat firmware upload --dry-run   # show which port it would flash
.\launch.bat firmware upload             # flash the ESP32-S3
.\launch.bat calibrate                   # automatic calibration (manual and reset also work)
.\launch.bat human                       # track a person with the gimbal
.\launch.bat dog                         # track a dog
```

Tracking opens a window with the camera feed and the overlay. ESC stops it and H shows the controls. On Linux, run the tracker straight from the environment:

```bash
.venv/bin/python -m src.main --mode camera --target human --source 0 --no-comm
pio run -d firmware/esp32s3_gimbal -t upload --upload-port /dev/ttyACM0
```

To run a recorded clip without the gimbal:

```powershell
python -m src.main --mode video --source videos/your_clip.mp4 --config config.yaml --no-comm
```

Settings live in `config.yaml`, and command-line arguments override them. More in the docs:

- [Use an Android phone as the camera](docs/INSTALL.md#android-camera-via-scrcpy)
- [Calibrate the camera FOV and the laser](docs/INSTALL.md#5-camera-calibration)
- [Measure latency and tune the filters](docs/TUNING.md)

## Tests

More than 1,500 tests run without a GPU, a camera or an ESP32. Test doubles stand in for the hardware, and the firmware's protocol and safety code is compiled and tested on the host.

```powershell
.\.venv-software\Scripts\python.exe scripts/check.py
```

CI runs the same checks on Ubuntu and Windows, plus the firmware and Android builds. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Roadmap

- [ ] Publish newer latency figures (the current build is faster than the old demo video)
- [ ] Rebuild the rig with better components
- [ ] Move the latency-critical host code to Rust (in progress on a separate branch)

<!-- TODO(Brahim): add what your newest code on the PC does that is not pushed yet. -->

## License

MIT, see [LICENSE](LICENSE). Dependencies and model weights keep their own licenses, including the [Ultralytics license](https://www.ultralytics.com/license). To report a security problem privately, see [SECURITY.md](SECURITY.md).

Built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [BoT-SORT](https://github.com/NirAharon/BoT-SORT), the [1 Euro filter](https://gery.casiez.net/1euro/) and [scrcpy](https://github.com/Genymobile/scrcpy).

## Contact

Brahim Allal · [@brahimxallal](https://github.com/brahimxallal) · [brahimxallal@gmail.com](mailto:brahimxallal@gmail.com)

<!-- TODO(Brahim): add your LinkedIn here. -->

[tests-shield]: https://github.com/brahimxallal/TaffTracker/actions/workflows/tests.yml/badge.svg?branch=main
[tests-url]: https://github.com/brahimxallal/TaffTracker/actions/workflows/tests.yml
[firmware-shield]: https://github.com/brahimxallal/TaffTracker/actions/workflows/firmware.yml/badge.svg?branch=main
[firmware-url]: https://github.com/brahimxallal/TaffTracker/actions/workflows/firmware.yml
[python-shield]: https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white
[python-url]: https://www.python.org/
[espidf-shield]: https://img.shields.io/badge/ESP--IDF-5.5.3-E7352C?logo=espressif&logoColor=white
[espidf-url]: https://github.com/espressif/esp-idf
[tensorrt-shield]: https://img.shields.io/badge/TensorRT-10-76B900?logo=nvidia&logoColor=white
[tensorrt-url]: https://developer.nvidia.com/tensorrt
[license-shield]: https://img.shields.io/badge/license-MIT-blue
[license-url]: LICENSE
