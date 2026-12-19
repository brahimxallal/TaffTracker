<a id="readme-top"></a>

<div align="center">

<picture>
  <source media="(max-width: 700px)" srcset="docs/media/tafftracker-header-mobile.svg">
  <img src="docs/media/tafftracker-header.svg" alt="TaffTracker tracking view: a pose skeleton walks behind a pillar and the reticle keeps following it, green while the model sees it and yellow while the Kalman filter predicts it." width="100%">
</picture>

<br>
<br>

[![59 FPS at 1080p60][fps-shield]](#about-the-project)
[![10 ms PC-side latency][latency-shield]](#about-the-project)
[![Python][python-shield]][python-url]
[![ESP-IDF][espidf-shield]][espidf-url]
[![TensorRT][tensorrt-shield]][tensorrt-url]
[![License: MIT][license-shield]][license-url]

A camera finds a person or a dog, and a two-servo gimbal keeps pointing at them.<br>
YOLO pose on the PC, a 200 Hz control loop on an ESP32-S3.

[**Read the architecture**](docs/ARCHITECTURE.md) &middot;
[**Set it up with one command**](#try-it-without-hardware) &middot;
[**Full install guide**](docs/INSTALL.md)

</div>

<details>
  <summary>Table of contents</summary>
  <ol>
    <li><a href="#about-the-project">About the project</a>
      <ul>
        <li><a href="#how-it-works">How it works</a></li>
        <li><a href="#built-with">Built with</a></li>
      </ul>
    </li>
    <li><a href="#getting-started">Getting started</a>
      <ul>
        <li><a href="#hardware">Hardware</a></li>
        <li><a href="#try-it-without-hardware">Try it without hardware</a></li>
        <li><a href="#run-it-on-the-rig">Run it on the rig</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#testing">Testing</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

## About the project

<!-- TODO(Brahim): put a short GIF of the real gimbal following someone here,
     for example docs/media/rig.gif, and uncomment the line below.
     Keep it under 10 MB so GitHub shows it inline. -->
<!-- ![TaffTracker following a person](docs/media/rig.gif) -->

I built TaffTracker end to end: the vision pipeline on the PC, the firmware on the ESP32-S3, the binary protocol between them, and the rig itself.

A camera (a USB webcam or an Android phone) streams to the PC. A YOLO26 pose model running on TensorRT finds the target, a tracker keeps the same person locked across frames, and the PC turns the target's position in the image into pan and tilt angles. Those angles go to the ESP32-S3 over USB serial or Wi-Fi UDP, and the firmware drives two MG996R servos in a 200 Hz loop.

On my rig it runs at about 59 FPS on a 1080p60 source, with about 10 ms of processing latency on the PC side. It tracks people with the standard 17-keypoint pose model and dogs with a custom 24-keypoint model.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### How it works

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
- **Inference** runs the pose model, matches detections to tracks with BoT-SORT, smooths the target with a Kalman filter and a 1 Euro filter, and converts pixels to angles with a pinhole camera model (`atan2`, not a homography).
- **Output** packs the angles into a small binary packet with a CRC16 checksum and sends it. The control path has no ACKs or retries, so a newer packet always replaces an older one.

The firmware applies its own smoothing and speed and acceleration limits. When packets stop arriving, it steps down in stages:

| Time since the last valid packet | What the gimbal does |
| --- | --- |
| Over 100 ms | Coasts on its last motion, laser off |
| Over 500 ms | Holds its position |
| Over 2 s | Returns home at 10°/s |

Only a fresh, valid packet moves it back to tracking. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers the rest, including what happens when the camera, GPU or serial link fails.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built with

- Python 3.12 host: OpenCV, TensorRT (FP16 by default, INT8 optional), PySide6 desktop app
- Ultralytics YOLO26 pose models, exported to TensorRT engines
- C firmware on ESP-IDF 5.5.3, built with PlatformIO
- Kotlin Android app (TaffCam) for using a phone as the camera
- GitHub Actions for tests, lint, firmware and Android builds

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting started

### Hardware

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

### Try it without hardware

One command sets up the whole project. It finds 64-bit Python 3.12 and offers to install it if it is missing, looks for an NVIDIA GPU, installs the packages that fit the machine, and ends with a readiness check. Run it again any time: it skips what is already done.

On Windows, in PowerShell (or double-click `setup.bat`):

```powershell
git clone https://github.com/brahimxallal/TaffTracker.git
cd TaffTracker
.\setup.bat
```

On Linux:

```bash
git clone https://github.com/brahimxallal/TaffTracker.git
cd TaffTracker
./setup.sh
```

| Option | What it does |
| --- | --- |
| `--dry-run` | Shows the plan and changes nothing |
| `--cpu` | Skips the GPU packages and sets up the demo and tests only |
| `--yes` | Answers yes to every question |

Without a suitable GPU, setup builds `.venv-software` for the demo and the tests. Then start the demo and press **Start** in the window:

```powershell
.\launch.bat demo
```

On Linux the command is `.venv-software/bin/python -m src.gui.app --demo`. If Qt reports that it can't load the `xcb` plugin, install it with `sudo apt install libxcb-cursor0`.

The demo runs the same capture, inference and output processes on a synthetic target, with every physical output switched off. This is the demo running on a CPU-only Linux machine:

<div align="center">
  <img src="docs/media/tafftracker-demo.gif" alt="The TaffTracker desktop app running the no-hardware demo at about 59 FPS, with the reticle locked on a synthetic target." width="90%">
</div>

<details>
  <summary>Prefer to set it up by hand?</summary>

```powershell
py -3.12 -m venv .venv-software
.\.venv-software\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv-software\Scripts\python.exe -m pip install --no-deps -e .
.\.venv-software\Scripts\python.exe -m src.gui.app --demo
```

On Linux, create the environment with `python3.12 -m venv .venv-software` and use `.venv-software/bin/python`. With uv, run `uv sync --locked --extra dev --extra gui` (plain `uv sync --locked` leaves out PySide6, which the app needs). The [install guide](docs/INSTALL.md#2-clone-and-set-up-python) has the details.

</details>

### Run it on the rig

1. Run the same setup on the PC with the GPU. When it finds an NVIDIA GPU with compute 7.5 or newer and driver 580 or newer, it installs the GPU packages into `.venv`, downloads the public YOLO26n pose weights, and exports a TensorRT engine for that GPU. For dog tracking, put your dog weights at `models/Enhanceddog/best.pt` before you run it.
2. Install [PlatformIO Core](docs/INSTALL.md#6-firmware-build-and-flash). Wi-Fi is optional: copy `firmware/esp32s3_gimbal/wifi_secrets.env.example` to `wifi_secrets.env` if you want UDP.
3. Build and flash the firmware. On Windows, check the port with the dry run first:
   ```powershell
   .\launch.bat firmware upload --dry-run
   .\launch.bat firmware upload
   ```
   On Linux:
   ```bash
   pio run -d firmware/esp32s3_gimbal -t upload --upload-port /dev/ttyACM0
   ```
4. Check the setup, then start tracking:
   ```powershell
   .\launch.bat check
   .\launch.bat
   ```

The phone camera, calibration and firmware details are in [docs/INSTALL.md](docs/INSTALL.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Usage

| To do this | Go to |
| --- | --- |
| Check a Windows setup without moving anything | `.\launch.bat check` |
| Run tracking on a recorded clip | [Local video playback](docs/INSTALL.md#7-local-video-playback) |
| Track live from a camera | [Live camera and desktop controls](docs/INSTALL.md#live-camera-and-desktop-controls) |
| Use an Android phone as the camera | [Android camera via scrcpy](docs/INSTALL.md#android-camera-via-scrcpy) |
| Calibrate the camera FOV and the laser | [Camera calibration](docs/INSTALL.md#5-camera-calibration) |
| Measure latency or tune the filters | [docs/TUNING.md](docs/TUNING.md) |

To run a recorded clip without the gimbal attached:

```powershell
python -m src.main --mode video --source videos/your_clip.mp4 --config config.yaml --no-comm
```

Settings live in `config.yaml`, and command-line arguments override them.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Testing

The suite has more than 1,500 tests and runs without a GPU, a camera or an ESP32. Test doubles stand in for the hardware, and the firmware's protocol and safety code is compiled and tested on the host.

```powershell
.\.venv-software\Scripts\python.exe scripts/check.py
```

CI runs the same checks on Ubuntu and Windows, along with the firmware and Android builds. See [CONTRIBUTING.md](CONTRIBUTING.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Roadmap

- [x] Three-process pipeline with shared-memory frames
- [x] YOLO26 pose on TensorRT for people (17 keypoints) and dogs (24 keypoints)
- [x] ESP32-S3 firmware with a 200 Hz loop and a staged fail-safe
- [x] USB serial and Wi-Fi UDP links with CRC16 packets
- [x] Android phone as the camera
- [ ] Publish newer latency figures (the current build is faster than the old demo video)
- [ ] Rebuild the rig with better components
- [ ] Move the latency-critical host code to Rust (in progress on a separate branch)

<!-- TODO(Brahim): add what your newest code on the PC does that is not pushed yet. -->

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## License

The code is under the [MIT License](LICENSE). Dependencies and model weights keep their own licenses, including the [Ultralytics license](https://www.ultralytics.com/license).

To report a security problem privately, see [SECURITY.md](SECURITY.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Contact

Brahim Allal, [@brahimxallal](https://github.com/brahimxallal), [brahimxallal@gmail.com](mailto:brahimxallal@gmail.com)

<!-- TODO(Brahim): add your LinkedIn here. -->

Project link: [github.com/brahimxallal/TaffTracker](https://github.com/brahimxallal/TaffTracker)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLO pose models and export tools
- [BoT-SORT](https://github.com/NirAharon/BoT-SORT) and [ByteTrack](https://github.com/ifzhang/ByteTrack) for the tracking methods
- The [1 Euro filter](https://gery.casiez.net/1euro/) by Casiez, Roussel and Vogel
- [scrcpy](https://github.com/Genymobile/scrcpy) for the phone camera stream
- [Best-README-Template](https://github.com/othneildrew/Best-README-Template) for the layout of this page

<p align="right">(<a href="#readme-top">back to top</a>)</p>

[fps-shield]: https://img.shields.io/badge/59_FPS-1080p60-32ff32?style=for-the-badge&labelColor=10141a
[latency-shield]: https://img.shields.io/badge/10_ms-PC_side-ffff00?style=for-the-badge&labelColor=10141a
[python-shield]: https://img.shields.io/badge/Python-3.12-1f6feb?style=for-the-badge&logo=python&logoColor=white&labelColor=10141a
[python-url]: https://www.python.org/
[espidf-shield]: https://img.shields.io/badge/ESP--IDF-5.5.3-1f6feb?style=for-the-badge&logo=espressif&logoColor=white&labelColor=10141a
[espidf-url]: https://github.com/espressif/esp-idf
[tensorrt-shield]: https://img.shields.io/badge/TensorRT-10-1f6feb?style=for-the-badge&logo=nvidia&logoColor=white&labelColor=10141a
[tensorrt-url]: https://developer.nvidia.com/tensorrt
[license-shield]: https://img.shields.io/badge/License-MIT-1f6feb?style=for-the-badge&labelColor=10141a
[license-url]: LICENSE
