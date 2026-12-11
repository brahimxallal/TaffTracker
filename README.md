<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Tests][tests-shield]][tests-url]
[![Lint][lint-shield]][lint-url]
[![Firmware][firmware-shield]][firmware-url]
[![MIT License][license-shield]][license-url]

<!-- PROJECT HEADER -->
<br />
<div align="center">
  <h3 align="center">TaffTracker</h3>

  <p align="center">
    A vision-guided pan/tilt gimbal: YOLO pose estimation on a PC, real-time control on an ESP32-S3.
    <br />
    <a href="docs/ARCHITECTURE.md"><strong>Explore the architecture »</strong></a>
    <br />
    <br />
    <a href="#getting-started">Try the desktop demo</a>
    &middot;
    <a href="https://github.com/brahimxallal/TaffTracker/issues/new?labels=bug">Report Bug</a>
    &middot;
    <a href="https://github.com/brahimxallal/TaffTracker/issues/new?labels=enhancement">Request Feature</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#how-it-works">How It Works</a></li>
        <li><a href="#hardware">Hardware</a></li>
        <li><a href="#firmware">Firmware</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

<!-- Demo: put a 5-10 second GIF of the gimbal following a person here,
     for example docs/media/demo.gif, and link the full demo video below it. -->

TaffTracker points a pan/tilt gimbal at a moving person in real time. A PC
runs YOLO pose estimation with TensorRT and sends angular setpoints over USB
serial or Wi-Fi UDP. ESP32-S3 firmware, written in C on ESP-IDF and FreeRTOS,
turns them into smooth servo motion in a 200 Hz control loop and keeps the
gimbal safe when commands stop arriving.

**Performance:** about 59 fps on a 1080p60 camera, with under 10 ms of
PC-side latency from frame to command.

The project is actively developed. A hardware rebuild with upgraded
components and a new demo video are planned; see the [roadmap](#roadmap).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### How It Works

```mermaid
flowchart LR
    Camera[Camera or phone] --> Capture[CaptureProcess]
    Capture -- shared-memory ring --> Inference[InferenceProcess: YOLO pose + TensorRT, tracking, Kalman]
    Inference -- result queue --> Output[OutputProcess: packet encoding]
    Output -- USB serial or Wi-Fi UDP --> ESP[ESP32-S3: 200 Hz control loop]
    ESP --> Servos[Pan and tilt servos]
```

Capture publishes frames to a shared-memory ring. Inference leases each
frame, runs pose estimation and tracking, and converts image coordinates to
pan/tilt angles with a pinhole camera model. Output handles command shaping,
packet encoding and transport. The desktop GUI and the CLI share the same
lifecycle management. See [Architecture](docs/ARCHITECTURE.md) for details.

Human tracking uses 17-keypoint YOLO pose weights. Dog tracking uses custom
24-keypoint weights.

### Hardware

| Part | Notes |
| --- | --- |
| ESP32-S3 board | Tested on ESP32-S3-DevKitC-1 N16R8 |
| 2 x MG996R servos | Pan and tilt, powered by an external 5-6 V supply |
| Camera | USB camera, or an Android phone through scrcpy |
| PC with an NVIDIA GPU | Runs capture, TensorRT inference and output |
| Optional outputs | Laser diode for boresight calibration, status lamp, relay |

```mermaid
flowchart LR
    PC[PC] -- USB serial or Wi-Fi UDP --> ESP[ESP32-S3]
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

### Firmware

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

The firmware sources are in `firmware/esp32s3_gimbal/src`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

* [![C][C-shield]][C-url] on [![ESP-IDF][ESP-IDF-shield]][ESP-IDF-url] and FreeRTOS
* [![Python][Python-shield]][Python-url]
* [![TensorRT][TensorRT-shield]][TensorRT-url]
* [![Ultralytics YOLO][Ultralytics-shield]][Ultralytics-url]
* [![OpenCV][OpenCV-shield]][OpenCV-url]
* [![Qt for Python][Qt-shield]][Qt-url]
* [![Kotlin][Kotlin-shield]][Kotlin-url] for the Android camera app

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

The desktop demo runs the same capture, inference and output process graph
with synthetic input, and it disables physical outputs. It needs no GPU,
camera or ESP32.

### Prerequisites

* Python 3.12 and a desktop session
* GCC or Clang, for the compiled firmware host tests
* For live tracking: an NVIDIA GPU, a compatible TensorRT runtime and a
  locally exported engine for the chosen model. Bring your own weights and
  video clips.
* For the firmware: [PlatformIO Core](https://docs.platformio.org/en/latest/core/installation/index.html)

### Installation

1. Clone the repo and create a fresh environment in the checkout. Keep any
   existing GPU environment.
   ```powershell
   git clone https://github.com/brahimxallal/TaffTracker.git
   cd TaffTracker
   py -3.12 -m venv .venv-software
   ```
2. Install the locked Windows AMD64 and Linux x86_64 dependencies.
   ```powershell
   .\.venv-software\Scripts\python.exe -m pip install -r requirements-dev.txt
   .\.venv-software\Scripts\python.exe -m pip install --no-deps -e .
   ```
3. Start the desktop demo.
   ```powershell
   .\.venv-software\Scripts\python.exe -m src.gui.app --demo
   ```

On Linux, use `python3.12 -m venv .venv-software` and
`.venv-software/bin/python` for the remaining commands. The
[installation guide](docs/INSTALL.md#2-clone-and-set-up-python) also covers
`uv sync --locked`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE EXAMPLES -->
## Usage

| Goal | Start here |
| --- | --- |
| Inspect a Windows setup | `launch.bat check` or `launch.bat --help` |
| Run TensorRT on a local clip | [GPU setup and engine export](docs/INSTALL.md#4-export-tensorrt-engines-on-the-playback-host), then [video playback](docs/INSTALL.md#7-local-video-playback) |
| Track from a camera | [Live camera and desktop controls](docs/INSTALL.md#live-camera-and-desktop-controls) |
| Use an Android phone as a camera | [Android camera via scrcpy](docs/INSTALL.md#android-camera-via-scrcpy) |
| Build or flash the ESP32-S3 | [Firmware setup](docs/INSTALL.md#6-firmware-build-and-flash) |
| Measure or tune the tracker | [Tuning and validation](docs/TUNING.md) |

The benchmark reports host processing and playback timing for the tested
source, engine and host. To measure the whole chain from camera to servo,
use the [phone latency test](docs/TUNING.md#measure-end-to-end-latency-with-a-phone).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ROADMAP -->
## Roadmap

- [x] Three-process capture, inference and output pipeline with TensorRT
- [x] ESP32-S3 firmware with a 200 Hz control loop and fail-safe states
- [x] USB serial and Wi-Fi UDP transport with CRC-checked packets
- [x] Android phone as a camera
- [ ] Hardware rebuild with upgraded components
- [ ] New demo video
- [ ] Publish updated latency figures for the new rig
- [ ] Occlusion-aware tracking that keeps estimating the target during short visual loss

See the [open issues](https://github.com/brahimxallal/TaffTracker/issues) for proposed features and known issues.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->
## Contributing

Run the shared software checks from the checkout with the development
environment's Python. The suite uses hardware doubles.

```powershell
.\.venv-software\Scripts\python.exe scripts/check.py
```

On Linux, use `.venv-software/bin/python scripts/check.py`.
[Contributing](CONTRIBUTING.md) covers the test scopes, package checks,
commit convention and changes to runtime boundaries. Use the
[security policy](SECURITY.md) to report a vulnerability privately.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->
## License

TaffTracker's code is distributed under the MIT License. See [`LICENSE`](LICENSE)
for more information. Dependencies and model assets keep their own terms,
including the [Ultralytics licensing terms](https://www.ultralytics.com/license).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->
## Contact

Brahim Allal - [@brahimxallal](https://github.com/brahimxallal)

Project Link: [https://github.com/brahimxallal/TaffTracker](https://github.com/brahimxallal/TaffTracker)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
* [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt)
* [Espressif ESP-IDF](https://github.com/espressif/esp-idf) and [ESP-DSP](https://github.com/espressif/esp-dsp)
* [scrcpy](https://github.com/Genymobile/scrcpy)
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[tests-shield]: https://github.com/brahimxallal/TaffTracker/actions/workflows/tests.yml/badge.svg
[tests-url]: https://github.com/brahimxallal/TaffTracker/actions/workflows/tests.yml
[lint-shield]: https://github.com/brahimxallal/TaffTracker/actions/workflows/lint.yml/badge.svg
[lint-url]: https://github.com/brahimxallal/TaffTracker/actions/workflows/lint.yml
[firmware-shield]: https://github.com/brahimxallal/TaffTracker/actions/workflows/firmware.yml/badge.svg
[firmware-url]: https://github.com/brahimxallal/TaffTracker/actions/workflows/firmware.yml
[license-shield]: https://img.shields.io/badge/License-MIT-blue.svg
[license-url]: LICENSE
[C-shield]: https://img.shields.io/badge/C-A8B9CC?style=for-the-badge&logo=c&logoColor=black
[C-url]: https://en.cppreference.com/w/c
[ESP-IDF-shield]: https://img.shields.io/badge/ESP--IDF-E7352C?style=for-the-badge&logo=espressif&logoColor=white
[ESP-IDF-url]: https://github.com/espressif/esp-idf
[Python-shield]: https://img.shields.io/badge/Python_3.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[TensorRT-shield]: https://img.shields.io/badge/TensorRT-76B900?style=for-the-badge&logo=nvidia&logoColor=white
[TensorRT-url]: https://developer.nvidia.com/tensorrt
[Ultralytics-shield]: https://img.shields.io/badge/Ultralytics_YOLO-111F68?style=for-the-badge&logo=ultralytics&logoColor=white
[Ultralytics-url]: https://github.com/ultralytics/ultralytics
[OpenCV-shield]: https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white
[OpenCV-url]: https://opencv.org/
[Qt-shield]: https://img.shields.io/badge/PySide6-41CD52?style=for-the-badge&logo=qt&logoColor=white
[Qt-url]: https://doc.qt.io/qtforpython-6/
[Kotlin-shield]: https://img.shields.io/badge/Kotlin-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white
[Kotlin-url]: https://kotlinlang.org/
