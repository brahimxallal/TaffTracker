<div align="center">

<picture>
  <source media="(prefers-color-scheme: light)" srcset="docs/media/tafftracker-banner-light.png">
  <img src="docs/media/tafftracker-banner-dark.png" alt="TaffTracker: a pose skeleton held in a green lock box, its earlier positions fading behind it" width="100%">
</picture>

<br>

[![firmware][firmware-shield]][firmware-url]
[![Rust][rust-shield]][rust-url]
[![ESP-IDF][espidf-shield]][espidf-url]
[![License: MIT][license-shield]][license-url]

[How it works](#how-it-works) &nbsp;&middot;&nbsp;
[Build and run](#build-and-run) &nbsp;&middot;&nbsp;
[Design notes](rust/DESIGN-RUST.md)

</div>

TaffTracker points a two-servo gimbal at a person and keeps it there. A camera streams to a PC, a YOLO26 pose model finds the target, and an ESP32-S3 drives the servos in a 200 Hz loop. The PC side is written in Rust.

I've been building robots since 2018. I made this one end to end: the vision pipeline, the firmware, the binary protocol between them and the rig itself.

## How it works

```mermaid
flowchart LR
    Cam[Webcam or phone] --> Cap[Capture thread]
    Cap -- latest frame only --> Det["YOLO26 pose<br/>ONNX Runtime with TensorRT"]
    Det --> Trk["taff-core<br/>association, IMM prediction,<br/>gimbal state estimate"]
    Trk -- "21-byte packets over USB or Wi-Fi UDP" --> FW["ESP32-S3 firmware<br/>200 Hz control loop"]
    FW --> Servos[Pan and tilt servos]
```

The capture thread overwrites a single slot, so the tracker works on the newest frame and never builds a queue. Packets carry a checksum and have no ACKs or retries. A newer packet replaces an older one.

The firmware applies its own smoothing and speed limits. When packets stop arriving, it steps down in stages:

| Time since the last valid packet | What the gimbal does |
| --- | --- |
| Over 100 ms | Coasts on its last motion, laser off |
| Over 500 ms | Holds its position |
| Over 2 s | Returns home at 10°/s |

| Folder | What is in it |
| --- | --- |
| `rust/taff-core` | Protocol, camera geometry, association, prediction and the closed-loop simulator |
| `rust/taff-tracker` | The program you run: capture, inference, output |
| `firmware/esp32s3_gimbal` | ESP-IDF firmware for the gimbal |
| `android/taffcam` | Android camera sender |

## Hardware

| Part | Notes |
| --- | --- |
| ESP32-S3 | Tested on ESP32-S3-N16R8 perfboard (isolated `+5.00V` MP1584EN logic rail + Star GND) |
| 2 × MG996R servos | Pan and tilt, on dedicated `+6.00V` XL4015 5A rail + `1000 µF` local bulk cap |
| Camera | A webcam, DroidCam, or a phone over WebRTC (TaffCam on Android, Safari on iPhone) |
| NVIDIA GPU | Tested on a GTX 1650 SUPER |
| Laser diode (optional) | Off unless you pass `--laser lock` or `--laser always` |

| ESP32-S3 pin | Connected to |
| --- | --- |
| GPIO 4 | 3V Relay IN (Active-HIGH, jumper `H`, `10 kΩ` pull-down, drives DC motor w/ flyback diode) |
| GPIO 5 | Pan servo signal (MG996R, hardware MCPWM `1 µs` @ `50 Hz`, `320 Ω` series + `10 kΩ` pull-down) |
| GPIO 6 | Tilt servo signal (MG996R, hardware MCPWM `1 µs` @ `50 Hz`, `320 Ω–1 kΩ` series + pull-down) |
| GPIO 14 | 3V Laser module (`+`, Active-HIGH, Star GND) |

> [!WARNING]
> If you fit the laser, keep it away from people's eyes. The firmware turns it off when the link drops, but that does not make it safe to aim at anyone.

## Build and run

You need Rust 1.82 or newer. The tests and the synthetic latency test run without a camera or a GPU:

```powershell
git clone https://github.com/brahimxallal/TaffTracker.git
cd TaffTracker\rust
cargo test
cargo run --release -p taff-tracker -- latency-test --config ..\config.yaml
```

For live tracking, build with the GPU and webcam features:

```powershell
cargo build --release -p taff-tracker --features onnx,webcam
```

The model is not in the repository. [Design notes, section 3](rust/DESIGN-RUST.md#3-windows-steps-gtx-1650-super) shows how to export it to ONNX and where the ONNX Runtime and TensorRT DLLs come from. `rust-test.bat` in the repository root starts the common modes once those files are in place:

| Command | What it does | Moves the gimbal |
| --- | --- | --- |
| `rust-test.bat offline` | Synthetic source | No |
| `rust-test.bat camera` | Webcam latency test | No |
| `rust-test.bat wireless` | Webcam tracking over Wi-Fi | Yes |
| `rust-test.bat phone-rtc` | Android phone over WebRTC | No |
| `rust-test.bat iphone` | iPhone Safari over WebRTC | No |

`phone-rtc-wireless` and `iphone-wireless` are the two phone modes that drive the gimbal. The phone modes also need GStreamer; see the [testing guide](docs/PHONE-RTC-TESTING.md).

## Firmware

Copy `firmware/esp32s3_gimbal/wifi_secrets.env.example` to `wifi_secrets.env` and fill it in, then build and flash with PlatformIO 6.2.0:

```powershell
pio run -d firmware/esp32s3_gimbal -t upload
```

`python scripts/build_firmware.py` compiles the firmware without reading your Wi-Fi settings and without flashing.

## History

The first version of the PC side was written in Python. It is still in the Git history, up to commit `db3e865`.

## License

MIT, see [LICENSE](LICENSE). Dependencies and model weights keep their own licenses, including the [Ultralytics license](https://www.ultralytics.com/license). To report a security problem privately, email [brahimxallal@gmail.com](mailto:brahimxallal@gmail.com).

## Contact

Brahim Allal · [@brahimxallal](https://github.com/brahimxallal) · [brahimxallal@gmail.com](mailto:brahimxallal@gmail.com)

[firmware-shield]: https://github.com/brahimxallal/TaffTracker/actions/workflows/firmware.yml/badge.svg?branch=main
[firmware-url]: https://github.com/brahimxallal/TaffTracker/actions/workflows/firmware.yml
[rust-shield]: https://img.shields.io/badge/rust-1.82%2B-000000?logo=rust&logoColor=white
[rust-url]: https://www.rust-lang.org/
[espidf-shield]: https://img.shields.io/badge/ESP--IDF-5.5.3-E7352C?logo=espressif&logoColor=white
[espidf-url]: https://github.com/espressif/esp-idf
[license-shield]: https://img.shields.io/badge/license-MIT-blue
[license-url]: LICENSE
