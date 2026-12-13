# Testing the Rust tracker and the `phone-rtc` source

Instructions for an AI agent. Everything here runs on the PC alone with output disabled.
Design reference: [ANDROID-CAMERA-DESIGN.md](ANDROID-CAMERA-DESIGN.md).

## Rules

- Run every tracker command with `--output none`. Never run `rust-test.bat wireless`: it sends gimbal commands.
- No serial port, ESP32, firmware upload, phone, adb or pairing unless the user asks for that exact step.
- Never print or log IP addresses, SDP, ICE candidate lines or certificate fingerprints. Redact them from any output you quote.
- Do not edit `config.yaml`, change firewall rules, install software or commit.
- Use the default Rust toolchain (`stable-x86_64-pc-windows-gnu`). The MSVC toolchain cannot link on this PC: there is no Windows SDK.
- Bound every live run with `timeout`.

## What exists

| Piece | State |
|---|---|
| `--source synthetic`, `webcam`, `phone-yuv` | Working (`capture.rs` has uncommitted webcam/reconnect/stop fixes) |
| `--source phone-rtc --phone-rtc-selftest` | Working: same-host test pattern over WebRTC, feature `phone-rtc-gst` |
| `--source phone-rtc` with a real phone | Not built: no signalling, pairing, clock mapping or Android sender |
| Selector, geometry, protocol, session logic | Built and unit-tested, feature `phone-rtc`; not yet called by the receiver except the policy checks |

## Setup

Shell: Git Bash. Working directory: `rust/` in the repository.

GStreamer 1.28.9 (MSVC x64, with development files) is installed per-user and is **not** on PATH.
Only the `phone-rtc-gst` commands need this block:

```bash
GST="$(cygpath -m "$LOCALAPPDATA")/Programs/gstreamer/1.0/msvc_x86_64"
export GSTREAMER_1_0_ROOT_MSVC_X86_64="$(cygpath -w "$GST")"
export PATH="$(cygpath -u "$GST")/bin:$PATH"
export PKG_CONFIG="$GST/bin/pkg-config.exe"
export PKG_CONFIG_PATH="$GST/lib/pkgconfig"
```

Check: `gst-inspect-1.0 --version` prints `1.28.9`.

## 1. Offline checks (no GStreamer, no hardware)

```bash
cargo test --offline --locked --workspace
cargo test --offline --locked -p taff-tracker --features phone-rtc
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo clippy --offline --locked -p taff-tracker --features phone-rtc --all-targets -- -D warnings
cargo fmt --all -- --check
```

Pass: test counts `48`, `4`, `26` for the workspace and `102` for `phone-rtc`; clippy prints `Finished`; `cargo fmt` exits 0.

## 2. GStreamer build checks (run the setup block first)

```bash
cargo test --offline --locked -p taff-tracker --features phone-rtc-gst
cargo clippy --offline --locked -p taff-tracker --features phone-rtc-gst --all-targets -- -D warnings
```

Pass: `102 passed`; clippy prints `Finished`.

## 3. Live same-host self-test (run the setup block first)

The source needs the PC's LAN interface as `address/prefix`. Read it with `ipconfig`, keep it in a shell variable, and do not echo it.

Run section 2 first (or `cargo build --offline --locked --features phone-rtc-gst -p taff-tracker`) so compilation does not consume the 60 s run timeout.

```bash
LAN="<this PC's LAN IPv4>/<prefix length>"
timeout 60 cargo run -q --offline --locked --features phone-rtc-gst -p taff-tracker -- \
  latency-test --source phone-rtc --phone-rtc-selftest --phone-rtc-lan "$LAN" \
  --detector mock --frames 300 --warmup 30 --output none --config does-not-exist.yaml
```

`does-not-exist.yaml` is deliberate: a missing file uses built-in defaults, so the real `config.yaml` is not read.

Pass, all of:

- exit code 0
- `output:   none (packets built, not sent)`
- `phone-rtc: selected pair Host/Host Udp passed the LAN policy`
- `requested negotiated mode | delivered 1280x720 Nv12 at` followed by about 60 frames/s
- `exposure times: unknown (no phone clock mapping yet)`
- `expired 0` and `send errors 0`

Expected and not a failure:

- `tracked 0`: the mock detector only sees the synthetic source.
- A few refused candidates (other interfaces, IPv6) and a few `replaced` frames.
- A BT.709 versus BT.601 colour warning.
- A delivered rate slightly above 60: start-up frames arrive in a burst.

Refusal check, must exit 1 with `--source phone-rtc only runs with --output none`:

```bash
timeout 30 cargo run -q --offline --locked --features phone-rtc-gst -p taff-tracker -- \
  run --source phone-rtc --phone-rtc-selftest --phone-rtc-lan "$LAN" --output udp --config does-not-exist.yaml
```

## 4. Standalone dependency spike (run the setup block first)

```bash
cargo build --release --manifest-path spikes/phone_rtc_loopback/Cargo.toml
timeout 30 spikes/phone_rtc_loopback/target/release/phone-rtc-loopback.exe
```

Pass: six `PASS` lines and `RESULT PASS`: 300 frames, DTLS connected on both ends, host/host UDP pair,
latency 10 on `webrtcbin`, `rtpbin` and `rtpjitterbuffer`, timestamp map `matched=300/300` with `ambiguous=0`, decoder reported.

## 5. Camera baseline (only when the user asks; needs DroidCam or a webcam)

Run from the repository root. These need the release build with `--features onnx,webcam`, the ONNX Runtime DLLs in `rust\target\ort-cu13`, and `models\yolo26n-person-17pose.onnx`.

| Command | What it does |
|---|---|
| `rust-test.bat offline` | Synthetic source, no camera |
| `rust-test.bat camera` | Webcam at the size in `config.yaml` (640x480) |
| `rust-test.bat camera720` | Requests 1280x720 and stops if the camera delivers another size |

All three use `--output none`. Read the report line `requested ... | delivered ...`: the request is not a measurement.
For a webcam the delivered rate counts frames; a virtual camera can repeat an exposure unnoticed.

## What these tests do not show

- Anything about a real phone, Wi-Fi, packet loss or reordering.
- Capture-to-result latency: `phone-rtc` timing is host-only until clock mapping exists.
- Release-build speed: section 3 uses a debug build, so its preprocess time is not representative.
- The I420 path, the stall timeouts and receiver shutdown: the self-test only produces NV12 and the process exits first.
- Rust 1.82: dependencies declare compatibility, but nothing was compiled with a 1.82 compiler.

## Known open items

- `preprocess.rs` supports BT.601 and BT.709 (limited and full range) via `Frame::{matrix, range}`.
- `check_sdp` enforces `UDP/TLS/RTP/SAVPF`, `90000` Hz, and supported H.264 `profile-level-id` profiles.
- `TaffCamController.kt` feeds `codec.createInputSurface()` directly to Camera2 without `KEY_ROTATION`, so it delivers sensor-oriented pixels (`StreamOrientation::Sensor`); `geometry.rs` supports both `Upright` (default for wire compat) and `Sensor`.
- `.github/workflows/rust.yml` uses `--all-features`, which now needs GStreamer on the runner. CI was left unchanged.
