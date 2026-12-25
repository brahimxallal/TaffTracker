# Testing the Rust tracker and the `phone-rtc` source

Instructions for an AI agent. Sections 1 to 6 run on the PC alone, section 7 needs a phone. Output stays disabled everywhere.
Design reference: [ANDROID-CAMERA-DESIGN.md](ANDROID-CAMERA-DESIGN.md).

## Rules

- Run every tracker command with `--output none`. Never run `rust-test.bat wireless`: it sends gimbal commands.
- No serial port, ESP32, firmware upload, phone, adb or pairing unless the user asks for that exact step.
- Never print or log IP addresses, SDP, ICE candidate lines or certificate fingerprints. Redact them from any output you quote.
- The files next to the pairing store (`*.identity.json`, `*.modes.json`), the store itself and the pairing payload are private. Never open, print, copy or commit them.
- Do not edit `config.yaml`, change firewall rules, install software or commit.
- Use the default Rust toolchain (`stable-x86_64-pc-windows-gnu`). The MSVC toolchain cannot link on this PC: there is no Windows SDK.
- Bound every live run with `timeout`.

## What exists

| Piece | State |
|---|---|
| `--source synthetic`, `webcam`, `phone-yuv` | Working (`capture.rs` has uncommitted webcam/reconnect/stop fixes) |
| `--source phone-rtc --phone-rtc-selftest` | Working: same-host test pattern over WebRTC, feature `phone-rtc-gst` |
| `--source phone-rtc` with a real phone | Built on both sides, features `phone-rtc-gst,phone-rtc-ws`. The last run with a real phone was before the changes of 2026-12-22: repeat section 7 |
| Pairing, mode probing and its cache, camera geometry, clock mapping, reconnection | In use by the receiver; tested on loopback with a scripted phone |
| Android sender | `android/taffcam`, 64-bit and 32-bit ARM in one APK, section 6 |

## Setup

Shell: Git Bash. Working directory: `rust/` in the repository.

GStreamer 1.28.9 (MSVC x64, with development files) is installed per-user and is **not** on PATH.
Only the `phone-rtc-gst` commands need this block, to build and to run:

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

Pass: test counts `48`, `4` and `47` for the workspace and `195` for `phone-rtc`; clippy prints `Finished`; `cargo fmt` exits 0.

## 2. GStreamer build checks (run the setup block first)

```bash
cargo test --offline --locked -p taff-tracker --features phone-rtc-gst,phone-rtc-ws -- --test-threads=1
cargo clippy --offline --locked -p taff-tracker --features phone-rtc-gst,phone-rtc-ws --all-targets -- -D warnings
```

Pass: `299 passed`; clippy prints `Finished`. Many of these tests run a real media connection over loopback.
On a saturated PC one can run into its time limit: repeat it alone before you trust the failure.

One more test is ignored by default because it opens UDP port 5353. It needs `LAN` from section 3:

```bash
TAFF_TEST_LAN="$LAN" cargo test --offline --locked -p taff-tracker --features phone-rtc-gst,phone-rtc-ws phone_rtc::announce -- --ignored --test-threads=1
```

Pass: `1 passed`. The test announces the service on that interface, finds it with a browser on the same PC, stops announcing
and sees the service withdrawn.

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
- `exposure times: unknown (no phone clock mapping yet)`: the test sender has no camera clock
- `phone latency split in ms:` with `first packet to decoded picture` of a few milliseconds
- `expired 0` and `send errors 0`

Expected and not a failure:

- `tracked 0`: the mock detector only sees the synthetic source.
- A few refused candidates (other interfaces, IPv6) and a few `replaced` frames.
- A BT.709 versus BT.601 colour warning.
- A delivered rate slightly above 60: start-up frames arrive in a burst.

Refusal check, must exit 1 with `--phone-rtc-selftest only runs with --output none`:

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

## 6. Android build and tests (offline)

Start Gradle directly, never through `gradlew.bat`: the wrapper downloads a Gradle distribution even with `--offline`.
From the repository root in Git Bash:

```bash
G=.codex_tools/android/gradle-8.10.2/bin/gradle.bat
P="$(cygpath -w "$PWD/android/taffcam")"
GST_ANDROID="$(cygpath -m "$PWD/.codex_tools/android/gstreamer-1.28.9")"
$G --offline -p "$P" :app:testDebugUnitTest :protocol-tests:test --rerun-tasks
$G --offline -p "$P" :app:assembleDebug -PgstAndroidRoot="$GST_ANDROID"
$G --offline -p "$P" :app:assembleRelease -PgstAndroidRoot="$GST_ANDROID" \
  -x lintVitalAnalyzeRelease -x lintVitalReportRelease -x lintVitalRelease
```

Pass: `129` tests in the XML reports of `:protocol-tests`, none failed; both APKs exist and hold
`lib/arm64-v8a` and `lib/armeabi-v7a`. Without `-PgstAndroidRoot` the native library is missing from the APK.
Lint is left out because it needs a download. The release APK is unsigned unless the owner's signing settings are present.

## 7. Session with a real phone (only when the user asks)

Ask before each part: it pairs a phone, uses the camera and sends video over the local network. Output stays `none`.
Build once with `cargo build --release --offline --locked --features phone-rtc-gst,phone-rtc-ws,onnx` from `rust/` (setup block first).
That build replaces `target/release/taff-tracker.exe`, the file `rust-test.bat` starts, with one that needs GStreamer on PATH.
Copy it to `target/release/taff-tracker-phone-rtc.exe`, then build again with `--features onnx,webcam`.
Windows asks for a firewall rule at the first start of a new exe: private networks only.

```bash
STORE="$LOCALAPPDATA/taff-tracker/phones.json"   # any private folder outside the repository
target/release/taff-tracker-phone-rtc.exe latency-test --source phone-rtc --phone-rtc-lan "$LAN" --phone-rtc-store "$STORE" \
  --phone-rtc-qr-out <private file> --detector mock --frames 1800 --warmup 60 --output none --config does-not-exist.yaml
```

Leave out `--phone-rtc-qr-out` once the phone is paired. The pairing survives restarts of both programs, because the PC keeps
its TLS identity next to the store; `--phone-rtc-reset-identity` replaces it, and every phone must then pair again.

For the real detector put the three folders from the top of `rust-test.bat` on PATH and replace `--detector mock` with
`--detector onnx --model ../models/yolo26n-person-17pose.onnx --ort-dylib target/ort-cu13/onnxruntime.dll --provider tensorrt`.

| Step | Pass |
|---|---|
| Pair: give the payload to TaffCam (`Pair QR`), answer `y` on the PC | `authenticated session established` |
| First session: up to three modes are tried, about 8 s each | one `probe WxH@FPS: ...` line per mode, then `camera mode ... (probed)` |
| Second session, also after a restart of the PC program | `camera mode ... (cached)`, no probe, no new approval |
| Capture times | `exposure times: mapped phone-rtc sensor timestamps`; TaffCam says `capture times: matched`. At most a few frames `have no known capture time` |
| Loss | in the closing `phone-rtc:` line `lost on the way: N` counts every lost packet, also those that were sent again in time; `idr requests: N` shows how often that was not enough |
| Latency | the three lines under `phone latency split in ms:`, with a clock sync uncertainty of a few milliseconds |
| Angles | `camera geometry from the phone's lens data: FOV ...`. `camera.fov is used: ...` names the reason when that is not possible |
| Wi-Fi off and on, phone locked and unlocked, TaffCam in the background and back, PC program restarted | pictures return by themselves within seconds, with one line about the reason |
| Give the PC another address, then restart the PC program with it | pictures return without a new QR payload |
| One mode only: `--phone-rtc-mode 1280x720@30`, then `@60` | `camera mode ... (fixed)`; the delivered rate is in the report. A mode the phone does not offer ends the run with the list of offered ones |

Then, each on its own request:

- The wait for lost packets on real Wi-Fi: the same run with a private config file that holds only `phone_rtc:` and, indented, `jitter_latency_ms: 10`, then 20 (the default) and 30. Compare the p95 of `end-to-end`, `lost on the way` and `idr requests`.
- 20 minutes with `--frames 36000 --csv <file>`: delivered rate, `replaced`, loss, `last uncertainty`, memory of the process and the temperature state of the phone at the start and at the end.
- LED or high-speed video against `end-to-end (exposure->sent, est.)`: the estimate has never been compared with a physical clock.
- A 32-bit phone (`armeabi-v7a`), and one whose camera clock is not `REALTIME`: its frames must be reported as unmapped, not with invented times.
- The same scene with DroidCam (section 5) for the comparison in the design document.

## What these tests do not show

- Anything about a real phone or real Wi-Fi. Loss, reordering and reconnection are simulated on loopback.
- Capture-to-result latency: only a phone has a camera clock.
- The DNS-SD announcement with a second machine or a phone. The browser in its test runs on the same PC.
- Release-build speed: section 3 uses a debug build, so its preprocess time is not representative.
- Rust 1.82: non-`onnx` dependencies declare compatibility, but nothing was compiled with a 1.82 compiler; `--features onnx` requires Rust 1.92+ (`ort = "=2.0.0-rc.15"`). The Unix branch of `private_file.rs` is not compiled on this PC either.

## Known open items

- The phone sends sensor-oriented pixels. The angles are right in every position, but the detector sees a sideways picture when the phone is upright: mount it in landscape. The PC prints a notice.
- The paired host announces `_taffrtc._tcp` on the LAN interface unless `--phone-rtc-no-announce` is given. A normal end withdraws
  the service. Ctrl+C and a crash do not, so that stopping the program stays immediate. Phones then keep the old record until
  it expires.
- TaffCam takes the payload as text or by intent. A camera scanner needs a library.
- There is no lens calibration tool; the camera model comes from the lens data the phone reports.
- CI runs the GStreamer tests on Windows with GStreamer 1.28.9. Nothing tests them on Ubuntu, whose GStreamer is older than the 1.28.5 that the host needs.
