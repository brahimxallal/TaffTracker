# TAFF phone camera: handoff for an AI agent

Goal: finish the `phone-rtc` source so a phone running TaffCam streams H.264 over local WebRTC into the Rust tracker,
then compare it with DroidCam and promote it only if it wins.

Read first, in this order:

1. [ANDROID-CAMERA-DESIGN.md](ANDROID-CAMERA-DESIGN.md): the contract. It decides every open question below.
2. [PHONE-RTC-TESTING.md](PHONE-RTC-TESTING.md): environment setup, test commands and pass criteria. Do not re-derive them.
3. `AGENTS.md` at the repository root: project conventions.

## Rules

- Output stays `none` for `phone-rtc` until a separate review of timing, geometry and stale-frame handling. The code enforces this; do not remove the check.
- Ask the user before any of these: installing software or toolchains, downloading new crates or SDK components, pairing a phone, any live camera or network test, anything that moves the gimbal, firmware changes, commits and pushes.
- Never print or log IP addresses, SDP, ICE candidate lines, pairing material, certificate fingerprints or video.
- Never branch on manufacturer, model, camera ID, SSID or IP.
- Do not write to `config.yaml`. New tunables go in the optional `phone_rtc` block with Rust defaults.
- The working tree holds the owner's uncommitted work in `rust/taff-core` and in `main.rs`, `capture.rs`, `config.rs` and `Cargo.toml` of `rust/taff-tracker`. Make narrow edits there and never reformat unrelated code.
- Every step ends in evidence: the command and its output. Define the failing test before the fix.
- Default Rust toolchain only (`stable-x86_64-pc-windows-gnu`). The MSVC toolchain cannot link on this PC.

## How to run TAFF

### Today

Build once from `rust/` (several minutes). The release binary on disk may be older than the source; rebuild before trusting it.

```bash
cargo build --release --features onnx,webcam
```

Then from the repository root:

| Command | Source | Gimbal output |
|---|---|---|
| `rust-test.bat offline` | Synthetic subject | None |
| `rust-test.bat camera` | DroidCam or webcam, size from `config.yaml` | None |
| `rust-test.bat camera720` | DroidCam or webcam, 1280x720 enforced | None |
| `rust-test.bat wireless` | DroidCam or webcam | **UDP to the ESP32. Only when the user asks.** |

`rust-test.bat wireless` is the current real way to run TAFF: DroidCam at 720p into the Rust tracker, packets to the gimbal over UDP.

The WebRTC path runs only as a same-host self-test today; see section 3 of the testing guide.

### Target, once the work below is done

```text
taff-tracker run --source phone-rtc --config config.yaml --detector onnx --model <model> --provider tensorrt
```

with the phone paired once by QR code, and output enabled only after the review gate and the release comparison.
Until then DroidCam stays the default.

## What is built

| Area | Where | State |
|---|---|---|
| Shared wire and data types | `rust/taff-tracker/src/phone_rtc/types.rs` | Done |
| Capability selector, probe choice, settings cache | `phone_rtc/caps.rs` | Done, unit-tested, not called yet |
| Per-lens stream geometry to `CameraModel` | `phone_rtc/geometry.rs` | Done, unit-tested, not called yet |
| Control messages, JSON, golden vectors | `phone_rtc/proto.rs`, `proto_vectors.json` | Done, unit-tested, no transport yet |
| Session state machine, SDP and ICE policy | `phone_rtc/session.rs` | Done; only the policy checks are used by the receiver |
| Frame repacking (NV12, I420) | `phone_rtc/frames.rs` | Done |
| GStreamer receiver and same-host self-test | `phone_rtc/receiver.rs`, feature `phone-rtc-gst` | Works with a test pattern |
| Config block, CLI flags, baseline report | `phone_rtc/mod.rs`, `config.rs`, `main.rs` | Done |
| Dependency spike | `rust/spikes/phone_rtc_loopback` | Passes; standalone crate |
| Android sender, signalling, pairing, timing | none | Not started |

Validated versions: GStreamer 1.28.9; `gstreamer` 0.23.7, `gstreamer-app` / `-sdp` / `-webrtc` 0.23.5, `gstreamer-video` 0.23.6, `glib` 0.20.12.
Stay on the 0.23 line: 0.24 needs Rust 1.83 and the workspace declares 1.82.

## Remaining work, in order

Each item lists what to build and the check that proves it. Do not start an item whose check for the previous one fails.

### A. Close the known gaps in what exists

1. `preprocess.rs` assumes BT.601 limited range; the stream is BT.709. Carry matrix and range with the frame and convert correctly. Check: a test with known BT.709 values.
2. Validate the H.264 `profile-level-id` in `check_offer` against what the chosen decoder supports. Check: unsupported profile is refused; a good offer with a non-default payload type passes.
3. `CaptureThread::stop()` detaches the capture thread, so `Receiver::drop` never runs at exit. Make shutdown join and set both pipelines to NULL. Check: the receiver's final counters print on exit.
4. Geometry assumes the phone already rotated the stream upright. An encoder surface normally delivers sensor orientation. Decide the meaning of `ConfiguredStream.rotation` with the Android side and test both cases.
5. Get a fresh read-only review of `receiver.rs`; it has had none.
6. Compile once with a real Rust 1.82 toolchain (needs the user's OK to install it).
7. CI: `.github/workflows/rust.yml` uses `--all-features`, which now needs GStreamer. Ask the user: list features explicitly, or install GStreamer on the runner.

### B. Timing (design section "Trustworthy timing")

Build `phone_rtc/timing.rs`: clock offset from `ping`/`pong` using the formulas in the design, low-RTT sample selection, uncertainty including half-RTT and drift, invalidation on jumps and stale sync; bounded RTP-timestamp-to-PTS maps with 32-bit wrap handling; join of late `frame_time` records without delaying inference.
Set `TimingSource` to a mapped label only for a REALTIME sensor timebase with a valid sync; otherwise keep `Unmapped`.

Check: unit tests for offset recovery under jitter, drift, a clock jump, timestamp wrap, late and missing metadata, and never matching by arrival order. The spike already shows PTS survives depayload and decode (`matched=300/300`).

### C. Receiver driven by the session machine

Drive `receiver.rs` from `session::Session` events and actions instead of its private signalling loop: generations on mode change, frame gate (`accepts_frame`), IDR wait, coalesced `request_idr`, feedback timeout, selected-pair re-check.

Check, on same-host loopback with a GStreamer network-simulation element between the peers: packet reorder, burst loss, a lost fragmented IDR, missing SPS/PPS, receiver slowdown, reconnect. No frame with a broken reference chain reaches the tracker, and nothing queued before a reconnect is replayed.
Compare `webrtcbin` latency 0, 5, 10 and 20 ms under identical jitter and record p95 age, loss and recovery time.

### D. Signalling transport and pairing (design "Pairing contract")

Local secure WebSocket server bound to the chosen LAN interface only; QR payload with protocol version, endpoint, server certificate fingerprint and an expiring single-use invitation; device-bound credential for repeat connections; fresh approval when the identity changes; revoke and stop.
This needs new crates (WebSocket, TLS, certificate generation). Check each one's minimum Rust version against 1.82 and ask before downloading.

Check: tests for expired and replayed invitations, wrong identity, denial, IP change, blocked UDP diagnosis, revocation and cancellation. Old sources and feature-free builds still pass.

### E. Android sender (design section 2)

In `android/taffcam`: keep `TaffCamController.kt` as the only Camera2 owner and add a separate RTC sender at `handleEncodedOutput`.
Pure Kotlin logic first, each with JVM unit tests in the `:protocol-tests` module:

- control-message codec, tested against `proto_vectors.json`
- capability report built from Camera2 and MediaCodec data
- encoder PTS matched to its own capture result (the current code reads the latest exposure, which can belong to another picture)
- bounded two-picture handoff that flushes and requests a sync frame on overflow, never overwriting dependent frames
- sync-frame request coalescing, and bitrate control from receiver feedback

Then the GStreamer bridge (`appsrc ! h264parse ! rtph264pay ! webrtcbin`), QR scanning, LAN permission handling and discovery.
The bridge needs the Android NDK and GStreamer's Android binaries: ask before installing. An Android SDK is configured in `android/taffcam/local.properties`.

Check: `gradlew.bat --offline -p android\taffcam :protocol-tests:test :app:testDebugUnitTest :app:assembleDebug`. (Note: if `%USERPROFILE%\.gradle\caches\modules-2\files-2.1` or Gradle 8.9 wrapper dist is missing, `:protocol-tests` pure-Kotlin `rtc/` classes can still be verified offline with `K2JVMCompiler` + JUnit 4 from the local Gradle lib jars.)

### F. Use the selector and geometry

Run the probe sequence from `caps.rs` on first use and cache the result locally per paired identity. Build the tracker's camera model from `geometry.rs` per lens and stream crop instead of the single `camera.fov`, and reset tracking when `geometry_id` changes. Keep preview working when calibration is missing.

Check: the offline fixtures in the design's step 2 still pass, plus a test that a geometry change resets the tracker.

### G. Packaging

Windows x64 bundle with the GStreamer runtime, the plugins actually used and their notices; signed universal APK. Startup checks for ABI, plugin availability and versions.

Check: runs on a clean PC without a system GStreamer install.

### H. Release comparison and promotion (only when the user asks)

Follow "Release comparison" in the design exactly: three alternating 60-second runs, a 20-minute sustained run, a loss and jitter test, and a second phone. Promote `phone-rtc` only if the repeated p95 improvement exceeds measurement uncertainty, p99 and stalls do not worsen, and tracking quality holds. If results overlap, keep DroidCam.

Enabling gimbal output for `phone-rtc` is a separate decision after the review gate; it is the user's to make.

## Definition of done

- All commands in [PHONE-RTC-TESTING.md](PHONE-RTC-TESTING.md) pass, plus the new tests from B to F.
- A phone pairs by QR code, streams without developer mode, and survives a reconnect.
- The latency report shows mapped capture timing with stated uncertainty.
- The comparison report exists and the default source reflects its result.
