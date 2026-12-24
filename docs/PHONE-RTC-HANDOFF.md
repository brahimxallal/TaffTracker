# TAFF phone camera: handoff for an AI agent

Goal: finish the `phone-rtc` source so a phone running TaffCam streams H.264 over local WebRTC into the Rust tracker,
then compare it with DroidCam and promote it only if it wins.

Read first, in this order:

1. [ANDROID-CAMERA-DESIGN.md](ANDROID-CAMERA-DESIGN.md): the contract. It decides every open question below.
2. [PHONE-RTC-TESTING.md](PHONE-RTC-TESTING.md): environment setup, test commands and pass criteria. Do not re-derive them.
3. `AGENTS.md` at the repository root: project conventions.

## Rules

- `phone-rtc` defaults to `--output none`; live hardware output (`--output udp` / `--output serial`) is opt-in and protected by per-frame safety interlocks in `main.rs` (selftest always refused, gimbal commands suppressed during mode probing, tracker and gimbal held on `TimingSource::Unmapped` frames, default 300 ms stale-frame ceiling).
- Ask the user before any of these: installing software or toolchains, downloading new crates or SDK components, pairing a phone, any live camera or network test, anything that moves the gimbal, firmware changes, commits and pushes.
- Never print or log IP addresses, SDP, ICE candidate lines, pairing material, certificate fingerprints or video.
- Never branch on manufacturer, model, camera ID, SSID or IP.
- Do not write to `config.yaml`. New tunables go in the optional `phone_rtc` block with Rust defaults.
- Nothing of the phone work is committed yet, and the working tree also holds the owner's own uncommitted work in `rust/taff-core` and in `main.rs`, `capture.rs`, `config.rs` and `Cargo.toml` of `rust/taff-tracker`. Make narrow edits and never reformat unrelated code.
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
| `rust-test.bat phone-rtc` | Paired TaffCam over local WebRTC | None |
| `rust-test.bat phone-rtc-wireless` | Paired TaffCam over local WebRTC | **UDP to the ESP32. Only when the user asks.** |

`rust-test.bat wireless` (DroidCam) and `rust-test.bat phone-rtc-wireless` (paired TaffCam) are the live tracking commands. Both builds use TensorRT CUDA graphs (`detector.rs`) to avoid Windows WDDM kernel-submission stalls (falls back automatically to ordinary calls if graph setup fails).

The phone path needs a second build, because its exe cannot start on a PC without GStreamer:

```bash
cargo build --release --features phone-rtc-gst,phone-rtc-ws,onnx
cp target/release/taff-tracker.exe target/release/taff-tracker-phone-rtc.exe
```

Both builds write `taff-tracker.exe`, and `rust-test.bat` starts that file for webcam/offline modes: build `onnx,webcam` last.
`rust-test.bat phone-rtc` and `rust-test.bat phone-rtc-wireless` launch `target/release/taff-tracker-phone-rtc.exe` with the GStreamer runtime on `PATH`. Sections 3 (self-test) and 7 (phone) of the testing guide have the manual commands.

### Target, once the work below is done

```text
taff-tracker run --source phone-rtc --config config.yaml --detector onnx --model <model> --provider tensorrt
```

with the phone paired once by QR code, and output enabled only after the review gate and the release comparison.
Until then DroidCam stays the default.

## What is built

Everything below is under `rust/taff-tracker/src/phone_rtc/` unless a path is given.

| Area | Where | State |
|---|---|---|
| Wire types, control messages, golden vectors | `types.rs`, `proto.rs`, `proto_vectors.json` | Done |
| Session state machine, SDP and ICE policy, silence limits | `session.rs` | Done |
| Media receiver, health data, latency split, self-test | `receiver.rs`, `timing.rs`, `frames.rs`, feature `phone-rtc-gst` | Done |
| Loss recovery: a lost packet is sent again, a key frame only when that fails | `receiver.rs`, `session.rs`, on the phone `taff_gst_rtc.c` and `RtcRateControl.kt` | Done; measured on loopback with simulated loss |
| Capture time of every picture, also when the picture overtakes its `frame_time` message | `timing.rs` | Done |
| No picture is held back in the decoder | `sps.rs` | Done: the SPS is rewritten to declare that nothing is reordered |
| Secure WebSocket server, pairing, device keys | `signalling.rs`, feature `phone-rtc-ws` | Done |
| Pairing store, TLS identity and mode cache on disk | `host.rs`, `private_file.rs` | Done; files readable by the owner only |
| Camera mode: probe once per phone, remember, reuse; `--phone-rtc-mode` fixes one | `caps.rs`, `probe.rs` | Done |
| Camera model per lens, crop, rotation and mirroring | `geometry.rs`, `core_for_frame` in `main.rs` | Done; falls back to `camera.fov` and says why |
| Reconnection without a restart | `host.rs` | Done; gives up after 10 minutes without a picture |
| Phone app: pairing, capabilities, camera, encoder, sender, bitrate control, reconnection | `android/taffcam/app/src/main/java/com/tafftracker/taffcam/`, its `rtc/` package, `jni/taff_gst_rtc.c` | Done |
| Dependency spike | `rust/spikes/phone_rtc_loopback` | Passes; standalone crate |

The last session with a real phone was on 2026-12-21, before mode probing, reconnection, the clock and geometry changes and the decoder fix.

Validated versions: GStreamer 1.28.9; `gstreamer` 0.23.7, `gstreamer-app` / `-sdp` / `-webrtc` 0.23.5, `gstreamer-video` 0.23.6, `glib` 0.20.12.
Stay on the 0.23 line for non-`onnx` builds: 0.24 needs Rust 1.83 and the workspace declares 1.82. Note that `--features onnx` uses `ort = "=2.0.0-rc.15"` (needs Rust 1.92+) and `libloading = "0.9"` (needs Rust 1.88+), so only non-`onnx` builds target Rust 1.82.

## Remaining work, in order

Every item needs the owner's OK first. Each names the check that proves it.

1. **Repeat the session with a real phone** (section 7 of the testing guide): pairing, probe and cache, mapped capture times, latency split, angles, every reconnection case. Install the new APK first: both sides changed.
2. **Commit a checkpoint.** Keep the owner's `rust/taff-core` changes in a commit of their own.
3. **Latency with the phone.** Read the three parts of the latency split and work on the largest. Compare 60 and 30 pictures per second, and an advertised high-speed pair, with `--phone-rtc-mode`. The wait for lost packets is 20 ms because that was best with simulated loss and 5 to 12 ms round trip; compare 10, 20 and 30 ms on Wi-Fi.
4. **Compare the estimate with a physical clock**: an LED or high-speed video against the reported end-to-end time.
5. **20 minutes without a break**: temperature, rate, loss, memory, clock uncertainty.
6. **Other phones**: one with 32-bit ARM, one whose camera clock is not `REALTIME`.
7. **Pairing without typing**: a QR scanner in TaffCam and a QR picture on the PC. Both need a library.
8. **Finding the PC again after its address changed**: the paired host now announces `_taffrtc._tcp`, and `--phone-rtc-no-announce` turns that off. No phone has used it yet. Check: give the PC another address, restart the PC program with it, and TaffCam connects without a new QR payload.
9. **Signed release APK** with the owner's key. The minified build works offline; run it once on a phone, because the native library calls Kotlin by name.
10. **Rust 1.82**: compile once with that toolchain.
11. **CI on Ubuntu**: the `gstreamer` job in `.github/workflows/rust.yml` tests the receiver on Windows only. The host refuses GStreamer before 1.28.5, and no Ubuntu runner has that yet.
12. **Windows package** with the GStreamer runtime, only the plugins in use and their notices, and a check at start-up. Check: it runs on a clean PC.
13. **Comparison with DroidCam** (only when the user asks): follow "Release comparison" in the design exactly. Promote `phone-rtc` only if the repeated p95 improvement exceeds the measurement uncertainty, p99 and stalls do not get worse, and tracking quality holds. If the results overlap, keep DroidCam.
14. **Open points in the PC program**, none of them needed for the first live session:
    - The mode choice compares p95 age plus the time to the next result. A phone whose 1280x720 runs only at 30 pictures per second therefore gets 640x360@60 at the same age.
    - A phone that cannot match its capture times has every mode rejected and is probed again in every session. The design wants stable 720p, marked as unverified.
    - The PC does not step down to a smaller mode under lasting overload; the phone only lowers its bitrate.
    - There is no command to revoke one phone or to invite another one while the program runs. `PairingState::revoke` has no caller outside the tests.
    - When Wi-Fi blocks UDP, the program says that the media connection did not come up, but not why.
15. **Gimbal output for `phone-rtc`** is now opt-in (`--output udp` / `--output serial` or `rust-test.bat phone-rtc-wireless`, still defaulting to `--output none`), with `main.rs` enforcing that `--phone-rtc-selftest` stays `--output none`, probing frames never send gimbal commands, `TimingSource::Unmapped` frames hold tracker updates and gimbal output, and live `phone-rtc` defaults to a 300 ms max-frame-age ceiling unless overridden. Confirm physical pan/tilt directions and mounting orientation on each new phone.

## Definition of done

- All commands in [PHONE-RTC-TESTING.md](PHONE-RTC-TESTING.md) pass.
- A phone pairs by QR code, streams without developer mode, and survives a reconnect.
- The latency report shows mapped capture timing with stated uncertainty.
- The comparison report exists and the default source reflects its result.
