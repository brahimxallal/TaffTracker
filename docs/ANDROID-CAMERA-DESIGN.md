# TAFF phone camera for the Rust tracker

**Design only.** Keep DroidCam at 1280×720 as the reference. Build one optional native source, `phone-rtc`, and switch the default only after it wins the comparison below. This document authorizes no installation, pairing, live test, control output or firmware change.

## The decision

Use **one TaffCam APK and one Windows package**. Send H.264 directly over encrypted WebRTC on the local network. Require a direct UDP media connection. Keep the PC's TensorRT pipeline. A person switching phones should install the APK, scan a code, approve the connection and see a preview without editing a file.

```text
Android                                             Windows
Camera2 → MediaCodec input Surface                   Rust phone-rtc source
          ↓ H.264 access units                        ↑ newest decoded NV12 or I420
          GStreamer → WebRTC ═══ SRTP / UDP ═══► WebRTC → H.264 decoder
          TaffCam  ◄──────── local WSS ────────► pairing, setup, timing, health
                                                     ↓
                                              preprocess → TensorRT → metrics
                                              output = none
```

The operator found 720p DroidCam responsive and UDP video more reliable than USB on this PC. Treat these as two observations. The exact DroidCam transport, number of distinct exposures and end-to-end delay remain unknown. No comparison here establishes a universal fastest transport.

| Option | Decision and reason |
|---|---|
| DroidCam at 720p | Keep as the working fallback. Its virtual camera makes exposure time hard to verify. |
| TaffCam raw YUV | Keep for diagnosis. Packed 720p I420 at 60 FPS needs about 664 Mbit/s before overhead. |
| Existing encoded TCP tunnel | Keep for compatibility. A missing byte range can delay later pictures. Wireless ADB stays a developer tool. |
| Bare H.264 datagrams | Skip. We would own packetization, loss recovery, rate control and protection of private video. |
| Local WebRTC over UDP | First implementation. Standard media protection and receiver feedback, with a measurable cost in buffering and packaging. Reject it if it cannot beat the baseline. |

[WebRTC media transport](https://www.rfc-editor.org/rfc/rfc8834.html) defines secure RTP, control feedback and congestion responsibilities. [WebRTC transports](https://www.rfc-editor.org/rfc/rfc8835.html) allow several paths, so verify the selected pair. A WebRTC connection alone proves neither UDP nor low latency.

## What switching phones should feel like

1. Open **Phone camera** on the PC. It shows a short-lived pairing QR and waits with output disabled. The PC can use Ethernet on the same LAN as the phone.
2. Open TaffCam, grant camera and applicable LAN access, scan once and approve the matching device on the PC. Release the QR scanner before opening the tracking camera. Bundle scanning locally. No account, cloud service, developer mode or IP entry in normal use.
3. Show the selected lens, actual size, distinct FPS, transport, decoder and timing confidence. Offer **Auto**, **Prefer 720p**, **Choose lens**, **Re-test** and **Forget phone**. Keep the app visible during capture. Stop on permission loss or app exit.
4. On return, rediscover the paired PC with [Android NSD](https://developer.android.com/develop/connectivity/wifi/use-nsd). If multicast fails, offer a fresh QR with the current LAN endpoint. If the access point isolates clients or the firewall blocks UDP, show that diagnosis and offer DroidCam. Never open public firewall rules.

**Pairing contract.** The PC listens only on the chosen LAN interface. The QR carries a protocol version, local secure WebSocket endpoint, server certificate fingerprint and expiring single-use invitation. Verify the pin before presenting the invitation. Authenticate repeat connections with a device-bound credential in the platform keystore. Require fresh approval for a changed identity. Discovery is only a hint. Never log pairing material, raw SDP, addresses or video. Include a visible stop and revoke action.

**Packaging contract.** Ship a signed universal APK with its native libraries and a Windows x64 bundle with the required runtime, plugins and notices. Build tools belong on the build machine. Check ABI, plugin availability and versions at startup. Keep the existing Android minimum API 26 unless compatibility is explicitly reviewed. Handle [Android LAN permission rules](https://developer.android.com/privacy-and-security/local-network-permission) by OS and target SDK. Test on a clean PC without a system GStreamer install.

**Optional development access.** Android 11+ supports [wireless debugging](https://developer.android.com/tools/adb#wireless). Only during an approved session use the phone's current pairing endpoint with `adb pair`, then its separate debugging endpoint with `adb connect` if discovery fails. Enter codes locally. Never save endpoints in project config. Disconnect after use. Successful video must survive disabling debugging.

## Negotiate every phone

The following numbers are starting points for tests. Put tunable policy in one optional `phone_rtc` block with Rust defaults. Preserve existing config readers and leave `camera` and `phone_camera` untouched. Confirm that Python accepts any shared YAML addition before writing one. Never branch on manufacturer, model, camera ID, SSID or IP.

1. Enumerate Camera2 IDs and facing, active array, orientation, available focal lengths, zoom/crop, stabilization, FPS ranges and encoder-surface sizes. Prefer the ordinary rear lens and allow another choice. Start with supported automatic exposure, focus and white balance. Keep flash off. Avoid vendor-only FPS switches.
2. Intersect [camera surface sizes and minimum frame durations](https://developer.android.com/reference/android/hardware/camera2/params/StreamConfigurationMap) with AE ranges and [AVC encoder size/rate support](https://developer.android.com/reference/android/media/MediaCodecInfo.VideoCapabilities). A zero or unavailable duration means unknown. Try the actual session and encoder together. A requested rate is never a measurement.
3. Probe supported 1280×720 at 60 and 30 FPS first. Also try the nearest lower supported 16:9 mode at the best sustainable rate. Allow 4:3 with its own geometry. If none match, rank the device's actual modes by aspect, rate and cost. Use [constrained high speed](https://developer.android.com/reference/android/hardware/camera2/CameraConstrainedHighSpeedCaptureSession) only as a separate opt-in experiment on advertised size/rate pairs. Never assume 120 FPS.
4. On first use, warm up each of at most three candidates for 2 seconds and sample for 5 seconds. Count unique sensor timestamps, encoded pictures, decoded frames and inference results separately. Reject configuration failures, broken geometry and stalls. Show actual rates even if a 60 request produces 30. Prefer 720p among candidates within 5 ms of the best trustworthy p95 frame age that preserve tracking quality. Compare the age just before the next result: p95 frame age plus the time between two results. At 30 pictures per second the tracker waits longer for news, and in the simulation 60 aim better until they are about 15 ms later. When timing is unknown, keep stable 720p and mark latency unverified. A short probe cannot certify thermal stability.
5. Cache only successful settings locally by paired identity, lens, crop, rotation, app/OS capability revision and decoder. Recheck after a change or failed startup. Never inherit another phone's calibration. Keep preview available when calibration is missing.

**Geometry is part of precision.** The Rust host currently derives its camera model from a single horizontal FOV. Resolve a separate effective FOV per lens and stream crop. Account for [sensor rotation and facing](https://developer.android.com/media/camera/camera2/camera-preview), mirroring, aspect crop, zoom and letterbox exactly once. Keep stabilization and automatic lens switching off where supported for repeatable geometry. Reset tracking on a geometry change. Keep calibration and firmware trims separate. Never infer a lens's FOV from 720p dimensions.

## Implementation contract

Use GStreamer on both ends for the first prototype. The Android bridge accepts already encoded data via JNI. Rust uses optional GStreamer bindings. Prove the packaged plugin set and the workspace's Rust 1.82 compatibility before committing to versions. Pin the validated versions and native artifacts. [Android integration guide](https://gstreamer.freedesktop.org/documentation/tutorials/android/link-against-gstreamer.html) and [WebRTC element reference](https://gstreamer.freedesktop.org/documentation/webrtc/index.html) describe the relevant boundaries.

### 1. Session and control

State order is `idle → paired → probing → negotiating → waiting_for_idr → streaming`. A disconnect returns to `paired`. Stop returns to `idle`. Use fresh session IDs per connection and a new generation on every mode change. Discard old callbacks, timing records and frames. Cancel pending reads on stop. Never replay queued video after reconnect.

Use versioned JSON over authenticated WSS. Require `v`, `type`, `session`, `generation` and `seq` on session messages. Bound message sizes, reject unknown versions and send a useful reason on failure. Represent nanosecond times as decimal strings. Keep video off this socket.

| Direction | Message | Required information |
|---|---|---|
| Phone → PC | `caps` | Lens list, supported modes, controls, timestamp source, codec limits |
| PC → phone → PC | `select`, `configured` | Requested mode, then actual size, rate range, crop, rotation, mirror, color range/matrix, encoder and geometry ID |
| Phone → PC, PC → phone | `offer`, `answer` | One send-only AVC video track from phone, receive-only PC. No microphone. |
| Both | `ice`, `stop`, `error` | Local candidates or reason. Queue early candidates only until remote description is set. |
| PC ↔ phone | `ping`, `pong` | Host send time, phone receive and reply times. Record host receive locally. |
| Phone → PC | `frame_time` | SSRC, RTP timestamp, capture sequence, sensor time, exposure, encoder output time and sensor timebase |
| PC → phone | `health`, `request_idr` | Loss, jitter, decode queue age, delivered FPS and recovery request |

Configure no external STUN or TURN servers. Restrict both peers to the chosen LAN and direct UDP host candidates. Check the selected ICE pair on connection and after changes. Stop if a relay or TCP media path wins. WSS signaling is separate from media. Advertise compatible H.264 profile and level with [packetization mode 1](https://www.rfc-editor.org/rfc/rfc7742.html). Derive payload type and codec parameters from negotiation.

### 2. Android sender

Under [the Android app](../android/taffcam/app/src/main/java/com/tafftracker/taffcam/), keep [TaffCamController.kt](../android/taffcam/app/src/main/java/com/tafftracker/taffcam/TaffCamController.kt) as the sole Camera2 owner. Add a separate RTC sender at `handleEncodedOutput`. Keep the existing loopback TCP controls private. Do not expose the command receiver or forward its commands over Wi-Fi.

- Use [MediaCodec input Surface](https://developer.android.com/reference/android/media/MediaCodec#createInputSurface()) directly. Prefer a hardware AVC encoder. Request zero B-frames, a one-second sync interval and low encoder latency where supported. Verify the resulting bitstream. [Encoder latency is a hint](https://developer.android.com/reference/android/media/MediaFormat#KEY_LATENCY). Start trials around 4 Mbit/s for 720p30 or 6 Mbit/s for 720p60 within reported limits.
- Preserve PTS, separate codec configuration from pictures, handle both length-prefixed and Annex B input, and release codec buffers promptly. Feed complete pictures through live `appsrc → h264parse → rtph264pay → webrtcbin`. Set valid caps and monotonic running-time PTS. Send SPS/PPS with every IDR using [config-interval=-1](https://gstreamer.freedesktop.org/documentation/rtp/rtph264pay.html). Avoid IP fragmentation.
- Bound the encoded handoff and appsrc together to a small explicit budget. Start with two pictures. Never block the camera callback. The existing TCP sender overwrites pending pictures. Do not copy that behavior for dependent H.264 frames. On overflow flush the broken chain, request a sync frame, discard until a decodable IDR and resume with current parameter sets.
- Wire keyframe feedback through to [MediaCodec's sync-frame request](https://developer.android.com/reference/android/media/MediaCodec#PARAMETER_KEY_REQUEST_SYNC_FRAME). Verify that an IDR really arrives. Coalesce repeated requests. Use the authenticated control request if the feedback bridge fails.
- Feed negotiated congestion feedback into the encoder bitrate. Prove bitrate reduction under load. [GStreamer's GCC estimator](https://gstreamer.freedesktop.org/documentation/rsrtp/rtpgccbwe.html) requires TWCC and explicit encoder integration. Verify availability in the APK. If unavailable, implement a tested receiver-feedback controller before release. Reduce bitrate first, then renegotiate a lower mode on sustained overload. Recover slowly after stable delivery. Stop on feedback timeout.

### 3. Windows receiver

Add an optional `phone-rtc` feature in [Cargo.toml](../rust/taff-tracker/Cargo.toml), `SourceKind::PhoneRtc` and `open_source` handling in [main.rs](../rust/taff-tracker/src/main.rs). Implement [capture::Source](../rust/taff-tracker/src/capture.rs) in a separate module. Keep `webcam`, `phone-yuv`, `synthetic` and feature-free builds working.

```text
webrtcbin → rtph264depay → h264parse → decoder → appsink → Frame → LatestSlot
```

- Set receiver `webrtcbin.latency` explicitly **before streaming**. Its [documented default is 200 ms](https://gstreamer.freedesktop.org/documentation/webrtc/index.html#webrtcbin:latency). Compare 10, 20 and 30 ms on the real network. Choose by p95 age, loss and recovery. The default is 20 ms: packets in order never wait, and a lost one can be asked for again in that time. Avoid another jitter buffer.
- Ask for lost packets again (NACK with a resend stream, RFC 4588). Without it one lost packet costs every picture up to the next key frame. Ask as soon as a gap shows, and never for a packet that is only expected: the jitter buffer would then give up a late picture as lost. Report loss to the phone before repair, because its bitrate control depends on it.
- Negotiate access-unit alignment on [rtph264depay](https://gstreamer.freedesktop.org/documentation/rtp/rtph264depay.html). Enable `request-keyframe` and `wait-for-keyframe`. Test fragmented IDR loss. Suppress damaged output and invalidate stale frames during recovery.
- Probe [nvh264dec](https://gstreamer.freedesktop.org/documentation/nvcodec/nvh264dec.html) and a packaged software decoder. Compare time through preprocessing, including GPU readback. Report the selected decoder and fallback reason. Leave TensorRT provider selection independent.
- Use [appsink](https://gstreamer.freedesktop.org/documentation/app/appsink.html) with `sync=false`, `max-buffers=1`, and oldest-buffer eviction (`leaky-type=downstream` on 1.28+, `drop=true` on earlier compatible builds). Pull promptly. Reuse the single existing latest-frame slot. No extra inference FIFO.
- Repack padded planes into reusable, tightly packed NV12 or I420 buffers. Validate lengths, dimensions, strides, matrix and range before [preprocess.rs](../rust/taff-tracker/src/preprocess.rs). Test 16:9 letterboxing and inverse coordinates. Avoid a full RGB intermediate. Reset frame state and the camera model when the generation changes.

### 4. Trustworthy timing

Match each encoder PTS to its own Camera2 capture result with verified units, timebase and rounding tolerance. The current encoder callback reads the latest reported exposure, which can belong to a different picture. Mark ambiguous or missing matches unknown. [SENSOR_TIMESTAMP](https://developer.android.com/reference/android/hardware/camera2/CaptureResult#SENSOR_TIMESTAMP) describes first-row exposure start. Add half that frame's exposure for a first-row midpoint estimate and label rolling-shutter uncertainty.

At the sender's RTP payloader, associate picture PTS with actual SSRC and 90 kHz RTP timestamp. At the receiver, map that pair through depayload and decode using buffer PTS. Bound both maps, handle timestamp wrap and clear them on reset. Test that the selected stack preserves the mapping. Timing metadata can arrive late. Join it for reports without delaying inference. Never match by arrival order. [RTP time alone cannot establish one-way latency](https://www.rfc-editor.org/rfc/rfc3550.html#section-5.1).

For a REALTIME camera source, use Android elapsed realtime and the host monotonic clock. Sample periodically with host send/receive times `h0,h3` and phone receive/send times `p1,p2`, all in ns.

```text
phone_minus_host = ((p1 - h0) + (p2 - h3)) / 2
network_rtt      = (h3 - h0) - (p2 - p1)
host_capture     = sensor_start + exposure / 2 - phone_minus_host
result_age       = host_result_ready - host_capture
```

Prefer recent low-RTT samples, report uncertainty including half-RTT and drift, and invalidate on jumps, stale sync or impossible ages. For UNKNOWN sensor timebases report cadence and host-only durations. Add explicit mapped/unknown timing labels in Rust. Never borrow webcam or raw-YUV delay constants. Restrict this source to output disabled until timing, geometry and stale-frame behavior receive a separate review.

## Build in order

All commands and UI names for `phone-rtc` are proposed. No live work is part of this design. Use synthetic fixtures, loopback only and `--output none`. No serial or ESP32 connection, firmware upload, arming or motion.

| Step | Deliverable | Pass before continuing |
|---|---|---|
| 1 | Baseline reporting and dependency spike | Record actual webcam format separately from request. A generated H.264 test pattern reaches Windows appsink over encrypted loopback UDP. Verify selected pair, timestamp mapping, jitter setting, decoder and packaged Android plugin availability. |
| 2 | Capability selector and geometry | Offline fixtures cover arbitrary IDs, 720p30-only, 720p60, unsupported 720p, rotated front camera, missing metadata, rejected encoder and a second device with different calibration. |
| 3 | Sender, receiver and clock integration | Generated stream survives packet reorder, burst loss, missing SPS/PPS, overflow, late metadata, clock drift, timestamp wrap, reconnect and receiver slowdown. No broken reference chain reaches tracking. |
| 4 | Pairing and distribution | Test expired/replayed invitations, wrong identity, denial, IP change, incompatible plugin, blocked UDP, revocation and cancellation. Old modes and default builds still pass. |
| 5 | Approved camera-only comparison | Run the protocol below only when requested. Keep DroidCam available if the candidate fails or evidence is inconclusive. |

Offline checks after implementation from the repository root, with dependencies cached:

```powershell
cargo test --offline --locked --manifest-path rust/Cargo.toml --workspace
cargo test --offline --locked --manifest-path rust/Cargo.toml -p taff-tracker --features phone-rtc
android\taffcam\gradlew.bat --offline -p android\taffcam :app:testDebugUnitTest :app:assembleDebug
```

### Release comparison

The existing [camera launcher](../rust-test.bat) disables output, but the current [configuration](../config.yaml) requests 640×480. Add a temporary capture-size override before calling that a 720p baseline. Verify the delivered dimensions. Keep the detector input, weights, GPU provider, lighting, distance, lens, network and scene fixed. Record any difference that cannot be controlled.

1. Use a PC-displayed changing frame counter or timed pattern visible to the phone. Read its ID from the exact image used for each result. Compare the host pattern timestamp with result-ready time. This includes display delay and refresh quantization. Label it **pattern-to-result**, separate from mapped sensor timing. No recording or personal footage required.
2. Alternate DroidCam and the candidate for three 60-second runs each after warm-up. Repeat a 20-minute sustained run per finalist. Include a controlled loss/jitter test and a second Android phone before claiming portability.
3. Report requested and delivered size/rate, distinct captures where observable, matched sample count, misses, p50/p95/p99 pattern-to-result age, worst freeze, loss-to-clean-frame time, queue drops, inference time and thermal slowdown. Compare tracking error and missed detections on the same repeatable moving target. Keep unmatched frames in the coverage report.
4. Promote only if the repeated p95 improvement exceeds measurement uncertainty, p99 and stalls do not worsen, tracking quality holds, and age stays stable during the sustained run. If results overlap, keep the simpler working path. A 30 ms target is an experiment, never a release claim.
