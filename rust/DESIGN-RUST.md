# TAFF Tracker in Rust: design, latency budget and how to run it

This file was asked for with the rewrite, so it lives under `rust/` next to the code it
describes. "The Python host" below means the earlier implementation, which is no longer in this
repository.

Everything below marks numbers as **measured** (run here, with the command given) or
**estimate** (not run on your hardware yet). Nothing estimated is presented as measured.
The measured numbers come from a 4-core cloud Xeon at 2.3 GHz, not from your PC.

## 1. What you get

Two crates in one Cargo workspace:

| crate | what it is |
|---|---|
| `taff-core` | The whole tracker after inference: packet protocol, camera geometry, aim point, association, IMM prediction, gimbal state estimate, YOLO decode, the closed-loop simulator. No dependencies, no `unsafe`, no allocation per frame. |
| `taff-tracker` | The program you run: reads your `config.yaml`, captures frames (DroidCam webcam, TaffCam phone YUV, or a synthetic test source), letterboxes, runs YOLO-pose through ONNX Runtime with TensorRT, tracks, and sends the same 21-byte v2 packet to COM4 or UDP. |

The firmware is unchanged. The Rust host speaks the exact v2 protocol: 200 packets are
compared byte for byte against the Python `encode_packet_v2` in `tests/golden.rs`.

Scope: the Rust host never sets the relay bit (auto-fire). The laser bit stays off unless you
pass `--laser lock` or `--laser always`. The firmware still lights the lamp from
`FLAG_TARGET_ACQUIRED` when the tracker locks.

## 2. What to expect on your PC

**Latency test without a GPU model** (synthetic moving person, mock detector): about
1 ms from frame arrival to packet built. Here: host total p50 0.70 ms, p99 1.53 ms
(measured). This proves the plumbing, not the model.

**Latency test with your YOLO model on the GTX 1650 SUPER**: the table adds real inference.
Expected host total at 640 input: about 3 to 5 ms (estimate; inference alone 2.5 to 4 ms
FP16 on TU116, which has no tensor cores). At 416 input: about 2 to 3.5 ms (estimate).
Your older video showed about 10 ms on the PC side with Python (you said it is lower now),
so compare against your current Python profile rather than that figure.

**First run with the model** builds a TensorRT engine into `engines/`. That takes several
minutes once; later runs load it in seconds.

**Live run**: the gimbal follows the same way as with Python, the lamp lights on lock, and
the aim leads a moving person instead of trailing behind. The lead is the biggest visible
change, more than the milliseconds: the camera path from phone to PC is much slower than the
PC part (section 5), and prediction is what hides it.

**What you will not see yet**: a measured photon-to-motion number. The table's first row and
its end-to-end row are an assumption for the webcam until you run the LED test (section 8).

## 3. Windows steps (GTX 1650 SUPER)

1. Install Rust: run `rustup-init.exe` from rustup.rs and accept the MSVC toolchain. It needs
   the Visual Studio Build Tools with "Desktop development with C++".
2. Get the branch and run the tests:
   ```powershell
   cd C:\path\to\TaffTracker
   git pull
   cd rust
   cargo test
   ```
3. Plumbing latency test (no camera, no GPU):
   ```powershell
   cargo run --release -p taff-tracker -- latency-test --config ..\config.yaml
   ```
4. Export the pose model to ONNX in your Python venv (plain FP32 ONNX; TensorRT makes it FP16
   when it builds the engine):
   ```powershell
   yolo export model=models/yolo26n-person-17pose.pt format=onnx imgsz=640 opset=17 simplify=True
   yolo export model=models/yolo26n-person-17pose.pt format=onnx imgsz=416 opset=17 simplify=True
   ```
   Rename the second file to `yolo26n-person-17pose-416.onnx` so it does not overwrite the first.
5. ONNX Runtime with GPU: `pip install onnxruntime-gpu` in the same venv. It needs CUDA 12,
   cuDNN 9 and TensorRT 10 DLLs on PATH. If your TensorRT came from pip, add its folder for
   this PowerShell session:
   ```powershell
   $sp = (python -c "import site; print(site.getsitepackages()[-1])")
   $env:PATH = "$sp\tensorrt_libs;$sp\torch\lib;$sp\onnxruntime\capi;$env:PATH"
   $ort = "$sp\onnxruntime\capi\onnxruntime.dll"
   ```
   `torch\lib` is there because PyTorch ships the cuDNN 9 and cuBLAS DLLs. If TensorRT will
   not load, `--provider cuda` runs the CUDA provider instead.
6. Build with GPU and DroidCam support:
   ```powershell
   cargo build --release -p taff-tracker --features onnx,webcam
   ```
7. Latency test with DroidCam and the real model, packets not sent:
   ```powershell
   .\target\release\taff-tracker.exe latency-test --config ..\config.yaml `
     --source webcam --camera-index 0 --detector onnx `
     --model ..\models\yolo26n-person-17pose.onnx --ort-dylib $ort `
     --output none --csv rust-latency-640.csv
   ```
   Repeat with the 416 model and `--imgsz 416`. Add `--output serial` to include the USB
   write in the numbers (close the Python host first: only one program can open COM4).
8. Compare with Python: run the Python host as usual with `runtime.profile: true` and open
   `logs\profiler_summary.csv`. Use the same camera and the same input size.
9. Live tracking (stop the Python host first):
   ```powershell
   .\target\release\taff-tracker.exe run --config ..\config.yaml --source webcam `
     --detector onnx --model ..\models\yolo26n-person-17pose.onnx --ort-dylib $ort
   ```
   Ctrl+C stops it; the firmware watchdog then returns the gimbal home as it does with Python.

Useful flags: `--source phone-yuv` (TaffCam raw YUV over adb, 30 fps on your phone),
`--gyro pan=-z,tilt=x` (phone gyro, off by default, see 6.3), `--lead-s 0.048` (prediction
lead), `--frames N`, `--warmup N`, `--csv file`.

The CI workflow `.github/workflows/rust.yml` builds the same `--features onnx,webcam` release
on `windows-latest` and runs the tests there, so a Windows compile break shows in the PR.

## 4. Pipeline

```
capture thread ──latest-frame slot──> main loop
                                       ├─ letterbox + YUV/RGB to NCHW f32 (one pass, no allocation)
                                       ├─ ONNX Runtime: TensorRT EP (FP16, engine cache) > CUDA EP > CPU
                                       ├─ YOLO decode (end-to-end [1,300,6+3K] or raw [1,5+3K,N] + NMS)
                                       ├─ TrackerCore::step (taff-core, ~1 µs)
                                       └─ 21-byte v2 packet -> COM4 / UDP
TaffCam IMU thread (optional) ──gyro──> TrackerCore::on_gyro
```

The capture thread always overwrites a single slot, so the tracker never works on a stale
frame and never queues (the Python `buffer_size: 1` rule). Used buffers are recycled.

## 5. Latency budget

Host side, frame arrival to packet on the wire, GTX 1650 SUPER, 640 input:

| stage | here (measured) | your PC | how |
|---|---|---|---|
| hand-off from capture thread | 0.07 ms p50 | similar | `latency-test` |
| letterbox 640x480 I420 to 640 | 0.54 to 0.61 ms p50 | estimate 0.3 to 0.6 ms | `latency-test` |
| upload + inference + download | not run here | estimate 2.5 to 4 ms (416: 1.5 to 2.5; 320: 1 to 1.5) | needs your GPU |
| YOLO decode, end-to-end 300 rows | 0.30 µs | similar | `cargo bench` |
| YOLO decode, raw 8400 anchors + NMS | 4.66 µs | similar | `cargo bench` |
| tracking step (4 people in view) | 1.14 µs | similar | `cargo bench` |
| packet encode | 16 ns | similar | `cargo bench` |
| USB CDC write | not run here | estimate up to 1 ms (USB Full Speed frames) | needs the ESP32 |
| **host total** | **0.70 ms p50 without a model** | **estimate 3.2 to 5.2 ms at 640, 2.2 to 3.7 ms at 416** | |

So the 5 ms host target holds at 416 with margin, and at 640 only at the lower end of the
inference estimate. Your measured table decides.

What the 5 ms does not include, and why prediction matters more than the last millisecond:

| part | size | source |
|---|---|---|
| phone sensor to app | about 24 ms | Android camera pipeline research |
| DroidCam / adb transport and decode | not measured | LED test (section 8) |
| servo dead time and lag (MG996R class) | sim uses 15 ms dead + 45 ms time constant | to calibrate |
| photon to gimbal motion, whole loop | estimate 50 to 120 ms | sum of the above |

The tracker predicts each measurement forward from its exposure time to the moment the servo
will arrive (`exposure age + actuation_lead_s`, capped by `lead_max_s`), which is how the aim
leads instead of trails.

### Other measured numbers (`cargo bench -p taff-core`)

crc16 over 18 bytes 44 ns; aim point 49 ns; IMM update (2 models, 2 axes) 149 ns; IMM
predict 84 ns; association step with 6 people 50 ns; gimbal estimator advance 16 ms + query
642 ns; full `TrackerCore::step` 1.14 µs.

## 6. Prediction maths

### 6.1 Frame of reference

Every measurement becomes a direction in the gimbal base frame:
`z = gimbal_angle(t_exposure) + pixel_to_angle(aim point)`, with the pinhole `atan` model
from `camera.fov` (same as the Python host). Tracking in the base frame separates the
person's motion from the gimbal's own motion, so the filter is not fighting its own commands.

### 6.2 IMM filter

Per axis, two constant-velocity models with different white-noise acceleration (`q_calm` 0.25,
`q_agile` 256 deg²/s³) mixed by a Markov chain (switch rate 3/s). The calm model gives a
steady aim when the person walks; the agile model takes over within a few frames on a sudden
turn or dash. Measurement noise comes from keypoint noise in pixels converted to angle, plus
`gimbal_timing_sigma_s × |gimbal rate|`: when the gimbal moves fast, an error in *when* it was
where becomes an angle error, and the filter is told so. Without that term the sim showed
limit cycles.

### 6.3 Gimbal angle estimate

The host does not read servo angles, so it models them: the commands it sent, passed through
firmware extrapolation, a dead time, a first-order lag and a rate limit, at 1 ms steps in a
512 ms history. Optional phone-gyro fusion corrects that model: late gyro samples are replayed
into past angles, the gyro bias is learned only while the gimbal is still (zero-velocity
update) and the correction is pulled back towards the model with a 5 s time constant.

In simulation the gyro shrinks the gimbal-angle error (0.44° to 0.05° with an ideal gyro) and
helps on fast moves (zigzag 30 ms: 3.54° to 3.03° RMS; dash 1.12° to 0.77°), but it adds
jitter on slow walking (0.35° to 0.66°). It also depends on how the phone is mounted. So it is
off by default and on with `--gyro`, until the real rig confirms which way it goes.

### 6.4 Association

One primary subject: ByteTrack-style two-stage matching (high, then low confidence), observation
centric re-update (OC-SORT ORU) after a gap so the velocity is not dragged by coasting, camera
ego-motion shift from the gimbal's own movement, lock hysteresis, and re-acquiring by distance
from the predicted position after an occlusion (a stranger far away is not taken).

### 6.5 Losing the subject

Coast on the IMM for `hold_time_s` with velocity decay, then an expanding search pattern around
the last estimate, then home, matching the `search:` section of `config.yaml`.

### 6.6 Aim point

The keypoint-weighted aim point with MAD outlier rejection, nose blend and EMA stabiliser,
checked against the Python `compute_stabilized_centroid` on 300 cases (worst difference
5.2e-5 px).

## 7. Simulation results (simulation, not hardware)

`cargo run --release -p taff-core --example sim`: a person walking (sine), zigzagging at
90°/s, or dashing at 120°/s, seen at 60 fps with 1.5 px keypoint noise, 5% missed detections
and a 0.25 s occlusion, through the servo model above. Aim error in degrees after settling:

| scenario | exposure to send | no lead (RMS) | IMM lead (RMS) | IMM lead, within 1° |
|---|---|---|---|---|
| walk | 30 ms | 2.26 | 0.35 | 99% |
| zigzag | 30 ms | 6.70 | 3.54 | 46% |
| dash | 30 ms | 2.17 | 1.12 | 93% |
| walk | 60 ms | 3.15 | 0.53 | 99% |
| walk | 5 ms | 1.52 | 0.24 | 100% |

Defaults (`lead 0.048 s`, `q_agile 256`, timing sigma 6 ms) come from a grid search over 3
seeds (`--example sim_tune`). The servo model's dead time and time constant are guesses until
measured; with a wrong servo model the best lead moves.

## 8. Calibration on your rig

1. **LED test (photon to PC)**: film a phone screen flashing white next to an LED driven by the
   ESP32 when the packet arrives; the frame count between the two in a 240 fps slow-motion
   video gives the camera path delay. Put it in `--capture-latency-ms` (webcam) or
   `--phone-min-delay-ms` (phone YUV).
2. **Servo step**: command a 20° step and film it at 240 fps to get dead time and time constant
   for `ServoModelConfig`.
3. **Lead**: rerun `sim_tune` with those numbers, then fine-tune `--lead-s` live.
4. **Gyro axes**: only if you try `--gyro`: pan the gimbal by hand and check the sign.

## 9. Against DJI and other gimbals

No maker publishes a tracking latency for its subject tracking, and no independent
measurement was found. What they publish is maximum speed:

| product | stated max speed | stated precision |
|---|---|---|
| DJI Osmo Mobile 7 | 120°/s | |
| DJI RS 4 Pro | 360°/s | |
| DJI Osmo Pocket 3 | 180°/s | ±0.005° |
| Insta360 Flow 2 Pro | 120°/s | |
| OBSBOT Tiny 2 / Tail Air | 120°/s | ±0.02° / ±0.003° |
| Panasonic AW-UE150 | 180°/s | |
| Sony SRG-A40 | pan 300°/s | |

DJI Focus Pro states 30 fps for its LiDAR tracking, the only vision rate found. Research rigs
show the floor: a 1000 fps mirror pan-tilt at about 1 ms (Ishikawa lab, ICRA 2011), and a
Jetson with a USB webcam at 63 to 71 ms light to screen (TU Delft, 2024).

So "faster than DJI" can only be claimed after measuring both side by side: same person or a
target on a pendulum, both gimbals filmed together at 240 fps, count the frames each lags and
the angle each misses by. Until then the honest claim is: 60 fps detection (2x the only stated
vision rate above), a host path in single milliseconds, and predicted aim.

## 10. Production-grade checklist

| item | state |
|---|---|
| Unit tests: protocol, geometry, aim point, IMM, gimbal estimator, association, decode, preprocess, clock mapping, phone wire formats, config loading | done, `cargo test` |
| Golden tests against the Python code: packets, state flags, aim point, One Euro, TAFFYUV1 and TAFFIMU1 bytes | done, `golden.json` is frozen (its generator needed the Python host) |
| Benchmarks | done, `cargo bench -p taff-core` |
| Closed-loop simulator with tuned defaults | done |
| CI on Linux and Windows: fmt, clippy with warnings as errors, tests, bench build, GPU+webcam release build, latency smoke test | done, `.github/workflows/rust.yml` |
| Errors: malformed phone frames, IMU packets and model shapes are rejected with an error message; send failures are counted and reported; a capture failure stops the run with its reason | done |
| Real-GPU latency, live tracking, LED test, servo calibration | needs your PC and rig |
| Python features not ported yet: GUI, recording, laser/relay auxiliaries (left out on purpose), scrcpy and H.264 phone streams, detector skipping with optical flow, calibration packets from the CLI | open |

## 11. Sources

- ONNX Runtime TensorRT execution provider, and the `ort` crate 2.0.0-rc.15 (pykeio/ort).
- Ultralytics YOLO26/YOLO11 pose export layouts; YOLO11n-pose 1.7 ms on a T4 (Ultralytics docs).
- IMM: Bar-Shalom, Li, Kirubarajan, *Estimation with Applications to Tracking and Navigation*.
- ByteTrack (Zhang et al., ECCV 2022); OC-SORT (Cao et al., CVPR 2023).
- One Euro filter (Casiez, Roussel, Vogel, CHI 2012).
- Tang and Bilodeau, arXiv 1711.04260 (prediction can hurt PTZ tracking when the model is wrong).
- TU Delft thesis, Buijs 2024 (63 to 71 ms light to screen, Jetson + USB webcam).
- Ishikawa group, 1 ms pan-tilt with 1000 fps vision (ICRA 2011).
- Maker spec pages: dji.com (Osmo Mobile 7, RS 4 Pro, Osmo Pocket 3, Focus Pro), insta360.com
  (Flow 2 Pro), obsbot.com, pro-av.panasonic.net (AW-UE150), pro.sony (SRG-A40).
