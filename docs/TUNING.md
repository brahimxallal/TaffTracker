# Tuning and Validation

## Offline playback and benchmarks

Run maintained tools as Python modules from the repository root. The pipeline
benchmark requires a compatible CUDA/TensorRT engine and a local video file.
On a fresh checkout, generate the repeatable 640 × 480, 30 fps input once.
The generator preserves an existing file. You can also supply your own clip.

```bash
python -m tools.benchmarks.make_numbered_clip
python -m tools.benchmarks.benchmark_pipeline --source "videos/pacing-numbered-30fps.avi" --config config.yaml --duration 30
```

The runner enforces headless video playback with serial and UDP disabled.
`--duration` specifies the measurement time in seconds after warm-up.
Each invocation stores `report.json` and its available telemetry in a new
`runs/<run-id>/` directory. Interrupted runs retain the files
already written there. Use `--output <path>` for an additional report copy
at a new filename in an existing local directory.

In `playback_timing.json`, the first second of
output deliveries is warm-up. The steady-state counts cover all subsequent
messages. Unique, duplicate, and skipped IDs refer to the sequence numbers
received by the output process. They describe delivery through the pipeline.
The p50/p95/p99 host arrival intervals use the latest 256 intervals and
require at least 2, 20, and 100 samples respectively.

Use the same clip, config, duration, and display settings for comparisons.
Record the clip's dimensions, declared frame rate, hash, checkout revision,
GPU, and CUDA/TensorRT versions with each measurement. A visible frame counter
helps identify duplicates and gaps. Label startup and steady-state samples
separately. File playback measures the local decoding and inference pipeline.
Device arrival timing requires a separate measurement.

Use `python -m <module> --help` to inspect any runner's arguments.

| Group | Module |
|---|---|
| Playback | `tools.benchmarks.benchmark_pipeline` |
| Input fixture | `tools.benchmarks.make_numbered_clip` |
| Preprocessing | `tools.benchmarks.benchmark_preprocess` |
| Control filtering | `tools.benchmarks.analyze_velocity_smoother` |
| Run summaries | `tools.diagnostics.run_report` |
| Software regression | `tools.validation.tracking_suite` |

The `scripts/benchmark_pipeline.py`, `scripts/benchmark_preprocess.py`, and
`scripts/analyze_velocity_smoother.py` commands also launch these modules.
Supported operator
commands in `scripts/` include `export_engines.py`, `calibrate.py`,
`nudge_offset.py`, `laser_capture.py`, and `laser_debug.py`. The CI helper
is `scripts/ci.sh`.

## Deterministic tracking evaluation and local reports

The software suite runs cached synthetic detections through the actual tracker,
tracking pipeline and automatic controller. It needs no camera, GPU or transport:

```powershell
python -m tools.validation.tracking_suite --config config.yaml --frames 120 --output runs/tracking-validation.json
```

The suite includes crossing targets, partial and full occlusion, fast turns,
camera motion, variable intervals and stale sensor fixtures.
ID switches, false relocks, reacquisition, angular error, jitter and clipping are
reported with their sample counts. Synthetic detections do not establish real
detector accuracy. Firmware filtering is a simulation, and commanded angles are
not servo position feedback. Keep failures in the comparison instead of selecting
only the best scenario or run.

Runtime graphs write a versioned local manifest and bounded asynchronous events
under a unique run directory. Rebuild a local summary with:

```powershell
python -m tools.diagnostics.run_report <run-directory>
```

The report writes JSON and CSV without a hosted service. Host read-completion,
source and IMU timestamps remain separate clock domains. Host frame age excludes
exposure and upstream decode; it is not sensor-to-actuator latency. Unobserved
firmware watchdog events remain unknown. Prediction uncertainty is a capped radial
position standard deviation in pixels, not confidence. Prediction does not renew
the last true measurement timestamp. Offline clock/bias/staleness diagnostics are
preconditions for future IMU fusion, not evidence of a validated phone clock.
Reconnect counters describe observed disconnected-to-connected transport status
changes. Safe-stop counters describe local send attempts, including exceptions;
neither proves device receipt. Clipping counts cover packet-encoder clamps only.

---

## Measure end-to-end latency with a phone

The host reports exclude camera exposure, servo response and the physical
start of motion. To measure the whole chain once on your rig, film it with
a phone's slow-motion mode:

1. Place the phone so one frame shows both the person being tracked and the
   gimbal. Use 240 fps if the phone offers it; each frame is then about
   4.2 ms.
2. Run live tracking with the transport you want to measure (USB serial or
   Wi-Fi UDP) and note the camera, engine, host and `config.yaml` settings.
3. Have the person make a sudden sideways step from standing still.
4. In the clip, count frames from the first frame where the person moves to
   the first frame where the gimbal moves. Multiply by the frame time.
5. Repeat at least 10 times and report the median and the range. Each
   reading is uncertain by about one frame.

This number covers camera exposure, capture, inference, transport, firmware
smoothing and the servo's start of motion together. Quote it with the rig
details from step 2, and keep it separate from the host processing figures.

---

## Bounded detector scheduling

`tracking.inference_schedule.detector_locked_stride: 1` runs the detector on
every processed frame. A higher stride permits prediction while an accepted
target measurement is fresh, its projected angular uncertainty stays within
`prediction_max_uncertainty_deg`, and a small image region supports the expected
motion. Lock changes, geometry changes, nonmonotonic timestamps, poor image
features or large motion residuals force a detector refresh.

The default `prediction_sigma_multiplier` is 3.0 and the angular bound is 1.0
degree. These are covariance heuristics, not calibrated probability guarantees.
Sparse optical flow uses `motion_roi_max_size_px` (160 by default),
`motion_min_points` (6), and `motion_max_residual_px` (6.0). It validates predicted
motion without creating a semantic detection or renewing measurement age.
Measure detector duty, error, reacquisition and false relocks together before
using a higher stride on hardware.

## 1. Predictive lead with the velocity smoother

### Background

The auto controller multiplies target angular velocity by
`gimbal.predictive_lead_s` to advance the commanded angle using estimated
target motion. Whether this improves tracking must be measured on the rig,
but raw Kalman velocity carries enough HF noise that `velocity * lead`
can amplify into command jitter on slow targets.

`gimbal.predictive_lead_mode` defaults to `fixed`. The opt-in `measured_host`
mode treats `predictive_lead_s` as residual actuator delay, adds measured
host-read-to-encode time, and caps the total at `predictive_lead_max_s` (0.1 s).
It suppresses lead when measurement age or uncertainty is missing, nonfinite,
or exceeds `predictive_lead_max_measurement_age_ms` (120 ms) or
`predictive_lead_max_std_px` (30 pixels). The measurement-age check includes
elapsed host processing time. Lead applies only when the angular speed used by
the controller exceeds 30 deg/s. Validate sensor exposure, phone decoding and
physical servo delay separately on the rig before enabling this mode.

The velocity smoother (`src/output/velocity_smoother.py`) applies an EMA,
deadband and optional slew cap to each angular velocity component before the
speed threshold and lead calculation. The checked-in `config.yaml` enables it.
The dataclass default is disabled.

### Activation procedure

1. **Pick starting parameters** with the analyzer (no hardware needed):
   ```bash
   python -m tools.benchmarks.analyze_velocity_smoother
   ```
   The analyzer recommends an `alpha` and `deadband_dps` for a synthetic
   velocity trace. Compare those candidates with your current settings before
   tuning on the rig. Use `--alpha-grid` and `--deadband-grid` to include other
   candidates. The analyzer leaves the slew cap off. Example traces:
   ```bash
   # Mostly fast targets:
   python -m tools.benchmarks.analyze_velocity_smoother --drift-amp 200 --drift-period 1.0
   # Mostly static / very slow:
   python -m tools.benchmarks.analyze_velocity_smoother --drift-amp 30 --drift-period 4.0
   ```

2. **Confirm `predictive_lead_s` is non-zero** in `config.yaml`:
   ```yaml
   gimbal:
     predictive_lead_s: 0.035  # current checked-in tuning; dataclass default is 0
   ```
   In `fixed` mode, `predictive_lead_s == 0` disables lead. In `measured_host`
   mode, measured host age can still produce a positive lead horizon.

3. **Set the smoother parameters**. The following are the checked-in values:
   ```yaml
   servo_control:
     velocity_smoother_enabled: true
     velocity_smoother_alpha: 0.45
     velocity_smoother_deadband_dps: 6.0
     velocity_smoother_slew_dps_per_s: 1800.0
   ```

4. **Run the live pipeline** and watch for:
   - **Better:** Reduced micro-jitter on the gimbal when the target is
     stationary, no visible aiming lag on fast pans.
   - **Worse:** Visible aiming lag (commanded angle chases the target by
     ~1–2 frames). Raise the alpha — that increases responsiveness at
     the cost of less noise reduction.

5. **If the gimbal oscillates** with the smoother on, raise the deadband
   first. If oscillation continues, drop `predictive_lead_s` by 25% and
   try again.

### Reverting

Set `velocity_smoother_enabled: false` and restart to use raw angular velocity
for the speed threshold and lead calculation.

---

## 2. GPU letterbox preprocessing

`runtime.gpu_preprocess` swaps the CPU `cv2.resize` letterbox path for
a PyTorch-on-CUDA implementation. Default is `false`.

### Decide whether to enable

```bash
python -m tools.benchmarks.benchmark_preprocess
```

The benchmark prints CPU and GPU p50/p95/p99 letterbox timings and a
verdict line. **If p50 speedup is below 1.2×, leave the flag off** —
the H2D transfer cost won't pay back the kernel speedup, and the GPU
path also adds a sync point that can interact poorly with the TensorRT
stream.

These utility timings exclude the live capture path's device-to-host result
copy. Confirm full-pipeline percentiles with the playback benchmark before
enabling GPU preprocessing on the rig.

The GPU path tends to win on:
- Large source frames (4K capture downscaled to 640×640)
- Hosts with weak CPUs but capable GPUs

It tends to lose on:
- Source already close to the target size (1080p → 640)
- Hosts where the CPU letterbox is already <1 ms

### Enable

```yaml
runtime:
  gpu_preprocess: true
```

Restart the pipeline. There is no live-effect change without the restart
because the flag is read once at `CaptureProcess` construction.

### Reverting

Set `gpu_preprocess: false` and restart.

---

## 3. ESP32 firmware lead compensation (separate from PC lead)

Firmware lead compensation is disabled by `LEAD_COMP_ENABLED` in
`firmware/esp32s3_gimbal/include/config.h`. The optional stage in
`control_task.c` filters estimated angular acceleration with `LEAD_COMP_ALPHA`
and applies `LEAD_COMP_GAIN` as a feedforward gain. Evaluate host smoothing
and lead on the rig before enabling the firmware stage. Rebuild, flash and
measure the combined response, including jitter and overshoot.

---

## Quick-reference: where each tunable lives

| What | Where | Checked-in config / dataclass default |
|---|---|---|
| PC-side lead time | `gimbal.predictive_lead_s` (config.yaml) | 0.035 s / 0 s |
| PC-side lead mode | `gimbal.predictive_lead_mode` | fixed |
| Measured-host lead horizon cap | `gimbal.predictive_lead_max_s` | 0.1 s |
| Detector stride | `tracking.inference_schedule.detector_locked_stride` | 1 |
| Prediction angular bound | `tracking.inference_schedule.prediction_max_uncertainty_deg` | 1.0 degree |
| PC-side velocity smoother enable | `servo_control.velocity_smoother_enabled` | true / false |
| PC-side smoother alpha | `servo_control.velocity_smoother_alpha` | 0.45 / 0.4 |
| PC-side smoother deadband | `servo_control.velocity_smoother_deadband_dps` | 6.0 / 5.0 dps |
| PC-side smoother slew cap | `servo_control.velocity_smoother_slew_dps_per_s` | 1800.0 / 0.0 dps/s (0 disables the cap) |
| GPU letterbox | `runtime.gpu_preprocess` | false |
| Firmware lead | `LEAD_COMP_ENABLED` in `firmware/esp32s3_gimbal/include/config.h` | disabled |

These values preserve the existing local tuning; they are not universal hardware
recommendations. Restart after changing configuration. Quality-bit semantics and
firmware filtering have changed, so re-characterize control behavior before
deploying this upgrade to actuators.
