//! Closed-loop simulator: a moving target, a camera on a servo gimbal, the
//! whole `TrackerCore`, and a plant that behaves like the firmware plus real
//! servos. It measures what "perfect aim" means: the angle between where the
//! camera points and where the target really is, sampled every millisecond.
//!
//! The plant is deliberately *not* the tracker's own gimbal model: its dead time
//! and lag are set differently, so prediction has to cope with model error.
//! Numbers from this are simulation results, not hardware measurements.

use crate::camera::CameraModel;
use crate::pipeline::{TrackerConfig, TrackerCore};
use crate::pose::{aim_point, PoseSchema, PostprocessConfig};
use crate::types::{Detection, FrameTiming};

/// Target motion in the gimbal base frame (degrees).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scenario {
    /// Walking past at a few metres: pan 25 deg sine at 0.25 Hz (peak 39 deg/s).
    Walk,
    /// Side-to-side sprint: triangle wave +-30 deg at 90 deg/s, hard reversals.
    Zigzag,
    /// Still, then a 0.5 s burst at 120 deg/s (consumer gimbal top speed), then still.
    Dash,
}

impl Scenario {
    pub const ALL: [Scenario; 3] = [Scenario::Walk, Scenario::Zigzag, Scenario::Dash];

    pub fn name(self) -> &'static str {
        match self {
            Scenario::Walk => "walk",
            Scenario::Zigzag => "zigzag",
            Scenario::Dash => "dash",
        }
    }

    /// Target direction (pan, tilt) in degrees at time `t` seconds.
    pub fn target_deg(self, t: f64) -> (f64, f64) {
        use core::f64::consts::TAU;
        match self {
            Scenario::Walk => (25.0 * (TAU * 0.25 * t).sin(), 5.0 * (TAU * 0.4 * t).sin()),
            Scenario::Zigzag => {
                // period 4 * 30 / 90 = 1.333 s
                let period = 4.0 * 30.0 / 90.0;
                let ph = (t / period).fract();
                let tri = if ph < 0.25 {
                    ph * 4.0
                } else if ph < 0.75 {
                    2.0 - ph * 4.0
                } else {
                    ph * 4.0 - 4.0
                };
                (30.0 * tri, 3.0 * (TAU * 0.5 * t).sin())
            }
            Scenario::Dash => {
                let start = 3.0;
                let p = if t < start {
                    -30.0
                } else if t < start + 0.5 {
                    -30.0 + 120.0 * (t - start)
                } else {
                    30.0
                };
                (p, 0.0)
            }
        }
    }
}

/// The real hardware in the loop (not what the tracker believes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantConfig {
    /// Exposure-middle to packet send: phone capture + transport + inference + core.
    pub pipeline_latency_s: f64,
    /// Packet send to firmware receive (USB CDC full speed).
    pub link_s: f64,
    /// Firmware loop + PWM frame + servo electronics before motion starts.
    pub servo_dead_s: f64,
    /// Servo first-order time constant (plus firmware smoothing).
    pub servo_tau_s: f64,
    /// Servo slew limit (deg/s).
    pub servo_max_dps: f64,
    /// Firmware velocity extrapolation cap (s).
    pub firmware_extrap_cap_s: f64,
    pub fps: f64,
    /// Keypoint pixel noise (1 sigma).
    pub keypoint_noise_px: f64,
    /// Probability a frame has no detection of the target.
    pub miss_prob: f64,
    /// A full occlusion: (start s, length s).
    pub occlusion: Option<(f64, f64)>,
    pub duration_s: f64,
    /// The target first appears (the gimbal sits still before, as at start-up).
    pub appear_s: f64,
    /// Ignore the first part (acquisition) in the statistics.
    pub settle_s: f64,
    pub seed: u64,
    /// Phone gyro riding on the gimbal (`TAFFIMU1`), if used.
    pub gyro: Option<GyroSim>,
}

/// Gyro stream model: rate, white noise, constant bias, delivery delay.
/// Defaults follow Android `TYPE_GYROSCOPE` (bias-calibrated by the OS),
/// which is what the TaffCam app streams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GyroSim {
    pub rate_hz: f64,
    pub noise_dps: f64,
    pub bias_dps: f64,
    pub latency_s: f64,
}

impl Default for GyroSim {
    fn default() -> Self {
        Self { rate_hz: 200.0, noise_dps: 0.3, bias_dps: 0.05, latency_s: 0.005 }
    }
}

impl Default for PlantConfig {
    fn default() -> Self {
        Self {
            pipeline_latency_s: 0.030,
            link_s: 0.001,
            servo_dead_s: 0.015,
            servo_tau_s: 0.045,
            servo_max_dps: 400.0,
            firmware_extrap_cap_s: 0.1,
            fps: 60.0,
            keypoint_noise_px: 1.5,
            miss_prob: 0.05,
            occlusion: Some((6.0, 0.25)),
            duration_s: 10.0,
            appear_s: 0.5,
            settle_s: 1.5,
            seed: 7,
            gyro: None,
        }
    }
}

/// Aim error statistics in degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SimStats {
    pub rms_deg: f64,
    pub p95_deg: f64,
    pub max_deg: f64,
    /// Share of time the camera points within 1 deg of the target.
    pub within_1deg: f64,
    /// Share of time within 3 deg (about a face's width at 3 m).
    pub within_3deg: f64,
    /// RMS error of the tracker's own estimate of where the camera pointed at
    /// each exposure (servo model, plus gyro when fed).
    pub gimbal_est_rms_deg: f64,
}

struct Rng(u64);
impl Rng {
    fn next_f64(&mut self) -> f64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn gauss(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
}

/// COCO-17 person whose nose sits at (0, 0); shifted later.
fn template() -> Detection {
    person_at(0.0, 0.0)
}

/// A synthetic COCO-17 person detection with the nose at `(x, y)` pixels.
/// Used by the simulator and by the host binary's synthetic test source.
pub fn person_at(x: f32, y: f32) -> Detection {
    let mut d = Detection::new([-60.0, -40.0, 60.0, 260.0], 0.9);
    let offs: [(f32, f32); 17] = [
        (0.0, 0.0),
        (-8.0, -6.0),
        (8.0, -6.0),
        (-16.0, -2.0),
        (16.0, -2.0),
        (-30.0, 40.0),
        (30.0, 40.0),
        (-40.0, 90.0),
        (40.0, 90.0),
        (-42.0, 140.0),
        (42.0, 140.0),
        (-20.0, 150.0),
        (20.0, 150.0),
        (-22.0, 200.0),
        (22.0, 200.0),
        (-22.0, 250.0),
        (22.0, 250.0),
    ];
    for (i, (dx, dy)) in offs.iter().enumerate() {
        d.keypoints[i] = [*dx + x, *dy + y, 0.85];
    }
    d.bbox = [d.bbox[0] + x, d.bbox[1] + y, d.bbox[2] + x, d.bbox[3] + y];
    d.num_keypoints = 17;
    d
}

/// Servo plant integrated at 1 ms.
struct Plant {
    cfg: PlantConfig,
    // received commands (t_rx_s, pan, tilt, pan_vel, tilt_vel) in deg
    pending: Vec<(f64, f64, f64, f64, f64)>,
    active: Option<(f64, f64, f64, f64, f64)>,
    // firmware target history for the dead time, 1 ms steps
    target_hist: Vec<(f64, f64)>,
    pan: f64,
    tilt: f64,
}

impl Plant {
    fn new(cfg: PlantConfig) -> Self {
        Self { cfg, pending: Vec::new(), active: None, target_hist: Vec::new(), pan: 0.0, tilt: 0.0 }
    }

    fn send(&mut self, t_send: f64, pan: f64, tilt: f64, vp: f64, vt: f64) {
        self.pending.push((t_send + self.cfg.link_s, pan, tilt, vp, vt));
    }

    fn step_1ms(&mut self, t: f64) {
        let dt = 1e-3;
        // deliver packets
        while let Some(&c) = self.pending.first() {
            if c.0 <= t {
                self.active = Some(c);
                self.pending.remove(0);
            } else {
                break;
            }
        }
        let tgt = match self.active {
            Some((trx, p, ti, vp, vt)) => {
                let e = (t - trx).clamp(0.0, self.cfg.firmware_extrap_cap_s);
                (p + vp * e, ti + vt * e)
            }
            None => (self.pan, self.tilt),
        };
        self.target_hist.push(tgt);
        let lag = (self.cfg.servo_dead_s / dt).round() as usize;
        let n = self.target_hist.len();
        let delayed = if n > lag { self.target_hist[n - 1 - lag] } else { (0.0, 0.0) };
        let a = dt / self.cfg.servo_tau_s;
        let max_step = self.cfg.servo_max_dps * dt;
        let dp = (a * (delayed.0 - self.pan)).clamp(-max_step, max_step);
        let dtl = (a * (delayed.1 - self.tilt)).clamp(-max_step, max_step);
        self.pan += dp;
        self.tilt += dtl;
    }
}

/// Run one scenario through the full tracker. Returns aim error stats.
pub fn run(scenario: Scenario, plant_cfg: PlantConfig, tracker_cfg: TrackerConfig) -> SimStats {
    let cam = CameraModel::from_hfov(1280, 720, 70.0);
    let mut core = TrackerCore::new(tracker_cfg, cam);
    let mut plant = Plant::new(plant_cfg);
    let mut rng = Rng(plant_cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);

    // Offset from nose to the computed aim point for the template, so the
    // synthetic aim point lands exactly on the target direction.
    let tmpl = template();
    let schema = PoseSchema::human();
    let a0 = aim_point(&tmpl, &schema, None, &PostprocessConfig::default());

    let frame_dt = 1.0 / plant_cfg.fps;
    let mut next_frame = 0.0;
    // frames waiting for their send time: (send_t, exposure_t, detection or none)
    let mut inflight: Vec<(f64, f64, Option<Detection>)> = Vec::new();
    let mut errs: Vec<f64> = Vec::with_capacity((plant_cfg.duration_s * 1000.0) as usize);
    let ns = |t: f64| (t * 1e9).round() as i64;

    let steps = (plant_cfg.duration_s * 1000.0) as usize;
    let mut gyro_q: Vec<(f64, f64, f64, f64)> = Vec::new(); // arrival, sample t, rates (deg/s)
    let mut next_gyro = 0.0;
    let mut prev = (plant.pan, plant.tilt);
    let mut plant_hist: Vec<(f64, f64)> = Vec::with_capacity(steps);
    let mut gimbal_err2 = (0.0f64, 0usize);
    for k in 0..steps {
        let t = k as f64 * 1e-3;
        if let Some(g) = plant_cfg.gyro {
            let rate = ((plant.pan - prev.0) / 1e-3, (plant.tilt - prev.1) / 1e-3);
            if t + 1e-9 >= next_gyro {
                next_gyro += 1.0 / g.rate_hz;
                gyro_q.push((
                    t + g.latency_s,
                    t,
                    rate.0 + g.bias_dps + rng.gauss() * g.noise_dps,
                    rate.1 - g.bias_dps + rng.gauss() * g.noise_dps,
                ));
            }
            while gyro_q.first().is_some_and(|s| s.0 <= t + 1e-9) {
                let (_, ts, rp, rt) = gyro_q.remove(0);
                core.on_gyro(ns(ts), rp.to_radians(), rt.to_radians());
            }
        }
        prev = (plant.pan, plant.tilt);
        // camera exposure (mid) at frame times; detection built from the TRUE
        // gimbal pose at that instant
        if t + 1e-9 >= next_frame {
            next_frame += frame_dt;
            let (tp, tt) = scenario.target_deg(t);
            let rel = ((tp - plant.pan).to_radians(), (tt - plant.tilt).to_radians());
            let (u, v) = cam.angle_to_pixel(rel.0, rel.1);
            let occluded = plant_cfg.occlusion.is_some_and(|(s, l)| t >= s && t < s + l);
            let in_frame = u > 20.0 && u < cam.width - 20.0 && v > 20.0 && v < cam.height - 20.0;
            let det =
                if t < plant_cfg.appear_s || occluded || !in_frame || rng.next_f64() < plant_cfg.miss_prob {
                    None
                } else {
                    let mut d = tmpl;
                    let ox = (u as f32) - a0.x;
                    let oy = (v as f32) - a0.y;
                    for b in 0..4 {
                        d.bbox[b] += if b % 2 == 0 { ox } else { oy } + (rng.gauss() * 2.0) as f32;
                    }
                    for kp in d.keypoints[..d.num_keypoints].iter_mut() {
                        kp[0] += ox + (rng.gauss() * plant_cfg.keypoint_noise_px) as f32;
                        kp[1] += oy + (rng.gauss() * plant_cfg.keypoint_noise_px) as f32;
                    }
                    Some(d)
                };
            inflight.push((t + plant_cfg.pipeline_latency_s, t, det));
        }
        // frames whose processing finishes now
        while inflight.first().is_some_and(|f| f.0 <= t + 1e-9) {
            let (send, exp, det) = inflight.remove(0);
            if exp >= plant_cfg.settle_s {
                let k = (exp * 1000.0).round() as usize;
                if let Some(&(tp, tt)) = plant_hist.get(k) {
                    let (ep, et) = core.gimbal_angle_deg_at(ns(exp));
                    gimbal_err2.0 += (ep - tp).powi(2) + (et - tt).powi(2);
                    gimbal_err2.1 += 1;
                }
            }
            let dets: &[Detection] = match &det {
                Some(d) => core::slice::from_ref(d),
                None => &[],
            };
            let out =
                core.step(dets, FrameTiming { exposure_mid_ns: ns(exp), received_ns: ns(send) }, ns(send));
            if std::env::var_os("TAFF_SIM_TRACE").is_some() {
                let (tp, tt) = scenario.target_deg(exp);
                eprintln!(
                    "t={send:.3} exp={exp:.3} tgt=({tp:.2},{tt:.2}) plant=({:.2},{:.2}) cmd=({:.2},{:.2}) v=({:.1},{:.1}) {:?} {:?} {:?} h={:.3} ag={:.2} det={:?} box={:?}",
                    plant.pan, plant.tilt, out.pan_deg, out.tilt_deg, out.pan_vel_dps, out.tilt_vel_dps, out.phase, out.event, out.imm, out.horizon_s, out.agility,
                    det.as_ref().map(|d| ((d.bbox[0] + d.bbox[2]) * 0.5, (d.bbox[1] + d.bbox[3]) * 0.5)),
                    core.subject_box().map(|b| ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5))
                );
            }
            plant.send(send, out.pan_deg, out.tilt_deg, out.pan_vel_dps, out.tilt_vel_dps);
        }
        plant_hist.push((plant.pan, plant.tilt));
        plant.step_1ms(t);
        if t >= plant_cfg.settle_s {
            let (tp, tt) = scenario.target_deg(t);
            errs.push((tp - plant.pan).hypot(tt - plant.tilt));
        }
    }

    let n = errs.len().max(1) as f64;
    let rms = (errs.iter().map(|e| e * e).sum::<f64>() / n).sqrt();
    let within = |th: f64| errs.iter().filter(|&&e| e <= th).count() as f64 / n;
    let (w1, w3) = (within(1.0), within(3.0));
    let max = errs.iter().cloned().fold(0.0, f64::max);
    errs.sort_unstable_by(|a, b| a.total_cmp(b));
    let p95 = errs.get(((errs.len() as f64) * 0.95) as usize).copied().unwrap_or(0.0);
    SimStats {
        rms_deg: rms,
        p95_deg: p95,
        max_deg: max,
        within_1deg: w1,
        within_3deg: w3,
        gimbal_est_rms_deg: (gimbal_err2.0 / gimbal_err2.1.max(1) as f64).sqrt(),
    }
}

/// Tracker settings with lead prediction switched off (command = estimate at
/// exposure time), to measure what prediction buys.
pub fn no_lead(mut cfg: TrackerConfig) -> TrackerConfig {
    cfg.output.actuation_lead_s = 0.0;
    cfg.output.lead_max_s = 0.0;
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_ctl::AutoCtlConfig;

    #[test]
    fn delayed_camera_and_slow_servo_settle_after_a_dash() {
        let cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
        for seed in [7, 28, 42] {
            let plant = PlantConfig {
                pipeline_latency_s: 0.070,
                servo_tau_s: 0.100,
                fps: 30.,
                settle_s: 7.,
                seed,
                ..Default::default()
            };
            let hold = run(Scenario::Dash, plant, cfg.clone());
            assert!(hold.p95_deg < 0.5, "seed {seed}: {hold:?}");
        }
    }

    #[test]
    fn host_controller_reduces_framing_error_with_misses_and_occlusion() {
        let cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
        for fps in [30., 60.] {
            for scenario in Scenario::ALL {
                let plant = PlantConfig { fps, ..Default::default() };
                let feedback = run(scenario, plant, no_lead(cfg.clone()));
                let projected = run(scenario, plant, cfg.clone());
                assert!(
                    projected.rms_deg < feedback.rms_deg && projected.p95_deg < feedback.p95_deg,
                    "{fps} Hz {scenario:?}: {projected:?} vs {feedback:?}"
                );
            }
        }
        // Final three seconds of Dash are a stationary hold at +30 degrees.
        let hold = run(Scenario::Dash, PlantConfig { settle_s: 7., ..Default::default() }, cfg);
        assert!(hold.p95_deg < 0.25, "{hold:?}");
    }
}
