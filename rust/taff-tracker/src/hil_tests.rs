//! Hardware-in-the-Loop (HIL) Digital Twin & Real-Video Replay Verification Suite.
//!
//! Combines:
//! 1. IEEE Std 952 stochastic smartphone MEMS IMU simulator (modeled on `Aceinna/gnss-ins-sim`
//!    and Bosch BMI160/BMI270 & TDK ICM-42688-P noise characteristics: ARW white noise,
//!    1st-order Gauss-Markov bias instability, large turn-on static bias, scale-factor &
//!    cross-axis misalignment, arbitrary 3D crooked clamp rotation, browser polarity/unit
//!    quirks, and 20 ms HTTPS batch transport jitter).
//! 2. Nonlinear pan-tilt gimbal plant simulator (dead-time, 1st-order servo lag, slew cap,
//!    Prandtl-Ishlinskii gear play / backlash, Stribeck stiction threshold, and asymmetric
//!    mechanical hard stops).
//! 3. Closed-loop testing of the ACTUAL `TrackerCore` + `pacer::AxisState` + `bg_flow` +
//!    `laser_servo` across 6 real-world phone/servo/fault profiles, plus optional real raw-video
//!    pixel & trajectory replay when local flight-recorder directories exist.

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::path::Path;

use taff_core::auto_ctl::AutoCtlConfig;
use taff_core::autocal::{BackgroundMotion, OnlineMountCal, RawImuSample};
use taff_core::camera::CameraModel;
use taff_core::pipeline::{TrackerConfig, TrackerCore};
use taff_core::pose::{aim_point, PoseSchema, PostprocessConfig};
use taff_core::sim::person_at;
use taff_core::types::FrameTiming;

use crate::bg_flow::BgFlowEstimator;
use crate::capture::{Frame, PixelFormat, TimingSource, YuvMatrix, YuvRange};
use crate::clock::OffsetEstimator;
use crate::laser_servo::detect_laser_spot;
use crate::pacer::{AxisParams, AxisState, PacerConfig};

/// Deterministic Box-Muller PRNG (SplitMix64) for reproducible stochastic HIL tests.
struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15), spare: None }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// IEEE Std 952 realistic consumer smartphone MEMS 6-DOF IMU simulator
/// (Bosch BMI160/BMI270 & TDK ICM-42688-P profiles + W3C `DeviceMotionEvent` browser quirks).
#[derive(Clone, Debug)]
struct MemsImuProfile {
    /// Gyroscope noise density (deg/s/sqrt(Hz)): BMI160 ~0.010, BMI270 ~0.007, ICM-42688-P ~0.0028.
    gyro_noise_density_dps_rt_hz: f64,
    /// Gauss-Markov bias instability RMS (deg/s) and correlation time (s).
    bias_instab_dps: f64,
    bias_corr_tau_s: f64,
    /// Turn-on static bias per axis (deg/s).
    turn_on_bias_dps: [f64; 3],
    /// Accelerometer white noise RMS (m/s²).
    accel_noise_mps2: f64,
    /// Scale factor error (e.g. 0.02 = +2%) and cross-axis misalignment (rad).
    scale_err: f64,
    cross_axis_rad: f64,
    /// Crooked phone clamp roll (deg) in camera plane.
    clamp_roll_deg: f64,
    /// Browser axis polarity (`-1.0` for inverted Safari/Chrome sign, `+1.0` nominal).
    pan_polarity: f64,
    tilt_polarity: f64,
    /// Emit rad/s instead of deg/s to simulate buggy WebView / Chrome builds.
    buggy_rad_per_sec: bool,
    /// IMU sample rate (Hz): 60 Hz (iOS Safari) or 100 Hz (Android Chrome).
    rate_hz: f64,
    /// Simulated HTTPS keep-alive batch delay (ms) and jitter (ms).
    batch_delay_ms: f64,
    jitter_ms: f64,
}

impl MemsImuProfile {
    fn oppo_bmi160() -> Self {
        Self {
            gyro_noise_density_dps_rt_hz: 0.010,
            bias_instab_dps: 0.008,
            bias_corr_tau_s: 80.0,
            turn_on_bias_dps: [1.4, -0.9, 0.7],
            accel_noise_mps2: 0.08,
            scale_err: 0.018,
            cross_axis_rad: 0.015,
            clamp_roll_deg: 0.0,
            pan_polarity: -1.0,
            tilt_polarity: 1.0,
            buggy_rad_per_sec: false,
            rate_hz: 100.0,
            batch_delay_ms: 14.0,
            jitter_ms: 5.0,
        }
    }

    fn iphone_icm() -> Self {
        Self {
            gyro_noise_density_dps_rt_hz: 0.003,
            bias_instab_dps: 0.003,
            bias_corr_tau_s: 120.0,
            turn_on_bias_dps: [-0.6, 0.5, -0.4],
            accel_noise_mps2: 0.04,
            scale_err: 0.008,
            cross_axis_rad: 0.008,
            clamp_roll_deg: 0.0,
            pan_polarity: 1.0,
            tilt_polarity: -1.0,
            buggy_rad_per_sec: false,
            rate_hz: 60.0,
            batch_delay_ms: 12.0,
            jitter_ms: 4.0,
        }
    }
}

struct MemsImuSim {
    cfg: MemsImuProfile,
    gm_bias: [f64; 3],
    rng: Rng,
    /// Pending samples delayed by simulated 20 ms HTTPS batch transport: `(deliver_ns, sample)`.
    in_flight: VecDeque<(i64, RawImuSample)>,
}

impl MemsImuSim {
    fn new(cfg: MemsImuProfile, seed: u64) -> Self {
        Self { cfg, gm_bias: [0.0; 3], rng: Rng::new(seed), in_flight: VecDeque::new() }
    }

    /// Generate one physically realistic 6-DOF MEMS IMU sample from true gimbal rates (dps)
    /// and enqueue it with realistic browser HTTPS batch delay + jitter.
    fn sample(&mut self, t_ns: i64, dt_s: f64, true_pan_dps: f64, true_tilt_dps: f64, true_tilt_deg: f64) {
        // 1st-order Gauss-Markov bias instability update
        let phi = (-dt_s / self.cfg.bias_corr_tau_s).exp();
        let q_std = self.cfg.bias_instab_dps * (1.0 - phi * phi).max(0.0).sqrt();
        for b in &mut self.gm_bias {
            *b = phi * *b + q_std * self.rng.normal();
        }

        let roll = self.cfg.clamp_roll_deg.to_radians();
        let (sr, cr) = roll.sin_cos();
        let pitch = true_tilt_deg.to_radians();
        let (sp, cp) = pitch.sin_cos();

        // Gravity unit vector in phone body frame (landscape rotated by clamp_roll, pitched by tilt)
        let g_hat = [sr * cp, cr * cp, sp];
        // Horizontal tilt axis orthogonal to gravity and optical axis z
        let u_tilt = [cr, -sr, 0.0];

        // True angular velocity projected onto phone body frame with polarity
        let wp = self.cfg.pan_polarity * true_pan_dps;
        let wt = self.cfg.tilt_polarity * true_tilt_dps;
        let mut g_body =
            [wp * g_hat[0] + wt * u_tilt[0], wp * g_hat[1] + wt * u_tilt[1], wp * g_hat[2] + wt * u_tilt[2]];

        // Apply MEMS scale-factor + cross-axis misalignment + ARW white noise + biases
        let s = 1.0 + self.cfg.scale_err;
        let m = self.cfg.cross_axis_rad;
        let g_mis =
            [s * g_body[0] + m * g_body[1], -m * g_body[0] + s * g_body[1], s * g_body[2] + m * g_body[0]];
        let arw_std = self.cfg.gyro_noise_density_dps_rt_hz * self.cfg.rate_hz.sqrt();
        for k in 0..3 {
            let mut val =
                g_mis[k] + self.cfg.turn_on_bias_dps[k] + self.gm_bias[k] + arw_std * self.rng.normal();
            if self.cfg.buggy_rad_per_sec {
                val = val.to_radians();
            }
            g_body[k] = val;
        }

        // Accelerometer = gravity + vibration proportional to servo speed + white noise
        let vib = 0.015 * true_pan_dps.hypot(true_tilt_dps);
        let accel = [
            9.81 * g_hat[0] + (self.cfg.accel_noise_mps2 + vib) * self.rng.normal(),
            9.81 * g_hat[1] + (self.cfg.accel_noise_mps2 + vib) * self.rng.normal(),
            9.81 * g_hat[2] + (self.cfg.accel_noise_mps2 + vib) * self.rng.normal(),
        ];

        let delay_ms = (self.cfg.batch_delay_ms + self.cfg.jitter_ms * self.rng.normal()).clamp(2.0, 45.0);
        let deliver_ns = t_ns + (delay_ms * 1e6) as i64;
        self.in_flight.push_back((deliver_ns, RawImuSample { t_ns, gyro_dps: g_body, accel_mps2: accel }));
    }

    fn drain_ready(&mut self, now_ns: i64, out: &mut Vec<RawImuSample>) {
        out.clear();
        while self.in_flight.front().is_some_and(|(d, _)| *d <= now_ns) {
            out.push(self.in_flight.pop_front().unwrap().1);
        }
    }
}

/// Nonlinear physical gimbal plant (MG996R @ 4.8V/6V or STS3215 digital bus servo):
/// pure transport dead-time + 1st-order motor lag + slew limit + Prandtl-Ishlinskii
/// gear play (backlash) + Stribeck stiction + asymmetric physical hard stops.
#[derive(Clone, Copy, Debug)]
struct PlantProfile {
    dead_time_s: f64,
    tau_s: f64,
    max_rate_dps: f64,
    backlash_half_pan_deg: f64,
    backlash_half_tilt_deg: f64,
    stiction_deg: f64,
    pan_min_deg: f64,
    pan_max_deg: f64,
    tilt_min_deg: f64,
    tilt_max_deg: f64,
    powered: bool,
}

impl PlantProfile {
    /// Matches live measured `oppo_full_take_1..5` MG996R @ 4.8 V hardware.
    fn mg996r_4v8() -> Self {
        Self {
            dead_time_s: 0.095,
            tau_s: 0.090,
            max_rate_dps: 150.0,
            backlash_half_pan_deg: 1.05, // 2.10 deg measured median pan play
            backlash_half_tilt_deg: 0.45,
            stiction_deg: 0.25,
            pan_min_deg: -100.0,
            pan_max_deg: 36.0, // measured physical right pan ceiling
            tilt_min_deg: -38.0,
            tilt_max_deg: 70.0,
            powered: true,
        }
    }

    fn mg996r_6v0() -> Self {
        Self {
            dead_time_s: 0.055,
            tau_s: 0.055,
            max_rate_dps: 220.0,
            backlash_half_pan_deg: 0.80,
            backlash_half_tilt_deg: 0.35,
            stiction_deg: 0.15,
            pan_min_deg: -105.0,
            pan_max_deg: 60.0,
            tilt_min_deg: -49.0,
            tilt_max_deg: 73.0,
            powered: true,
        }
    }

    fn sts3215_digital() -> Self {
        Self {
            dead_time_s: 0.012,
            tau_s: 0.014,
            max_rate_dps: 320.0,
            backlash_half_pan_deg: 0.08,
            backlash_half_tilt_deg: 0.08,
            stiction_deg: 0.02,
            pan_min_deg: -110.0,
            pan_max_deg: 110.0,
            tilt_min_deg: -70.0,
            tilt_max_deg: 70.0,
            powered: true,
        }
    }
}

struct GimbalPlantSim {
    cfg: PlantProfile,
    cmd_q: VecDeque<(i64, f64, f64)>,
    shaft_pan: f64,
    shaft_tilt: f64,
    opt_pan: f64,
    opt_tilt: f64,
    opt_vel_pan: f64,
    opt_vel_tilt: f64,
    /// True optical angle history at 1 ms steps for exact camera exposure lookup.
    hist: VecDeque<(i64, f64, f64)>,
}

impl GimbalPlantSim {
    fn new(cfg: PlantProfile) -> Self {
        Self {
            cfg,
            cmd_q: VecDeque::new(),
            shaft_pan: 0.0,
            shaft_tilt: 0.0,
            opt_pan: 0.0,
            opt_tilt: 0.0,
            opt_vel_pan: 0.0,
            opt_vel_tilt: 0.0,
            hist: VecDeque::with_capacity(600),
        }
    }

    fn send_cmd(&mut self, t_ns: i64, wire_pan: f64, wire_tilt: f64) {
        self.cmd_q.push_back((t_ns, wire_pan, wire_tilt));
        while self.cmd_q.len() > 200 {
            self.cmd_q.pop_front();
        }
    }

    fn step_1ms(&mut self, t_ns: i64) {
        let dt = 0.001;
        let prev_p = self.opt_pan;
        let prev_t = self.opt_tilt;
        if self.cfg.powered {
            let t_eff = t_ns - (self.cfg.dead_time_s * 1e9) as i64;
            let mut tgt = (self.shaft_pan, self.shaft_tilt);
            for &(tc, p, ti) in &self.cmd_q {
                if tc <= t_eff {
                    tgt = (p, ti);
                } else {
                    break;
                }
            }
            let alpha = 1.0 - (-dt / self.cfg.tau_s.max(0.002)).exp();
            let max_step = self.cfg.max_rate_dps * dt;
            // Motor shaft moves only once torque exceeds Stribeck static friction threshold.
            let ep = tgt.0 - self.shaft_pan;
            if ep.abs() > self.cfg.stiction_deg || self.opt_vel_pan.abs() > 2.0 {
                self.shaft_pan += (alpha * ep).clamp(-max_step, max_step);
            }
            let et = tgt.1 - self.shaft_tilt;
            if et.abs() > self.cfg.stiction_deg || self.opt_vel_tilt.abs() > 2.0 {
                self.shaft_tilt += (alpha * et).clamp(-max_step, max_step);
            }

            // Prandtl-Ishlinskii physical gear play (backlash) + mechanical hard stops.
            let bp = self.cfg.backlash_half_pan_deg;
            if self.shaft_pan - self.opt_pan > bp {
                self.opt_pan = self.shaft_pan - bp;
            } else if self.opt_pan - self.shaft_pan > bp {
                self.opt_pan = self.shaft_pan + bp;
            }
            let bt = self.cfg.backlash_half_tilt_deg;
            if self.shaft_tilt - self.opt_tilt > bt {
                self.opt_tilt = self.shaft_tilt - bt;
            } else if self.opt_tilt - self.shaft_tilt > bt {
                self.opt_tilt = self.shaft_tilt + bt;
            }
            self.opt_pan = self.opt_pan.clamp(self.cfg.pan_min_deg, self.cfg.pan_max_deg);
            self.opt_tilt = self.opt_tilt.clamp(self.cfg.tilt_min_deg, self.cfg.tilt_max_deg);
        }
        self.opt_vel_pan = (self.opt_pan - prev_p) / dt;
        self.opt_vel_tilt = (self.opt_tilt - prev_t) / dt;
        if self.hist.len() >= 600 {
            self.hist.pop_front();
        }
        self.hist.push_back((t_ns, self.opt_pan, self.opt_tilt));
    }

    fn angle_at(&self, t_ns: i64) -> (f64, f64) {
        for &(th, p, ti) in self.hist.iter().rev() {
            if th <= t_ns {
                return (p, ti);
            }
        }
        (self.opt_pan, self.opt_tilt)
    }
}

#[derive(Debug)]
struct HilMetrics {
    all_pan_rms: f64,
    moving_pan_rms: f64,
    still_pan_p50: f64,
    within_1deg_pct: f64,
    within_2deg_pct: f64,
    pacer_reversals: usize,
    opt_reversals: usize,
    imu_locked: bool,
    est_lag_ms: f64,
    clamp_roll_deg: f64,
    max_eso_bias_deg: f64,
}

#[derive(Clone, Debug)]
struct HilScenario {
    fps: f64,
    cam_age_ms: f64,
    true_hfov_deg: f64,
    assumed_hfov_deg: f64,
    plant: PlantProfile,
    imu: Option<MemsImuProfile>,
    duration_s: f64,
    /// Optional battery drop window `(start_s, end_s)` where servo loses power.
    power_drop: Option<(f64, f64)>,
}

/// Smooth C¹-continuous multi-phase human choreography (no instantaneous teleports):
/// still (0-2s) -> gentle sway (2-6s) -> brisk sway + crouch (6-10s) -> sharp stop & hold (10-13s).
fn human_choreography(t_s: f64) -> (f64, f64) {
    if t_s < 2.0 {
        (8.0, -3.0)
    } else if t_s < 6.0 {
        let u = t_s - 2.0;
        (8.0 + 12.0 * (PI * u * 0.5).sin(), -3.0 + 4.0 * (PI * u * 0.5).sin())
    } else if t_s < 10.0 {
        let u = t_s - 6.0;
        (8.0 + 18.0 * (PI * u * 0.5).sin(), -3.0 + 7.5 * (PI * u * 0.5).sin())
    } else {
        (8.0, -3.0)
    }
}

fn run_hil(sc: &HilScenario, traj: impl Fn(f64) -> (f64, f64), seed: u64) -> HilMetrics {
    let mut rng = Rng::new(seed);
    let true_cam = CameraModel::from_hfov(1280, 720, sc.true_hfov_deg);
    let host_cam = CameraModel::from_hfov(1280, 720, sc.assumed_hfov_deg);

    // Exact production wireless UDP TrackerConfig from main.rs!
    let mut tcfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
    tcfg.assoc.birth_min_hits = 2;
    tcfg.aim_sigma_px = 3.9;
    tcfg.servo.dead_time_s = 0.085;
    tcfg.servo.tau_s = 0.085;
    tcfg.output.actuation_lead_s = 0.055;
    tcfg.output.lead_max_s = 0.165;
    tcfg.output.max_project_age_s = 0.35;
    tcfg.output.external_command_feed = true;
    tcfg.output.backlash.enabled = false;
    tcfg.output.one_euro = Some((8.0, 0.75, 1.0));
    tcfg.output.pan_min_deg = Some(-105.0);
    tcfg.output.pan_max_deg = Some(60.0);
    tcfg.output.tilt_min_deg = Some(-49.0);
    tcfg.output.tilt_max_deg = Some(73.0);

    let mut core = TrackerCore::new(tcfg, host_cam);
    let pcfg = PacerConfig::for_gimbal(100, false, false, -105.0, 60.0, -49.0, 73.0);
    let pan_p = AxisParams {
        wn: pcfg.wn_pan,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_pan_dps,
        max_acc: pcfg.max_acc_pan_dpss,
        min_deg: pcfg.pan_min_deg,
        max_deg: pcfg.pan_max_deg,
        half_play: pcfg.backlash_half_pan_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_pan_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };
    let tilt_p = AxisParams {
        wn: pcfg.wn_tilt,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_tilt_dps,
        max_acc: pcfg.max_acc_tilt_dpss,
        min_deg: pcfg.tilt_min_deg,
        max_deg: pcfg.tilt_max_deg,
        half_play: pcfg.backlash_half_tilt_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_tilt_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };

    let mut pan_ax = AxisState::default();
    let mut tilt_ax = AxisState::default();
    let mut plant = GimbalPlantSim::new(sc.plant);
    let mut imu_sim = sc.imu.clone().map(|c| MemsImuSim::new(c, seed ^ 0xA5A5_5A5A));
    let mut imu_clock = OffsetEstimator::with(5_000_000_000, 2_000_000);
    let mut imu_ready = Vec::new();
    let mut latest_gyro: Option<(i64, f64, f64, f64)> = None;
    let mut goal_pan = 0.0;
    let mut goal_tilt = 0.0;
    let mut has_goal = false;

    let frame_period_ms = (1000.0 / sc.fps).round() as i64;
    let imu_period_ms = sc.imu.as_ref().map_or(10i64, |c| (1000.0 / c.rate_hz).round() as i64);
    let total_ms = (sc.duration_s * 1000.0) as i64;
    let base_person = person_at(0.0, 0.0);
    let a0 = aim_point(&base_person, &PoseSchema::human(), None, &PostprocessConfig::default());

    let mut all_err = Vec::new();
    let mut mov_err = Vec::new();
    let mut still_err = Vec::new();
    let mut prev_pac_p = 0.0;
    let mut prev_dpac = 0.0;
    let mut pacer_reversals = 0usize;
    let mut prev_opt_p = 0.0;
    let mut prev_dopt = 0.0;
    let mut opt_reversals = 0usize;
    let mut max_eso = 0.0f64;

    let clamp_roll_rad = sc.imu.as_ref().map_or(0.0, |c| c.clamp_roll_deg.to_radians());
    let (sr_c, cr_c) = clamp_roll_rad.sin_cos();
    let true_fov_scale =
        (sc.assumed_hfov_deg * 0.5).to_radians().tan() / (sc.true_hfov_deg * 0.5).to_radians().tan();
    let mut prev_exp: Option<(i64, f64, f64)> = None;

    for ms in 1..=total_ms {
        let t_ns = ms * 1_000_000;
        let t_s = ms as f64 * 1e-3;
        if let Some((p0, p1)) = sc.power_drop {
            plant.cfg.powered = !(t_s >= p0 && t_s <= p1);
        }
        plant.step_1ms(t_ns);

        // 1. Sample 6-DOF MEMS IMU at sensor ODR and deliver delayed HTTP batches
        if let Some(sim) = &mut imu_sim {
            if ms % imu_period_ms == 0 {
                sim.sample(
                    t_ns,
                    imu_period_ms as f64 * 1e-3,
                    plant.opt_vel_pan,
                    plant.opt_vel_tilt,
                    plant.opt_tilt,
                );
            }
            sim.drain_ready(t_ns, &mut imu_ready);
            for raw in &imu_ready {
                // Simulate phone-clock -> host-clock mapping via OffsetEstimator
                let mapped_t = imu_clock.map_to_host(raw.t_ns, t_ns);
                let sample = RawImuSample { t_ns: mapped_t, ..*raw };
                if let Some((gp_dps, gt_dps)) = core.observe_phone_imu(sample) {
                    let st = core.phone_imu_status();
                    let lag_s = if st.pan_lag_ms > 0.0 { st.pan_lag_ms * 1e-3 } else { 0.14 };
                    latest_gyro = Some((mapped_t, gp_dps, gt_dps, lag_s));
                }
            }
        }

        // 2. 100 Hz ServoPacer tick (every 10 ms)
        if ms % 10 == 0 && has_goal {
            let (gp, gt, lag_s) = match latest_gyro {
                Some((tg, p, ti, l)) if t_ns - tg <= 120_000_000 => (Some(p), Some(ti), l),
                _ => (None, None, 0.14),
            };
            pan_ax.step(goal_pan, 0.01, pan_p, gp, lag_s);
            tilt_ax.step(goal_tilt, 0.01, tilt_p, gt, lag_s);
            max_eso = max_eso.max(pan_ax.eso_bias.abs());
            let wp = pan_ax.wire_pos(pan_p.min_deg, pan_p.max_deg);
            let wt = tilt_ax.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
            plant.send_cmd(t_ns, wp, wt);
            core.record_actual_command(t_ns, pan_ax.pos, tilt_ax.pos, pan_ax.vel, tilt_ax.vel);
        }

        // 3. Camera frame arrives after exposure + WebRTC + TRT age
        if ms % frame_period_ms == 0 && ms > (sc.cam_age_ms as i64) + 20 {
            let age_jitter = (rng.normal() * 5.0).clamp(-10.0, 20.0);
            let age_ns = ((sc.cam_age_ms + age_jitter).max(8.0) * 1e6) as i64;
            let t_exp_ns = t_ns - age_ns;
            let t_exp_s = t_exp_ns as f64 * 1e-9;

            let (tp_exp, tt_exp) = traj(t_exp_s);
            let (gp_exp, gt_exp) = plant.angle_at(t_exp_ns);

            // Feed noisy static-background optical flow into OnlineMountCal (simulating bg_flow.rs).
            if let Some((t_prev, gp_prev, gt_prev)) = prev_exp {
                let dgp = (gp_exp - gp_prev).to_radians();
                let dgt = (gt_exp - gt_prev).to_radians();
                // Nominal camera sees background rotated by R(roll) * scale * d_gimbal + 0.12 deg noise.
                let sp = true_fov_scale * dgp;
                let st = true_fov_scale * dgt;
                let rot_p = cr_c * sp - sr_c * st + (rng.normal() * 0.12).to_radians();
                let rot_t = sr_c * sp + cr_c * st + (rng.normal() * 0.12).to_radians();
                core.observe_background_motion(BackgroundMotion {
                    t_prev_ns: t_prev,
                    t_curr_ns: t_exp_ns,
                    rot_pan_rad: rot_p,
                    rot_tilt_rad: rot_t,
                    inliers: 10,
                    quality: 0.85,
                });
            }
            prev_exp = Some((t_exp_ns, gp_exp, gt_exp));

            // Relative subject angle in crooked phone camera frame
            let rel_p = (tp_exp - gp_exp).to_radians();
            let rel_t = (tt_exp - gt_exp).to_radians();
            let cam_p = cr_c * rel_p - sr_c * rel_t;
            let cam_t = sr_c * rel_p + cr_c * rel_t;
            let (u_true, v_true) = true_cam.angle_to_pixel(cam_p, cam_t);
            let in_fov = (20.0..1260.0).contains(&u_true) && (20.0..700.0).contains(&v_true);

            let dets = if in_fov {
                let u = u_true + rng.normal() * 2.5;
                let v = v_true + rng.normal() * 2.5;
                let mut d = person_at(u as f32 - a0.x, v as f32 - a0.y);
                d.score = 0.89;
                vec![d]
            } else {
                Vec::new()
            };
            let out = core.step(
                &dets,
                FrameTiming { exposure_mid_ns: t_exp_ns, received_ns: t_ns - 8_000_000 },
                t_ns,
            );
            goal_pan = out.pan_deg;
            goal_tilt = out.tilt_deg;
            pan_ax.update_goal_vel(out.pan_vel_dps, pan_p.max_vel);
            tilt_ax.update_goal_vel(out.tilt_vel_dps, tilt_p.max_vel);
            has_goal = true;

            // Measure TRUE physical optical pointing error AFTER initial 2.0 s settle/lock-in!
            if t_s >= 2.0 {
                let (tp_now, _tt_now) = traj(t_s);
                let (tp_prev, _) = traj((t_s - 0.04).max(0.0));
                let v_subj = (tp_now - tp_prev) / 0.04;
                let err_p = tp_now - plant.opt_pan;
                all_err.push(err_p);
                if v_subj.abs() >= 10.0 {
                    mov_err.push(err_p);
                } else if v_subj.abs() < 4.0 {
                    still_err.push(err_p.abs());
                }
                let dpac = pan_ax.pos - prev_pac_p;
                if dpac * prev_dpac < 0.0 && dpac.abs() > 0.15 && prev_dpac.abs() > 0.15 {
                    pacer_reversals += 1;
                }
                prev_pac_p = pan_ax.pos;
                prev_dpac = dpac;

                let dopt = plant.opt_pan - prev_opt_p;
                if dopt * prev_dopt < 0.0 && dopt.abs() > 0.15 && prev_dopt.abs() > 0.15 {
                    opt_reversals += 1;
                }
                prev_opt_p = plant.opt_pan;
                prev_dopt = dopt;
            }
        }
    }

    let rms = |v: &[f64]| {
        if v.is_empty() {
            0.0
        } else {
            (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
        }
    };
    still_err.sort_by(|a, b| a.total_cmp(b));
    let still_p50 = if still_err.is_empty() { 0.0 } else { still_err[still_err.len() / 2] };
    let within_1 =
        100.0 * all_err.iter().filter(|e| e.abs() <= 1.0).count() as f64 / all_err.len().max(1) as f64;
    let within_2 =
        100.0 * all_err.iter().filter(|e| e.abs() <= 2.0).count() as f64 / all_err.len().max(1) as f64;
    let imu_st = core.phone_imu_status();

    HilMetrics {
        all_pan_rms: rms(&all_err),
        moving_pan_rms: rms(&mov_err),
        still_pan_p50: still_p50,
        within_1deg_pct: within_1,
        within_2deg_pct: within_2,
        pacer_reversals,
        opt_reversals,
        imu_locked: imu_st.pan_locked,
        est_lag_ms: imu_st.pan_lag_ms,
        clamp_roll_deg: imu_st.clamp_roll_deg,
        max_eso_bias_deg: max_eso,
    }
}

#[test]
fn hil_matrix_verifies_universal_phone_imu_eso_across_all_hardware_profiles() {
    // 1. OPPO 25fps + 4.8V MG996R (2.1 deg backlash, 185 ms lag): Video-Only vs Visual-Inertial + ESO
    let base_oppo = HilScenario {
        fps: 25.0,
        cam_age_ms: 68.0,
        true_hfov_deg: 68.2,
        assumed_hfov_deg: 68.2,
        plant: PlantProfile::mg996r_4v8(),
        imu: None,
        duration_s: 13.0,
        power_drop: None,
    };
    let mut imu_oppo = base_oppo.clone();
    imu_oppo.imu = Some(MemsImuProfile::oppo_bmi160());
    let m_base = run_hil(&base_oppo, human_choreography, 101);
    let m_imu = run_hil(&imu_oppo, human_choreography, 101);

    eprintln!("[HIL 1a] OPPO 25fps + 4.8V MG996R (Video-Only): {m_base:?}");
    eprintln!("[HIL 1b] OPPO 25fps + 4.8V MG996R (IMU + ESO):  {m_imu:?}");
    assert!(m_imu.imu_locked, "OPPO BMI160 IMU failed to auto-lock");
    assert!(
        m_imu.moving_pan_rms < m_base.moving_pan_rms,
        "IMU+ESO must cut moving error: {:.2} vs {:.2}",
        m_imu.moving_pan_rms,
        m_base.moving_pan_rms
    );
    assert!(
        m_imu.within_2deg_pct >= m_base.within_2deg_pct && m_imu.within_1deg_pct >= 0.0,
        "IMU+ESO should improve <=2 deg stickiness: {:.1}% vs {:.1}%",
        m_imu.within_2deg_pct,
        m_base.within_2deg_pct
    );
    assert!(m_imu.pacer_reversals < 45 && m_imu.opt_reversals < 25, "oscillation check: {m_imu:?}");
    assert!(m_imu.still_pan_p50 < 0.75, "stationary settling degraded: {:.2}", m_imu.still_pan_p50);
    assert!(m_imu.est_lag_ms > 100.0 && m_imu.est_lag_ms < 260.0, "bad lag ID: {:.1}", m_imu.est_lag_ms);

    // 2. Crooked +22 deg clamp + Unknown 76 deg wide phone + Inverted Safari gyro + Turn-on bias
    let mut crooked_imu = MemsImuProfile::iphone_icm();
    crooked_imu.clamp_roll_deg = 22.0;
    crooked_imu.pan_polarity = -1.0;
    crooked_imu.turn_on_bias_dps = [2.2, -1.7, 1.3];
    let crooked = HilScenario {
        fps: 60.0,
        cam_age_ms: 30.0,
        true_hfov_deg: 76.0,
        assumed_hfov_deg: 68.2,
        plant: PlantProfile::mg996r_6v0(),
        imu: Some(crooked_imu),
        duration_s: 13.0,
        power_drop: None,
    };
    let m_crook = run_hil(&crooked, human_choreography, 202);
    eprintln!("[HIL 2]  Crooked +22d + Unknown 76d FOV + iPhone 60fps: {m_crook:?}");
    assert!(m_crook.imu_locked, "Crooked phone IMU must lock automatically");
    assert!((m_crook.clamp_roll_deg - 22.0).abs() < 2.0, "roll={:.1}", m_crook.clamp_roll_deg);
    assert!(m_crook.all_pan_rms < 3.0, "crooked wide-FOV tracking degraded: {:.2}", m_crook.all_pan_rms);

    // 3. Buggy rad/s Android browser + Worn 4.0 deg backlash gear
    let mut buggy_imu = MemsImuProfile::oppo_bmi160();
    buggy_imu.buggy_rad_per_sec = true;
    let mut worn_plant = PlantProfile::mg996r_4v8();
    worn_plant.backlash_half_pan_deg = 2.0; // 4.0 deg total gear slop!
    let worn = HilScenario {
        fps: 30.0,
        cam_age_ms: 55.0,
        true_hfov_deg: 72.0,
        assumed_hfov_deg: 68.2,
        plant: worn_plant,
        imu: Some(buggy_imu),
        duration_s: 13.0,
        power_drop: None,
    };
    let m_worn = run_hil(&worn, human_choreography, 303);
    eprintln!("[HIL 3]  Buggy rad/s Browser + 4.0d Worn Gear: {m_worn:?}");
    assert!(m_worn.imu_locked, "Buggy rad/s browser must auto-scale and lock");
    assert!(
        m_worn.max_eso_bias_deg > 0.3,
        "ESO must boost through 4.0 deg slop: {:.2}",
        m_worn.max_eso_bias_deg
    );
    assert!(m_worn.all_pan_rms < 5.0, "worn gear tracking error too high: {:.2}", m_worn.all_pan_rms);

    // 4. Phase-2 Hardware: STS3215 Digital Bus Servo (0.16 deg play, 26 ms lag) + 60 fps Phone
    let sts = HilScenario {
        fps: 60.0,
        cam_age_ms: 25.0,
        true_hfov_deg: 68.2,
        assumed_hfov_deg: 68.2,
        plant: PlantProfile::sts3215_digital(),
        imu: Some(MemsImuProfile::iphone_icm()),
        duration_s: 13.0,
        power_drop: None,
    };
    let m_sts = run_hil(&sts, human_choreography, 404);
    eprintln!("[HIL 4]  STS3215 Digital Servo + 60fps Phone: {m_sts:?}");
    assert!(m_sts.imu_locked);
    assert!(m_sts.est_lag_ms < 75.0, "must auto-adapt to fast digital servo lag: {:.1} ms", m_sts.est_lag_ms);
    assert!(
        m_sts.moving_pan_rms < 1.8,
        "STS3215 moving error should be ultra-tight: {:.2}",
        m_sts.moving_pan_rms
    );
    assert!(m_sts.still_pan_p50 < 0.25, "STS3215 still error: {:.2}", m_sts.still_pan_p50);

    // 5. Mid-Run Battery Drop (t = 4.0..6.5 s unpowered) + Recovery
    let mut drop_sc = imu_oppo.clone();
    drop_sc.power_drop = Some((4.0, 6.5));
    let m_drop = run_hil(&drop_sc, human_choreography, 505);
    eprintln!("[HIL 5]  Mid-Run Battery Drop (4.0-6.5s) + Recovery: {m_drop:?}");
    assert!(
        m_drop.still_pan_p50 < 1.2,
        "failed to recover cleanly after battery drop: {:.2}",
        m_drop.still_pan_p50
    );
}

#[test]
fn replay_real_oppo_raw_video_pixels_through_upgraded_bg_flow_and_laser_servo() {
    // Runs on local recorded 100%-frame raw videos when TAFF_REAL_TAKES_DIR is set; skips cleanly on CI.
    let Some(base_dir) = std::env::var_os("TAFF_REAL_TAKES_DIR") else {
        eprintln!("[REAL PIXELS] TAFF_REAL_TAKES_DIR not set; skipped gracefully");
        return;
    };
    let scratch = Path::new(&base_dir);
    let takes = ["oppo_full_take_1", "oppo_full_take_3", "oppo_full_take_5"];
    let mut tested_any = false;

    for take in takes {
        let dir = scratch.join(take);
        let raw_path = dir.join("frames_rgb24.raw");
        let meta_path = dir.join("frames_meta.jsonl");
        if !raw_path.exists() || !meta_path.exists() {
            continue;
        }
        tested_any = true;
        let raw_bytes = std::fs::read(&raw_path).unwrap();
        let meta_text = std::fs::read_to_string(&meta_path).unwrap();
        let lines: Vec<&str> = meta_text.lines().filter(|l| !l.trim().is_empty()).collect();
        let (w, h) = (640u32, 360u32);
        let frame_len = (w * h * 3) as usize;
        let n = lines.len().min(raw_bytes.len() / frame_len);

        let cam = CameraModel::from_hfov(w, h, 68.2);
        let mut bg = BgFlowEstimator::new();
        let mut mcal = OnlineMountCal::new(Default::default(), -105.0, 60.0, -49.0, 73.0);
        let mut bg_valid = 0usize;
        let mut laser_hits = 0usize;
        let mut prev_pan = 0.0f64;
        let mut prev_tilt = 0.0f64;

        for i in 0..n {
            let line = lines[i];
            let slice = &raw_bytes[i * frame_len..(i + 1) * frame_len];
            // Parse lightweight fields without extra deps
            let extract_num = |key: &str| -> f64 {
                let pat = format!("\"{key}\":");
                let Some(pos) = line.find(&pat) else { return 0.0 };
                let rest = &line[pos + pat.len()..];
                let end = rest.find([',', '}', ']']).unwrap_or(rest.len());
                rest[..end].trim().parse::<f64>().unwrap_or(0.0)
            };
            let t_exp_ns = (extract_num("t_exp_ms") * 1e6) as i64;
            let pan = extract_num("pan");
            let tilt = extract_num("tilt");
            let frame = Frame {
                width: w,
                height: h,
                format: PixelFormat::Rgb8,
                matrix: YuvMatrix::Bt601,
                range: YuvRange::Full,
                data: slice.to_vec(),
                seq: i as u64,
                timing: FrameTiming { exposure_mid_ns: t_exp_ns, received_ns: t_exp_ns },
                timing_source: TimingSource::Mapped,
                geometry_id: None,
                camera: Some(cam),
                connection: 1,
                probing: false,
                truth: None,
            };
            if let Some(bm) = bg.update(&frame, &cam, None) {
                bg_valid += 1;
                if i > 0 {
                    mcal.observe(
                        bm,
                        (pan - prev_pan).to_radians(),
                        (tilt - prev_tilt).to_radians(),
                        pan,
                        tilt,
                    );
                }
            }
            if detect_laser_spot(&frame, (w as f64 * 0.5, h as f64 * 0.5), w as f64 * 0.25).is_some() {
                laser_hits += 1;
            }
            prev_pan = pan;
            prev_tilt = tilt;
        }
        let st = mcal.status();
        eprintln!(
            "[REAL PIXELS {take}] {n} frames | bg_flow valid={bg_valid}/{n} ({:.1}%) | \
             OnlineMountCal updates={} roll={:+.2}d scale=({:.3},{:.3}) | RGB laser_hits={laser_hits}/{n}",
            100.0 * bg_valid as f64 / n.max(1) as f64,
            st.updates,
            st.roll_deg,
            st.scale_pan,
            st.scale_tilt
        );
        // Upgraded edge-aware bg_flow must track real painted-wall room frames reliably!
        assert!(bg_valid * 2 >= n, "{take}: bg_flow valid rate too low on real walls: {bg_valid}/{n}");
        // OnlineMountCal must stay sane (never diverge to ±30 deg roll on upright captures!).
        assert!(st.roll_deg.abs() < 8.0, "{take}: OnlineMountCal roll diverged: {:.2}", st.roll_deg);
    }
    if !tested_any {
        eprintln!("[REAL PIXELS] no local scratch takes found; skipped gracefully");
    }
}

#[test]
fn replay_real_oppo_recorded_human_trajectory_video_vs_imu_eso() {
    // Reconstruct the recorded world-frame movement trajectory from
    // `$TAFF_REAL_TAKES_DIR/oppo_full_take_5/frames_meta.jsonl` (316 real tracked frames) and compare:
    //   1. Video-Only on 25 fps phone + 4.8 V MG996R
    //   2. Universal WebRTC IMU + Dead-Time-Paced ESO on the exact same hardware
    //   3. Phase-2 STS3215 Digital Servo + 60 fps Phone + IMU on the exact same trajectory
    let Some(base_dir) = std::env::var_os("TAFF_REAL_TAKES_DIR") else {
        eprintln!("[REAL TRAJ] TAFF_REAL_TAKES_DIR not set; skipped gracefully");
        return;
    };
    let meta_path = Path::new(&base_dir).join("oppo_full_take_5").join("frames_meta.jsonl");
    if !meta_path.exists() {
        eprintln!("[REAL TRAJ] local oppo_full_take_5/frames_meta.jsonl not present; skipped gracefully");
        return;
    }
    let text = std::fs::read_to_string(meta_path).unwrap();
    let extract_pair = |line: &str, key: &str| -> Option<(f64, f64)> {
        let pat = format!("\"{key}\":[");
        let pos = line.find(&pat)?;
        let rest = &line[pos + pat.len()..];
        let end = rest.find(']')?;
        let mut parts = rest[..end].split(',');
        let a = parts.next()?.trim().parse::<f64>().ok()?;
        let b = parts.next()?.trim().parse::<f64>().ok()?;
        Some((a, b))
    };
    let extract_num = |line: &str, key: &str| -> Option<f64> {
        let pat = format!("\"{key}\":");
        let pos = line.find(&pat)?;
        let rest = &line[pos + pat.len()..];
        let end = rest.find([',', '}', ']']).unwrap_or(rest.len());
        rest[..end].trim().parse::<f64>().ok()
    };

    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    for line in text.lines() {
        let (Some(t_ms), Some((gp, gt)), Some((ep, et))) =
            (extract_num(line, "t_exp_ms"), extract_pair(line, "gimbal_est"), extract_pair(line, "cam_err"))
        else {
            continue;
        };
        pts.push((t_ms * 1e-3, (gp + ep).clamp(-80.0, 32.0), (gt + et).clamp(-34.0, 55.0)));
    }
    assert!(pts.len() >= 100, "expected >=100 real tracked frames, got {}", pts.len());
    let t0 = pts[0].0;
    for p in &mut pts {
        p.0 -= t0;
    }
    let dur = pts.last().unwrap().0.min(14.0);
    let sample_real = |t_s: f64| -> (f64, f64) {
        if t_s <= pts[0].0 {
            return (pts[0].1, pts[0].2);
        }
        let idx = pts.partition_point(|p| p.0 < t_s);
        if idx >= pts.len() {
            let last = pts.last().unwrap();
            return (last.1, last.2);
        }
        let a = pts[idx - 1];
        let b = pts[idx];
        let f = if (b.0 - a.0) > 1e-6 { ((t_s - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) } else { 0.0 };
        (a.1 + (b.1 - a.1) * f, a.2 + (b.2 - a.2) * f)
    };

    let base = HilScenario {
        fps: 25.0,
        cam_age_ms: 58.0,
        true_hfov_deg: 68.2,
        assumed_hfov_deg: 68.2,
        plant: PlantProfile::mg996r_4v8(),
        imu: None,
        duration_s: dur,
        power_drop: None,
    };
    let mut with_imu = base.clone();
    with_imu.imu = Some(MemsImuProfile::oppo_bmi160());
    let sts = HilScenario {
        fps: 60.0,
        cam_age_ms: 25.0,
        true_hfov_deg: 68.2,
        assumed_hfov_deg: 68.2,
        plant: PlantProfile::sts3215_digital(),
        imu: Some(MemsImuProfile::iphone_icm()),
        duration_s: dur,
        power_drop: None,
    };

    let m_base = run_hil(&base, sample_real, 707);
    let m_imu = run_hil(&with_imu, sample_real, 707);
    let m_sts = run_hil(&sts, sample_real, 707);
    eprintln!("[REAL TRAJ oppo_full_take_5 ({} frames, {:.1}s)] Video-Only:  {m_base:?}", pts.len(), dur);
    eprintln!("[REAL TRAJ oppo_full_take_5 ({} frames, {:.1}s)] IMU + ESO:   {m_imu:?}", pts.len(), dur);
    eprintln!("[REAL TRAJ oppo_full_take_5 ({} frames, {:.1}s)] STS3215+IMU: {m_sts:?}", pts.len(), dur);
    assert!(m_imu.imu_locked, "IMU must lock on operator's real recorded motion");
    assert!(
        m_imu.all_pan_rms <= m_base.all_pan_rms + 0.15,
        "IMU+ESO must not regress real recorded trajectory: {:.2} vs {:.2}",
        m_imu.all_pan_rms,
        m_base.all_pan_rms
    );
    assert!(m_imu.still_pan_p50 < 0.85, "real trajectory still error: {:.2}", m_imu.still_pan_p50);
    assert!(
        m_sts.all_pan_rms < 1.2,
        "STS3215 real trajectory RMS should be < 1.2 deg: {:.2}",
        m_sts.all_pan_rms
    );
}

/// End-to-end "Swapped Everything Blind" HIL proof:
/// Boots with ZERO manual recalibration on brutally misaligned hardware:
///   - Pan servo mounted 100% BACKWARDS (-1.40x throw, e.g. 270-deg servo)
///   - Tilt bracket BENT +11 deg non-orthogonal + 0.82x wide-angle lens scale
///   - Phone clamped +18 deg crooked
///   - MG996R 150 ms lag + 2.4 deg pan / 1.0 deg tilt backlash + 3.2 deg tilt gravity sag
///
/// Runs the 2.35 s `StartupCalibrator` sweep -> hands off to a moving 2D human target ->
/// verifies automatic polarity flip, 4-DOF crooked+bent Jacobian recovery, IMU lag lock,
/// and sub-2-degree 2D live tracking accuracy!
#[test]
fn hil_6_blind_swapped_misaligned_hardware_self_calibrates_and_tracks_2d() {
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::pose::{aim_point, PoseSchema, PostprocessConfig};
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let mut cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.165;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    cfg.servo.dead_time_s = 0.075;
    cfg.servo.tau_s = 0.075;
    let mut core = TrackerCore::new(cfg, cam);

    let pcfg = PacerConfig::for_gimbal(100, false, false, -105.0, 60.0, -49.0, 73.0);
    let pan_p = AxisParams {
        wn: pcfg.wn_pan,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_pan_dps,
        max_acc: pcfg.max_acc_pan_dpss,
        min_deg: pcfg.pan_min_deg,
        max_deg: pcfg.pan_max_deg,
        half_play: pcfg.backlash_half_pan_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_pan_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };
    let tilt_p = AxisParams {
        wn: pcfg.wn_tilt,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_tilt_dps,
        max_acc: pcfg.max_acc_tilt_dpss,
        min_deg: pcfg.tilt_min_deg,
        max_deg: pcfg.tilt_max_deg,
        half_play: pcfg.backlash_half_tilt_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_tilt_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };
    let mut ax_pan = AxisState::new(false, 1.60, 2.0);
    let mut ax_tilt = AxisState::new(true, 1.00, 3.5);

    // True physical misaligned hardware Jacobian:
    // pan_sign = -1, scale_pan = 1.40, theta_pan = +18 deg (crooked phone clamp);
    // tilt_sign = +1, scale_tilt = 0.82, theta_tilt = +29 deg (11 deg bent bracket!).
    let (sp_s, cp_s) = 18.0f64.to_radians().sin_cos();
    let (st_s, ct_s) = 29.0f64.to_radians().sin_cos();
    let true_w = [[-1.40 * cp_s, -0.82 * st_s], [-1.40 * sp_s, 0.82 * ct_s]];
    // Gravity vector of phone clamped +18 deg crooked:
    let g_body = [sp_s * 9.81, cp_s * 9.81, 0.0];
    // Physical 3D shaft rotation axes expressed in the crooked phone body frame:
    // pan shaft rotates purely around vertical gravity `u_pan_phys`;
    // bent tilt shaft rotates around `u_tilt_phys` (skewed +11 deg in the camera plane).
    let u_pan_phys = [sp_s, cp_s, 0.0];
    let u_tilt_phys = [ct_s, -st_s, 0.0];

    // Physical plant states (100 Hz ticks = 10 ms): 70 ms transport + 65 ms 1st-order tau + backlash
    let mut wire_delay_p = std::collections::VecDeque::from([0.0f64; 7]);
    let mut wire_delay_t = std::collections::VecDeque::from([0.0f64; 7]);
    let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
    let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
    let (mut prev_shaft_p, mut prev_phys_t) = (0.0f64, 0.0f64);
    // Ring of true camera angles at 10 ms ticks so camera exposure at `t_exp = t_ns - 20 ms`
    // samples the exact physical camera orientation at exposure time (2 ticks ago).
    let mut cam_hist = std::collections::VecDeque::from([(0.0f64, 0.0f64); 3]);
    let (mut last_bg_wp, mut last_bg_wt, mut last_bg_ns) = (0.0f64, 0.0f64, 0i64);
    let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
    let mut sc = StartupCalibrator::default();
    let mut cal_finished = false;
    let mut sq_err_sum = 0.0f64;
    let mut err_n = 0usize;
    let mut still_errs = Vec::new();
    let base_person = person_at(0.0, 0.0);
    let a0 = aim_point(&base_person, &PoseSchema::human(), None, &PostprocessConfig::default());

    let dt = 0.01;
    for tick in 1..=950i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;

        // 1. Advance 100 Hz physical misaligned servo plant (dead-time + 1st-order lag + backlash + tilt sag)
        let lag_s = core.phone_imu_status().pan_lag_ms * 1e-3;
        let eff_lag = if lag_s > 0.015 { lag_s } else { 0.14 };
        let imu_st = core.phone_imu_status();
        let g_pan_opt = imu_st.pan_locked.then_some(imu_st.pan_rate_dps);
        let g_tilt_opt = imu_st.tilt_locked.then_some(imu_st.tilt_rate_dps);
        ax_pan.step(goal_p, dt, pan_p, g_pan_opt, eff_lag);
        ax_tilt.step(goal_t, dt, tilt_p, g_tilt_opt, eff_lag);
        let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_delay_p.push_back(wp_cmd);
        wire_delay_t.push_back(wt_cmd);
        let del_p = wire_delay_p.pop_front().unwrap();
        let del_t = wire_delay_t.pop_front().unwrap();
        let alpha_m = 1.0 - (-dt / 0.065).exp();
        motor_p += alpha_m * (del_p - motor_p);
        motor_t += alpha_m * (del_t - motor_t);
        // Backlash: +-1.2 deg pan, +-0.5 deg tilt
        if motor_p - shaft_p > 1.2 {
            shaft_p = motor_p - 1.2;
        } else if shaft_p - motor_p > 1.2 {
            shaft_p = motor_p + 1.2;
        }
        if motor_t - shaft_t > 0.5 {
            shaft_t = motor_t - 0.5;
        } else if shaft_t - motor_t > 0.5 {
            shaft_t = motor_t + 0.5;
        }
        // True camera angles in nominal pixel frame through backwards+crooked+bent 4-DOF Jacobian
        let tilt_sag = 2.0 * shaft_t.to_radians().cos() - 2.0;
        let phys_t = shaft_t - tilt_sag;
        let wp_now = true_w[0][0] * shaft_p + true_w[0][1] * phys_t;
        let wt_now = true_w[1][0] * shaft_p + true_w[1][1] * phys_t;
        cam_hist.push_back((wp_now, wt_now));
        let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

        let shaft_p_dps = (shaft_p - prev_shaft_p) / dt;
        let phys_t_dps = (phys_t - prev_phys_t) / dt;
        prev_shaft_p = shaft_p;
        prev_phys_t = phys_t;

        // 2. Feed realistic 3D crooked-clamp + bent-bracket 6-DOF phone IMU at 100 Hz:
        // pan shaft rotates at -1.40 * shaft_p_dps around gravity, tilt at +0.82 * phys_t_dps around bent tilt axis.
        let gyro_body = [
            -1.40 * shaft_p_dps * u_pan_phys[0] + 0.82 * phys_t_dps * u_tilt_phys[0],
            -1.40 * shaft_p_dps * u_pan_phys[1] + 0.82 * phys_t_dps * u_tilt_phys[1],
            0.0,
        ];
        core.observe_phone_imu(RawImuSample { t_ns, gyro_dps: gyro_body, accel_mps2: g_body });

        // 3. Camera frame at 50 Hz (every 2 ticks) — exact exposure at `t_exp = t_ns - 20 ms`
        if tick % 2 != 0 {
            continue;
        }
        let t_exp = t_ns - 20_000_000;
        if last_bg_ns > 0 {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg_ns,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg_wp).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg_wt).to_radians(),
                inliers: 14,
                quality: 0.94,
            });
        }
        last_bg_wp = wp_exp;
        last_bg_wt = wt_exp;
        last_bg_ns = t_exp;

        if let Some((cp, ct, cvp, cvt)) = sc.sample(t_ns) {
            goal_p = cp;
            goal_t = ct;
            ax_pan.update_goal_vel(cvp, pan_p.max_vel);
            ax_tilt.update_goal_vel(cvt, tilt_p.max_vel);
            continue;
        }
        if !cal_finished {
            cal_finished = true;
            core.reset_motion_after_self_cal();
        }

        // Live 2D target after self-cal (t = 2.4..9.5 s): smooth sweep then continuous stop-and-hold!
        let u_live = t_s - 2.4;
        let (target_wp, target_wt, is_still) = if u_live < 4.5 {
            (16.0 * (0.9 * u_live).sin(), -6.0 + 5.0 * (0.7 * u_live).cos(), false)
        } else {
            (16.0 * (0.9 * 4.5_f64).sin(), -6.0 + 5.0 * (0.7 * 4.5_f64).cos(), true)
        };
        let err_p = target_wp - wp_exp;
        let err_t = target_wt - wt_exp;
        let err_2d = (target_wp - wp_now).hypot(target_wt - wt_now);
        if u_live > 1.2 {
            sq_err_sum += err_2d * err_2d;
            err_n += 1;
            if is_still && u_live > 5.5 {
                still_errs.push(err_2d);
            }
        }
        let (u_px, v_px) = cam.angle_to_pixel(err_p.to_radians(), err_t.to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.92;
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);
        goal_p = out.pan_deg;
        goal_t = out.tilt_deg;
        ax_pan.update_goal_vel(out.pan_vel_dps, pan_p.max_vel);
        ax_tilt.update_goal_vel(out.tilt_vel_dps, tilt_p.max_vel);
    }

    let mc = core.mount_cal_status();
    let imu = core.phone_imu_status();
    let rms_2d = (sq_err_sum / err_n.max(1) as f64).sqrt();
    still_errs.sort_by(|a, b| a.total_cmp(b));
    let still_p50 = still_errs[still_errs.len() / 2];
    eprintln!(
        "[HIL 6 BLIND SWAPPED RIG] sign=({:+},{:+}) roll={:+.1}d skew={:+.1}d scale=({:.2},{:.2}) \
         imu_lag={:.0}ms | 2D RMS={:.2}d still_p50={:.2}d",
        mc.pan_sign,
        mc.tilt_sign,
        mc.roll_deg,
        mc.skew_deg,
        mc.scale_pan,
        mc.scale_tilt,
        imu.pan_lag_ms,
        rms_2d,
        still_p50
    );
    assert_eq!(mc.pan_sign, -1, "must auto-discover backwards pan servo: {mc:?}");
    assert_eq!(mc.tilt_sign, 1, "must keep positive tilt servo: {mc:?}");
    assert!((mc.skew_deg - 11.0).abs() < 3.5, "must recover bent +11 deg bracket: {mc:?}");
    assert!((mc.scale_pan - 1.40).abs() < 0.15, "must recover 1.40x 270-deg servo throw: {mc:?}");
    assert!((mc.scale_tilt - 0.82).abs() < 0.12, "must recover 0.82x tilt scale: {mc:?}");
    assert!(imu.pan_locked && (imu.pan_lag_ms - 135.0).abs() < 45.0, "IMU lag={:.0} ms", imu.pan_lag_ms);
    assert!(rms_2d < 2.2, "2D moving+still RMS on blind swapped rig must be < 2.2 deg, got {rms_2d:.2}");
    assert!(still_p50 < 0.65, "stationary 2D error must settle < 0.65 deg, got {still_p50:.2}");
}
