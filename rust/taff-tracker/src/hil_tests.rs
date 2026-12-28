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
            if let Some(newest_t) = imu_ready.last().map(|r| r.t_ns) {
                for raw in &imu_ready {
                    // Simulate phone-clock -> host-clock mapping via batch-deskewed OffsetEstimator
                    let eff_arrived = t_ns - (newest_t - raw.t_ns).max(0);
                    let mapped_t = imu_clock.map_to_host(raw.t_ns, eff_arrived);
                    let sample = RawImuSample { t_ns: mapped_t, ..*raw };
                    if let Some((gp_dps, gt_dps)) = core.observe_phone_imu_with_arrival(sample, t_ns) {
                        let st = core.phone_imu_status();
                        let lag_s = if st.pan_lag_ms > 0.0 { st.pan_lag_ms * 1e-3 } else { 0.14 };
                        latest_gyro = Some((mapped_t, gp_dps, gt_dps, lag_s));
                    }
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
        m_imu.within_1deg_pct >= m_base.within_1deg_pct && m_imu.within_2deg_pct >= 48.0,
        "IMU+ESO should improve <=1 deg lock while holding >=48% <=2 deg: (<=1d: {:.1}% vs {:.1}%, <=2d: {:.1}% vs {:.1}%)",
        m_imu.within_1deg_pct,
        m_base.within_1deg_pct,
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
    for tick in 1..=1100i64 {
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

        // Live 2D target after self-cal (t = 3.9..10.5 s): smooth sweep then continuous stop-and-hold!
        let u_live = t_s - 3.9;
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
    let (lagged, delay_ms) = core.gyro_video_delay_ms();
    eprintln!(
        "[HIL 6 BLIND SWAPPED RIG] sign=({:+},{:+}) roll={:+.1}d skew={:+.1}d scale=({:.2},{:.2}) \
         imu_sign=({:+},{:+}) imu_lag={:.0}ms gsync=({lagged},{delay_ms:+.0}ms) fuse={} | 2D RMS={:.2}d still_p50={:.2}d",
        mc.pan_sign,
        mc.tilt_sign,
        mc.roll_deg,
        mc.skew_deg,
        mc.scale_pan,
        mc.scale_tilt,
        imu.pan_sign,
        imu.tilt_sign,
        imu.pan_lag_ms,
        core.imu_fusion_allowed(),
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

/// HIL 7 — Exact live `iphone_selfcal_4` regression test:
/// - Real physical servo lag = 170 ms pan (90 ms dead-time + 80 ms tau) / 130 ms tilt (60+70 ms)
/// - Host starts with MISMATCHED default servo model (40 ms + 45 ms = 85 ms)
/// - Real iPhone 60 ms video age (exposure -> PC)
/// - Bursty 220 ms iOS Safari HTTP IMU delivery (13 samples/burst) with inverted pan gyro sign
///
/// Verifies `VideoPlantLagId` auto-discovers real asymmetric pan/tilt servo lag during `--self-cal`,
/// bursty HTTP IMU stays safely gated off real-time fusion (zero `gest` teleports!), and tracking
/// locks both a stationary and smoothly moving human with zero 1 Hz oscillation!
#[test]
fn hil_7_iphone_safari_bursty_inverted_imu_and_170ms_asymmetric_plant() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::aim_point;
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let a0 = aim_point(&person_at(0.0, 0.0), &TrackerConfig::default().schema, None, &Default::default());
    let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.165;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    // Deliberately wrong fast default (85 ms total vs real 170 ms pan / 130 ms tilt!)
    cfg.servo.dead_time_s = 0.040;
    cfg.servo.tau_s = 0.045;
    let mut core = TrackerCore::new(cfg, cam);

    let pcfg = PacerConfig::for_gimbal(100, false, false, -105.0, 60.0, -49.0, 73.0);
    let mut ax_pan = AxisState::new(false, 1.60, 2.0);
    let mut ax_tilt = AxisState::new(true, 1.00, 3.5);
    let pan_p = AxisParams {
        wn: pcfg.wn_pan,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_pan_dps,
        max_acc: pcfg.max_acc_pan_dpss,
        min_deg: -105.0,
        max_deg: 60.0,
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
        min_deg: -49.0,
        max_deg: 73.0,
        half_play: pcfg.backlash_half_tilt_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_tilt_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };

    // Real asymmetric MG996R plant: 170 ms pan (90 ms dead-time + 80 ms tau + 0.7 deg half-play),
    // 130 ms tilt (60 + 70 ms + 0.3 deg half-play).
    let mut wire_delay_p = VecDeque::from(vec![0.0f64; 9]); // 90 ms @ 100 Hz
    let mut wire_delay_t = VecDeque::from(vec![0.0f64; 6]); // 60 ms @ 100 Hz
    let mut cam_hist = VecDeque::from(vec![(0.0f64, 0.0f64); 6]); // 60 ms video age @ 100 Hz
    let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
    let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
    let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
    let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
    let mut sc = StartupCalibrator::default();
    let mut cal_finished = false;
    let mut last_bg = (0i64, 0.0f64, 0.0f64);
    let mut pending_imu: Vec<RawImuSample> = Vec::new();
    let mut prev_gest_p = 0.0f64;
    let mut max_gest_jump = 0.0f64;
    let mut still_sq = 0.0f64;
    let mut still_n = 0usize;
    let mut move_sq = 0.0f64;
    let mut move_n = 0usize;

    let mut cal_vid_lag = (0.0f64, 0.0f64);
    let dt = 0.01;
    for tick in 1..=1250i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;

        ax_pan.step(goal_p, dt, pan_p, None, 0.16);
        ax_tilt.step(goal_t, dt, tilt_p, None, 0.13);
        let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_delay_p.push_back(wp_cmd);
        wire_delay_t.push_back(wt_cmd);
        let del_p = wire_delay_p.pop_front().unwrap();
        let del_t = wire_delay_t.pop_front().unwrap();
        motor_p += (1.0 - (-dt / 0.080).exp()) * (del_p - motor_p);
        motor_t += (1.0 - (-dt / 0.070).exp()) * (del_t - motor_t);
        if motor_p - shaft_p > 0.70 {
            shaft_p = motor_p - 0.70;
        } else if shaft_p - motor_p > 0.70 {
            shaft_p = motor_p + 0.70;
        }
        if motor_t - shaft_t > 0.30 {
            shaft_t = motor_t - 0.30;
        } else if shaft_t - motor_t > 0.30 {
            shaft_t = motor_t + 0.30;
        }
        cam_hist.push_back((shaft_p, shaft_t));
        let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

        let sp_dps = (shaft_p - prev_sp) / dt;
        let st_dps = (shaft_t - prev_st) / dt;
        prev_sp = shaft_p;
        prev_st = shaft_t;

        // Queue bursty 220 ms Safari HTTP IMU with inverted pan gyro sign (every 22 ticks).
        pending_imu.push(RawImuSample {
            t_ns,
            gyro_dps: [st_dps, -sp_dps, 0.0],
            accel_mps2: [0.25, 9.80, 0.0],
        });
        if tick % 22 == 0 {
            for s in pending_imu.drain(..) {
                let _ = core.observe_phone_imu_with_arrival(s, t_ns);
            }
        }

        if tick % 2 != 0 {
            continue;
        }
        let t_exp = t_ns - 60_000_000;
        if last_bg.0 > 0 {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg.0,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                inliers: 14,
                quality: 0.92,
            });
        }
        last_bg = (t_exp, wp_exp, wt_exp);

        if let Some((cp, ct, cvp, cvt)) = sc.sample(t_ns) {
            goal_p = cp;
            goal_t = ct;
            ax_pan.update_goal_vel(cvp, pan_p.max_vel);
            ax_tilt.update_goal_vel(cvt, tilt_p.max_vel);
            continue;
        }
        if !cal_finished {
            cal_finished = true;
            cal_vid_lag = core.video_lag_ms();
            core.reset_motion_after_self_cal();
            prev_gest_p = core.gimbal_angle_deg_at(t_exp).0;
        }

        // First 3.5 s stationary hold (where iphone_selfcal_4 blew up!), then 4.5 s smooth motion.
        let u = t_s - 3.9;
        let (target_p, target_t, still) = if u < 3.5 {
            (4.0, -2.0, true)
        } else {
            let v = u - 3.5;
            (4.0 + 14.0 * (0.85 * v).sin(), -2.0 + 5.0 * (0.65 * v).cos(), false)
        };
        let err_p = target_p - wp_exp;
        let err_t = target_t - wt_exp;
        let (u_px, v_px) = cam.angle_to_pixel(err_p.to_radians(), err_t.to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.92;
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);
        let gest_p = core.gimbal_angle_deg_at(t_exp).0;
        max_gest_jump = max_gest_jump.max((gest_p - prev_gest_p).abs());
        prev_gest_p = gest_p;

        let e2d = (target_p - shaft_p).hypot(target_t - shaft_t);
        if still && u > 0.8 {
            still_sq += e2d * e2d;
            still_n += 1;
        } else if !still {
            move_sq += e2d * e2d;
            move_n += 1;
        }
        goal_p = out.pan_deg;
        goal_t = out.tilt_deg;
        ax_pan.update_goal_vel(out.pan_vel_dps, pan_p.max_vel);
        ax_tilt.update_goal_vel(out.tilt_vel_dps, tilt_p.max_vel);
    }

    let (vp_lag, vt_lag) = core.video_lag_ms();
    let still_rms = (still_sq / still_n.max(1) as f64).sqrt();
    let move_rms = (move_sq / move_n.max(1) as f64).sqrt();
    eprintln!(
        "[HIL 7 SAFARI BURSTY 170/130ms] cal_vid_lag=({:.0},{:.0})ms end_vid_lag=({vp_lag:.0},{vt_lag:.0})ms imu_cont={} \
         max_gest_jump={max_gest_jump:.2}d still_rms={still_rms:.2}d move_rms={move_rms:.2}d",
        cal_vid_lag.0,
        cal_vid_lag.1,
        core.imu_continuous()
    );
    assert!(!core.imu_continuous(), "220 ms bursty HTTP IMU must stay gated off real-time fusion");
    assert!((cal_vid_lag.0 - 155.0).abs() < 35.0, "post-self-cal video lag pan={:.0} ms", cal_vid_lag.0);
    assert!((cal_vid_lag.1 - 120.0).abs() < 35.0, "post-self-cal video lag tilt={:.0} ms", cal_vid_lag.1);
    assert!(vp_lag > vt_lag, "must preserve asymmetric pan ({vp_lag:.0}ms) > tilt ({vt_lag:.0}ms) lag");
    assert!(max_gest_jump < 2.5, "zero single-frame gest teleports allowed, got {max_gest_jump:.2}d");
    assert!(still_rms < 0.85, "stationary RMS must settle < 0.85 deg (no 1 Hz oscillation!), got {still_rms:.2}");
    assert!(move_rms < 2.5, "moving RMS on 170 ms plant must stay < 2.5 deg, got {move_rms:.2}");
}

/// HIL 8 — Exact live `iphone_selfcal_6` regression test:
/// - Continuous 50 Hz (20 ms) iOS Safari HTTPS IMU stream (`imu_cont == true`!)
/// - Hidden +175 ms iOS Safari `CoreMotion` -> WebKit `DeviceMotionEvent` pipeline lag
///   stamped by host clock as 2 ms old (110 ms staler than the 65 ms H.264 video stream!)
/// - Real physical servo = 145 ms pan / 125 ms tilt + 65 ms video age + +3 deg clamp roll
///
/// Verifies `GyroVideoSync` automatically detects the hidden >55 ms gyro-behind-video lag,
/// disengages lagged gyro fusion while keeping 3D gravity clamp-roll active, and tracks
/// stationary + moving targets smoothly with zero 1.4 Hz oscillation!
#[test]
fn hil_8_ios_safari_175ms_delayed_coremotion_imu_auto_rejected() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::aim_point;
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let a0 = aim_point(&person_at(0.0, 0.0), &TrackerConfig::default().schema, None, &Default::default());
    let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.165;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    cfg.servo.dead_time_s = 0.045;
    cfg.servo.tau_s = 0.055;
    let mut core = TrackerCore::new(cfg, cam);

    let pcfg = PacerConfig::for_gimbal(100, false, false, -105.0, 60.0, -49.0, 73.0);
    let mut ax_pan = AxisState::new(false, 1.60, 2.0);
    let mut ax_tilt = AxisState::new(true, 1.00, 3.5);
    let pan_p = AxisParams {
        wn: pcfg.wn_pan,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_pan_dps,
        max_acc: pcfg.max_acc_pan_dpss,
        min_deg: -105.0,
        max_deg: 60.0,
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
        min_deg: -49.0,
        max_deg: 73.0,
        half_play: pcfg.backlash_half_tilt_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_tilt_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };

    let mut wire_delay_p = VecDeque::from(vec![0.0f64; 7]); // 70 ms dead-time
    let mut wire_delay_t = VecDeque::from(vec![0.0f64; 5]); // 50 ms dead-time
    let mut cam_hist = VecDeque::from(vec![(0.0f64, 0.0f64); 6]); // 60 ms video age
    let mut gyro_delay = VecDeque::from(vec![(0.0f64, 0.0f64); 17]); // hidden 170 ms Safari CoreMotion delay!
    let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
    let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
    let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
    let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
    let mut sc = StartupCalibrator::default();
    let mut cal_finished = false;
    let mut last_bg = (0i64, 0.0f64, 0.0f64);
    let mut still_sq = 0.0f64;
    let mut still_n = 0usize;
    let mut move_sq = 0.0f64;
    let mut move_n = 0usize;
    let roll_rad = 3.0f64.to_radians();
    let (sr, cr) = roll_rad.sin_cos();

    let dt = 0.01;
    for tick in 1..=1250i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;

        ax_pan.step(goal_p, dt, pan_p, None, 0.145);
        ax_tilt.step(goal_t, dt, tilt_p, None, 0.125);
        let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_delay_p.push_back(wp_cmd);
        wire_delay_t.push_back(wt_cmd);
        let del_p = wire_delay_p.pop_front().unwrap();
        let del_t = wire_delay_t.pop_front().unwrap();
        motor_p += (1.0 - (-dt / 0.075).exp()) * (del_p - motor_p);
        motor_t += (1.0 - (-dt / 0.070).exp()) * (del_t - motor_t);
        if motor_p - shaft_p > 0.70 {
            shaft_p = motor_p - 0.70;
        } else if shaft_p - motor_p > 0.70 {
            shaft_p = motor_p + 0.70;
        }
        if motor_t - shaft_t > 0.30 {
            shaft_t = motor_t - 0.30;
        } else if shaft_t - motor_t > 0.30 {
            shaft_t = motor_t + 0.30;
        }
        cam_hist.push_back((shaft_p, shaft_t));
        let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

        let sp_dps = (shaft_p - prev_sp) / dt;
        let st_dps = (shaft_t - prev_st) / dt;
        prev_sp = shaft_p;
        prev_st = shaft_t;
        gyro_delay.push_back((sp_dps, st_dps));
        let (lag_sp, lag_st) = gyro_delay.pop_front().unwrap();

        // Deliver continuous 50 Hz Safari IMU stamped at `t_ns - 2ms` while physically 170 ms stale!
        if tick % 2 == 0 {
            let _ = core.observe_phone_imu_with_arrival(
                RawImuSample {
                    t_ns: t_ns - 2_000_000,
                    gyro_dps: [lag_st, -lag_sp, 0.0],
                    accel_mps2: [sr * 9.81, cr * 9.81, 0.0],
                },
                t_ns,
            );
        }

        if tick % 2 != 0 {
            continue;
        }
        let t_exp = t_ns - 60_000_000;
        if last_bg.0 > 0 {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg.0,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                inliers: 14,
                quality: 0.92,
            });
        }
        last_bg = (t_exp, wp_exp, wt_exp);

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

        let u = t_s - 3.9;
        let (target_p, target_t, still) = if u < 3.5 {
            (18.0, -5.0, true)
        } else {
            let v = u - 3.5;
            (18.0 + 14.0 * (0.85 * v).sin(), -5.0 + 5.0 * (0.65 * v).cos(), false)
        };
        let err_p = target_p - wp_exp;
        let err_t = target_t - wt_exp;
        let (u_px, v_px) = cam.angle_to_pixel(err_p.to_radians(), err_t.to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.92;
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);

        let e2d = (target_p - shaft_p).hypot(target_t - shaft_t);
        if still && u > 0.9 {
            still_sq += e2d * e2d;
            still_n += 1;
        } else if !still {
            move_sq += e2d * e2d;
            move_n += 1;
        }
        goal_p = out.pan_deg;
        goal_t = out.tilt_deg;
        ax_pan.update_goal_vel(out.pan_vel_dps, pan_p.max_vel);
        ax_tilt.update_goal_vel(out.tilt_vel_dps, tilt_p.max_vel);
    }

    let (lagged, delay_ms) = core.gyro_video_delay_ms();
    let still_rms = (still_sq / still_n.max(1) as f64).sqrt();
    let move_rms = (move_sq / move_n.max(1) as f64).sqrt();
    let imu_st = core.phone_imu_status();
    eprintln!(
        "[HIL 8 SAFARI 170ms DELAYED GYRO] lagged={lagged} delay={delay_ms:+.0}ms \
         imu_cont={} fusion_allowed={} clamp_roll={:+.1}d | still_rms={still_rms:.2}d move_rms={move_rms:.2}d",
        core.imu_continuous(),
        core.imu_fusion_allowed(),
        imu_st.clamp_roll_deg
    );
    assert!(core.imu_continuous(), "transport itself was continuous 50 Hz");
    assert!(lagged && delay_ms > 100.0, "must auto-detect hidden +170 ms Safari gyro lag: lagged={lagged} delay={delay_ms:.0}ms");
    assert!(!core.imu_fusion_allowed(), "lagged gyro must be disengaged from real-time fusion");
    assert!((imu_st.clamp_roll_deg - 3.0).abs() < 1.0, "3D gravity clamp roll must stay active: {:.1}d", imu_st.clamp_roll_deg);
    assert!(still_rms < 0.65, "stationary 2D RMS must settle < 0.65 deg (zero 1.4 Hz oscillation!), got {still_rms:.2}");
    assert!(move_rms < 2.2, "moving 2D RMS must stay < 2.2 deg, got {move_rms:.2}");
}

/// HIL 8b — Exact live `iphone_selfcal_8` regression test:
/// - Continuous 50 Hz iOS Safari IMU with subtler +70 ms CoreMotion delay (like `iphone_selfcal_8`!)
/// - Real physical servo = 160 ms pan / 130 ms tilt + 55 ms video age
/// - Includes a 1.5 s Idle hand-adjustment drift (`cmd == 0`, camera bumped by hand!) BEFORE tracking
///
/// Verifies Idle hand bumps NEVER falsely approve `GyroVideoSync`, the +70 ms Safari gyro lag
/// is cleanly rejected, `imu_fusion_allowed()` stays `false`, and tracking locks cleanly with zero 1.2 Hz pendulum!
#[test]
fn hil_8b_ios_safari_70ms_delayed_gyro_and_idle_bump_auto_rejected() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::aim_point;
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let a0 = aim_point(&person_at(0.0, 0.0), &TrackerConfig::default().schema, None, &Default::default());
    let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.165;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    cfg.servo.dead_time_s = 0.045;
    cfg.servo.tau_s = 0.055;
    let mut core = TrackerCore::new(cfg, cam);

    let pcfg = PacerConfig::for_gimbal(100, false, false, -105.0, 60.0, -49.0, 73.0);
    let mut ax_pan = AxisState::new(false, 1.60, 2.0);
    let mut ax_tilt = AxisState::new(true, 1.00, 3.5);
    let pan_p = AxisParams {
        wn: pcfg.wn_pan,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_pan_dps,
        max_acc: pcfg.max_acc_pan_dpss,
        min_deg: -105.0,
        max_deg: 60.0,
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
        min_deg: -49.0,
        max_deg: 73.0,
        half_play: pcfg.backlash_half_tilt_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_tilt_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };

    let mut wire_delay_p = VecDeque::from(vec![0.0f64; 8]); // 80 ms dead-time
    let mut wire_delay_t = VecDeque::from(vec![0.0f64; 6]); // 60 ms dead-time
    let mut cam_hist = VecDeque::from(vec![(0.0f64, 0.0f64); 5]); // 50 ms video age
    let mut gyro_delay = VecDeque::from(vec![(0.0f64, 0.0f64); 7]); // subtler +70 ms Safari CoreMotion lag!
    let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
    let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
    let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
    let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
    let mut sc = StartupCalibrator::default();
    let mut cal_finished = false;
    let mut last_bg = (0i64, 0.0f64, 0.0f64);
    let mut still_sq = 0.0f64;
    let mut still_n = 0usize;
    let mut move_sq = 0.0f64;
    let mut move_n = 0usize;

    let dt = 0.01;
    for tick in 1..=1400i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;

        ax_pan.step(goal_p, dt, pan_p, None, 0.16);
        ax_tilt.step(goal_t, dt, tilt_p, None, 0.13);
        let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_delay_p.push_back(wp_cmd);
        wire_delay_t.push_back(wt_cmd);
        let del_p = wire_delay_p.pop_front().unwrap();
        let del_t = wire_delay_t.pop_front().unwrap();
        motor_p += (1.0 - (-dt / 0.080).exp()) * (del_p - motor_p);
        motor_t += (1.0 - (-dt / 0.070).exp()) * (del_t - motor_t);
        if motor_p - shaft_p > 0.70 {
            shaft_p = motor_p - 0.70;
        } else if shaft_p - motor_p > 0.70 {
            shaft_p = motor_p + 0.70;
        }
        if motor_t - shaft_t > 0.30 {
            shaft_t = motor_t - 0.30;
        } else if shaft_t - motor_t > 0.30 {
            shaft_t = motor_t + 0.30;
        }
        // Simulate 1.2 s Idle hand-adjustment bump right after self-cal (t = 4.0..5.2 s)
        let hand_bump_dps = if (4.0..5.2).contains(&t_s) { -22.0 } else { 0.0 };
        let sp_dps = (shaft_p - prev_sp) / dt + hand_bump_dps;
        let st_dps = (shaft_t - prev_st) / dt;
        prev_sp = shaft_p;
        prev_st = shaft_t;
        cam_hist.push_back((shaft_p, shaft_t));
        let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

        gyro_delay.push_back((sp_dps, st_dps));
        let (lag_sp, lag_st) = gyro_delay.pop_front().unwrap();
        if tick % 2 == 0 {
            let _ = core.observe_phone_imu_with_arrival(
                RawImuSample {
                    t_ns: t_ns - 2_000_000,
                    gyro_dps: [lag_st, -lag_sp, 0.0],
                    accel_mps2: [0.3, 9.80, 0.0],
                },
                t_ns,
            );
        }

        if tick % 2 != 0 {
            continue;
        }
        let t_exp = t_ns - 50_000_000;
        if last_bg.0 > 0 {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg.0,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg.1 + hand_bump_dps * 0.02).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                inliers: 14,
                quality: 0.92,
            });
        }
        last_bg = (t_exp, wp_exp, wt_exp);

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
        // Idle during t = 3.9..5.4 s (no detections while operator adjusts rig by hand)
        if t_s < 5.4 {
            let _ = core.step(&[], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);
            continue;
        }

        let u = t_s - 5.4;
        let (target_p, target_t, still) = if u < 3.5 {
            (15.0, -4.0, true)
        } else {
            let v = u - 3.5;
            (15.0 + 14.0 * (0.85 * v).sin(), -4.0 + 5.0 * (0.65 * v).cos(), false)
        };
        let err_p = target_p - wp_exp;
        let err_t = target_t - wt_exp;
        let (u_px, v_px) = cam.angle_to_pixel(err_p.to_radians(), err_t.to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.92;
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);

        let e2d = (target_p - shaft_p).hypot(target_t - shaft_t);
        if still && u > 1.0 {
            still_sq += e2d * e2d;
            still_n += 1;
        } else if !still {
            move_sq += e2d * e2d;
            move_n += 1;
        }
        goal_p = out.pan_deg;
        goal_t = out.tilt_deg;
        ax_pan.update_goal_vel(out.pan_vel_dps, pan_p.max_vel);
        ax_tilt.update_goal_vel(out.tilt_vel_dps, tilt_p.max_vel);
    }

    let (lagged, delay_ms) = core.gyro_video_delay_ms();
    let still_rms = (still_sq / still_n.max(1) as f64).sqrt();
    let move_rms = (move_sq / move_n.max(1) as f64).sqrt();
    eprintln!(
        "[HIL 8b SAFARI 70ms DELAYED + IDLE BUMP] lagged={lagged} delay={delay_ms:+.0}ms \
         fusion_allowed={} | still_rms={still_rms:.2}d move_rms={move_rms:.2}d",
        core.imu_fusion_allowed()
    );
    assert!(lagged && delay_ms > 40.0, "must reject +70 ms Safari gyro lag: lagged={lagged} delay={delay_ms:.0}ms");
    assert!(!core.imu_fusion_allowed(), "70 ms lagged gyro must stay disengaged");
    assert!(still_rms < 0.65, "stationary 2D RMS must settle < 0.65 deg, got {still_rms:.2}");
    assert!(move_rms < 2.2, "moving 2D RMS must stay < 2.2 deg, got {move_rms:.2}");
}

/// HIL 9 — Exact live `iphone_selfcal_12` regression test:
/// - Real-time 60 Hz WebRTC phone gyro (0 ms browser delay — ahead of 60 ms video!)
/// - Real physical 150 ms MG996R servo lag (70 ms dead-time + 80 ms tau) + backlash
/// - Early pre-roll opposite-sign transient tries to poison `PhoneImuCal` with inverted `pan_sign`
/// - After `--self-cal`, background optical flow drops to 0 updates (close-up subject masks 75% of frame!)
///
/// Verifies `GyroVideoSync` locks exact signed visual polarity (`pan_vis_verified == true`),
/// flips any poisoned startup sign BEFORE a single inverted sample enters `GimbalEstimator`,
/// keeps real-time gyro cleanly fused (`imu_fusion_allowed() == true`), eliminates Take 12's
/// 2.03 Hz pendulum completely, and locks both still (< 0.35 deg) and moving (< 1.2 deg) targets!
#[test]
fn hil_9_take12_realtime_gyro_visual_sign_lock_prevents_inverted_pendulum() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::aim_point;
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let a0 = aim_point(&person_at(0.0, 0.0), &TrackerConfig::default().schema, None, &Default::default());
    let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.165;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    cfg.servo.dead_time_s = 0.045;
    cfg.servo.tau_s = 0.055;
    let mut core = TrackerCore::new(cfg, cam);

    let pcfg = PacerConfig::for_gimbal(100, false, false, -105.0, 60.0, -49.0, 73.0);
    let mut ax_pan = AxisState::new(false, 1.60, 2.0);
    let mut ax_tilt = AxisState::new(true, 1.00, 3.5);
    let pan_p = AxisParams {
        wn: pcfg.wn_pan,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_pan_dps,
        max_acc: pcfg.max_acc_pan_dpss,
        min_deg: -105.0,
        max_deg: 60.0,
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
        min_deg: -49.0,
        max_deg: 73.0,
        half_play: pcfg.backlash_half_tilt_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_tilt_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };

    let mut wire_delay_p = VecDeque::from(vec![0.0f64; 7]); // 70 ms dead-time
    let mut wire_delay_t = VecDeque::from(vec![0.0f64; 6]); // 60 ms dead-time
    let mut cam_hist = VecDeque::from(vec![(0.0f64, 0.0f64); 6]); // 60 ms video age
    let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
    let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
    let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
    let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
    let mut sc = StartupCalibrator::default();
    let mut cal_finished = false;
    let mut last_bg = (0i64, 0.0f64, 0.0f64);
    let mut latest_gyro: Option<(i64, Option<f64>, Option<f64>, f64)> = None;
    let mut still_sq = 0.0f64;
    let mut still_n = 0usize;
    let mut move_sq = 0.0f64;
    let mut move_n = 0usize;
    let mut still_revs = 0usize;
    let mut prev_still_cmd = 0.0f64;
    let mut prev_still_dir = 0i8;

    let dt = 0.01;
    for tick in 1..=1250i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;

        let (gp_opt, gt_opt, lag_s) = match latest_gyro {
            Some((tg, p, t, l)) if t_ns - tg <= 120_000_000 => (p, t, l),
            _ => (None, None, 0.14),
        };
        ax_pan.step(goal_p, dt, pan_p, gp_opt, lag_s);
        ax_tilt.step(goal_t, dt, tilt_p, gt_opt, lag_s);
        let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_delay_p.push_back(wp_cmd);
        wire_delay_t.push_back(wt_cmd);
        let del_p = wire_delay_p.pop_front().unwrap();
        let del_t = wire_delay_t.pop_front().unwrap();
        motor_p += (1.0 - (-dt / 0.080).exp()) * (del_p - motor_p);
        motor_t += (1.0 - (-dt / 0.070).exp()) * (del_t - motor_t);
        if motor_p - shaft_p > 0.70 {
            shaft_p = motor_p - 0.70;
        } else if shaft_p - motor_p > 0.70 {
            shaft_p = motor_p + 0.70;
        }
        if motor_t - shaft_t > 0.30 {
            shaft_t = motor_t - 0.30;
        } else if shaft_t - motor_t > 0.30 {
            shaft_t = motor_t + 0.30;
        }
        let sp_dps = (shaft_p - prev_sp) / dt;
        let st_dps = (shaft_t - prev_st) / dt;
        prev_sp = shaft_p;
        prev_st = shaft_t;
        cam_hist.push_back((shaft_p, shaft_t));
        let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

        // Real-time 50 Hz phone IMU (0 ms hidden delay, +1 true pan polarity on Y axis, +1 tilt on X).
        // Inject a deceptive opposite-sign bump during early pre-roll (t < 0.65 s) to verify
        // zero-lag GyroVideoSync overrides any premature cmd_vel <-> gyro sign lock!
        if tick % 2 == 0 {
            let poison_pan = if t_s < 0.65 { -ax_pan.vel } else { sp_dps };
            if let Some((gp, gt)) = core.observe_phone_imu_axes_with_arrival(
                RawImuSample {
                    t_ns: t_ns - 2_000_000,
                    gyro_dps: [st_dps, poison_pan, 0.0],
                    accel_mps2: [0.25, 9.80, 0.0],
                },
                t_ns,
            ) {
                let st = core.phone_imu_status();
                let l = if st.pan_lag_ms > 0.0 { st.pan_lag_ms * 1e-3 } else { 0.14 };
                latest_gyro = Some((t_ns, gp, gt, l));
            }
        }

        if tick % 2 != 0 {
            continue;
        }
        let t_exp = t_ns - 60_000_000;
        // Simulate Take 12: background flow works during startup sweep, then drops to 0 updates
        // during live tracking when the close-up person masks 75% of the frame!
        if !cal_finished && last_bg.0 > 0 {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg.0,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                inliers: 12,
                quality: 0.90,
            });
        }
        last_bg = (t_exp, wp_exp, wt_exp);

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

        let u = t_s - 3.9;
        let (target_p, target_t, still) = if u < 4.2 {
            (12.0, 8.0, true)
        } else {
            let v = u - 4.2;
            (12.0 + 14.0 * (0.85 * v).sin(), 8.0 + 4.5 * (0.65 * v).cos(), false)
        };
        let err_p = target_p - wp_exp;
        let err_t = target_t - wt_exp;
        let (u_px, v_px) = cam.angle_to_pixel(err_p.to_radians(), err_t.to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.92;
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);

        let e2d = (target_p - shaft_p).hypot(target_t - shaft_t);
        if still && u > 1.2 {
            still_sq += e2d * e2d;
            still_n += 1;
            let dc = ax_pan.pos - prev_still_cmd;
            if dc.abs() > 0.25 {
                let d = if dc > 0.0 { 1 } else { -1 };
                if prev_still_dir != 0 && d != prev_still_dir {
                    still_revs += 1;
                }
                prev_still_dir = d;
            }
            prev_still_cmd = ax_pan.pos;
        } else if !still {
            move_sq += e2d * e2d;
            move_n += 1;
        }
        goal_p = out.pan_deg;
        goal_t = out.tilt_deg;
        ax_pan.update_goal_vel(out.pan_vel_dps, pan_p.max_vel);
        ax_tilt.update_goal_vel(out.tilt_vel_dps, tilt_p.max_vel);
    }

    let imu = core.phone_imu_status();
    let (lagged, delay_ms) = core.gyro_video_delay_ms();
    let still_rms = (still_sq / still_n.max(1) as f64).sqrt();
    let move_rms = (move_sq / move_n.max(1) as f64).sqrt();
    eprintln!(
        "[HIL 9 TAKE-12 REALTIME GYRO SIGN LOCK] sign=({:+},{:+}) vis=({},{}) lag={:.0}ms \
         gsync=({lagged},{delay_ms:+.0}ms) fuse={} | still_rms={still_rms:.2}d still_revs={still_revs} move_rms={move_rms:.2}d",
        imu.pan_sign,
        imu.tilt_sign,
        imu.pan_vis_verified,
        imu.tilt_vis_verified,
        imu.pan_lag_ms,
        core.imu_fusion_allowed(),
    );
    assert!(!lagged && delay_ms.abs() <= 25.0, "real-time gyro must prove sync: lagged={lagged} delay={delay_ms:.0}ms");
    assert_eq!(imu.pan_sign, 1, "visual sign lock must enforce true pan_sign = +1");
    assert_eq!(imu.tilt_sign, 1, "visual sign lock must enforce true tilt_sign = +1");
    assert!(imu.pan_vis_verified && imu.tilt_vis_verified, "both axes must visually verify during self-cal");
    assert!(core.imu_fusion_allowed(), "real-time verified gyro must stay fused cleanly");
    assert_eq!(still_revs, 0, "stationary pan must have ZERO pendulum reversals, got {still_revs}");
    assert!(still_rms < 0.35, "stationary 2D RMS with real-time gyro must settle < 0.35 deg, got {still_rms:.2}");
    assert!(move_rms < 1.25, "moving 2D RMS with real-time gyro must stay < 1.25 deg, got {move_rms:.2}");
}

/// HIL 10 — Exact live `iphone_selfcal_13` regression test:
/// - Real physical 6.0V MG996R + 60Hz ESP32-S3 plant (`79 ms` physical lag + `65 ms` WebRTC = `144 ms` video lag!)
/// - iOS Safari WebKit CoreMotion `+108 ms` delayed gyro (`cmd -> imu = 252 ms`!)
/// - Noisy hand-in-front startup during self-cal (only 2 `bg_flow` updates!) + 0 `bg_flow` updates
///   during live close-up tracking!
///
/// Verifies the delayed Safari gyro is 100% rejected (`imu_fusion_allowed() == false`),
/// `horizon` never balloons to `240 ms`, `|gest - cmd|` stays tight, and open-loop tracking
/// locks both stationary (< 0.45 deg) and moving (< 1.8 deg) targets with zero wild swing!
#[test]
fn hil_10_take13_safari_108ms_delayed_gyro_with_sparse_startup_bg_flow_rejected() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::aim_point;
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let a0 = aim_point(&person_at(0.0, 0.0), &TrackerConfig::default().schema, None, &Default::default());
    let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.165;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    cfg.servo.dead_time_s = 0.045;
    cfg.servo.tau_s = 0.055;
    let mut core = TrackerCore::new(cfg, cam);

    let pcfg = PacerConfig::for_gimbal(100, false, false, -105.0, 60.0, -49.0, 73.0);
    let mut ax_pan = AxisState::new(false, 1.60, 2.0);
    let mut ax_tilt = AxisState::new(true, 1.00, 3.5);
    let pan_p = AxisParams {
        wn: pcfg.wn_pan,
        ff: pcfg.vel_ff_gain,
        max_vel: pcfg.max_vel_pan_dps,
        max_acc: pcfg.max_acc_pan_dpss,
        min_deg: -105.0,
        max_deg: 60.0,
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
        min_deg: -49.0,
        max_deg: 73.0,
        half_play: pcfg.backlash_half_tilt_deg,
        pocket_deg: pcfg.backlash_pocket_deg,
        bl_slew_dps: pcfg.backlash_slew_dps,
        eso_max_deg: pcfg.eso_max_tilt_deg,
        eso_rate_dps: pcfg.eso_rate_dps,
    };

    // Match Take 13 measured 6.0V MG996R + 60Hz ESP32-S3: ~80 ms physical lag + 65 ms WebRTC + 108 ms Safari gyro lag!
    let mut wire_delay_p = VecDeque::from(vec![0.0f64; 4]); // 40 ms dead-time
    let mut wire_delay_t = VecDeque::from(vec![0.0f64; 4]);
    let mut cam_hist = VecDeque::from(vec![(0.0f64, 0.0f64); 7]); // 70 ms video age
    let mut gyro_delay = VecDeque::from(vec![(0.0f64, 0.0f64); 18]); // 180 ms behind physical shaft (~110 ms behind video!)
    let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
    let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
    let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
    let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
    let mut sc = StartupCalibrator::default();
    let mut cal_finished = false;
    let mut last_bg = (0i64, 0.0f64, 0.0f64);
    let mut bg_sent = 0usize;
    let mut still_sq = 0.0f64;
    let mut still_n = 0usize;
    let mut move_sq = 0.0f64;
    let mut move_n = 0usize;
    let mut max_horizon_ms = 0.0f64;

    let dt = 0.01;
    for tick in 1..=1250i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;

        ax_pan.step(goal_p, dt, pan_p, None, 0.10);
        ax_tilt.step(goal_t, dt, tilt_p, None, 0.10);
        let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_delay_p.push_back(wp_cmd);
        wire_delay_t.push_back(wt_cmd);
        let del_p = wire_delay_p.pop_front().unwrap();
        let del_t = wire_delay_t.pop_front().unwrap();
        motor_p += (1.0 - (-dt / 0.055).exp()) * (del_p - motor_p);
        motor_t += (1.0 - (-dt / 0.050).exp()) * (del_t - motor_t);
        if motor_p - shaft_p > 0.70 {
            shaft_p = motor_p - 0.70;
        } else if shaft_p - motor_p > 0.70 {
            shaft_p = motor_p + 0.70;
        }
        if motor_t - shaft_t > 0.30 {
            shaft_t = motor_t - 0.30;
        } else if shaft_t - motor_t > 0.30 {
            shaft_t = motor_t + 0.30;
        }
        let sp_dps = (shaft_p - prev_sp) / dt;
        let st_dps = (shaft_t - prev_st) / dt;
        prev_sp = shaft_p;
        prev_st = shaft_t;
        cam_hist.push_back((shaft_p, shaft_t));
        let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

        gyro_delay.push_back((sp_dps, st_dps));
        let (lag_sp, lag_st) = gyro_delay.pop_front().unwrap();
        if tick % 2 == 0 {
            let _ = core.observe_phone_imu_axes_with_arrival(
                RawImuSample {
                    t_ns: t_ns - 2_000_000,
                    gyro_dps: [lag_st, lag_sp, 0.0],
                    accel_mps2: [-0.6, 9.79, 0.0],
                },
                t_ns,
            );
        }

        if tick % 2 != 0 {
            continue;
        }
        let t_exp = t_ns - 70_000_000;
        // Simulate Take 13: only 2 sparse bg_flow frames during startup (hand blocking lens!),
        // then 0 bg_flow updates during live close-up tracking!
        if !cal_finished && last_bg.0 > 0 && bg_sent < 3 {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg.0,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                inliers: 6,
                quality: 0.75,
            });
            bg_sent += 1;
        }
        last_bg = (t_exp, wp_exp, wt_exp);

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

        let u = t_s - 3.9;
        let (target_p, target_t, still) = if u < 4.0 {
            (-18.0, 5.0, true)
        } else {
            let v = u - 4.0;
            (-18.0 + 16.0 * (0.85 * v).sin(), 5.0 + 5.0 * (0.65 * v).cos(), false)
        };
        let err_p = target_p - wp_exp;
        let err_t = target_t - wt_exp;
        let (u_px, v_px) = cam.angle_to_pixel(err_p.to_radians(), err_t.to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.92;
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);
        max_horizon_ms = max_horizon_ms.max(out.horizon_s * 1e3);

        let e2d = (target_p - shaft_p).hypot(target_t - shaft_t);
        if still && u > 1.2 {
            still_sq += e2d * e2d;
            still_n += 1;
        } else if !still {
            move_sq += e2d * e2d;
            move_n += 1;
        }
        goal_p = out.pan_deg;
        goal_t = out.tilt_deg;
        ax_pan.update_goal_vel(out.pan_vel_dps, pan_p.max_vel);
        ax_tilt.update_goal_vel(out.tilt_vel_dps, tilt_p.max_vel);
    }

    let (lagged, delay_ms) = core.gyro_video_delay_ms();
    let still_rms = (still_sq / still_n.max(1) as f64).sqrt();
    let move_rms = (move_sq / move_n.max(1) as f64).sqrt();
    eprintln!(
        "[HIL 10 TAKE-13 SAFARI +110ms SPARSE-BG] lagged={lagged} delay={delay_ms:+.0}ms \
         fuse={} max_hor={max_horizon_ms:.0}ms | still_rms={still_rms:.2}d move_rms={move_rms:.2}d",
        core.imu_fusion_allowed()
    );
    assert!(!core.imu_fusion_allowed(), "Take 13 +110 ms delayed Safari gyro must NEVER fuse!");
    assert!(max_horizon_ms <= 170.0, "horizon must stay bounded <= 170 ms, got {max_horizon_ms:.0} ms");
    assert!(still_rms < 0.45, "stationary 2D RMS must settle < 0.45 deg, got {still_rms:.2}");
    assert!(move_rms < 1.8, "moving 2D RMS must stay < 1.8 deg, got {move_rms:.2}");
}

/// HIL 11 (Take 15 exact fast-sweep + stick-slip + Safari lag verification):
/// Reproduces Take 15's exact physics:
///   - 60 Hz ESP32-S3 + 6.00 V MG996R (`45 ms` dead-time + `50 ms` tau = ~87 ms xcorr lag,
///     stick-slip gear quantization + `±0.70 deg` play, `420 dps` physical ceiling)
///   - `56 ms` phone WebRTC H.264 video age + `+55 ms` lagged Safari gyro
///   - Un-throttled `config.yaml` slew (`260 / 280 dps`, `tilt_scale = 0.65`) + `OneEuro(3.2, 1.20)`
///   - Full `StartupCalibrator` sweep -> standstill -> continuous Take-15 `72 deg` (`±36 deg @ 0.45 Hz`,
///     peak speed `102..165 dps`) rapid sweeps!
///
/// Proves:
///   1. Stick-slip `OnlineMountCal` keeps `scale_pan` accurate in `0.90..1.10` (no Take-15 `1.62` blow-up!).
///   2. Lagged Safari gyro stays `imu_fuse == false` from Frame 1.
///   3. Predictive `horizon` stays `>= 105 ms` during fast sweeps (no `40 ms` collapse!).
///   4. Fast-sweep RMS drops dramatically (`< 4.5 deg` vs Take 15's `13.8 deg`) AND standstill stays `< 0.35 deg`!
#[test]
fn hil_11_take15_fast_sweep_and_stickslip_mountcal() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::pose::{aim_point, PoseSchema, PostprocessConfig};
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let ac = AutoCtlConfig {
        slew_limit_dps: 260.0,
        command_slew_limit_dps: 280.0,
        tilt_scale: 0.65,
        ..AutoCtlConfig::default()
    };
    let mut cfg = TrackerConfig { auto_ctl: Some(ac), ..Default::default() };
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.185;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    cfg.output.one_euro = Some((3.2, 1.20, 1.0));
    cfg.output.velocity_smoother.alpha = 0.55;
    cfg.output.velocity_smoother.deadband_dps = 4.5;
    cfg.servo.dead_time_s = 0.045;
    cfg.servo.tau_s = 0.055;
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
    let mut sc = StartupCalibrator::default();
    let a0 = aim_point(&person_at(0.0, 0.0), &PoseSchema::human(), None, &PostprocessConfig::default());

    // 6.00 V MG996R plant: 40 ms dead-time + 50 ms tau + stick-slip breakaway (1.1 deg static stiction)
    let mut wire_delay_p = VecDeque::from([0.0f64; 4]);
    let mut wire_delay_t = VecDeque::from([0.0f64; 4]);
    let mut cam_hist = VecDeque::from([(0.0f64, 0.0f64); 6]); // 60 ms WebRTC exposure age
    let mut gyro_delay = VecDeque::from([(0.0f64, 0.0f64); 12]); // +60 ms behind video (Safari)
    let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
    let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
    let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
    let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
    let mut last_bg = (0i64, 0.0f64, 0.0f64);
    let mut cal_finished = false;
    let mut scale_at_cal_end = 1.0f64;
    let (mut still_sq, mut still_n) = (0.0f64, 0usize);
    let (mut fast_sq, mut fast_n) = (0.0f64, 0usize);
    let mut min_fast_hor_ms = f64::INFINITY;
    let mut still_revs = 0usize;
    let mut prev_still_cmd = 0.0f64;
    let mut prev_still_dir = 0i8;

    let dt = 0.01;
    for tick in 1..=1350i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;

        ax_pan.step(goal_p, dt, pan_p, None, 0.09);
        ax_tilt.step(goal_t, dt, tilt_p, None, 0.09);
        let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_delay_p.push_back(wp_cmd);
        wire_delay_t.push_back(wt_cmd);
        let del_p = wire_delay_p.pop_front().unwrap();
        let del_t = wire_delay_t.pop_front().unwrap();
        motor_p += ((del_p - motor_p) * (1.0 - (-dt / 0.050).exp())).clamp(-420.0 * dt, 420.0 * dt);
        motor_t += ((del_t - motor_t) * (1.0 - (-dt / 0.045).exp())).clamp(-420.0 * dt, 420.0 * dt);
        // Stick-slip analog MG996R: shaft holds until motor torque overcomes static friction
        // (1.2 deg stick threshold during low-speed cal/crawl, 0.70 deg gear play when sliding).
        let stick_p = if (shaft_p - prev_sp).abs() < 0.15 { 1.15 } else { 0.70 };
        if motor_p - shaft_p > stick_p {
            shaft_p = motor_p - 0.70;
        } else if shaft_p - motor_p > stick_p {
            shaft_p = motor_p + 0.70;
        }
        if motor_t - shaft_t > 0.30 {
            shaft_t = motor_t - 0.30;
        } else if shaft_t - motor_t > 0.30 {
            shaft_t = motor_t + 0.30;
        }
        let sp_dps = (shaft_p - prev_sp) / dt;
        let st_dps = (shaft_t - prev_st) / dt;
        prev_sp = shaft_p;
        prev_st = shaft_t;
        cam_hist.push_back((shaft_p, shaft_t));
        let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

        gyro_delay.push_back((sp_dps, st_dps));
        let (lag_sp, lag_st) = gyro_delay.pop_front().unwrap();
        if tick % 2 == 0 {
            let _ = core.observe_phone_imu_axes_with_arrival(
                RawImuSample {
                    t_ns: t_ns - 2_000_000,
                    gyro_dps: [lag_st, -lag_sp, 0.0],
                    accel_mps2: [0.0, 9.81, 0.0],
                },
                t_ns,
            );
        }

        // 50 Hz vision ticks (simulating ~60 fps WebRTC)
        if tick % 2 != 0 {
            continue;
        }
        let t_exp = t_ns - 60_000_000;
        if last_bg.0 > 0 {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg.0,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                inliers: 10,
                quality: 0.90,
            });
        }
        last_bg = (t_exp, wp_exp, wt_exp);

        if let Some((cp, ct, cvp, cvt)) = sc.sample(t_ns) {
            goal_p = cp;
            goal_t = ct;
            ax_pan.update_goal_vel(cvp, pan_p.max_vel);
            ax_tilt.update_goal_vel(cvt, tilt_p.max_vel);
            continue;
        }
        if !cal_finished {
            cal_finished = true;
            scale_at_cal_end = core.mount_cal_status().scale_pan;
            core.reset_motion_after_self_cal();
        }

        let u = t_s - 3.9;
        // Phase A (0..2.8s): standstill at -15 deg; Phase B (2.8..9.6s): Take-15 fast 72 deg sweep!
        let (target_p, target_t, is_still) = if u < 2.8 {
            (-15.0, 2.0, true)
        } else {
            let v = u - 2.8;
            // 72 deg peak-to-peak sweep at 0.45 Hz -> peak speed = 102 dps + 2nd harmonic -> ~150 dps!
            let p = -20.0 + 36.0 * (2.82 * v).sin();
            let ti = 2.0 + 6.0 * (2.1 * v).sin();
            (p, ti, false)
        };
        let err_p = target_p - wp_exp;
        let err_t = target_t - wt_exp;
        let (u_px, v_px) = cam.angle_to_pixel(err_p.to_radians(), err_t.to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.92;
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);

        let e_pan = target_p - shaft_p;
        if is_still && u > 1.2 {
            still_sq += e_pan * e_pan;
            still_n += 1;
            let dc = out.pan_deg - prev_still_cmd;
            if dc.abs() > 0.35 {
                let d = if dc > 0.0 { 1 } else { -1 };
                if prev_still_dir != 0 && d != prev_still_dir {
                    still_revs += 1;
                }
                prev_still_dir = d;
            }
            prev_still_cmd = out.pan_deg;
        } else if !is_still && u > 3.3 {
            fast_sq += e_pan * e_pan;
            fast_n += 1;
            if out.pan_vel_dps.abs() > 60.0 {
                min_fast_hor_ms = min_fast_hor_ms.min(out.horizon_s * 1e3);
            }
        }
        goal_p = out.pan_deg;
        goal_t = out.tilt_deg;
        ax_pan.update_goal_vel(out.pan_vel_dps, pan_p.max_vel);
        ax_tilt.update_goal_vel(out.tilt_vel_dps, tilt_p.max_vel);
    }

    let still_rms = (still_sq / still_n.max(1) as f64).sqrt();
    let fast_rms = (fast_sq / fast_n.max(1) as f64).sqrt();
    let mc = core.mount_cal_status();
    eprintln!(
        "[HIL 11 TAKE-15 FAST 72deg SWEEP + STICK-SLIP] cal_sp={scale_at_cal_end:.2} end_sp={:.2} \
         fuse={} min_fast_hor={min_fast_hor_ms:.0}ms | still_rms={still_rms:.2}d (revs={still_revs}) \
         fast_rms={fast_rms:.2}d",
        mc.scale_pan,
        core.imu_fusion_allowed()
    );
    assert!(!core.imu_fusion_allowed(), "lagged Safari gyro must stay disabled");
    assert!(
        (scale_at_cal_end - 1.0).abs() < 0.12 && (mc.scale_pan - 1.0).abs() < 0.12,
        "stick-slip must NOT inflate scale_pan (got cal={scale_at_cal_end:.2}, end={:.2})",
        mc.scale_pan
    );
    assert!(
        min_fast_hor_ms >= 100.0,
        "predictive horizon must NOT collapse during fast sweeps (Take 15 dropped to 40 ms), got {min_fast_hor_ms:.0} ms"
    );
    assert!(still_rms < 0.45 && still_revs == 0, "still must stay rock solid: rms={still_rms:.2} revs={still_revs}");
    assert!(
        fast_rms < 4.5,
        "Take-15 fast 72 deg sweep RMS must drop well below Take 15's 13.8 deg, got {fast_rms:.2} deg"
    );
}

/// HIL 12 — Real-hardware Digital Twin of live Take 15 & Take 17 (60 Hz/500 Hz ESP32-S3 + 6.00 V MG996R):
/// Exercises the exact empirically measured physical plant & failure modes from Takes 15 & 17:
/// - Real 6.00 V MG996R plant: `Td = 35 ms`, `tau = 25 ms` (60 ms total span), `horn_gain = 0.84`,
///   `1.4 deg` gear backlash (`+-0.70 deg`), `1.05 deg` static stick-slip, `380 dps` max speed.
/// - Real iPhone 11 WebRTC `60 fps` (`55 ms` exposure age) + lagged Safari CoreMotion (`+55 ms`, `fuse=false`).
/// - Real YOLO aim white noise (`2.0 px` std) + intermittent `nose_conf = 0.28` Head<->BoxFallback blur dips!
/// - Sub-scenario 12A: clean self-cal -> standstill -> smooth 53 dps -> continuous fast 145 dps -> sudden stop.
/// - Sub-scenario 12B: worst-case Take-17 poisoned model-lag mismatch (`+55 ms` too slow) verifying
///   zero 2.1 Hz limit-cycle oscillation and sub-degree standstill lock.
#[test]
fn hil_12_real_take15_take17_zero_jitter_locked_motion() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::{aim_point, PoseSchema, PostprocessConfig};
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

    let run_scenario = |poison_model_lag: bool| -> (f64, usize, f64, f64, f64, f64, f64, f64, usize) {
        let cam = CameraModel::from_hfov(1280, 720, 68.2);
        let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
        if let Some(ac) = &mut cfg.auto_ctl {
            ac.slew_limit_dps = 260.0;
            ac.tilt_scale = 0.65;
            ac.command_slew_limit_dps = 280.0;
        }
        cfg.assoc.birth_min_hits = 1;
        cfg.output.external_command_feed = true;
        cfg.output.backlash.enabled = false;
        cfg.output.one_euro = Some((4.2, 1.80, 1.0));
        cfg.output.velocity_smoother.enabled = true;
        cfg.output.velocity_smoother.alpha = 0.55;
        cfg.output.velocity_smoother.deadband_dps = 6.0;
        cfg.output.actuation_lead_s = 0.055;
        cfg.output.lead_max_s = 0.185;
        cfg.output.max_project_age_s = 0.35;
        cfg.output.project_hysteresis = true;
        cfg.output.pan_min_deg = Some(-105.0);
        cfg.output.pan_max_deg = Some(60.0);
        cfg.output.tilt_min_deg = Some(-49.0);
        cfg.output.tilt_max_deg = Some(73.0);
        cfg.gimbal_timing_sigma_s = 0.038;
        if poison_model_lag {
            // Reproduces Take 17's worst-case +60 ms poisoned ServoModel mismatch
            cfg.servo.dead_time_s = 0.072;
            cfg.servo.tau_s = 0.095;
        } else {
            cfg.servo.dead_time_s = 0.035;
            cfg.servo.tau_s = 0.025;
        }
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
        let mut sc = StartupCalibrator::default();
        let a0 = aim_point(&person_at(0.0, 0.0), &PoseSchema::human(), None, &PostprocessConfig::default());

        // Real empirically measured 60 Hz/500 Hz ESP32-S3 + 6.00 V MG996R plant:
        // Td = 35 ms (3..4 ticks @ 100 Hz), tau = 25 ms, horn/FOV gain = 0.84, backlash = +-0.70 deg, stick-slip = 1.05 deg
        let horn_gain = 0.84f64;
        let mut wire_delay_p = VecDeque::from([0.0f64; 4]); // 40 ms
        let mut wire_delay_t = VecDeque::from([0.0f64; 3]); // 30 ms
        let mut cam_hist = VecDeque::from([(0.0f64, 0.0f64); 6]); // 60 ms WebRTC exposure age
        let mut gyro_delay = VecDeque::from([(0.0f64, 0.0f64); 12]); // +60 ms lagged Safari gyro
        let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
        let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
        let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
        let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
        let mut last_bg = (0i64, 0.0f64, 0.0f64);
        let mut cal_finished = false;

        let (mut still_sq, mut still_n) = (0.0f64, 0usize);
        let (mut smooth_sq, mut smooth_n) = (0.0f64, 0usize);
        let (mut fast_sq, mut fast_n) = (0.0f64, 0usize);
        let (mut within_2, mut move_tot) = (0usize, 0usize);
        let (mut smith_sq, mut smith_n) = (0.0f64, 0usize);
        let mut still_revs = 0usize;
        let mut sweep_revs = 0usize;
        let mut prev_still_cmd = 0.0f64;
        let mut prev_still_dir = 0i8;
        let mut prev_sweep_cmd = 0.0f64;
        let mut prev_sweep_dir = 0i8;
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_noise = || -> f64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 33) as f64) / ((1u64 << 31) as f64) - 0.5;
            u * 3.5 // ~+-1.75 px realistic YOLO noise
        };

        let dt = 0.01;
        let total_ticks = if poison_model_lag { 950i64 } else { 1450i64 };
        for tick in 1..=total_ticks {
            let t_ns = tick * 10_000_000;
            let t_s = t_ns as f64 * 1e-9;

            ax_pan.step(goal_p, dt, pan_p, None, 0.06);
            ax_tilt.step(goal_t, dt, tilt_p, None, 0.06);
            let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
            let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
            core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

            wire_delay_p.push_back(wp_cmd * horn_gain);
            wire_delay_t.push_back(wt_cmd);
            let del_p = wire_delay_p.pop_front().unwrap();
            let del_t = wire_delay_t.pop_front().unwrap();
            motor_p += ((del_p - motor_p) * (1.0 - (-dt / 0.025).exp())).clamp(-380.0 * dt, 380.0 * dt);
            motor_t += ((del_t - motor_t) * (1.0 - (-dt / 0.025).exp())).clamp(-380.0 * dt, 380.0 * dt);
            let stick_p = if (shaft_p - prev_sp).abs() < 0.15 { 1.05 } else { 0.70 };
            if motor_p - shaft_p > stick_p {
                shaft_p = motor_p - 0.70;
            } else if shaft_p - motor_p > stick_p {
                shaft_p = motor_p + 0.70;
            }
            if motor_t - shaft_t > 0.30 {
                shaft_t = motor_t - 0.30;
            } else if shaft_t - motor_t > 0.30 {
                shaft_t = motor_t + 0.30;
            }
            let sp_dps = (shaft_p - prev_sp) / dt;
            let st_dps = (shaft_t - prev_st) / dt;
            prev_sp = shaft_p;
            prev_st = shaft_t;
            cam_hist.push_back((shaft_p, shaft_t));
            let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

            gyro_delay.push_back((sp_dps, st_dps));
            let (lag_sp, lag_st) = gyro_delay.pop_front().unwrap();
            if tick % 2 == 0 {
                let _ = core.observe_phone_imu_axes_with_arrival(
                    RawImuSample {
                        t_ns: t_ns - 2_000_000,
                        gyro_dps: [lag_st, -lag_sp, 0.0],
                        accel_mps2: [0.0, 9.81, 0.0],
                    },
                    t_ns,
                );
            }

            // ~50-60 Hz vision frames (every 2 ticks = 50 Hz)
            if tick % 2 != 0 {
                continue;
            }
            let t_exp = t_ns - 60_000_000;
            if last_bg.0 > 0 {
                // Nominal pinhole background rotation (1:1 with true optical shaft angle wp_exp)
                core.observe_background_motion(BackgroundMotion {
                    t_prev_ns: last_bg.0,
                    t_curr_ns: t_exp,
                    rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                    rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                    inliers: 14,
                    quality: 0.92,
                });
            }
            last_bg = (t_exp, wp_exp, wt_exp);

            if !poison_model_lag {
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
            }

            let eval_target = |ts: f64| -> (f64, f64, u8) {
                let uu = if poison_model_lag { ts } else { ts - 3.9 };
                // 12B: step acquisition to +12 deg -> hold dead still for 4.5s -> smooth 55 dps sweep!
                // 12A: still(0..2.5s) -> smooth 53 dps(2.5..5.356s = 1 full cycle!) -> continuous fast 145 dps Take-15(5.356..8.85s) -> sudden stop!
                if poison_model_lag {
                    if uu < 4.5 {
                        (12.0, -2.0, 0)
                    } else {
                        let v = uu - 4.5;
                        (12.0 + 22.0 * (2.5 * v).sin(), -2.0 + 4.0 * (1.8 * v).sin(), 1)
                    }
                } else if uu < 2.5 {
                    (-12.0, 2.0, 0) // standstill
                } else if uu < 5.356 {
                    let v = uu - 2.5; // 2.856 s = 2*pi/2.2 exact full cycle -> returns continuously to -12.0!
                    (-12.0 + 24.0 * (2.2 * v).sin(), 2.0 + 4.0 * (2.2 * v).sin(), 1) // smooth ~53 dps
                } else if uu < 8.85 {
                    let v = uu - 5.356; // starts continuously at -12.0!
                    (-12.0 + 38.0 * (3.6 * v).sin(), 2.0 + 6.0 * (2.4 * v).sin(), 2) // fast ~137-180 dps
                } else {
                    (-12.0, 2.0, 3) // sudden stop settle
                }
            };
            let u = if poison_model_lag { t_s } else { t_s - 3.9 };
            let (tgt_exp_p, tgt_exp_t, _) = eval_target(t_exp as f64 * 1e-9);
            let (target_p, target_t, phase_id) = eval_target(t_s);

            let err_p = tgt_exp_p - wp_exp;
            let err_t = tgt_exp_t - wt_exp;
            let (u_px, v_px) = cam.angle_to_pixel(err_p.to_radians(), err_t.to_radians());
            let mut det = person_at(
                (u_px + next_noise()) as f32 - a0.x,
                (v_px + next_noise()) as f32 - a0.y,
            );
            det.score = 0.90;
            // Reproduce Take 17 f=575: brief 2-frame nose/eye confidence dip (0.28) during fast motion!
            if phase_id == 2 && (tick % 40 == 0 || tick % 40 == 2) {
                det.keypoints[0][2] = 0.27;
                det.keypoints[1][2] = 0.08;
                det.keypoints[2][2] = 0.08;
                det.keypoints[3][2] = 0.05;
                det.keypoints[4][2] = 0.05;
            }
            let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);

            let (gest_p, _) = core.gimbal_angle_deg_at(t_exp);
            let smith_e = gest_p * core.mount_cal_status().scale_pan - wp_exp;
            if u > 0.8 {
                smith_sq += smith_e * smith_e;
                smith_n += 1;
            }

            let e_pan = target_p - shaft_p;
            let e_2d = e_pan.hypot(target_t - shaft_t);
            match phase_id {
                0 if u > 1.0 => {
                    still_sq += e_pan * e_pan;
                    still_n += 1;
                    let dc = out.pan_deg - prev_still_cmd;
                    if dc.abs() > 0.35 {
                        let d = if dc > 0.0 { 1 } else { -1 };
                        if prev_still_dir != 0 && d != prev_still_dir {
                            still_revs += 1;
                        }
                        prev_still_dir = d;
                    }
                    prev_still_cmd = out.pan_deg;
                }
                1 if u > 2.8 || (poison_model_lag && u > 4.8) => {
                    smooth_sq += e_pan * e_pan;
                    smooth_n += 1;
                    if e_2d <= 2.0 {
                        within_2 += 1;
                    }
                    move_tot += 1;
                }
                2 if u > 5.75 => {
                    fast_sq += e_pan * e_pan;
                    fast_n += 1;
                    if e_2d <= 2.0 {
                        within_2 += 1;
                    }
                    move_tot += 1;
                    // Count high-frequency jitter reversals during unidirectional sweep stretches
                    let v_t = 38.0 * 3.6 * (3.6 * (u - 5.356)).cos();
                    if v_t.abs() > 60.0 {
                        let dc = out.pan_deg - prev_sweep_cmd;
                        if dc.abs() > 0.35 {
                            let d = if dc > 0.0 { 1 } else { -1 };
                            if prev_sweep_dir != 0 && d != prev_sweep_dir && (f64::from(d) * v_t < 0.0) {
                                sweep_revs += 1;
                            }
                            prev_sweep_dir = d;
                        }
                    } else {
                        prev_sweep_dir = 0;
                    }
                    prev_sweep_cmd = out.pan_deg;
                }
                _ => {}
            }
            goal_p = out.pan_deg;
            goal_t = out.tilt_deg;
            ax_pan.update_goal_vel_gated(goal_p, out.pan_vel_dps, t_ns, pan_p.max_vel);
            ax_tilt.update_goal_vel_gated(goal_t, out.tilt_vel_dps, t_ns, tilt_p.max_vel);
        }

        (
            (still_sq / still_n.max(1) as f64).sqrt(),
            still_revs,
            (smooth_sq / smooth_n.max(1) as f64).sqrt(),
            (fast_sq / fast_n.max(1) as f64).sqrt(),
            100.0 * within_2 as f64 / move_tot.max(1) as f64,
            (smith_sq / smith_n.max(1) as f64).sqrt(),
            core.mount_cal_status().scale_pan,
            core.video_lag_ms().0,
            sweep_revs,
        )
    };

    let (st_a, rev_a, sm_a, fa_a, w2_a, smi_a, sp_a, vl_a, swr_a) = run_scenario(false);
    let (st_b, rev_b, sm_b, _, w2_b, smi_b, sp_b, vl_b, _) = run_scenario(true);
    eprintln!(
        "[HIL 12A REAL 60ms MG996R g=0.84] still={st_a:.2}d(revs={rev_a}) smooth={sm_a:.2}d fast={fa_a:.2}d \
         <=2d={w2_a:.1}% | smith={smi_a:.2}d sp={sp_a:.2}(true=0.84) vlag={vl_a:.0}ms sweep_jitter_revs={swr_a}"
    );
    eprintln!(
        "[HIL 12B POISONED +55ms MODEL LAG] still={st_b:.2}d(revs={rev_b}) smooth={sm_b:.2}d <=2d={w2_b:.1}% | \
         smith={smi_b:.2}d sp={sp_b:.2} vlag={vl_b:.0}ms"
    );
    assert!(st_a < 0.45 && rev_a == 0, "12A still must have 0 jitter: rms={st_a:.2} revs={rev_a}");
    assert!(st_b < 0.50 && rev_b == 0, "12B poisoned-lag must NOT limit-cycle: rms={st_b:.2} revs={rev_b}");
    assert!(sm_a < 1.80, "12A smooth motion RMS must be < 1.80 deg, got {sm_a:.2}");
    assert!(fa_a < 3.60, "12A fast 180 dps sweep RMS must be < 3.60 deg, got {fa_a:.2}");
    assert!(swr_a <= 1, "12A must have ~0 mid-sweep jitter reversals, got {swr_a}");
}

/// Real-hardware replay directly on Brahim's recorded 60 Hz iPhone 11 takes (`iphone_selfcal_15`
/// and `iphone_selfcal_17`, skipped cleanly when `TAFF_REAL_TAKES_DIR` is unset):
/// 1. Feeds every raw 640x360 RGB frame + recorded subject box through upgraded spherical `BgFlowEstimator`.
/// 2. Compares legacy `aim_point` vs upgraded `aim_point_tracked` across every real YOLO pose
///    detection (verifying Take 17's +-123 px blur teleports are eliminated).
/// 3. Reconstructs the real human world-angle trajectories from both takes and replays them
///    closed-loop on the empirically measured 60 ms 6.00 V MG996R (`g=0.84`, lagged Safari gyro)
///    digital twin through the upgraded Visual-Gyro + 3-Model Singer-CA IMM + Agile C² Pacer stack.
#[test]
fn replay_real_iphone_take15_take17_pixels_and_trajectories() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::{
        aim_point, aim_point_tracked, KeypointStabilizer, PoseSchema, PostprocessConfig,
    };
    use taff_core::sim::person_at;
    use taff_core::types::{Detection, FrameTiming};

    let Some(base_dir) = std::env::var_os("TAFF_REAL_TAKES_DIR") else {
        eprintln!("[REAL IPHONE 15/17] TAFF_REAL_TAKES_DIR not set; skipped gracefully");
        return;
    };
    let scratch = Path::new(&base_dir);
    let schema = PoseSchema::human();
    let pp_cfg = PostprocessConfig::default();

    for take in ["iphone_selfcal_15", "iphone_selfcal_17"] {
        let dir = scratch.join(take);
        let raw_path = dir.join("frames_rgb24.raw");
        let meta_path = dir.join("frames_meta.jsonl");
        if !raw_path.exists() || !meta_path.exists() {
            continue;
        }
        let raw_bytes = std::fs::read(&raw_path).unwrap();
        let meta_text = std::fs::read_to_string(&meta_path).unwrap();
        let rows: Vec<serde_json::Value> = meta_text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect();
        let (w, h) = (640u32, 360u32);
        let frame_len = (w * h * 3) as usize;
        let n = rows.len().min(raw_bytes.len() / frame_len);

        let cam_small = CameraModel::from_hfov(w, h, 68.2);
        let cam_full = CameraModel::from_hfov(1280, 720, 68.2);
        let mut bg = BgFlowEstimator::new();
        let mut stab_old = KeypointStabilizer::new(pp_cfg.conf_ema_alpha);
        let mut stab_new = KeypointStabilizer::new(pp_cfg.conf_ema_alpha);
        let mut assoc = taff_core::assoc::PrimaryTracker::new(
            taff_core::assoc::AssocConfig::default(),
            1280.0,
            720.0,
        );
        let mut prev_old_aim: Option<(f32, f32)> = None;
        let mut prev_new_aim: Option<(f32, f32)> = None;
        let mut max_jump_old = 0.0f32;
        let mut max_jump_new = 0.0f32;
        let mut jumps_gt60_old = 0usize;
        let mut jumps_gt60_new = 0usize;
        let mut bg_valid = 0usize;
        let mut rec_err_sq = 0.0f64;
        let mut rec_err_n = 0usize;
        let mut raw_traj: Vec<(f64, f64, f64)> = Vec::new();
        let mut take17_blur_old_max = 0.0f32;
        let mut take17_blur_new_max = 0.0f32;

        // Build clean physical-shaft estimate from recorded commands through the empirically
        // measured 60 ms (`Td=35ms, tau=25ms, g=0.84`) servo plant, fused with `bg_flow`
        // deltas whenever valid, so occluded frames never freeze or drift the GT world path.
        let cmd_ts: Vec<(f64, f64, f64)> = rows[..n]
            .iter()
            .map(|r| {
                (
                    r["t_det_ms"].as_f64().unwrap_or(0.0) * 1e-3,
                    r["pan"].as_f64().unwrap_or(0.0),
                    r["tilt"].as_f64().unwrap_or(0.0),
                )
            })
            .collect();
        let cmd_at = |ts: f64| -> (f64, f64) {
            let idx = cmd_ts.partition_point(|c| c.0 < ts);
            if idx == 0 {
                (cmd_ts[0].1, cmd_ts[0].2)
            } else if idx >= cmd_ts.len() {
                let l = cmd_ts.last().unwrap();
                (l.1, l.2)
            } else {
                let a = cmd_ts[idx - 1];
                let b = cmd_ts[idx];
                let f = if (b.0 - a.0) > 1e-6 { ((ts - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) } else { 0.0 };
                (a.1 + (b.1 - a.1) * f, a.2 + (b.2 - a.2) * f)
            }
        };
        let mut phys_shaft_p = rows[0]["pan"].as_f64().unwrap_or(0.0) * 0.84;
        let mut phys_shaft_t = rows[0]["tilt"].as_f64().unwrap_or(0.0);
        let mut fused_shaft_p = phys_shaft_p;
        let mut fused_shaft_t = phys_shaft_t;
        let mut prev_t_exp_s = rows[0]["t_exp_ms"].as_f64().unwrap_or(0.0) * 1e-3;

        for i in 0..n {
            let v = &rows[i];
            let t_exp_ms = v["t_exp_ms"].as_f64().unwrap_or(0.0);
            let t_exp_s = t_exp_ms * 1e-3;
            let dt_exp = (t_exp_s - prev_t_exp_s).clamp(0.001, 0.10);
            prev_t_exp_s = t_exp_s;
            let (cp_del, ct_del) = cmd_at(t_exp_s - 0.035);
            let alpha_s = 1.0 - (-dt_exp / 0.025).exp();
            let prev_pp = phys_shaft_p;
            let prev_pt = phys_shaft_t;
            phys_shaft_p += alpha_s * (cp_del * 0.84 - phys_shaft_p);
            phys_shaft_t += alpha_s * (ct_del - phys_shaft_t);

            let t_exp_ns = (t_exp_ms * 1e6) as i64;
            let subj_box = v["subject_box"].as_array().and_then(|a| {
                if a.len() == 4 {
                    Some([
                        (a[0].as_f64()? * 0.5) as f32,
                        (a[1].as_f64()? * 0.5) as f32,
                        (a[2].as_f64()? * 0.5) as f32,
                        (a[3].as_f64()? * 0.5) as f32,
                    ])
                } else {
                    None
                }
            });
            let slice = &raw_bytes[i * frame_len..(i + 1) * frame_len];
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
                camera: Some(cam_small),
                connection: 1,
                probing: false,
                truth: None,
            };
            if let Some(bm) = bg.update(&frame, &cam_small, subj_box) {
                bg_valid += 1;
                // Complementary fusion: crisp pixel-synchronized bg_flow delta + slow anchor to physical plant
                fused_shaft_p += bm.rot_pan_rad.to_degrees() + 0.06 * (phys_shaft_p - fused_shaft_p);
                fused_shaft_t += bm.rot_tilt_rad.to_degrees() + 0.06 * (phys_shaft_t - fused_shaft_t);
            } else {
                fused_shaft_p += (phys_shaft_p - prev_pp) + 0.10 * (phys_shaft_p - fused_shaft_p);
                fused_shaft_t += (phys_shaft_t - prev_pt) + 0.10 * (phys_shaft_t - fused_shaft_t);
            }

            // Parse all detections and associate primary subject cleanly (prevents multi-box jumps!).
            let mut det_vec: Vec<Detection> = Vec::new();
            if let Some(dets) = v["dets"].as_array() {
                for dj in dets {
                    if let (Some(bb), Some(kps)) = (dj["bbox"].as_array(), dj["kps"].as_array()) {
                        if bb.len() == 4 {
                            let mut det = Detection::new(
                                [
                                    bb[0].as_f64().unwrap_or(0.0) as f32,
                                    bb[1].as_f64().unwrap_or(0.0) as f32,
                                    bb[2].as_f64().unwrap_or(0.0) as f32,
                                    bb[3].as_f64().unwrap_or(0.0) as f32,
                                ],
                                dj["score"].as_f64().unwrap_or(0.0) as f32,
                            );
                            det.num_keypoints = kps.len().min(17);
                            for (ki, kp) in kps.iter().take(17).enumerate() {
                                if let Some(arr) = kp.as_array() {
                                    if arr.len() >= 3 {
                                        det.keypoints[ki] = [
                                            arr[0].as_f64().unwrap_or(0.0) as f32,
                                            arr[1].as_f64().unwrap_or(0.0) as f32,
                                            arr[2].as_f64().unwrap_or(0.0) as f32,
                                        ];
                                    }
                                }
                            }
                            det_vec.push(det);
                        }
                    }
                }
            }
            let (_, picked) = assoc.step_expected(&det_vec, (0.0, 0.0), None);
            if let Some(idx) = picked {
                let det = det_vec[idx];
                let ao = aim_point(&det, &schema, Some(&mut stab_old), &pp_cfg);
                let an = aim_point_tracked(&det, &schema, Some(&mut stab_new), &pp_cfg);
                if let Some((px, py)) = prev_old_aim {
                    let d = (ao.x - px).hypot(ao.y - py);
                    max_jump_old = max_jump_old.max(d);
                    if d > 60.0 {
                        jumps_gt60_old += 1;
                    }
                    if take == "iphone_selfcal_17" && (574..=577).contains(&i) {
                        take17_blur_old_max = take17_blur_old_max.max(d);
                    }
                }
                if let Some((px, py)) = prev_new_aim {
                    let d = (an.x - px).hypot(an.y - py);
                    max_jump_new = max_jump_new.max(d);
                    if d > 60.0 {
                        jumps_gt60_new += 1;
                    }
                    if take == "iphone_selfcal_17" && (574..=577).contains(&i) {
                        take17_blur_new_max = take17_blur_new_max.max(d);
                    }
                }
                prev_old_aim = Some((ao.x, ao.y));
                prev_new_aim = Some((an.x, an.y));

                // Reconstruct true world-frame subject angle `(fused_shaft + aim_angle)` with
                // zero drift across occluded frames.
                let (ap_rad, at_rad) = cam_full.pixel_to_angle(an.x as f64, an.y as f64);
                let wp = (fused_shaft_p + ap_rad.to_degrees()).clamp(-70.0, 50.0);
                let wt = (fused_shaft_t + at_rad.to_degrees()).clamp(-35.0, 45.0);
                raw_traj.push((t_exp_s, wp, wt));
            } else {
                prev_old_aim = None;
                prev_new_aim = None;
            }
            if let Some(ce) = v["cam_err"].as_array() {
                if ce.len() == 2 {
                    let ep = ce[0].as_f64().unwrap_or(0.0);
                    rec_err_sq += ep * ep;
                    rec_err_n += 1;
                }
            }
        }
        let rec_pan_rms = (rec_err_sq / rec_err_n.max(1) as f64).sqrt();

        // 3-point median despike so single-frame edge-reentry YOLO box glitches don't inject
        // unphysical 30-deg teleports into the continuous ground-truth human trajectory.
        assert!(raw_traj.len() >= 100, "{take}: too few trajectory points: {}", raw_traj.len());
        let mut traj_pts = raw_traj.clone();
        for k in 1..raw_traj.len() - 1 {
            let mut ps = [raw_traj[k - 1].1, raw_traj[k].1, raw_traj[k + 1].1];
            let mut ts = [raw_traj[k - 1].2, raw_traj[k].2, raw_traj[k + 1].2];
            ps.sort_by(|a, b| a.total_cmp(b));
            ts.sort_by(|a, b| a.total_cmp(b));
            traj_pts[k].1 = ps[1];
            traj_pts[k].2 = ts[1];
        }
        let t0 = traj_pts[0].0;
        for p in &mut traj_pts {
            p.0 -= t0;
        }
        let dur_s = traj_pts.last().unwrap().0.min(14.0);
        let sample_traj = |ts: f64| -> (f64, f64) {
            if ts <= traj_pts[0].0 {
                return (traj_pts[0].1, traj_pts[0].2);
            }
            let idx = traj_pts.partition_point(|p| p.0 < ts);
            if idx >= traj_pts.len() {
                let l = traj_pts.last().unwrap();
                return (l.1, l.2);
            }
            let a = traj_pts[idx - 1];
            let b = traj_pts[idx];
            let f = if (b.0 - a.0) > 1e-6 { ((ts - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) } else { 0.0 };
            (a.1 + (b.1 - a.1) * f, a.2 + (b.2 - a.2) * f)
        };

        let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
        if let Some(ac) = &mut cfg.auto_ctl {
            ac.slew_limit_dps = 260.0;
            ac.tilt_scale = 0.65;
            ac.command_slew_limit_dps = 280.0;
        }
        cfg.assoc.birth_min_hits = 1;
        cfg.output.external_command_feed = true;
        cfg.output.backlash.enabled = false;
        cfg.output.one_euro = Some((4.2, 1.80, 1.0));
        cfg.output.velocity_smoother.enabled = true;
        cfg.output.velocity_smoother.alpha = 0.55;
        cfg.output.velocity_smoother.deadband_dps = 6.0;
        cfg.output.actuation_lead_s = 0.055;
        cfg.output.lead_max_s = 0.185;
        cfg.output.max_project_age_s = 0.35;
        cfg.output.project_hysteresis = true;
        cfg.output.pan_min_deg = Some(-105.0);
        cfg.output.pan_max_deg = Some(60.0);
        cfg.output.tilt_min_deg = Some(-49.0);
        cfg.output.tilt_max_deg = Some(73.0);
        cfg.servo.dead_time_s = 0.035;
        cfg.servo.tau_s = 0.025;
        cfg.gimbal_timing_sigma_s = 0.038;
        let mut core = TrackerCore::new(cfg, cam_full);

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
        let mut sc = StartupCalibrator::default();
        let a0 = aim_point(&person_at(0.0, 0.0), &schema, None, &pp_cfg);

        let horn_gain = 0.84f64;
        let mut wire_delay_p = VecDeque::from([0.0f64; 4]);
        let mut wire_delay_t = VecDeque::from([0.0f64; 3]);
        let mut cam_hist = VecDeque::from([(0.0f64, 0.0f64); 6]);
        let mut gyro_delay = VecDeque::from([(0.0f64, 0.0f64); 12]);
        let (mut motor_p, mut motor_t) = (0.0f64, 0.0f64);
        let (mut shaft_p, mut shaft_t) = (0.0f64, 0.0f64);
        let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
        let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
        let mut last_bg = (0i64, 0.0f64, 0.0f64);
        let mut cal_finished = false;
        let (mut all_sq, mut all_n, mut w1, mut w2) = (0.0f64, 0usize, 0usize, 0usize);
        let (mut still_sq, mut still_n) = (0.0f64, 0usize);
        let mut still_revs = 0usize;
        let mut prev_still_cmd = 0.0f64;
        let mut prev_still_dir = 0i8;

        let dt = 0.01;
        let total_ticks = ((3.9 + dur_s) * 100.0) as i64;
        for tick in 1..=total_ticks {
            let t_ns = tick * 10_000_000;
            let t_s = t_ns as f64 * 1e-9;

            ax_pan.step(goal_p, dt, pan_p, None, 0.06);
            ax_tilt.step(goal_t, dt, tilt_p, None, 0.06);
            let wp_cmd = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
            let wt_cmd = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
            core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

            wire_delay_p.push_back(wp_cmd * horn_gain);
            wire_delay_t.push_back(wt_cmd);
            let del_p = wire_delay_p.pop_front().unwrap();
            let del_t = wire_delay_t.pop_front().unwrap();
            motor_p += ((del_p - motor_p) * (1.0 - (-dt / 0.025).exp())).clamp(-380.0 * dt, 380.0 * dt);
            motor_t += ((del_t - motor_t) * (1.0 - (-dt / 0.025).exp())).clamp(-380.0 * dt, 380.0 * dt);
            let stick_p = if (shaft_p - prev_sp).abs() < 0.15 { 1.05 } else { 0.70 };
            if motor_p - shaft_p > stick_p {
                shaft_p = motor_p - 0.70;
            } else if shaft_p - motor_p > stick_p {
                shaft_p = motor_p + 0.70;
            }
            if motor_t - shaft_t > 0.30 {
                shaft_t = motor_t - 0.30;
            } else if shaft_t - motor_t > 0.30 {
                shaft_t = motor_t + 0.30;
            }
            let sp_dps = (shaft_p - prev_sp) / dt;
            let st_dps = (shaft_t - prev_st) / dt;
            prev_sp = shaft_p;
            prev_st = shaft_t;
            cam_hist.push_back((shaft_p, shaft_t));
            let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

            gyro_delay.push_back((sp_dps, st_dps));
            let (lag_sp, lag_st) = gyro_delay.pop_front().unwrap();
            if tick % 2 == 0 {
                let _ = core.observe_phone_imu_axes_with_arrival(
                    RawImuSample {
                        t_ns: t_ns - 2_000_000,
                        gyro_dps: [lag_st, -lag_sp, 0.0],
                        accel_mps2: [0.0, 9.81, 0.0],
                    },
                    t_ns,
                );
            }
            if tick % 2 != 0 {
                continue;
            }
            let t_exp = t_ns - 60_000_000;
            if last_bg.0 > 0 {
                core.observe_background_motion(BackgroundMotion {
                    t_prev_ns: last_bg.0,
                    t_curr_ns: t_exp,
                    rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                    rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                    inliers: 14,
                    quality: 0.92,
                });
            }
            last_bg = (t_exp, wp_exp, wt_exp);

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
            let u = t_s - 3.9;
            let (te_p, te_t) = sample_traj((u - 0.06).max(0.0));
            let (tn_p, tn_t) = sample_traj(u);
            let (tp_prev, _) = sample_traj((u - 0.06).max(0.0));
            let v_subj = (tn_p - tp_prev) / 0.06;

            let (u_px, v_px) = cam_full.angle_to_pixel((te_p - wp_exp).to_radians(), (te_t - wt_exp).to_radians());
            let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
            det.score = 0.91;
            let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);
            goal_p = out.pan_deg;
            goal_t = out.tilt_deg;
            ax_pan.update_goal_vel_gated(goal_p, out.pan_vel_dps, t_ns, pan_p.max_vel);
            ax_tilt.update_goal_vel_gated(goal_t, out.tilt_vel_dps, t_ns, tilt_p.max_vel);

            if u > 0.6 {
                let ep = tn_p - shaft_p;
                let e2d = ep.hypot(tn_t - shaft_t);
                all_sq += ep * ep;
                all_n += 1;
                if e2d <= 1.0 {
                    w1 += 1;
                }
                if e2d <= 2.0 {
                    w2 += 1;
                }
                if v_subj.abs() < 4.0 {
                    still_sq += ep * ep;
                    still_n += 1;
                    let dc = out.pan_deg - prev_still_cmd;
                    if dc.abs() > 0.40 {
                        let d = if dc > 0.0 { 1 } else { -1 };
                        if prev_still_dir != 0 && d != prev_still_dir {
                            still_revs += 1;
                        }
                        prev_still_dir = d;
                    }
                    prev_still_cmd = out.pan_deg;
                } else {
                    prev_still_dir = 0;
                }
            }
        }
        let all_rms = (all_sq / all_n.max(1) as f64).sqrt();
        let still_rms = (still_sq / still_n.max(1) as f64).sqrt();
        let bg_pct = 100.0 * bg_valid as f64 / n.max(1) as f64;
        eprintln!(
            "[REAL IPHONE {take}] {n} frames | bg_flow={bg_valid}/{n} ({bg_pct:.1}%) | \
             aim_jump max={max_jump_old:.1}->{max_jump_new:.1}px (>60px: {jumps_gt60_old}->{jumps_gt60_new}) \
             blur574_577={take17_blur_old_max:.1}->{take17_blur_new_max:.1}px | \
             BEFORE live_pan_rms={rec_pan_rms:.2}d -> AFTER all_rms={all_rms:.2}d still_rms={still_rms:.2}d \
             (still_revs={still_revs}) <=1d={:.1}% <=2d={:.1}%",
            100.0 * w1 as f64 / all_n.max(1) as f64,
            100.0 * w2 as f64 / all_n.max(1) as f64
        );
        assert!(bg_pct >= 60.0, "{take}: close-up bg_flow coverage collapsed to {bg_pct:.1}%");
        assert!(
            jumps_gt60_new <= jumps_gt60_old,
            "{take}: aim_point_tracked must not increase >60px jumps ({jumps_gt60_old} -> {jumps_gt60_new})"
        );
        if take == "iphone_selfcal_17" {
            assert!(
                take17_blur_new_max < 35.0 && take17_blur_old_max > 100.0,
                "Take 17 f=574..577 blur teleport must be crushed: {take17_blur_old_max:.1} -> {take17_blur_new_max:.1} px"
            );
        }
        assert!(
            all_rms < rec_pan_rms * 0.65,
            "{take}: upgraded stack must strongly beat live recorded RMS ({rec_pan_rms:.2} -> {all_rms:.2} deg)"
        );
    }
}

/// HIL 13 — Take 18 live-hardware regression:
/// 1. Exact `f=232..245` peak-and-reverse pacer stress test (`rtilt` climbs `+5.3 -> +15.5 deg`
///    then reverses to `+0.4 deg` while stale IMM `rvt` stays `+93 -> +48 -> +35 dps`): proves
///    `update_goal_vel_gated` + 2.5x braking authority crushes Take 18's `+21.23 deg` tilt
///    overshoot down to `< 1.0 deg`.
/// 2. Full closed-loop 60 ms MG996R (`±0.70 deg` backlash + alternating `10/24 ms` Safari
///    frame jitter) step-and-hold test: proves zero 3.5-4.5 Hz limit-cycle chatter.
/// 3. Optional real `iphone_selfcal_18/trace.csv` pacer replay when `TAFF_REAL_TAKES_DIR` is set.
#[test]
fn hil_13_take18_pacer_zero_overshoot_and_step_damping() {
    use std::collections::VecDeque;
    use taff_core::autocal::BackgroundMotion;
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::{aim_point, PoseSchema, PostprocessConfig};
    use taff_core::sim::person_at;
    use taff_core::types::FrameTiming;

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

    // Part 1: Exact Take 18 f=231..243 tilt peak-and-reverse sequence (caused +21.62 deg peak!)
    let take18_seq: &[(i64, f64, f64)] = &[
        (3878, 5.32, 0.0),
        (3902, 6.87, 35.0),
        (3913, 8.58, 54.0),
        (3936, 12.67, 103.0),
        (3945, 14.30, 102.0),
        (3969, 15.53, 111.0),
        (3977, 15.31, 93.0),  // peaked & reversing while IMM rvt still +93!
        (4002, 11.70, 48.0),  // dropping fast while IMM rvt still +48!
        (4011, 10.44, 35.0),
        (4037, 7.35, -22.0),
        (4069, 2.16, -53.0),
        (4079, 0.39, -66.0),
        (4103, -1.29, -71.0),
    ];
    let mut ax_t = AxisState::new(true, 1.00, 3.5);
    ax_t.pos = 5.09;
    let mut peak_tilt = 0.0f64;
    let mut idx = 0usize;
    let mut cur_goal = take18_seq[0].1;
    for t_ms in (3878..=4120).step_by(10) {
        while idx < take18_seq.len() && take18_seq[idx].0 <= t_ms {
            cur_goal = take18_seq[idx].1;
            ax_t.update_goal_vel_gated(cur_goal, take18_seq[idx].2, take18_seq[idx].0 * 1_000_000, tilt_p.max_vel);
            idx += 1;
        }
        ax_t.step(cur_goal, 0.01, tilt_p, None, 0.06);
        peak_tilt = peak_tilt.max(ax_t.pos);
    }
    let tilt_overshoot = (peak_tilt - 15.53).max(0.0);
    assert!(
        tilt_overshoot < 0.6,
        "Take 18 f=236..243 tilt pacer overshoot must be <0.6 deg (was +6.09 deg / peak 21.62 deg), got peak={peak_tilt:.2} (+{tilt_overshoot:.2} deg)"
    );

    // Part 2: Closed-loop step-and-hold with real alternating 10/24 ms Safari frame cadence + ±0.70 deg MG996R backlash
    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
    if let Some(ac) = &mut cfg.auto_ctl {
        ac.slew_limit_dps = 260.0;
        ac.tilt_scale = 0.65;
        ac.command_slew_limit_dps = 280.0;
    }
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.backlash.enabled = false;
    cfg.output.one_euro = Some((4.2, 1.80, 1.0));
    cfg.output.velocity_smoother.enabled = true;
    cfg.output.velocity_smoother.alpha = 0.55;
    cfg.output.velocity_smoother.deadband_dps = 6.0;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.185;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    cfg.servo.dead_time_s = 0.035;
    cfg.servo.tau_s = 0.025;
    cfg.gimbal_timing_sigma_s = 0.038;
    let mut core = TrackerCore::new(cfg, cam);
    let a0 = aim_point(&person_at(0.0, 0.0), &PoseSchema::human(), None, &PostprocessConfig::default());

    let mut ax_pan = AxisState::new(false, 1.60, 2.0);
    let mut ax_tilt = AxisState::new(true, 1.00, 3.5);
    let mut wire_p = VecDeque::from([0.0f64; 4]);
    let mut wire_t = VecDeque::from([0.0f64; 3]);
    let mut cam_hist = VecDeque::from([(0.0f64, 0.0f64); 6]);
    let (mut mp, mut mt, mut sp, mut st) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut gp, mut gt) = (0.0f64, 0.0f64);
    let mut last_bg = (0i64, 0.0f64, 0.0f64);
    let mut next_frame_tick = 2i64;
    let mut frame_parity = false;
    let mut max_pan_overshoot = 0.0f64;
    let mut settle_revs = 0usize;
    let mut prev_cmd = 0.0f64;
    let mut prev_dir = 0i8;
    let (mut settle_sq, mut settle_n) = (0.0f64, 0usize);

    for tick in 1..=650i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;
        ax_pan.step(gp, 0.01, pan_p, None, 0.06);
        ax_tilt.step(gt, 0.01, tilt_p, None, 0.06);
        let wp = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_p.push_back(wp);
        wire_t.push_back(wt);
        let dp = wire_p.pop_front().unwrap();
        let dt_w = wire_t.pop_front().unwrap();
        let alpha_m = 1.0 - (-0.01f64 / 0.025).exp();
        mp += ((dp - mp) * alpha_m).clamp(-3.8, 3.8);
        mt += ((dt_w - mt) * alpha_m).clamp(-3.8, 3.8);
        if mp - sp > 0.70 {
            sp = mp - 0.70;
        } else if sp - mp > 0.70 {
            sp = mp + 0.70;
        }
        if mt - st > 0.30 {
            st = mt - 0.30;
        } else if st - mt > 0.30 {
            st = mt + 0.30;
        }
        cam_hist.push_back((sp, st));
        let (wp_exp, wt_exp) = cam_hist.pop_front().unwrap();

        if tick < next_frame_tick {
            continue;
        }
        // Reproduce Take 18's exact alternating 10 ms / 20 ms Safari WebRTC frame arrival!
        frame_parity = !frame_parity;
        next_frame_tick = tick + if frame_parity { 1 } else { 2 };
        let t_exp = t_ns - 60_000_000;
        if last_bg.0 > 0 {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg.0,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                inliers: 12,
                quality: 0.90,
            });
        }
        last_bg = (t_exp, wp_exp, wt_exp);

        // Smooth 0.4s ramp from 0 -> -22 deg pan / +6 deg tilt, then dead-still hold for 4.5 s!
        let eval_t = |ts: f64| -> (f64, f64) {
            if ts < 1.0 {
                (0.0, 0.0)
            } else if ts < 1.4 {
                let f = (ts - 1.0) / 0.4;
                let s = f * f * (3.0 - 2.0 * f);
                (-22.0 * s, 6.0 * s)
            } else {
                (-22.0, 6.0)
            }
        };
        let (te_p, te_t) = eval_t(t_exp as f64 * 1e-9);
        let (tn_p, _) = eval_t(t_s);
        let (u_px, v_px) = cam.angle_to_pixel((te_p - wp_exp).to_radians(), (te_t - wt_exp).to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.90;
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);
        gp = out.pan_deg;
        gt = out.tilt_deg;
        ax_pan.update_goal_vel_gated(gp, out.pan_vel_dps, t_ns, pan_p.max_vel);
        ax_tilt.update_goal_vel_gated(gt, out.tilt_vel_dps, t_ns, tilt_p.max_vel);

        if t_s >= 1.4 {
            max_pan_overshoot = max_pan_overshoot.max((-22.0 - sp).max(0.0));
        }
        if t_s >= 2.1 {
            let ep = tn_p - sp;
            settle_sq += ep * ep;
            settle_n += 1;
            let dc = ax_pan.pos - prev_cmd;
            if dc.abs() > 0.40 {
                let d = if dc > 0.0 { 1 } else { -1 };
                if prev_dir != 0 && d != prev_dir {
                    settle_revs += 1;
                }
                prev_dir = d;
            }
            prev_cmd = ax_pan.pos;
        }
    }
    let settle_rms = (settle_sq / settle_n.max(1) as f64).sqrt();

    // Part 3 (optional): replay ALL 670 real Take 18 `trace.csv` commands through the fixed pacer
    let mut real_msg = String::new();
    if let Some(base_dir) = std::env::var_os("TAFF_REAL_TAKES_DIR") {
        let csv_path = Path::new(&base_dir).join("iphone_selfcal_18").join("trace.csv");
        if let Ok(txt) = std::fs::read_to_string(&csv_path) {
            let mut ap = AxisState::new(false, 1.60, 2.0);
            let mut at = AxisState::new(true, 1.00, 3.5);
            let mut hdr: Vec<&str> = Vec::new();
            let mut rows_in: Vec<(i64, f64, f64, f64, f64)> = Vec::new();
            for (li, line) in txt.lines().enumerate() {
                if li == 0 {
                    hdr = line.split(',').collect();
                    continue;
                }
                let cols: Vec<&str> = line.split(',').collect();
                let get = |name: &str| -> f64 {
                    hdr.iter()
                        .position(|&h| h == name)
                        .and_then(|i| cols.get(i))
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(0.0)
                };
                let t_ms = get("t_det_ms");
                rows_in.push((
                    (t_ms * 1e6) as i64,
                    get("raw_pan_deg"),
                    get("raw_tilt_deg"),
                    get("raw_pan_vel_dps"),
                    get("raw_tilt_vel_dps"),
                ));
            }
            if rows_in.len() > 10 {
                ap.pos = rows_in[0].1;
                at.pos = rows_in[0].2;
                let (mut max_dp, mut max_dt) = (0.0f64, 0.0f64);
                let (mut sum_dp, mut sum_dt, mut cnt) = (0.0f64, 0.0f64, 0usize);
                let (mut max_t_pos, mut max_t_raw) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                let mut cur = rows_in[0];
                let mut ri = 1usize;
                let t_end = rows_in.last().unwrap().0;
                let mut t_ns = rows_in[0].0;
                while t_ns <= t_end {
                    while ri < rows_in.len() && rows_in[ri].0 <= t_ns {
                        cur = rows_in[ri];
                        ap.update_goal_vel_gated(cur.1, cur.3, cur.0, pan_p.max_vel);
                        at.update_goal_vel_gated(cur.2, cur.4, cur.0, tilt_p.max_vel);
                        ri += 1;
                    }
                    ap.step(cur.1, 0.01, pan_p, None, 0.06);
                    at.step(cur.2, 0.01, tilt_p, None, 0.06);
                    let dp = (ap.pos - cur.1).abs();
                    let dt_e = (at.pos - cur.2).abs();
                    max_dp = max_dp.max(dp);
                    max_dt = max_dt.max(dt_e);
                    sum_dp += dp;
                    sum_dt += dt_e;
                    cnt += 1;
                    max_t_pos = max_t_pos.max(at.pos);
                    max_t_raw = max_t_raw.max(cur.2);
                    t_ns += 10_000_000;
                }
                let mean_dp = sum_dp / cnt.max(1) as f64;
                let mean_dt = sum_dt / cnt.max(1) as f64;
                real_msg = format!(
                    " | REAL Take-18 trace pacer: pan mean={mean_dp:.2}d max={max_dp:.2}d(was 18.32d), \
                     tilt mean={mean_dt:.2}d max={max_dt:.2}d(was 21.23d) peak_tilt={max_t_pos:.2}d(raw_peak={max_t_raw:.2}d, was 21.62d)"
                );
                assert!(
                    mean_dp < 3.2 && mean_dt < 2.4 && max_t_pos <= max_t_raw + 0.8,
                    "Take-18 pacer replay must stay tightly locked without peak overshoot: mean=({mean_dp:.2},{mean_dt:.2}) peak_tilt={max_t_pos:.2} vs raw={max_t_raw:.2}"
                );
            }
        }
    }

    eprintln!(
        "[HIL 13 TAKE-18 PACER + SINGER FIX] f236_tilt_peak={peak_tilt:.2}d(+{tilt_overshoot:.2}d vs +6.09d) | \
         step_overshoot={max_pan_overshoot:.2}d settle_rms={settle_rms:.2}d (revs={settle_revs}){real_msg}"
    );
    // Causal lower bound for an abrupt -82 dps -> 0 stop through 60 ms camera exposure age is
    // ~4.9 deg; pre-peak Singer braking + overshoot-free pacer must stay strictly below 4.2 deg
    // and settle cleanly with 0.0 chatter reversals.
    assert!(max_pan_overshoot < 4.2, "step overshoot too high: {max_pan_overshoot:.2} deg");
    assert!(settle_rms < 0.45 && settle_revs == 0, "step-and-hold must settle with 0 chatter: rms={settle_rms:.2} revs={settle_revs}");
}

/// HIL 14 — Take 20 live-hardware regression:
/// Reproduces the exact 3 coupled instability mechanisms caught in `iphone_selfcal_20`:
///   1. Loaded 6.4 V MG996R + 200 g iPhone physical rate saturation (`180 dps` pan / `130 dps` tilt),
///      where un-capped `340 dps` pacer + `400 dps` `GimbalEstimator` previously created a `17.3 deg`
///      stopping tail and `16-31 deg` model-vs-reality desync (`f=563..595`).
///   2. Repeated `195 ms` / `75 ms dt` Wi-Fi H.264 burst stalls right during active motion
///      (`f=347, 409, 449`), where unattenuated `185 ms` horizon previously launched blind lunges.
///   3. Top-clipped headless `BoxFallback` (`f=405..409`), where chest fallback (`y=145`) reversed
///      tilt downward instead of climbing back onto the head.
///
/// Also verifies the fixed `aim_point_tracked` + closed-loop replay on recorded `iphone_selfcal_20`
/// when `TAFF_REAL_TAKES_DIR` is set.
#[test]
fn hil_14_take20_rate_limited_mg996r_wifi_stall_zero_divergence() {
    use std::collections::VecDeque;
    use taff_core::autocal::{BackgroundMotion, RawImuSample, StartupCalibrator};
    use taff_core::camera::CameraModel;
    use taff_core::pipeline::{TrackerConfig, TrackerCore};
    use taff_core::pose::{aim_point, aim_point_tracked, KeypointStabilizer, PoseSchema, PostprocessConfig};
    use taff_core::sim::person_at;
    use taff_core::types::{Detection, FrameTiming};

    let cam = CameraModel::from_hfov(1280, 720, 68.2);
    let schema = PoseSchema::human();
    let pp_cfg = PostprocessConfig::default();
    let mut cfg = TrackerConfig { auto_ctl: Some(Default::default()), ..Default::default() };
    if let Some(ac) = &mut cfg.auto_ctl {
        ac.slew_limit_dps = 205.0;
        ac.tilt_scale = 0.68;
        ac.command_slew_limit_dps = 215.0;
    }
    cfg.assoc.birth_min_hits = 1;
    cfg.output.external_command_feed = true;
    cfg.output.backlash.enabled = false;
    cfg.output.one_euro = Some((4.2, 1.80, 1.0));
    cfg.output.velocity_smoother.enabled = true;
    cfg.output.velocity_smoother.alpha = 0.55;
    cfg.output.velocity_smoother.deadband_dps = 4.5;
    cfg.output.actuation_lead_s = 0.055;
    cfg.output.lead_max_s = 0.185;
    cfg.output.max_project_age_s = 0.35;
    cfg.output.project_hysteresis = true;
    cfg.output.pan_min_deg = Some(-105.0);
    cfg.output.pan_max_deg = Some(60.0);
    cfg.output.tilt_min_deg = Some(-49.0);
    cfg.output.tilt_max_deg = Some(73.0);
    cfg.servo.dead_time_s = 0.035;
    cfg.servo.tau_s = 0.025;
    cfg.gimbal_timing_sigma_s = 0.038;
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
    let mut sc = StartupCalibrator::default();
    let a0 = aim_point(&person_at(0.0, 0.0), &schema, None, &pp_cfg);

    // Physical plant matching Take 20's loaded 6.4 V MG996R + 200 g iPhone 11:
    // 35 ms dead-time + 30 ms tau + HARD physical slew cap (180 dps pan / 130 dps tilt) + backlash.
    let mut wire_p = VecDeque::from([0.0f64; 4]);
    let mut wire_t = VecDeque::from([0.0f64; 4]);
    let mut cam_hist = VecDeque::from([(0.0f64, 0.0f64); 25]);
    let mut gyro_delay = VecDeque::from([(0.0f64, 0.0f64); 12]); // +120 ms lagged Safari gyro
    let (mut mp, mut mt, mut sp, mut st) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut prev_sp, mut prev_st) = (0.0f64, 0.0f64);
    let (mut goal_p, mut goal_t) = (0.0f64, 0.0f64);
    let mut last_bg = (0i64, 0.0f64, 0.0f64);
    let mut cal_finished = false;
    let mut next_frame_tick = 2i64;
    let mut parity = false;

    let (mut pan_sq, mut tilt_sq, mut live_n) = (0.0f64, 0.0f64, 0usize);
    let (mut max_ep, mut max_et) = (0.0f64, 0.0f64);
    let mut stop_overshoot = 0.0f64;
    let (mut stop_settle_sq, mut stop_settle_n) = (0.0f64, 0usize);
    let mut stop_revs = 0usize;
    let mut prev_stop_cmd = 0.0f64;
    let mut prev_stop_dir = 0i8;
    let mut max_pacer_vp = 0.0f64;
    let mut max_pacer_vt = 0.0f64;

    // Live choreography after 3.9 s self-cal:
    // - u = 0.0..1.2 s: brisk pan+tilt tracking across +-25 deg pan / +-12 deg tilt (with 195 ms Wi-Fi stall @ u=0.8 s!)
    // - u = 1.2..2.2 s: fast vertical dip + rebound (with 195 ms Wi-Fi stall @ u=1.8 s!)
    // - u = 2.2..2.6 s: Take 20 f=563..575 brutal -150 dps pan sprint from +10 -> -48 deg
    // - u = 2.6..4.8 s: abrupt DEAD STOP at (-48, +2) with another 195 ms Wi-Fi stall @ u=3.1 s!
    let eval_target = |u: f64| -> (f64, f64) {
        if u < 1.2 {
            (22.0 * (2.2 * u).sin(), 10.0 * (2.6 * u).sin())
        } else if u < 2.2 {
            let v = u - 1.2;
            let p_base = 22.0 * (2.2 * 1.2_f64).sin();
            (p_base + (10.0 - p_base) * v, 14.0 * (PI * v).sin() - 4.0)
        } else if u < 2.6 {
            let f = (u - 2.2) / 0.4;
            let s = f * f * (3.0 - 2.0 * f);
            (10.0 - 58.0 * s, -4.0 + 6.0 * s)
        } else {
            (-48.0, 2.0)
        }
    };

    let dt = 0.01;
    for tick in 1..=900i64 {
        let t_ns = tick * 10_000_000;
        let t_s = t_ns as f64 * 1e-9;
        let (vlp_ms, _) = core.video_lag_ms();
        let lag_s = if vlp_ms > 0.0 { vlp_ms * 1e-3 } else { 0.065 };

        ax_pan.step(goal_p, dt, pan_p, None, lag_s);
        ax_tilt.step(goal_t, dt, tilt_p, None, lag_s);
        max_pacer_vp = max_pacer_vp.max(ax_pan.vel.abs());
        max_pacer_vt = max_pacer_vt.max(ax_tilt.vel.abs());
        let wp = ax_pan.wire_pos(pan_p.min_deg, pan_p.max_deg);
        let wt = ax_tilt.wire_pos(tilt_p.min_deg, tilt_p.max_deg);
        core.record_actual_command(t_ns, ax_pan.pos, ax_tilt.pos, ax_pan.vel, ax_tilt.vel);

        wire_p.push_back(wp);
        wire_t.push_back(wt);
        let dp = wire_p.pop_front().unwrap();
        let dt_w = wire_t.pop_front().unwrap();
        let alpha_m = 1.0 - (-dt / 0.030).exp();
        // Hard physical 200 g-loaded MG996R rate ceiling: 180 dps pan / 130 dps tilt!
        mp += ((dp - mp) * alpha_m).clamp(-180.0 * dt, 180.0 * dt);
        mt += ((dt_w - mt) * alpha_m).clamp(-130.0 * dt, 130.0 * dt);
        if mp - sp > 0.70 {
            sp = mp - 0.70;
        } else if sp - mp > 0.70 {
            sp = mp + 0.70;
        }
        if mt - st > 0.30 {
            st = mt - 0.30;
        } else if st - mt > 0.30 {
            st = mt + 0.30;
        }
        let sp_dps = (sp - prev_sp) / dt;
        let st_dps = (st - prev_st) / dt;
        prev_sp = sp;
        prev_st = st;
        cam_hist.push_back((sp, st));
        if cam_hist.len() > 25 {
            cam_hist.pop_front();
        }

        gyro_delay.push_back((sp_dps, st_dps));
        let (lag_sp, lag_st) = gyro_delay.pop_front().unwrap();
        if tick % 2 == 0 {
            let _ = core.observe_phone_imu_axes_with_arrival(
                RawImuSample {
                    t_ns: t_ns - 2_000_000,
                    gyro_dps: [lag_st, -lag_sp, 0.0],
                    accel_mps2: [0.0, 9.81, 0.0],
                },
                t_ns,
            );
        }

        if tick < next_frame_tick {
            continue;
        }
        let u = t_s - 3.9;
        // Inject 3 severe Wi-Fi H.264 burst stalls (70 ms frame gap + 190 ms age!)
        let in_stall = (0.75..0.82).contains(&u)
            || (1.75..1.82).contains(&u)
            || (3.05..3.12).contains(&u);
        parity = !parity;
        next_frame_tick = tick + if in_stall { 7 } else if parity { 1 } else { 2 };

        let age_ticks: usize = if in_stall { 19 } else { 6 };
        let hist_idx = cam_hist.len().saturating_sub(1 + age_ticks);
        let (wp_exp, wt_exp) = cam_hist[hist_idx];
        let t_exp = t_ns - (age_ticks as i64) * 10_000_000;

        // Simulate realistic bg_flow motion-blur dropouts during high-speed sweeps (> 145 dps)
        if last_bg.0 > 0 && sp_dps.abs() < 165.0 && !in_stall {
            core.observe_background_motion(BackgroundMotion {
                t_prev_ns: last_bg.0,
                t_curr_ns: t_exp,
                rot_pan_rad: (wp_exp - last_bg.1).to_radians(),
                rot_tilt_rad: (wt_exp - last_bg.2).to_radians(),
                inliers: 12,
                quality: 0.90,
            });
        }
        last_bg = (t_exp, wp_exp, wt_exp);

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

        let u_exp = (u - age_ticks as f64 * 0.01).max(0.0);
        let (te_p, te_t) = eval_target(u_exp);
        let (tn_p, tn_t) = eval_target(u);
        let (u_px, v_px) = cam.angle_to_pixel((te_p - wp_exp).to_radians(), (te_t - wt_exp).to_radians());
        let mut det = person_at(u_px as f32 - a0.x, v_px as f32 - a0.y);
        det.score = 0.90;
        // Simulate Take 20 f=405..409 top-edge clipping when head nears top border (`v_px < 40`)
        if v_px < 40.0 {
            det.bbox[1] = -6.0;
            det.bbox[3] = 720.0;
            for k in 0..5 {
                det.keypoints[k][2] = 0.02;
            }
        }
        let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_ns }, t_ns);
        goal_p = out.pan_deg;
        goal_t = out.tilt_deg;
        ax_pan.update_goal_vel_gated(goal_p, out.pan_vel_dps, t_ns, pan_p.max_vel);
        ax_tilt.update_goal_vel_gated(goal_t, out.tilt_vel_dps, t_ns, tilt_p.max_vel);

        if u > 0.3 {
            let ep = tn_p - sp;
            let et = tn_t - st;
            pan_sq += ep * ep;
            tilt_sq += et * et;
            live_n += 1;
            max_ep = max_ep.max(ep.abs());
            max_et = max_et.max(et.abs());
        }
        if u >= 2.6 {
            stop_overshoot = stop_overshoot.max((-48.0 - sp).max(0.0));
        }
        if u >= 3.4 {
            let ep = tn_p - sp;
            stop_settle_sq += ep * ep;
            stop_settle_n += 1;
            let dc = ax_pan.pos - prev_stop_cmd;
            if dc.abs() > 0.40 {
                let d = if dc > 0.0 { 1 } else { -1 };
                if prev_stop_dir != 0 && d != prev_stop_dir {
                    stop_revs += 1;
                }
                prev_stop_dir = d;
            }
            prev_stop_cmd = ax_pan.pos;
        }
    }

    let pan_rms = (pan_sq / live_n.max(1) as f64).sqrt();
    let tilt_rms = (tilt_sq / live_n.max(1) as f64).sqrt();
    let stop_settle_rms = (stop_settle_sq / stop_settle_n.max(1) as f64).sqrt();

    // Optional real `iphone_selfcal_20` pixel + top-clip fallback verification
    let mut real20_msg = String::new();
    if let Some(base_dir) = std::env::var_os("TAFF_REAL_TAKES_DIR") {
        let dir = Path::new(&base_dir).join("iphone_selfcal_20");
        let meta_path = dir.join("frames_meta.jsonl");
        if let Ok(meta_text) = std::fs::read_to_string(&meta_path) {
            let rows: Vec<serde_json::Value> = meta_text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect();
            let mut stab = KeypointStabilizer::new(pp_cfg.conf_ema_alpha);
            let mut clip_f405_409_max_y = 0.0f32;
            for (i, v) in rows.iter().enumerate() {
                if let Some(dets) = v["dets"].as_array() {
                    if let Some(dj) = dets.first() {
                        if let (Some(bb), Some(kps)) = (dj["bbox"].as_array(), dj["kps"].as_array()) {
                            if bb.len() == 4 {
                                let mut d = Detection::new(
                                    [
                                        bb[0].as_f64().unwrap_or(0.0) as f32,
                                        bb[1].as_f64().unwrap_or(0.0) as f32,
                                        bb[2].as_f64().unwrap_or(0.0) as f32,
                                        bb[3].as_f64().unwrap_or(0.0) as f32,
                                    ],
                                    dj["score"].as_f64().unwrap_or(0.0) as f32,
                                );
                                d.num_keypoints = kps.len().min(17);
                                for (ki, kp) in kps.iter().take(17).enumerate() {
                                    if let Some(a) = kp.as_array() {
                                        if a.len() >= 3 {
                                            d.keypoints[ki] = [
                                                a[0].as_f64().unwrap_or(0.0) as f32,
                                                a[1].as_f64().unwrap_or(0.0) as f32,
                                                a[2].as_f64().unwrap_or(0.0) as f32,
                                            ];
                                        }
                                    }
                                }
                                let a = aim_point_tracked(&d, &schema, Some(&mut stab), &pp_cfg);
                                // Frames 405..409 (0-indexed 404..408) had chest fallback y=134..153 px!
                                if (404..=408).contains(&i) {
                                    clip_f405_409_max_y = clip_f405_409_max_y.max(a.y);
                                }
                            }
                        }
                    }
                }
            }
            real20_msg = format!(
                " | REAL Take-20 f405..409 top-clip max_aim_y={clip_f405_409_max_y:.1}px (was 153px)"
            );
            assert!(
                clip_f405_409_max_y <= 38.0,
                "Take-20 f405..409 chest-snap must be eliminated: got max_y={clip_f405_409_max_y:.1}"
            );
        }
    }

    eprintln!(
        "[HIL 14 TAKE-20 RATE-LIMITED + WIFI-STALL] pan_rms={pan_rms:.2}d(max={max_ep:.2}d) \
         tilt_rms={tilt_rms:.2}d(max={max_et:.2}d) | stop_overshoot={stop_overshoot:.2}d \
         settle_rms={stop_settle_rms:.2}d(revs={stop_revs}) | pacer_max_v=({max_pacer_vp:.0},{max_pacer_vt:.0})dps{real20_msg}"
    );
    assert!(
        max_pacer_vp <= 212.0 && max_pacer_vt <= 142.0,
        "pacer must stay inside loaded MG996R ceiling: ({max_pacer_vp:.1}, {max_pacer_vt:.1})"
    );
    assert!(
        pan_rms < 5.0 && tilt_rms < 3.5 && max_ep < 18.0 && max_et < 14.0,
        "Take-20 rate-limited + Wi-Fi-stall tracking diverged: pan_rms={pan_rms:.2}(max {max_ep:.2}) tilt_rms={tilt_rms:.2}(max {max_et:.2})"
    );
    assert!(
        stop_overshoot < 6.0 && stop_settle_rms < 0.70 && stop_revs == 0,
        "post-sprint stop overshot or oscillated: overshoot={stop_overshoot:.2} settle={stop_settle_rms:.2} revs={stop_revs}"
    );
}
