//! Everything after inference, in one allocation-free step per frame:
//!
//! detections, then primary-subject association, aim point, pixel angle plus
//! gimbal angle at exposure, IMM in the gimbal base frame, lead to actuation
//! time, optional One Euro, limits, and finally the v2 packet.
//!
//! When the subject is unseen the IMM coasts for `hold_time_s`, then an
//! expanding search pattern runs around the last estimate, then the gimbal
//! returns home (STATE_CENTER), matching the `search:` section of config.yaml.

use crate::assoc::{AssocConfig, AssocEvent, PrimaryTracker};
use crate::auto_ctl::{AutoController, AutoCtlConfig, AutoInput, AutoPhase};
use crate::autocal::{
    BackgroundMotion, GyroVideoSync, LaserAutoBoresight, LaserTrimConfig, MountCalConfig, MountCalStatus,
    OnlineMountCal, PhoneImuCal, PhoneImuStatus, RawImuSample, VideoPlantLagId,
};
use crate::camera::CameraModel;
use crate::gimbal::{GimbalEstimator, GyroFusionConfig, ServoModelConfig};
use crate::imm::{Imm, ImmConfig, UpdateOutcome};
use crate::one_euro::OneEuro2;
use crate::pose::{
    aim_point_tracked, AimSource, KeypointStabilizer, PoseSchema, PostprocessConfig, TargetKind,
};
use crate::protocol::{
    build_state_flags, clamp_i16, clamp_u8, StateSource, TrackingPacketV2, FLAG_LASER_ON,
    QUALITY_FLAG_MANUAL, QUALITY_VALUE_MASK,
};
use crate::smoothing::{
    BacklashCompensator, BacklashConfig, MicroRelock, MicroRelockConfig, VelocitySmoother2,
    VelocitySmootherConfig,
};
use crate::types::{Detection, Detections, FrameTiming};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchConfig {
    pub enabled: bool,
    pub start_after_s: f64,
    pub timeout_s: f64,
    pub initial_radius_deg: f64,
    pub max_radius_deg: f64,
    pub expansion_rate_dps: f64,
    pub scan_speed_dps: f64,
    pub tilt_amplitude_ratio: f64,
    pub prediction_horizon_s: f64,
    pub return_home: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            start_after_s: 0.25,
            timeout_s: 6.0,
            initial_radius_deg: 2.0,
            max_radius_deg: 24.0,
            expansion_rate_dps: 6.0,
            scan_speed_dps: 18.0,
            tilt_amplitude_ratio: 0.35,
            prediction_horizon_s: 0.6,
            return_home: true,
        }
    }
}

/// Explicit opt-in laser emitter policy (`FLAG_LASER_ON`, ESP32 GPIO 14).
/// Defaults to `Off`; the relay bit (`FLAG_RELAY_ON`) is never emitted by Rust.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LaserMode {
    /// Never set `FLAG_LASER_ON` (default).
    #[default]
    Off,
    /// Set `FLAG_LASER_ON` while a target lock is actively acquired.
    OnLock,
    /// Set `FLAG_LASER_ON` on every fresh packet (for boresight alignment).
    Always,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputConfig {
    pub invert_pan: bool,
    pub invert_tilt: bool,
    pub pan_limit_deg: f64,
    pub tilt_limit_deg: f64,
    /// Optional asymmetric physical servo bounds (deg, internal frame).
    /// When `None`, falls back to symmetric `[-limit, +limit]`.
    pub pan_min_deg: Option<f64>,
    pub pan_max_deg: Option<f64>,
    pub tilt_min_deg: Option<f64>,
    pub tilt_max_deg: Option<f64>,
    /// Residual delay from packet send to the servo reaching the command (s).
    pub actuation_lead_s: f64,
    /// Cap on the whole prediction horizon from exposure (s).
    pub lead_max_s: f64,
    /// Maximum exposure age (s) allowed to stay in Projected IMM mode without
    /// flipping into incremental Measured feedback.
    pub max_project_age_s: f64,
    /// Keep Projected mode across brief single-frame head-quality dips once entered.
    pub project_hysteresis: bool,
    /// One Euro on the outgoing angle (deg domain). None = off.
    pub one_euro: Option<(f64, f64, f64)>,
    /// EMA + deadband + slew smoother applied to lead velocity and outgoing wire velocity.
    pub velocity_smoother: VelocitySmootherConfig,
    /// Short reversal pulse to absorb MG996R gear slack.
    pub backlash: BacklashConfig,
    /// Brief-loss reacquisition gain ramp (targets 30-120 ms micro-loss jitter).
    pub micro_relock: MicroRelockConfig,
    /// Static laser/tube boresight command offset at `parallax_ref_omega_rad` (deg,
    /// internal camera sign). Added to desired gimbal angle so the laser/tube axis hits
    /// the target; equivalently, if the laser dot appears at camera angle
    /// `(cam_pan, cam_tilt)`, set `boresight = (-cam_pan, -cam_tilt)`.
    pub boresight_pan_deg: f64,
    pub boresight_tilt_deg: f64,
    /// Optional monocular parallax slope (deg per radian of apparent human ear-to-ear
    /// angular width). Compensates camera-to-laser baseline separation across depth:
    /// `effective = boresight + parallax * (omega_head_rad - parallax_ref_omega_rad)`.
    /// Leave `0.0` (default) for pure static boresight.
    pub parallax_pan_deg_per_rad: f64,
    pub parallax_tilt_deg_per_rad: f64,
    /// Reference ear-to-ear angular width (rad) where `boresight_*_deg` applies (~1 m = 0.15 rad).
    pub parallax_ref_omega_rad: f64,
    /// When true, an external paced output thread records the actual sent gimbal
    /// commands via `TrackerCore::record_actual_command`, so `step` does not
    /// double-record the raw unpaced command into `GimbalEstimator`.
    pub external_command_feed: bool,
    /// Explicit opt-in laser emitter policy (`Off` by default).
    pub laser: LaserMode,
    /// Aim with one fading-memory filter instead of the IMM + Singer lead stack.
    /// The recorded iPhone runs 15-20 show that stack overshooting turns.
    pub steady_follow: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            invert_pan: false,
            invert_tilt: true,
            pan_limit_deg: 110.0,
            tilt_limit_deg: 73.0,
            pan_min_deg: None,
            pan_max_deg: None,
            tilt_min_deg: None,
            tilt_max_deg: None,
            actuation_lead_s: 0.048,
            lead_max_s: 0.15,
            max_project_age_s: 0.15,
            project_hysteresis: false,
            one_euro: None,
            velocity_smoother: VelocitySmootherConfig::default(),
            backlash: BacklashConfig::default(),
            micro_relock: MicroRelockConfig::default(),
            boresight_pan_deg: 0.0,
            boresight_tilt_deg: 0.0,
            parallax_pan_deg_per_rad: 0.0,
            parallax_tilt_deg_per_rad: 0.0,
            parallax_ref_omega_rad: 0.15,
            external_command_feed: false,
            laser: LaserMode::Off,
            steady_follow: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrackerConfig {
    pub schema: PoseSchema,
    pub postprocess: PostprocessConfig,
    pub assoc: AssocConfig,
    pub imm: ImmConfig,
    pub servo: ServoModelConfig,
    pub gyro: GyroFusionConfig,
    pub search: SearchConfig,
    pub output: OutputConfig,
    pub hold_time_s: f64,
    /// Aim-point pixel noise used to derive IMM measurement noise.
    pub aim_sigma_px: f64,
    /// How far off (s) the servo model's idea of *when* the gimbal moved can
    /// be. Times the gimbal rate, it is added to the measurement noise.
    pub gimbal_timing_sigma_s: f64,
    /// The same with fresh gyro samples (gyro sees the real motion).
    pub gimbal_timing_sigma_gyro_s: f64,
    /// Camera-on-gimbal controller. Uses a bounded IMM reference on fresh,
    /// reliable poses and incremental feedback otherwise.
    pub auto_ctl: Option<AutoCtlConfig>,
    /// Online camera-to-gimbal roll/FOV/endstop self-calibrator (works without laser).
    pub mount_cal: MountCalConfig,
    /// Online 1D epipolar laser-dot closed-loop boresight trimmer (active when laser is on).
    pub laser_trim: LaserTrimConfig,
    /// Rolling-shutter full-frame top-to-bottom sensor readout duration (s).
    /// When `> 0.0`, each detection's effective exposure timestamp is shifted to its exact
    /// sensor row `t_meas = exposure_mid_ns + (aim_y / H - 0.5) * rolling_shutter_readout_s`,
    /// eliminating intra-frame phase skew during fast slews. Defaults to `0.0` (global shutter).
    pub rolling_shutter_readout_s: f64,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            schema: PoseSchema::human(),
            postprocess: PostprocessConfig::default(),
            assoc: AssocConfig::default(),
            imm: ImmConfig::default(),
            servo: ServoModelConfig::default(),
            gyro: GyroFusionConfig::default(),
            search: SearchConfig::default(),
            output: OutputConfig::default(),
            hold_time_s: 2.0,
            aim_sigma_px: 1.5,
            gimbal_timing_sigma_s: 0.006,
            gimbal_timing_sigma_gyro_s: 0.0015,
            auto_ctl: None,
            mount_cal: MountCalConfig::default(),
            laser_trim: LaserTrimConfig::default(),
            rolling_shutter_readout_s: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Tracking,
    Coasting,
    Searching,
    Home,
}

/// Per-frame result, for the packet writer and telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepOutput {
    pub packet: TrackingPacketV2,
    pub phase: Phase,
    pub event: AssocEvent,
    pub imm: Option<UpdateOutcome>,
    /// Commanded angles (deg, internal sign convention, before inversion).
    pub pan_deg: f64,
    pub tilt_deg: f64,
    pub pan_vel_dps: f64,
    pub tilt_vel_dps: f64,
    /// Prediction horizon used, from exposure (s).
    pub horizon_s: f64,
    pub aim_px: Option<(f32, f32)>,
    pub agility: f64,
}

/// Memory of the steady-follow filter (s): longer is calmer, shorter follows turns sooner.
const STEADY_TAU_S: f64 = 0.070;
/// How long an acceleration is believed to last (s), as in Singer's manoeuvring target model.
const STEADY_ACC_FADE_S: f64 = 1.0;
/// The lead is `T * (1 - exp(-delay / T))`: people turn, so a speed is not trusted for long.
const STEADY_LEAD_T_S: f64 = 0.17;
/// Tilt turns around sooner than pan (bobbing, crouching), so its speed is trusted for less time.
const STEADY_TILT_LEAD_T_S: f64 = 0.10;
/// Range for the learned motion scale. The runs measure 1.0 to 1.1 on both axes, and more when he
/// stands close. A short self-check can misread it (0.71 once), and a low scale overcorrects: the
/// camera then swings by itself.
const STEADY_SCALE_MIN: f64 = 1.0;
const STEADY_SCALE_MAX: f64 = 1.12;
/// Share of the measured tilt offset used per frame. Up close one deg of tilt moves the picture by up
/// to 1.4 deg, and a full correction then overshoots. The aim point itself stays the same.
const STEADY_TILT_SHARE: f64 = 0.83;
/// Pacing (20 ms) and ring shaping (30 ms) on top of the exposure age and the servo lag (s).
const STEADY_PIPE_S: f64 = 0.050;
/// Cap on the delay the lead covers (s).
const STEADY_HORIZON_MAX_S: f64 = 0.250;
/// While the target is missed, carry its motion on: the lead grows to this (s) with this time (s).
const STEADY_COAST_LEAD_S: f64 = 0.22;
const STEADY_COAST_T_S: f64 = 0.15;
/// After this long without the target, hold (ns).
const STEADY_COAST_NS: i64 = 800_000_000;
/// Below about this rate (deg/s) the velocity lead fades out, so noise at rest is not amplified.
const STEADY_REST_DPS: f64 = 9.0;
/// At rest the command only follows goal changes beyond this (deg). Fades out by `STEADY_HOLD_DPS`.
const STEADY_HOLD_DEG: f64 = 0.40;
const STEADY_HOLD_DPS: f64 = 12.0;
/// Restart from the measurement after a longer gap than this (ns).
const STEADY_GAP_NS: i64 = 300_000_000;

/// One axis of a critically damped third-order fading-memory (g-h-k) filter (deg, base frame).
/// The acceleration keeps the speed estimate up to date in a turn.
#[derive(Clone, Copy, Debug, Default)]
struct SteadyAxis {
    pos: f64,
    vel: f64,
    acc: f64,
}

impl SteadyAxis {
    fn update(&mut self, z: f64, dt: f64) {
        let th = (-dt / STEADY_TAU_S).exp();
        let q = 1.0 - th;
        self.pos += self.vel * dt + 0.5 * self.acc * dt * dt;
        self.vel += self.acc * dt;
        let e = z - self.pos;
        self.pos += (1.0 - th * th * th) * e;
        self.vel += 1.5 * q * q * (1.0 + th) * e / dt;
        self.acc = (self.acc + q * q * q * e / (dt * dt)) * (-dt / STEADY_ACC_FADE_S).exp();
    }

    /// Next command: the direction `lead_s` ahead, held still for small changes at rest.
    fn command(&self, lead_s: f64, boresight_deg: f64, prev_cmd: f64) -> f64 {
        let v = self.vel;
        let soft_v = v * v * v / (v * v + STEADY_REST_DPS * STEADY_REST_DPS);
        let goal = self.pos + soft_v * lead_s + boresight_deg;
        let hold = STEADY_HOLD_DEG * (1.0 - (v.abs() / STEADY_HOLD_DPS).min(1.0));
        let step = goal - prev_cmd;
        prev_cmd + step.signum() * (step.abs() - hold).max(0.0)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SteadyFollow {
    pan: SteadyAxis,
    tilt: SteadyAxis,
    t_ns: Option<i64>,
    /// When the target last steered the gimbal, and the pan and tilt leads used then (s).
    steered: Option<(i64, [f64; 2])>,
}

impl SteadyFollow {
    fn update(&mut self, t_ns: i64, pan_deg: f64, tilt_deg: f64) {
        match self.t_ns {
            Some(t0) if t_ns <= t0 => return,
            Some(t0) if t_ns - t0 < STEADY_GAP_NS => {
                let dt = (t_ns - t0) as f64 * 1e-9;
                self.pan.update(pan_deg, dt);
                self.tilt.update(tilt_deg, dt);
            }
            _ => {
                self.pan = SteadyAxis { pos: pan_deg, ..Default::default() };
                self.tilt = SteadyAxis { pos: tilt_deg, ..Default::default() };
            }
        }
        self.t_ns = Some(t_ns);
    }

    /// Pan and tilt lead for a target measured `delay_s` before the camera can point at it.
    fn lead(&mut self, now_ns: i64, delay_s: f64, scale: f64) -> [f64; 2] {
        let lead = [STEADY_LEAD_T_S, STEADY_TILT_LEAD_T_S].map(|t| scale * t * (1.0 - (-delay_s / t).exp()));
        self.steered = Some((now_ns, lead));
        lead
    }

    /// Lead while the target is missed: it starts from the last one, so a single miss moves nothing oddly.
    fn coast_lead(&self, now_ns: i64) -> Option<[f64; 2]> {
        let (t0, lead) = self.steered?;
        let gap = now_ns - t0;
        let share = 1.0 - (-(gap as f64 * 1e-9) / STEADY_COAST_T_S).exp();
        (gap <= STEADY_COAST_NS).then(|| lead.map(|l| l + (STEADY_COAST_LEAD_S - l) * share))
    }
}

/// Puts frame times back on the camera's own beat. The camera exposes evenly, while the time
/// label of each phone frame bounces by about 4 ms, which reads as speed noise in fast motion.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameClock {
    last_ns: Option<i64>,
}

impl FrameClock {
    const PERIOD_NS: f64 = 1e9 / 60.0;

    pub fn even(&mut self, raw_ns: i64) -> i64 {
        let even = match self.last_ns {
            Some(last) if (raw_ns - last).abs() < 500_000_000 => {
                let frames = ((raw_ns - last) as f64 / Self::PERIOD_NS).round().max(0.0);
                let beat = last + (frames * Self::PERIOD_NS) as i64;
                (beat + (raw_ns - beat) / 20).max(last + 1_000)
            }
            _ => raw_ns,
        };
        self.last_ns = Some(even);
        even
    }
}

#[derive(Debug)]
pub struct TrackerCore {
    cfg: TrackerConfig,
    cam: CameraModel,
    assoc: PrimaryTracker,
    stabilizer: KeypointStabilizer,
    imm: Imm,
    gimbal: GimbalEstimator,
    euro: Option<OneEuro2>,
    seq: u16,
    last_exposure_ns: Option<i64>,
    last_meas_ns: Option<i64>,
    last_seen_ns: Option<i64>,
    search_origin: Option<(i64, f64, f64)>,
    last_cmd: (f64, f64),
    last_confidence: f32,
    auto: AutoController,
    last_auto_ns: Option<i64>,
    last_step_ns: Option<i64>,
    was_projected: bool,
    lead_vel_smoother: VelocitySmoother2,
    cmd_vel_smoother: VelocitySmoother2,
    backlash: BacklashCompensator,
    micro_relock: MicroRelock,
    /// Box centre minus aim point at the last match (px): the predictor tracks
    /// the aim point, association works on boxes.
    aim_to_box: (f32, f32),
    /// EMA-smoothed apparent ear-to-ear angular width (rad) for dynamic parallax boresight.
    head_omega_rad: Option<f64>,
    /// Online crooked-mount roll/FOV/endstop self-calibrator.
    mount_cal: OnlineMountCal,
    /// Online 1D epipolar laser-dot closed-loop boresight trimmer.
    laser_trim: LaserAutoBoresight,
    /// Online 3D smartphone IMU auto-axis, gravity-roll, and plant-delay calibrator.
    imu_cal: PhoneImuCal,
    /// Pure-video online servo plant-lag identifier (zero IMU dependency).
    video_lag: VideoPlantLagId,
    /// Online cross-check detecting hidden OS/browser gyro pipeline lag behind video (e.g. iOS Safari).
    gyro_sync: GyroVideoSync,
    /// Consecutive active-motion frames where `|gest - model|` diverged >= 7.5 deg while both
    /// command and gyro were whipping >= 25 dps (catches delayed browser gyro even with 0 bg_flow).
    gyro_div_frames: u8,
    /// Latest commanded gimbal rates (dps) for online gyro-to-command system ID.
    last_cmd_vel_dps: (f64, f64),
    /// Reusable stack buffer for filtered detections (zero per-frame heap alloc).
    filtered_dets: Detections,
    steady: SteadyFollow,
}

impl TrackerCore {
    pub fn new(mut cfg: TrackerConfig, cam: CameraModel) -> Self {
        cfg.imm.r_sigma = cam.pixel_sigma_to_rad(cfg.aim_sigma_px).max(1e-5);
        let euro = cfg.output.one_euro.map(|(m, b, d)| OneEuro2::new(m, b, d));
        let o = cfg.output;
        let pan_min = o.pan_min_deg.unwrap_or(-o.pan_limit_deg).max(-o.pan_limit_deg);
        let pan_max = o.pan_max_deg.unwrap_or(o.pan_limit_deg).min(o.pan_limit_deg);
        let tilt_min = o.tilt_min_deg.unwrap_or(-o.tilt_limit_deg).max(-o.tilt_limit_deg);
        let tilt_max = o.tilt_max_deg.unwrap_or(o.tilt_limit_deg).min(o.tilt_limit_deg);
        let mut mount_cfg = cfg.mount_cal;
        if o.steady_follow {
            mount_cfg.min_scale = mount_cfg.min_scale.max(STEADY_SCALE_MIN);
            mount_cfg.max_scale = mount_cfg.max_scale.min(STEADY_SCALE_MAX);
        }
        let mount_cal = OnlineMountCal::new(mount_cfg, pan_min, pan_max, tilt_min, tilt_max);
        let laser_trim = LaserAutoBoresight::new(cfg.laser_trim);
        Self {
            assoc: PrimaryTracker::new(cfg.assoc, cam.width as f32, cam.height as f32),
            stabilizer: KeypointStabilizer::new(cfg.postprocess.conf_ema_alpha),
            imm: Imm::new(cfg.imm),
            gimbal: GimbalEstimator::new(cfg.servo, cfg.gyro),
            euro,
            cam,
            cfg,
            seq: 0,
            last_exposure_ns: None,
            last_meas_ns: None,
            last_seen_ns: None,
            search_origin: None,
            last_cmd: (0.0, 0.0),
            last_confidence: 0.0,
            auto: AutoController::new(),
            last_auto_ns: None,
            last_step_ns: None,
            was_projected: false,
            lead_vel_smoother: VelocitySmoother2::default(),
            cmd_vel_smoother: VelocitySmoother2::default(),
            backlash: BacklashCompensator::default(),
            micro_relock: MicroRelock::default(),
            aim_to_box: (0.0, 0.0),
            head_omega_rad: None,
            mount_cal,
            laser_trim,
            imu_cal: PhoneImuCal::new(),
            video_lag: VideoPlantLagId::new(),
            gyro_sync: GyroVideoSync::new(),
            gyro_div_frames: 0,
            last_cmd_vel_dps: (0.0, 0.0),
            filtered_dets: Detections::default(),
            steady: SteadyFollow::default(),
        }
    }

    pub fn config(&self) -> &TrackerConfig {
        &self.cfg
    }

    pub fn camera(&self) -> &CameraModel {
        &self.cam
    }

    /// Install a new camera model (resolution or rotation change).
    pub fn set_camera(&mut self, cam: CameraModel) {
        self.cam = cam;
        self.imm.reset();
        self.last_meas_ns = None;
        self.assoc = PrimaryTracker::new(self.cfg.assoc, cam.width as f32, cam.height as f32);
    }

    /// Active laser/tube boresight offset (deg, internal sign), incorporating
    /// monocular depth parallax and online 1D epipolar laser trim.
    pub fn active_boresight_deg(&self) -> (f64, f64) {
        let o = self.cfg.output;
        let (tp, tt) = self.laser_trim.trim_deg();
        let (base_p, base_t) = if o.parallax_pan_deg_per_rad == 0.0 && o.parallax_tilt_deg_per_rad == 0.0 {
            (o.boresight_pan_deg, o.boresight_tilt_deg)
        } else {
            let omega = self.head_omega_rad.unwrap_or(o.parallax_ref_omega_rad).clamp(0.03, 0.35);
            let d_om = omega - o.parallax_ref_omega_rad;
            (
                o.boresight_pan_deg + o.parallax_pan_deg_per_rad * d_om,
                o.boresight_tilt_deg + o.parallax_tilt_deg_per_rad * d_om,
            )
        };
        ((base_p + tp).clamp(-20.0, 20.0), (base_t + tt).clamp(-20.0, 20.0))
    }

    /// Map a pixel coordinate through the pinhole model plus online mount roll/FOV correction.
    #[inline]
    pub fn pixel_to_gimbal_angle(&self, u: f64, v: f64) -> (f64, f64) {
        let (pp_nom, pt_nom) = self.cam.pixel_to_angle(u, v);
        self.mount_cal.correct_ray(pp_nom, pt_nom)
    }

    /// Pixel location of the active laser/tube boresight crosshair.
    pub fn boresight_pixel(&self) -> (f64, f64) {
        let (bp, bt) = self.active_boresight_deg();
        let (np, nt) = self.mount_cal.gimbal_to_nominal_ray(-bp.to_radians(), -bt.to_radians());
        self.cam.angle_to_pixel(np, nt)
    }

    /// Feed static-background optical rotation into the online 4-DOF roll/skew/FOV/polarity/endstop
    /// self-calibrator. If an automatic servo polarity flip occurs, immediately resets the IMM
    /// motion state so no stale opposite-sign velocity carries over.
    pub fn observe_background_motion(&mut self, bg: BackgroundMotion) {
        if bg.t_curr_ns <= bg.t_prev_ns {
            return;
        }
        // If live phone gyroscope proves the camera body is physically stationary (e.g. servo
        // power off, mechanical jam, or transient UDP blackout during --self-cal), any optical
        // flow is foreground motion — never allow it to false-flip servo polarity or bias scale!
        if self.imu_cal.is_physically_stationary() {
            return;
        }
        // Pair camera optical rotation against pure command-space servo model motion so
        // physical actuator throw (e.g. 270-deg servo) and bent-bracket skew stay 100%
        // observable instead of cancelling out against camera-mounted gyro.
        let (gp0, gt0) = self.gimbal.model_angle_at(bg.t_prev_ns);
        let (gp1, gt1) = self.gimbal.model_angle_at(bg.t_curr_ns);
        if self.mount_cal.observe(bg, gp1 - gp0, gt1 - gt0, gp1.to_degrees(), gt1.to_degrees()) {
            self.gyro_sync = GyroVideoSync::new();
            self.video_lag = VideoPlantLagId::new();
            self.imu_cal.clear_visual_signs();
            self.gimbal.reset_gyro_fusion();
            self.gimbal.reset_visual_fusion();
            self.imm.reset();
            self.steady = SteadyFollow::default();
            self.lead_vel_smoother.reset();
            self.cmd_vel_smoother.reset();
            self.was_projected = false;
            return;
        }
        // Cross-check phone gyro polarity/latency and measure true per-axis physical servo lag
        // directly from video optical flow at exact PC exposure midpoint `t_mid_ns`.
        let dt_s = (bg.t_curr_ns - bg.t_prev_ns) as f64 * 1e-9;
        if dt_s > 0.005 && dt_s < 0.12 && bg.inliers >= 4 && bg.quality >= 0.40 {
            let (vp_rad, vt_rad) = self.mount_cal.correct_ray(bg.rot_pan_rad, bg.rot_tilt_rad);
            let (vis_p_dps, vis_t_dps) = (vp_rad.to_degrees() / dt_s, vt_rad.to_degrees() / dt_s);
            // Visual-Gyro Smith Predictor anchor: fuse high-confidence static-background camera
            // rotation at exact exposure timestamps so `angle_at(t_exp)` cancels servo dead-time,
            // stick-slip, and backlash in `IMM` whenever real-time phone gyro is absent/lagged.
            // (`model_angle_at()` remains pure command-space for `OnlineMountCal`.)
            if bg.inliers >= 6 && bg.quality >= 0.50 {
                self.gimbal.record_visual_motion(bg.t_prev_ns, bg.t_curr_ns, vp_rad, vt_rad);
            }
            let t_mid = bg.t_prev_ns + (bg.t_curr_ns - bg.t_prev_ns) / 2;
            let (cmd_p_dps, cmd_t_dps) = self.gimbal.commanded_vel_dps_at(t_mid);
            let (mod_p_rad, mod_t_rad) = self.gimbal.model_angle_at(bg.t_curr_ns);
            let (mod_p0_rad, mod_t0_rad) = self.gimbal.model_angle_at(bg.t_prev_ns);
            let mod_rate_dps =
                (mod_p_rad - mod_p0_rad).hypot(mod_t_rad - mod_t0_rad).to_degrees() / dt_s;
            let mut newly_lagged = false;
            if mod_rate_dps >= 6.0 || cmd_p_dps.hypot(cmd_t_dps) >= 6.0 {
                newly_lagged |= self.gyro_sync.record_vis(t_mid, vis_p_dps, vis_t_dps);
            }
            let (vp_sgn, vt_sgn) = self.gyro_sync.visual_signs();
            if (vp_sgn != 0 || vt_sgn != 0) && self.imu_cal.apply_visual_signs(vp_sgn, vt_sgn) {
                self.gimbal.reset_gyro_fusion();
                self.imm.reset();
                self.lead_vel_smoother.reset();
            }
            let vlag_updated =
                self.video_lag.observe(t_mid, cmd_p_dps, cmd_t_dps, vis_p_dps, vis_t_dps);
            // Unconditional physics cross-check: on any real-time IMU, `cmd -> physical shaft`
            // is ALWAYS faster than `cmd -> video` (by 25-65 ms of encode/decode age).
            // Whenever `imu_lag` exceeds `video_lag + 40 ms` (or pegs > 215 ms), the OS/browser
            // gyro pipeline is provably staler than video — override even a noisy startup sync!
            if let (Some(ilag), Some(vlag)) =
                (self.imu_cal.pan_lag_s(), self.video_lag.pan_lag_s())
            {
                if !self.gyro_sync.is_synced() && ilag > 0.165 && ilag - vlag > 0.065 {
                    newly_lagged |= self.gyro_sync.mark_lagged((ilag - vlag) * 1e3);
                }
            }
            if let Some(ilag) = self.imu_cal.pan_lag_s() {
                if ilag > 0.215 {
                    let est_delay = self
                        .video_lag
                        .pan_lag_s()
                        .map_or((ilag - 0.140) * 1e3, |v| ((ilag - v).max(0.060)) * 1e3);
                    newly_lagged |= self.gyro_sync.mark_lagged(est_delay);
                }
            }
            if newly_lagged {
                // Hidden OS/browser gyro delay detected (>42 ms direct or >40 ms via lag-ID):
                // immediately drop lagged gyro fusion and restore pure video/default plant model.
                self.gyro_div_frames = 0;
                self.gimbal.reset_gyro_fusion();
                let pan_lag = self
                    .video_lag
                    .pan_lag_s()
                    .map(|l| (0.55 * l, 0.45 * l))
                    .unwrap_or((self.cfg.servo.dead_time_s, self.cfg.servo.tau_s));
                let tilt_lag = self
                    .video_lag
                    .tilt_lag_s()
                    .map(|l| (0.55 * l, 0.45 * l))
                    .unwrap_or((self.cfg.servo.dead_time_s, self.cfg.servo.tau_s));
                self.set_servo_lag(Some(pan_lag), Some(tilt_lag));
                self.imm.reset();
                self.lead_vel_smoother.reset();
            }
            if vlag_updated && !(self.imu_fusion_allowed() && self.imu_cal.pan_lag_s().is_some()) {
                // On smooth ramps, velocity xcorr lag equals total effective plant span `L + tau`,
                // so `(0.55*lag, 0.45*lag)` matches real 60 Hz ESP32-S3 + MG996R (`Td=35, tau=25 ms`)
                // without bloating `tau` by +10..40 ms.
                // On a 2-axis gimbal the heavier pan base is not drastically faster than tilt,
                // so guard against a resolution-switch glitch locking pan way below tilt.
                let t_raw = self.video_lag.tilt_lag_s();
                let p_raw = match (self.video_lag.pan_lag_s(), t_raw) {
                    (Some(p), Some(t)) if p < 0.80 * t => Some(0.85 * t),
                    (p, _) => p,
                };
                let pan_lag = p_raw.map(|l| (0.55 * l, 0.45 * l));
                let tilt_lag = t_raw.map(|l| (0.55 * l, 0.45 * l));
                self.set_servo_lag(pan_lag, tilt_lag);
            }
            if bg.inliers >= 6
                && bg.quality >= 0.55
                && self.mount_cal.status().updates >= 3
                && self.imu_fusion_allowed()
            {
                if let Some((gp_opt, gt_opt)) = self.gimbal.gyro_rates_opt_at(t_mid) {
                    if self.imu_cal.verify_visual_sign(
                        vis_p_dps,
                        vis_t_dps,
                        gp_opt.map_or(0.0, f64::to_degrees),
                        gt_opt.map_or(0.0, f64::to_degrees),
                    ) {
                        self.gimbal.reset_gyro_fusion();
                        self.gyro_sync = GyroVideoSync::new();
                        self.imm.reset();
                        self.lead_vel_smoother.reset();
                    }
                }
            }
        }
    }

    /// Live servo lag update. Steady follow keeps the measured model from the config: a lag that
    /// drifts too long hides part of the camera's own motion, and following it swings the pan.
    fn set_servo_lag(&mut self, pan: Option<(f64, f64)>, tilt: Option<(f64, f64)>) {
        if !self.cfg.output.steady_follow {
            self.gimbal.set_axis_servo_lag(pan, tilt);
        }
    }

    /// Feed a detected red laser spot `(u_px, v_px)` into the online 1D epipolar trimmer.
    pub fn observe_laser_dot(&mut self, u_px: f64, v_px: f64, confidence: f64) -> bool {
        if self.cfg.output.laser == LaserMode::Off || confidence < 0.45 {
            return false;
        }
        // Skip laser boresight updates during fast slews (>30 dps) where rolling shutter
        // and motion blur smear the laser centroid.
        if let Some(t_exp) = self.last_exposure_ns {
            let (rp, rt) = self.gimbal.rate_at(t_exp);
            if rp.hypot(rt).to_degrees() > 30.0 {
                return false;
            }
        }
        // While tracking a locked subject, reject laser dots landing far outside the subject
        // box (e.g. a momentary overshoot onto a distant background wall with different parallax)
        // so depth parallax changes cannot yank `laser_trim` off the subject's face.
        if let Some([x1, y1, x2, y2]) = self.subject_box() {
            let mx = ((x2 - x1) * 0.15).max(40.0);
            let my = ((y2 - y1) * 0.15).max(40.0);
            if u_px < f64::from(x1 - mx)
                || u_px > f64::from(x2 + mx)
                || v_px < f64::from(y1 - my)
                || v_px > f64::from(y2 + my)
            {
                return false;
            }
        }
        let (lp_rad, lt_rad) = self.pixel_to_gimbal_angle(u_px, v_px);
        let (bp, bt) = self.active_boresight_deg();
        self.laser_trim.observe(lp_rad.to_degrees(), lt_rad.to_degrees(), bp, bt, confidence)
    }

    pub fn mount_cal_status(&self) -> MountCalStatus {
        self.mount_cal.status()
    }

    pub fn laser_trim_deg(&self) -> (f64, f64) {
        self.laser_trim.trim_deg()
    }

    pub fn active_limits_deg(&self) -> (f64, f64, f64, f64) {
        self.mount_cal.limits_deg()
    }

    /// Clear transient IMM/smoother state after an autonomous startup calibration sweep
    /// while preserving all learned mount/IMU/laser calibration parameters.
    pub fn reset_motion_after_self_cal(&mut self) {
        self.imm.reset();
        self.last_meas_ns = None;
        self.last_seen_ns = None;
        self.search_origin = None;
        self.was_projected = false;
        self.lead_vel_smoother.reset();
        self.cmd_vel_smoother.reset();
        self.backlash.reset();
        self.micro_relock.reset();
        if let Some(f) = &mut self.euro {
            f.reset();
        }
    }

    /// Build a safe tracking packet for an autonomous startup calibration probe angle
    /// `(pan_deg, tilt_deg, pan_vel_dps, tilt_vel_dps)` while feeding `GimbalEstimator`
    /// identically to live tracking. Never sets `FLAG_RELAY_ON`.
    pub fn calibration_packet(
        &mut self,
        now_ns: i64,
        pan_deg: f64,
        tilt_deg: f64,
        pan_vel_dps: f64,
        tilt_vel_dps: f64,
    ) -> TrackingPacketV2 {
        let o = self.cfg.output;
        let (pmin, pmax, tmin, tmax) = self.mount_cal.limits_deg();
        let pan = pan_deg.clamp(pmin, pmax);
        let tilt = tilt_deg.clamp(tmin, tmax);
        self.last_cmd = (pan, tilt);
        self.gimbal.advance_to(now_ns);
        if !o.external_command_feed {
            self.gimbal.record_command(
                now_ns,
                pan.to_radians(),
                tilt.to_radians(),
                pan_vel_dps.to_radians(),
                tilt_vel_dps.to_radians(),
            );
        }
        let ps = if o.invert_pan { -1.0 } else { 1.0 };
        let ts = if o.invert_tilt { -1.0 } else { 1.0 };
        self.seq = self.seq.wrapping_add(1);
        let mut state =
            build_state_flags(StateSource::Measurement, false, 0.0, pan_vel_dps.hypot(tilt_vel_dps), false);
        if o.laser == LaserMode::Always {
            state |= FLAG_LASER_ON;
        }
        TrackingPacketV2 {
            sequence: self.seq,
            timestamp_ms: (now_ns.div_euclid(1_000_000) & 0xFFFF_FFFF) as u32,
            pan: clamp_i16(pan * ps * 100.0),
            tilt: clamp_i16(tilt * ts * 100.0),
            pan_vel: clamp_i16(pan_vel_dps * ps * 100.0),
            tilt_vel: clamp_i16(tilt_vel_dps * ts * 100.0),
            confidence: 0,
            state,
            quality: 0,
            latency: 0,
        }
    }

    fn update_head_omega(&mut self, d: &Detection) {
        if self.cfg.schema.kind != TargetKind::Human || d.num_keypoints < 7 {
            return;
        }
        let min_vis = self.cfg.schema.min_keypoint_visibility;
        let pair = |a: usize, b: usize| -> Option<f64> {
            let ka = d.keypoints[a];
            let kb = d.keypoints[b];
            if ka[2] > min_vis
                && kb[2] > min_vis
                && ka[0].is_finite()
                && ka[1].is_finite()
                && kb[0].is_finite()
                && kb[1].is_finite()
            {
                let px = ((ka[0] - kb[0]) as f64).hypot((ka[1] - kb[1]) as f64);
                let rad = self.cam.pixel_sigma_to_rad(px);
                (rad.is_finite() && rad > 1e-4).then_some(rad)
            } else {
                None
            }
        };
        let (mut sum, mut wsum) = (0.0, 0.0);
        // Ears (3-4), eyes (1-2, anthropometry ~2.46x smaller than ear span),
        // shoulders (5-6, ~2.25x wider than ear span).
        if let Some(r) = pair(3, 4) {
            sum += r * 3.0;
            wsum += 3.0;
        }
        if let Some(r) = pair(1, 2) {
            sum += (r * 2.46) * 2.0;
            wsum += 2.0;
        }
        if let Some(r) = pair(5, 6) {
            sum += (r / 2.25) * 1.0;
            wsum += 1.0;
        }
        if wsum <= 0.0 {
            return;
        }
        let raw = (sum / wsum).clamp(0.03, 0.35);
        self.head_omega_rad = Some(match self.head_omega_rad {
            Some(prev) => 0.85 * prev + 0.15 * raw,
            None => raw,
        });
    }

    /// Feed a phone gyro sample already mapped to (pan, tilt) rad/s.
    /// Latest IMM state estimate (position, velocity, Singer acceleration, mode probabilities).
    pub fn imm_estimate(&self) -> Option<crate::imm::Estimate> {
        self.imm.estimate()
    }

    /// Estimated gimbal angle (deg, internal sign) at a past instant.
    pub fn gimbal_angle_deg_at(&self, t_ns: i64) -> (f64, f64) {
        let (p, t) = self.gimbal.angle_at(t_ns);
        (p.to_degrees(), t.to_degrees())
    }

    /// The association's current box for the locked subject (telemetry, overlays).
    pub fn subject_box(&self) -> Option<[f32; 4]> {
        self.assoc.predicted_box()
    }

    pub fn on_gyro(&mut self, t_ns: i64, pan_rate: f64, tilt_rate: f64) {
        self.gimbal.record_gyro(t_ns, pan_rate, tilt_rate);
    }

    /// Feed a raw 6-DOF browser/phone IMU sample (`DeviceMotionEvent`).
    /// Auto-discovers clamp roll, 3D pan/tilt axes, polarity, and real-time servo lag,
    /// fuses calibrated rates into `GimbalEstimator`, and returns `(pan_dps, tilt_dps)`
    /// for the 100 Hz cascaded Gyro-ESO inner loop.
    pub fn observe_phone_imu(&mut self, sample: RawImuSample) -> Option<(f64, f64)> {
        self.observe_phone_imu_with_arrival(sample, sample.t_ns)
    }

    /// Same as `observe_phone_imu`, passing raw host packet `arrived_ns` so bursty browser
    /// HTTP IMU stalls (>85 ms burst gap) keep 3D gravity clamp-roll active while staying
    /// safely gated off real-time `GimbalEstimator` / `Gyro-ESO` fusion.
    pub fn observe_phone_imu_with_arrival(
        &mut self,
        sample: RawImuSample,
        arrived_ns: i64,
    ) -> Option<(f64, f64)> {
        self.observe_phone_imu_axes_with_arrival(sample, arrived_ns)
            .map(|(p, t)| (p.unwrap_or(0.0), t.unwrap_or(0.0)))
    }

    /// Per-axis variant of `observe_phone_imu_with_arrival`: returns `Some((pan_dps_opt, tilt_dps_opt))`
    /// where only axes whose polarity has been visually verified by `GyroVideoSync` are `Some`,
    /// guaranteeing an unverified or inverted axis can never enter `GimbalEstimator` or `Gyro-ESO`.
    pub fn observe_phone_imu_axes_with_arrival(
        &mut self,
        sample: RawImuSample,
        arrived_ns: i64,
    ) -> Option<(Option<f64>, Option<f64>)> {
        // Pair each IMU sample against the EXACT historical command velocity at `sample.t_ns`
        // (falling back to `last_cmd_vel_dps` only before the first recorded command) so
        // 50-150 ms Safari HTTP IMU batching jitter can never alias plant lag or flip sign!
        let (vp_cmd, vt_cmd) = {
            let hist = self.gimbal.commanded_vel_dps_at(sample.t_ns);
            if hist.0 == 0.0 && hist.1 == 0.0 && self.gimbal.model_angle_at(sample.t_ns) == (0.0, 0.0) {
                self.last_cmd_vel_dps
            } else {
                hist
            }
        };
        let maybe_cal = self.imu_cal.observe_with_arrival(sample, arrived_ns, vp_cmd, vt_cmd);
        if self.imu_cal.take_sign_fault() {
            // Background-free watchdog caught sustained inverted cmd_vel <-> gyro correlation:
            // immediately flush fusion and require fresh visual re-verification before fusing again.
            self.gyro_div_frames = 0;
            self.gimbal.reset_gyro_fusion();
            self.gyro_sync = GyroVideoSync::new();
            self.imm.reset();
            self.lead_vel_smoother.reset();
            return None;
        }
        // Physical lag ceiling & unconditional lag-vs-video check even when bg_flow is masked
        // by a close-up person (e.g. Take 13: iOS Safari imu_lag=252-280ms vs real 144ms video!).
        if let Some(ilag) = self.imu_cal.pan_lag_s() {
            let exceeds_vlag = !self.gyro_sync.is_synced()
                && ilag > 0.165
                && self.video_lag.pan_lag_s().is_some_and(|vlag| ilag - vlag > 0.065);
            if ilag > 0.215 || exceeds_vlag {
                let est_delay = self
                    .video_lag
                    .pan_lag_s()
                    .map_or((ilag - 0.140) * 1e3, |v| ((ilag - v).max(0.060)) * 1e3);
                if self.gyro_sync.mark_lagged(est_delay) {
                    self.gyro_div_frames = 0;
                    self.gimbal.reset_gyro_fusion();
                    let pan_lag = self
                        .video_lag
                        .pan_lag_s()
                        .map(|l| (0.55 * l, 0.45 * l))
                        .unwrap_or((self.cfg.servo.dead_time_s, self.cfg.servo.tau_s));
                    let tilt_lag = self
                        .video_lag
                        .tilt_lag_s()
                        .map(|l| (0.55 * l, 0.45 * l))
                        .unwrap_or((self.cfg.servo.dead_time_s, self.cfg.servo.tau_s));
                    self.set_servo_lag(Some(pan_lag), Some(tilt_lag));
                    self.imm.reset();
                    self.lead_vel_smoother.reset();
                }
                return None;
            }
        }
        let st = self.imu_cal.status();
        if st.gravity_ready {
            // Instant Frame-1 crooked-clamp alignment from 3D gravity (before optical flow warms up).
            self.mount_cal.seed_gravity_roll(st.clamp_roll_deg);
            // Feed sign-invariant dual-axis GyroVideoSync from Sample #1 (even before pan_locked)
            // so real-time vs delayed browser gyro (e.g. iOS Safari +180 ms CoreMotion) and true
            // zero-lag visual polarity are proven BEFORE any gyro fusion is allowed.
            if let Some((pp, pt)) = self.imu_cal.projected_rates() {
                self.gyro_sync.record_gyro(sample.t_ns, pp, pt);
            }
        }
        // Prove-before-fuse: keep 3D gravity roll active, but ONLY inject gyro into
        // GimbalEstimator / Gyro-ESO once transport is continuous AND GyroVideoSync has
        // actively proven |gyro_vs_video_delay| <= 25 ms AND visually verified axis sign!
        let cal_rad = maybe_cal?;
        if !self.imu_fusion_allowed() {
            return None;
        }
        let (pan_vis_ok, tilt_vis_ok) = self.imu_cal.axis_vis_verified();
        let pan_ok = pan_vis_ok && st.pan_locked;
        let tilt_ok = tilt_vis_ok && st.tilt_locked;
        if !pan_ok && !tilt_ok {
            return None;
        }
        // Dual-sensor consensus throw normalization: scale gyro into command-space when
        // BOTH optical flow (`mount_cal`) and physical gyro (`imu_cal`) independently confirm
        // non-unity servo throw (high-throw 270-deg > 1.15x OR reduced-throw < 0.90x),
        // leaving nominal 1.0x servos untouched while preventing scale mismatch from winding
        // up Mahony PI gyro bias during closed-loop tracking.
        let mc = self.mount_cal.status();
        let (pr, tr) = self.imu_cal.axis_gyro_ratios();
        let norm_div = |scale: f64, ratio: f64| -> f64 {
            if mc.updates >= 8
                && ((scale > 1.15 && ratio > 1.15) || (scale < 0.90 && ratio > 0.35 && ratio < 0.90))
            {
                scale
            } else {
                1.0
            }
        };
        let pan_div = norm_div(mc.scale_pan, pr);
        let tilt_div = norm_div(mc.scale_tilt, tr);
        let cmd_pan_rad = pan_ok.then_some(cal_rad.0 / pan_div);
        let cmd_tilt_rad = tilt_ok.then_some(cal_rad.1 / tilt_div);
        let gp_dps_opt = cmd_pan_rad.map(f64::to_degrees);
        let gt_dps_opt = cmd_tilt_rad.map(f64::to_degrees);
        self.gimbal.record_gyro_axes(sample.t_ns, cmd_pan_rad, cmd_tilt_rad);
        // Background-free closed-loop phase-lag watchdog: during active powered motion
        // (`|cmd_vel| >= 25 dps` AND `|gyro| >= 25 dps` — NOT an unpowered stall where gyro~0),
        // a real-time synced gyro stays within ~3.5 deg of the servo model. Sustained >= 7.5 deg
        // divergence while both whip vigorously proves hidden browser gyro lag even with 0 bg_flow!
        if let Some(gp_dps) = gp_dps_opt {
            let (gp_est, _) = self.gimbal.angle_at(sample.t_ns);
            let (mp_est, _) = self.gimbal.model_angle_at(sample.t_ns);
            let off_deg = (gp_est - mp_est).to_degrees().abs();
            if vp_cmd.abs() >= 25.0 && gp_dps.abs() >= 25.0 && off_deg >= 7.5 {
                self.gyro_div_frames = self.gyro_div_frames.saturating_add(1);
                if self.gyro_div_frames >= 12 {
                    let est_delay = self
                        .imu_cal
                        .pan_lag_s()
                        .map_or(110.0, |l| ((l - 0.120).max(0.080)) * 1e3);
                    if self.gyro_sync.mark_lagged(est_delay) {
                        self.gyro_div_frames = 0;
                        self.gimbal.reset_gyro_fusion();
                        let pan_lag = self
                            .video_lag
                            .pan_lag_s()
                            .map(|l| (0.45 * l, 0.65 * l))
                            .unwrap_or((self.cfg.servo.dead_time_s, self.cfg.servo.tau_s));
                        let tilt_lag = self
                            .video_lag
                            .tilt_lag_s()
                            .map(|l| (0.45 * l, 0.65 * l))
                            .unwrap_or((self.cfg.servo.dead_time_s, self.cfg.servo.tau_s));
                        self.set_servo_lag(Some(pan_lag), Some(tilt_lag));
                        self.imm.reset();
                        self.lead_vel_smoother.reset();
                        return None;
                    }
                }
            } else if off_deg < 4.5 {
                self.gyro_div_frames = 0;
            }
        }
        // Continuous real-time IMU has 10 ms resolution without frame exposure blur, so it
        // directly tracks real-time servo lag whenever synced (including 20 ms STS3215 servos);
        // cap lag updates before sync verification so a hidden +175 ms Safari delay cannot
        // drag GimbalEstimator past 200 ms before `GyroVideoSync` completes its check.
        if pan_vis_ok {
            if let Some(lag_s) = self.imu_cal.pan_lag_s() {
                if lag_s >= 0.018 {
                    let hi = if self.gyro_sync.is_synced() { 0.220 } else { 0.175 };
                    let safe_lag = lag_s.clamp(0.018, hi);
                    // Cross-correlation peak of `e^{-Ls}/(1+tau*s)` sits near `L + 0.75*tau`,
                    // so `(0.45*lag, 0.65*lag)` recovers true total plant span `L + tau ~= 1.10*lag`.
                    self.gimbal.set_servo_lag(0.45 * safe_lag, 0.65 * safe_lag);
                }
            }
        }
        if cmd_pan_rad.is_some() || cmd_tilt_rad.is_some() {
            let (g_pan, g_tilt) = self.gimbal.angle_at(sample.t_ns);
            let lag_s = self
                .video_lag
                .pan_lag_s()
                .or_else(|| self.imu_cal.pan_lag_s())
                .unwrap_or(self.cfg.servo.dead_time_s + self.cfg.servo.tau_s);
            self.mount_cal.observe_imu_stall(
                sample.t_ns,
                lag_s,
                if cmd_pan_rad.is_some() { vp_cmd } else { 0.0 },
                if cmd_tilt_rad.is_some() { vt_cmd } else { 0.0 },
                gp_dps_opt.unwrap_or(0.0),
                gt_dps_opt.unwrap_or(0.0),
                g_pan.to_degrees(),
                g_tilt.to_degrees(),
            );
        }
        Some((gp_dps_opt, gt_dps_opt))
    }

    pub fn phone_imu_status(&self) -> PhoneImuStatus {
        self.imu_cal.status()
    }

    pub fn imu_continuous(&self) -> bool {
        self.imu_cal.is_stream_continuous()
    }

    /// Raw gravity-projected gyro speed (sensor units/s) once gravity is ready;
    /// used to distinguish true gimbal motion from a moving foreground person during self-cal.
    pub fn imu_projected_speed(&self) -> Option<f64> {
        self.imu_cal.projected_rates().map(|(p, t)| p.hypot(t))
    }

    pub fn imu_fusion_allowed(&self) -> bool {
        let (pv, tv) = self.imu_cal.axis_vis_verified();
        let lag_plausible = self.imu_cal.pan_lag_s().is_none_or(|l| l <= 0.215);
        // Require >= 6 real background-flow updates so a 2-frame moving-hand startup artifact
        // (Take 13) can never falsely approve a +108 ms delayed browser gyro!
        self.imu_cal.is_stream_continuous()
            && self.gyro_sync.is_synced()
            && !self.gyro_sync.is_lagged_behind_video()
            && (pv || tv)
            && lag_plausible
            && self.mount_cal.status().updates >= 6
    }

    pub fn gyro_video_delay_ms(&self) -> (bool, f64) {
        (self.gyro_sync.is_lagged_behind_video(), self.gyro_sync.measured_delay_ms())
    }

    pub fn video_lag_ms(&self) -> (f64, f64) {
        (
            self.video_lag.pan_lag_s().unwrap_or(0.0) * 1e3,
            self.video_lag.tilt_lag_s().unwrap_or(0.0) * 1e3,
        )
    }

    /// Record an actual gimbal command sent by an external paced output thread
    /// (internal sign convention, degrees) so `GimbalEstimator` stays exact.
    /// Wire packets carry zero velocity (no ESP32 extrapolation), while
    /// `optical_vel_dps` feeds `PhoneImuCal` for online gyro-to-command system ID.
    pub fn record_actual_command(
        &mut self,
        t_ns: i64,
        pan_deg: f64,
        tilt_deg: f64,
        optical_pan_vel_dps: f64,
        optical_tilt_vel_dps: f64,
    ) {
        self.last_cmd_vel_dps = (optical_pan_vel_dps, optical_tilt_vel_dps);
        self.gimbal.record_command_with_optical_vel(
            t_ns,
            pan_deg.to_radians(),
            tilt_deg.to_radians(),
            0.0,
            0.0,
            optical_pan_vel_dps.to_radians(),
            optical_tilt_vel_dps.to_radians(),
        );
    }

    /// Image shift (px) caused by gimbal rotation from `t0` to `t1`, accounting for
    /// learned 4-DOF mount roll, bracket skew, lens/horn scale, and servo polarity.
    fn ego_shift(&self, t0: i64, t1: i64) -> (f32, f32) {
        let a = self.gimbal.angle_at(t0);
        let b = self.gimbal.angle_at(t1);
        let (np, nt) = self.mount_cal.gimbal_to_nominal_ray(b.0 - a.0, b.1 - a.1);
        // Solve J [dx dy] = -[np nt] with J = inv (small-angle).
        let [ja, jb, jc, jd] = self.cam.inv;
        let det = ja * jd - jb * jc;
        if det.abs() < 1e-18 {
            return (0.0, 0.0);
        }
        let dx = (-jd * np + jb * nt) / det;
        let dy = (jc * np - ja * nt) / det;
        (dx as f32, dy as f32)
    }

    /// Desired position in the base frame and the horizon used for lead.
    #[allow(clippy::too_many_arguments)]
    fn projected_input(
        &mut self,
        ac: &AutoCtlConfig,
        age_s: f64,
        dt_s: f64,
        t_exp_ns: i64,
        cam_err_deg: (f64, f64),
        target: crate::imm::Estimate,
        lead_scale: f64,
    ) -> (AutoInput, f64) {
        let o = self.cfg.output;
        let tau = self.cfg.servo.tau_s;
        let (pan_vis_ok, tilt_vis_ok) = self.imu_cal.axis_vis_verified();
        let base_gyro_ok = self.gimbal.gyro_fresh(t_exp_ns) && self.imu_fusion_allowed();
        let gyro_ok = base_gyro_ok && pan_vis_ok;
        let tilt_gyro_ok = base_gyro_ok && tilt_vis_ok;
        // When live 100 Hz phone gyro is fused into GimbalEstimator, plant mismatch drops
        // from ~65 ms to <5 ms — enabling adaptive Smith-Predictor lead matched to the
        // measured servo lag plus AutoController ramp-drag pre-compensation with high phase margin.
        // Without live gyro, high-confidence visual-gyro (`bg_flow` complementary fusion) keeps
        // Smith mismatch <0.5 deg, allowing full plant-matched lead (`1.05 * vlag`); when neither
        // gyro nor visual-gyro is available, stay conservative (`0.72 * vlag`).
        let vlag_pan = self.video_lag.pan_lag_s();
        let vis_gyro_ok = self.gimbal.visual_gyro_fresh(t_exp_ns);
        let fast_fps = dt_s > 0.0 && dt_s <= 0.025;
        let eff_lead = if gyro_ok {
            self.imu_cal.recommended_lead_s().unwrap_or(o.actuation_lead_s)
        } else if let Some(vlag) = vlag_pan {
            if fast_fps && vis_gyro_ok {
                // `VideoPlantLagId` peaks near `Td + 0.65*tau`: adding 12 ms matches real
                // 60 ms MG996R sweeps (HIL 12A: vlag=54ms -> 66ms) while capping at 72 ms
                // prevents over-leading >145 ms on 69 ms plants (Take 20 fix).
                (vlag + 0.012).clamp(0.020, 0.072)
            } else if fast_fps {
                (0.75 * vlag).clamp(0.015, 0.068)
            } else {
                (0.65 * vlag).clamp(0.015, 0.068)
            }
        } else {
            o.actuation_lead_s
        };
        let eff_lead_max = if gyro_ok {
            o.lead_max_s.max(0.240)
        } else if fast_fps {
            // Keep open-loop 60 fps predictive horizon cleanly bounded <= 145 ms even during
            // 150-200 ms Wi-Fi H.264 stalls so stale-frame extrapolation cannot ignite oscillations.
            o.lead_max_s.min(0.145)
        } else {
            o.lead_max_s
        };
        let ramp_comp_s = if dt_s > 0.0 && (gyro_ok || (vlag_pan.is_some() && fast_fps)) {
            let max_frac = (1.0 - (-50.0 * dt_s).exp()).max(0.35);
            let ramp_gain = if gyro_ok || vis_gyro_ok { 0.65 } else { 0.45 };
            ((1.0 - max_frac) / max_frac * dt_s * ramp_gain).min(0.018)
        } else {
            0.0
        };
        let mut horizon = (age_s + eff_lead + ramp_comp_s).min(eff_lead_max);
        let raw_vp_dps = target.pan_vel.to_degrees();
        let raw_vt_dps = target.tilt_vel.to_degrees();
        // Speed-adaptive velocity smoothing: keep full smoothing (`o.velocity_smoother.alpha`)
        // at rest / slow crawl so pose/backlash noise never buzzes, and raise alpha smoothly
        // toward 0.85 during brisk motion to cut turnaround velocity phase lag.
        let mut vs_cfg = o.velocity_smoother;
        if vs_cfg.enabled {
            let spd_blend = ((raw_vp_dps.hypot(raw_vt_dps) - 18.0) / 35.0).clamp(0.0, 1.0);
            vs_cfg.alpha = vs_cfg.alpha + (0.85 - vs_cfg.alpha).max(0.0) * spd_blend;
        }
        let (vp_dps, vt_dps) = self.lead_vel_smoother.smooth(raw_vp_dps, raw_vt_dps, dt_s, &vs_cfg);
        // Singer-CA angular acceleration (deg/s^2): full pre-peak braking curvature (`v * a < 0`)
        // on both gyro and visual-gyro, while damping accelerating forward spikes (`v * a > 0`)
        // when running open-loop without real-time gyro so MG996R gear backlash reversals never
        // launch `+5 deg` false prediction jumps (Take 18 fix).
        let (ap_dpss, at_dpss) =
            (target.singer_pan_acc.to_degrees(), target.singer_tilt_acc.to_degrees());
        let ca_sensor_ok = gyro_ok || vis_gyro_ok;
        // Keep Singer pre-peak braking (`v * a < 0`) armed even across brief >150 ms
        // fast-slew motion-blur `bg_flow` dropouts once `VideoPlantLagId` has locked the
        // physical plant, so sudden target stops still brake BEFORE overshooting (Take 20 fix).
        let brake_sensor_ok = ca_sensor_ok || vlag_pan.is_some();
        let ca_weight = if ca_sensor_ok && target.maneuver_prob >= 0.08 {
            ((target.agility - 0.18) / 0.28).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let singer_alpha = 1.0 / self.cfg.imm.singer_tau_s.max(0.03);
        let dh = horizon.min(0.150);
        let singer_c2 = {
            let ad = singer_alpha * dh;
            if ad > 1e-4 {
                (ad - 1.0 + (-ad).exp()) / (singer_alpha * singer_alpha)
            } else {
                0.5 * dh * dh
            }
        };
        // Limit lead to one identified plant span (floored at 105 ms once live gyro or
        // visual-gyro Smith fusion is active so fast 55 ms servos keep constant horizon
        // across mid-sweep and peaks without clamping mid-sweep then jumping at turnarounds).
        let speed = vp_dps.hypot(vt_dps);
        let span = if gyro_ok || vis_gyro_ok {
            self.gimbal.effective_span_s().max(0.105).max(tau)
        } else if vlag_pan.is_some() {
            self.gimbal.effective_span_s().max(0.075).max(tau)
        } else {
            tau
        };
        let max_offset = if gyro_ok {
            ac.slew_limit_dps * span
        } else {
            (ac.slew_limit_dps * span).min(22.0)
        };
        if speed * horizon > max_offset {
            horizon = max_offset / speed;
        }
        // Scale back corrections only when observation age exceeds ~2*tau (or 95 ms),
        // keeping full responsiveness at normal wireless capture ages while damping lag spikes.
        // Without real-time gyro, also decay predictive lead quadratically across Wi-Fi stalls
        // (`age_s > 95 ms`) so a 150-200 ms stale frame never launches a blind +-15 deg lunge.
        let tau_ref = (2.0 * tau).max(0.095);
        let gain = if age_s > tau_ref { (tau_ref / age_s).max(0.45) } else { 1.0 };
        let age_lead_scale = if !gyro_ok && age_s > 0.095 {
            (0.095 / age_s).powi(2).clamp(0.15, 1.0)
        } else {
            1.0
        };
        let eff_lead_scale = lead_scale * age_lead_scale;
        let (bp, bt) = self.active_boresight_deg();
        let (cmd_vp, cmd_vt) = self.last_cmd_vel_dps;
        // Open-loop vision-anchored anti-hunting gate: without real-time gyro, servo gear
        // backlash + model lag can make `gest + err` ring even while the live image shows
        // the subject dead-center (`|cam_err| <= deadband`). When not cruising smoothly on a
        // moving target (`|cmd_vel| < 18 dps`), smoothly hold command steady inside deadband
        // so the laser stays statue-still instead of buzzing at 3-4 Hz.
        let hold_scale = |err_deg: f64, axis_cmd_vel: f64, axis_gyro_ok: bool| -> f64 {
            if axis_gyro_ok || ac.deadband_deg <= 0.0 || axis_cmd_vel.abs() >= 18.0 {
                return 1.0;
            }
            let lo = 0.55 * ac.deadband_deg;
            let hi = 1.60 * ac.deadband_deg;
            let t = ((err_deg.abs() - lo) / (hi - lo)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let approach =
            |prev: f64, pos: f64, boresight_deg: f64, v_dps: f64, a_dpss: f64, err_deg: f64, cmd_v: f64, axis_gyro_ok: bool| {
                let hs = hold_scale(err_deg, cmd_v, axis_gyro_ok);
                // Predictive-lead saturation anti-windup: when the camera is already lagging
                // far behind the subject in the same direction (`|err| > 11 deg`), an analog
                // servo is already at 100% slew chasing `pos` alone; extra forward lead cannot
                // speed up a rate-limited servo and only winds up `rpan` past the stopping
                // point into massive post-sprint overshoot (Take 20 f=563..592 fix).
                let sat_scale = if !axis_gyro_ok && err_deg * v_dps > 0.0 && err_deg.abs() > 11.0 {
                    (1.0 - (err_deg.abs() - 11.0) / 11.0).clamp(0.15, 1.0)
                } else {
                    1.0
                };
                let mut lead = v_dps * horizon * hs * eff_lead_scale * sat_scale;
                // Singer exponentially-correlated curvature prediction (`c2 * a`):
                // - Standstill (`|v| < 20 dps` & low maneuver prob): identically 0.0!
                // - High-speed pre-peak braking (`|v| >= 25 dps && v * a < -2000`): immediate
                //   full braking weight so fast peaks brake BEFORE overshooting.
                // - Forward acceleration kicks (`v * a > 0`): damped when open-loop or saturated.
                let a_dead = 50.0;
                let prepeak_brake = brake_sensor_ok && v_dps.abs() >= 25.0 && v_dps * a_dpss < -2000.0;
                let active_maneuver = prepeak_brake
                    || (ca_weight > 0.0
                        && (v_dps.abs() >= 20.0
                            || (target.maneuver_prob >= 0.55 && a_dpss.abs() >= 180.0)));
                if active_maneuver && a_dpss.abs() > a_dead {
                    let a_eff = a_dpss.signum() * (a_dpss.abs() - a_dead);
                    let eff_w = if prepeak_brake { 1.0 } else { ca_weight };
                    let is_braking = v_dps * a_dpss < 0.0;
                    let c2_gain = if is_braking {
                        1.80
                    } else if axis_gyro_ok {
                        0.85
                    } else {
                        0.75
                    };
                    let acc_cap = if is_braking || axis_gyro_ok { 10.0 } else { 8.0 };
                    let acc_sat = if is_braking { 1.0 } else { sat_scale };
                    let acc_lead = (a_eff * singer_c2 * c2_gain * eff_w).clamp(-acc_cap, acc_cap)
                        * hs
                        * eff_lead_scale
                        * acc_sat;
                    lead += acc_lead;
                }
                // Suppress velocity noise during a stationary hold.
                if lead.abs() < ac.deadband_deg {
                    lead *= lead.abs() / ac.deadband_deg;
                }
                // Keep a gentle 0.25 floor on position convergence so stationary targets
                // settle all the way to 0.0 deg while damping open-loop backlash hunting 4x.
                let pos_gain = gain * (0.25 + 0.75 * hs);
                prev + pos_gain * (pos.to_degrees() + boresight_deg + lead - prev)
            };
        let input = AutoInput::Projected {
            pan_deg: approach(self.last_cmd.0, target.pan, bp, vp_dps, ap_dpss, cam_err_deg.0, cmd_vp, gyro_ok),
            tilt_deg: approach(
                self.last_cmd.1,
                target.tilt,
                bt,
                vt_dps,
                at_dpss,
                cam_err_deg.1,
                cmd_vt,
                tilt_gyro_ok,
            ),
        };
        (input, horizon)
    }

    /// Reject low-confidence headless/shoulderless pose ghosts (e.g. a dark
    /// barrel/hopper mount) while keeping box-only detections (`num_keypoints == 0`),
    /// confident detections, and any real subject with visible head/upper-body points.
    fn pose_detection_plausible(&self, d: &Detection) -> bool {
        if d.num_keypoints == 0 || d.score >= self.cfg.assoc.lock_acquire_confidence {
            return true;
        }
        let min_vis = self.cfg.schema.min_keypoint_visibility;
        let visible = |k: usize| {
            k < d.num_keypoints
                && d.keypoints[k][2] > min_vis
                && d.keypoints[k][2].is_finite()
                && d.keypoints[k][0].is_finite()
                && d.keypoints[k][1].is_finite()
        };
        if self.cfg.schema.head[..self.cfg.schema.head_len].iter().any(|&(k, _)| visible(k)) {
            return true;
        }
        if self.cfg.schema.body[..self.cfg.schema.body_len].iter().any(|&(k, _)| visible(k)) {
            return true;
        }
        self.cfg.schema.kind == TargetKind::Human && (visible(5) || visible(6))
    }

    /// One frame of detections. `now_ns` is when the packet will be written.
    pub fn step(&mut self, dets: &[Detection], timing: FrameTiming, now_ns: i64) -> StepOutput {
        let t_exp = timing.exposure_mid_ns;
        self.gimbal.advance_to(now_ns);
        let ego = match self.last_exposure_ns {
            Some(t0) if t0 < t_exp => self.ego_shift(t0, t_exp),
            _ => (0.0, 0.0),
        };
        self.last_exposure_ns = Some(t_exp);

        // Where the predictor expects the subject in this frame (px).
        let t_pred_box = self.last_meas_ns.map_or(t_exp, |pm| t_exp.max(pm));
        let expected = self.imm.predict_at(t_pred_box).map(|e| {
            let (gp, gt) = self.gimbal.angle_at(t_pred_box);
            let (np, nt) = self.mount_cal.gimbal_to_nominal_ray(e.pan - gp, e.tilt - gt);
            let (u, v) = self.cam.angle_to_pixel(np, nt);
            (u as f32 + self.aim_to_box.0, v as f32 + self.aim_to_box.1)
        });
        self.filtered_dets.clear();
        for d in dets {
            if self.pose_detection_plausible(d) {
                self.filtered_dets.push(*d);
            }
        }
        let (event, idx) = self.assoc.step_expected(self.filtered_dets.as_slice(), ego, expected);
        let mut imm_outcome = None;
        let mut aim_px = None;
        let mut measured = false;
        let mut meas_t_ns = t_exp;
        let mut confidence = 0.0f32;
        let mut aim_quality = 0.0f32;
        let mut cam_err = None;
        let mut reliable_pose = false;
        let mut head_pose = false;
        let mut horizon = 0.0;
        let mut agility = 0.0;
        let o = self.cfg.output;
        let age_s = (now_ns - t_exp) as f64 * 1e-9;
        let step_dt_s = match self.last_step_ns {
            Some(prev) if now_ns > prev => ((now_ns - prev) as f64 * 1e-9).min(0.1),
            _ => 1.0 / 30.0,
        };
        self.last_step_ns = Some(now_ns);

        if matches!(event, AssocEvent::Dropped | AssocEvent::Idle) && !self.assoc.is_locked() {
            self.stabilizer.reset();
            self.was_projected = false;
            self.head_omega_rad = None;
            self.lead_vel_smoother.reset();
            self.cmd_vel_smoother.reset();
            self.backlash.reset();
        }
        if let Some(i) = idx {
            let d = self.filtered_dets.as_slice()[i];
            // Commit the confidence history only if the motion filter accepts this pose.
            let mut stabilizer = self.stabilizer.clone();
            let a = aim_point_tracked(&d, &self.cfg.schema, Some(&mut stabilizer), &self.cfg.postprocess);
            let (pp, pt) = self.pixel_to_gimbal_angle(a.x as f64, a.y as f64);
            // Rolling-shutter per-row exposure compensation: row `a.y` was exposed at
            // `t_exp + (a.y / H - 0.5) * rolling_shutter_readout_s`.
            let rs_dt_ns = if self.cfg.rolling_shutter_readout_s > 0.0 && self.cam.height > 0.0 {
                let frac = (f64::from(a.y) / self.cam.height).clamp(0.0, 1.0) - 0.5;
                (frac * self.cfg.rolling_shutter_readout_s * 1e9).round() as i64
            } else {
                0
            };
            let mut t_meas = t_exp + rs_dt_ns;
            if let Some(prev_m) = self.last_meas_ns {
                if t_meas <= prev_m {
                    t_meas = prev_m + 1_000;
                }
            }
            let (gp, gt) = self.gimbal.angle_at(t_meas);
            let (rp, rt) = self.gimbal.rate_at(t_meas);
            let ts = if self.gimbal.gyro_fresh(t_meas) {
                self.cfg.gimbal_timing_sigma_gyro_s
            } else if self.gimbal.visual_gyro_fresh(t_meas) {
                self.cfg.gimbal_timing_sigma_s.min(0.0035)
            } else if self.video_lag.pan_lag_s().is_some() {
                // Once VideoPlantLagId has identified the physical servo lag and GimbalEstimator
                // matches its slew ceiling, timing uncertainty across brief bg_flow blur dropouts
                // stays ~10 ms (not 38 ms!), preventing the IMM from going deaf and coasting past
                // sudden target stops (Take 20 f=567..585 fix).
                self.cfg.gimbal_timing_sigma_s.min(0.010)
            } else {
                self.cfg.gimbal_timing_sigma_s
            };
            let extra = ts * rp.hypot(rt);
            let outcome = self.imm.update_with_extra_sigma(t_meas, gp + pp, gt + pt, extra);
            imm_outcome = Some(outcome);
            if outcome != UpdateOutcome::Gated {
                if matches!(outcome, UpdateOutcome::Initialized | UpdateOutcome::Reseeded) {
                    self.steady = SteadyFollow::default();
                }
                let bt = self.active_boresight_deg().1;
                let tilt = gt.to_degrees() - bt + STEADY_TILT_SHARE * (pt.to_degrees() + bt);
                self.steady.update(t_meas, (gp + pp).to_degrees(), tilt);
                self.stabilizer = stabilizer;
                self.update_head_omega(&d);
                self.last_meas_ns = Some(t_meas);
                meas_t_ns = t_meas;
                let (bp, bt) = self.active_boresight_deg();
                measured = true;
                self.last_seen_ns = Some(t_exp);
                self.search_origin = None;
                cam_err = Some((pp.to_degrees() + bp, pt.to_degrees() + bt));
                head_pose = matches!(a.source, AimSource::Head { .. });
                reliable_pose = match self.cfg.schema.kind {
                    TargetKind::Object => d.score >= self.cfg.assoc.lock_keep_confidence,
                    _ => {
                        matches!(a.source, AimSource::Head { high_quality: true })
                            && d.score >= self.cfg.assoc.lock_keep_confidence
                    }
                };
                aim_px = Some((a.x, a.y));
                let (bx, by) = d.center();
                self.aim_to_box = (bx - a.x, by - a.y);
                confidence = d.score;
                aim_quality = match a.source {
                    AimSource::Head { high_quality: true } => 1.0,
                    AimSource::Head { high_quality: false } => 0.7,
                    AimSource::Body => 0.6,
                    AimSource::BoxFallback => 0.4,
                } * d.score;
                self.last_confidence = d.score;
            }
        } else if self.imm.is_initialized() && self.last_meas_ns.is_none_or(|pm| t_exp > pm) {
            self.imm.coast_to(t_exp);
        }

        let unseen_s = self.last_seen_ns.map_or(f64::INFINITY, |t| (t_exp - t) as f64 * 1e-9);
        let locked = self.assoc.is_locked();
        let (pmin, pmax, tmin, tmax) = self.mount_cal.limits_deg();
        let coast_lead = if o.steady_follow { self.steady.coast_lead(now_ns) } else { None };
        let mut steady_goal = false;
        let (phase, source, pan, tilt, vp, vt) = if let Some(mut ac) = self.cfg.auto_ctl {
            ac.pan_min_deg = Some(pmin);
            ac.pan_max_deg = Some(pmax);
            ac.tilt_min_deg = Some(tmin);
            ac.tilt_max_deg = Some(tmax);
            let age_ok = (0.0..o.max_project_age_s).contains(&age_s);
            let edge_body_keep =
                !head_pose && confidence >= self.cfg.assoc.lock_keep_confidence;
            let pose_ok = reliable_pose
                || (o.project_hysteresis && self.was_projected && locked && (head_pose || edge_body_keep));
            let project = pose_ok && o.actuation_lead_s > 0.0 && age_ok;
            let input = match cam_err {
                Some(ce) if project => {
                    self.was_projected = true;
                    let target = self.imm.estimate().expect("accepted observation initializes the IMM");
                    agility = target.agility;
                    let age_meas_s = ((now_ns - meas_t_ns) as f64 * 1e-9).max(0.0);
                    let lead_scale = if reliable_pose || head_pose { 1.0 } else { 0.25 };
                    let (reference, lead_s) = if o.steady_follow {
                        let servo = self.cfg.servo.dead_time_s + self.cfg.servo.tau_s;
                        let h = (age_meas_s + servo + STEADY_PIPE_S).min(STEADY_HORIZON_MAX_S);
                        let lead = self.steady.lead(now_ns, h, lead_scale);
                        let (bp, bt) = self.active_boresight_deg();
                        let pan_deg = self.steady.pan.command(lead[0], bp, self.last_cmd.0);
                        let tilt_deg = self.steady.tilt.command(lead[1], bt, self.last_cmd.1);
                        (AutoInput::Projected { pan_deg, tilt_deg }, h)
                    } else {
                        self.projected_input(
                            &ac,
                            age_meas_s,
                            step_dt_s,
                            meas_t_ns,
                            ce,
                            target,
                            lead_scale,
                        )
                    };
                    horizon = lead_s;
                    reference
                }
                Some((pan_deg, tilt_deg)) => {
                    self.was_projected = false;
                    AutoInput::Measured { pan_deg, tilt_deg }
                }
                None if locked && coast_lead.is_some() => {
                    let lead = coast_lead.unwrap_or_default();
                    let (bp, bt) = self.active_boresight_deg();
                    AutoInput::Projected {
                        pan_deg: self.steady.pan.command(lead[0], bp, self.last_cmd.0),
                        tilt_deg: self.steady.tilt.command(lead[1], bt, self.last_cmd.1),
                    }
                }
                None if locked && unseen_s <= self.cfg.hold_time_s => AutoInput::Hold,
                None => {
                    self.was_projected = false;
                    AutoInput::Lost
                }
            };
            let mut out = self.auto_step(&ac, input, t_exp);
            if let (true, AutoInput::Projected { pan_deg, tilt_deg }) = (o.steady_follow, input) {
                // The steady goal is final: the smoothing stages after it only add delay.
                steady_goal = true;
                (out.2, out.3) = (pan_deg, tilt_deg);
                if !measured {
                    (out.0, out.1) = (Phase::Coasting, StateSource::Prediction);
                }
            }
            out
        } else if self.imm.is_initialized()
            && (measured
                || (locked && unseen_s <= self.cfg.hold_time_s)
                || unseen_s <= self.cfg.search.start_after_s)
        {
            let t_ref = if measured { meas_t_ns } else { t_exp };
            let age_ref_s = ((now_ns - t_ref) as f64 * 1e-9).max(0.0);
            horizon = (age_ref_s + o.actuation_lead_s).clamp(0.0, o.lead_max_s);
            let t_target = t_ref + (horizon * 1e9) as i64;
            let e = self.imm.predict_at(t_target).unwrap_or_default();
            agility = e.agility;
            let phase = if measured { Phase::Tracking } else { Phase::Coasting };
            let src = if measured { StateSource::Measurement } else { StateSource::Prediction };
            let (bp, bt) = self.active_boresight_deg();
            (
                phase,
                src,
                e.pan.to_degrees() + bp,
                e.tilt.to_degrees() + bt,
                e.pan_vel.to_degrees(),
                e.tilt_vel.to_degrees(),
            )
        } else if self.cfg.search.enabled && self.imm.is_initialized() && unseen_s.is_finite() {
            self.search(t_exp, unseen_s)
        } else {
            let (p, t) = self.last_cmd;
            if self.cfg.search.return_home && unseen_s.is_finite() {
                (Phase::Home, StateSource::Center, 0.0, 0.0, 0.0, 0.0)
            } else {
                (Phase::Idle, StateSource::Lost, p, t, 0.0, 0.0)
            }
        };
        if phase == Phase::Home {
            self.imm.reset();
            self.last_meas_ns = None;
            self.last_seen_ns = None;
            self.search_origin = None;
            self.was_projected = false;
            self.head_omega_rad = None;
            self.lead_vel_smoother.reset();
            self.cmd_vel_smoother.reset();
            self.backlash.reset();
            self.micro_relock.reset();
        }

        let relock_gain =
            self.micro_relock.step(measured && phase == Phase::Tracking, now_ns, &o.micro_relock);
        let prev_cmd = self.last_cmd;
        let (mut pan, mut tilt) = if relock_gain < 1.0 && phase == Phase::Tracking && !steady_goal {
            (prev_cmd.0 + (pan - prev_cmd.0) * relock_gain, prev_cmd.1 + (tilt - prev_cmd.1) * relock_gain)
        } else {
            (pan, tilt)
        };
        if let Some(f) = &mut self.euro {
            if !steady_goal && (phase == Phase::Tracking || phase == Phase::Coasting) {
                (pan, tilt) = f.filter(pan, tilt, now_ns);
            } else {
                f.reset();
            }
        }
        if phase == Phase::Tracking {
            (pan, tilt) = self.backlash.compensate(pan, tilt, step_dt_s, &o.backlash);
        } else if phase == Phase::Idle {
            self.backlash.reset();
        }
        let (pmin, pmax, tmin, tmax) = self.mount_cal.limits_deg();
        pan = pan.clamp(pmin, pmax);
        tilt = tilt.clamp(tmin, tmax);
        let (raw_vp, raw_vt) = if self.cfg.auto_ctl.is_some()
            && (o.one_euro.is_some() || o.backlash.enabled || relock_gain < 1.0)
        {
            if step_dt_s > 0.0 && phase == Phase::Tracking {
                ((pan - prev_cmd.0) / step_dt_s, (tilt - prev_cmd.1) / step_dt_s)
            } else {
                (0.0, 0.0)
            }
        } else {
            (vp, vt)
        };
        let (vp, vt) = if phase == Phase::Tracking {
            self.cmd_vel_smoother.smooth(raw_vp, raw_vt, step_dt_s, &o.velocity_smoother)
        } else {
            self.cmd_vel_smoother.reset();
            if phase == Phase::Coasting {
                (0.0, 0.0)
            } else {
                (raw_vp, raw_vt)
            }
        };
        self.last_cmd = (pan, tilt);
        if !o.external_command_feed {
            self.gimbal.record_command(
                now_ns,
                pan.to_radians(),
                tilt.to_radians(),
                vp.to_radians(),
                vt.to_radians(),
            );
        }

        let ps = if o.invert_pan { -1.0 } else { 1.0 };
        let ts = if o.invert_tilt { -1.0 } else { 1.0 };
        let target_acquired = matches!(phase, Phase::Tracking | Phase::Coasting) && locked;
        if !measured && target_acquired {
            confidence = self.last_confidence;
        }
        let mut state = build_state_flags(
            source,
            target_acquired,
            confidence as f64,
            vp.hypot(vt),
            measured
                && (matches!(imm_outcome, Some(UpdateOutcome::Recovered)) || event == AssocEvent::Recovered),
        );
        let laser_on = match o.laser {
            LaserMode::Off => false,
            LaserMode::OnLock => target_acquired,
            LaserMode::Always => true,
        };
        if laser_on {
            state |= FLAG_LASER_ON;
        }
        self.seq = self.seq.wrapping_add(1);
        let packet = TrackingPacketV2 {
            sequence: self.seq,
            timestamp_ms: (now_ns.div_euclid(1_000_000) & 0xFFFF_FFFF) as u32,
            pan: clamp_i16(pan * ps * 100.0),
            tilt: clamp_i16(tilt * ts * 100.0),
            pan_vel: clamp_i16(vp * ps * 100.0),
            tilt_vel: clamp_i16(vt * ts * 100.0),
            confidence: clamp_u8(confidence as f64 * 255.0),
            state,
            quality: (aim_quality.clamp(0.0, 1.0) * QUALITY_VALUE_MASK as f32).round() as u8
                & QUALITY_VALUE_MASK,
            // exposure-to-send age, the figure the firmware can use for its own lead
            latency: clamp_u8((now_ns - t_exp).max(0) as f64 * 1e-6),
        };
        StepOutput {
            packet,
            phase,
            event,
            imm: imm_outcome,
            pan_deg: pan,
            tilt_deg: tilt,
            pan_vel_dps: vp,
            tilt_vel_dps: vt,
            horizon_s: horizon,
            aim_px,
            agility,
        }
    }

    /// Return the limited command in the internal sign convention.
    fn auto_step(
        &mut self,
        ac: &AutoCtlConfig,
        input: AutoInput,
        t_ns: i64,
    ) -> (Phase, StateSource, f64, f64, f64, f64) {
        let ((cp, ct), ap) = self.auto.step(ac, &self.cfg.search, input, t_ns, 1.0 / 30.0);
        let (pan, tilt) = (cp * ac.pan_sign, ct * ac.tilt_sign);
        let dt = match self.last_auto_ns {
            Some(p) if t_ns > p => ((t_ns - p) as f64 * 1e-9).min(0.1),
            _ => 0.0,
        };
        self.last_auto_ns = Some(t_ns);
        let (vp, vt) =
            if dt > 0.0 { ((pan - self.last_cmd.0) / dt, (tilt - self.last_cmd.1) / dt) } else { (0.0, 0.0) };
        let (phase, src) = match ap {
            AutoPhase::Tracking => (Phase::Tracking, StateSource::Measurement),
            AutoPhase::Holding => (Phase::Coasting, StateSource::Prediction),
            AutoPhase::Searching => (Phase::Searching, StateSource::Prediction),
            AutoPhase::Home => (Phase::Home, StateSource::Center),
            AutoPhase::Idle => (Phase::Idle, StateSource::Lost),
        };
        (phase, src, pan, tilt, vp, vt)
    }

    /// Expanding elliptical sweep around the last estimate.
    fn search(&mut self, t_ns: i64, unseen_s: f64) -> (Phase, StateSource, f64, f64, f64, f64) {
        let s = self.cfg.search;
        if unseen_s > s.timeout_s {
            return (Phase::Home, StateSource::Center, 0.0, 0.0, 0.0, 0.0);
        }
        let (bp, bt) = self.active_boresight_deg();
        let (t0, cp, ct) = *self.search_origin.get_or_insert_with(|| {
            let e = self.imm.estimate().unwrap_or_default();
            let h = s.prediction_horizon_s.min(0.5);
            (t_ns, (e.pan + e.pan_vel * h).to_degrees() + bp, (e.tilt + e.tilt_vel * h).to_degrees() + bt)
        });
        let dt = (t_ns - t0) as f64 * 1e-9;
        let r = (s.initial_radius_deg + s.expansion_rate_dps * dt).min(s.max_radius_deg);
        // keep tangential speed near scan_speed: phase = integral of v/r
        let phase = if s.expansion_rate_dps > 0.0 {
            (s.scan_speed_dps / s.expansion_rate_dps) * (r / s.initial_radius_deg).ln()
                + if r >= s.max_radius_deg {
                    let t_full = (s.max_radius_deg - s.initial_radius_deg) / s.expansion_rate_dps;
                    s.scan_speed_dps * (dt - t_full) / s.max_radius_deg
                } else {
                    0.0
                }
        } else {
            s.scan_speed_dps * dt / r
        };
        let (sn, cs) = phase.sin_cos();
        (
            Phase::Searching,
            StateSource::Prediction,
            cp + r * cs,
            ct + s.tilt_amplitude_ratio * r * sn,
            0.0,
            0.0,
        )
    }

    /// Manual-mode packet (keyboard control): firmware bypasses EMA/dead zone.
    pub fn manual_packet(
        &mut self,
        now_ns: i64,
        pan_deg: f64,
        tilt_deg: f64,
        pan_vel_dps: f64,
        tilt_vel_dps: f64,
    ) -> TrackingPacketV2 {
        let o = self.cfg.output;
        let pan = pan_deg.clamp(-o.pan_limit_deg, o.pan_limit_deg);
        let tilt = tilt_deg.clamp(-o.tilt_limit_deg, o.tilt_limit_deg);
        self.last_cmd = (pan, tilt);
        self.gimbal.advance_to(now_ns);
        self.gimbal.record_command(
            now_ns,
            pan.to_radians(),
            tilt.to_radians(),
            pan_vel_dps.to_radians(),
            tilt_vel_dps.to_radians(),
        );
        let ps = if o.invert_pan { -1.0 } else { 1.0 };
        let ts = if o.invert_tilt { -1.0 } else { 1.0 };
        self.seq = self.seq.wrapping_add(1);
        let mut state =
            build_state_flags(StateSource::Measurement, false, 0.0, pan_vel_dps.hypot(tilt_vel_dps), false);
        if o.laser == LaserMode::Always {
            state |= FLAG_LASER_ON;
        }
        TrackingPacketV2 {
            sequence: self.seq,
            timestamp_ms: (now_ns.div_euclid(1_000_000) & 0xFFFF_FFFF) as u32,
            pan: clamp_i16(pan * ps * 100.0),
            tilt: clamp_i16(tilt * ts * 100.0),
            pan_vel: clamp_i16(pan_vel_dps * ps * 100.0),
            tilt_vel: clamp_i16(tilt_vel_dps * ts * 100.0),
            confidence: 0,
            state,
            quality: QUALITY_FLAG_MANUAL,
            latency: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::aim_point;
    use crate::protocol::STATE_PREDICTION;
    use crate::sim::person_at;

    fn frame(core: &mut TrackerCore, det: Detection, i: i64) -> StepOutput {
        let exposure_mid_ns = i * 16_666_667;
        let received_ns = exposure_mid_ns + 30_000_000;
        core.step(&[det], FrameTiming { exposure_mid_ns, received_ns }, received_ns)
    }

    #[test]
    fn steady_follow_leads_a_sweep_holds_at_rest_and_restarts_after_a_gap() {
        let mut f = SteadyFollow::default();
        let ms = 1_000_000i64;
        // A 60 deg/s sweep: the lead points ahead of the last measurement by v * lead.
        for i in 0..120 {
            f.update(i * 16 * ms, 0.96 * i as f64, 5.0);
        }
        let z = 0.96 * 119.0;
        assert!((f.pan.command(0.1, 0.0, 0.0) - (z + 6.0)).abs() < 0.2);
        // A missed target carries on from the last lead, then the coast ends.
        let lead = f.lead(0, 0.18, 1.0);
        assert!((f.coast_lead(0).unwrap()[0] - lead[0]).abs() < 1e-9 && lead[1] < lead[0]);
        assert!(f.coast_lead(200 * ms).unwrap()[0] > lead[0] + 0.04);
        assert_eq!(f.coast_lead(STEADY_COAST_NS + 1), None);
        // At rest a goal change inside the hold band moves nothing.
        assert_eq!(f.tilt.command(0.1, 0.0, 5.2), 5.2);
        assert!((f.tilt.command(0.1, 0.0, 6.0) - (5.0 + STEADY_HOLD_DEG)).abs() < 1e-9);
        // An older frame changes nothing, and a long gap restarts from the measurement.
        let before = f.pan.pos;
        f.update(0, -50.0, 0.0);
        assert_eq!(f.pan.pos, before);
        f.update(119 * 16 * ms + STEADY_GAP_NS, -20.0, 1.0);
        assert_eq!((f.pan.pos, f.pan.vel, f.pan.acc), (-20.0, 0.0, 0.0));
    }

    #[test]
    fn frame_clock_evens_bouncing_labels_and_keeps_dropped_frames() {
        let mut c = FrameClock::default();
        let true_ns = |i: i64| i * 1_000_000_000 / 60;
        let mut worst = 0;
        for i in (0..600).filter(|i| i % 7 != 3) {
            let even = c.even(true_ns(i) + if i % 2 == 0 { 4_000_000 } else { -4_000_000 });
            if i > 200 {
                worst = worst.max((even - true_ns(i)).abs());
            }
        }
        assert!(worst < 1_500_000, "{worst}");
        // A long pause starts again from the label.
        assert_eq!(c.even(true_ns(6000)), true_ns(6000));
    }

    #[test]
    fn steady_follow_ignores_a_misread_motion_scale() {
        for (steady, lo, hi) in [(true, STEADY_SCALE_MIN, STEADY_SCALE_MAX), (false, 0.5, 0.85)] {
            let mut cfg = TrackerConfig::default();
            cfg.output.steady_follow = steady;
            let mut core = TrackerCore::new(cfg, CameraModel::from_hfov(1280, 720, 70.));
            // The background seems to move only 0.7 deg per commanded deg of tilt.
            let step = 1.5f64.to_radians();
            for i in 0..60i64 {
                let bg = BackgroundMotion {
                    t_prev_ns: i * 16_000_000,
                    t_curr_ns: (i + 1) * 16_000_000,
                    rot_tilt_rad: 0.7 * step,
                    inliers: 12,
                    quality: 0.9,
                    ..Default::default()
                };
                core.mount_cal.observe(bg, 0.0, step, 0.0, 0.0);
            }
            let scale = core.mount_cal_status().scale_tilt;
            assert!((lo..=hi).contains(&scale), "steady {steady}: {scale}");
        }
    }

    #[test]
    fn steady_follow_keeps_the_configured_servo_model() {
        for steady in [true, false] {
            let mut cfg = TrackerConfig::default();
            cfg.output.steady_follow = steady;
            let span = cfg.servo.dead_time_s + cfg.servo.tau_s;
            let mut core = TrackerCore::new(cfg, CameraModel::from_hfov(1280, 720, 70.));
            core.set_servo_lag(Some((0.02, 0.16)), Some((0.02, 0.16)));
            let kept = (core.gimbal.effective_span_s() - span).abs() < 1e-9;
            assert_eq!(kept, steady);
        }
    }

    #[test]
    fn projection_requires_a_fresh_high_quality_pose_and_positive_lead() {
        let mut cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
        cfg.assoc.birth_min_hits = 1;
        let cam = CameraModel::from_hfov(1280, 720, 70.);
        let det = person_at(640., 361.);
        let check = |cfg: &TrackerConfig, d: Detection, age_ms: i64| {
            let timing = FrameTiming { exposure_mid_ns: 0, received_ns: age_ms * 1_000_000 };
            let out = TrackerCore::new(cfg.clone(), cam).step(&[d], timing, timing.received_ns);
            assert_eq!(out.phase, Phase::Tracking);
            out.horizon_s
        };
        assert!((check(&cfg, det, 30) - 0.078).abs() < 1e-8);
        assert_eq!(check(&cfg, det, 140), cfg.output.lead_max_s);
        assert_eq!(check(&cfg, det, 151), 0.);
        assert_eq!(check(&cfg, Detection::new(det.bbox, 0.9), 30), 0.);
        cfg.output.actuation_lead_s = 0.;
        assert_eq!(check(&cfg, det, 30), 0.);
    }

    #[test]
    fn motion_lead_is_bounded_on_fast_measurements() {
        let ac = AutoCtlConfig::default();
        let cfg = TrackerConfig { auto_ctl: Some(ac), ..Default::default() };
        let max_offset = cfg.servo.tau_s * ac.slew_limit_dps;
        let mut core = TrackerCore::new(cfg, CameraModel::from_hfov(1280, 720, 70.));
        let mut saw_limit = false;
        for i in 0..10 {
            let out = frame(&mut core, person_at(640. + 24. * i as f32, 361.), i);
            if out.phase == Phase::Tracking {
                let e = core.imm.estimate().unwrap();
                let distance = e.pan_vel.hypot(e.tilt_vel).to_degrees() * out.horizon_s;
                assert!(distance <= max_offset + 1e-8);
                saw_limit |= (distance - max_offset).abs() < 1e-8;
            }
        }
        assert!(saw_limit);
    }

    #[test]
    fn gated_pose_holds_command_and_preserves_the_last_accepted_offset() {
        let cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
        let mut core = TrackerCore::new(cfg, CameraModel::from_hfov(1280, 720, 70.));
        let good = person_at(640., 361.);
        for i in 0..30 {
            frame(&mut core, good, i);
        }
        let before = frame(&mut core, good, 30);
        let offset = core.aim_to_box;
        // The box still matches but all landmarks jump together for one frame.
        let mut bad = good;
        bad.score = 0.7;
        for p in &mut bad.keypoints[..5] {
            p[0] += 260.;
        }
        let held = frame(&mut core, bad, 31);
        assert_eq!(held.imm, Some(UpdateOutcome::Gated));
        assert_eq!(held.phase, Phase::Coasting);
        assert_eq!(held.packet.state & 3, STATE_PREDICTION);
        assert_eq!(held.packet.confidence, before.packet.confidence);
        assert_eq!(held.packet.quality, 0);
        assert_eq!(held.aim_px, None);
        assert_eq!(core.aim_to_box, offset);
        assert_eq!((held.pan_deg, held.tilt_deg), (before.pan_deg, before.tilt_deg));
        assert_eq!((held.pan_vel_dps, held.tilt_vel_dps), (0., 0.));
        assert_eq!(frame(&mut core, good, 32).phase, Phase::Tracking);
    }

    #[test]
    fn velocity_smoother_and_hysteresis_suppress_chatter_and_mode_flips() {
        let mut cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
        cfg.assoc.birth_min_hits = 1;
        cfg.assoc.confidence_threshold = 0.35;
        cfg.output.max_project_age_s = 0.25;
        cfg.output.project_hysteresis = true;
        cfg.output.velocity_smoother =
            VelocitySmootherConfig { enabled: true, alpha: 0.45, deadband_dps: 6.0, slew_dps_per_s: 1800.0 };
        let cam = CameraModel::from_hfov(1280, 720, 70.);
        let mut core = TrackerCore::new(cfg, cam);
        let base = person_at(640., 360.);
        // Establish lock in Projected mode.
        let mut out = frame(&mut core, base, 0);
        assert!(out.horizon_s > 0.0);
        // Age jumps to 170 ms (> 150 ms lead_max_s, < 250 ms max_project_age_s) with tiny 1 px jitter:
        // stays Projected (horizon clamped to 150 ms) and wire velocity stays inside deadband (0 dps).
        let mut jittered = base;
        for kp in &mut jittered.keypoints[..5] {
            kp[0] += 1.0;
        }
        jittered.score = 0.40; // briefly dips below lock_keep_confidence (0.45)
        let t_exp = 33_333_333i64;
        let t_now = t_exp + 170_000_000;
        out = core.step(&[jittered], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_now }, t_now);
        assert_eq!(out.phase, Phase::Tracking);
        assert!((out.horizon_s - 0.15).abs() < 1e-8, "should stay Projected, got horizon={}", out.horizon_s);
        assert_eq!((out.pan_vel_dps, out.tilt_vel_dps), (0.0, 0.0));
        assert_eq!(out.packet.state & crate::protocol::FLAG_FAST_MOTION, 0);
    }

    #[test]
    fn laser_mode_controls_flag_and_never_sets_relay() {
        use crate::protocol::{FLAG_LASER_ON, FLAG_RELAY_ON};
        let cam = CameraModel::from_hfov(1280, 720, 70.);
        let det = person_at(640., 360.);
        for (mode, idle_on, lock_on) in [
            (LaserMode::Off, false, false),
            (LaserMode::OnLock, false, true),
            (LaserMode::Always, true, true),
        ] {
            let mut cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
            cfg.assoc.birth_min_hits = 1;
            cfg.output.laser = mode;
            let mut core = TrackerCore::new(cfg, cam);
            let idle =
                core.step(&[], FrameTiming { exposure_mid_ns: 0, received_ns: 10_000_000 }, 10_000_000);
            assert_eq!((idle.packet.state & FLAG_LASER_ON) != 0, idle_on, "idle {mode:?}");
            assert_eq!(idle.packet.state & FLAG_RELAY_ON, 0);
            let locked = frame(&mut core, det, 1);
            assert_eq!(locked.phase, Phase::Tracking);
            assert_eq!((locked.packet.state & FLAG_LASER_ON) != 0, lock_on, "locked {mode:?}");
            assert_eq!(locked.packet.state & FLAG_RELAY_ON, 0);
        }
    }

    #[test]
    fn boresight_offset_converges_consistently_in_projected_and_measured_modes() {
        let cam = CameraModel::from_hfov(1280, 720, 68.2);
        let (target_pan, target_tilt) = (15.0, -4.0);
        let (bp, bt) = (-10.5, 2.5);
        for lead_s in [0.035, 0.0] {
            let mut cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
            cfg.assoc.birth_min_hits = 1;
            cfg.servo.dead_time_s = 0.0;
            cfg.servo.tau_s = 0.020;
            cfg.output.actuation_lead_s = lead_s;
            cfg.output.boresight_pan_deg = bp;
            cfg.output.boresight_tilt_deg = bt;
            let mut core = TrackerCore::new(cfg, cam);
            let (mut gp, mut gt): (f64, f64) = (0.0, 0.0);
            let mut last = None;
            for i in 0..180 {
                let rel_p = (target_pan - gp).to_radians();
                let rel_t = (target_tilt - gt).to_radians();
                let (u, v) = cam.angle_to_pixel(rel_p, rel_t);
                // Shift template nose so aim_point lands at (u, v).
                let base = person_at(0.0, 0.0);
                let a0 = aim_point(&base, &PoseSchema::human(), None, &PostprocessConfig::default());
                let mut d = person_at(u as f32 - a0.x, v as f32 - a0.y);
                d.score = 0.92;
                let out = frame(&mut core, d, i);
                // Instantaneous plant step with first-order lag.
                gp += 0.5 * (out.pan_deg - gp);
                gt += 0.5 * (out.tilt_deg - gt);
                last = Some(out);
            }
            let out = last.unwrap();
            let tol = if lead_s > 0.0 { 0.15 } else { 0.75 }; // Measured mode holds at deadband_deg (0.65)
                                                              // Gimbal angle settles to target + boresight so laser (= gimbal - boresight) hits target.
            assert!(
                (out.pan_deg - (target_pan + bp)).abs() < tol
                    && (out.tilt_deg - (target_tilt + bt)).abs() < tol,
                "lead={lead_s}: cmd=({:.3}, {:.3}) want=({:.3}, {:.3})",
                out.pan_deg,
                out.tilt_deg,
                target_pan + bp,
                target_tilt + bt
            );
            // World-frame laser aim = gimbal - boresight matches target.
            assert!(
                ((gp - bp) - target_pan).abs() < tol && ((gt - bt) - target_tilt).abs() < tol,
                "lead={lead_s}: laser=({:.3}, {:.3}) target=({:.3}, {:.3})",
                gp - bp,
                gt - bt,
                target_pan,
                target_tilt
            );
        }
    }

    #[test]
    fn headless_weak_pose_ghost_is_rejected_without_blocking_real_subjects() {
        let cam = CameraModel::from_hfov(1280, 720, 68.2);
        let mut cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
        cfg.assoc.birth_min_hits = 1;
        let mut core = TrackerCore::new(cfg, cam);
        // Establish lock on a real person.
        let real = person_at(900., 300.);
        assert_eq!(frame(&mut core, real, 0).phase, Phase::Tracking);
        // Simulate a overlapping barrel ghost (conf 0.57 < 0.65, zero head/shoulder keypoints, only ankles).
        let mut ghost = Detection::new([880., 20., 1275., 540.], 0.57);
        ghost.num_keypoints = 17;
        ghost.keypoints[15] = [1135., 320., 0.65];
        ghost.keypoints[16] = [1128., 290., 0.67];
        let out = frame(&mut core, ghost, 1);
        assert_eq!(out.phase, Phase::Coasting, "barrel ghost must not match locked subject");
        assert_eq!(out.aim_px, None);
    }

    #[test]
    fn dynamic_parallax_boresight_adapts_with_target_distance() {
        let cam = CameraModel::from_hfov(1280, 720, 68.25);
        let mut cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
        cfg.assoc.birth_min_hits = 1;
        cfg.output.boresight_pan_deg = -1.30;
        cfg.output.boresight_tilt_deg = 3.18;
        cfg.output.parallax_pan_deg_per_rad = -20.12;
        cfg.output.parallax_tilt_deg_per_rad = -3.19;
        cfg.output.parallax_ref_omega_rad = 0.15;

        let make_scaled = |scale: f32| {
            let mut d = person_at(640.0, 360.0);
            for k in 1..7 {
                d.keypoints[k][0] = 640.0 + (d.keypoints[k][0] - 640.0) * scale;
                d.keypoints[k][1] = 360.0 + (d.keypoints[k][1] - 360.0) * scale;
            }
            d
        };

        // Close subject (~0.65 m: ear span 220 px -> scale 220/32 = 6.875)
        let mut close_core = TrackerCore::new(cfg.clone(), cam);
        frame(&mut close_core, make_scaled(6.875), 0);
        let (bp_close, bt_close) = close_core.active_boresight_deg();
        assert!((bp_close - (-2.97)).abs() < 0.4, "close pan {bp_close}");
        assert!((bt_close - 2.92).abs() < 0.2, "close tilt {bt_close}");

        // Farther subject (~1.15 m: ear span 125 px -> scale 125/32 = 3.906)
        let mut far_core = TrackerCore::new(cfg, cam);
        frame(&mut far_core, make_scaled(3.906), 0);
        let (bp_far, bt_far) = far_core.active_boresight_deg();
        assert!((bp_far - (-0.94)).abs() < 0.4, "far pan {bp_far}");
        assert!((bt_far - 3.24).abs() < 0.2, "far tilt {bt_far}");
        assert!(bp_far > bp_close + 1.5, "farther target needs less left pan offset");
    }

    #[test]
    fn phone_imu_seeds_crooked_mount_roll_before_first_gimbal_move() {
        let cam = CameraModel::from_hfov(1280, 720, 68.2);
        let mut core = TrackerCore::new(TrackerConfig::default(), cam);
        let roll = 18.0f64.to_radians();
        let (sr, cr) = roll.sin_cos();
        // Stationary phone held in an 18 deg crooked clamp (zero gimbal velocity, zero optical flow).
        for k in 0..14 {
            let sample = RawImuSample {
                t_ns: (k as i64 + 1) * 16_000_000,
                gyro_dps: [0.0; 3],
                accel_mps2: [sr * 9.81, cr * 9.81, 0.0],
            };
            // Gyro polarity is still unlocked while stationary, yet gravity roll must already seed mount_cal!
            assert!(core.observe_phone_imu(sample).is_none());
        }
        let st = core.mount_cal_status();
        assert!((st.roll_deg - 18.0).abs() < 0.25, "expected seeded ~18 deg roll, got {:.2}", st.roll_deg);
    }

    #[test]
    fn rolling_shutter_compensation_eliminates_fast_pan_row_skew() {
        let cam = CameraModel::from_hfov(1280, 720, 70.0);
        let rs_s = 0.008; // 8 ms CMOS top-to-bottom readout
        let pan_rate_dps = 120.0; // fast pan slew
        let true_world_pan = 10.0; // stationary subject at +10 deg pan
        let target_v = 684.0f64; // near bottom row (frac - 0.5 = +0.45 -> +3.6 ms after exposure_mid)
        let row_dt_s = (target_v / 720.0 - 0.5) * rs_s; // +0.0036 s -> +0.432 deg gimbal motion!

        let run_with_rs = |readout_s: f64| -> f64 {
            let mut cfg = TrackerConfig::default();
            cfg.assoc.birth_min_hits = 1;
            cfg.rolling_shutter_readout_s = readout_s;
            cfg.servo.dead_time_s = 0.0;
            cfg.servo.tau_s = 0.001;
            cfg.output.external_command_feed = true;
            let mut core = TrackerCore::new(cfg, cam);
            // Drive gimbal with exact known constant pan velocity (+120 dps) via gyro + command.
            let t0 = 1_000_000_000i64;
            for k in 0..40 {
                let t_ns = t0 + k * 2_000_000; // 500 Hz exact gimbal ramp
                let t_s = (t_ns - t0) as f64 * 1e-9;
                let g_pan = pan_rate_dps * t_s;
                core.record_actual_command(t_ns, g_pan, 0.0, pan_rate_dps, 0.0);
                core.on_gyro(t_ns, pan_rate_dps.to_radians(), 0.0);
            }
            // Capture frame whose midpoint is at t_mid = t0 + 40 ms (g_pan(t_mid) = 4.8 deg).
            // Because target sits at row 684, that row was exposed at t_mid + 3.6 ms,
            // when the gimbal was actually at 4.8 + 0.432 = 5.232 deg!
            let t_mid = t0 + 40_000_000;
            let g_pan_at_row = pan_rate_dps * (0.040 + row_dt_s);
            let rel_pan = (true_world_pan - g_pan_at_row).to_radians();
            let (_, rel_tilt) = cam.pixel_to_angle(640.0, target_v);
            let (u, v) = cam.angle_to_pixel(rel_pan, rel_tilt);
            let base = person_at(0.0, 0.0);
            let a0 = aim_point(&base, &PoseSchema::human(), None, &PostprocessConfig::default());
            let mut det = person_at(u as f32 - a0.x, v as f32 - a0.y);
            det.score = 0.95;
            let t_now = t_mid + 20_000_000;
            core.step(&[det], FrameTiming { exposure_mid_ns: t_mid, received_ns: t_now }, t_now);
            let est = core.imm.estimate().expect("imm initialized");
            (est.pan.to_degrees() - true_world_pan).abs()
        };

        let err_uncompensated = run_with_rs(0.0);
        let err_compensated = run_with_rs(rs_s);
        assert!(
            err_uncompensated > 0.35,
            "expected >0.35 deg uncompensated RS skew, got {err_uncompensated:.3}"
        );
        assert!(err_compensated < 0.05, "expected <0.05 deg compensated RS error, got {err_compensated:.3}");
    }

    #[test]
    fn generic_object_target_enters_projected_imm_lead_without_keypoints() {
        let mut cfg = TrackerConfig {
            schema: PoseSchema::object(),
            auto_ctl: Some(AutoCtlConfig::default()),
            ..Default::default()
        };
        cfg.assoc.birth_min_hits = 1;
        let cam = CameraModel::from_hfov(1280, 720, 70.0);
        let obj = Detection::new([600.0, 320.0, 680.0, 400.0], 0.88).with_class(32);
        let timing = FrameTiming { exposure_mid_ns: 0, received_ns: 30_000_000 };
        let out = TrackerCore::new(cfg, cam).step(&[obj], timing, timing.received_ns);
        assert_eq!(out.phase, Phase::Tracking);
        assert!(out.horizon_s > 0.05, "generic object must enter Projected IMM lead, got {}", out.horizon_s);
        assert_eq!(out.aim_px, Some((640.0, 360.0)));
    }

    #[test]
    fn closed_loop_recovers_from_backwards_pan_servo_and_bent_bracket_automatically() {
        let cam = CameraModel::from_hfov(1280, 720, 68.2);
        let mut cfg = TrackerConfig { auto_ctl: Some(AutoCtlConfig::default()), ..Default::default() };
        cfg.assoc.birth_min_hits = 1;
        cfg.servo.dead_time_s = 0.0;
        cfg.servo.tau_s = 0.015;
        cfg.output.actuation_lead_s = 0.025;
        let mut core = TrackerCore::new(cfg, cam);

        // True misaligned physical hardware:
        // - Pan servo BACKWARDS (-1.25x throw), crooked +15 deg roll, tilt bent +10 deg non-orthogonal!
        let (sp_s, cp_s) = 15.0f64.to_radians().sin_cos();
        let (st_s, ct_s) = 25.0f64.to_radians().sin_cos();
        let true_w = [[-1.25 * cp_s, -0.90 * st_s], [-1.25 * sp_s, 0.90 * ct_s]];

        // Target sits stationary in real world at (+14 deg pan, -5 deg tilt).
        let (target_wp, target_wt) = (14.0f64.to_radians(), -5.0f64.to_radians());
        let (mut cmd_p, mut cmd_t) = (0.0f64, 0.0f64);
        let (mut prev_wp, mut prev_wt) = (0.0f64, 0.0f64);
        let mut prev_t_ns = 0i64;
        let mut last_err_deg = 999.0;

        for i in 1..=140i64 {
            let t_exp = i * 33_333_333;
            let t_now = t_exp + 15_000_000;
            // Physical world camera angles resulting from servo commands (cmd_p, cmd_t)
            let wp = true_w[0][0] * cmd_p + true_w[0][1] * cmd_t;
            let wt = true_w[1][0] * cmd_p + true_w[1][1] * cmd_t;
            if i > 1 {
                core.observe_background_motion(BackgroundMotion {
                    t_prev_ns: prev_t_ns,
                    t_curr_ns: t_exp,
                    rot_pan_rad: wp - prev_wp,
                    rot_tilt_rad: wt - prev_wt,
                    inliers: 12,
                    quality: 0.95,
                });
            }
            prev_wp = wp;
            prev_wt = wt;
            prev_t_ns = t_exp;

            // Apparent target angle in nominal camera pixels
            let rel_p = target_wp - wp;
            let rel_t = target_wt - wt;
            last_err_deg = rel_p.hypot(rel_t).to_degrees();
            let (u, v) = cam.angle_to_pixel(rel_p, rel_t);
            let base = person_at(0.0, 0.0);
            let a0 = aim_point(&base, &PoseSchema::human(), None, &PostprocessConfig::default());
            let mut det = person_at(u as f32 - a0.x, v as f32 - a0.y);
            det.score = 0.93;
            let out = core.step(&[det], FrameTiming { exposure_mid_ns: t_exp, received_ns: t_now }, t_now);
            cmd_p += 0.55 * (out.pan_deg.to_radians() - cmd_p);
            cmd_t += 0.55 * (out.tilt_deg.to_radians() - cmd_t);
        }

        let mc = core.mount_cal_status();
        assert_eq!(mc.pan_sign, -1, "must auto-detect backwards pan servo: {mc:?}");
        assert!(
            last_err_deg < 0.8,
            "must converge onto target despite backwards pan + bent bracket, err={last_err_deg:.2} deg"
        );
    }
}
