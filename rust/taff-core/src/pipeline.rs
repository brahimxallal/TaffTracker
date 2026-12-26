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
    BackgroundMotion, LaserAutoBoresight, LaserTrimConfig, MountCalConfig, MountCalStatus, OnlineMountCal,
    PhoneImuCal, PhoneImuStatus, RawImuSample,
};
use crate::camera::CameraModel;
use crate::gimbal::{GimbalEstimator, GyroFusionConfig, ServoModelConfig};
use crate::imm::{Imm, ImmConfig, UpdateOutcome};
use crate::one_euro::OneEuro2;
use crate::pose::{aim_point, AimSource, KeypointStabilizer, PoseSchema, PostprocessConfig, TargetKind};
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
    /// Latest commanded gimbal rates (dps) for online gyro-to-command system ID.
    last_cmd_vel_dps: (f64, f64),
    /// Reusable stack buffer for filtered detections (zero per-frame heap alloc).
    filtered_dets: Detections,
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
        let mount_cal = OnlineMountCal::new(cfg.mount_cal, pan_min, pan_max, tilt_min, tilt_max);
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
            last_cmd_vel_dps: (0.0, 0.0),
            filtered_dets: Detections::default(),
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
        // Pair camera optical rotation against pure command-space servo model motion so
        // physical actuator throw (e.g. 270-deg servo) and bent-bracket skew stay 100%
        // observable instead of cancelling out against camera-mounted gyro.
        let (gp0, gt0) = self.gimbal.model_angle_at(bg.t_prev_ns);
        let (gp1, gt1) = self.gimbal.model_angle_at(bg.t_curr_ns);
        if self.mount_cal.observe(bg, gp1 - gp0, gt1 - gt0, gp1.to_degrees(), gt1.to_degrees()) {
            self.imm.reset();
            self.lead_vel_smoother.reset();
            self.cmd_vel_smoother.reset();
            self.was_projected = false;
        }
    }

    /// Feed a detected red laser spot `(u_px, v_px)` into the online 1D epipolar trimmer.
    pub fn observe_laser_dot(&mut self, u_px: f64, v_px: f64, confidence: f64) -> bool {
        if self.cfg.output.laser == LaserMode::Off {
            return false;
        }
        // Skip laser boresight updates during fast slews (>35 dps) where rolling shutter
        // and motion blur smear the laser centroid.
        if let Some(t_exp) = self.last_exposure_ns {
            let (rp, rt) = self.gimbal.rate_at(t_exp);
            if rp.hypot(rt).to_degrees() > 35.0 {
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
        let (vp_cmd, vt_cmd) = self.last_cmd_vel_dps;
        let maybe_cal = self.imu_cal.observe(sample, vp_cmd, vt_cmd);
        let st = self.imu_cal.status();
        if st.gravity_ready {
            // Instant Frame-1 crooked-clamp alignment from 3D gravity (before optical flow warms up).
            self.mount_cal.seed_gravity_roll(st.clamp_roll_deg);
        }
        let cal_rad = maybe_cal?;
        // Dual-sensor consensus throw normalization: ONLY scale gyro into command-space when
        // BOTH optical flow (`mount_cal`) and physical gyro (`imu_cal`) independently confirm
        // a high-throw servo (e.g. 270-deg servo > 1.18x) — leaving 1.0x servos 100% untouched.
        let mc = self.mount_cal.status();
        let (pr, tr) = self.imu_cal.axis_gyro_ratios();
        let pan_div = if mc.updates >= 8 && mc.scale_pan > 1.18 && pr > 1.18 { mc.scale_pan } else { 1.0 };
        let tilt_div = if mc.updates >= 8 && mc.scale_tilt > 1.18 && tr > 1.18 { mc.scale_tilt } else { 1.0 };
        let cmd_pan_rad = cal_rad.0 / pan_div;
        let cmd_tilt_rad = cal_rad.1 / tilt_div;
        self.gimbal.record_gyro(sample.t_ns, cmd_pan_rad, cmd_tilt_rad);
        if let Some(lag_s) = self.imu_cal.pan_lag_s() {
            // Adapt nominal servo model to real measured plant lag (~0.90x xcorr lag splits
            // dead-time and tau cleanly without over-attributing reversal backlash delay).
            self.gimbal.set_servo_lag(0.45 * lag_s, 0.45 * lag_s);
        }
        let (gp_dps, gt_dps) = (cmd_pan_rad.to_degrees(), cmd_tilt_rad.to_degrees());
        if st.pan_locked || st.tilt_locked {
            let (g_pan, g_tilt) = self.gimbal.angle_at(sample.t_ns);
            let lag_s = self.imu_cal.pan_lag_s().unwrap_or(self.cfg.servo.dead_time_s + self.cfg.servo.tau_s);
            self.mount_cal.observe_imu_stall(
                sample.t_ns,
                lag_s,
                if st.pan_locked { vp_cmd } else { 0.0 },
                if st.tilt_locked { vt_cmd } else { 0.0 },
                gp_dps,
                gt_dps,
                g_pan.to_degrees(),
                g_tilt.to_degrees(),
            );
        }
        Some((gp_dps, gt_dps))
    }

    pub fn phone_imu_status(&self) -> PhoneImuStatus {
        self.imu_cal.status()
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
        self.gimbal.record_command(t_ns, pan_deg.to_radians(), tilt_deg.to_radians(), 0.0, 0.0);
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
    fn projected_input(
        &mut self,
        ac: &AutoCtlConfig,
        age_s: f64,
        dt_s: f64,
        t_exp_ns: i64,
        target: crate::imm::Estimate,
    ) -> (AutoInput, f64) {
        let o = self.cfg.output;
        let tau = self.cfg.servo.tau_s;
        let gyro_ok = self.gimbal.gyro_fresh(t_exp_ns);
        // When live 100 Hz phone gyro is fused into GimbalEstimator, plant mismatch drops
        // from ~65 ms to <5 ms — enabling adaptive Smith-Predictor lead matched to the
        // measured servo lag plus AutoController ramp-drag pre-compensation with high phase margin.
        let eff_lead = if gyro_ok {
            self.imu_cal.recommended_lead_s().unwrap_or(o.actuation_lead_s)
        } else {
            o.actuation_lead_s
        };
        let eff_lead_max = if gyro_ok { o.lead_max_s.max(0.240) } else { o.lead_max_s };
        let ramp_comp_s = if gyro_ok && dt_s > 0.0 {
            let max_frac = (1.0 - (-30.0 * dt_s).exp()).max(0.25);
            ((1.0 - max_frac) / max_frac * dt_s * 0.65).min(0.030)
        } else {
            0.0
        };
        let mut horizon = (age_s + eff_lead + ramp_comp_s).min(eff_lead_max);
        let (vp_dps, vt_dps) = self.lead_vel_smoother.smooth(
            target.pan_vel.to_degrees(),
            target.tilt_vel.to_degrees(),
            dt_s,
            &o.velocity_smoother,
        );
        // Limit lead to one servo time constant (or full identified plant span when gyro-stabilized).
        let speed = vp_dps.hypot(vt_dps);
        let span = if gyro_ok { (self.cfg.servo.dead_time_s + tau).max(tau) } else { tau };
        let max_offset = ac.slew_limit_dps * span;
        if speed * horizon > max_offset {
            horizon = max_offset / speed;
        }
        // Scale back corrections only when observation age exceeds ~2*tau (or 95 ms),
        // keeping full responsiveness at normal wireless capture ages while damping lag spikes.
        let tau_ref = (2.0 * tau).max(0.095);
        let gain = if age_s > tau_ref { (tau_ref / age_s).max(0.45) } else { 1.0 };
        let (bp, bt) = self.active_boresight_deg();
        let approach = |prev: f64, pos: f64, boresight_deg: f64, v_dps: f64| {
            let mut lead = v_dps * horizon;
            // Suppress velocity noise during a stationary hold.
            if lead.abs() < ac.deadband_deg {
                lead *= lead.abs() / ac.deadband_deg;
            }
            prev + gain * (pos.to_degrees() + boresight_deg + lead - prev)
        };
        let input = AutoInput::Projected {
            pan_deg: approach(self.last_cmd.0, target.pan, bp, vp_dps),
            tilt_deg: approach(self.last_cmd.1, target.tilt, bt, vt_dps),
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
            let a = aim_point(&d, &self.cfg.schema, Some(&mut stabilizer), &self.cfg.postprocess);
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
            } else {
                self.cfg.gimbal_timing_sigma_s
            };
            let extra = ts * rp.hypot(rt);
            let outcome = self.imm.update_with_extra_sigma(t_meas, gp + pp, gt + pt, extra);
            imm_outcome = Some(outcome);
            if outcome != UpdateOutcome::Gated {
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
        let (phase, source, pan, tilt, vp, vt) = if let Some(mut ac) = self.cfg.auto_ctl {
            ac.pan_min_deg = Some(pmin);
            ac.pan_max_deg = Some(pmax);
            ac.tilt_min_deg = Some(tmin);
            ac.tilt_max_deg = Some(tmax);
            let age_ok = (0.0..o.max_project_age_s).contains(&age_s);
            let pose_ok =
                reliable_pose || (o.project_hysteresis && self.was_projected && head_pose && locked);
            let project = pose_ok && o.actuation_lead_s > 0.0 && age_ok;
            let input = match cam_err {
                Some(_) if project => {
                    self.was_projected = true;
                    let target = self.imm.estimate().expect("accepted observation initializes the IMM");
                    agility = target.agility;
                    let age_meas_s = ((now_ns - meas_t_ns) as f64 * 1e-9).max(0.0);
                    let (reference, lead_s) =
                        self.projected_input(&ac, age_meas_s, step_dt_s, meas_t_ns, target);
                    horizon = lead_s;
                    reference
                }
                Some((pan_deg, tilt_deg)) => {
                    self.was_projected = false;
                    AutoInput::Measured { pan_deg, tilt_deg }
                }
                None if locked && unseen_s <= self.cfg.hold_time_s => AutoInput::Hold,
                None => {
                    self.was_projected = false;
                    AutoInput::Lost
                }
            };
            self.auto_step(&ac, input, t_exp)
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
        let (mut pan, mut tilt) = if relock_gain < 1.0 && phase == Phase::Tracking {
            (prev_cmd.0 + (pan - prev_cmd.0) * relock_gain, prev_cmd.1 + (tilt - prev_cmd.1) * relock_gain)
        } else {
            (pan, tilt)
        };
        if let Some(f) = &mut self.euro {
            if phase == Phase::Tracking || phase == Phase::Coasting {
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
    use crate::protocol::STATE_PREDICTION;
    use crate::sim::person_at;

    fn frame(core: &mut TrackerCore, det: Detection, i: i64) -> StepOutput {
        let exposure_mid_ns = i * 16_666_667;
        let received_ns = exposure_mid_ns + 30_000_000;
        core.step(&[det], FrameTiming { exposure_mid_ns, received_ns }, received_ns)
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
