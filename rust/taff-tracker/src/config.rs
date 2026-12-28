//! The subset of the Python host's `config.yaml` that the Rust host uses.
//!
//! Both hosts read the same file. Rust uses its own motion model and prediction
//! horizons. Unknown Python-only keys are ignored.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;
use taff_core::assoc::AssocConfig;
use taff_core::auto_ctl::AutoCtlConfig;
use taff_core::camera::CameraModel;
use taff_core::pipeline::{SearchConfig, TrackerConfig};
use taff_core::pose::{PoseSchema, PostprocessConfig};
use taff_core::smoothing::{BacklashConfig, MicroRelockConfig, VelocitySmootherConfig};

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct FileConfig {
    pub target: Target,
    pub source: String,
    pub camera: CameraCfg,
    pub phone_camera: PhoneCameraCfg,
    pub phone_imu: PhoneImuCfg,
    pub comms: CommsCfg,
    pub gimbal: GimbalCfg,
    pub servo_control: ServoControlCfg,
    pub search: SearchCfg,
    pub tracking: TrackingCfg,
    pub models: ModelsCfg,
    pub laser_boresight: LaserBoresightCfg,
    #[cfg(feature = "phone-rtc")]
    pub phone_rtc: crate::phone_rtc::PhoneRtcCfg,
}

#[derive(Debug, Clone, Copy, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Target {
    #[default]
    Human,
    Dog,
    Object,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct CameraCfg {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Horizontal field of view (deg), measured.
    pub fov: f64,
    pub capture_width: u32,
    pub capture_height: u32,
    /// Optional rolling-shutter full-frame readout duration (ms). `None` uses source default
    /// (8 ms for smartphone rolling-shutter sources, 0 ms for global-shutter/synthetic).
    pub rolling_shutter_ms: Option<f64>,
}

impl Default for CameraCfg {
    fn default() -> Self {
        Self {
            width: 640,
            height: 640,
            fps: 60,
            fov: 66.2,
            capture_width: 640,
            capture_height: 480,
            rolling_shutter_ms: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct PhoneCameraCfg {
    pub bind_host: String,
    pub frame_port: u16,
    pub control_port: u16,
    pub adb_reverse_enabled: bool,
    pub adb_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub exposure_ns: Option<i64>,
    pub iso: Option<i64>,
}

impl Default for PhoneCameraCfg {
    fn default() -> Self {
        Self {
            bind_host: "127.0.0.1".into(),
            frame_port: 27183,
            control_port: 27184,
            adb_reverse_enabled: true,
            adb_path: "adb".into(),
            width: 480,
            height: 360,
            fps: 30,
            exposure_ns: None,
            iso: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct PhoneImuCfg {
    pub enabled: bool,
    pub bind_host: String,
    pub sensor_port: u16,
    pub adb_reverse_enabled: bool,
    pub adb_path: String,
}

impl Default for PhoneImuCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            bind_host: "127.0.0.1".into(),
            sensor_port: 27185,
            adb_reverse_enabled: true,
            adb_path: "adb".into(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct CommsCfg {
    pub channel: String,
    pub serial_port: String,
    pub baud_rate: u32,
    pub udp_host: String,
    pub udp_port: u16,
    pub udp_redundancy: u32,
    pub enabled: bool,
}

impl Default for CommsCfg {
    fn default() -> Self {
        Self {
            channel: "auto".into(),
            serial_port: "COM4".into(),
            baud_rate: 921_600,
            udp_host: "192.168.4.1".into(),
            udp_port: 6000,
            udp_redundancy: 2,
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct GimbalCfg {
    pub invert_pan: bool,
    pub invert_tilt: bool,
    pub pan_limit_deg: f64,
    pub tilt_limit_deg: f64,
    pub kp: f64,
    pub kp_far: Option<f64>,
    pub kp_near: Option<f64>,
    pub kd: f64,
    pub gain_schedule_threshold_deg: f64,
    pub deadband_deg: f64,
    pub slew_limit_dps: f64,
    pub tilt_scale: f64,
    pub integral_decay_rate: f64,
    pub predictive_lead_s: Option<f64>,
    pub servo_dead_time_s: Option<f64>,
    pub servo_tau_s: Option<f64>,
    /// Calm single-filter follow (`OutputConfig::steady_follow`). Off unless set.
    pub steady_follow: bool,
}

impl Default for GimbalCfg {
    fn default() -> Self {
        Self {
            invert_pan: false,
            invert_tilt: true,
            pan_limit_deg: 110.0,
            tilt_limit_deg: 73.0,
            kp: 3.5,
            kp_far: None,
            kp_near: None,
            kd: 0.2,
            gain_schedule_threshold_deg: 4.0,
            deadband_deg: 0.65,
            slew_limit_dps: 125.0,
            tilt_scale: 0.35,
            integral_decay_rate: 0.2,
            predictive_lead_s: None,
            servo_dead_time_s: None,
            servo_tau_s: None,
            steady_follow: false,
        }
    }
}

/// The parts of `servo_control:` the auto controller uses.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ServoControlCfg {
    pub derivative_filter_alpha: f64,
    pub auto_command_slew_limit_dps: f64,
    pub velocity_smoother_enabled: bool,
    pub velocity_smoother_alpha: f64,
    pub velocity_smoother_deadband_dps: f64,
    pub velocity_smoother_slew_dps_per_s: f64,
    pub micro_relock_min_loss_s: f64,
    pub micro_relock_window_s: f64,
    pub micro_relock_gain: f64,
    pub micro_relock_ramp_frames: u32,
    pub backlash_compensation_enabled: bool,
    pub backlash_pan_deg: f64,
    pub backlash_tilt_deg: f64,
    pub backlash_min_step_deg: f64,
    pub backlash_pulse_decay_dps: f64,
}

impl Default for ServoControlCfg {
    fn default() -> Self {
        Self {
            derivative_filter_alpha: 0.35,
            auto_command_slew_limit_dps: 130.0,
            velocity_smoother_enabled: false,
            velocity_smoother_alpha: 0.45,
            velocity_smoother_deadband_dps: 6.0,
            velocity_smoother_slew_dps_per_s: 1800.0,
            micro_relock_min_loss_s: 0.025,
            micro_relock_window_s: 0.12,
            micro_relock_gain: 0.35,
            micro_relock_ramp_frames: 0,
            backlash_compensation_enabled: false,
            backlash_pan_deg: 0.20,
            backlash_tilt_deg: 0.06,
            backlash_min_step_deg: 0.35,
            backlash_pulse_decay_dps: 10.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct SearchCfg {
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

impl Default for SearchCfg {
    fn default() -> Self {
        let d = SearchConfig::default();
        Self {
            enabled: d.enabled,
            start_after_s: d.start_after_s,
            timeout_s: d.timeout_s,
            initial_radius_deg: d.initial_radius_deg,
            max_radius_deg: d.max_radius_deg,
            expansion_rate_dps: d.expansion_rate_dps,
            scan_speed_dps: d.scan_speed_dps,
            tilt_amplitude_ratio: d.tilt_amplitude_ratio,
            prediction_horizon_s: d.prediction_horizon_s,
            return_home: d.return_home,
        }
    }
}

// Keep serde out of the real-time core. Missing fields use the core defaults.
#[derive(Deserialize)]
#[serde(remote = "PostprocessConfig", default = "PostprocessConfig::default")]
struct PostprocessYaml {
    mad_scale: f32,
    conf_ema_alpha: f32,
    mad_min_points: usize,
    high_quality_min_keypoints: usize,
    high_quality_min_conf: f32,
    medium_quality_alpha_reduction: f32,
    nose_priority_threshold: f32,
    nose_priority_blend: f32,
    body_fallback_head_weight: f32,
}

/// `tracking.smoothing` section of `config.yaml` (One Euro on the outgoing command).
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(default)]
pub struct SmoothingCfg {
    pub servo_mincutoff: f64,
    pub servo_beta: f64,
    pub dcutoff: f64,
}

impl Default for SmoothingCfg {
    fn default() -> Self {
        Self { servo_mincutoff: 0.0, servo_beta: 0.2, dcutoff: 1.0 }
    }
}

/// The parts of `tracking:` the Rust host uses.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct TrackingCfg {
    pub confidence_threshold: f32,
    pub lock_acquire_confidence: f32,
    pub lock_keep_confidence: f32,
    pub low_confidence_grace_frames: u32,
    pub tracker_match_threshold: f32,
    pub tracker_track_threshold: f32,
    pub tracker_birth_min_hits: u32,
    pub max_lost_frames: u32,
    pub measurement_noise: Option<f64>,
    pub smoothing: SmoothingCfg,
    #[serde(with = "PostprocessYaml")]
    pub postprocess: PostprocessConfig,
    pub hold_time_s: f64,
}

impl Default for TrackingCfg {
    fn default() -> Self {
        let a = AssocConfig::default();
        Self {
            confidence_threshold: a.confidence_threshold,
            lock_acquire_confidence: a.lock_acquire_confidence,
            lock_keep_confidence: a.lock_keep_confidence,
            low_confidence_grace_frames: a.low_confidence_grace_frames,
            tracker_match_threshold: a.match_iou,
            tracker_track_threshold: a.track_threshold,
            tracker_birth_min_hits: a.birth_min_hits,
            max_lost_frames: a.max_lost_frames,
            measurement_noise: None,
            smoothing: SmoothingCfg::default(),
            postprocess: PostprocessConfig::default(),
            hold_time_s: 2.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ModelsCfg {
    pub image_size: u32,
    pub engine_dir: String,
}

impl Default for ModelsCfg {
    fn default() -> Self {
        Self { image_size: 640, engine_dir: "engines".into() }
    }
}

/// `laser_boresight:` section of `config.yaml`.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct LaserBoresightCfg {
    /// `auto` reads `calibration_data/servo_limits.json` next to `config.yaml` (falling back
    /// to inline values when absent); `inline` uses the YAML fields directly.
    pub source: String,
    pub pan_offset_deg: f64,
    pub tilt_offset_deg: f64,
    /// Optional monocular parallax slopes (deg per rad of human ear-to-ear angular width).
    pub parallax_pan_deg_per_rad: f64,
    pub parallax_tilt_deg_per_rad: f64,
    pub parallax_ref_omega_rad: f64,
}

impl Default for LaserBoresightCfg {
    fn default() -> Self {
        Self {
            source: "auto".into(),
            pan_offset_deg: 0.0,
            tilt_offset_deg: 0.0,
            parallax_pan_deg_per_rad: 0.0,
            parallax_tilt_deg_per_rad: 0.0,
            parallax_ref_omega_rad: 0.15,
        }
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct ServoLimitsBoresight {
    laser_pan_offset_deg: Option<f64>,
    laser_tilt_offset_deg: Option<f64>,
    laser_parallax_pan_deg_per_rad: Option<f64>,
    laser_parallax_tilt_deg_per_rad: Option<f64>,
    laser_parallax_ref_omega_rad: Option<f64>,
}

impl FileConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut cfg: Self =
            serde_yaml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        if cfg.laser_boresight.source == "auto" {
            let base = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
            let json_path = base.join("calibration_data").join("servo_limits.json");
            if let Ok(raw) = std::fs::read_to_string(&json_path) {
                if let Ok(parsed) = serde_yaml::from_str::<ServoLimitsBoresight>(&raw) {
                    if let Some(p) = parsed.laser_pan_offset_deg.filter(|v| v.is_finite()) {
                        cfg.laser_boresight.pan_offset_deg = p;
                    }
                    if let Some(t) = parsed.laser_tilt_offset_deg.filter(|v| v.is_finite()) {
                        cfg.laser_boresight.tilt_offset_deg = t;
                    }
                    if let Some(pp) = parsed.laser_parallax_pan_deg_per_rad.filter(|v| v.is_finite()) {
                        cfg.laser_boresight.parallax_pan_deg_per_rad = pp;
                    }
                    if let Some(pt) = parsed.laser_parallax_tilt_deg_per_rad.filter(|v| v.is_finite()) {
                        cfg.laser_boresight.parallax_tilt_deg_per_rad = pt;
                    }
                    if let Some(r) = parsed.laser_parallax_ref_omega_rad.filter(|v| v.is_finite() && *v > 0.0)
                    {
                        cfg.laser_boresight.parallax_ref_omega_rad = r;
                    }
                }
            }
        }
        Ok(cfg)
    }

    /// Tracker settings: Rust defaults (tuned in simulation) plus the
    /// hardware facts from config.yaml (directions, limits, target kind).
    pub fn tracker_config(&self) -> TrackerConfig {
        let schema = match self.target {
            Target::Human => PoseSchema::human(),
            Target::Dog => PoseSchema::dog(),
            Target::Object => PoseSchema::object(),
        };
        let mut c = TrackerConfig { schema, ..TrackerConfig::default() };
        c.output.invert_pan = self.gimbal.invert_pan;
        c.output.invert_tilt = self.gimbal.invert_tilt;
        c.output.pan_limit_deg = self.gimbal.pan_limit_deg;
        c.output.tilt_limit_deg = self.gimbal.tilt_limit_deg;
        if self.laser_boresight.pan_offset_deg.is_finite() {
            c.output.boresight_pan_deg = self.laser_boresight.pan_offset_deg;
        }
        if self.laser_boresight.tilt_offset_deg.is_finite() {
            c.output.boresight_tilt_deg = self.laser_boresight.tilt_offset_deg;
        }
        if self.laser_boresight.parallax_pan_deg_per_rad.is_finite() {
            c.output.parallax_pan_deg_per_rad = self.laser_boresight.parallax_pan_deg_per_rad;
        }
        if self.laser_boresight.parallax_tilt_deg_per_rad.is_finite() {
            c.output.parallax_tilt_deg_per_rad = self.laser_boresight.parallax_tilt_deg_per_rad;
        }
        if self.laser_boresight.parallax_ref_omega_rad.is_finite()
            && self.laser_boresight.parallax_ref_omega_rad > 0.0
        {
            c.output.parallax_ref_omega_rad = self.laser_boresight.parallax_ref_omega_rad;
        }
        if let Some(lead) = self.gimbal.predictive_lead_s {
            if lead.is_finite() && lead >= 0.0 {
                c.output.actuation_lead_s = lead;
            }
        }
        if let Some(dead) = self.gimbal.servo_dead_time_s {
            if dead.is_finite() && dead >= 0.0 {
                c.servo.dead_time_s = dead;
            }
        }
        if let Some(tau) = self.gimbal.servo_tau_s {
            if tau.is_finite() && tau > 0.0 {
                c.servo.tau_s = tau;
            }
        }
        c.output.steady_follow = self.gimbal.steady_follow;
        if let Some(rs_ms) = self.camera.rolling_shutter_ms {
            if rs_ms.is_finite() && rs_ms >= 0.0 {
                c.rolling_shutter_readout_s = (rs_ms * 1e-3).min(0.033);
            }
        }
        // Decouple wireless projection validity (up to 250 ms) from the 150 ms lead cap
        // and enable hysteresis so 149 <-> 151 ms or brief keypoint flickers never flip control laws.
        c.output.max_project_age_s = 0.25;
        c.output.project_hysteresis = true;
        if self.tracking.smoothing.servo_mincutoff > 0.0 {
            c.output.one_euro = Some((
                self.tracking.smoothing.servo_mincutoff,
                self.tracking.smoothing.servo_beta,
                self.tracking.smoothing.dcutoff.max(0.1),
            ));
        }
        let sc = &self.servo_control;
        c.output.velocity_smoother = VelocitySmootherConfig {
            enabled: sc.velocity_smoother_enabled,
            alpha: sc.velocity_smoother_alpha,
            deadband_dps: sc.velocity_smoother_deadband_dps,
            slew_dps_per_s: sc.velocity_smoother_slew_dps_per_s,
        };
        c.output.backlash = BacklashConfig {
            enabled: sc.backlash_compensation_enabled,
            pan_deg: sc.backlash_pan_deg,
            tilt_deg: sc.backlash_tilt_deg,
            min_step_deg: sc.backlash_min_step_deg,
            pulse_decay_dps: sc.backlash_pulse_decay_dps,
        };
        c.output.micro_relock = MicroRelockConfig {
            min_loss_s: sc.micro_relock_min_loss_s,
            window_s: sc.micro_relock_window_s,
            gain: sc.micro_relock_gain,
            ramp_frames: sc.micro_relock_ramp_frames,
        };
        if let Some(r_var) = self.tracking.measurement_noise {
            if r_var.is_finite() && r_var > 0.0 {
                c.aim_sigma_px = r_var.sqrt().clamp(1.0, 8.0);
            }
        }
        let t = &self.tracking;
        c.hold_time_s = t.hold_time_s;
        c.assoc = AssocConfig {
            confidence_threshold: t.confidence_threshold,
            lock_acquire_confidence: t.lock_acquire_confidence,
            lock_keep_confidence: t.lock_keep_confidence,
            low_confidence_grace_frames: t.low_confidence_grace_frames,
            match_iou: t.tracker_match_threshold,
            track_threshold: t.tracker_track_threshold,
            birth_min_hits: t.tracker_birth_min_hits,
            max_lost_frames: t.max_lost_frames,
            ..AssocConfig::default()
        };
        c.postprocess = t.postprocess;
        let s = &self.search;
        c.search = SearchConfig {
            enabled: s.enabled,
            start_after_s: s.start_after_s,
            timeout_s: s.timeout_s,
            initial_radius_deg: s.initial_radius_deg,
            max_radius_deg: s.max_radius_deg,
            expansion_rate_dps: s.expansion_rate_dps,
            scan_speed_dps: s.scan_speed_dps,
            tilt_amplitude_ratio: s.tilt_amplitude_ratio,
            prediction_horizon_s: s.prediction_horizon_s,
            return_home: s.return_home,
        };
        c.auto_ctl = Some(self.auto_ctl_config());
        c
    }

    /// The Python host's camera-on-gimbal controller settings.
    pub fn auto_ctl_config(&self) -> AutoCtlConfig {
        let g = &self.gimbal;
        AutoCtlConfig {
            pan_sign: if g.invert_pan { -1.0 } else { 1.0 },
            tilt_sign: if g.invert_tilt { -1.0 } else { 1.0 },
            pan_limit_deg: g.pan_limit_deg,
            tilt_limit_deg: g.tilt_limit_deg,
            pan_min_deg: None,
            pan_max_deg: None,
            tilt_min_deg: None,
            tilt_max_deg: None,
            kp_far: g.kp_far.unwrap_or(g.kp),
            kp_near: g.kp_near.unwrap_or(g.kp),
            kd: g.kd,
            gain_schedule_threshold_deg: g.gain_schedule_threshold_deg,
            deadband_deg: g.deadband_deg,
            slew_limit_dps: g.slew_limit_dps,
            tilt_scale: g.tilt_scale,
            integral_decay_rate: g.integral_decay_rate,
            derivative_filter_alpha: self.servo_control.derivative_filter_alpha,
            command_slew_limit_dps: self.servo_control.auto_command_slew_limit_dps,
        }
    }

    /// Pinhole model for a source frame of `w` x `h` pixels.
    pub fn camera_model(&self, w: u32, h: u32) -> CameraModel {
        CameraModel::from_hfov(w, h, self.camera.fov)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_the_repo_config_yaml() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.yaml");
        if !path.exists() {
            return; // crate used outside the repo
        }
        let c = FileConfig::load(&path).expect("config.yaml parses");
        assert!(c.camera.fov > 10.0 && c.camera.fov < 170.0);
        assert!(c.comms.baud_rate > 0);
        assert!(c.gimbal.pan_limit_deg > 0.0);
        let t = c.tracker_config();
        assert_eq!(t.output.invert_tilt, c.gimbal.invert_tilt);
        // The Python host's controller tuning reaches the Rust controller.
        let a = t.auto_ctl.expect("auto controller on");
        assert_eq!(a.kp_far, c.gimbal.kp_far.unwrap_or(c.gimbal.kp));
        assert_eq!(a.kp_near, c.gimbal.kp_near.unwrap_or(c.gimbal.kp));
        assert_eq!(a.kd, c.gimbal.kd);
        assert_eq!(a.deadband_deg, c.gimbal.deadband_deg);
        assert_eq!(a.tilt_scale, c.gimbal.tilt_scale);
        assert_eq!(a.command_slew_limit_dps, c.servo_control.auto_command_slew_limit_dps);
        assert_eq!(a.tilt_sign, if c.gimbal.invert_tilt { -1.0 } else { 1.0 });
        assert_eq!(t.hold_time_s, c.tracking.hold_time_s);
        assert_eq!(t.search.scan_speed_dps, c.search.scan_speed_dps);
        // Anti-jitter settings from config.yaml reach the core.
        assert!(t.output.velocity_smoother.enabled);
        assert_eq!(t.output.velocity_smoother.deadband_dps, c.servo_control.velocity_smoother_deadband_dps);
        assert!(t.output.backlash.enabled);
        assert_eq!(t.output.micro_relock.ramp_frames, c.servo_control.micro_relock_ramp_frames);
        assert!(t.output.one_euro.is_some());
        assert!(t.output.project_hysteresis);
        assert!((t.output.max_project_age_s - 0.25).abs() < 1e-9);
        assert!((t.output.actuation_lead_s - 0.035).abs() < 1e-9);
        assert!((t.aim_sigma_px - 15.0_f64.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn partial_tracking_overrides_reach_the_core() {
        let cfg: FileConfig = serde_yaml::from_str(
            "tracking:
               lock_acquire_confidence: 0.78
               lock_keep_confidence: 0.53
               low_confidence_grace_frames: 6
               confidence_threshold: 0.41
               tracker_match_threshold: 0.36
               tracker_track_threshold: 0.32
               tracker_birth_min_hits: 3
               max_lost_frames: 48
               postprocess: {mad_scale: 2.4, nose_priority_blend: 0.38}",
        )
        .unwrap();
        let t = cfg.tracker_config();
        assert_eq!(
            t.assoc,
            AssocConfig {
                lock_acquire_confidence: 0.78,
                lock_keep_confidence: 0.53,
                low_confidence_grace_frames: 6,
                confidence_threshold: 0.41,
                match_iou: 0.36,
                track_threshold: 0.32,
                birth_min_hits: 3,
                max_lost_frames: 48,
                ..AssocConfig::default()
            }
        );
        assert_eq!(
            t.postprocess,
            PostprocessConfig { mad_scale: 2.4, nose_priority_blend: 0.38, ..PostprocessConfig::default() }
        );
    }

    #[test]
    fn empty_yaml_gives_defaults() {
        let c: FileConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(c.camera.fov, 66.2);
        assert_eq!(c.phone_camera.frame_port, 27183);
        assert_eq!(c.target, Target::Human);
        assert_eq!(c.laser_boresight.pan_offset_deg, 0.0);
        assert_eq!(c.laser_boresight.tilt_offset_deg, 0.0);
    }

    #[test]
    fn inline_laser_boresight_reaches_tracker_config() {
        let c: FileConfig = serde_yaml::from_str(
            "laser_boresight:\n  source: inline\n  pan_offset_deg: -11.25\n  tilt_offset_deg: 2.5\n",
        )
        .unwrap();
        let t = c.tracker_config();
        assert_eq!(t.output.boresight_pan_deg, -11.25);
        assert_eq!(t.output.boresight_tilt_deg, 2.5);
    }
}
