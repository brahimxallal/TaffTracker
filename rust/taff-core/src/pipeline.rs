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
use crate::camera::CameraModel;
use crate::gimbal::{GimbalEstimator, GyroFusionConfig, ServoModelConfig};
use crate::imm::{Imm, ImmConfig, UpdateOutcome};
use crate::one_euro::OneEuro2;
use crate::pose::{aim_point, AimSource, KeypointStabilizer, PoseSchema, PostprocessConfig};
use crate::protocol::{
    build_state_flags, clamp_i16, clamp_u8, StateSource, TrackingPacketV2, QUALITY_FLAG_MANUAL,
    QUALITY_VALUE_MASK,
};
use crate::types::{Detection, FrameTiming};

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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputConfig {
    pub invert_pan: bool,
    pub invert_tilt: bool,
    pub pan_limit_deg: f64,
    pub tilt_limit_deg: f64,
    /// Residual delay from packet send to the servo reaching the command (s).
    pub actuation_lead_s: f64,
    /// Cap on the whole prediction horizon from exposure (s).
    pub lead_max_s: f64,
    /// One Euro on the outgoing angle (deg domain). None = off.
    pub one_euro: Option<(f64, f64, f64)>,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            invert_pan: false,
            invert_tilt: true,
            pan_limit_deg: 110.0,
            tilt_limit_deg: 73.0,
            actuation_lead_s: 0.048,
            lead_max_s: 0.15,
            one_euro: None,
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
    last_seen_ns: Option<i64>,
    search_origin: Option<(i64, f64, f64)>,
    last_cmd: (f64, f64),
    last_confidence: f32,
    auto: AutoController,
    last_auto_ns: Option<i64>,
    /// Box centre minus aim point at the last match (px): the predictor tracks
    /// the aim point, association works on boxes.
    aim_to_box: (f32, f32),
}

impl TrackerCore {
    pub fn new(mut cfg: TrackerConfig, cam: CameraModel) -> Self {
        cfg.imm.r_sigma = cam.pixel_sigma_to_rad(cfg.aim_sigma_px).max(1e-5);
        let euro = cfg.output.one_euro.map(|(m, b, d)| OneEuro2::new(m, b, d));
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
            last_seen_ns: None,
            search_origin: None,
            last_cmd: (0.0, 0.0),
            last_confidence: 0.0,
            auto: AutoController::new(),
            last_auto_ns: None,
            aim_to_box: (0.0, 0.0),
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
        self.assoc = PrimaryTracker::new(self.cfg.assoc, cam.width as f32, cam.height as f32);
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

    /// Image shift (px) caused by gimbal rotation from `t0` to `t1`.
    fn ego_shift(&self, t0: i64, t1: i64) -> (f32, f32) {
        let a = self.gimbal.angle_at(t0);
        let b = self.gimbal.angle_at(t1);
        let (dp, dt) = (b.0 - a.0, b.1 - a.1);
        // Solve J [dx dy] = -[dp dt] with J = inv (small-angle).
        let [ja, jb, jc, jd] = self.cam.inv;
        let det = ja * jd - jb * jc;
        if det.abs() < 1e-18 {
            return (0.0, 0.0);
        }
        let dx = (-jd * dp + jb * dt) / det;
        let dy = (jc * dp - ja * dt) / det;
        (dx as f32, dy as f32)
    }

    /// Desired position in the base frame and the horizon used for lead.
    fn projected_input(
        &self,
        ac: &AutoCtlConfig,
        age_s: f64,
        target: crate::imm::Estimate,
    ) -> (AutoInput, f64) {
        let o = self.cfg.output;
        let tau = self.cfg.servo.tau_s;
        let mut horizon = (age_s + o.actuation_lead_s).min(o.lead_max_s);
        // Limit lead to one servo time constant of travel, including on reversals.
        let speed = target.pan_vel.hypot(target.tilt_vel).to_degrees();
        let max_offset = ac.slew_limit_dps * tau;
        if speed * horizon > max_offset {
            horizon = max_offset / speed;
        }
        // Scale back corrections when the observation is older than the
        // model's response time. Full corrections can amplify servo lag.
        let gain = if age_s > tau { tau / age_s } else { 1.0 };
        let approach = |prev: f64, pos: f64, v: f64| {
            let mut lead = v.to_degrees() * horizon;
            // Suppress velocity noise during a stationary hold.
            if lead.abs() < ac.deadband_deg {
                lead *= lead.abs() / ac.deadband_deg;
            }
            prev + gain * (pos.to_degrees() + lead - prev)
        };
        let input = AutoInput::Projected {
            pan_deg: approach(self.last_cmd.0, target.pan, target.pan_vel),
            tilt_deg: approach(self.last_cmd.1, target.tilt, target.tilt_vel),
        };
        (input, horizon)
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
        let expected = self.imm.predict_at(t_exp).map(|e| {
            let (gp, gt) = self.gimbal.angle_at(t_exp);
            let (u, v) = self.cam.angle_to_pixel(e.pan - gp, e.tilt - gt);
            (u as f32 + self.aim_to_box.0, v as f32 + self.aim_to_box.1)
        });
        let (event, idx) = self.assoc.step_expected(dets, ego, expected);
        let mut imm_outcome = None;
        let mut aim_px = None;
        let mut measured = false;
        let mut confidence = 0.0f32;
        let mut aim_quality = 0.0f32;
        let mut cam_err = None;
        let mut reliable_pose = false;
        let mut horizon = 0.0;
        let mut agility = 0.0;
        let o = self.cfg.output;
        let age_s = (now_ns - t_exp) as f64 * 1e-9;

        if matches!(event, AssocEvent::Dropped | AssocEvent::Idle) && !self.assoc.is_locked() {
            self.stabilizer.reset();
        }
        if let Some(i) = idx {
            let d = &dets[i];
            // Commit the confidence history only if the motion filter accepts this pose.
            let mut stabilizer = self.stabilizer.clone();
            let a = aim_point(d, &self.cfg.schema, Some(&mut stabilizer), &self.cfg.postprocess);
            let (pp, pt) = self.cam.pixel_to_angle(a.x as f64, a.y as f64);
            let (gp, gt) = self.gimbal.angle_at(t_exp);
            let (rp, rt) = self.gimbal.rate_at(t_exp);
            let ts = if self.gimbal.gyro_fresh(t_exp) {
                self.cfg.gimbal_timing_sigma_gyro_s
            } else {
                self.cfg.gimbal_timing_sigma_s
            };
            let extra = ts * rp.hypot(rt);
            let outcome = self.imm.update_with_extra_sigma(t_exp, gp + pp, gt + pt, extra);
            imm_outcome = Some(outcome);
            if outcome != UpdateOutcome::Gated {
                self.stabilizer = stabilizer;
                measured = true;
                self.last_seen_ns = Some(t_exp);
                self.search_origin = None;
                cam_err = Some((pp.to_degrees(), pt.to_degrees()));
                reliable_pose = matches!(a.source, AimSource::Head { high_quality: true })
                    && d.score >= self.cfg.assoc.lock_keep_confidence;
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
        } else if self.imm.is_initialized() {
            self.imm.coast_to(t_exp);
        }

        let unseen_s = self.last_seen_ns.map_or(f64::INFINITY, |t| (t_exp - t) as f64 * 1e-9);
        let locked = self.assoc.is_locked();
        let (phase, source, pan, tilt, vp, vt) = if let Some(ac) = self.cfg.auto_ctl {
            let project = reliable_pose && o.actuation_lead_s > 0.0 && (0.0..o.lead_max_s).contains(&age_s);
            let input = match cam_err {
                Some(_) if project => {
                    let target = self.imm.estimate().expect("accepted observation initializes the IMM");
                    agility = target.agility;
                    let (reference, lead_s) = self.projected_input(&ac, age_s, target);
                    horizon = lead_s;
                    reference
                }
                Some((pan_deg, tilt_deg)) => AutoInput::Measured { pan_deg, tilt_deg },
                None if locked && unseen_s <= self.cfg.hold_time_s => AutoInput::Hold,
                None => AutoInput::Lost,
            };
            self.auto_step(&ac, input, t_exp)
        } else if self.imm.is_initialized()
            && (measured
                || (locked && unseen_s <= self.cfg.hold_time_s)
                || unseen_s <= self.cfg.search.start_after_s)
        {
            horizon = (age_s + o.actuation_lead_s).clamp(0.0, o.lead_max_s);
            let t_target = t_exp + (horizon * 1e9) as i64;
            let e = self.imm.predict_at(t_target).unwrap_or_default();
            agility = e.agility;
            let phase = if measured { Phase::Tracking } else { Phase::Coasting };
            let src = if measured { StateSource::Measurement } else { StateSource::Prediction };
            (
                phase,
                src,
                e.pan.to_degrees(),
                e.tilt.to_degrees(),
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
            self.last_seen_ns = None;
            self.search_origin = None;
        }

        let (mut pan, mut tilt) = (pan, tilt);
        if let Some(f) = &mut self.euro {
            if phase == Phase::Tracking || phase == Phase::Coasting {
                (pan, tilt) = f.filter(pan, tilt, now_ns);
            } else {
                f.reset();
            }
        }
        pan = pan.clamp(-o.pan_limit_deg, o.pan_limit_deg);
        tilt = tilt.clamp(-o.tilt_limit_deg, o.tilt_limit_deg);
        self.last_cmd = (pan, tilt);
        self.gimbal.record_command(
            now_ns,
            pan.to_radians(),
            tilt.to_radians(),
            vp.to_radians(),
            vt.to_radians(),
        );

        let ps = if o.invert_pan { -1.0 } else { 1.0 };
        let ts = if o.invert_tilt { -1.0 } else { 1.0 };
        let target_acquired = matches!(phase, Phase::Tracking | Phase::Coasting) && locked;
        if !measured && target_acquired {
            confidence = self.last_confidence;
        }
        let state = build_state_flags(
            source,
            target_acquired,
            confidence as f64,
            vp.hypot(vt),
            measured
                && (matches!(imm_outcome, Some(UpdateOutcome::Recovered)) || event == AssocEvent::Recovered),
        );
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
        let (t0, cp, ct) = *self.search_origin.get_or_insert_with(|| {
            let e = self.imm.estimate().unwrap_or_default();
            let h = s.prediction_horizon_s.min(0.5);
            (t_ns, (e.pan + e.pan_vel * h).to_degrees(), (e.tilt + e.tilt_vel * h).to_degrees())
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
        TrackingPacketV2 {
            sequence: self.seq,
            timestamp_ms: (now_ns.div_euclid(1_000_000) & 0xFFFF_FFFF) as u32,
            pan: clamp_i16(pan * ps * 100.0),
            tilt: clamp_i16(tilt * ts * 100.0),
            pan_vel: clamp_i16(pan_vel_dps * ps * 100.0),
            tilt_vel: clamp_i16(tilt_vel_dps * ts * 100.0),
            confidence: 0,
            state: build_state_flags(
                StateSource::Measurement,
                false,
                0.0,
                pan_vel_dps.hypot(tilt_vel_dps),
                false,
            ),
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
}
