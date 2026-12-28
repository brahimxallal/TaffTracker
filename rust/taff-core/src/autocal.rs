//! Online camera-to-gimbal self-calibration and 1D epipolar laser auto-boresight.
//!
//! Works for any phone mounted in any orientation (including crooked/rolled phone
//! clamps and unknown lens HFOV/VFOV) without a checkerboard or manual measurements:
//!
//! 1. `OnlineMountCal` observes static-background optical rotation `(-d_bg_pan, -d_bg_tilt)`
//!    in nominal pinhole radians against known gimbal motion `(d_pan, d_tilt)` and runs a
//!    manifold-projected Recursive Least Squares (RLS) estimator on the 3-DOF physical model:
//!
//!    `d_bg_rot = R(roll) * diag(scale_pan, scale_tilt) * d_gimbal`
//!
//!    Its exact analytical inverse `M = diag(1/scale_pan, 1/scale_tilt) * R(-roll)` de-rotates
//!    and re-scales every camera ray into true gimbal pan/tilt axes — even without a laser.
//!    It also detects physical end-stops when commanded outward motion produces negligible
//!    background rotation, preventing `GimbalEstimator` windup.
//!
//! 2. `LaserAutoBoresight` tracks verified red laser spot observations along a learned 1D
//!    epipolar line and smoothly trims residual boresight error to zero on any phone/clamp
//!    offset, rejecting out-of-line background red clutter.

/// Configuration for online background-motion mount calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MountCalConfig {
    /// Enable online 4-DOF roll/skew/scale/polarity/endstop learning.
    pub enabled: bool,
    /// RLS forgetting factor (0.95..0.998).
    pub lambda: f64,
    /// Maximum allowed camera mount roll magnitude (deg).
    pub max_roll_deg: f64,
    /// Maximum allowed mechanical non-orthogonality skew between pan and tilt axes (deg).
    pub max_skew_deg: f64,
    /// Valid range for learned per-axis angular scale relative to nominal pinhole
    /// (accommodates 0.5x ultrawide..2x tele lenses AND 180° vs 270° servo horn throws).
    pub min_scale: f64,
    pub max_scale: f64,
    /// Minimum gimbal step (deg) to trigger a Jacobian update.
    pub min_step_deg: f64,
    /// Maximum gimbal step (deg) accepted in a single interval.
    pub max_step_deg: f64,
    /// Minimum background flow consensus inliers.
    pub min_inliers: u32,
    /// Ignore Jacobian updates for this long after a pan/tilt reversal (avoids backlash bias).
    pub reversal_blank_s: f64,
    /// Consecutive stalled frames past `endstop_check_deg` before tightening a soft limit.
    pub endstop_stall_frames: u32,
    /// Only check for physical end-stops beyond this magnitude (deg).
    pub endstop_check_deg: f64,
    /// Allow automatic servo polarity flip when consecutive frames prove reversed motion.
    pub auto_polarity: bool,
}

impl Default for MountCalConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            lambda: 0.985,
            max_roll_deg: 45.0,
            max_skew_deg: 25.0,
            min_scale: 0.45,
            max_scale: 2.20,
            min_step_deg: 0.35,
            max_step_deg: 18.0,
            min_inliers: 4,
            reversal_blank_s: 0.22,
            endstop_stall_frames: 6,
            endstop_check_deg: 30.0,
            auto_polarity: true,
        }
    }
}

/// Measured static-background rotation between two frames in nominal pinhole radians.
/// Sign convention: if the gimbal pans right (+pan), static background shifts left (-u),
/// so `rot_pan_rad = -du / fx > 0` matches `+d_gimbal_pan`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BackgroundMotion {
    pub t_prev_ns: i64,
    pub t_curr_ns: i64,
    /// Apparent camera rotation inferred from static background (`-du / fx`, `-dv / fy`, rad).
    pub rot_pan_rad: f64,
    pub rot_tilt_rad: f64,
    /// Number of agreeing static background patches.
    pub inliers: u32,
    /// Quality score in `[0, 1]`.
    pub quality: f64,
}

/// Snapshot of online mount calibration state for telemetry/diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MountCalStatus {
    pub roll_deg: f64,
    /// Mechanical non-orthogonality between pan and tilt axes (`theta_tilt - theta_pan`, deg).
    pub skew_deg: f64,
    pub scale_pan: f64,
    pub scale_tilt: f64,
    pub pan_sign: i8,
    pub tilt_sign: i8,
    pub polarity_flips: u32,
    pub updates: u32,
    pub pan_min_deg: f64,
    pub pan_max_deg: f64,
    pub tilt_min_deg: f64,
    pub tilt_max_deg: f64,
}

#[derive(Clone, Debug)]
pub struct OnlineMountCal {
    cfg: MountCalConfig,
    /// Raw 2x2 RLS estimate W where d_bg_rot ~= W * d_gimbal.
    w: [[f64; 2]; 2],
    /// Shared 2x2 inverse covariance P for RLS.
    p: [[f64; 2]; 2],
    /// 4-DOF non-orthogonal signed physical parameters:
    /// col 0 = pan_sign * scale_pan * [cos(theta_pan), sin(theta_pan)]^T
    /// col 1 = tilt_sign * scale_tilt * [-sin(theta_tilt), cos(theta_tilt)]^T
    theta_pan_rad: f64,
    theta_tilt_rad: f64,
    scale_pan: f64,
    scale_tilt: f64,
    pan_sign: i8,
    tilt_sign: i8,
    /// Precomputed forward physical Jacobian `fwd = W_proj` and exact inverse `inv = fwd^{-1}`.
    fwd: [[f64; 2]; 2],
    inv: [[f64; 2]; 2],
    updates: u32,
    pan_updates: u32,
    tilt_updates: u32,
    /// Confirmed positive-alignment updates per axis (prevents transient lag reversals
    /// from ever falsely flipping an already-verified servo polarity).
    pos_confirmed: (u32, u32),
    /// Consecutive frames, cumulative duration (s), and cumulative opposite travel (deg)
    /// proving opposite-sign pan/tilt physical motion (frame-rate independent auto-flip).
    neg_votes: (u32, u32),
    neg_span_s: (f64, f64),
    neg_travel_deg: (f64, f64),
    polarity_flips: u32,
    prev_sign: (i8, i8),
    last_reversal_ns: (i64, i64),
    /// Learned asymmetric physical end-stops (deg, internal frame).
    pan_min_deg: f64,
    pan_max_deg: f64,
    tilt_min_deg: f64,
    tilt_max_deg: f64,
    stall_counts: [u32; 4], // [pan_min, pan_max, tilt_min, tilt_max] (video frames)
    /// Continuous outward IMU stall start timestamps (ns) per limit; `None` when not stalled.
    imu_stall_since_ns: [Option<i64>; 4],
    /// Live 3D gravity-derived clamp roll prior (rad) from `PhoneImuCal`; guards against
    /// blank-wall / stationary-barrel aperture outliers ripping roll 25-30 deg away from gravity.
    gravity_roll_rad: Option<f64>,
    /// Unidirectional displacement accumulator for stick-slip-immune RLS scale/roll updates:
    /// sums consecutive same-direction frames (including stuck MG996R frames) up to >= 2.8 deg
    /// so rejecting 0-motion stuck frames can never selection-bias `scale_pan` upward.
    acc_t0_ns: i64,
    acc_t1_ns: i64,
    acc_dp_rad: f64,
    acc_dt_rad: f64,
    acc_rot_p: f64,
    acc_rot_t: f64,
    acc_q_sum: f64,
    acc_n: u32,
}

impl OnlineMountCal {
    pub fn new(
        cfg: MountCalConfig,
        pan_min_deg: f64,
        pan_max_deg: f64,
        tilt_min_deg: f64,
        tilt_max_deg: f64,
    ) -> Self {
        Self {
            cfg,
            w: [[1.0, 0.0], [0.0, 1.0]],
            p: [[0.06, 0.0], [0.0, 0.06]],
            theta_pan_rad: 0.0,
            theta_tilt_rad: 0.0,
            scale_pan: 1.0,
            scale_tilt: 1.0,
            pan_sign: 1,
            tilt_sign: 1,
            fwd: [[1.0, 0.0], [0.0, 1.0]],
            inv: [[1.0, 0.0], [0.0, 1.0]],
            updates: 0,
            pan_updates: 0,
            tilt_updates: 0,
            pos_confirmed: (0, 0),
            neg_votes: (0, 0),
            neg_span_s: (0.0, 0.0),
            neg_travel_deg: (0.0, 0.0),
            polarity_flips: 0,
            prev_sign: (0, 0),
            last_reversal_ns: (i64::MIN / 4, i64::MIN / 4),
            pan_min_deg,
            pan_max_deg,
            tilt_min_deg,
            tilt_max_deg,
            stall_counts: [0; 4],
            imu_stall_since_ns: [None; 4],
            gravity_roll_rad: None,
            acc_t0_ns: 0,
            acc_t1_ns: 0,
            acc_dp_rad: 0.0,
            acc_dt_rad: 0.0,
            acc_rot_p: 0.0,
            acc_rot_t: 0.0,
            acc_q_sum: 0.0,
            acc_n: 0,
        }
    }

    fn clear_acc(&mut self) {
        self.acc_n = 0;
        self.acc_dp_rad = 0.0;
        self.acc_dt_rad = 0.0;
        self.acc_rot_p = 0.0;
        self.acc_rot_t = 0.0;
        self.acc_q_sum = 0.0;
    }

    fn rebuild_matrices(&mut self) {
        let (sp, cp) = self.theta_pan_rad.sin_cos();
        let (st, ct) = self.theta_tilt_rad.sin_cos();
        let kp = f64::from(self.pan_sign) * self.scale_pan;
        let kt = f64::from(self.tilt_sign) * self.scale_tilt;
        let a = kp * cp;
        let b = -kt * st;
        let c = kp * sp;
        let d = kt * ct;
        self.fwd = [[a, b], [c, d]];
        let det = a * d - b * c;
        if det.abs() > 1e-6 {
            let inv_det = 1.0 / det;
            self.inv = [[d * inv_det, -b * inv_det], [-c * inv_det, a * inv_det]];
        }
    }

    /// Map a nominal pinhole ray `(pp_nom, pt_nom)` (rad) into true servo-command
    /// pan/tilt angles (rad), correcting crooked mount roll, bent non-orthogonal servo
    /// brackets, reversed servo polarity, and unknown phone HFOV/VFOV or horn scale.
    #[inline]
    pub fn correct_ray(&self, pp_nom: f64, pt_nom: f64) -> (f64, f64) {
        (self.inv[0][0] * pp_nom + self.inv[0][1] * pt_nom, self.inv[1][0] * pp_nom + self.inv[1][1] * pt_nom)
    }

    /// Inverse of `correct_ray`: map servo-command angles `(pp, pt)` back to nominal pinhole ray.
    #[inline]
    pub fn gimbal_to_nominal_ray(&self, pp: f64, pt: f64) -> (f64, f64) {
        (self.fwd[0][0] * pp + self.fwd[0][1] * pt, self.fwd[1][0] * pp + self.fwd[1][1] * pt)
    }

    /// Learned (or initial) asymmetric mechanical bounds `(pan_min, pan_max, tilt_min, tilt_max)` in deg.
    #[inline]
    pub fn limits_deg(&self) -> (f64, f64, f64, f64) {
        (self.pan_min_deg, self.pan_max_deg, self.tilt_min_deg, self.tilt_max_deg)
    }

    pub fn polarity_flips(&self) -> u32 {
        self.polarity_flips
    }

    pub fn status(&self) -> MountCalStatus {
        let roll_rad = 0.5 * (self.theta_pan_rad + self.theta_tilt_rad);
        let skew_rad = self.theta_tilt_rad - self.theta_pan_rad;
        MountCalStatus {
            roll_deg: roll_rad.to_degrees(),
            skew_deg: skew_rad.to_degrees(),
            scale_pan: self.scale_pan,
            scale_tilt: self.scale_tilt,
            pan_sign: self.pan_sign,
            tilt_sign: self.tilt_sign,
            polarity_flips: self.polarity_flips,
            updates: self.updates,
            pan_min_deg: self.pan_min_deg,
            pan_max_deg: self.pan_max_deg,
            tilt_min_deg: self.tilt_min_deg,
            tilt_max_deg: self.tilt_max_deg,
        }
    }

    /// Seed initial camera roll from 3D phone gravity (`PhoneImuCal`) before the first
    /// static-background optical-flow update (`updates == 0`), giving instant Frame-1
    /// crooked-clamp alignment even on featureless walls. Leaves RLS covariance `P` open
    /// so optical flow takes clean ownership of scale, skew, and polarity once motion begins.
    pub fn seed_gravity_roll(&mut self, roll_deg: f64) {
        if !self.cfg.enabled || !roll_deg.is_finite() {
            return;
        }
        let max_r = self.cfg.max_roll_deg.to_radians();
        let target = roll_deg.to_radians().clamp(-max_r, max_r);
        self.gravity_roll_rad = Some(match self.gravity_roll_rad {
            Some(prev) => prev + 0.20 * (target - prev),
            None => target,
        });
        if self.updates > 0 {
            return;
        }
        self.theta_pan_rad += 0.5 * (target - self.theta_pan_rad);
        self.theta_tilt_rad = self.theta_pan_rad;
        self.rebuild_matrices();
        self.w = self.fwd;
    }

    /// Observe live IMU stall (works even on a blank white wall with zero optical flow)
    /// to tighten mechanical end-stops at any angle (`>= 15 deg`) if a horn was remounted
    /// off-center. Uses wall-clock duration (`>= max(350 ms, 2.2 * plant_lag_s)`) so normal
    /// servo dead-time can never false-trigger a soft limit clamp.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_imu_stall(
        &mut self,
        t_ns: i64,
        plant_lag_s: f64,
        cmd_pan_dps: f64,
        cmd_tilt_dps: f64,
        gyro_pan_dps: f64,
        gyro_tilt_dps: f64,
        pan_deg: f64,
        tilt_deg: f64,
    ) {
        if !self.cfg.enabled {
            return;
        }
        let chk = self.cfg.endstop_check_deg.min(15.0);
        let hold_ns = ((plant_lag_s * 2.2).clamp(0.35, 0.70) * 1e9) as i64;
        let check_axis = |pos: f64,
                          cmd_v: f64,
                          gyro_v: f64,
                          min_lim: &mut f64,
                          max_lim: &mut f64,
                          s_min: &mut Option<i64>,
                          s_max: &mut Option<i64>| {
            if pos > chk && cmd_v > 22.0 && gyro_v < 0.12 * cmd_v {
                let start = *s_max.get_or_insert(t_ns);
                if t_ns.saturating_sub(start) >= hold_ns {
                    *max_lim = (*max_lim).min((pos - 1.5).max(chk));
                    *s_max = None;
                }
            } else {
                *s_max = None;
            }
            if pos < -chk && cmd_v < -22.0 && gyro_v > 0.12 * cmd_v {
                let start = *s_min.get_or_insert(t_ns);
                if t_ns.saturating_sub(start) >= hold_ns {
                    *min_lim = (*min_lim).max((pos + 1.5).min(-chk));
                    *s_min = None;
                }
            } else {
                *s_min = None;
            }
        };
        let [mut s0, mut s1, mut s2, mut s3] = self.imu_stall_since_ns;
        check_axis(
            pan_deg,
            cmd_pan_dps,
            gyro_pan_dps,
            &mut self.pan_min_deg,
            &mut self.pan_max_deg,
            &mut s0,
            &mut s1,
        );
        check_axis(
            tilt_deg,
            cmd_tilt_dps,
            gyro_tilt_dps,
            &mut self.tilt_min_deg,
            &mut self.tilt_max_deg,
            &mut s2,
            &mut s3,
        );
        self.imu_stall_since_ns = [s0, s1, s2, s3];
    }

    /// Ingest one static-background motion measurement paired with the gimbal's estimated
    /// motion `(d_pan_rad, d_tilt_rad)` and absolute pose `(pan_deg, tilt_deg)` at `t_curr_ns`.
    /// Returns `true` if an automatic servo polarity flip occurred on this frame.
    pub fn observe(
        &mut self,
        bg: BackgroundMotion,
        d_pan_rad: f64,
        d_tilt_rad: f64,
        pan_deg: f64,
        tilt_deg: f64,
    ) -> bool {
        if !self.cfg.enabled || bg.inliers < self.cfg.min_inliers || bg.quality < 0.4 {
            return false;
        }
        if !d_pan_rad.is_finite()
            || !d_tilt_rad.is_finite()
            || !bg.rot_pan_rad.is_finite()
            || !bg.rot_tilt_rad.is_finite()
        {
            return false;
        }
        let dp_deg = d_pan_rad.to_degrees();
        let dt_deg = d_tilt_rad.to_degrees();

        // Track axis reversals so backlash-contaminated frames never skew focal/roll calibration.
        let blank_ns = (self.cfg.reversal_blank_s * 1e9) as i64;
        if dp_deg.abs() > 0.35 {
            let s = if dp_deg > 0.0 { 1 } else { -1 };
            if self.prev_sign.0 != 0 && s != self.prev_sign.0 {
                self.last_reversal_ns.0 = bg.t_curr_ns;
            }
            self.prev_sign.0 = s;
        }
        if dt_deg.abs() > 0.35 {
            let s = if dt_deg > 0.0 { 1 } else { -1 };
            if self.prev_sign.1 != 0 && s != self.prev_sign.1 {
                self.last_reversal_ns.1 = bg.t_curr_ns;
            }
            self.prev_sign.1 = s;
        }

        // Check for physical mechanical end-stop stall before rejecting near-limit Jacobian updates.
        self.check_endstop(dp_deg, dt_deg, pan_deg, tilt_deg, bg);

        let rev_pan = bg.t_curr_ns.saturating_sub(self.last_reversal_ns.0) < blank_ns;
        let rev_tilt = bg.t_curr_ns.saturating_sub(self.last_reversal_ns.1) < blank_ns;
        let near_stop = pan_deg <= self.pan_min_deg + 4.0
            || pan_deg >= self.pan_max_deg - 4.0
            || tilt_deg <= self.tilt_min_deg + 4.0
            || tilt_deg >= self.tilt_max_deg - 4.0;
        if near_stop {
            self.clear_acc();
            return false;
        }

        let step_deg = dp_deg.hypot(dt_deg);
        if step_deg > self.cfg.max_step_deg {
            self.clear_acc();
            return false;
        }
        if (dp_deg.abs() > 0.3 && rev_pan) || (dt_deg.abs() > 0.3 && rev_tilt) {
            self.clear_acc();
            return false;
        }
        if step_deg < self.cfg.min_step_deg {
            if self.acc_n > 0 && bg.t_prev_ns.saturating_sub(self.acc_t1_ns) > 80_000_000 {
                self.clear_acc();
            }
            return false;
        }

        // Fast per-frame servo polarity discovery on genuinely moving frames:
        // if a servo was mounted/wired backwards, sustained dominant-axis opposite rotation
        // across >= 95 ms (unconfirmed) or >= 380 ms (confirmed) immediately flips polarity.
        let raw_obs_rad = bg.rot_pan_rad.hypot(bg.rot_tilt_rad);
        let raw_step_rad = d_pan_rad.hypot(d_tilt_rad);
        if step_deg >= self.cfg.min_step_deg
            && raw_obs_rad >= (0.35 * raw_step_rad).max(0.25f64.to_radians())
        {
            let sp_s = f64::from(self.pan_sign) * d_pan_rad;
            let st_s = f64::from(self.tilt_sign) * d_tilt_rad;
            let cos_raw = (bg.rot_pan_rad * sp_s + bg.rot_tilt_rad * st_s) / (raw_obs_rad * raw_step_rad);
            if self.cfg.auto_polarity && cos_raw < -0.60 {
                let pan_dom = dp_deg.abs() > (1.8 * dt_deg.abs()).max(0.6);
                let tilt_dom = dt_deg.abs() > (1.8 * dp_deg.abs()).max(0.6);
                let dt_frame_s = ((bg.t_curr_ns - bg.t_prev_ns) as f64 * 1e-9).clamp(0.005, 0.12);
                // Require sustained opposite rotation (>= 160 ms, >= 5 frames, >= 3.8 deg when
                // unconfirmed; >= 420 ms, >= 9.0 deg once confirmed) so 100 ms backlash/lag or
                // brief foreground glitches can never false-flip servo polarity (Take 19 fix),
                // while a genuinely backwards servo still flips cleanly before exiting FOV.
                let (need_n_p, need_s_p, need_deg_p) =
                    if self.pos_confirmed.0 == 0 { (5, 0.16, 3.8) } else { (14, 0.42, 9.0) };
                let (need_n_t, need_s_t, need_deg_t) =
                    if self.pos_confirmed.1 == 0 { (5, 0.16, 3.8) } else { (14, 0.42, 9.0) };
                if pan_dom {
                    self.neg_votes.0 += 1;
                    self.neg_span_s.0 += dt_frame_s;
                    self.neg_travel_deg.0 += dp_deg.abs();
                    self.neg_votes.1 = 0;
                    self.neg_span_s.1 = 0.0;
                    self.neg_travel_deg.1 = 0.0;
                    if self.neg_votes.0 >= need_n_p
                        && self.neg_span_s.0 >= need_s_p
                        && self.neg_travel_deg.0 >= need_deg_p
                    {
                        self.pan_sign = -self.pan_sign;
                        self.neg_votes = (0, 0);
                        self.neg_span_s = (0.0, 0.0);
                        self.neg_travel_deg = (0.0, 0.0);
                        self.pos_confirmed.0 = 0;
                        self.polarity_flips = self.polarity_flips.saturating_add(1);
                        self.clear_acc();
                        self.rebuild_matrices();
                        self.w[0][0] = self.fwd[0][0];
                        self.w[1][0] = self.fwd[1][0];
                        self.p[0][0] = 0.08;
                        self.p[0][1] = 0.0;
                        self.p[1][0] = 0.0;
                        return true;
                    }
                } else if tilt_dom {
                    self.neg_votes.1 += 1;
                    self.neg_span_s.1 += dt_frame_s;
                    self.neg_travel_deg.1 += dt_deg.abs();
                    self.neg_votes.0 = 0;
                    self.neg_span_s.0 = 0.0;
                    self.neg_travel_deg.0 = 0.0;
                    if self.neg_votes.1 >= need_n_t
                        && self.neg_span_s.1 >= need_s_t
                        && self.neg_travel_deg.1 >= need_deg_t
                    {
                        self.tilt_sign = -self.tilt_sign;
                        self.neg_votes = (0, 0);
                        self.neg_span_s = (0.0, 0.0);
                        self.neg_travel_deg = (0.0, 0.0);
                        self.pos_confirmed.1 = 0;
                        self.polarity_flips = self.polarity_flips.saturating_add(1);
                        self.clear_acc();
                        self.rebuild_matrices();
                        self.w[0][1] = self.fwd[0][1];
                        self.w[1][1] = self.fwd[1][1];
                        self.p[1][1] = 0.08;
                        self.p[0][1] = 0.0;
                        self.p[1][0] = 0.0;
                        return true;
                    }
                }
                self.clear_acc();
                return false;
            }
            self.neg_votes = (0, 0);
            self.neg_span_s = (0.0, 0.0);
            self.neg_travel_deg = (0.0, 0.0);
        }

        // Accumulate consecutive unidirectional frames (including mid-sweep 0-motion stuck
        // MG996R frames) into a clean macro-displacement (>= 1.6 deg or >= 65 ms with >= 0.9 deg)
        // so analog servo stick-slip never selection-biases scale upward. Skip un-engaged
        // leading dead-play frames right after a reversal so heavy gear backlash never pulls scale down.
        let frame_moving = raw_obs_rad >= (0.35 * raw_step_rad).max(0.18f64.to_radians());
        if self.acc_n == 0 && !frame_moving {
            let play_grace_ns = blank_ns + 140_000_000;
            let in_play_p = dp_deg.abs() > 0.3 && bg.t_curr_ns.saturating_sub(self.last_reversal_ns.0) < play_grace_ns;
            let in_play_t = dt_deg.abs() > 0.3 && bg.t_curr_ns.saturating_sub(self.last_reversal_ns.1) < play_grace_ns;
            if in_play_p || in_play_t {
                return false;
            }
        }
        if self.acc_n > 0 {
            let gap_ns = bg.t_prev_ns.saturating_sub(self.acc_t1_ns);
            let same_dir = self.acc_dp_rad * d_pan_rad + self.acc_dt_rad * d_tilt_rad >= 0.0;
            if !(-20_000_000..=80_000_000).contains(&gap_ns) || !same_dir {
                self.clear_acc();
            }
        }
        if self.acc_n == 0 {
            self.acc_t0_ns = bg.t_prev_ns;
        }
        self.acc_t1_ns = bg.t_curr_ns;
        self.acc_dp_rad += d_pan_rad;
        self.acc_dt_rad += d_tilt_rad;
        self.acc_rot_p += bg.rot_pan_rad;
        self.acc_rot_t += bg.rot_tilt_rad;
        self.acc_q_sum += bg.quality;
        self.acc_n = self.acc_n.saturating_add(1);

        let acc_step_rad = self.acc_dp_rad.hypot(self.acc_dt_rad);
        let acc_step_deg = acc_step_rad.to_degrees();
        let acc_span_s = ((self.acc_t1_ns - self.acc_t0_ns) as f64 * 1e-9).max(0.0);
        // Smooth moving frames flush immediately (zero covariance/lag distortion); stuck
        // analog-servo frames (`!frame_moving`) carry over into the next breakaway moving
        // frame so stick-slip averages to exact 1.00x instead of selection-biasing upward!
        if acc_step_deg < self.cfg.min_step_deg || (!frame_moving && acc_step_deg < 5.0) {
            return false;
        }

        let d_pan_rad = self.acc_dp_rad;
        let d_tilt_rad = self.acc_dt_rad;
        let rot_pan_rad = self.acc_rot_p;
        let rot_tilt_rad = self.acc_rot_t;
        let dp_deg = d_pan_rad.to_degrees();
        let dt_deg = d_tilt_rad.to_degrees();
        let step_rad = acc_step_rad;
        let step_deg = acc_step_deg;
        let flush_n = self.acc_n.clamp(1, 4);
        let q_avg = (self.acc_q_sum / f64::from(self.acc_n)).clamp(0.4, 1.0);
        let dt_frame_s = acc_span_s.clamp(0.005, 0.35);
        self.clear_acc();

        // Guard against genuinely unpowered/stalled servo over the full macro-displacement.
        let obs_rad = rot_pan_rad.hypot(rot_tilt_rad);
        if obs_rad < (0.35 * step_rad).max(0.25f64.to_radians()) {
            return false;
        }

        let sp_s = f64::from(self.pan_sign) * d_pan_rad;
        let st_s = f64::from(self.tilt_sign) * d_tilt_rad;
        let cos_align = (rot_pan_rad * sp_s + rot_tilt_rad * st_s) / (obs_rad * step_rad);
        if cos_align < 0.50 {
            return false;
        }

        // When 3D phone gravity already defines the sensor horizon, reject blank-wall or
        // stationary-barrel diagonal-edge aperture outliers (>25 deg off gravity direction)
        // before multi-axis skew has converged.
        if let Some(gr) = self.gravity_roll_rad {
            if self.pan_updates < 8 && self.tilt_updates < 8 {
                let (sg, cg) = gr.sin_cos();
                let exp_p = cg * sp_s - sg * st_s;
                let exp_t = sg * sp_s + cg * st_s;
                let cos_grav = (rot_pan_rad * exp_p + rot_tilt_rad * exp_t) / (obs_rad * step_rad);
                if cos_grav < 0.90 {
                    return false;
                }
            }
        }

        // Reject gross foreground/blur outliers against the current model prediction.
        let pred_p = self.w[0][0] * d_pan_rad + self.w[0][1] * d_tilt_rad;
        let pred_t = self.w[1][0] * d_pan_rad + self.w[1][1] * d_tilt_rad;
        let err_p = rot_pan_rad - pred_p;
        let err_t = rot_tilt_rad - pred_t;
        let err_deg = err_p.hypot(err_t).to_degrees();
        // Allow wider scale innovation right after a polarity flip or large clean sweep,
        // while keeping strict outlier gating on normal tracking frames.
        let err_gate = if self.polarity_flips > 0 && self.updates < 10 && cos_align > 0.85 {
            (1.20 * step_deg).max(3.5)
        } else {
            (0.65 * step_deg).max(2.5)
        };
        if err_deg > err_gate {
            return false;
        }

        // Selective / directional forgetting RLS for W (2x2) where y = W * x (Kulhavy 1987):
        // ONLY apply forgetting to an axis when that axis is genuinely excited (`>= 0.35 deg`),
        // eliminating orthogonal-axis covariance windup.
        let exc_thresh = (0.35 * f64::from(flush_n)).min(0.35 * 2.0);
        let pan_exc = dp_deg.abs() >= exc_thresh;
        let tilt_exc = dt_deg.abs() >= exc_thresh;
        let settled = self.pan_updates >= 20 && self.tilt_updates >= 20;
        let axis_lambda = if settled { self.cfg.lambda.max(0.992) } else { self.cfg.lambda };
        let x = [d_pan_rad, d_tilt_rad];
        let px = [self.p[0][0] * x[0] + self.p[0][1] * x[1], self.p[1][0] * x[0] + self.p[1][1] * x[1]];
        let r_var = (0.35f64.to_radians()).powi(2) / q_avg;
        let denom = axis_lambda * r_var + x[0] * px[0] + x[1] * px[1];
        if denom <= 1e-12 {
            return false;
        }
        let k = [px[0] / denom, px[1] / denom];
        self.w[0][0] += k[0] * err_p;
        self.w[0][1] += k[1] * err_p;
        self.w[1][0] += k[0] * err_t;
        self.w[1][1] += k[1] * err_t;

        // Directional covariance update preserves positive-definiteness without unexcited windup.
        let xp = [x[0] * self.p[0][0] + x[1] * self.p[1][0], x[0] * self.p[0][1] + x[1] * self.p[1][1]];
        let inv_l0 = if pan_exc { 1.0 / axis_lambda } else { 1.0 };
        let inv_l1 = if tilt_exc { 1.0 / axis_lambda } else { 1.0 };
        let inv_l01 = (inv_l0 * inv_l1).sqrt();
        self.p[0][0] = (self.p[0][0] - k[0] * xp[0]) * inv_l0;
        self.p[1][1] = (self.p[1][1] - k[1] * xp[1]) * inv_l1;
        let off = 0.5 * ((self.p[0][1] - k[0] * xp[1]) + (self.p[1][0] - k[1] * xp[0])) * inv_l01;
        self.p[0][0] = self.p[0][0].clamp(1e-4, 0.25);
        self.p[1][1] = self.p[1][1].clamp(1e-4, 0.25);
        let max_off = 0.8 * (self.p[0][0] * self.p[1][1]).sqrt();
        let off_c = off.clamp(-max_off, max_off);
        self.p[0][1] = off_c;
        self.p[1][0] = off_c;

        let excited_pan = pan_exc;
        let excited_tilt = tilt_exc;
        // Frame-rate-invariant pure single-axis detector (>= 18 dps, >= 0.55 deg, <28% cross-axis)
        // so 50-60 fps smooth sweeps unlock 4-DOF non-orthogonal bracket skew cleanly while
        // noisy cross-coupled tilt slop stays safely orthogonal.
        let pan_rate_dps = dp_deg.abs() / dt_frame_s;
        let tilt_rate_dps = dt_deg.abs() / dt_frame_s;
        let pure_pan = dp_deg.abs() >= 0.55 && pan_rate_dps >= 18.0 && dt_deg.abs() <= 0.28 * dp_deg.abs();
        let pure_tilt = dt_deg.abs() >= 0.55 && tilt_rate_dps >= 18.0 && dp_deg.abs() <= 0.28 * dt_deg.abs();
        self.updates = self.updates.saturating_add(1);
        if excited_pan {
            self.pos_confirmed.0 = self.pos_confirmed.0.saturating_add(1);
        }
        if excited_tilt {
            self.pos_confirmed.1 = self.pos_confirmed.1.saturating_add(1);
        }
        if pure_pan {
            self.pan_updates = self.pan_updates.saturating_add(flush_n);
        }
        if pure_tilt {
            self.tilt_updates = self.tilt_updates.saturating_add(flush_n);
        }
        self.project_manifold(excited_pan, excited_tilt, flush_n);
        false
    }

    fn check_endstop(&mut self, dp_deg: f64, dt_deg: f64, pan_deg: f64, tilt_deg: f64, bg: BackgroundMotion) {
        let chk = self.cfg.endstop_check_deg;
        let obs_deg = bg.rot_pan_rad.hypot(bg.rot_tilt_rad).to_degrees();
        // Pan max (moving positive past +chk)
        if pan_deg > chk && dp_deg > 0.8 {
            let expected = dp_deg.abs() * self.scale_pan;
            if obs_deg < 0.25 * expected {
                self.stall_counts[1] += 1;
                if self.stall_counts[1] >= self.cfg.endstop_stall_frames {
                    self.pan_max_deg = self.pan_max_deg.min((pan_deg - 1.5).max(chk));
                    self.stall_counts[1] = 0;
                }
            } else {
                self.stall_counts[1] = 0;
            }
        } else {
            self.stall_counts[1] = 0;
        }
        // Pan min (moving negative past -chk)
        if pan_deg < -chk && dp_deg < -0.8 {
            let expected = dp_deg.abs() * self.scale_pan;
            if obs_deg < 0.25 * expected {
                self.stall_counts[0] += 1;
                if self.stall_counts[0] >= self.cfg.endstop_stall_frames {
                    self.pan_min_deg = self.pan_min_deg.max((pan_deg + 1.5).min(-chk));
                    self.stall_counts[0] = 0;
                }
            } else {
                self.stall_counts[0] = 0;
            }
        } else {
            self.stall_counts[0] = 0;
        }
        // Tilt max (moving positive past +chk)
        if tilt_deg > chk && dt_deg > 0.8 {
            let expected = dt_deg.abs() * self.scale_tilt;
            if obs_deg < 0.25 * expected {
                self.stall_counts[3] += 1;
                if self.stall_counts[3] >= self.cfg.endstop_stall_frames {
                    self.tilt_max_deg = self.tilt_max_deg.min((tilt_deg - 1.5).max(chk));
                    self.stall_counts[3] = 0;
                }
            } else {
                self.stall_counts[3] = 0;
            }
        } else {
            self.stall_counts[3] = 0;
        }
        // Tilt min (moving negative past -chk)
        if tilt_deg < -chk && dt_deg < -0.8 {
            let expected = dt_deg.abs() * self.scale_tilt;
            if obs_deg < 0.25 * expected {
                self.stall_counts[2] += 1;
                if self.stall_counts[2] >= self.cfg.endstop_stall_frames {
                    self.tilt_min_deg = self.tilt_min_deg.max((tilt_deg + 1.5).min(-chk));
                    self.stall_counts[2] = 0;
                }
            } else {
                self.stall_counts[2] = 0;
            }
        } else {
            self.stall_counts[2] = 0;
        }
    }

    /// Project the unconstrained 2x2 RLS estimate `w` onto the well-conditioned 4-DOF
    /// non-orthogonal signed physical manifold:
    ///   col 0 = pan_sign * scale_pan * [cos(theta_pan), sin(theta_pan)]^T
    ///   col 1 = tilt_sign * scale_tilt * [-sin(theta_tilt), cos(theta_tilt)]^T
    /// Stays strictly orthogonal (zero skew) until BOTH pan and tilt have received >= 8
    /// clean pure-axis sweeps each, preventing noisy cross-coupled tilt slop from inducing
    /// phantom bracket skew while still recovering genuine bent brackets cleanly.
    fn project_manifold(&mut self, excited_pan: bool, excited_tilt: bool, flush_n: u32) {
        let sp_sgn = f64::from(self.pan_sign);
        let st_sgn = f64::from(self.tilt_sign);
        let c0_norm = self.w[0][0].hypot(self.w[1][0]);
        let c1_norm = self.w[0][1].hypot(self.w[1][1]);
        let phi_p = (sp_sgn * self.w[1][0]).atan2(sp_sgn * self.w[0][0]);
        let phi_t = (-st_sgn * self.w[0][1]).atan2(st_sgn * self.w[1][1]);

        let max_r = self.cfg.max_roll_deg.to_radians();
        let max_skew = self.cfg.max_skew_deg.to_radians();
        let _ = flush_n;
        let alpha_3dof = 0.35;
        let alpha_4dof = 0.30;

        if self.pan_updates >= 8 && self.tilt_updates >= 8 {
            // Both axes have clean pure-axis evidence: unlock full 4-DOF non-orthogonal skew.
            let tp = phi_p.clamp(-max_r, max_r);
            let tt = phi_t.clamp(-max_r, max_r);
            self.theta_pan_rad += alpha_4dof * (tp - self.theta_pan_rad);
            self.theta_tilt_rad += alpha_4dof * (tt - self.theta_tilt_rad);
            let skew = (self.theta_tilt_rad - self.theta_pan_rad).clamp(-max_skew, max_skew);
            let mut mid = 0.5 * (self.theta_pan_rad + self.theta_tilt_rad);
            if let Some(gr) = self.gravity_roll_rad {
                let trust = 10.0f64.to_radians() + 0.5 * skew.abs();
                mid = mid.clamp(gr - trust, gr + trust);
            }
            self.theta_pan_rad = (mid - 0.5 * skew).clamp(-max_r, max_r);
            self.theta_tilt_rad = (mid + 0.5 * skew).clamp(-max_r, max_r);
        } else {
            // Orthogonal 3-DOF mode using only currently excited axis(es).
            let raw_phi = match (excited_pan, excited_tilt) {
                (true, true) => {
                    let s = c0_norm * phi_p.sin() + c1_norm * phi_t.sin();
                    let c = c0_norm * phi_p.cos() + c1_norm * phi_t.cos();
                    s.atan2(c)
                }
                (true, false) => phi_p,
                (false, true) => phi_t,
                (false, false) => 0.5 * (self.theta_pan_rad + self.theta_tilt_rad),
            };
            let mut target_phi = raw_phi.clamp(-max_r, max_r);
            if let Some(gr) = self.gravity_roll_rad {
                let trust = 10.0f64.to_radians();
                target_phi = target_phi.clamp(gr - trust, gr + trust);
            }
            let cur_roll = 0.5 * (self.theta_pan_rad + self.theta_tilt_rad);
            let next_roll = cur_roll + alpha_3dof * (target_phi - cur_roll);
            self.theta_pan_rad = next_roll;
            self.theta_tilt_rad = next_roll;
        }

        if excited_pan {
            let sp = c0_norm.clamp(self.cfg.min_scale, self.cfg.max_scale);
            self.scale_pan += alpha_3dof * (sp - self.scale_pan);
        }
        if excited_tilt {
            let st = c1_norm.clamp(self.cfg.min_scale, self.cfg.max_scale);
            self.scale_tilt += alpha_3dof * (st - self.scale_tilt);
        }

        self.rebuild_matrices();
        // Tether excited columns (and any uninitialized column with < 8 pure updates) to `fwd`,
        // while preserving an already-converged axis column while the orthogonal axis warms up.
        if excited_pan || self.pan_updates < 8 {
            self.w[0][0] = 0.85 * self.w[0][0] + 0.15 * self.fwd[0][0];
            self.w[1][0] = 0.85 * self.w[1][0] + 0.15 * self.fwd[1][0];
        }
        if excited_tilt || self.tilt_updates < 8 {
            self.w[0][1] = 0.85 * self.w[0][1] + 0.15 * self.fwd[0][1];
            self.w[1][1] = 0.85 * self.w[1][1] + 0.15 * self.fwd[1][1];
        }
    }
}

/// Configuration for online 1D epipolar laser-dot closed-loop boresight trimming.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaserTrimConfig {
    pub enabled: bool,
    /// Maximum allowed residual trim per axis (deg).
    pub max_trim_deg: f64,
    /// Maximum discrepancy from current expected boresight to accept a red hotspot (deg).
    pub max_accept_err_deg: f64,
    /// Maximum perpendicular distance from learned 1D epipolar line once fitted (deg).
    pub epipolar_tol_deg: f64,
    /// EMA learning rate per valid laser frame.
    pub alpha: f64,
    /// Ignore tiny sub-deadband residuals (deg) to prevent stationary jitter.
    pub deadband_deg: f64,
}

impl Default for LaserTrimConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_trim_deg: 8.0,
            max_accept_err_deg: 8.0,
            epipolar_tol_deg: 1.5,
            alpha: 0.14,
            deadband_deg: 0.12,
        }
    }
}

/// Online 1D epipolar laser-dot closed-loop boresight trimmer.
///
/// Whenever the red laser dot is detected at gimbal-aligned camera angle `(laser_pan_deg,
/// laser_tilt_deg)` while the host's current total boresight is `(cur_bs_pan, cur_bs_tilt)`,
/// the optical residual is `err = (-laser_pan - cur_bs_pan, -laser_tilt - cur_bs_tilt)`.
/// Driving `trim += alpha * err` pulls the actual red laser spot directly onto the target
/// aimpoint on any phone/mount offset, while fitting the rigid 1D epipolar line rejects
/// background red clutter.
#[derive(Clone, Debug)]
pub struct LaserAutoBoresight {
    cfg: LaserTrimConfig,
    trim_pan_deg: f64,
    trim_tilt_deg: f64,
    /// Running statistics for 1D epipolar line fit in gimbal-aligned angle space (deg).
    n: u32,
    mean_p: f64,
    mean_t: f64,
    s_pp: f64,
    s_pt: f64,
    s_tt: f64,
    rejected: u32,
}

impl LaserAutoBoresight {
    pub fn new(cfg: LaserTrimConfig) -> Self {
        Self {
            cfg,
            trim_pan_deg: 0.0,
            trim_tilt_deg: 0.0,
            n: 0,
            mean_p: 0.0,
            mean_t: 0.0,
            s_pp: 0.0,
            s_pt: 0.0,
            s_tt: 0.0,
            rejected: 0,
        }
    }

    #[inline]
    pub fn trim_deg(&self) -> (f64, f64) {
        (self.trim_pan_deg, self.trim_tilt_deg)
    }

    pub fn accepted_count(&self) -> u32 {
        self.n
    }

    pub fn rejected_count(&self) -> u32 {
        self.rejected
    }

    pub fn reset(&mut self) {
        self.trim_pan_deg = 0.0;
        self.trim_tilt_deg = 0.0;
        self.n = 0;
        self.mean_p = 0.0;
        self.mean_t = 0.0;
        self.s_pp = 0.0;
        self.s_pt = 0.0;
        self.s_tt = 0.0;
        self.rejected = 0;
    }

    /// Perpendicular distance (deg) from `(lp, lt)` to the learned 1D epipolar line, if
    /// enough spread has been observed along the baseline (`n >= 10` and baseline spread > 0.8 deg).
    pub fn epipolar_perp_deg(&self, lp: f64, lt: f64) -> Option<f64> {
        if self.n < 10 {
            return None;
        }
        let n = f64::from(self.n);
        let cxx = self.s_pp / n;
        let cyy = self.s_tt / n;
        let cxy = self.s_pt / n;
        // Major eigenvalue / eigenvector of 2x2 symmetric covariance
        let tr = cxx + cyy;
        let diff = cxx - cyy;
        let disc = (diff * diff + 4.0 * cxy * cxy).sqrt();
        let lam_max = 0.5 * (tr + disc);
        // Only activate line gate once dots have spanned at least ~0.8 deg along depth.
        if lam_max < 0.16 {
            return None;
        }
        let (dx, dy) = if cxy.abs() > 1e-9 {
            let v1 = lam_max - cyy;
            let v2 = cxy;
            let norm = v1.hypot(v2);
            (v1 / norm, v2 / norm)
        } else if cxx >= cyy {
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        };
        let rx = lp - self.mean_p;
        let ry = lt - self.mean_t;
        // 2D cross product gives exact perpendicular distance to unit direction (dx, dy).
        Some((rx * dy - ry * dx).abs())
    }

    /// Observe one detected laser spot `(laser_pan_deg, laser_tilt_deg)` in gimbal-aligned
    /// camera angles alongside the currently active total boresight `(cur_bs_pan, cur_bs_tilt)`.
    /// Returns `true` if accepted and applied.
    pub fn observe(
        &mut self,
        laser_pan_deg: f64,
        laser_tilt_deg: f64,
        cur_bs_pan_deg: f64,
        cur_bs_tilt_deg: f64,
        confidence: f64,
    ) -> bool {
        if !self.cfg.enabled || !laser_pan_deg.is_finite() || !laser_tilt_deg.is_finite() || confidence < 0.35
        {
            return false;
        }
        // Desired total boresight that lands laser dot at target aimpoint is (-laser_pan, -laser_tilt).
        let err_p = -laser_pan_deg - cur_bs_pan_deg;
        let err_t = -laser_tilt_deg - cur_bs_tilt_deg;
        if err_p.hypot(err_t) > self.cfg.max_accept_err_deg {
            self.rejected = self.rejected.saturating_add(1);
            return false;
        }
        if let Some(perp) = self.epipolar_perp_deg(laser_pan_deg, laser_tilt_deg) {
            if perp > self.cfg.epipolar_tol_deg {
                self.rejected = self.rejected.saturating_add(1);
                return false;
            }
        }

        // Update online 1D epipolar line moments (Welford).
        self.n = self.n.saturating_add(1);
        let nf = f64::from(self.n);
        let dp = laser_pan_deg - self.mean_p;
        let dt = laser_tilt_deg - self.mean_t;
        self.mean_p += dp / nf;
        self.mean_t += dt / nf;
        let dp2 = laser_pan_deg - self.mean_p;
        let dt2 = laser_tilt_deg - self.mean_t;
        self.s_pp += dp * dp2;
        self.s_pt += dp * dt2;
        self.s_tt += dt * dt2;

        // Smoothly trim residual error outside deadband.
        let alpha = (self.cfg.alpha * confidence.clamp(0.35, 1.0)).clamp(0.02, 0.30);
        let lim = self.cfg.max_trim_deg;
        if err_p.abs() > self.cfg.deadband_deg {
            self.trim_pan_deg = (self.trim_pan_deg + alpha * err_p).clamp(-lim, lim);
        }
        if err_t.abs() > self.cfg.deadband_deg {
            self.trim_tilt_deg = (self.trim_tilt_deg + alpha * err_t).clamp(-lim, lim);
        }
        true
    }
}

/// Raw 6-DOF smartphone IMU sample streamed over local WebRTC/HTTPS (`DeviceMotionEvent`).
///
/// Units follow W3C `DeviceMotionEvent`: `gyro_dps` in deg/s (auto-normalized if a browser
/// quirk emits rad/s), `accel_mps2` in m/s² (`accelerationIncludingGravity`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawImuSample {
    pub t_ns: i64,
    pub gyro_dps: [f64; 3],
    pub accel_mps2: [f64; 3],
}

/// Telemetry snapshot of the online 3D smartphone IMU auto-calibrator.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhoneImuStatus {
    pub samples: u64,
    pub gravity_ready: bool,
    pub pan_locked: bool,
    pub tilt_locked: bool,
    pub pan_vis_verified: bool,
    pub tilt_vis_verified: bool,
    pub pan_sign: i8,
    pub tilt_sign: i8,
    pub clamp_roll_deg: f64,
    pub pan_lag_ms: f64,
    pub tilt_lag_ms: f64,
    pub gyro_scale: f64,
    pub pan_rate_dps: f64,
    pub tilt_rate_dps: f64,
}

const IMU_BIN_NS: i64 = 20_000_000; // 50 Hz correlation bins (20 ms)
const IMU_RING_LEN: usize = 80; // 1.6 s sliding system-ID window
const IMU_MAX_LAG_BINS: usize = 15; // up to 300 ms plant delay identification

/// Universal targetless 3D phone-IMU to gimbal auto-calibrator & plant-delay identifier.
///
/// Works for *any* phone mounted in *any* orientation (portrait, landscape-left/right,
/// upside-down, or crooked clamp) across both iOS Safari and Android Chrome without
/// any manual `--gyro` axis string:
///
/// 1. Uses the phone's gravity vector (`accel_mps2`) to establish the exact vertical pan
///    axis `u_pan = normalize(g)` and horizontal camera-plane tilt axis
///    `u_tilt = normalize(g x z)` at `t ~ 0.1 s`, automatically cancelling crooked clamp roll.
/// 2. Cross-correlates projected gyro rates against commanded gimbal rates over a 1.6 s
///    50 Hz ring buffer to lock exact axis signs (`±1`, handling iOS/Android sign differences),
///    auto-detect buggy rad/s browsers, and measure real-time servo plant lag (`dead_time + tau`)
///    for whatever servo & battery voltage is currently attached.
#[derive(Clone, Debug)]
pub struct PhoneImuCal {
    samples: u64,
    accel_lpf: [f64; 3],
    accel_init: bool,
    accel_count: u32,
    u_pan: [f64; 3],
    u_tilt: [f64; 3],
    clamp_roll_deg: f64,
    bias_dps: [f64; 3],
    pan_sign: i8,
    tilt_sign: i8,
    pan_corr_best: f64,
    tilt_corr_best: f64,
    pan_lag_s: Option<f64>,
    tilt_lag_s: Option<f64>,
    gyro_scale: f64,
    pan_ratio: f64,
    tilt_ratio: f64,
    last_pan_rate_dps: f64,
    last_tilt_rate_dps: f64,
    last_proj_pan_dps: f64,
    last_proj_tilt_dps: f64,
    last_t_ns: Option<i64>,
    // 50 Hz ring buffer of (cmd_pan_dps, cmd_tilt_dps, proj_pan_dps, proj_tilt_dps)
    ring: [[f64; 4]; IMU_RING_LEN],
    ring_head: usize,
    ring_len: usize,
    cur_bin: Option<i64>,
    cur_acc: [f64; 4],
    cur_n: u32,
    bins_since_id: u32,
    /// Consecutive visual-vs-gyro sign disagreement counters (pan, tilt) to instantaneously
    /// detect and flip a mis-identified browser gyro axis before it can destabilize tracking.
    vis_opp_votes: (u8, u8),
    /// Per-axis flags confirming `pan_sign` / `tilt_sign` were directly verified against
    /// zero-lag visual camera rotation (`GyroVideoSync`), preventing half-period sine aliasing
    /// from ever injecting an inverted gyro into `GimbalEstimator`.
    pan_vis_verified: bool,
    tilt_vis_verified: bool,
    /// Consecutive `cmd_vel <-> gyro` opposite-sign correlation windows (pan, tilt) acting as
    /// a background-free closed-loop safety watchdog even when a close subject masks `bg_flow`.
    neg_cmd_streak: (u8, u8),
    /// Sticky fault flag raised if the background-free watchdog catches a sustained inverted axis.
    sign_fault_pending: bool,
    /// Host arrival burst cadence tracking (prevents 150-300 ms Safari HTTP bursts from
    /// poisoning 60 Hz GimbalEstimator fusion while keeping 3D gravity roll active).
    last_arrival_ns: Option<i64>,
    burst_gap_ewma_s: f64,
    arrival_latency_ewma_s: f64,
    burst_events: u32,
    /// Decaying 300 ms envelope of bias-corrected raw gyro norm (sensor units/s) used to
    /// prove physical camera stillness even with +140 ms Safari gyro latency.
    recent_raw_gyro_peak: f64,
}

impl Default for PhoneImuCal {
    fn default() -> Self {
        Self::new()
    }
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n = norm3(v);
    if n > 1e-6 && n.is_finite() {
        Some([v[0] / n, v[1] / n, v[2] / n])
    } else {
        None
    }
}

impl PhoneImuCal {
    pub fn new() -> Self {
        Self {
            samples: 0,
            accel_lpf: [0.0, 9.81, 0.0],
            accel_init: false,
            accel_count: 0,
            u_pan: [0.0, 1.0, 0.0],
            u_tilt: [1.0, 0.0, 0.0],
            clamp_roll_deg: 0.0,
            bias_dps: [0.0; 3],
            pan_sign: 0,
            tilt_sign: 0,
            pan_corr_best: 0.0,
            tilt_corr_best: 0.0,
            pan_lag_s: None,
            tilt_lag_s: None,
            gyro_scale: 1.0,
            pan_ratio: 1.0,
            tilt_ratio: 1.0,
            last_pan_rate_dps: 0.0,
            last_tilt_rate_dps: 0.0,
            last_proj_pan_dps: 0.0,
            last_proj_tilt_dps: 0.0,
            last_t_ns: None,
            ring: [[0.0; 4]; IMU_RING_LEN],
            ring_head: 0,
            ring_len: 0,
            cur_bin: None,
            cur_acc: [0.0; 4],
            cur_n: 0,
            bins_since_id: 0,
            vis_opp_votes: (0, 0),
            pan_vis_verified: false,
            tilt_vis_verified: false,
            neg_cmd_streak: (0, 0),
            sign_fault_pending: false,
            last_arrival_ns: None,
            burst_gap_ewma_s: 0.020,
            arrival_latency_ewma_s: 0.015,
            burst_events: 0,
            recent_raw_gyro_peak: 0.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn status(&self) -> PhoneImuStatus {
        PhoneImuStatus {
            samples: self.samples,
            gravity_ready: self.accel_count >= 5,
            pan_locked: self.pan_sign != 0,
            tilt_locked: self.tilt_sign != 0,
            pan_vis_verified: self.pan_vis_verified,
            tilt_vis_verified: self.tilt_vis_verified,
            pan_sign: self.pan_sign,
            tilt_sign: self.tilt_sign,
            clamp_roll_deg: self.clamp_roll_deg,
            pan_lag_ms: self.pan_lag_s.unwrap_or(0.0) * 1e3,
            tilt_lag_ms: self.tilt_lag_s.unwrap_or(0.0) * 1e3,
            gyro_scale: self.gyro_scale,
            pan_rate_dps: self.last_pan_rate_dps,
            tilt_rate_dps: self.last_tilt_rate_dps,
        }
    }

    pub fn axis_vis_verified(&self) -> (bool, bool) {
        (self.pan_vis_verified, self.tilt_vis_verified)
    }

    /// Consume any pending background-free inverted-axis watchdog fault so the caller can
    /// immediately clear `GimbalEstimator` / `GyroVideoSync` / `Imm`.
    pub fn take_sign_fault(&mut self) -> bool {
        std::mem::take(&mut self.sign_fault_pending)
    }

    /// Lock or correct per-axis gyro polarity from zero-lag visual-vs-gyro correlation
    /// (`GyroVideoSync`). Returns `true` if a previously-active sign changed polarity so
    /// the caller resets `GimbalEstimator` and `Imm`.
    pub fn apply_visual_signs(&mut self, vis_pan: i8, vis_tilt: i8) -> bool {
        let mut flipped = false;
        if vis_pan != 0 {
            if self.pan_sign != 0 && self.pan_sign != vis_pan {
                flipped = true;
                self.pan_lag_s = None;
                self.pan_corr_best = 0.0;
            }
            self.pan_sign = vis_pan;
            self.pan_vis_verified = true;
            self.vis_opp_votes.0 = 0;
            self.neg_cmd_streak.0 = 0;
        }
        if vis_tilt != 0 {
            if self.tilt_sign != 0 && self.tilt_sign != vis_tilt {
                flipped = true;
                self.tilt_lag_s = None;
                self.tilt_corr_best = 0.0;
            }
            self.tilt_sign = vis_tilt;
            self.tilt_vis_verified = true;
            self.vis_opp_votes.1 = 0;
            self.neg_cmd_streak.1 = 0;
        }
        flipped
    }

    /// Clear visual-verified signs after `OnlineMountCal` flips physical servo polarity so
    /// gyro polarity re-locks cleanly in the updated command-space frame.
    pub fn clear_visual_signs(&mut self) {
        self.pan_sign = 0;
        self.tilt_sign = 0;
        self.pan_vis_verified = false;
        self.tilt_vis_verified = false;
        self.pan_corr_best = 0.0;
        self.tilt_corr_best = 0.0;
        self.pan_lag_s = None;
        self.tilt_lag_s = None;
        self.vis_opp_votes = (0, 0);
        self.neg_cmd_streak = (0, 0);
        self.sign_fault_pending = false;
    }

    pub fn pan_lag_s(&self) -> Option<f64> {
        self.pan_lag_s
    }

    /// Raw gravity-projected `(pan, tilt)` gyro rates (in native sensor units, sign-uncalibrated)
    /// available as soon as 3D gravity locks (`~0.1 s`), so sign-invariant `GyroVideoSync`
    /// can measure OS/browser gyro-vs-video delay across 100% of the startup sweep before
    /// any gyro fusion is allowed.
    pub fn projected_rates(&self) -> Option<(f64, f64)> {
        (self.accel_count >= 5).then_some((self.last_proj_pan_dps, self.last_proj_tilt_dps))
    }

    /// Measured physical-gyro-to-command velocity ratio (`std_gyro_dps / std_cmd_dps`).
    /// Exceeds ~1.20 only on high-throw servos (e.g. 270-deg servos ~1.4x-1.5x).
    pub fn axis_gyro_ratios(&self) -> (f64, f64) {
        (self.pan_ratio, self.tilt_ratio)
    }

    /// Adaptive actuation lead (s) derived from the live continuous gyro-measured plant delay.
    /// Targets ~75% of true `cmd -> gyro` lag (up to 155 ms for slow 4.8V servos); only active
    /// when `is_stream_continuous()` confirms low-latency gyro delivery with <5 ms plant error.
    pub fn recommended_lead_s(&self) -> Option<f64> {
        self.pan_lag_s.map(|lag| (lag * 0.75).clamp(0.020, 0.155))
    }

    /// True when the phone IMU is arriving smoothly enough (<85 ms burst gap and <110 ms
    /// end-to-end transport delay) to safely fuse into the 60 Hz `GimbalEstimator` and
    /// 100 Hz `Gyro-ESO`. Bursty 150-300 ms HTTP deliveries still supply 3D gravity clamp-roll
    /// but are gated off real-time gyro fusion so they can never cause `gest` teleports.
    pub fn is_stream_continuous(&self) -> bool {
        self.burst_gap_ewma_s <= 0.085 && self.arrival_latency_ewma_s <= 0.110
    }

    /// True when a continuous phone gyroscope stream confirms the camera body has been
    /// physically stationary across the last ~300 ms (handles +140 ms Safari gyro lag without
    /// blocking real `rad/s` browsers whose sweeps exceed `0.20 rad/s`).
    pub fn is_physically_stationary(&self) -> bool {
        if self.samples < 15 || !self.is_stream_continuous() {
            return false;
        }
        let unscaled_rad_band = (self.gyro_scale - 1.0).abs() < 0.1 && self.recent_raw_gyro_peak >= 0.20;
        !unscaled_rad_band && (self.recent_raw_gyro_peak * self.gyro_scale) < 2.2
    }

    /// Cross-check locked gyro sign against independent optical-flow rotation rates
    /// `(vis_pan_dps, vis_tilt_dps)` paired with exact time-aligned `(gyro_pan_dps, gyro_tilt_dps)`
    /// at the SAME exposure midpoint `t_mid`. If gyro persistently opposes visual camera rotation
    /// for 3 consecutive active frames, immediately flips that axis sign and returns `true`.
    pub fn verify_visual_sign(
        &mut self,
        vis_pan_dps: f64,
        vis_tilt_dps: f64,
        gyro_pan_dps: f64,
        gyro_tilt_dps: f64,
    ) -> bool {
        let mut flipped = false;
        if self.pan_sign != 0 && vis_pan_dps.abs() >= 14.0 && gyro_pan_dps.abs() >= 14.0 {
            if vis_pan_dps * gyro_pan_dps < 0.0 {
                self.vis_opp_votes.0 = self.vis_opp_votes.0.saturating_add(1);
                if self.vis_opp_votes.0 >= 3 {
                    self.pan_sign = -self.pan_sign;
                    self.pan_corr_best = 0.0;
                    self.pan_lag_s = None;
                    self.vis_opp_votes.0 = 0;
                    self.neg_cmd_streak.0 = 0;
                    flipped = true;
                }
            } else {
                self.vis_opp_votes.0 = 0;
            }
        }
        if self.tilt_sign != 0 && vis_tilt_dps.abs() >= 14.0 && gyro_tilt_dps.abs() >= 14.0 {
            if vis_tilt_dps * gyro_tilt_dps < 0.0 {
                self.vis_opp_votes.1 = self.vis_opp_votes.1.saturating_add(1);
                if self.vis_opp_votes.1 >= 3 {
                    self.tilt_sign = -self.tilt_sign;
                    self.tilt_corr_best = 0.0;
                    self.tilt_lag_s = None;
                    self.vis_opp_votes.1 = 0;
                    self.neg_cmd_streak.1 = 0;
                    flipped = true;
                }
            } else {
                self.vis_opp_votes.1 = 0;
            }
        }
        flipped
    }

    /// Process one raw 6-DOF phone IMU sample alongside the host's current commanded
    /// gimbal rate `(cmd_pan_dps, cmd_tilt_dps)`.
    ///
    /// Returns `Some((pan_rate_rad_s, tilt_rate_rad_s))` once at least pan (or tilt) axis
    /// sign has been verified by cross-correlation.
    pub fn observe(
        &mut self,
        sample: RawImuSample,
        cmd_pan_dps: f64,
        cmd_tilt_dps: f64,
    ) -> Option<(f64, f64)> {
        self.observe_with_arrival(sample, sample.t_ns, cmd_pan_dps, cmd_tilt_dps)
    }

    /// Same as `observe`, plus the raw host packet/HTTP `arrived_ns` so bursty browser
    /// transports (e.g. 200 ms Safari HTTP stalls) can be detected and gated off real-time fusion.
    pub fn observe_with_arrival(
        &mut self,
        sample: RawImuSample,
        arrived_ns: i64,
        cmd_pan_dps: f64,
        cmd_tilt_dps: f64,
    ) -> Option<(f64, f64)> {
        if !sample.gyro_dps.iter().all(|v| v.is_finite()) || !sample.accel_mps2.iter().all(|v| v.is_finite())
        {
            return None;
        }
        // Track distinct host arrival intervals (>1 ms apart = new packet/HTTP POST).
        if let Some(prev_arr) = self.last_arrival_ns {
            let d_arr = (arrived_ns - prev_arr) as f64 * 1e-9;
            if d_arr > 0.001 && d_arr < 2.0 {
                self.burst_events = self.burst_events.saturating_add(1);
                let a = if self.burst_events <= 5 { 0.45 } else { 0.20 };
                self.burst_gap_ewma_s += a * (d_arr - self.burst_gap_ewma_s);
            }
        }
        self.last_arrival_ns = Some(arrived_ns);
        let lat_s = ((arrived_ns - sample.t_ns) as f64 * 1e-9).clamp(0.0, 2.0);
        self.arrival_latency_ewma_s += 0.20 * (lat_s - self.arrival_latency_ewma_s);
        if let Some(prev) = self.last_t_ns {
            if sample.t_ns <= prev {
                return None;
            }
        }
        let dt_s = self.last_t_ns.map_or(0.016, |p| ((sample.t_ns - p) as f64 * 1e-9).clamp(0.002, 0.10));
        self.last_t_ns = Some(sample.t_ns);
        self.samples = self.samples.saturating_add(1);

        // 1. Update gravity estimate when accelerometer magnitude is near 1 g and gimbal isn't whipping.
        let g_raw_norm = norm3(sample.gyro_dps) * self.gyro_scale;
        let a_norm = norm3(sample.accel_mps2);
        if (6.5..=13.5).contains(&a_norm) && g_raw_norm < 25.0 {
            if !self.accel_init {
                self.accel_lpf = sample.accel_mps2;
                self.accel_init = true;
            } else {
                let a = (dt_s / 0.30).clamp(0.02, 0.35);
                for k in 0..3 {
                    self.accel_lpf[k] += a * (sample.accel_mps2[k] - self.accel_lpf[k]);
                }
            }
            self.accel_count = self.accel_count.saturating_add(1);
            if let Some(gh) = normalize3(self.accel_lpf) {
                self.u_pan = gh;
                // Tilt axis is horizontal in the camera plane: orthogonal to both gravity and optical axis z.
                let ref_z = if gh[2].abs() < 0.92 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                if let Some(ut) = normalize3(cross3(gh, ref_z)) {
                    self.u_tilt = ut;
                }
                // Crooked clamp roll relative to nearest 90 deg cardinal screen orientation.
                let xy_norm = gh[0].hypot(gh[1]);
                if xy_norm > 0.35 {
                    let ang_deg = gh[0].atan2(gh[1]).to_degrees();
                    let nearest_cardinal = (ang_deg / 90.0).round() * 90.0;
                    let mut roll = ang_deg - nearest_cardinal;
                    if roll > 45.0 {
                        roll -= 90.0;
                    } else if roll < -45.0 {
                        roll += 90.0;
                    }
                    self.clamp_roll_deg = roll.clamp(-30.0, 30.0);
                }
            }
        }

        // 2. Learn 3-axis gyro zero-rate bias whenever commanded motion and gyro agree gimbal is still.
        let cmd_speed = cmd_pan_dps.hypot(cmd_tilt_dps);
        let dev = [
            sample.gyro_dps[0] - self.bias_dps[0],
            sample.gyro_dps[1] - self.bias_dps[1],
            sample.gyro_dps[2] - self.bias_dps[2],
        ];
        let dev_mag = norm3(dev);
        self.recent_raw_gyro_peak =
            (self.recent_raw_gyro_peak * (-dt_s / 0.30).exp()).max(dev_mag);
        if cmd_speed < 2.5 && norm3(dev) * self.gyro_scale < 6.0 {
            let tau = if self.samples < 120 { 0.22 } else { 0.45 };
            let kb = (dt_s / tau).clamp(0.02, 0.25);
            for k in 0..3 {
                self.bias_dps[k] += kb * dev[k];
            }
        }
        let g_corr = [
            sample.gyro_dps[0] - self.bias_dps[0],
            sample.gyro_dps[1] - self.bias_dps[1],
            sample.gyro_dps[2] - self.bias_dps[2],
        ];

        // 3. Project de-biased 3D gyro onto gravity-anchored pan and tilt unit vectors.
        let proj_pan = dot3(self.u_pan, g_corr);
        let proj_tilt = dot3(self.u_tilt, g_corr);
        self.last_proj_pan_dps = proj_pan * self.gyro_scale;
        self.last_proj_tilt_dps = proj_tilt * self.gyro_scale;

        // 4. Bucket into 50 Hz (20 ms) bins for online sign, unit-scale, and plant-delay ID.
        if self.accel_count >= 5 {
            let bin = sample.t_ns.div_euclid(IMU_BIN_NS);
            match self.cur_bin {
                Some(prev_bin) if bin != prev_bin => {
                    self.flush_bin();
                    // Fill tiny gaps with zeros so lag bin index stays time-accurate.
                    let gap = (bin - prev_bin).clamp(1, 6) as usize;
                    for _ in 1..gap {
                        self.push_ring([0.0; 4]);
                    }
                    self.cur_bin = Some(bin);
                    self.cur_acc = [cmd_pan_dps, cmd_tilt_dps, proj_pan, proj_tilt];
                    self.cur_n = 1;
                }
                Some(_) => {
                    self.cur_acc[0] += cmd_pan_dps;
                    self.cur_acc[1] += cmd_tilt_dps;
                    self.cur_acc[2] += proj_pan;
                    self.cur_acc[3] += proj_tilt;
                    self.cur_n += 1;
                }
                None => {
                    self.cur_bin = Some(bin);
                    self.cur_acc = [cmd_pan_dps, cmd_tilt_dps, proj_pan, proj_tilt];
                    self.cur_n = 1;
                }
            }
        }

        if self.pan_sign == 0 && self.tilt_sign == 0 {
            return None;
        }
        let pan_dps =
            if self.pan_sign != 0 { f64::from(self.pan_sign) * proj_pan * self.gyro_scale } else { 0.0 };
        let tilt_dps =
            if self.tilt_sign != 0 { f64::from(self.tilt_sign) * proj_tilt * self.gyro_scale } else { 0.0 };
        self.last_pan_rate_dps = pan_dps;
        self.last_tilt_rate_dps = tilt_dps;
        Some((pan_dps.to_radians(), tilt_dps.to_radians()))
    }

    fn flush_bin(&mut self) {
        if self.cur_n == 0 {
            return;
        }
        let inv = 1.0 / f64::from(self.cur_n);
        let v = [self.cur_acc[0] * inv, self.cur_acc[1] * inv, self.cur_acc[2] * inv, self.cur_acc[3] * inv];
        self.push_ring(v);
        self.cur_n = 0;
        self.bins_since_id += 1;
        if self.ring_len >= 28 && self.bins_since_id >= 10 {
            self.bins_since_id = 0;
            self.run_axis_and_lag_id();
        }
    }

    fn push_ring(&mut self, v: [f64; 4]) {
        let idx = (self.ring_head + self.ring_len) % IMU_RING_LEN;
        if self.ring_len == IMU_RING_LEN {
            self.ring[self.ring_head] = v;
            self.ring_head = (self.ring_head + 1) % IMU_RING_LEN;
        } else {
            self.ring[idx] = v;
            self.ring_len += 1;
        }
    }

    fn ring_at(&self, i: usize) -> [f64; 4] {
        self.ring[(self.ring_head + i) % IMU_RING_LEN]
    }

    /// Cross-correlate `cmd_vel(t)` vs `proj_gyro(t + lag)` across `20..300 ms`.
    /// When `locked_sign != 0` (visually verified by `GyroVideoSync`), only positive-aligned
    /// peaks (`r * locked_sign > 0`) are accepted for lag/ratio ID so half-period sine aliasing
    /// can never corrupt plant delay, while also returning `(best_pos_r, worst_opp_r)` for the
    /// background-free inverted-axis watchdog.
    fn xcorr_axis(
        &self,
        cmd_col: usize,
        gyro_col: usize,
        locked_sign: i8,
    ) -> (Option<(f64, f64, f64)>, f64, f64) {
        let n = self.ring_len;
        let max_lag = IMU_MAX_LAG_BINS.min(n.saturating_sub(16));
        let mut best_lag = 0usize;
        let mut best_r = 0.0f64;
        let mut best_ratio = 1.0f64;
        let mut r_at = [0.0f64; IMU_MAX_LAG_BINS + 1];
        let mut best_pos_r = 0.0f64;
        let mut worst_opp_r = 0.0f64;

        // Strictly causal lag search (>= 20 ms / 1 bin): physical gimbals never respond
        // instantaneously at lag=0, preventing HTTP batching jitter from aliasing a bogus 15 ms lock.
        for lag in 1..=max_lag {
            let m = n - lag;
            let (mut sx, mut sy) = (0.0, 0.0);
            for i in 0..m {
                sx += self.ring_at(i)[cmd_col];
                sy += self.ring_at(i + lag)[gyro_col];
            }
            let mx = sx / m as f64;
            let my = sy / m as f64;
            let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
            for i in 0..m {
                let dx = self.ring_at(i)[cmd_col] - mx;
                let dy = self.ring_at(i + lag)[gyro_col] - my;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            let std_x = (sxx / m as f64).sqrt();
            let std_y = (syy / m as f64).sqrt();
            if std_x < 3.5 || std_y < 0.04 {
                continue;
            }
            let ratio_y_x = std_y / std_x;
            // Reject unpowered/stationary MEMS white noise (< 2.5 dps) unless strong physical
            // motion (>= 0.14 rad/s ~= 8 dps) matches a buggy rad/s browser (~0.0175 rad/deg).
            let eff_gyro_dps = std_y * self.gyro_scale;
            let looks_rad_s = (self.gyro_scale - 1.0).abs() < 0.1
                && std_y >= 0.14
                && (0.011..=0.028).contains(&ratio_y_x);
            if eff_gyro_dps < 2.5 && !looks_rad_s {
                continue;
            }
            let r = sxy / (sxx * syy).sqrt().max(1e-12);
            if locked_sign != 0 {
                let r_al = r * f64::from(locked_sign);
                r_at[lag] = r_al.max(0.0);
                if r_al > best_pos_r {
                    best_pos_r = r_al;
                    best_r = r_al;
                    best_lag = lag;
                    best_ratio = ratio_y_x;
                }
                // Background-free inverted-axis watchdog only arms during genuinely vigorous
                // physical motion (>= 12 dps command AND >= 12 dps physical gyro), so backlash
                // deadzones, stationary holds, and mid-run battery drops can never false-trip.
                let phys_dps = if looks_rad_s { std_y * (180.0 / std::f64::consts::PI) } else { eff_gyro_dps };
                if std_x >= 12.0 && phys_dps >= 12.0 && r_al < worst_opp_r {
                    worst_opp_r = r_al;
                }
            } else {
                r_at[lag] = r.abs();
                if r.abs() > best_r.abs() {
                    best_r = r;
                    best_lag = lag;
                    best_ratio = ratio_y_x;
                }
            }
        }
        let peak = if best_r.abs() >= 0.60 && best_lag > 0 {
            let mut frac = best_lag as f64;
            if best_lag > 1 && best_lag < max_lag {
                let y0 = r_at[best_lag - 1];
                let y1 = r_at[best_lag];
                let y2 = r_at[best_lag + 1];
                let denom = y0 - 2.0 * y1 + y2;
                if denom < -1e-6 {
                    frac += (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
                }
            }
            let lag_s = (frac * (IMU_BIN_NS as f64 * 1e-9)).clamp(0.020, 0.280);
            Some((best_r, lag_s, best_ratio))
        } else {
            None
        };
        (peak, best_pos_r, worst_opp_r)
    }

    fn run_axis_and_lag_id(&mut self) {
        // Pan axis (cmd_col=0, gyro_col=2)
        let pan_lock = if self.pan_vis_verified { self.pan_sign } else { 0 };
        let (pan_peak, pan_pos_r, pan_opp_r) = self.xcorr_axis(0, 2, pan_lock);
        if self.pan_vis_verified {
            if let Some((r_al, lag_s, ratio)) = pan_peak {
                self.neg_cmd_streak.0 = 0;
                if r_al >= 0.85 && (0.011..=0.028).contains(&ratio) && (self.gyro_scale - 1.0).abs() < 0.1 {
                    self.gyro_scale = 180.0 / std::f64::consts::PI;
                }
                if r_al >= 0.80 {
                    self.pan_ratio =
                        0.65 * self.pan_ratio + 0.35 * (ratio * self.gyro_scale).clamp(0.4, 2.5);
                }
                self.pan_lag_s = Some(match self.pan_lag_s {
                    Some(prev) => 0.65 * prev + 0.35 * lag_s,
                    None => lag_s,
                });
            } else if pan_opp_r <= -0.50 && pan_pos_r < 0.25 {
                self.neg_cmd_streak.0 = self.neg_cmd_streak.0.saturating_add(1);
                if self.neg_cmd_streak.0 >= 3 {
                    self.pan_sign = -self.pan_sign;
                    self.pan_vis_verified = false;
                    self.pan_lag_s = None;
                    self.pan_corr_best = 0.0;
                    self.neg_cmd_streak.0 = 0;
                    self.sign_fault_pending = true;
                }
            } else {
                self.neg_cmd_streak.0 = self.neg_cmd_streak.0.saturating_sub(1);
            }
        } else if let Some((r, lag_s, ratio)) = pan_peak {
            let sgn = if r > 0.0 { 1 } else { -1 };
            if self.pan_sign == 0 {
                self.pan_sign = sgn;
                self.pan_corr_best = r.abs();
                self.neg_cmd_streak.0 = 0;
            } else if sgn == self.pan_sign {
                self.pan_corr_best = self.pan_corr_best.max(r.abs());
                self.neg_cmd_streak.0 = 0;
            } else {
                self.neg_cmd_streak.0 = self.neg_cmd_streak.0.saturating_add(1);
                if self.neg_cmd_streak.0 >= 2 || (r.abs() > 0.85 && r.abs() > self.pan_corr_best) {
                    self.pan_sign = sgn;
                    self.pan_corr_best = r.abs();
                    self.neg_cmd_streak.0 = 0;
                    self.pan_lag_s = None;
                }
            }
            // Auto-detect browsers that erroneously emit rad/s instead of deg/s (~0.0175 ratio).
            if r.abs() >= 0.85 && (0.011..=0.028).contains(&ratio) && (self.gyro_scale - 1.0).abs() < 0.1 {
                self.gyro_scale = 180.0 / std::f64::consts::PI;
            }
            if r.abs() >= 0.80 && sgn == self.pan_sign {
                self.pan_ratio = 0.65 * self.pan_ratio + 0.35 * (ratio * self.gyro_scale).clamp(0.4, 2.5);
            }
            if sgn == self.pan_sign {
                self.pan_lag_s = Some(match self.pan_lag_s {
                    Some(prev) => 0.65 * prev + 0.35 * lag_s,
                    None => lag_s,
                });
            }
        }

        // Tilt axis (cmd_col=1, gyro_col=3)
        let tilt_lock = if self.tilt_vis_verified { self.tilt_sign } else { 0 };
        let (tilt_peak, tilt_pos_r, tilt_opp_r) = self.xcorr_axis(1, 3, tilt_lock);
        if self.tilt_vis_verified {
            if let Some((r_al, lag_s, ratio)) = tilt_peak {
                self.neg_cmd_streak.1 = 0;
                if r_al >= 0.85 && (0.011..=0.028).contains(&ratio) && (self.gyro_scale - 1.0).abs() < 0.1 {
                    self.gyro_scale = 180.0 / std::f64::consts::PI;
                }
                if r_al >= 0.80 {
                    self.tilt_ratio =
                        0.65 * self.tilt_ratio + 0.35 * (ratio * self.gyro_scale).clamp(0.4, 2.5);
                }
                self.tilt_lag_s = Some(match self.tilt_lag_s {
                    Some(prev) => 0.65 * prev + 0.35 * lag_s,
                    None => lag_s,
                });
            } else if tilt_opp_r <= -0.50 && tilt_pos_r < 0.25 {
                self.neg_cmd_streak.1 = self.neg_cmd_streak.1.saturating_add(1);
                if self.neg_cmd_streak.1 >= 3 {
                    self.tilt_sign = -self.tilt_sign;
                    self.tilt_vis_verified = false;
                    self.tilt_lag_s = None;
                    self.tilt_corr_best = 0.0;
                    self.neg_cmd_streak.1 = 0;
                    self.sign_fault_pending = true;
                }
            } else {
                self.neg_cmd_streak.1 = self.neg_cmd_streak.1.saturating_sub(1);
            }
        } else if let Some((r, lag_s, ratio)) = tilt_peak {
            let sgn = if r > 0.0 { 1 } else { -1 };
            if self.tilt_sign == 0 {
                self.tilt_sign = sgn;
                self.tilt_corr_best = r.abs();
                self.neg_cmd_streak.1 = 0;
            } else if sgn == self.tilt_sign {
                self.tilt_corr_best = self.tilt_corr_best.max(r.abs());
                self.neg_cmd_streak.1 = 0;
            } else {
                self.neg_cmd_streak.1 = self.neg_cmd_streak.1.saturating_add(1);
                if self.neg_cmd_streak.1 >= 2 || (r.abs() > 0.85 && r.abs() > self.tilt_corr_best) {
                    self.tilt_sign = sgn;
                    self.tilt_corr_best = r.abs();
                    self.neg_cmd_streak.1 = 0;
                    self.tilt_lag_s = None;
                }
            }
            if r.abs() >= 0.85 && (0.011..=0.028).contains(&ratio) && (self.gyro_scale - 1.0).abs() < 0.1 {
                self.gyro_scale = 180.0 / std::f64::consts::PI;
            }
            if r.abs() >= 0.80 && sgn == self.tilt_sign {
                self.tilt_ratio = 0.65 * self.tilt_ratio + 0.35 * (ratio * self.gyro_scale).clamp(0.4, 2.5);
            }
            if sgn == self.tilt_sign {
                self.tilt_lag_s = Some(match self.tilt_lag_s {
                    Some(prev) => 0.65 * prev + 0.35 * lag_s,
                    None => lag_s,
                });
            }
        }
    }
}

/// Pure-video online servo plant-lag identifier (`cmd_vel(t)` vs optical-flow camera
/// rotation rate at exact exposure midpoint `t_exp`).
///
/// Works on *any* phone, *any* servo (fast digital bus ~30 ms to heavy-loaded MG996R ~200 ms),
/// *any* battery voltage, and *any* firmware filter — with **zero IMU dependency** — keeping
/// `GimbalEstimator`'s Smith Predictor phase-locked to the real hardware.
#[derive(Clone, Debug)]
pub struct VideoPlantLagId {
    ring: [[f64; 4]; IMU_RING_LEN],
    valid: [bool; IMU_RING_LEN],
    ring_head: usize,
    ring_len: usize,
    cur_bin: Option<i64>,
    cur_acc: [f64; 4],
    cur_n: u32,
    bins_since_id: u32,
    pan_lag_s: Option<f64>,
    tilt_lag_s: Option<f64>,
    last_flushed: [f64; 4],
}

impl Default for VideoPlantLagId {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoPlantLagId {
    pub fn new() -> Self {
        Self {
            ring: [[0.0; 4]; IMU_RING_LEN],
            valid: [false; IMU_RING_LEN],
            ring_head: 0,
            ring_len: 0,
            cur_bin: None,
            cur_acc: [0.0; 4],
            cur_n: 0,
            bins_since_id: 0,
            pan_lag_s: None,
            tilt_lag_s: None,
            last_flushed: [0.0; 4],
        }
    }

    pub fn pan_lag_s(&self) -> Option<f64> {
        self.pan_lag_s
    }

    pub fn tilt_lag_s(&self) -> Option<f64> {
        self.tilt_lag_s
    }

    /// Observe one pair of `(cmd_pan_dps, cmd_tilt_dps)` and independent visual camera
    /// rotation rate `(vis_pan_dps, vis_tilt_dps)` aligned at exposure midpoint `t_mid_ns`.
    /// Uses zero-phase linear interpolation across short 25-30 fps gaps and marks wider
    /// blank-wall/resolution-switch gaps invalid so they are skipped in Pearson correlation
    /// instead of stuffing fake 0 dps stops.
    /// Returns `true` whenever either axis's identified plant lag updates.
    pub fn observe(
        &mut self,
        t_mid_ns: i64,
        cmd_pan_dps: f64,
        cmd_tilt_dps: f64,
        vis_pan_dps: f64,
        vis_tilt_dps: f64,
    ) -> bool {
        if ![cmd_pan_dps, cmd_tilt_dps, vis_pan_dps, vis_tilt_dps].iter().all(|v| v.is_finite()) {
            return false;
        }
        let bin = t_mid_ns.div_euclid(IMU_BIN_NS);
        match self.cur_bin {
            Some(prev_bin) if bin > prev_bin => {
                let mut updated = self.flush_bin();
                let gap = (bin - prev_bin).clamp(1, 16) as usize;
                let curr_v = [cmd_pan_dps, cmd_tilt_dps, vis_pan_dps, vis_tilt_dps];
                for step in 1..gap {
                    if gap <= 3 {
                        let frac = step as f64 / gap as f64;
                        let fill = [
                            self.last_flushed[0] + frac * (curr_v[0] - self.last_flushed[0]),
                            self.last_flushed[1] + frac * (curr_v[1] - self.last_flushed[1]),
                            self.last_flushed[2] + frac * (curr_v[2] - self.last_flushed[2]),
                            self.last_flushed[3] + frac * (curr_v[3] - self.last_flushed[3]),
                        ];
                        self.push_ring(fill, true);
                    } else {
                        self.push_ring([0.0; 4], false);
                    }
                    self.bins_since_id += 1;
                }
                if self.ring_len >= 24 && self.bins_since_id >= 8 {
                    self.bins_since_id = 0;
                    updated |= self.run_id();
                }
                self.cur_bin = Some(bin);
                self.cur_acc = curr_v;
                self.cur_n = 1;
                updated
            }
            Some(prev_bin) if bin == prev_bin => {
                self.cur_acc[0] += cmd_pan_dps;
                self.cur_acc[1] += cmd_tilt_dps;
                self.cur_acc[2] += vis_pan_dps;
                self.cur_acc[3] += vis_tilt_dps;
                self.cur_n += 1;
                false
            }
            Some(_) => false,
            None => {
                self.cur_bin = Some(bin);
                self.cur_acc = [cmd_pan_dps, cmd_tilt_dps, vis_pan_dps, vis_tilt_dps];
                self.cur_n = 1;
                false
            }
        }
    }

    fn flush_bin(&mut self) -> bool {
        if self.cur_n == 0 {
            return false;
        }
        let inv = 1.0 / f64::from(self.cur_n);
        let v = [self.cur_acc[0] * inv, self.cur_acc[1] * inv, self.cur_acc[2] * inv, self.cur_acc[3] * inv];
        self.last_flushed = v;
        self.push_ring(v, true);
        self.cur_n = 0;
        self.bins_since_id += 1;
        if self.ring_len >= 24 && self.bins_since_id >= 8 {
            self.bins_since_id = 0;
            return self.run_id();
        }
        false
    }

    fn push_ring(&mut self, v: [f64; 4], is_valid: bool) {
        let idx = (self.ring_head + self.ring_len) % IMU_RING_LEN;
        if self.ring_len == IMU_RING_LEN {
            self.ring[self.ring_head] = v;
            self.valid[self.ring_head] = is_valid;
            self.ring_head = (self.ring_head + 1) % IMU_RING_LEN;
        } else {
            self.ring[idx] = v;
            self.valid[idx] = is_valid;
            self.ring_len += 1;
        }
    }

    fn ring_slot(&self, i: usize) -> usize {
        (self.ring_head + i) % IMU_RING_LEN
    }

    fn xcorr_lag(&self, cmd_col: usize, vis_col: usize) -> Option<f64> {
        let n = self.ring_len;
        let max_lag = IMU_MAX_LAG_BINS.min(n.saturating_sub(14));
        let mut best_lag = 0usize;
        let mut best_r = 0.0f64;
        let mut r_at = [0.0f64; IMU_MAX_LAG_BINS + 1];

        for lag in 1..=max_lag {
            let m_lim = n - lag;
            let (mut sx, mut sy) = (0.0, 0.0);
            let mut cnt = 0usize;
            for i in 0..m_lim {
                let s0 = self.ring_slot(i);
                let s1 = self.ring_slot(i + lag);
                if self.valid[s0] && self.valid[s1] {
                    sx += self.ring[s0][cmd_col];
                    sy += self.ring[s1][vis_col];
                    cnt += 1;
                }
            }
            if cnt < 16 {
                continue;
            }
            let mx = sx / cnt as f64;
            let my = sy / cnt as f64;
            let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
            for i in 0..m_lim {
                let s0 = self.ring_slot(i);
                let s1 = self.ring_slot(i + lag);
                if self.valid[s0] && self.valid[s1] {
                    let dx = self.ring[s0][cmd_col] - mx;
                    let dy = self.ring[s1][vis_col] - my;
                    sxx += dx * dx;
                    syy += dy * dy;
                    sxy += dx * dy;
                }
            }
            let std_x = (sxx / cnt as f64).sqrt();
            let std_y = (syy / cnt as f64).sqrt();
            if std_x < 8.0 || std_y < 8.0 {
                continue;
            }
            let r = sxy / (sxx * syy).sqrt().max(1e-12);
            r_at[lag] = r;
            // `vis` is already sign-corrected by `OnlineMountCal::correct_ray`, so true physical
            // motion correlates POSITIVELY with commanded velocity; rejecting negative peaks
            // prevents half-period reversal aliases (`r = -0.88 @ 40 ms`) from poisoning plant lag.
            if r > best_r {
                best_r = r;
                best_lag = lag;
            }
        }
        // Real 6.0-6.4 V MG996R pan servos peak near lag=3 (60 ms) with r ~ 0.78 due to
        // gear backlash/stick-slip; 0.76/0.74 locks pan lag cleanly while rejecting noise.
        let min_r = if best_lag <= 4 { 0.76 } else { 0.74 };
        if best_r < min_r || best_lag == 0 {
            return None;
        }
        let mut frac = best_lag as f64;
        if best_lag > 1 && best_lag < max_lag {
            let y0 = r_at[best_lag - 1].max(0.0);
            let y1 = r_at[best_lag].max(0.0);
            let y2 = r_at[best_lag + 1].max(0.0);
            let denom = y0 - 2.0 * y1 + y2;
            if denom < -1e-6 {
                frac += (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            }
        }
        Some((frac * (IMU_BIN_NS as f64 * 1e-9)).clamp(0.030, 0.260))
    }

    fn run_id(&mut self) -> bool {
        let mut updated = false;
        if let Some(lag_s) = self.xcorr_lag(0, 2) {
            self.pan_lag_s = Some(match self.pan_lag_s {
                Some(prev) => 0.65 * prev + 0.35 * lag_s,
                None => lag_s,
            });
            updated = true;
        }
        if let Some(lag_s) = self.xcorr_lag(1, 3) {
            self.tilt_lag_s = Some(match self.tilt_lag_s {
                Some(prev) => 0.65 * prev + 0.35 * lag_s,
                None => lag_s,
            });
            updated = true;
        }
        updated
    }
}

const SYNC_RING: usize = 128; // 2.56 s @ 50 Hz (20 ms bins)

#[derive(Clone, Copy, Debug, Default)]
struct SyncBin {
    bin: i64,
    vis_p_sum: f64,
    vis_t_sum: f64,
    vis_n: u16,
    gyro_p_sum: f64,
    gyro_t_sum: f64,
    gyro_n: u16,
}

/// Online hardware-agnostic, sign-invariant dual-axis detector for hidden OS/browser gyro
/// pipeline latency (e.g. iOS Safari `CoreMotion` -> WebKit `DeviceMotionEvent` buffering
/// ~170-195 ms behind physical motion — staler than the 65 ms H.264 video stream itself).
///
/// Cross-correlates exposure-midpoint optical rotation `(vis_pan, vis_tilt)(t_exp)` against
/// gravity-projected gyro `(proj_pan, proj_tilt)(t_host + lag)` across `[-80 ms .. +280 ms]`
/// using `|r(lag)|` (100% immune to unknown gyro/servo polarity or rad/s browser units).
/// Real-time IMUs (native Android, ESP32 onboard IMU, HIL) peak near `0 ms` and actively
/// prove `synced = true` before gyro fusion is allowed; hidden-lag browser IMUs peak at
/// `> +55 ms` and are permanently disengaged while preserving 3D gravity clamp-roll.
#[derive(Clone, Debug)]
pub struct GyroVideoSync {
    bins: [SyncBin; SYNC_RING],
    max_bin: Option<i64>,
    checks: u32,
    sync_votes: u8,
    lag_votes: u8,
    lagged_behind_video: bool,
    synced: bool,
    measured_delay_ms: f64,
    /// Per-axis signs (`+1` / `-1`) proven directly from zero-lag (`|lag| <= 35 ms`)
    /// `vis_vel <-> proj_gyro` correlation — zero servo lag, zero half-period aliasing.
    vis_pan_sign: i8,
    vis_tilt_sign: i8,
    pan_sign_votes: (i8, u8),
    tilt_sign_votes: (i8, u8),
}

impl Default for GyroVideoSync {
    fn default() -> Self {
        Self::new()
    }
}

impl GyroVideoSync {
    pub fn new() -> Self {
        Self {
            bins: [SyncBin::default(); SYNC_RING],
            max_bin: None,
            checks: 0,
            sync_votes: 0,
            lag_votes: 0,
            lagged_behind_video: false,
            synced: false,
            measured_delay_ms: 0.0,
            vis_pan_sign: 0,
            vis_tilt_sign: 0,
            pan_sign_votes: (0, 0),
            tilt_sign_votes: (0, 0),
        }
    }

    pub fn is_lagged_behind_video(&self) -> bool {
        self.lagged_behind_video
    }

    pub fn is_synced(&self) -> bool {
        self.synced
    }

    pub fn measured_delay_ms(&self) -> f64 {
        self.measured_delay_ms
    }

    /// Per-axis gyro signs `(pan_sign, tilt_sign)` verified directly from zero-lag
    /// visual camera rotation (`0` = not yet verified).
    pub fn visual_signs(&self) -> (i8, i8) {
        (self.vis_pan_sign, self.vis_tilt_sign)
    }

    /// Externally latch lagged-behind-video status when independent command-to-sensor lag IDs
    /// prove `cmd -> imu` lags `cmd -> video` by >45 ms (e.g. iOS Safari +60..+190 ms CoreMotion).
    /// Returns `true` on the transition into `lagged_behind_video`.
    pub fn mark_lagged(&mut self, delay_ms: f64) -> bool {
        if self.lagged_behind_video {
            return false;
        }
        self.lagged_behind_video = true;
        self.synced = false;
        self.sync_votes = 0;
        self.vis_pan_sign = 0;
        self.vis_tilt_sign = 0;
        self.pan_sign_votes = (0, 0);
        self.tilt_sign_votes = (0, 0);
        self.measured_delay_ms = delay_ms;
        true
    }

    pub fn record_gyro(&mut self, t_ns: i64, gyro_pan: f64, gyro_tilt: f64) {
        if !gyro_pan.is_finite() || !gyro_tilt.is_finite() {
            return;
        }
        let b = t_ns.div_euclid(IMU_BIN_NS);
        let idx = b.rem_euclid(SYNC_RING as i64) as usize;
        let slot = &mut self.bins[idx];
        if slot.bin != b {
            *slot = SyncBin { bin: b, ..SyncBin::default() };
        }
        slot.gyro_p_sum += gyro_pan;
        slot.gyro_t_sum += gyro_tilt;
        slot.gyro_n = slot.gyro_n.saturating_add(1);
        self.max_bin = Some(self.max_bin.map_or(b, |m| m.max(b)));
    }

    /// Record visual optical-flow rates at exact exposure midpoint `t_mid_ns`.
    /// Returns `true` on the frame this detector newly flags `lagged_behind_video`.
    pub fn record_vis(&mut self, t_mid_ns: i64, vis_pan_dps: f64, vis_tilt_dps: f64) -> bool {
        if !vis_pan_dps.is_finite() || !vis_tilt_dps.is_finite() {
            return false;
        }
        let b = t_mid_ns.div_euclid(IMU_BIN_NS);
        let idx = b.rem_euclid(SYNC_RING as i64) as usize;
        let slot = &mut self.bins[idx];
        if slot.bin != b {
            *slot = SyncBin { bin: b, ..SyncBin::default() };
        }
        slot.vis_p_sum += vis_pan_dps;
        slot.vis_t_sum += vis_tilt_dps;
        slot.vis_n = slot.vis_n.saturating_add(1);
        self.max_bin = Some(self.max_bin.map_or(b, |m| m.max(b)));

        if self.lagged_behind_video {
            return false;
        }
        self.checks = self.checks.saturating_add(1);
        if self.checks % 4 != 0 {
            return false;
        }
        self.evaluate()
    }

    fn eval_axis(&self, start_b: i64, end_b: i64, tilt: bool, min_vis_std: f64) -> Option<(f64, f64)> {
        let mut best_lag: i64 = 0;
        let mut best_signed_r = 0.0f64;
        let mut abs_r_at = [0.0f64; 19]; // lag in -4..=+14 (index = lag + 4)

        for lag in -4i64..=14i64 {
            let (mut sx, mut sy) = (0.0, 0.0);
            let mut cnt = 0usize;
            for b in start_b..=end_b {
                let bg = b + lag;
                let sv = self.bins[b.rem_euclid(SYNC_RING as i64) as usize];
                let sg = self.bins[bg.rem_euclid(SYNC_RING as i64) as usize];
                if sv.bin == b && sv.vis_n > 0 && sg.bin == bg && sg.gyro_n > 0 {
                    let vx = if tilt { sv.vis_t_sum } else { sv.vis_p_sum } / f64::from(sv.vis_n);
                    let gy = if tilt { sg.gyro_t_sum } else { sg.gyro_p_sum } / f64::from(sg.gyro_n);
                    sx += vx;
                    sy += gy;
                    cnt += 1;
                }
            }
            if cnt < 18 {
                continue;
            }
            let mx = sx / cnt as f64;
            let my = sy / cnt as f64;
            let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
            for b in start_b..=end_b {
                let bg = b + lag;
                let sv = self.bins[b.rem_euclid(SYNC_RING as i64) as usize];
                let sg = self.bins[bg.rem_euclid(SYNC_RING as i64) as usize];
                if sv.bin == b && sv.vis_n > 0 && sg.bin == bg && sg.gyro_n > 0 {
                    let dx = (if tilt { sv.vis_t_sum } else { sv.vis_p_sum } / f64::from(sv.vis_n)) - mx;
                    let dy = (if tilt { sg.gyro_t_sum } else { sg.gyro_p_sum } / f64::from(sg.gyro_n)) - my;
                    sxx += dx * dx;
                    syy += dy * dy;
                    sxy += dx * dy;
                }
            }
            let std_x = (sxx / cnt as f64).sqrt();
            let std_y = (syy / cnt as f64).sqrt();
            // Reject 60 fps quiet-axis optical-flow + MEMS white noise while remaining
            // compatible with buggy rad/s browsers (12 dps == 0.21 rad/s > 0.18).
            if std_x < min_vis_std || std_y < 0.14 {
                continue;
            }
            let r = sxy / (sxx * syy).sqrt().max(1e-12);
            let ar = r.abs();
            abs_r_at[(lag + 4) as usize] = ar;
            if ar > best_signed_r.abs() {
                best_signed_r = r;
                best_lag = lag;
            }
        }
        if best_signed_r.abs() < 0.72 {
            return None;
        }
        let idx = (best_lag + 4) as usize;
        let mut frac = best_lag as f64;
        if idx > 0 && idx + 1 < abs_r_at.len() {
            let y0 = abs_r_at[idx - 1];
            let y1 = abs_r_at[idx];
            let y2 = abs_r_at[idx + 1];
            let denom = y0 - 2.0 * y1 + y2;
            if denom < -1e-6 {
                frac += (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            }
        }
        Some((best_signed_r, frac * (IMU_BIN_NS as f64 * 1e-6)))
    }

    fn update_axis_sign(
        vis_sign: &mut i8,
        votes: &mut (i8, u8),
        eval: Option<(f64, f64)>,
        min_abs_r: f64,
        max_abs_delay_ms: f64,
    ) {
        let Some((r_signed, delay_ms)) = eval else {
            return;
        };
        if r_signed.abs() < min_abs_r || delay_ms.abs() > max_abs_delay_ms {
            return;
        }
        let sgn = if r_signed > 0.0 { 1 } else { -1 };
        if r_signed.abs() >= 0.78 {
            *vis_sign = sgn;
            *votes = (sgn, 2);
        } else if votes.0 == sgn {
            votes.1 = votes.1.saturating_add(1);
            if votes.1 >= 2 {
                *vis_sign = sgn;
            }
        } else {
            *votes = (sgn, 1);
        }
    }

    fn evaluate(&mut self) -> bool {
        let Some(end_b) = self.max_bin else {
            return false;
        };
        let start_b = end_b - 95;
        let pan = self.eval_axis(start_b, end_b, false, 12.0);
        let tilt = self.eval_axis(start_b, end_b, true, 12.0);
        Self::update_axis_sign(&mut self.vis_pan_sign, &mut self.pan_sign_votes, pan, 0.72, 35.0);
        Self::update_axis_sign(&mut self.vis_tilt_sign, &mut self.tilt_sign_votes, tilt, 0.72, 35.0);
        // Once real-time sync is established on pan, allow gentler tilt nods (>= 7.5 dps) to
        // visually confirm tilt_sign at high correlation without relaxing lag-detection gates.
        if self.synced && self.vis_tilt_sign == 0 && tilt.is_none() {
            let gentle_tilt = self.eval_axis(start_b, end_b, true, 7.5);
            Self::update_axis_sign(
                &mut self.vis_tilt_sign,
                &mut self.tilt_sign_votes,
                gentle_tilt,
                0.82,
                25.0,
            );
        }
        let best = match (pan, tilt) {
            (Some(p), Some(t)) => {
                if p.0.abs() >= t.0.abs() {
                    Some(p)
                } else {
                    Some(t)
                }
            }
            (Some(p), None) => Some(p),
            (None, Some(t)) => Some(t),
            (None, None) => None,
        };
        let Some((best_r, delay_ms)) = best else {
            return false;
        };
        self.measured_delay_ms = delay_ms;
        // Real-time IMUs (native Android, ESP32 onboard IMU, HIL) correlate at |r| >= 0.84
        // with |delay_ms| <= 16 ms (zero H.264/WebKit IPC buffering). Delayed browser IMUs
        // (e.g. iOS Safari +28..+195 ms CoreMotion) fail this gate and stay cleanly open-loop.
        let lag_thresh_ms = if self.synced { 42.0 } else { 26.0 };
        if delay_ms > lag_thresh_ms {
            self.sync_votes = 0;
            self.lag_votes = self.lag_votes.saturating_add(1);
            if self.lag_votes >= 2 {
                self.lagged_behind_video = true;
                self.synced = false;
                self.vis_pan_sign = 0;
                self.vis_tilt_sign = 0;
                self.pan_sign_votes = (0, 0);
                self.tilt_sign_votes = (0, 0);
                return true;
            }
            false
        } else if delay_ms.abs() <= 16.0 && best_r.abs() >= 0.84 {
            self.lag_votes = 0;
            self.sync_votes = self.sync_votes.saturating_add(1);
            if self.sync_votes >= 2 {
                self.synced = true;
            }
            false
        } else {
            self.sync_votes = 0;
            false
        }
    }
}

/// Online PHD2-inspired Periodic Error Corrector & Heavy-Phone Gravity-Sag Learner.
///
/// Models repeatable angle-dependent actuator error `e(theta)` (where physical shaft angle
/// lags wire command by `phys = wire - e(theta)`) as a smooth 6-basis trigonometric sum:
///   - Optional gravity-sag / large-scale compliance (`cos(theta)`, `sin(theta)` — period 360 deg)
///   - 1st gear/potentiometer harmonic (`cos(6*theta)`, `sin(6*theta)` — period 60 deg)
///   - 2nd gear/potentiometer harmonic (`cos(12*theta)`, `sin(12*theta)` — period 30 deg)
///
/// Learns weights online from live calibrated gyro rate vs. delayed optical trajectory rate:
/// `(pos_vel_delayed - gyro_dps) / pos_vel_delayed == e'(theta) - ff'(theta)`.
/// Because residual error vanishes cleanly as `ff(theta) -> e(theta)`, convergence is
/// self-limiting with zero double-counting and zero target-motion assumptions.
#[derive(Clone, Copy, Debug)]
pub struct HarmonicPpec {
    /// Basis weights `[c_cos, c_sin, a1, b1, a2, b2]` in degrees.
    w: [f64; 6],
    max_corr_deg: f64,
    enable_gravity: bool,
    updates: u32,
}

impl HarmonicPpec {
    pub fn new(max_corr_deg: f64, enable_gravity: bool) -> Self {
        Self { w: [0.0; 6], max_corr_deg: max_corr_deg.max(0.0), enable_gravity, updates: 0 }
    }

    pub fn reset(&mut self) {
        self.w = [0.0; 6];
        self.updates = 0;
    }

    pub fn updates(&self) -> u32 {
        self.updates
    }

    /// Basis functions `phi(theta)` (dimensionless) and their derivatives `d(phi)/d(theta_deg)`
    /// (in `1/deg`, so `dot(w, dphi)` is dimensionless `d(e)/d(theta)`).
    #[inline]
    fn basis(&self, pos_deg: f64) -> ([f64; 6], [f64; 6]) {
        let th = pos_deg.to_radians();
        let d2r = std::f64::consts::PI / 180.0;
        let (sg, cg) = if self.enable_gravity { th.sin_cos() } else { (0.0, 0.0) };
        let (s1, c1) = (6.0 * th).sin_cos();
        let (s2, c2) = (12.0 * th).sin_cos();
        let phi = [
            if self.enable_gravity { cg } else { 0.0 },
            if self.enable_gravity { sg } else { 0.0 },
            c1,
            s1,
            c2,
            s2,
        ];
        let dphi = [
            if self.enable_gravity { -sg * d2r } else { 0.0 },
            if self.enable_gravity { cg * d2r } else { 0.0 },
            -6.0 * s1 * d2r,
            6.0 * c1 * d2r,
            -12.0 * s2 * d2r,
            12.0 * c2 * d2r,
        ];
        (phi, dphi)
    }

    /// Smooth angle-dependent feedforward compensation (deg) to add to `wire_pos`.
    #[inline]
    pub fn feedforward_deg(&self, pos_deg: f64) -> f64 {
        if self.max_corr_deg <= 0.0 || self.updates < 35 {
            return 0.0;
        }
        let (phi, _) = self.basis(pos_deg);
        let mut sum = 0.0;
        for i in 0..6 {
            sum += self.w[i] * phi[i];
        }
        // Smooth ramp-in over updates 35..75 so brief transients never inject phantom ripple.
        let ramp = ((f64::from(self.updates) - 35.0) / 40.0).clamp(0.0, 1.0);
        (sum * ramp).clamp(-self.max_corr_deg, self.max_corr_deg)
    }

    /// Update harmonic & gravity-sag weights from one delay-aligned quasi-steady velocity sample.
    /// Gates out high acceleration (`|delayed_accel_dpss| > 35`) so 1st-order motor lag during
    /// starts/stops is never mistaken for spatial gear ripple or gravity droop.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_rate(
        &mut self,
        delayed_pos_deg: f64,
        delayed_opt_vel_dps: f64,
        delayed_accel_dpss: f64,
        gyro_dps: f64,
        dt_s: f64,
        near_stop: bool,
        in_reversal: bool,
    ) {
        if self.max_corr_deg <= 0.0
            || near_stop
            || in_reversal
            || !delayed_pos_deg.is_finite()
            || !delayed_opt_vel_dps.is_finite()
            || !delayed_accel_dpss.is_finite()
            || !gyro_dps.is_finite()
        {
            return;
        }
        // Only learn during true quasi-steady cruise (1st-order motor accel lag `|a|*tau/|v| < 4%`).
        if delayed_opt_vel_dps.abs() < 18.0
            || delayed_accel_dpss.abs() > 16.0
            || delayed_accel_dpss.abs() > 0.65 * delayed_opt_vel_dps.abs()
            || gyro_dps * delayed_opt_vel_dps <= 0.0
        {
            return;
        }
        let raw_slope_err = (delayed_opt_vel_dps - gyro_dps) / delayed_opt_vel_dps;
        // Ignore sub-5% speed scatter (normal gyro noise / tiny linear lag residuals)
        // and gross slip/stall anomalies (>38%).
        if raw_slope_err.abs() < 0.05 || raw_slope_err > 0.38 {
            return;
        }
        let slope_err = raw_slope_err.clamp(-0.38, 0.38);
        let (_, dphi) = self.basis(delayed_pos_deg);
        let mut norm2 = 0.0;
        for &dp in &dphi {
            norm2 += dp * dp;
        }
        if norm2 < 1e-10 {
            return;
        }
        // Conservative NLMS step with L2 leakage keeps linear zero-ripple servos dead-flat.
        let mu = (0.18 * (dt_s / 0.01).clamp(0.2, 2.5)) / (norm2 + 0.004);
        let leak = (1.0 - 0.015 * dt_s).clamp(0.985, 1.0);
        let w_cap = self.max_corr_deg;
        for i in 0..6 {
            if dphi[i] != 0.0 {
                self.w[i] = (self.w[i] * leak + mu * slope_err * dphi[i]).clamp(-w_cap, w_cap);
            }
        }
        self.updates = self.updates.saturating_add(1);
    }
}

/// Online gearbox backlash / dead-play identifier.
///
/// Measures the exact physical wire displacement traversed on genuine direction reversals
/// between delayed reversal onset and gyro breakaway (`>= 4.0 dps`), adapting automatically
/// to worn MG996Rs (`~3.6 deg` play), fresh MG996Rs (`~1.6 deg`), and crisp digital bus
/// servos like STS3215 (`~0.15 deg`) without hardcoded guesses.
#[derive(Clone, Copy, Debug)]
pub struct BacklashId {
    max_half_play_deg: f64,
    armed: bool,
    dir: i8,
    wire_at_rev: f64,
    elapsed_s: f64,
    prev_delayed_dir: i8,
    learned_half_play_deg: Option<f64>,
    samples: u32,
}

impl BacklashId {
    pub fn new(max_half_play_deg: f64) -> Self {
        Self {
            max_half_play_deg: max_half_play_deg.max(0.05),
            armed: false,
            dir: 0,
            wire_at_rev: 0.0,
            elapsed_s: 0.0,
            prev_delayed_dir: 0,
            learned_half_play_deg: None,
            samples: 0,
        }
    }

    pub fn learned_half_play_deg(&self) -> Option<f64> {
        (self.samples >= 3).then_some(self.learned_half_play_deg?)
    }

    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Step once per control tick (`dt_s`, e.g. 0.01 s at 100 Hz) with delay-aligned
    /// wire position, delay-aligned optical velocity, and live calibrated gyro rate.
    pub fn observe(
        &mut self,
        delayed_wire_deg: f64,
        delayed_opt_vel_dps: f64,
        gyro_dps: f64,
        dt_s: f64,
        near_stop: bool,
    ) {
        if near_stop || !delayed_wire_deg.is_finite() || !gyro_dps.is_finite() {
            self.armed = false;
            return;
        }
        let cur_dir = if delayed_opt_vel_dps > 8.0 {
            1
        } else if delayed_opt_vel_dps < -8.0 {
            -1
        } else {
            0
        };
        // Detect fresh genuine reversal in the delay-aligned command stream.
        if cur_dir != 0 && self.prev_delayed_dir != 0 && cur_dir != self.prev_delayed_dir {
            self.armed = true;
            self.dir = cur_dir;
            self.wire_at_rev = delayed_wire_deg;
            self.elapsed_s = 0.0;
        }
        if cur_dir != 0 {
            self.prev_delayed_dir = cur_dir;
        }
        if !self.armed {
            return;
        }
        self.elapsed_s += dt_s;
        // Abort if reversal stalled (e.g. target stopped or hit hard-stop) or flipped back.
        if self.elapsed_s > 0.45 || (cur_dir != 0 && cur_dir != self.dir) {
            self.armed = false;
            return;
        }
        let aligned_gyro = gyro_dps * f64::from(self.dir);
        if aligned_gyro >= 2.2 {
            // Subtract ~0.22 deg dynamic ramp-to-breakaway margin so crisp low-play servos
            // (e.g. STS3215) don't overestimate dead-zone from 1st-order acceleration lag.
            let raw_play = (delayed_wire_deg - self.wire_at_rev) * f64::from(self.dir);
            let play_deg = (raw_play - 0.22).clamp(0.0, 2.0 * self.max_half_play_deg);
            let half = (0.5 * play_deg).clamp(0.05, self.max_half_play_deg);
            self.learned_half_play_deg = Some(match self.learned_half_play_deg {
                Some(prev) => 0.70 * prev + 0.30 * half,
                None => half,
            });
            self.samples = self.samples.saturating_add(1);
            self.armed = false;
        }
    }
}

/// Safe 2.35-second autonomous startup hardware self-calibration trajectory.
///
/// Sweeps pure pan (`+-12 deg`, 0.90 s), pauses (`0.25 s`), sweeps pure tilt (`+-9 deg`, 0.90 s),
/// and settles at center (`0.30 s`). Feeds `OnlineMountCal`, `PhoneImuCal`, `BacklashId`, and
/// `LaserAutoBoresight` simultaneously so swapped/backwards servos, bent non-orthogonal brackets,
/// crooked clamps, unknown lens FOVs, plant lag, and backlash are all identified before live
/// tracking begins. Never asserts the relay bit.
#[derive(Clone, Copy, Debug)]
pub struct StartupCalibrator {
    start_ns: Option<i64>,
    pan_amp_deg: f64,
    tilt_amp_deg: f64,
    done: bool,
}

impl Default for StartupCalibrator {
    fn default() -> Self {
        Self::new(12.0, 11.0)
    }
}

impl StartupCalibrator {
    pub fn new(pan_amp_deg: f64, tilt_amp_deg: f64) -> Self {
        Self {
            start_ns: None,
            pan_amp_deg: pan_amp_deg.clamp(4.0, 18.0),
            tilt_amp_deg: tilt_amp_deg.clamp(4.0, 14.0),
            done: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Returns `Some((pan_deg, tilt_deg, pan_vel_dps, tilt_vel_dps))` while calibrating,
    /// or `None` once the 3.05 s self-discovery sweep (0.65 s boot-neutral settle pre-roll +
    /// pure pan + pause + pure tilt + settle) has finished cleanly at `(0, 0)`.
    pub fn sample(&mut self, now_ns: i64) -> Option<(f64, f64, f64, f64)> {
        if self.done {
            return None;
        }
        let t0 = *self.start_ns.get_or_insert(now_ns);
        let t = ((now_ns - t0) as f64 * 1e-9).max(0.0);
        let two_pi = std::f64::consts::TAU;
        const T_PRE: f64 = 0.65;
        const T_PAN: f64 = 1.40;
        const T_GAP: f64 = 0.25;
        const T_TILT: f64 = 1.20;
        const T_SETTLE: f64 = 0.35;

        if t < T_PRE {
            // Hold logical center first so boot-neutral -> offset jump settles completely
            // before IMU cross-correlation and optical-flow excitation begin.
            Some((0.0, 0.0, 0.0, 0.0))
        } else if t < T_PRE + T_PAN {
            let u = t - T_PRE;
            let w = two_pi / T_PAN;
            let p = self.pan_amp_deg * (w * u).sin();
            let vp = self.pan_amp_deg * w * (w * u).cos();
            Some((p, 0.0, vp, 0.0))
        } else if t < T_PRE + T_PAN + T_GAP {
            Some((0.0, 0.0, 0.0, 0.0))
        } else if t < T_PRE + T_PAN + T_GAP + T_TILT {
            let u = t - (T_PRE + T_PAN + T_GAP);
            let w = two_pi / T_TILT;
            let ti = self.tilt_amp_deg * (w * u).sin();
            let vt = self.tilt_amp_deg * w * (w * u).cos();
            Some((0.0, ti, 0.0, vt))
        } else if t < T_PRE + T_PAN + T_GAP + T_TILT + T_SETTLE {
            Some((0.0, 0.0, 0.0, 0.0))
        } else {
            self.done = true;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mount_cal_recovers_crooked_roll_and_unknown_fov_without_laser() {
        // Simulate a phone clamped 18 deg crooked with a wider 1.25x pan / 1.18x tilt lens!
        let true_roll = 18.0f64.to_radians();
        let true_sp = 1.25;
        let true_st = 1.18;
        let (sr, cr) = true_roll.sin_cos();

        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -105.0, 60.0, -49.0, 73.0);
        let mut t_ns = 1_000_000_000i64;
        // Sweep pan & tilt smoothly (no reversals during each leg)
        for k in 0..45 {
            t_ns += 33_000_000;
            let (dp_deg, dt_deg): (f64, f64) = if k < 22 { (1.8, 0.2) } else { (0.2, 1.5) };
            let dp = dp_deg.to_radians();
            let dt = dt_deg.to_radians();
            let rot_p = cr * (true_sp * dp) - sr * (true_st * dt);
            let rot_t = sr * (true_sp * dp) + cr * (true_st * dt);
            cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_ns - 33_000_000,
                    t_curr_ns: t_ns,
                    rot_pan_rad: rot_p,
                    rot_tilt_rad: rot_t,
                    inliers: 10,
                    quality: 0.9,
                },
                dp,
                dt,
                0.0,
                0.0,
            );
        }
        let st = cal.status();
        assert!((st.roll_deg - 18.0).abs() < 1.0, "roll did not converge: {:.2} deg", st.roll_deg);
        assert!((st.scale_pan - true_sp).abs() < 0.05, "scale_pan: {:.3}", st.scale_pan);
        assert!((st.scale_tilt - true_st).abs() < 0.05, "scale_tilt: {:.3}", st.scale_tilt);

        // Verify correct_ray recovers true gimbal ray from crooked nominal camera ray!
        let true_gp = 8.0f64.to_radians();
        let true_gt = -4.0f64.to_radians();
        let nom_p = cr * (true_sp * true_gp) - sr * (true_st * true_gt);
        let nom_t = sr * (true_sp * true_gp) + cr * (true_st * true_gt);
        let (est_p, est_t) = cal.correct_ray(nom_p, nom_t);
        assert!((est_p.to_degrees() - 8.0).abs() < 0.35, "pan ray err: {:.2}", est_p.to_degrees());
        assert!((est_t.to_degrees() + 4.0).abs() < 0.35, "tilt ray err: {:.2}", est_t.to_degrees());
    }

    #[test]
    fn mount_cal_recovers_roll_from_pure_pan_alone() {
        let true_roll = -14.0f64.to_radians();
        let (sr, cr) = true_roll.sin_cos();
        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -105.0, 60.0, -49.0, 73.0);
        let mut t_ns = 1_000_000_000i64;
        for _ in 0..25 {
            t_ns += 33_000_000;
            let dp = 2.0f64.to_radians();
            cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_ns - 33_000_000,
                    t_curr_ns: t_ns,
                    rot_pan_rad: cr * dp,
                    rot_tilt_rad: sr * dp,
                    inliers: 8,
                    quality: 0.85,
                },
                dp,
                0.0,
                0.0,
                0.0,
            );
        }
        assert!(
            (cal.status().roll_deg - (-14.0)).abs() < 1.0,
            "pure pan should recover crooked roll, got {:.2}",
            cal.status().roll_deg
        );
    }

    #[test]
    fn mount_cal_detects_physical_endstop_stall() {
        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -110.0, 110.0, -73.0, 73.0);
        let mut t_ns = 1_000_000_000i64;
        for k in 0..8 {
            t_ns += 40_000_000;
            cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_ns - 40_000_000,
                    t_curr_ns: t_ns,
                    rot_pan_rad: 0.1f64.to_radians(), // stalled against physical stop!
                    rot_tilt_rad: 0.0,
                    inliers: 10,
                    quality: 0.9,
                },
                2.0f64.to_radians(),
                0.0,
                59.0 + k as f64 * 0.5,
                0.0,
            );
        }
        let (_, pan_max, _, _) = cal.limits_deg();
        assert!(pan_max <= 61.5, "expected endstop clamp near 60 deg, got {pan_max}");
    }

    #[test]
    fn mount_cal_ignores_unpowered_or_stalled_servo() {
        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -105.0, 60.0, -49.0, 73.0);
        let mut t_ns = 1_000_000_000i64;
        for _ in 0..30 {
            t_ns += 40_000_000;
            // Command slews +2.3 deg/frame while physical gimbal is unpowered (0.01 deg noise)
            cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_ns - 40_000_000,
                    t_curr_ns: t_ns,
                    rot_pan_rad: 0.01f64.to_radians(),
                    rot_tilt_rad: -0.02f64.to_radians(),
                    inliers: 15,
                    quality: 0.95,
                },
                2.3f64.to_radians(),
                0.0,
                15.0,
                0.0,
            );
        }
        let st = cal.status();
        assert_eq!(st.updates, 0, "unpowered/stalled servo must produce zero Jacobian updates");
        assert_eq!(st.roll_deg, 0.0);
        assert_eq!(st.scale_pan, 1.0);
        assert_eq!(st.scale_tilt, 1.0);
    }

    #[test]
    fn laser_auto_boresight_zeroes_phone_shift_and_rejects_clutter() {
        let mut lb = LaserAutoBoresight::new(LaserTrimConfig::default());
        let base_p = -1.3;
        let base_t = 3.18;
        // New phone shifted laser spot to (+3.2 deg, -2.8 deg) -> true boresight (-3.2, +2.8),
        // i.e. residual trim (-1.9, -0.38) deg. Simulate depth sweep along epipolar line.
        for k in 0..35 {
            let depth_shift = (k as f64 / 34.0 - 0.5) * 2.4;
            let lp = 3.2 + depth_shift;
            let lt = -2.8 + 0.16 * depth_shift;
            let (tp, tt) = lb.trim_deg();
            let cur_p = base_p + tp - depth_shift; // parallax model tracks depth shift
            let cur_t = base_t + tt - 0.16 * depth_shift;
            assert!(lb.observe(lp, lt, cur_p, cur_t, 0.9));
        }
        let (tp, tt) = lb.trim_deg();
        assert!((tp - (-1.9)).abs() < 0.2, "pan trim={tp:.3}");
        assert!((tt - (-0.38)).abs() < 0.2, "tilt trim={tt:.3}");

        // Reject a fake red poster 5 deg off the epipolar line!
        let ok = lb.observe(3.2, 2.2, base_p + tp, base_t + tt, 0.95);
        assert!(!ok, "out-of-epipolar red clutter must be rejected");
        assert!(lb.rejected_count() >= 1);
    }

    #[test]
    fn phone_imu_cal_locks_crooked_phone_inverted_sign_and_exact_plant_lag() {
        // Simulate a phone clamped 22 deg crooked in landscape with inverted gyro polarity
        // and a real 160 ms servo plant lag (like 4.8 V MG996R).
        let roll = 22.0f64.to_radians();
        let (sr, cr) = roll.sin_cos();
        // True gravity in phone body frame (landscape rotated 22 deg)
        let g_true = [sr * 9.81, cr * 9.81, 0.0];
        let u_pan_true = [sr, cr, 0.0];
        let u_tilt_true = [cr, -sr, 0.0]; // g x [0,0,1]

        let mut cal = PhoneImuCal::new();
        let mut cmd_hist = [0.0f64; 200];
        let mut cmd_t_hist = [0.0f64; 200];
        let lag_steps = 8usize; // 8 * 20 ms = 160 ms lag!
        let mut last_out = None;
        for k in 0..110 {
            let t_ns = (k as i64) * 20_000_000;
            let t_s = t_ns as f64 * 1e-9;
            // Smooth multi-frequency pan & tilt excitation
            let cmd_p = 35.0 * (2.5 * t_s).sin() + 18.0 * (5.2 * t_s).cos();
            let cmd_t = 22.0 * (3.1 * t_s + 0.4).sin();
            cmd_hist[k] = cmd_p;
            cmd_t_hist[k] = cmd_t;
            let phys_p = if k >= lag_steps { cmd_hist[k - lag_steps] } else { 0.0 };
            let phys_t = if k >= lag_steps { cmd_t_hist[k - lag_steps] } else { 0.0 };
            // Inverted Safari/Android sign: pan=-phys_p, tilt=+phys_t along crooked 3D axes
            let gyro_dps = [
                -phys_p * u_pan_true[0] + phys_t * u_tilt_true[0] + 0.15,
                -phys_p * u_pan_true[1] + phys_t * u_tilt_true[1] - 0.10,
                0.05,
            ];
            last_out = cal.observe(RawImuSample { t_ns, gyro_dps, accel_mps2: g_true }, cmd_p, cmd_t);
        }
        let st = cal.status();
        assert!(st.gravity_ready);
        assert!(st.pan_locked && st.tilt_locked, "status={st:?}");
        assert_eq!(st.pan_sign, -1, "must recover inverted pan gyro sign");
        assert_eq!(st.tilt_sign, 1, "must recover tilt gyro sign");
        assert!((st.clamp_roll_deg - 22.0).abs() < 1.0, "roll={:.2}", st.clamp_roll_deg);
        assert!((st.pan_lag_ms - 160.0).abs() < 25.0, "lag={:.1} ms", st.pan_lag_ms);
        let (pr, tr) = last_out.expect("calibrated gyro output");
        let exp_p = cmd_hist[109 - lag_steps];
        let exp_t = cmd_t_hist[109 - lag_steps];
        assert!((pr.to_degrees() - exp_p).abs() < 1.5, "pan rate {:.2} vs {:.2}", pr.to_degrees(), exp_p);
        assert!((tr.to_degrees() - exp_t).abs() < 1.5, "tilt rate {:.2} vs {:.2}", tr.to_degrees(), exp_t);
    }

    #[test]
    fn mount_cal_gravity_seed_aligns_crooked_clamp_immediately_and_yields_to_flow() {
        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -105.0, 60.0, -49.0, 73.0);
        // Simulate 8 gravity-ready IMU samples at +20 deg crooked clamp before any gimbal motion.
        for _ in 0..8 {
            cal.seed_gravity_roll(20.0);
        }
        let st = cal.status();
        assert_eq!(st.updates, 0, "gravity seeding must not count as optical-flow updates");
        assert!((st.roll_deg - 20.0).abs() < 0.2, "expected ~20 deg seeded roll, got {:.2}", st.roll_deg);

        // Verify correct_ray immediately de-rotates rays with zero background texture.
        let r = 20.0f64.to_radians();
        let (sr, cr) = r.sin_cos();
        let gp = 10.0f64.to_radians();
        let (est_p, est_t) = cal.correct_ray(cr * gp, sr * gp);
        assert!((est_p.to_degrees() - 10.0).abs() < 0.15);
        assert!(est_t.to_degrees().abs() < 0.15);

        // Once optical-flow sweeps arrive (e.g. tilted tripod where true optical roll is +12 deg),
        // gravity seeding immediately yields (`updates > 0`) and optical-flow RLS takes ownership.
        let true_r = 12.0f64.to_radians();
        let (sr2, cr2) = true_r.sin_cos();
        let mut t_ns = 1_000_000_000i64;
        for _ in 0..25 {
            t_ns += 33_000_000;
            let dp = 2.0f64.to_radians();
            cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_ns - 33_000_000,
                    t_curr_ns: t_ns,
                    rot_pan_rad: cr2 * dp,
                    rot_tilt_rad: sr2 * dp,
                    inliers: 10,
                    quality: 0.9,
                },
                dp,
                0.0,
                0.0,
                0.0,
            );
            // Subsequent gravity seeds must be ignored once optical flow has taken ownership.
            cal.seed_gravity_roll(20.0);
        }
        assert!(
            (cal.status().roll_deg - 12.0).abs() < 1.0,
            "optical flow should override gravity prior, got {:.2}",
            cal.status().roll_deg
        );
    }

    #[test]
    fn mount_cal_auto_flips_reversed_servo_and_recovers_bent_non_orthogonal_bracket() {
        // Brutal hardware misalignment:
        // - Pan servo mounted 100% BACKWARDS (pan_sign = -1) + 270 deg servo throw (1.50x scale)!
        // - Tilt bracket BENT 12 deg non-orthogonal (theta_pan = +18 deg, theta_tilt = +30 deg)!
        // - Wide lens on tilt (0.78x scale)!
        let th_p = 18.0f64.to_radians();
        let th_t = 30.0f64.to_radians();
        let sp = 1.50;
        let st_s = 0.78;
        let (sp_s, cp_s) = th_p.sin_cos();
        let (st_sin, ct_cos) = th_t.sin_cos();
        // True forward Jacobian: col0 = -1.50*[cos 18, sin 18], col1 = +0.78*[-sin 30, cos 30]
        let true_w = [[-sp * cp_s, -st_s * st_sin], [-sp * sp_s, st_s * ct_cos]];

        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -105.0, 60.0, -49.0, 73.0);
        let mut t_ns = 1_000_000_000i64;
        let mut flipped = false;
        for k in 0..60 {
            t_ns += 33_000_000;
            // Alternate pan-dominant and tilt-dominant sweeps
            let (dp_deg, dt_deg): (f64, f64) = if k < 30 { (2.0, 0.1) } else { (0.1, 2.0) };
            let dp = dp_deg.to_radians();
            let dt = dt_deg.to_radians();
            let rot_p = true_w[0][0] * dp + true_w[0][1] * dt;
            let rot_t = true_w[1][0] * dp + true_w[1][1] * dt;
            if cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_ns - 33_000_000,
                    t_curr_ns: t_ns,
                    rot_pan_rad: rot_p,
                    rot_tilt_rad: rot_t,
                    inliers: 12,
                    quality: 0.92,
                },
                dp,
                dt,
                0.0,
                0.0,
            ) {
                flipped = true;
            }
        }
        assert!(flipped, "reversed pan servo must trigger automatic polarity flip");
        let st = cal.status();
        assert_eq!(st.pan_sign, -1, "pan_sign should auto-flip to -1");
        assert_eq!(st.tilt_sign, 1, "tilt_sign should remain +1");
        assert!((st.roll_deg - 24.0).abs() < 1.5, "mean roll={:.2}", st.roll_deg);
        assert!((st.skew_deg - 12.0).abs() < 1.8, "bracket skew={:.2}", st.skew_deg);
        assert!((st.scale_pan - sp).abs() < 0.08, "scale_pan={:.3}", st.scale_pan);
        assert!((st.scale_tilt - st_s).abs() < 0.06, "scale_tilt={:.3}", st.scale_tilt);

        // Verify exact inverse recovers commanded pan/tilt from crooked+bent+reversed nominal ray!
        let cmd_p = -6.0f64.to_radians();
        let cmd_t = 5.0f64.to_radians();
        let nom_p = true_w[0][0] * cmd_p + true_w[0][1] * cmd_t;
        let nom_t = true_w[1][0] * cmd_p + true_w[1][1] * cmd_t;
        let (est_p, est_t) = cal.correct_ray(nom_p, nom_t);
        assert!((est_p.to_degrees() - (-6.0)).abs() < 0.35, "est_p={:.2}", est_p.to_degrees());
        assert!((est_t.to_degrees() - 5.0).abs() < 0.35, "est_t={:.2}", est_t.to_degrees());
    }

    #[test]
    fn mount_cal_imu_stall_catches_crooked_horn_endstop_at_16_deg() {
        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -110.0, 110.0, -73.0, 73.0);
        // Simulate 450 ms of sustained outward push (+35 dps) against a crooked-horn hard stop at +16.5 deg
        // while normal 140 ms dead-time must NOT trigger a false clamp.
        for k in 0..10 {
            cal.observe_imu_stall(k * 10_000_000, 0.14, 35.0, 0.0, 1.0, 0.0, 16.5, 0.0);
        }
        assert_eq!(cal.limits_deg().1, 110.0, "100 ms dead-time must NOT false-clamp endstop");
        for k in 10..55 {
            cal.observe_imu_stall(k * 10_000_000, 0.14, 35.0, 0.0, 1.0, 0.0, 16.5, 0.0);
        }
        let (_, pan_max, _, _) = cal.limits_deg();
        assert!(pan_max <= 16.0, "expected IMU stall clamp near 15 deg, got {pan_max:.2}");
    }

    #[test]
    fn phone_imu_cal_auto_fixes_rad_per_sec_browser_quirk() {
        let mut cal = PhoneImuCal::new();
        let mut cmd_hist = [0.0f64; 100];
        let lag_steps = 4usize; // 80 ms
        for k in 0..80 {
            let t_ns = (k as i64) * 20_000_000;
            let t_s = t_ns as f64 * 1e-9;
            let cmd_p = 40.0 * (3.0 * t_s).sin();
            cmd_hist[k] = cmd_p;
            let phys_p_rad = if k >= lag_steps { cmd_hist[k - lag_steps].to_radians() } else { 0.0 };
            // Buggy browser emits rad/s instead of deg/s!
            cal.observe(
                RawImuSample { t_ns, gyro_dps: [0.0, phys_p_rad, 0.0], accel_mps2: [0.0, 9.81, 0.0] },
                cmd_p,
                0.0,
            );
        }
        let st = cal.status();
        assert!(st.pan_locked, "status={st:?}");
        assert!((st.gyro_scale - (180.0 / std::f64::consts::PI)).abs() < 1.0, "scale={}", st.gyro_scale);
    }

    #[test]
    fn harmonic_ppec_learns_heavy_phone_gravity_sag_and_gear_ripple_from_gyro() {
        // Simulate a heavy phone causing 3.8 deg cos(theta) gravity droop + 1.1 deg 60-deg gear ripple:
        // phys = wire - e(pos), where e(pos) = 3.8 * cos(pos) + 1.1 * sin(6*pos).
        let true_e = |pos_deg: f64| -> f64 {
            let th = pos_deg.to_radians();
            3.8 * th.cos() + 1.1 * (6.0 * th).sin()
        };
        let mut ppec = HarmonicPpec::new(4.5, true);
        let dt = 0.01;
        let mut pos = -35.0f64;
        let mut prev_phys = pos - true_e(pos);
        // Sweep back and forth smoothly with constant-velocity cruise plateaus across [-35, +35] deg
        let mut prev_vel = 0.0;
        let mut dir = 1.0f64;
        for _ in 0..2200 {
            if pos >= 34.0 {
                dir = -1.0;
            } else if pos <= -34.0 {
                dir = 1.0;
            }
            let target_vel = dir * 28.0;
            let vel = prev_vel + (target_vel - prev_vel).clamp(-60.0 * dt, 60.0 * dt);
            let acc = (vel - prev_vel) / dt;
            prev_vel = vel;
            pos = (pos + vel * dt).clamp(-35.0, 35.0);
            let wire = pos + ppec.feedforward_deg(pos);
            let phys = wire - true_e(pos);
            let gyro_dps = (phys - prev_phys) / dt;
            prev_phys = phys;
            ppec.observe_rate(pos, vel, acc, gyro_dps, dt, false, false);
        }
        // Verify residual tracking error (up to a harmless constant DC shift, since rate-only
        // PPEC learns shape/slope e(theta) - e(0)) drops dramatically across [-30, +30] deg!
        let mut raw_var = 0.0;
        let mut comp_var = 0.0;
        let mut raw_mean = 0.0;
        let mut comp_mean = 0.0;
        let pts: Vec<f64> = (-30..=30).map(f64::from).collect();
        for &p in &pts {
            raw_mean += true_e(p);
            comp_mean += true_e(p) - ppec.feedforward_deg(p);
        }
        raw_mean /= pts.len() as f64;
        comp_mean /= pts.len() as f64;
        for &p in &pts {
            let r = true_e(p) - raw_mean;
            let c = (true_e(p) - ppec.feedforward_deg(p)) - comp_mean;
            raw_var += r * r;
            comp_var += c * c;
        }
        let raw_rms = (raw_var / pts.len() as f64).sqrt();
        let comp_rms = (comp_var / pts.len() as f64).sqrt();
        assert!(
            comp_rms < 0.30 * raw_rms,
            "PPEC should slash gravity-sag + gear-ripple RMS by >70%: raw={raw_rms:.2}d -> comp={comp_rms:.2}d"
        );
    }

    #[test]
    fn backlash_id_distinguishes_worn_mg996r_from_crisp_sts3215() {
        let measure = |true_half_play: f64| -> f64 {
            let mut bid = BacklashId::new(1.80);
            let dt = 0.01;
            let mut wire = 0.0f64;
            let mut gear = 0.0f64;
            let mut prev_gear = 0.0f64;
            for k in 0..800 {
                let t = k as f64 * dt;
                // Triangle-ish smooth reversals at +-30 dps
                let vel = 30.0 * (2.6 * t).sin();
                wire += vel * dt;
                if wire - gear > true_half_play {
                    gear = wire - true_half_play;
                } else if gear - wire > true_half_play {
                    gear = wire + true_half_play;
                }
                let gyro_dps = (gear - prev_gear) / dt;
                prev_gear = gear;
                bid.observe(wire, vel, gyro_dps, dt, false);
            }
            bid.learned_half_play_deg().expect("learned half play")
        };

        let worn = measure(1.60); // 3.2 deg total play (worn MG996R)
        let crisp = measure(0.12); // 0.24 deg total play (STS3215)
        assert!((worn - 1.60).abs() < 0.35, "worn MG996R half-play={worn:.2}");
        assert!(crisp < 0.35, "crisp STS3215 half-play={crisp:.2}");
        assert!(worn > crisp + 1.0, "must cleanly separate worn ({worn:.2}) vs crisp ({crisp:.2})");
    }

    #[test]
    fn mount_cal_rejects_blank_wall_barrel_aperture_roll_drift_when_gravity_is_ready() {
        // Real hardware regression from iphone_selfcal_1: level phone (clamp_roll=-0.7 deg)
        // viewing a blank white wall + stationary turret barrel + 30-deg diagonal laptop edge.
        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -105.0, 60.0, -49.0, 73.0);
        for _ in 0..8 {
            cal.seed_gravity_roll(-0.7);
        }
        let bogus_ang = (-30.0f64).to_radians();
        let (sb, cb) = bogus_ang.sin_cos();
        let mut t_ns = 1_000_000_000i64;
        for _ in 0..10 {
            t_ns += 33_000_000;
            let dp = 1.6f64.to_radians();
            cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_ns - 33_000_000,
                    t_curr_ns: t_ns,
                    rot_pan_rad: cb * 1.38 * dp,
                    rot_tilt_rad: sb * 1.38 * dp,
                    inliers: 6,
                    quality: 0.70,
                },
                dp,
                0.0,
                5.0,
                0.0,
            );
        }
        let st = cal.status();
        assert!(
            (st.roll_deg - (-0.7)).abs() < 2.0 && st.updates == 0,
            "blank-wall 30d aperture outlier must not corrupt gravity-anchored roll: {st:?}"
        );
    }

    #[test]
    fn startup_calibrator_completes_cleanly_within_3_2_seconds() {
        let mut sc = StartupCalibrator::default();
        let mut saw_pre = false;
        let mut saw_pan = false;
        let mut saw_tilt = false;
        for k in 0..140i64 {
            let t_ns = 1_000_000_000 + k * 30_000_000;
            if let Some((p, t, _, _)) = sc.sample(t_ns) {
                if k < 20 {
                    assert_eq!((p, t), (0.0, 0.0), "pre-roll must hold logical center");
                    saw_pre = true;
                }
                if p.abs() > 8.0 {
                    assert_eq!(t, 0.0, "pan sweep must keep tilt at zero");
                    saw_pan = true;
                }
                if t.abs() > 6.0 {
                    assert_eq!(p, 0.0, "tilt sweep must keep pan at zero");
                    saw_tilt = true;
                }
            }
        }
        assert!(saw_pre && saw_pan && saw_tilt && sc.is_done());
    }

    #[test]
    fn video_plant_lag_id_recovers_asymmetric_pan_and_tilt_lag() {
        let mut vl = VideoPlantLagId::new();
        let mut cmd_p = [0.0f64; 120];
        let mut cmd_t = [0.0f64; 120];
        let lag_p = 8usize; // 160 ms
        let lag_t = 6usize; // 120 ms
        for k in 0..120 {
            let t_ns = 1_000_000_000 + (k as i64) * 20_000_000;
            let t_s = k as f64 * 0.020;
            cmd_p[k] = 45.0 * (3.1 * t_s).sin() + 15.0 * (5.4 * t_s).cos();
            cmd_t[k] = 35.0 * (2.8 * t_s + 0.5).sin();
            let vis_p = if k >= lag_p { cmd_p[k - lag_p] } else { 0.0 };
            let vis_t = if k >= lag_t { cmd_t[k - lag_t] } else { 0.0 };
            vl.observe(t_ns, cmd_p[k], cmd_t[k], vis_p, vis_t);
        }
        let lp = vl.pan_lag_s().expect("pan lag") * 1e3;
        let lt = vl.tilt_lag_s().expect("tilt lag") * 1e3;
        assert!((lp - 160.0).abs() < 20.0, "pan_lag={lp:.1} ms");
        assert!((lt - 120.0).abs() < 20.0, "tilt_lag={lt:.1} ms");
    }

    #[test]
    fn phone_imu_cal_gates_bursty_220ms_http_stream_while_keeping_gravity_roll() {
        let roll = 12.0f64.to_radians();
        let (sr, cr) = roll.sin_cos();
        let g = [sr * 9.81, cr * 9.81, 0.0];
        let mut cal = PhoneImuCal::new();
        // Simulate 10 HTTP bursts arriving 220 ms apart (13 samples each, like iOS Safari).
        for burst in 0..10i64 {
            let arrived_ns = 1_000_000_000 + (burst + 1) * 220_000_000;
            for j in 0..13i64 {
                let t_ns = arrived_ns - (12 - j) * 16_666_667;
                cal.observe_with_arrival(
                    RawImuSample { t_ns, gyro_dps: [0.0, 0.0, 0.0], accel_mps2: g },
                    arrived_ns,
                    0.0,
                    0.0,
                );
            }
        }
        assert!(cal.status().gravity_ready, "gravity roll must still lock on bursty HTTP");
        assert!((cal.status().clamp_roll_deg - 12.0).abs() < 1.0);
        assert!(!cal.is_stream_continuous(), "220 ms bursty HTTP stream must be gated off real-time fusion");
    }

    #[test]
    fn mount_cal_does_not_false_flip_on_220ms_lag_reversal_at_60fps() {
        // Real hardware regression from iphone_selfcal_5: normal (+1) servo with 220 ms lag
        // reversing at 60 fps produces 7 consecutive opposite-sign frames (~116 ms) right
        // after a command reversal; time+travel gating + 220 ms reversal blanking must hold +1.
        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -105.0, 60.0, -49.0, 73.0);
        let mut t_ns = 1_000_000_000i64;
        // Brief positive motion so prev_sign=+1 is established, then reversal to negative command
        // while delayed physical servo still coasts positive for 120 ms (7 frames @ 60 fps).
        t_ns += 16_666_667;
        cal.observe(
            BackgroundMotion {
                t_prev_ns: t_ns - 16_666_667,
                t_curr_ns: t_ns,
                rot_pan_rad: 0.1f64.to_radians(),
                rot_tilt_rad: 0.0,
                inliers: 10,
                quality: 0.9,
            },
            0.8f64.to_radians(),
            0.0,
            2.0,
            0.0,
        );
        for _ in 0..7 {
            t_ns += 16_666_667;
            let flipped = cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_ns - 16_666_667,
                    t_curr_ns: t_ns,
                    rot_pan_rad: 0.9f64.to_radians(),
                    rot_tilt_rad: 0.0,
                    inliers: 10,
                    quality: 0.9,
                },
                (-0.9f64).to_radians(),
                0.0,
                1.0,
                0.0,
            );
            assert!(!flipped, "lagged reversal overhang at 60 fps must never false-flip pan_sign");
        }
        assert_eq!(cal.status().pan_sign, 1);
    }

    #[test]
    fn phone_imu_cal_background_free_watchdog_catches_inverted_verified_axis() {
        let mut cal = PhoneImuCal::new();
        // Force an inverted visually-verified pan_sign = -1 (like Take 12's inverted lock)
        // when physical gyro is actually POSITIVE (+1) relative to commanded velocity.
        cal.apply_visual_signs(-1, 0);
        assert_eq!(cal.status().pan_sign, -1);
        assert!(cal.axis_vis_verified().0);

        let mut cmd_hist = [0.0f64; 140];
        let lag_steps = 7usize; // 140 ms MG996R lag
        let mut faulted = false;
        for k in 0..140 {
            let t_ns = 1_000_000_000 + (k as i64) * 20_000_000;
            let t_s = k as f64 * 0.020;
            let cmd_p = 42.0 * (2.9 * t_s).sin() + 14.0 * (4.7 * t_s).cos();
            cmd_hist[k] = cmd_p;
            let phys_p = if k >= lag_steps { cmd_hist[k - lag_steps] } else { 0.0 };
            // True gyro aligns with +cmd_p, opposing the poisoned pan_sign = -1!
            cal.observe(
                RawImuSample { t_ns, gyro_dps: [0.0, phys_p, 0.0], accel_mps2: [0.0, 9.81, 0.0] },
                cmd_p,
                0.0,
            );
            if cal.take_sign_fault() {
                faulted = true;
                break;
            }
        }
        assert!(faulted, "background-free watchdog must trip on sustained inverted cmd_vel <-> gyro");
        assert_eq!(cal.status().pan_sign, 1, "watchdog must flip pan_sign to true +1");
        assert!(!cal.axis_vis_verified().0, "watchdog must require fresh visual confirmation before re-fusing");
    }

    #[test]
    fn mount_cal_resists_mg996r_stick_slip_scale_inflation() {
        // Reproduce Take 15's 60 FPS analog MG996R stick-slip: servo stalls for 2 frames (0 deg),
        // then snaps forward 3x on frame 3 across a 12 deg sweep (true physical scale = 1.00).
        // Per-frame rejection of stuck frames previously inflated scale_pan -> 1.62;
        // unidirectional macro-displacement accumulation must recover true 1.00 +- 0.05!
        let mut cal = OnlineMountCal::new(MountCalConfig::default(), -105.0, 60.0, -49.0, 73.0);
        let mut t_ns = 1_000_000_000i64;
        let mut stuck_acc = 0.0f64;
        for k in 0..90 {
            let t_prev = t_ns;
            t_ns += 16_666_667;
            // Smooth unidirectional pan leg (+0.85 deg/frame) then tilt leg (+0.75 deg/frame)
            let (dp_deg, dt_deg) = if k < 45 { (0.85, 0.0) } else { (0.0, 0.75) };
            let (rot_p_deg, rot_t_deg) = if k < 45 {
                stuck_acc += dp_deg;
                if k % 3 == 2 {
                    let snap = stuck_acc;
                    stuck_acc = 0.0;
                    (snap, 0.0)
                } else {
                    (0.0, 0.0)
                }
            } else {
                if k == 45 {
                    stuck_acc = 0.0;
                }
                stuck_acc += dt_deg;
                if k % 3 == 2 {
                    let snap = stuck_acc;
                    stuck_acc = 0.0;
                    (0.0, snap)
                } else {
                    (0.0, 0.0)
                }
            };
            cal.observe(
                BackgroundMotion {
                    t_prev_ns: t_prev,
                    t_curr_ns: t_ns,
                    rot_pan_rad: rot_p_deg.to_radians(),
                    rot_tilt_rad: rot_t_deg.to_radians(),
                    inliers: 10,
                    quality: 0.9,
                },
                dp_deg.to_radians(),
                dt_deg.to_radians(),
                0.0,
                0.0,
            );
        }
        let st = cal.status();
        assert!(
            (st.scale_pan - 1.0).abs() < 0.06,
            "stick-slip must NOT inflate scale_pan (Take 15 got 1.62), got {:.3}",
            st.scale_pan
        );
        assert!(
            (st.scale_tilt - 1.0).abs() < 0.06,
            "stick-slip must NOT inflate scale_tilt, got {:.3}",
            st.scale_tilt
        );
        assert!(st.updates >= 12, "expected >=12 macro-step updates, got {}", st.updates);
    }

    #[test]
    fn phone_imu_cal_does_not_false_trip_rad_s_on_stationary_servo() {
        // Reproduce Take 16's transient UDP blackout: command sweeps at 45 dps while physical
        // camera sits stationary with 0.12 dps vibration. Must keep gyro_scale == 1.0 and
        // report is_physically_stationary() so OnlineMountCal cannot false-flip polarity!
        let mut cal = PhoneImuCal::new();
        for k in 0..120 {
            let t_ns = 1_000_000_000 + (k as i64) * 20_000_000;
            let t_s = k as f64 * 0.020;
            let cmd_p = 45.0 * (2.5 * t_s).sin();
            let vib = 0.12 * (2.5 * t_s - 0.12).sin();
            cal.observe(
                RawImuSample { t_ns, gyro_dps: [0.0, vib, 0.0], accel_mps2: [0.0, 9.81, 0.0] },
                cmd_p,
                0.0,
            );
        }
        let st = cal.status();
        assert!(
            (st.gyro_scale - 1.0).abs() < 1e-6,
            "stationary servo must NOT trigger 57.3x rad/s scale: {}",
            st.gyro_scale
        );
        assert!(
            cal.is_physically_stationary(),
            "stationary 0.12 dps camera must be detected as physically stationary"
        );
    }
}
