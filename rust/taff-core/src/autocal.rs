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
            reversal_blank_s: 0.10,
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
    /// Consecutive frames proving opposite-sign pan/tilt physical motion (triggers auto-flip).
    neg_votes: (u32, u32),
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
            polarity_flips: 0,
            prev_sign: (0, 0),
            last_reversal_ns: (i64::MIN / 4, i64::MIN / 4),
            pan_min_deg,
            pan_max_deg,
            tilt_min_deg,
            tilt_max_deg,
            stall_counts: [0; 4],
            imu_stall_since_ns: [None; 4],
        }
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
        if !self.cfg.enabled || self.updates > 0 || !roll_deg.is_finite() {
            return;
        }
        let max_r = self.cfg.max_roll_deg.to_radians();
        let target = roll_deg.to_radians().clamp(-max_r, max_r);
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
            return false;
        }

        let step_deg = dp_deg.hypot(dt_deg);
        if step_deg < self.cfg.min_step_deg || step_deg > self.cfg.max_step_deg {
            return false;
        }
        if (dp_deg.abs() > 0.3 && rev_pan) || (dt_deg.abs() > 0.3 && rev_tilt) {
            return false;
        }

        // Guard against unpowered/stalled servo: require real physical optical rotation.
        let obs_rad = bg.rot_pan_rad.hypot(bg.rot_tilt_rad);
        let step_rad = d_pan_rad.hypot(d_tilt_rad);
        if obs_rad < (0.35 * step_rad).max(0.25f64.to_radians()) {
            return false;
        }

        // Compare observed optical rotation against signed command direction (independent of
        // per-axis scale anisotropy so normal tracking keeps strict outlier rejection while
        // crooked mounts up to +-45 deg and reversed servos are still cleanly identified).
        let sp_s = f64::from(self.pan_sign) * d_pan_rad;
        let st_s = f64::from(self.tilt_sign) * d_tilt_rad;
        let cos_align = (bg.rot_pan_rad * sp_s + bg.rot_tilt_rad * st_s) / (obs_rad * step_rad);

        // Automatic servo polarity discovery: if a servo was mounted/wired backwards,
        // consecutive dominant-axis frames with strong opposite rotation (`cos < -0.50`)
        // immediately flip that axis's polarity instead of running away into the hard stop.
        // Once an axis has already proved positive polarity in this session, require >= 12
        // consecutive negative frames (~400 ms) so normal 150 ms servo lag on fast reversals
        // can never falsely flip polarity mid-run.
        if self.cfg.auto_polarity && cos_align < -0.50 {
            let pan_dom = dp_deg.abs() > (1.8 * dt_deg.abs()).max(0.6);
            let tilt_dom = dt_deg.abs() > (1.8 * dp_deg.abs()).max(0.6);
            let need_pan = if self.pos_confirmed.0 == 0 { 3 } else { 12 };
            let need_tilt = if self.pos_confirmed.1 == 0 { 3 } else { 12 };
            if pan_dom {
                self.neg_votes.0 += 1;
                self.neg_votes.1 = 0;
                if self.neg_votes.0 >= need_pan {
                    self.pan_sign = -self.pan_sign;
                    self.neg_votes = (0, 0);
                    self.pos_confirmed.0 = 0;
                    self.polarity_flips = self.polarity_flips.saturating_add(1);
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
                self.neg_votes.0 = 0;
                if self.neg_votes.1 >= need_tilt {
                    self.tilt_sign = -self.tilt_sign;
                    self.neg_votes = (0, 0);
                    self.pos_confirmed.1 = 0;
                    self.polarity_flips = self.polarity_flips.saturating_add(1);
                    self.rebuild_matrices();
                    self.w[0][1] = self.fwd[0][1];
                    self.w[1][1] = self.fwd[1][1];
                    self.p[1][1] = 0.08;
                    self.p[0][1] = 0.0;
                    self.p[1][0] = 0.0;
                    return true;
                }
            }
            return false;
        }
        self.neg_votes = (0, 0);

        if cos_align < 0.50 {
            return false;
        }

        // Reject gross foreground/blur outliers against the current model prediction.
        let pred_p = self.w[0][0] * d_pan_rad + self.w[0][1] * d_tilt_rad;
        let pred_t = self.w[1][0] * d_pan_rad + self.w[1][1] * d_tilt_rad;
        let err_p = bg.rot_pan_rad - pred_p;
        let err_t = bg.rot_tilt_rad - pred_t;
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

        // RLS update for W (2x2) where y = W * x.
        let x = [d_pan_rad, d_tilt_rad];
        let px = [self.p[0][0] * x[0] + self.p[0][1] * x[1], self.p[1][0] * x[0] + self.p[1][1] * x[1]];
        let r_var = (0.35f64.to_radians()).powi(2) / bg.quality.clamp(0.4, 1.0);
        let denom = self.cfg.lambda * r_var + x[0] * px[0] + x[1] * px[1];
        if denom <= 1e-12 {
            return false;
        }
        let k = [px[0] / denom, px[1] / denom];
        self.w[0][0] += k[0] * err_p;
        self.w[0][1] += k[1] * err_p;
        self.w[1][0] += k[0] * err_t;
        self.w[1][1] += k[1] * err_t;

        // Update covariance P = (P - k * (x^T * P)) / lambda with diagonal floor & cap.
        let xp = [x[0] * self.p[0][0] + x[1] * self.p[1][0], x[0] * self.p[0][1] + x[1] * self.p[1][1]];
        let inv_l = 1.0 / self.cfg.lambda;
        for r in 0..2 {
            for c in 0..2 {
                self.p[r][c] = (self.p[r][c] - k[r] * xp[c]) * inv_l;
            }
        }
        let off = 0.5 * (self.p[0][1] + self.p[1][0]);
        self.p[0][0] = self.p[0][0].clamp(1e-4, 0.25);
        self.p[1][1] = self.p[1][1].clamp(1e-4, 0.25);
        let max_off = 0.8 * (self.p[0][0] * self.p[1][1]).sqrt();
        let off_c = off.clamp(-max_off, max_off);
        self.p[0][1] = off_c;
        self.p[1][0] = off_c;

        let excited_pan = dp_deg.abs() > 0.35;
        let excited_tilt = dt_deg.abs() > 0.35;
        // Frame-rate-invariant pure single-axis detector (>= 18 dps, >= 0.55 deg, <28% cross-axis)
        // so 50-60 fps smooth sweeps unlock 4-DOF non-orthogonal bracket skew cleanly while
        // noisy cross-coupled tilt slop stays safely orthogonal.
        let dt_frame_s = ((bg.t_curr_ns - bg.t_prev_ns) as f64 * 1e-9).clamp(0.005, 0.20);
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
            self.pan_updates = self.pan_updates.saturating_add(1);
        }
        if pure_tilt {
            self.tilt_updates = self.tilt_updates.saturating_add(1);
        }
        self.project_manifold(excited_pan, excited_tilt);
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
    fn project_manifold(&mut self, excited_pan: bool, excited_tilt: bool) {
        let sp_sgn = f64::from(self.pan_sign);
        let st_sgn = f64::from(self.tilt_sign);
        let c0_norm = self.w[0][0].hypot(self.w[1][0]);
        let c1_norm = self.w[0][1].hypot(self.w[1][1]);
        let phi_p = (sp_sgn * self.w[1][0]).atan2(sp_sgn * self.w[0][0]);
        let phi_t = (-st_sgn * self.w[0][1]).atan2(st_sgn * self.w[1][1]);

        let max_r = self.cfg.max_roll_deg.to_radians();
        let max_skew = self.cfg.max_skew_deg.to_radians();

        if self.pan_updates >= 8 && self.tilt_updates >= 8 {
            // Both axes have clean pure-axis evidence: unlock full 4-DOF non-orthogonal skew.
            let tp = phi_p.clamp(-max_r, max_r);
            let tt = phi_t.clamp(-max_r, max_r);
            self.theta_pan_rad += 0.30 * (tp - self.theta_pan_rad);
            self.theta_tilt_rad += 0.30 * (tt - self.theta_tilt_rad);
            let skew = (self.theta_tilt_rad - self.theta_pan_rad).clamp(-max_skew, max_skew);
            let mid = 0.5 * (self.theta_pan_rad + self.theta_tilt_rad);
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
            let target_phi = raw_phi.clamp(-max_r, max_r);
            let cur_roll = 0.5 * (self.theta_pan_rad + self.theta_tilt_rad);
            let next_roll = cur_roll + 0.35 * (target_phi - cur_roll);
            self.theta_pan_rad = next_roll;
            self.theta_tilt_rad = next_roll;
        }

        if excited_pan {
            let sp = c0_norm.clamp(self.cfg.min_scale, self.cfg.max_scale);
            self.scale_pan += 0.35 * (sp - self.scale_pan);
        }
        if excited_tilt {
            let st = c1_norm.clamp(self.cfg.min_scale, self.cfg.max_scale);
            self.scale_tilt += 0.35 * (st - self.scale_tilt);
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
    last_t_ns: Option<i64>,
    // 50 Hz ring buffer of (cmd_pan_dps, cmd_tilt_dps, proj_pan_dps, proj_tilt_dps)
    ring: [[f64; 4]; IMU_RING_LEN],
    ring_head: usize,
    ring_len: usize,
    cur_bin: Option<i64>,
    cur_acc: [f64; 4],
    cur_n: u32,
    bins_since_id: u32,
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
            last_t_ns: None,
            ring: [[0.0; 4]; IMU_RING_LEN],
            ring_head: 0,
            ring_len: 0,
            cur_bin: None,
            cur_acc: [0.0; 4],
            cur_n: 0,
            bins_since_id: 0,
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

    pub fn pan_lag_s(&self) -> Option<f64> {
        self.pan_lag_s
    }

    /// Measured physical-gyro-to-command velocity ratio (`std_gyro_dps / std_cmd_dps`).
    /// Exceeds ~1.20 only on high-throw servos (e.g. 270-deg servos ~1.4x-1.5x).
    pub fn axis_gyro_ratios(&self) -> (f64, f64) {
        (self.pan_ratio, self.tilt_ratio)
    }

    /// Adaptive actuation lead (s) derived from the live gyro-measured plant delay.
    /// Targets ~65% of true `cmd -> gyro` lag (crisp moving response with high phase margin).
    pub fn recommended_lead_s(&self) -> Option<f64> {
        self.pan_lag_s.map(|lag| (lag * 0.65).clamp(0.020, 0.135))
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
        if !sample.gyro_dps.iter().all(|v| v.is_finite()) || !sample.accel_mps2.iter().all(|v| v.is_finite())
        {
            return None;
        }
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

    fn xcorr_axis(&self, cmd_col: usize, gyro_col: usize) -> Option<(f64, f64, f64)> {
        let n = self.ring_len;
        let max_lag = IMU_MAX_LAG_BINS.min(n.saturating_sub(16));
        let mut best_lag = 0usize;
        let mut best_r = 0.0f64;
        let mut best_ratio = 1.0f64;
        let mut r_at = [0.0f64; IMU_MAX_LAG_BINS + 1];

        for lag in 0..=max_lag {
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
            let r = sxy / (sxx * syy).sqrt().max(1e-12);
            r_at[lag] = r;
            if r.abs() > best_r.abs() {
                best_r = r;
                best_lag = lag;
                best_ratio = std_y / std_x;
            }
        }
        if best_r.abs() < 0.58 {
            return None;
        }
        // Parabolic sub-bin refinement around peak |r|.
        let mut frac = best_lag as f64;
        if best_lag > 0 && best_lag < max_lag {
            let y0 = r_at[best_lag - 1].abs();
            let y1 = r_at[best_lag].abs();
            let y2 = r_at[best_lag + 1].abs();
            let denom = y0 - 2.0 * y1 + y2;
            if denom < -1e-6 {
                frac += (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5);
            }
        }
        let lag_s = (frac * (IMU_BIN_NS as f64 * 1e-9)).clamp(0.015, 0.280);
        Some((best_r, lag_s, best_ratio))
    }

    fn run_axis_and_lag_id(&mut self) {
        if let Some((r, lag_s, ratio)) = self.xcorr_axis(0, 2) {
            let sgn = if r > 0.0 { 1 } else { -1 };
            if self.pan_sign == 0 || (sgn != self.pan_sign && r.abs() > 0.85 && r.abs() > self.pan_corr_best)
            {
                self.pan_sign = sgn;
                self.pan_corr_best = r.abs();
            } else if sgn == self.pan_sign {
                self.pan_corr_best = self.pan_corr_best.max(r.abs());
            }
            // Auto-detect browsers that erroneously emit rad/s instead of deg/s (~0.0175 ratio).
            if (0.008..=0.040).contains(&ratio) && (self.gyro_scale - 1.0).abs() < 0.1 {
                self.gyro_scale = 180.0 / std::f64::consts::PI;
            }
            if r.abs() >= 0.80 {
                self.pan_ratio = 0.65 * self.pan_ratio + 0.35 * (ratio * self.gyro_scale).clamp(0.4, 2.5);
            }
            self.pan_lag_s = Some(match self.pan_lag_s {
                Some(prev) => 0.65 * prev + 0.35 * lag_s,
                None => lag_s,
            });
        }
        if let Some((r, lag_s, ratio)) = self.xcorr_axis(1, 3) {
            let sgn = if r > 0.0 { 1 } else { -1 };
            if self.tilt_sign == 0
                || (sgn != self.tilt_sign && r.abs() > 0.85 && r.abs() > self.tilt_corr_best)
            {
                self.tilt_sign = sgn;
                self.tilt_corr_best = r.abs();
            } else if sgn == self.tilt_sign {
                self.tilt_corr_best = self.tilt_corr_best.max(r.abs());
            }
            if (0.008..=0.040).contains(&ratio) && (self.gyro_scale - 1.0).abs() < 0.1 {
                self.gyro_scale = 180.0 / std::f64::consts::PI;
            }
            if r.abs() >= 0.80 {
                self.tilt_ratio = 0.65 * self.tilt_ratio + 0.35 * (ratio * self.gyro_scale).clamp(0.4, 2.5);
            }
            self.tilt_lag_s = Some(match self.tilt_lag_s {
                Some(prev) => 0.65 * prev + 0.35 * lag_s,
                None => lag_s,
            });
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
    /// or `None` once the 2.35 s self-discovery sweep has finished and settled at `(0, 0)`.
    pub fn sample(&mut self, now_ns: i64) -> Option<(f64, f64, f64, f64)> {
        if self.done {
            return None;
        }
        let t0 = *self.start_ns.get_or_insert(now_ns);
        let t = ((now_ns - t0) as f64 * 1e-9).max(0.0);
        let two_pi = std::f64::consts::TAU;
        const T_PAN: f64 = 0.90;
        const T_GAP: f64 = 0.25;
        const T_TILT: f64 = 0.90;
        const T_SETTLE: f64 = 0.30;

        if t < T_PAN {
            let w = two_pi / T_PAN;
            let p = self.pan_amp_deg * (w * t).sin();
            let vp = self.pan_amp_deg * w * (w * t).cos();
            Some((p, 0.0, vp, 0.0))
        } else if t < T_PAN + T_GAP {
            Some((0.0, 0.0, 0.0, 0.0))
        } else if t < T_PAN + T_GAP + T_TILT {
            let u = t - (T_PAN + T_GAP);
            let w = two_pi / T_TILT;
            let ti = self.tilt_amp_deg * (w * u).sin();
            let vt = self.tilt_amp_deg * w * (w * u).cos();
            Some((0.0, ti, 0.0, vt))
        } else if t < T_PAN + T_GAP + T_TILT + T_SETTLE {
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
    fn startup_calibrator_completes_cleanly_within_2_4_seconds() {
        let mut sc = StartupCalibrator::default();
        let mut saw_pan = false;
        let mut saw_tilt = false;
        for k in 0..100i64 {
            let t_ns = 1_000_000_000 + k * 30_000_000;
            if let Some((p, t, _, _)) = sc.sample(t_ns) {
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
        assert!(saw_pan && saw_tilt && sc.is_done());
    }
}
