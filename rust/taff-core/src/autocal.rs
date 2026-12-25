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
    /// Enable online roll/scale/endstop learning from background flow.
    pub enabled: bool,
    /// RLS forgetting factor (0.95..0.998).
    pub lambda: f64,
    /// Maximum allowed camera mount roll magnitude (deg).
    pub max_roll_deg: f64,
    /// Valid range for learned per-axis angular scale relative to nominal pinhole.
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
}

impl Default for MountCalConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            lambda: 0.985,
            max_roll_deg: 30.0,
            min_scale: 0.65,
            max_scale: 1.50,
            min_step_deg: 0.35,
            max_step_deg: 18.0,
            min_inliers: 4,
            reversal_blank_s: 0.10,
            endstop_stall_frames: 6,
            endstop_check_deg: 30.0,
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
    pub scale_pan: f64,
    pub scale_tilt: f64,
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
    /// Manifold-projected physical parameters.
    roll_rad: f64,
    scale_pan: f64,
    scale_tilt: f64,
    /// Precomputed inverse M = diag(1/scale_pan, 1/scale_tilt) * R(-roll).
    inv: [[f64; 2]; 2],
    updates: u32,
    prev_sign: (i8, i8),
    last_reversal_ns: (i64, i64),
    /// Learned asymmetric physical end-stops (deg, internal frame).
    pan_min_deg: f64,
    pan_max_deg: f64,
    tilt_min_deg: f64,
    tilt_max_deg: f64,
    stall_counts: [u32; 4], // [pan_min, pan_max, tilt_min, tilt_max]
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
            roll_rad: 0.0,
            scale_pan: 1.0,
            scale_tilt: 1.0,
            inv: [[1.0, 0.0], [0.0, 1.0]],
            updates: 0,
            prev_sign: (0, 0),
            last_reversal_ns: (i64::MIN / 4, i64::MIN / 4),
            pan_min_deg,
            pan_max_deg,
            tilt_min_deg,
            tilt_max_deg,
            stall_counts: [0; 4],
        }
    }

    /// Map a nominal pinhole ray `(pp_nom, pt_nom)` (rad) into true gimbal-aligned
    /// pan/tilt angles (rad), correcting crooked mount roll and unknown phone HFOV/VFOV.
    #[inline]
    pub fn correct_ray(&self, pp_nom: f64, pt_nom: f64) -> (f64, f64) {
        (self.inv[0][0] * pp_nom + self.inv[0][1] * pt_nom, self.inv[1][0] * pp_nom + self.inv[1][1] * pt_nom)
    }

    /// Inverse of `correct_ray`: map gimbal-aligned angles `(pp, pt)` back to nominal pinhole ray.
    #[inline]
    pub fn gimbal_to_nominal_ray(&self, pp: f64, pt: f64) -> (f64, f64) {
        let (s, c) = self.roll_rad.sin_cos();
        let sp = pp * self.scale_pan;
        let st = pt * self.scale_tilt;
        (c * sp - s * st, s * sp + c * st)
    }

    /// Learned (or initial) asymmetric mechanical bounds `(pan_min, pan_max, tilt_min, tilt_max)` in deg.
    #[inline]
    pub fn limits_deg(&self) -> (f64, f64, f64, f64) {
        (self.pan_min_deg, self.pan_max_deg, self.tilt_min_deg, self.tilt_max_deg)
    }

    pub fn status(&self) -> MountCalStatus {
        MountCalStatus {
            roll_deg: self.roll_rad.to_degrees(),
            scale_pan: self.scale_pan,
            scale_tilt: self.scale_tilt,
            updates: self.updates,
            pan_min_deg: self.pan_min_deg,
            pan_max_deg: self.pan_max_deg,
            tilt_min_deg: self.tilt_min_deg,
            tilt_max_deg: self.tilt_max_deg,
        }
    }

    /// Ingest one static-background motion measurement paired with the gimbal's estimated
    /// motion `(d_pan_rad, d_tilt_rad)` and absolute pose `(pan_deg, tilt_deg)` at `t_curr_ns`.
    pub fn observe(
        &mut self,
        bg: BackgroundMotion,
        d_pan_rad: f64,
        d_tilt_rad: f64,
        pan_deg: f64,
        tilt_deg: f64,
    ) {
        if !self.cfg.enabled || bg.inliers < self.cfg.min_inliers || bg.quality < 0.4 {
            return;
        }
        if !d_pan_rad.is_finite()
            || !d_tilt_rad.is_finite()
            || !bg.rot_pan_rad.is_finite()
            || !bg.rot_tilt_rad.is_finite()
        {
            return;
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
            return;
        }

        let step_deg = dp_deg.hypot(dt_deg);
        if step_deg < self.cfg.min_step_deg || step_deg > self.cfg.max_step_deg {
            return;
        }
        if (dp_deg.abs() > 0.3 && rev_pan) || (dt_deg.abs() > 0.3 && rev_tilt) {
            return;
        }

        // Guard against unpowered/stalled servo or external hand bumps: require real
        // physical optical rotation proportional to command and roughly co-directional
        // (within +-60 deg, accommodating +-30 deg crooked phone clamps with margin).
        let obs_rad = bg.rot_pan_rad.hypot(bg.rot_tilt_rad);
        let step_rad = d_pan_rad.hypot(d_tilt_rad);
        if obs_rad < (0.35 * step_rad).max(0.25f64.to_radians()) {
            return;
        }
        let cos_align = (bg.rot_pan_rad * d_pan_rad + bg.rot_tilt_rad * d_tilt_rad) / (obs_rad * step_rad);
        if cos_align < 0.50 {
            return;
        }

        // Reject gross foreground/blur outliers against the current model prediction.
        let pred_p = self.w[0][0] * d_pan_rad + self.w[0][1] * d_tilt_rad;
        let pred_t = self.w[1][0] * d_pan_rad + self.w[1][1] * d_tilt_rad;
        let err_p = bg.rot_pan_rad - pred_p;
        let err_t = bg.rot_tilt_rad - pred_t;
        let err_deg = err_p.hypot(err_t).to_degrees();
        if err_deg > (0.65 * step_deg).max(2.5) {
            return;
        }

        // Normalize excitation by step norm so large fast sweeps do not dominate over steady motion,
        // while keeping exact linear scale relationship y = W * x.
        let x = [d_pan_rad, d_tilt_rad];
        // P * x
        let px = [self.p[0][0] * x[0] + self.p[0][1] * x[1], self.p[1][0] * x[0] + self.p[1][1] * x[1]];
        // Measurement noise variance ~ (0.35 deg)^2 scaled by quality.
        let r_var = (0.35f64.to_radians()).powi(2) / bg.quality.clamp(0.4, 1.0);
        let denom = self.cfg.lambda * r_var + x[0] * px[0] + x[1] * px[1];
        if denom <= 1e-12 {
            return;
        }
        let k = [px[0] / denom, px[1] / denom];
        // Update W rows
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
        // Symmetrize & bound P to keep RLS eternally well-conditioned.
        let off = 0.5 * (self.p[0][1] + self.p[1][0]);
        self.p[0][0] = self.p[0][0].clamp(1e-4, 0.25);
        self.p[1][1] = self.p[1][1].clamp(1e-4, 0.25);
        let max_off = 0.8 * (self.p[0][0] * self.p[1][1]).sqrt();
        let off_c = off.clamp(-max_off, max_off);
        self.p[0][1] = off_c;
        self.p[1][0] = off_c;

        self.updates = self.updates.saturating_add(1);
        self.project_manifold(dp_deg.abs() > 0.35, dt_deg.abs() > 0.35);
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

    /// Project the unconstrained 2x2 RLS estimate `w` onto the exact 3-DOF physical manifold
    /// `W = R(roll) * diag(scale_pan, scale_tilt)` and compute its closed-form inverse `inv`.
    fn project_manifold(&mut self, excited_pan: bool, excited_tilt: bool) {
        // Column 0 = W * [1, 0]^T = scale_pan * [cos(phi), sin(phi)]^T
        // Column 1 = W * [0, 1]^T = scale_tilt * [-sin(phi), cos(phi)]^T
        let c0_norm = self.w[0][0].hypot(self.w[1][0]);
        let c1_norm = self.w[0][1].hypot(self.w[1][1]);
        let phi_p = self.w[1][0].atan2(self.w[0][0]);
        let phi_t = (-self.w[0][1]).atan2(self.w[1][1]);

        let raw_phi = match (excited_pan, excited_tilt) {
            (true, true) => {
                // Circular average weighted by column strength.
                let s = c0_norm * phi_p.sin() + c1_norm * phi_t.sin();
                let c = c0_norm * phi_p.cos() + c1_norm * phi_t.cos();
                s.atan2(c)
            }
            (true, false) => phi_p,
            (false, true) => phi_t,
            (false, false) => self.roll_rad,
        };
        let max_r = self.cfg.max_roll_deg.to_radians();
        let target_phi = raw_phi.clamp(-max_r, max_r);
        // Smooth blend toward projected manifold so single noisy frames never jerk the ray frame.
        self.roll_rad += 0.35 * (target_phi - self.roll_rad);
        if excited_pan {
            let sp = c0_norm.clamp(self.cfg.min_scale, self.cfg.max_scale);
            self.scale_pan += 0.35 * (sp - self.scale_pan);
        }
        if excited_tilt {
            let st = c1_norm.clamp(self.cfg.min_scale, self.cfg.max_scale);
            self.scale_tilt += 0.35 * (st - self.scale_tilt);
        }
        // Keep raw RLS columns gently tethered to the projected physical manifold (prevents drift).
        let (s, c) = self.roll_rad.sin_cos();
        let proj = [[c * self.scale_pan, -s * self.scale_tilt], [s * self.scale_pan, c * self.scale_tilt]];
        for r in 0..2 {
            for col in 0..2 {
                self.w[r][col] = 0.85 * self.w[r][col] + 0.15 * proj[r][col];
            }
        }
        // Analytical exact inverse: M = diag(1/scale_pan, 1/scale_tilt) * R(-roll)
        let inv_sp = 1.0 / self.scale_pan;
        let inv_st = 1.0 / self.scale_tilt;
        self.inv = [[c * inv_sp, s * inv_sp], [-s * inv_st, c * inv_st]];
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
}
