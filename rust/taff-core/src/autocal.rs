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
            self.tilt_lag_s = Some(match self.tilt_lag_s {
                Some(prev) => 0.65 * prev + 0.35 * lag_s,
                None => lag_s,
            });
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
}
