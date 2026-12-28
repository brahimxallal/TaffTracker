//! Interacting Multiple Model (IMM) filter over three motion models
//! (`CALM_CV`, `AGILE_CV`, and `SINGER_CA` exponentially-correlated acceleration),
//! tracking the target's direction (pan, tilt) in the gimbal base frame.
//!
//! Why this shape (see DESIGN-RUST.md & Singer 1970, IEEE TAES AES-6(4)):
//! * State is `[angle, angular_velocity, angular_acceleration]` per axis (CV models
//!   constrain `a = 0`). Tracking in the gimbal base frame removes the camera's own
//!   rotation from the target's motion.
//! * `CALM_CV` gives zero-jitter standstill lock; `AGILE_CV` handles constant-velocity
//!   onsets; `SINGER_CA` (`da/dt = -alpha * a + w`) jointly tracks position, velocity,
//!   and turnaround curvature (`v = 0, |a| = max`) with zero derivative lag while decaying
//!   exponentially on sudden stops so it never diverges.
//! * Every step is a handful of scalar multiply-adds per axis: no heap, no
//!   matrix library.
//! * OC-SORT style observation-centric re-update (ORU): after a gap, the filter
//!   is rewound to the last real observation and re-run along a straight line
//!   of virtual observations to the new one, which removes the velocity drift
//!   built up while coasting.

use core::f64::consts::PI;

/// Per-axis 3-state Kalman filter `[p, v, a]`. `P` is symmetric (6 scalars).
/// For pure CV models (`CALM`, `AGILE`), `a` and its cross-covariances stay identically `0.0`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct AxisKf {
    pub p: f64,
    pub v: f64,
    pub a: f64,
    pub ppp: f64,
    pub ppv: f64,
    pub ppa: f64,
    pub pvv: f64,
    pub pva: f64,
    pub paa: f64,
}

impl AxisKf {
    pub fn new(p: f64, v: f64, var_p: f64, var_v: f64) -> Self {
        Self { p, v, a: 0.0, ppp: var_p, ppv: 0.0, ppa: 0.0, pvv: var_v, pva: 0.0, paa: 0.0 }
    }

    pub fn new_ca(p: f64, v: f64, a: f64, var_p: f64, var_v: f64, var_a: f64) -> Self {
        Self { p, v, a, ppp: var_p, ppv: 0.0, ppa: 0.0, pvv: var_v, pva: 0.0, paa: var_a }
    }

    /// Continuous white-noise acceleration (CV) model with spectral density `q`.
    #[inline]
    pub fn predict(&mut self, dt: f64, q: f64) {
        let dt2 = dt * dt;
        self.p += self.v * dt;
        self.a = 0.0;
        // F P F^T
        let ppp = self.ppp + 2.0 * dt * self.ppv + dt2 * self.pvv;
        let ppv = self.ppv + dt * self.pvv;
        // + Q
        self.ppp = ppp + q * dt2 * dt / 3.0;
        self.ppv = ppv + q * dt2 * 0.5;
        self.pvv += q * dt;
        self.ppa = 0.0;
        self.pva = 0.0;
        self.paa = 0.0;
    }

    /// Singer (1970) exponentially-correlated acceleration (`da/dt = -alpha * a + w`)
    /// with maneuver autocorrelation rate `alpha = 1 / tau_a` (1/s) and RMS acceleration
    /// `sigma_a` (rad/s^2). Exact discrete transition + strictly PSD process noise `Q`.
    #[inline]
    pub fn predict_singer(&mut self, dt: f64, alpha: f64, sigma_a: f64, max_accel: f64) {
        let adt = alpha * dt;
        let e = (-adt).exp();
        let (c1, c2) = if adt > 1e-4 {
            ((1.0 - e) / alpha, (adt - 1.0 + e) / (alpha * alpha))
        } else {
            (dt * (1.0 - 0.5 * adt), 0.5 * dt * dt * (1.0 - adt / 3.0))
        };
        // State transition F * x
        self.p += dt * self.v + c2 * self.a;
        self.v += c1 * self.a;
        self.a = (e * self.a).clamp(-max_accel, max_accel);

        // Covariance transition F * P * F^T
        // Row 0 of F: [1, dt, c2]; Row 1: [0, 1, c1]; Row 2: [0, 0, e]
        let fp00 = self.ppp + dt * self.ppv + c2 * self.ppa;
        let fp01 = self.ppv + dt * self.pvv + c2 * self.pva;
        let fp02 = self.ppa + dt * self.pva + c2 * self.paa;
        let fp11 = self.pvv + c1 * self.pva;
        let fp12 = self.pva + c1 * self.paa;
        let fp22 = e * self.paa;

        let ppp = fp00 + dt * fp01 + c2 * fp02;
        let ppv = fp01 + c1 * fp02;
        let ppa = e * fp02;
        let pvv = fp11 + c1 * fp12;
        let pva = e * fp12;
        let paa = e * fp22;

        // Strictly PSD Gram-matrix process noise matched to stationary variance `sigma_a^2`:
        // `var(da) = sigma_a^2 * (1 - e^2) = q_j * dt` -> `q_j = sigma_a^2 * (1 - e^2) / dt`.
        let q_aa = sigma_a * sigma_a * (1.0 - e * e).max(0.0);
        let q_j = if dt > 1e-9 { q_aa / dt } else { 0.0 };
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt3 * dt;
        let dt5 = dt4 * dt;

        self.ppp = ppp + q_j * dt5 / 20.0;
        self.ppv = ppv + q_j * dt4 / 8.0;
        self.ppa = ppa + q_j * dt3 / 6.0;
        self.pvv = pvv + q_j * dt3 / 3.0;
        self.pva = pva + q_j * dt2 * 0.5;
        self.paa = paa + q_aa;
    }

    /// Scalar position update (`H = [1, 0, 0]`). Returns (innovation, innovation variance).
    #[inline]
    pub fn update(&mut self, z: f64, r: f64) -> (f64, f64) {
        let y = z - self.p;
        let s = self.ppp + r;
        let kp = self.ppp / s;
        let kv = self.ppv / s;
        let ka = self.ppa / s;
        self.p += kp * y;
        self.v += kv * y;
        self.a += ka * y;
        let ppp = (1.0 - kp) * self.ppp;
        let ppv = (1.0 - kp) * self.ppv;
        let ppa = (1.0 - kp) * self.ppa;
        let pvv = self.pvv - kv * self.ppv;
        let pva = self.pva - kv * self.ppa;
        let paa = self.paa - ka * self.ppa;
        self.ppp = ppp;
        self.ppv = ppv;
        self.ppa = ppa;
        self.pvv = pvv;
        self.pva = pva;
        self.paa = paa.max(0.0);
        (y, s)
    }
}

pub const N_MODELS: usize = 3;
pub const CALM: usize = 0;
pub const AGILE: usize = 1;
pub const SINGER_CA: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImmConfig {
    /// White-noise acceleration intensity, rad^2/s^3, calm CV model.
    pub q_calm: f64,
    /// Same for the agile CV model.
    pub q_agile: f64,
    /// Singer CA maneuver autocorrelation time constant (s, e.g. 0.22 s for human turnarounds).
    pub singer_tau_s: f64,
    /// Singer CA RMS acceleration (rad/s^2, e.g. 9.0 rad/s^2 ~= 515 deg/s^2).
    pub singer_sigma_a: f64,
    /// Hard cap on |acceleration| (rad/s^2) in the Singer CA model.
    pub max_accel: f64,
    /// Mode switch rate (1/s). Per step the switch probability is rate * dt
    /// (3/s gives 0.05 per 60 Hz frame, i.e. p_stay = 0.95).
    pub switch_rate_hz: f64,
    /// Measurement noise standard deviation in radians.
    pub r_sigma: f64,
    /// Reject measurements whose normalised innovation squared exceeds gate^2.
    pub gate_sigma: f64,
    /// Consecutive gated measurements before the filter re-seeds on the new one.
    pub max_consecutive_gated: u32,
    /// Initial velocity standard deviation, rad/s.
    pub init_vel_sigma: f64,
    /// After this many seconds without a measurement, velocity starts to fade.
    pub coast_decay_start_s: f64,
    /// Velocity time constant once fading (s).
    pub coast_decay_tau_s: f64,
    /// Hard cap on |velocity| (rad/s); also bounds lead extrapolation.
    pub max_velocity: f64,
    /// Largest gap that is bridged with ORU virtual observations (s).
    pub oru_max_gap_s: f64,
    /// Virtual observation spacing for ORU (s).
    pub oru_step_s: f64,
}

impl Default for ImmConfig {
    fn default() -> Self {
        Self {
            // calm: ~0.5 rad/s^2 rms accel; agile: ~8 rad/s^2; singer: maneuvering reversals
            // (tau=0.22 s, sigma_a=12 rad/s^2 keeps innovation variance tight so Singer CA wins
            // Bayesian likelihood BEFORE turnaround peaks while decaying cleanly on stops).
            q_calm: 0.25,
            q_agile: 256.0,
            singer_tau_s: 0.22,
            singer_sigma_a: 12.0,
            max_accel: 26.0, // ~1500 deg/s^2
            switch_rate_hz: 3.0,
            r_sigma: 0.002, // ~1.3 px at 640 px / 66 deg
            gate_sigma: 5.0,
            max_consecutive_gated: 6,
            init_vel_sigma: 1.0,
            coast_decay_start_s: 0.15,
            coast_decay_tau_s: 0.25,
            max_velocity: 6.0, // ~340 deg/s
            oru_max_gap_s: 0.5,
            oru_step_s: 1.0 / 60.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ModelState {
    pan: AxisKf,
    tilt: AxisKf,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Core {
    m: [ModelState; N_MODELS],
    mu: [f64; N_MODELS],
    t_ns: i64,
}

/// Outcome of offering a measurement to the filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateOutcome {
    Initialized,
    Accepted,
    /// Bridged a gap with ORU before accepting.
    Recovered,
    Gated,
    /// Too many gated in a row: re-seeded on this measurement.
    Reseeded,
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Estimate {
    pub pan: f64,
    pub tilt: f64,
    pub pan_vel: f64,
    pub tilt_vel: f64,
    /// Probability-weighted Singer angular acceleration (rad/s^2; ~0 at standstill / steady CV).
    pub pan_acc: f64,
    pub tilt_acc: f64,
    /// Raw Singer-CA model acceleration (rad/s^2, before multiplying by `maneuver_prob`) for
    /// early pre-peak braking when agility is active while `maneuver_prob` is still ramping up.
    pub singer_pan_acc: f64,
    pub singer_tilt_acc: f64,
    pub var_pan: f64,
    pub var_tilt: f64,
    /// Combined probability of agile + maneuvering (Singer CA) models.
    pub agility: f64,
    /// Posterior probability of the Singer CA turnaround model alone.
    pub maneuver_prob: f64,
}

#[derive(Clone, Debug)]
pub struct Imm {
    cfg: ImmConfig,
    core: Option<Core>,
    /// State right after the last accepted real observation, for ORU.
    last_obs: Option<(Core, f64, f64)>,
    consecutive_gated: u32,
}

#[inline]
fn gauss(y: f64, s: f64) -> f64 {
    (-0.5 * y * y / s).exp() / (2.0 * PI * s).sqrt()
}

impl Imm {
    pub fn new(cfg: ImmConfig) -> Self {
        Self { cfg, core: None, last_obs: None, consecutive_gated: 0 }
    }

    pub fn config(&self) -> &ImmConfig {
        &self.cfg
    }

    pub fn is_initialized(&self) -> bool {
        self.core.is_some()
    }

    pub fn reset(&mut self) {
        self.core = None;
        self.last_obs = None;
        self.consecutive_gated = 0;
    }

    pub fn time_ns(&self) -> Option<i64> {
        self.core.map(|c| c.t_ns)
    }

    /// Seconds since the last accepted observation.
    pub fn time_since_observation(&self, now_ns: i64) -> Option<f64> {
        self.last_obs.map(|(c, _, _)| (now_ns - c.t_ns) as f64 * 1e-9)
    }

    fn seed(&mut self, t_ns: i64, pan: f64, tilt: f64) {
        let r = self.cfg.r_sigma * self.cfg.r_sigma;
        let vv = self.cfg.init_vel_sigma * self.cfg.init_vel_sigma;
        let va = (self.cfg.singer_sigma_a * 0.5).powi(2);
        let cv = ModelState { pan: AxisKf::new(pan, 0.0, r, vv), tilt: AxisKf::new(tilt, 0.0, r, vv) };
        let ca = ModelState {
            pan: AxisKf::new_ca(pan, 0.0, 0.0, r, vv, va),
            tilt: AxisKf::new_ca(tilt, 0.0, 0.0, r, vv, va),
        };
        let core = Core { m: [cv, cv, ca], mu: [0.45, 0.40, 0.15], t_ns };
        self.core = Some(core);
        self.last_obs = Some((core, pan, tilt));
        self.consecutive_gated = 0;
    }

    /// Transition matrix for an interval `dt`: rows sum strictly to 1.0.
    /// Fast entry into SINGER_CA during maneuvers and brisk exit back to CALM_CV on stops.
    #[inline]
    fn transition(&self, dt: f64) -> [[f64; N_MODELS]; N_MODELS] {
        let sw = (self.cfg.switch_rate_hz * dt).clamp(1e-4, 0.35);
        let sw_ca = (sw * 1.35).min(0.45);
        [
            [1.0 - sw, 0.55 * sw, 0.45 * sw],
            [0.45 * sw, 1.0 - sw, 0.55 * sw],
            [0.55 * sw_ca, 0.45 * sw_ca, 1.0 - sw_ca],
        ]
    }

    fn mix(core: &mut Core, pi: [[f64; N_MODELS]; N_MODELS]) {
        let mu = core.mu;
        let mut c = [0.0; N_MODELS];
        for j in 0..N_MODELS {
            for i in 0..N_MODELS {
                c[j] += pi[i][j] * mu[i];
            }
        }
        let old = core.m;
        for j in 0..N_MODELS {
            let cj = c[j].max(1e-300);
            let w = [pi[0][j] * mu[0] / cj, pi[1][j] * mu[1] / cj, pi[2][j] * mu[2] / cj];
            let keep_acc = j == SINGER_CA;
            core.m[j].pan = mix_axis([old[0].pan, old[1].pan, old[2].pan], w, keep_acc, true);
            core.m[j].tilt = mix_axis([old[0].tilt, old[1].tilt, old[2].tilt], w, keep_acc, true);
        }
        core.mu = c;
    }

    fn predict_core(&self, core: &mut Core, t_ns: i64, decay_from_ns: Option<i64>) {
        let dt = (t_ns - core.t_ns) as f64 * 1e-9;
        if dt <= 0.0 {
            return;
        }
        Self::mix(core, self.transition(dt));
        let alpha = 1.0 / self.cfg.singer_tau_s.max(0.03);
        let vmax = self.cfg.max_velocity;
        let amax = self.cfg.max_accel;

        core.m[CALM].pan.predict(dt, self.cfg.q_calm);
        core.m[CALM].tilt.predict(dt, self.cfg.q_calm);
        core.m[AGILE].pan.predict(dt, self.cfg.q_agile);
        core.m[AGILE].tilt.predict(dt, self.cfg.q_agile);
        core.m[SINGER_CA].pan.predict_singer(dt, alpha, self.cfg.singer_sigma_a, amax);
        core.m[SINGER_CA].tilt.predict_singer(dt, alpha, self.cfg.singer_sigma_a, amax);

        for ms in &mut core.m {
            ms.pan.v = ms.pan.v.clamp(-vmax, vmax);
            ms.tilt.v = ms.tilt.v.clamp(-vmax, vmax);
            ms.pan.a = ms.pan.a.clamp(-amax, amax);
            ms.tilt.a = ms.tilt.a.clamp(-amax, amax);
        }
        if let Some(obs_ns) = decay_from_ns {
            // Fade velocity & acceleration while coasting: an unseen target is more likely to
            // have stopped or turned than to keep accelerating forever.
            let start = obs_ns + (self.cfg.coast_decay_start_s * 1e9) as i64;
            let from = core.t_ns.max(start);
            if t_ns > from {
                let k = (-((t_ns - from) as f64 * 1e-9) / self.cfg.coast_decay_tau_s).exp();
                for ms in core.m.iter_mut() {
                    ms.pan.v *= k;
                    ms.tilt.v *= k;
                    ms.pan.a *= k * k;
                    ms.tilt.a *= k * k;
                }
            }
        }
        core.t_ns = t_ns;
    }

    /// Smallest normalised innovation squared over the models. Gating on the
    /// most permissive model keeps a sudden manoeuvre (which only the agile
    /// model expects) from being rejected as an outlier.
    fn nis(core: &Core, pan: f64, tilt: f64, r: f64) -> f64 {
        let mut best = f64::INFINITY;
        for ms in &core.m {
            let yp = pan - ms.pan.p;
            let yt = tilt - ms.tilt.p;
            let n = yp * yp / (ms.pan.ppp + r) + yt * yt / (ms.tilt.ppp + r);
            best = best.min(n);
        }
        best
    }

    fn update_core(core: &mut Core, pan: f64, tilt: f64, r: f64) {
        let mut like = [0.0; N_MODELS];
        for (j, ms) in core.m.iter_mut().enumerate() {
            let (yp, sp) = ms.pan.update(pan, r);
            let (yt, st) = ms.tilt.update(tilt, r);
            like[j] = gauss(yp, sp) * gauss(yt, st);
        }
        let mut norm = 0.0;
        for j in 0..N_MODELS {
            core.mu[j] *= like[j];
            norm += core.mu[j];
        }
        if norm > 1e-300 && norm.is_finite() {
            for mu in core.mu.iter_mut() {
                *mu = (*mu / norm).clamp(1e-6, 1.0 - 1e-6);
            }
        } else {
            core.mu = [0.45, 0.40, 0.15];
        }
    }

    /// Offer a measurement (gimbal-frame radians) taken at `t_ns`.
    pub fn update(&mut self, t_ns: i64, pan: f64, tilt: f64) -> UpdateOutcome {
        self.update_with_extra_sigma(t_ns, pan, tilt, 0.0)
    }

    /// As `update`, with extra measurement noise (rad, 1 sigma) added in
    /// quadrature to `r_sigma` for this frame only. The pipeline uses it for
    /// gimbal-pose uncertainty: while the gimbal turns fast, a small timing or
    /// model error in "where was the camera pointing" becomes a large angle
    /// error, and trusting it would feed the gimbal's own motion back into the
    /// target velocity (a limit cycle).
    pub fn update_with_extra_sigma(
        &mut self,
        t_ns: i64,
        pan: f64,
        tilt: f64,
        extra_sigma: f64,
    ) -> UpdateOutcome {
        let r = self.cfg.r_sigma * self.cfg.r_sigma + extra_sigma * extra_sigma;
        let Some(mut core) = self.core else {
            self.seed(t_ns, pan, tilt);
            return UpdateOutcome::Initialized;
        };
        if t_ns < core.t_ns {
            // Out-of-order frame: ignore rather than rewind.
            return UpdateOutcome::Gated;
        }
        let last_obs_ns = self.last_obs.map(|(c, _, _)| c.t_ns);
        let gap_s = last_obs_ns.map_or(0.0, |o| (t_ns - o) as f64 * 1e-9);
        let mut predicted = core;
        self.predict_core(&mut predicted, t_ns, last_obs_ns);

        let gate = self.cfg.gate_sigma * self.cfg.gate_sigma * 2.0; // 2 dof
        if Self::nis(&predicted, pan, tilt, r) > gate {
            self.consecutive_gated += 1;
            if self.consecutive_gated >= self.cfg.max_consecutive_gated {
                self.seed(t_ns, pan, tilt);
                return UpdateOutcome::Reseeded;
            }
            self.core = Some(predicted);
            return UpdateOutcome::Gated;
        }
        self.consecutive_gated = 0;

        // ORU: bridge a real gap along virtual observations.
        let step = self.cfg.oru_step_s;
        if let Some((obs_core, op, ot)) = self.last_obs {
            if gap_s > 2.5 * step && gap_s <= self.cfg.oru_max_gap_s {
                core = obs_core;
                let n = ((gap_s / step).round() as i64).clamp(2, 64);
                let t0 = obs_core.t_ns;
                for k in 1..n {
                    let f = k as f64 / n as f64;
                    let tk = t0 + ((t_ns - t0) as f64 * f) as i64;
                    self.predict_core(&mut core, tk, None);
                    Self::update_core(&mut core, op + (pan - op) * f, ot + (tilt - ot) * f, r);
                }
                self.predict_core(&mut core, t_ns, None);
                Self::update_core(&mut core, pan, tilt, r);
                self.core = Some(core);
                self.last_obs = Some((core, pan, tilt));
                return UpdateOutcome::Recovered;
            }
        }

        core = predicted;
        Self::update_core(&mut core, pan, tilt, r);
        self.core = Some(core);
        self.last_obs = Some((core, pan, tilt));
        UpdateOutcome::Accepted
    }

    /// Advance the internal clock without a measurement (coasting).
    pub fn coast_to(&mut self, t_ns: i64) {
        if let Some(mut core) = self.core {
            let obs = self.last_obs.map(|(c, _, _)| c.t_ns);
            self.predict_core(&mut core, t_ns, obs);
            self.core = Some(core);
        }
    }

    pub fn estimate(&self) -> Option<Estimate> {
        self.core.as_ref().map(combine)
    }

    /// Look-ahead without changing state: where the target will be at `t_ns`.
    pub fn predict_at(&self, t_ns: i64) -> Option<Estimate> {
        let mut core = self.core?;
        let obs = self.last_obs.map(|(c, _, _)| c.t_ns);
        self.predict_core(&mut core, t_ns, obs);
        Some(combine(&core))
    }
}

#[inline]
fn mix_axis(a: [AxisKf; N_MODELS], w: [f64; N_MODELS], keep_acc: bool, preserve_singer_a: bool) -> AxisKf {
    let p = w[0] * a[0].p + w[1] * a[1].p + w[2] * a[2].p;
    let v = w[0] * a[0].v + w[1] * a[1].v + w[2] * a[2].v;
    // Unequal-dimension CV->CA IMM mixing (Li & Jilkov, IEEE TAES): CV models do not
    // estimate acceleration, so avoid zero-averaging SINGER_CA's own `a` state into oblivion
    // during pre-peak onset (`preserve_singer_a = true`), while final combined `Estimate`
    // uses true posterior probability weighting `w[2] * a[2].a` (`preserve_singer_a = false`).
    let acc = if !keep_acc {
        0.0
    } else if preserve_singer_a {
        a[SINGER_CA].a * (0.45 + 0.55 * w[SINGER_CA])
    } else {
        w[0] * a[0].a + w[1] * a[1].a + w[2] * a[2].a
    };
    let mut out = AxisKf { p, v, a: acc, ppp: 0.0, ppv: 0.0, ppa: 0.0, pvv: 0.0, pva: 0.0, paa: 0.0 };
    for i in 0..N_MODELS {
        let dp = a[i].p - p;
        let dv = a[i].v - v;
        out.ppp += w[i] * (a[i].ppp + dp * dp);
        out.ppv += w[i] * (a[i].ppv + dp * dv);
        out.pvv += w[i] * (a[i].pvv + dv * dv);
        if keep_acc {
            if preserve_singer_a {
                if i == SINGER_CA {
                    out.ppa = a[i].ppa;
                    out.pva = a[i].pva;
                    out.paa = a[i].paa;
                }
            } else {
                let da = a[i].a - acc;
                out.ppa += w[i] * (a[i].ppa + dp * da);
                out.pva += w[i] * (a[i].pva + dv * da);
                out.paa += w[i] * (a[i].paa + da * da);
            }
        }
    }
    out
}

fn combine(core: &Core) -> Estimate {
    let w = core.mu;
    let pan = mix_axis([core.m[0].pan, core.m[1].pan, core.m[2].pan], w, true, false);
    let tilt = mix_axis([core.m[0].tilt, core.m[1].tilt, core.m[2].tilt], w, true, false);
    Estimate {
        pan: pan.p,
        tilt: tilt.p,
        pan_vel: pan.v,
        tilt_vel: tilt.v,
        pan_acc: pan.a,
        tilt_acc: tilt.a,
        singer_pan_acc: core.m[SINGER_CA].pan.a,
        singer_tilt_acc: core.m[SINGER_CA].tilt.a,
        var_pan: pan.ppp,
        var_tilt: tilt.ppp,
        agility: (w[AGILE] + w[SINGER_CA]).clamp(0.0, 1.0),
        maneuver_prob: w[SINGER_CA],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME_NS: i64 = 16_666_667;

    #[test]
    fn kf_converges_to_constant_velocity() {
        let mut kf = AxisKf::new(0.0, 0.0, 1e-4, 1.0);
        let dt = 1.0 / 60.0;
        for k in 1..200 {
            kf.predict(dt, 0.1);
            kf.update(0.5 * k as f64 * dt, 1e-6);
        }
        assert!((kf.v - 0.5).abs() < 1e-3, "v={}", kf.v);
        assert!(kf.ppp > 0.0 && kf.pvv > 0.0 && kf.ppp * kf.pvv >= kf.ppv * kf.ppv);
    }

    #[test]
    fn imm_switches_to_agile_on_manoeuvre() {
        let mut imm = Imm::new(ImmConfig::default());
        let mut t = 0;
        for _ in 0..60 {
            imm.update(t, 0.1, 0.0);
            t += FRAME_NS;
        }
        let calm = imm.estimate().unwrap().agility;
        // sudden 2 rad/s sweep: the agile model must take over at the onset,
        // and velocity must lock on within three frames
        let mut p = 0.1;
        let mut peak = 0.0f64;
        for k in 0..6 {
            p += 2.0 / 60.0;
            imm.update(t, p, 0.0);
            t += FRAME_NS;
            let e = imm.estimate().unwrap();
            peak = peak.max(e.agility);
            if k >= 2 {
                assert!((e.pan_vel - 2.0).abs() < 0.05, "frame {k}: vel {}", e.pan_vel);
            }
        }
        assert!(calm < 0.3, "calm agility {calm}");
        assert!(peak > 0.9, "peak agility {peak}");
        // once the sweep is steady, CV-calm explains it again
        assert!(imm.estimate().unwrap().agility < 0.5);
    }

    #[test]
    fn gate_rejects_single_outlier_then_reseeds_on_persistent_jump() {
        let cfg = ImmConfig::default();
        let mut imm = Imm::new(cfg);
        let mut t = 0;
        for _ in 0..30 {
            imm.update(t, 0.0, 0.0);
            t += FRAME_NS;
        }
        assert_eq!(imm.update(t, 1.0, 1.0), UpdateOutcome::Gated);
        t += FRAME_NS;
        assert_eq!(imm.update(t, 0.0, 0.0), UpdateOutcome::Accepted);
        let mut last = UpdateOutcome::Accepted;
        for _ in 0..cfg.max_consecutive_gated {
            t += FRAME_NS;
            last = imm.update(t, 1.0, 1.0);
        }
        assert_eq!(last, UpdateOutcome::Reseeded);
        assert!((imm.estimate().unwrap().pan - 1.0).abs() < 1e-9);
    }

    #[test]
    fn oru_removes_coasting_drift() {
        let mut imm = Imm::new(ImmConfig::default());
        let mut t = 0;
        let mut p = 0.0;
        for _ in 0..30 {
            imm.update(t, p, 0.0);
            p += 1.0 / 60.0;
            t += FRAME_NS;
        }
        // occlusion of 12 frames while the target slows to a stop at p + 0.05
        let stop = p + 0.05;
        for _ in 0..12 {
            imm.coast_to(t);
            t += FRAME_NS;
        }
        assert_eq!(imm.update(t, stop, 0.0), UpdateOutcome::Recovered);
        for _ in 0..3 {
            t += FRAME_NS;
            imm.update(t, stop, 0.0);
        }
        let e = imm.estimate().unwrap();
        assert!((e.pan - stop).abs() < 0.01, "pan {} vs {}", e.pan, stop);
        assert!(e.pan_vel.abs() < 1.0, "vel {}", e.pan_vel);
    }

    #[test]
    fn predict_at_is_pure() {
        let mut imm = Imm::new(ImmConfig::default());
        imm.update(0, 0.0, 0.0);
        imm.update(FRAME_NS, 0.01, 0.0);
        let before = imm.estimate();
        let _ = imm.predict_at(10 * FRAME_NS);
        assert_eq!(before, imm.estimate());
    }

    #[test]
    fn singer_ca_tracks_sinusoidal_turnaround_acceleration_while_staying_calm_at_rest() {
        let mut imm = Imm::new(ImmConfig::default());
        let mut t = 0i64;
        // Phase 1: standstill -> CALM_CV dominates and acceleration stays ~0.
        for _ in 0..45 {
            imm.update(t, 0.2, -0.1);
            t += FRAME_NS;
        }
        let rest = imm.estimate().unwrap();
        assert!(rest.maneuver_prob < 0.10, "rest maneuver_prob={}", rest.maneuver_prob);
        assert!(rest.pan_acc.abs() < 0.2, "rest pan_acc={}", rest.pan_acc);

        // Phase 2: fast sinusoidal reversal (A=0.6 rad, omega=3.6 rad/s -> peak a = -7.8 rad/s^2).
        let omega = 3.6f64;
        let amp = 0.6f64;
        let mut peak_neg_acc = 0.0f64;
        let mut peak_mprob = 0.0f64;
        for k in 1..=90 {
            let s = k as f64 / 60.0;
            let p = 0.2 + amp * (omega * s).sin();
            imm.update(t, p, -0.1);
            t += FRAME_NS;
            let e = imm.estimate().unwrap();
            peak_neg_acc = peak_neg_acc.min(e.singer_pan_acc);
            peak_mprob = peak_mprob.max(e.maneuver_prob);
        }
        assert!(peak_mprob > 0.60, "Singer CA must engage on turnarounds: mP={peak_mprob:.2}");
        assert!(
            peak_neg_acc < -4.0,
            "Singer CA must recover negative peak turnaround accel (true=-7.8): got {peak_neg_acc:.2}"
        );
    }
}
