//! Interacting Multiple Model (IMM) filter over two constant-velocity models,
//! tracking the target's direction (pan, tilt) in the gimbal base frame.
//!
//! Why this shape (see DESIGN-RUST.md for sources):
//! * State is `[angle, angular_velocity]` per axis. Tracking in the gimbal
//!   base frame instead of image pixels removes the camera's own rotation from
//!   the target's motion, which is what made the old pixel-space filter need a
//!   PI correction on the host.
//! * Two CV models with different white-noise-acceleration intensity (`q_calm`,
//!   `q_agile`) mixed by a Markov chain. The calm model gives low jitter when the
//!   subject is still; the agile model reacts within a frame or two when the
//!   subject starts moving. Both axes share one mode probability.
//! * Every step is a handful of scalar multiply-adds per axis: no heap, no
//!   matrix library.
//! * OC-SORT style observation-centric re-update (ORU): after a gap, the filter
//!   is rewound to the last real observation and re-run along a straight line
//!   of virtual observations to the new one, which removes the velocity drift
//!   built up while coasting.

use core::f64::consts::PI;

/// Per-axis CV Kalman filter. `P` is symmetric so three numbers are kept.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct AxisKf {
    pub p: f64,
    pub v: f64,
    pub ppp: f64,
    pub ppv: f64,
    pub pvv: f64,
}

impl AxisKf {
    pub fn new(p: f64, v: f64, var_p: f64, var_v: f64) -> Self {
        Self { p, v, ppp: var_p, ppv: 0.0, pvv: var_v }
    }

    /// Continuous white-noise acceleration model with spectral density `q`.
    #[inline]
    pub fn predict(&mut self, dt: f64, q: f64) {
        let dt2 = dt * dt;
        self.p += self.v * dt;
        // F P F^T
        let ppp = self.ppp + 2.0 * dt * self.ppv + dt2 * self.pvv;
        let ppv = self.ppv + dt * self.pvv;
        // + Q
        self.ppp = ppp + q * dt2 * dt / 3.0;
        self.ppv = ppv + q * dt2 * 0.5;
        self.pvv += q * dt;
    }

    /// Scalar position update. Returns (innovation, innovation variance).
    #[inline]
    pub fn update(&mut self, z: f64, r: f64) -> (f64, f64) {
        let y = z - self.p;
        let s = self.ppp + r;
        let kp = self.ppp / s;
        let kv = self.ppv / s;
        self.p += kp * y;
        self.v += kv * y;
        // Joseph-free form is fine here: P stays PSD for scalar updates with s > 0.
        let ppp = (1.0 - kp) * self.ppp;
        let ppv = (1.0 - kp) * self.ppv;
        let pvv = self.pvv - kv * self.ppv;
        self.ppp = ppp;
        self.ppv = ppv;
        self.pvv = pvv;
        (y, s)
    }
}

pub const N_MODELS: usize = 2;
pub const CALM: usize = 0;
pub const AGILE: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImmConfig {
    /// White-noise acceleration intensity, rad^2/s^3, calm model.
    pub q_calm: f64,
    /// Same for the agile model.
    pub q_agile: f64,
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
            // calm: ~0.5 rad/s^2 rms accel; agile: ~8 rad/s^2
            q_calm: 0.25,
            q_agile: 256.0,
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
    pub var_pan: f64,
    pub var_tilt: f64,
    /// Probability of the agile model.
    pub agility: f64,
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
        let ms = ModelState { pan: AxisKf::new(pan, 0.0, r, vv), tilt: AxisKf::new(tilt, 0.0, r, vv) };
        let core = Core { m: [ms; N_MODELS], mu: [0.5, 0.5], t_ns };
        self.core = Some(core);
        self.last_obs = Some((core, pan, tilt));
        self.consecutive_gated = 0;
    }

    /// Transition matrix for an interval `dt`: p_switch = rate * dt, capped.
    #[inline]
    fn transition(&self, dt: f64) -> [[f64; 2]; 2] {
        let sw = (self.cfg.switch_rate_hz * dt).clamp(1e-4, 0.5);
        [[1.0 - sw, sw], [sw, 1.0 - sw]]
    }

    fn mix(core: &mut Core, pi: [[f64; 2]; 2]) {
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
            let w = [pi[0][j] * mu[0] / cj, pi[1][j] * mu[1] / cj];
            core.m[j].pan = mix_axis([old[0].pan, old[1].pan], w);
            core.m[j].tilt = mix_axis([old[0].tilt, old[1].tilt], w);
        }
        core.mu = c;
    }

    fn predict_core(&self, core: &mut Core, t_ns: i64, decay_from_ns: Option<i64>) {
        let dt = (t_ns - core.t_ns) as f64 * 1e-9;
        if dt <= 0.0 {
            return;
        }
        Self::mix(core, self.transition(dt));
        let qs = [self.cfg.q_calm, self.cfg.q_agile];
        for (ms, &q) in core.m.iter_mut().zip(&qs) {
            ms.pan.predict(dt, q);
            ms.tilt.predict(dt, q);
            let vmax = self.cfg.max_velocity;
            ms.pan.v = ms.pan.v.clamp(-vmax, vmax);
            ms.tilt.v = ms.tilt.v.clamp(-vmax, vmax);
        }
        if let Some(obs_ns) = decay_from_ns {
            // Fade velocity while coasting: an unseen target is more likely to
            // have stopped or turned than to keep a constant velocity.
            let start = obs_ns + (self.cfg.coast_decay_start_s * 1e9) as i64;
            let from = core.t_ns.max(start);
            if t_ns > from {
                let k = (-((t_ns - from) as f64 * 1e-9) / self.cfg.coast_decay_tau_s).exp();
                for ms in core.m.iter_mut() {
                    ms.pan.v *= k;
                    ms.tilt.v *= k;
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
            core.mu = [0.5, 0.5];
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
fn mix_axis(a: [AxisKf; 2], w: [f64; 2]) -> AxisKf {
    let p = w[0] * a[0].p + w[1] * a[1].p;
    let v = w[0] * a[0].v + w[1] * a[1].v;
    let mut out = AxisKf { p, v, ppp: 0.0, ppv: 0.0, pvv: 0.0 };
    for i in 0..2 {
        let dp = a[i].p - p;
        let dv = a[i].v - v;
        out.ppp += w[i] * (a[i].ppp + dp * dp);
        out.ppv += w[i] * (a[i].ppv + dp * dv);
        out.pvv += w[i] * (a[i].pvv + dv * dv);
    }
    out
}

fn combine(core: &Core) -> Estimate {
    let w = core.mu;
    let pan = mix_axis([core.m[0].pan, core.m[1].pan], w);
    let tilt = mix_axis([core.m[0].tilt, core.m[1].tilt], w);
    Estimate {
        pan: pan.p,
        tilt: tilt.p,
        pan_vel: pan.v,
        tilt_vel: tilt.v,
        var_pan: pan.ppp,
        var_tilt: tilt.ppp,
        agility: w[AGILE],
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
}
