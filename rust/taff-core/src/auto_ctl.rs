//! Camera-on-gimbal incremental controller, ported from the Python host's
//! `src/output/auto_controller.py` (`compute_auto_command`).
//!
//! The camera rides on the gimbal, so the subject's angle in the image is the
//! pointing error. Each tick turns that error into a rate (gain-scheduled kp,
//! tilt scale, deadband, filtered-derivative kd, distance-scaled slew cap),
//! integrates it into the commanded position, and limits the command slew.
//! Angles here use the Python controller frame: error times the gimbal sign.
//!
//! With a reliable pose, the IMM supplies a predicted position in the base
//! frame. The incremental camera-error controller handles weaker observations.

use crate::pipeline::SearchConfig;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoCtlConfig {
    pub pan_sign: f64,
    pub tilt_sign: f64,
    pub pan_limit_deg: f64,
    pub tilt_limit_deg: f64,
    /// Optional asymmetric physical pan bounds (deg, internal frame).
    pub pan_min_deg: Option<f64>,
    pub pan_max_deg: Option<f64>,
    /// Optional asymmetric physical tilt bounds (deg, internal frame).
    pub tilt_min_deg: Option<f64>,
    pub tilt_max_deg: Option<f64>,
    pub kp_far: f64,
    pub kp_near: f64,
    pub kd: f64,
    pub gain_schedule_threshold_deg: f64,
    pub deadband_deg: f64,
    pub slew_limit_dps: f64,
    pub tilt_scale: f64,
    pub integral_decay_rate: f64,
    pub derivative_filter_alpha: f64,
    pub command_slew_limit_dps: f64,
}

impl Default for AutoCtlConfig {
    /// The values in the repository's config.yaml (gimbal + servo_control).
    fn default() -> Self {
        Self {
            pan_sign: 1.0,
            tilt_sign: -1.0,
            pan_limit_deg: 110.0,
            tilt_limit_deg: 73.0,
            pan_min_deg: None,
            pan_max_deg: None,
            tilt_min_deg: None,
            tilt_max_deg: None,
            kp_far: 2.6,
            kp_near: 1.0,
            kd: 0.2,
            gain_schedule_threshold_deg: 4.0,
            deadband_deg: 0.65,
            slew_limit_dps: 125.0,
            tilt_scale: 0.35,
            integral_decay_rate: 0.2,
            derivative_filter_alpha: 0.35,
            command_slew_limit_dps: 130.0,
        }
    }
}

/// What the tracker knows this tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AutoInput {
    /// Predicted subject direction in the gimbal base frame at actuation.
    Projected { pan_deg: f64, tilt_deg: f64 },
    /// Fresh measurement: subject angle in the camera (deg, pinhole frame).
    Measured { pan_deg: f64, tilt_deg: f64 },
    /// Locked but unseen within hold time: keep the current command.
    Hold,
    /// Lost: search around the last known angle, then go home.
    Lost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoPhase {
    Tracking,
    Holding,
    Searching,
    Home,
    Idle,
}

#[derive(Clone, Debug, Default)]
pub struct AutoController {
    integral: (f64, f64),
    prev_err: (f64, f64),
    prev_d: (f64, f64),
    reset_derivative: bool,
    last_t_ns: Option<i64>,
    limiter: Option<(f64, f64)>,
    last_known: Option<(f64, f64)>,
    lost_since_ns: Option<i64>,
    search_started_ns: Option<i64>,
}

fn clampf(v: f64, lim: f64) -> f64 {
    v.clamp(-lim, lim)
}

fn axis_bounds_ctl(min_opt: Option<f64>, max_opt: Option<f64>, sym: f64, sign: f64) -> (f64, f64) {
    let lo_i = min_opt.unwrap_or(-sym).max(-sym);
    let hi_i = max_opt.unwrap_or(sym).min(sym);
    let a = lo_i * sign;
    let b = hi_i * sign;
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn clamp_pan_ctl(c: &AutoCtlConfig, v: f64) -> f64 {
    let (lo, hi) = axis_bounds_ctl(c.pan_min_deg, c.pan_max_deg, c.pan_limit_deg, c.pan_sign);
    v.clamp(lo, hi)
}

fn clamp_tilt_ctl(c: &AutoCtlConfig, v: f64) -> f64 {
    let (lo, hi) = axis_bounds_ctl(c.tilt_min_deg, c.tilt_max_deg, c.tilt_limit_deg, c.tilt_sign);
    v.clamp(lo, hi)
}

fn slew_toward(current: f64, desired: f64, max_delta: f64) -> f64 {
    current + (desired - current).clamp(-max_delta, max_delta)
}

impl AutoController {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current command in the controller frame (deg).
    pub fn command(&self) -> (f64, f64) {
        self.limiter.unwrap_or(self.integral)
    }

    fn dt(&mut self, t_ns: i64, fallback_s: f64) -> f64 {
        let dt = match self.last_t_ns {
            Some(p) if t_ns > p => ((t_ns - p) as f64 * 1e-9).min(0.1),
            _ => fallback_s,
        };
        self.last_t_ns = Some(t_ns);
        dt
    }

    fn limit(&mut self, cmd: (f64, f64), dt: f64, limit_dps: f64) -> (f64, f64) {
        let out = match self.limiter {
            None => cmd,
            Some(prev) if limit_dps > 0.0 && dt > 0.0 => {
                let m = limit_dps * dt;
                (slew_toward(prev.0, cmd.0, m), slew_toward(prev.1, cmd.1, m))
            }
            Some(_) => cmd,
        };
        self.limiter = Some(out);
        self.integral = out;
        out
    }

    fn kp(c: &AutoCtlConfig, err_abs: f64) -> f64 {
        if err_abs > c.gain_schedule_threshold_deg {
            c.kp_far
        } else {
            c.kp_near
        }
    }

    fn slew_cap(c: &AutoCtlConfig, err_abs: f64) -> f64 {
        c.slew_limit_dps.min((c.slew_limit_dps * 0.25).max(err_abs * 6.0))
    }

    fn track(&mut self, c: &AutoCtlConfig, ep: f64, et: f64, dt: f64) -> (f64, f64) {
        let (pa, ta) = (ep.abs(), et.abs());
        let mut rp = if pa >= c.deadband_deg { Self::kp(c, pa) * ep } else { 0.0 };
        let mut rt = if ta >= c.deadband_deg { Self::kp(c, ta) * c.tilt_scale * et } else { 0.0 };
        let (dp, dtl) = if dt > 0.0 {
            let a = c.derivative_filter_alpha;
            let dp = a * (ep - self.prev_err.0) / dt + (1.0 - a) * self.prev_d.0;
            let dtl = a * (et - self.prev_err.1) / dt + (1.0 - a) * self.prev_d.1;
            self.prev_d = (dp, dtl);
            (dp, dtl)
        } else {
            (0.0, 0.0)
        };
        rp += c.kd * dp;
        rt += c.kd * c.tilt_scale * dtl;
        self.prev_err = (ep, et);
        let sp = Self::slew_cap(c, pa);
        let st = Self::slew_cap(c, ta);
        rp = rp.clamp(-sp, sp);
        rt = rt.clamp(-st, st);
        self.integral.0 += rp * dt;
        self.integral.1 += rt * dt;
        if c.integral_decay_rate > 0.0 && dt > 0.0 {
            let decay = (1.0 - c.integral_decay_rate * dt).max(0.0);
            if pa < c.deadband_deg {
                self.integral.0 *= decay;
            }
            if ta < c.deadband_deg {
                self.integral.1 *= decay;
            }
        }
        self.integral = (clamp_pan_ctl(c, self.integral.0), clamp_tilt_ctl(c, self.integral.1));
        self.integral
    }

    /// One tick. Returns the command (controller frame, deg) and the phase.
    pub fn step(
        &mut self,
        c: &AutoCtlConfig,
        s: &SearchConfig,
        input: AutoInput,
        t_ns: i64,
        fallback_dt_s: f64,
    ) -> ((f64, f64), AutoPhase) {
        let dt = self.dt(t_ns, fallback_dt_s);
        match input {
            AutoInput::Projected { pan_deg, tilt_deg } => {
                let target =
                    (clamp_pan_ctl(c, pan_deg * c.pan_sign), clamp_tilt_ctl(c, tilt_deg * c.tilt_sign));
                let cur = self.command();
                // Ease into the deadband and cap single-frame step fraction at ~30/s
                // bandwidth instead of a 1-frame deadbeat jump, preserving phase margin
                // against real servo/Wi-Fi actuator lag without slowing final settling.
                let max_frac = if dt > 0.0 { 1.0 - (-30.0 * dt).exp() } else { 1.0 };
                let advance = |pos: f64, goal: f64, scale: f64| {
                    let error = goal - pos;
                    let gain = (error.abs() / (error.abs() + c.deadband_deg).max(f64::EPSILON)).min(max_frac);
                    pos + clampf(error * gain, c.slew_limit_dps * scale * dt)
                };
                let next =
                    (advance(cur.0, target.0, 1.0), advance(cur.1, target.1, c.tilt_scale.clamp(0.0, 1.0)));
                self.limiter.get_or_insert(cur);
                let cmd = self.limit(next, dt, c.command_slew_limit_dps);
                self.last_known = Some(target);
                self.lost_since_ns = None;
                self.search_started_ns = None;
                self.reset_derivative = true;
                (cmd, AutoPhase::Tracking)
            }
            AutoInput::Measured { pan_deg, tilt_deg } => {
                let (ep, et) = (pan_deg * c.pan_sign, tilt_deg * c.tilt_sign);
                if self.reset_derivative || self.search_started_ns.is_some() || self.lost_since_ns.is_some() {
                    // Restart the derivative across gaps and changes of reference frame.
                    self.prev_err = (ep, et);
                    self.prev_d = (0.0, 0.0);
                    self.reset_derivative = false;
                }
                self.lost_since_ns = None;
                self.search_started_ns = None;
                let cmd = self.track(c, ep, et, dt);
                let cmd = self.limit(cmd, dt, c.command_slew_limit_dps);
                self.last_known = Some((clamp_pan_ctl(c, cmd.0 + ep), clamp_tilt_ctl(c, cmd.1 + et)));
                (cmd, AutoPhase::Tracking)
            }
            AutoInput::Hold => {
                self.reset_derivative = true;
                self.lost_since_ns = None;
                (self.command(), AutoPhase::Holding)
            }
            AutoInput::Lost => {
                let lost_since = *self.lost_since_ns.get_or_insert(t_ns);
                let elapsed = (t_ns - lost_since).max(0) as f64 * 1e-9;
                let Some(anchor) = self.last_known.filter(|_| s.enabled) else {
                    return (self.command(), AutoPhase::Idle);
                };
                if elapsed < s.start_after_s {
                    return (self.command(), AutoPhase::Holding);
                }
                let cur = self.command();
                let max_delta = s.scan_speed_dps.max(0.0) * dt.max(0.0);
                if s.timeout_s > 0.0 && elapsed >= s.timeout_s {
                    self.search_started_ns = None;
                    if !s.return_home {
                        return (cur, AutoPhase::Idle);
                    }
                    let next = (slew_toward(cur.0, 0.0, max_delta), slew_toward(cur.1, 0.0, max_delta));
                    let out = self.limit(next, dt, c.command_slew_limit_dps);
                    if out.0.abs() < 1e-6 && out.1.abs() < 1e-6 {
                        self.last_known = None;
                    }
                    return (out, AutoPhase::Home);
                }
                let started = *self.search_started_ns.get_or_insert(t_ns);
                let se = (t_ns - started).max(0) as f64 * 1e-9;
                let r = s
                    .max_radius_deg
                    .max(0.0)
                    .min(s.initial_radius_deg.max(0.0) + s.expansion_rate_dps.max(0.0) * se);
                let (mut dp, mut dtl) = anchor;
                if r > 1e-6 {
                    let ph = s.scan_speed_dps.max(0.0) / r * se;
                    dp += r * ph.sin();
                    dtl += r * s.tilt_amplitude_ratio * (ph * 0.5).sin();
                }
                let desired = (clamp_pan_ctl(c, dp), clamp_tilt_ctl(c, dtl));
                let next =
                    (slew_toward(cur.0, desired.0, max_delta), slew_toward(cur.1, desired.1, max_delta));
                (self.limit(next, dt, c.command_slew_limit_dps), AutoPhase::Searching)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;

    fn tick(
        c: &mut AutoController,
        cfg: &AutoCtlConfig,
        i: &mut i64,
        input: AutoInput,
    ) -> ((f64, f64), AutoPhase) {
        *i += 1;
        c.step(cfg, &SearchConfig::default(), input, *i * 33 * MS, 1.0 / 30.0)
    }

    #[test]
    fn inside_deadband_only_the_first_derivative_kick_moves() {
        // Python starts prev_err at 0, so the first tick carries a small kd kick;
        // after that the deadband holds and the integral bleeds back.
        let cfg = AutoCtlConfig::default();
        let mut c = AutoController::new();
        let mut i = 0;
        let mut worst: f64 = 0.0;
        let mut cmd = (0.0, 0.0);
        for _ in 0..90 {
            (cmd, _) = tick(&mut c, &cfg, &mut i, AutoInput::Measured { pan_deg: 0.5, tilt_deg: -0.5 });
            worst = worst.max(cmd.0.abs()).max(cmd.1.abs());
        }
        assert!(worst < 0.15, "{worst}");
        // integral_decay_rate bleeds it back toward 0 inside the deadband
        assert!(cmd.0.abs() < 0.7 * worst && cmd.1.abs() < 0.7 * worst, "{cmd:?} vs {worst}");
    }

    #[test]
    fn moves_toward_the_error_with_sign() {
        let cfg = AutoCtlConfig::default();
        let mut c = AutoController::new();
        let mut i = 0;
        // Subject 10 deg right and 10 deg up in the camera.
        let (cmd, phase) = tick(&mut c, &cfg, &mut i, AutoInput::Measured { pan_deg: 10.0, tilt_deg: 10.0 });
        assert_eq!(phase, AutoPhase::Tracking);
        // First tick, as the Python controller computes it (prev_err = 0, dt = 1/30 s):
        // rate = kp_far * e + kd * alpha * e / dt, under the 60 dps slew cap.
        let kick = 0.2 * 0.35 * 10.0 * 30.0;
        assert!((cmd.0 - (2.6 * 10.0 + kick) / 30.0).abs() < 1e-9, "{cmd:?}");
        // tilt: sign -1, tilt_scale 0.35 on both terms
        assert!((cmd.1 + (2.6 * 0.35 * 10.0 + 0.35 * kick) / 30.0).abs() < 1e-9, "{cmd:?}");
    }

    #[test]
    fn closed_loop_converges_on_a_still_subject() {
        // Simulate the on-gimbal camera: error = target - command (controller frame).
        let cfg = AutoCtlConfig::default();
        let mut c = AutoController::new();
        let mut i = 0;
        let target = (20.0, 8.0);
        let mut cmd = (0.0, 0.0);
        for _ in 0..600 {
            let e = (target.0 - cmd.0, target.1 - cmd.1);
            // camera frame angles: undo the controller sign
            (cmd, _) = tick(
                &mut c,
                &cfg,
                &mut i,
                AutoInput::Measured { pan_deg: e.0 * cfg.pan_sign, tilt_deg: e.1 * cfg.tilt_sign },
            );
        }
        assert!((cmd.0 - target.0).abs() < 1.0 && (cmd.1 - target.1).abs() < 1.0, "{cmd:?}");
    }

    #[test]
    fn matches_the_python_controller() {
        // Reference: src/output/auto_controller.py compute_auto_command with the
        // repository config.yaml (search off), closed loop on a still subject at
        // (20, 8) deg in the controller frame, 33 ms frames, fps 30.
        let cfg = AutoCtlConfig::default();
        let mut c = AutoController::new();
        let mut i = 0;
        let target = (20.0, 8.0);
        let mut cmd = (0.0, 0.0);
        let expected = [
            (1, 3.133333333, 0.438666667),
            (2, 5.26206, 0.781112173),
            (5, 9.028529765, 1.527687432),
            (10, 12.484162161, 2.425835631),
            (30, 16.996905144, 4.350907452),
            (60, 18.683627828, 5.362958037),
            (120, 19.236932628, 6.623105443),
        ];
        let mut next = 0;
        for k in 1..=120 {
            let e = (target.0 - cmd.0, target.1 - cmd.1);
            let m = AutoInput::Measured { pan_deg: e.0 * cfg.pan_sign, tilt_deg: e.1 * cfg.tilt_sign };
            (cmd, _) = tick(&mut c, &cfg, &mut i, m);
            if next < expected.len() && expected[next].0 == k {
                let (_, p, t) = expected[next];
                assert!(
                    (cmd.0 - p).abs() < 1e-6 && (cmd.1 - t).abs() < 1e-6,
                    "tick {k}: {cmd:?} vs ({p}, {t})"
                );
                next += 1;
            }
        }
        assert_eq!(next, expected.len());
    }

    #[test]
    fn command_slew_is_limited() {
        let cfg = AutoCtlConfig { command_slew_limit_dps: 30.0, ..AutoCtlConfig::default() };
        let mut c = AutoController::new();
        let mut i = 0;
        // The first command seeds the limiter (as in Python); later ones are capped.
        let (mut prev, _) = tick(&mut c, &cfg, &mut i, AutoInput::Measured { pan_deg: 60.0, tilt_deg: 0.0 });
        for _ in 0..20 {
            let (cmd, _) = tick(&mut c, &cfg, &mut i, AutoInput::Measured { pan_deg: 60.0, tilt_deg: 0.0 });
            assert!((cmd.0 - prev.0).abs() <= 30.0 * 0.033 + 1e-9, "{prev:?} -> {cmd:?}");
            prev = cmd;
        }
    }

    #[test]
    fn projected_command_respects_both_slew_limits_signs_and_travel() {
        let cfg = AutoCtlConfig {
            pan_limit_deg: 4.0,
            tilt_limit_deg: 3.0,
            slew_limit_dps: 40.0,
            command_slew_limit_dps: 20.0,
            tilt_scale: 0.25,
            ..AutoCtlConfig::default()
        };
        let mut c = AutoController::new();
        let mut i = 0;
        let mut prev = (0.0, 0.0);
        for sign in [1., -1.] {
            for _ in 0..120 {
                let input = AutoInput::Projected { pan_deg: sign * 30., tilt_deg: sign * 30. };
                let (cmd, phase) = tick(&mut c, &cfg, &mut i, input);
                assert_eq!(phase, AutoPhase::Tracking);
                assert!((cmd.0 - prev.0).abs() <= 20. / 30. + 1e-10);
                assert!((cmd.1 - prev.1).abs() <= 10. / 30. + 1e-10);
                assert!(cmd.0.abs() <= 4. && cmd.1.abs() <= 3.);
                prev = cmd;
            }
            assert!((prev.0 - 4. * sign).abs() < 0.01 && (prev.1 + 3. * sign).abs() < 0.01);
        }
    }

    #[test]
    fn falling_back_to_camera_error_does_not_kick_the_derivative() {
        let cfg = AutoCtlConfig::default();
        let mut c = AutoController::new();
        let mut i = 0;
        for input in [AutoInput::Projected { pan_deg: 4., tilt_deg: 0. }, AutoInput::Hold] {
            let (before, _) = tick(&mut c, &cfg, &mut i, input);
            let measured = AutoInput::Measured { pan_deg: 2., tilt_deg: 0. };
            let (cmd, _) = tick(&mut c, &cfg, &mut i, measured);
            assert!((cmd.0 - before.0 - cfg.kp_near * 2. * 0.033).abs() < 1e-9);
        }
    }

    #[test]
    fn hold_keeps_command_then_search_then_home() {
        let cfg = AutoCtlConfig::default();
        let s = SearchConfig::default();
        let mut c = AutoController::new();
        let mut t = 0i64;
        let mut cmd = (0.0, 0.0);
        for _ in 0..60 {
            t += 33 * MS;
            (cmd, _) = c.step(&cfg, &s, AutoInput::Measured { pan_deg: 5.0, tilt_deg: 0.0 }, t, 1.0 / 30.0);
        }
        t += 33 * MS;
        let (held, ph) = c.step(&cfg, &s, AutoInput::Hold, t, 1.0 / 30.0);
        assert_eq!(ph, AutoPhase::Holding);
        assert_eq!(held, cmd);
        let mut saw_search = false;
        let mut last = (f64::NAN, f64::NAN);
        for _ in 0..(10 * 30) {
            t += 33 * MS;
            let (o, ph) = c.step(&cfg, &s, AutoInput::Lost, t, 1.0 / 30.0);
            saw_search |= ph == AutoPhase::Searching;
            last = o;
        }
        assert!(saw_search);
        assert!(last.0.abs() < 1.0 && last.1.abs() < 1.0, "went home: {last:?}");
    }
}
