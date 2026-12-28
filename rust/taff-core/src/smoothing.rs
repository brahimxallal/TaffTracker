//! Anti-jitter output filters ported from the Python host:
//! * `VelocitySmoother2`: per-axis EMA + slew cap + deadband (`src/output/velocity_smoother.py`).
//! * `BacklashCompensator`: short reversal pulse (`src/output/command_smoother.py`).
//! * `MicroRelock`: brief-loss reacquisition gain ramp (`src/output/auto_controller.py`).
//!
//! All types are allocation-free and safe-by-default (`enabled = false` / `ramp_frames = 0`).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocitySmootherConfig {
    pub enabled: bool,
    pub alpha: f64,
    pub deadband_dps: f64,
    pub slew_dps_per_s: f64,
}

impl Default for VelocitySmootherConfig {
    fn default() -> Self {
        Self { enabled: false, alpha: 0.45, deadband_dps: 6.0, slew_dps_per_s: 1800.0 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct VelocityAxis {
    prev: f64,
    init: bool,
}

impl VelocityAxis {
    fn reset(&mut self) {
        self.prev = 0.0;
        self.init = false;
    }

    fn smooth(&mut self, v: f64, dt_s: f64, cfg: &VelocitySmootherConfig) -> f64 {
        if !cfg.enabled {
            self.prev = v;
            self.init = true;
            return v;
        }
        let a = cfg.alpha.clamp(0.0, 1.0);
        let mut ema = if !self.init {
            self.init = true;
            v
        } else {
            a * v + (1.0 - a) * self.prev
        };
        if cfg.slew_dps_per_s > 0.0 && dt_s > 0.0 {
            let max_step = cfg.slew_dps_per_s * dt_s;
            if ema * self.prev < 0.0 {
                // Reversing across zero: drop stale opposite-sign velocity immediately to 0
                // (never refuse to brake!), and cap only the new opposite-direction kick.
                ema = ema.clamp(-max_step, max_step);
            } else if ema.abs() > self.prev.abs() {
                // Accelerating away from zero: apply spike slew cap.
                let delta = (ema - self.prev).clamp(-max_step, max_step);
                ema = self.prev + delta;
            }
            // Decelerating toward zero (`same sign && |ema| <= |prev|`): never handcuff braking!
        }
        if ema.abs() < cfg.deadband_dps.max(0.0) {
            ema = 0.0;
        }
        self.prev = ema;
        ema
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VelocitySmoother2 {
    pan: VelocityAxis,
    tilt: VelocityAxis,
}

impl VelocitySmoother2 {
    pub fn reset(&mut self) {
        self.pan.reset();
        self.tilt.reset();
    }

    pub fn smooth(&mut self, vp: f64, vt: f64, dt_s: f64, cfg: &VelocitySmootherConfig) -> (f64, f64) {
        (self.pan.smooth(vp, dt_s, cfg), self.tilt.smooth(vt, dt_s, cfg))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BacklashConfig {
    pub enabled: bool,
    pub pan_deg: f64,
    pub tilt_deg: f64,
    pub min_step_deg: f64,
    pub pulse_decay_dps: f64,
}

impl Default for BacklashConfig {
    fn default() -> Self {
        Self { enabled: false, pan_deg: 0.20, tilt_deg: 0.06, min_step_deg: 0.35, pulse_decay_dps: 10.0 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BacklashAxis {
    prev_cmd: Option<f64>,
    direction: i8,
    offset: f64,
}

impl BacklashAxis {
    fn reset(&mut self) {
        self.prev_cmd = None;
        self.direction = 0;
        self.offset = 0.0;
    }

    fn compensate(&mut self, cmd: f64, amount: f64, dt_s: f64, min_step: f64, decay_dps: f64) -> f64 {
        let Some(prev) = self.prev_cmd else {
            self.prev_cmd = Some(cmd);
            return cmd;
        };
        let delta = cmd - prev;
        self.prev_cmd = Some(cmd);
        let thr = min_step.max(0.0);
        let dir = if delta > thr {
            1
        } else if delta < -thr {
            -1
        } else {
            0
        };
        if amount > 0.0 && dir != 0 {
            if self.direction != 0 && dir != self.direction {
                self.offset = f64::from(dir) * amount;
            }
            self.direction = dir;
        }
        if self.offset != 0.0 && decay_dps > 0.0 && dt_s > 0.0 {
            let step = decay_dps * dt_s;
            if self.offset > step {
                self.offset -= step;
            } else if self.offset < -step {
                self.offset += step;
            } else {
                self.offset = 0.0;
            }
        }
        cmd + self.offset
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BacklashCompensator {
    pan: BacklashAxis,
    tilt: BacklashAxis,
}

impl BacklashCompensator {
    pub fn reset(&mut self) {
        self.pan.reset();
        self.tilt.reset();
    }

    pub fn compensate(&mut self, pan: f64, tilt: f64, dt_s: f64, cfg: &BacklashConfig) -> (f64, f64) {
        if !cfg.enabled {
            self.reset();
            self.pan.prev_cmd = Some(pan);
            self.tilt.prev_cmd = Some(tilt);
            return (pan, tilt);
        }
        (
            self.pan.compensate(pan, cfg.pan_deg, dt_s, cfg.min_step_deg, cfg.pulse_decay_dps),
            self.tilt.compensate(tilt, cfg.tilt_deg, dt_s, cfg.min_step_deg, cfg.pulse_decay_dps),
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicroRelockConfig {
    pub min_loss_s: f64,
    pub window_s: f64,
    pub gain: f64,
    pub ramp_frames: u32,
}

impl Default for MicroRelockConfig {
    fn default() -> Self {
        Self { min_loss_s: 0.025, window_s: 0.12, gain: 0.35, ramp_frames: 0 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MicroRelock {
    was_tracking: bool,
    lost_since_ns: Option<i64>,
    remaining: u32,
    total: u32,
}

impl MicroRelock {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Call on each frame with whether a real measurement is driving tracking.
    /// Returns the step gain in `(0, 1]`.
    pub fn step(&mut self, tracking: bool, t_ns: i64, cfg: &MicroRelockConfig) -> f64 {
        if cfg.ramp_frames == 0 {
            self.was_tracking = tracking;
            return 1.0;
        }
        if !tracking {
            if self.was_tracking || self.lost_since_ns.is_none() {
                self.lost_since_ns = Some(t_ns);
            }
            self.was_tracking = false;
            return 1.0;
        }
        if !self.was_tracking {
            if let Some(lost_ns) = self.lost_since_ns {
                let lost_s = (t_ns - lost_ns).max(0) as f64 * 1e-9;
                if lost_s >= cfg.min_loss_s.max(0.0) && lost_s <= cfg.window_s.max(0.0) {
                    self.remaining = cfg.ramp_frames;
                    self.total = cfg.ramp_frames;
                }
            }
        }
        self.was_tracking = true;
        self.lost_since_ns = None;
        if self.remaining == 0 {
            return 1.0;
        }
        let total = self.total.max(1);
        let elapsed = total - self.remaining;
        self.remaining -= 1;
        let floor = cfg.gain.clamp(0.0, 1.0);
        floor + (1.0 - floor) * (f64::from(elapsed) / f64::from(total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocity_smoother_snaps_noise_inside_deadband_and_limits_spikes() {
        let cfg =
            VelocitySmootherConfig { enabled: true, alpha: 0.45, deadband_dps: 6.0, slew_dps_per_s: 1800.0 };
        let mut sm = VelocitySmoother2::default();
        assert_eq!(sm.smooth(4.0, -5.5, 1.0 / 30.0, &cfg), (0.0, 0.0));
        // Sudden 300 dps single-frame spike is both EMA-damped and slew-capped (1800 * 1/30 = 60 dps).
        let (vp, _) = sm.smooth(300.0, 0.0, 1.0 / 30.0, &cfg);
        assert!((vp - 60.0).abs() < 1e-9, "got {vp}");
    }

    #[test]
    fn velocity_smoother_brakes_immediately_on_stop_or_reversal_without_slew_handcuff() {
        let cfg =
            VelocitySmootherConfig { enabled: true, alpha: 0.85, deadband_dps: 6.0, slew_dps_per_s: 1800.0 };
        let mut sm = VelocitySmoother2::default();
        // Ramp cleanly up to -200 dps cruise.
        let mut v0 = 0.0;
        for _ in 0..10 {
            v0 = sm.smooth(-200.0, 0.0, 0.016, &cfg).0;
        }
        assert!(v0 <= -195.0, "expected -200 dps cruise, got {v0}");
        // Sudden dead stop (`0.0 dps`): must brake straight to EMA (~-30 dps), NOT handcuffed to -171 dps!
        let (v1, _) = sm.smooth(0.0, 0.0, 0.016, &cfg);
        assert!(v1.abs() < 35.0, "stop must brake immediately without 1800 dps^2 lag, got {v1}");
        // Reversal (`-200 -> +200`): must cross zero immediately while capping only the new +kick.
        let mut sm2 = VelocitySmoother2::default();
        for _ in 0..10 {
            let _ = sm2.smooth(-200.0, 0.0, 0.016, &cfg);
        }
        let (vr, _) = sm2.smooth(200.0, 0.0, 0.016, &cfg);
        assert!(vr > 0.0 && vr <= 1800.0 * 0.016 + 1e-9, "reversal must cross zero and cap kick: {vr}");
    }

    #[test]
    fn backlash_emits_short_reversal_pulse_that_decays() {
        let cfg = BacklashConfig { enabled: true, ..BacklashConfig::default() };
        let mut bc = BacklashCompensator::default();
        assert_eq!(bc.compensate(0.0, 0.0, 1.0 / 30.0, &cfg), (0.0, 0.0));
        assert_eq!(bc.compensate(2.0, 0.0, 1.0 / 30.0, &cfg), (2.0, 0.0));
        // Reversal of -1 deg triggers -0.20 deg pulse, partially decayed by 10/30 = 0.333 -> zeroed!
        // Use 60 fps (dt=1/60 -> decay=0.1667) so residual pulse is clearly visible.
        let mut bc60 = BacklashCompensator::default();
        bc60.compensate(0.0, 0.0, 1.0 / 60.0, &cfg);
        bc60.compensate(2.0, 0.0, 1.0 / 60.0, &cfg);
        let (rev, _) = bc60.compensate(1.0, 0.0, 1.0 / 60.0, &cfg);
        assert!(rev < 1.0 && rev > 0.79, "expected small negative backlash pulse, got {rev}");
        let (settled, _) = bc60.compensate(1.0, 0.0, 1.0 / 60.0, &cfg);
        assert!((settled - 1.0).abs() < 1e-9);
    }

    #[test]
    fn micro_relock_ramps_only_for_brief_losses() {
        let cfg = MicroRelockConfig { min_loss_s: 0.025, window_s: 0.12, gain: 0.35, ramp_frames: 4 };
        let mut mr = MicroRelock::default();
        assert_eq!(mr.step(true, 0, &cfg), 1.0);
        assert_eq!(mr.step(false, 33_000_000, &cfg), 1.0);
        // Reacquire after 66 ms (inside 25..120 ms window)
        let g0 = mr.step(true, 99_000_000, &cfg);
        let g1 = mr.step(true, 132_000_000, &cfg);
        let g2 = mr.step(true, 165_000_000, &cfg);
        let g3 = mr.step(true, 198_000_000, &cfg);
        let g4 = mr.step(true, 231_000_000, &cfg);
        assert!((g0 - 0.35).abs() < 1e-9);
        assert!(g1 > g0 && g2 > g1 && g3 > g2 && (g4 - 1.0).abs() < 1e-9);
    }
}
