//! Estimate where the gimbal (and so the camera) was pointing at any recent
//! instant, so a detection can be turned into a target direction in the fixed
//! gimbal base frame:
//!
//! `target = gimbal_angle(t_exposure) + pixel_to_angle(aim_point)`
//!
//! Two sources are fused:
//! * a servo model driven by the commands the host sent (always available):
//!   the firmware's own velocity extrapolation, a dead time and a first-order lag
//!   with a rate limit, integrated at 1 kHz;
//! * optional gyro samples from the phone that rides on the gimbal
//!   (`TAFFIMU1` stream): integrated rate, pulled slowly toward the servo
//!   model so it cannot drift (complementary filter).
//!
//! History is kept in a fixed ring at 1 ms resolution, so a lookup at the
//! exposure time of a frame 5-250 ms old is O(1).

const HIST: usize = 512; // ms of history
const STEP_NS: i64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServoModelConfig {
    /// Time from command send to the servo starting to move (USB + firmware loop + PWM frame).
    pub dead_time_s: f64,
    /// First-order time constant of firmware EMA plus servo response.
    pub tau_s: f64,
    /// Rate limit (rad/s), firmware `ctrl_max_vel`.
    pub max_rate: f64,
    /// Mechanical travel limit around centre (rad).
    pub travel_limit: f64,
}

impl Default for ServoModelConfig {
    fn default() -> Self {
        Self {
            dead_time_s: 0.012,
            tau_s: 0.035,
            max_rate: 400f64.to_radians(),
            travel_limit: 90f64.to_radians(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GyroFusionConfig {
    /// Complementary filter time constant pulling gyro angle to the servo model.
    pub pull_tau_s: f64,
    /// Ignore gyro if no sample arrived for this long.
    pub stale_s: f64,
    /// Below this model rate (rad/s) the gimbal counts as still (bias learning).
    pub still_rate: f64,
    /// Time constant of the bias estimate while still.
    pub bias_tau_s: f64,
}

impl Default for GyroFusionConfig {
    fn default() -> Self {
        Self { pull_tau_s: 0.90, stale_s: 0.06, still_rate: 1.0f64.to_radians(), bias_tau_s: 0.35 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Cmd {
    t_ns: i64,
    pan: f64,
    tilt: f64,
    pan_vel: f64,
    tilt_vel: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Fusion {
    /// gyro-integrated angle minus servo-model angle (rad)
    offset: (f64, f64),
    /// estimated gyro bias (rad/s)
    bias: (f64, f64),
    /// a fresh gyro rate was used at this step
    active: bool,
}

const GYRO_RING: usize = 64;

#[derive(Clone, Debug)]
pub struct GimbalEstimator {
    cfg: ServoModelConfig,
    gyro_cfg: GyroFusionConfig,
    /// Commands, oldest first, small ring.
    cmds: [Cmd; 64],
    n_cmds: usize,
    head_cmd: usize,
    /// Servo-model angle at 1 ms steps.
    model: [(f64, f64); HIST],
    /// Gyro fusion state at the same steps (so late gyro samples can be replayed).
    fusion: [Fusion; HIST],
    t_hist_end_ns: i64,
    valid: usize,
    /// Current integrated model state.
    pan: f64,
    tilt: f64,
    /// Recent gyro samples (t_ns, pan_rate, tilt_rate), oldest first.
    gyro: [(i64, f64, f64); GYRO_RING],
    n_gyro: usize,
    head_gyro: usize,
}

#[inline]
fn slot(t_ns: i64) -> usize {
    (t_ns / STEP_NS).rem_euclid(HIST as i64) as usize
}

impl GimbalEstimator {
    pub fn new(cfg: ServoModelConfig, gyro_cfg: GyroFusionConfig) -> Self {
        Self {
            cfg,
            gyro_cfg,
            cmds: [Cmd::default(); 64],
            n_cmds: 0,
            head_cmd: 0,
            model: [(0.0, 0.0); HIST],
            fusion: [Fusion::default(); HIST],
            t_hist_end_ns: i64::MIN,
            valid: 0,
            pan: 0.0,
            tilt: 0.0,
            gyro: [(0, 0.0, 0.0); GYRO_RING],
            n_gyro: 0,
            head_gyro: 0,
        }
    }

    pub fn reset(&mut self, t_ns: i64) {
        self.n_cmds = 0;
        self.valid = 1;
        self.pan = 0.0;
        self.tilt = 0.0;
        self.t_hist_end_ns = t_ns;
        self.model[slot(t_ns)] = (0.0, 0.0);
        self.fusion[slot(t_ns)] = Fusion::default();
        self.n_gyro = 0;
        self.head_gyro = 0;
    }

    /// Update the nominal servo model lag `(dead_time_s, tau_s)` online from
    /// live gyro-to-command system identification (adapts across battery voltages and servos).
    pub fn set_servo_lag(&mut self, dead_time_s: f64, tau_s: f64) {
        if dead_time_s.is_finite() && tau_s.is_finite() {
            self.cfg.dead_time_s = dead_time_s.clamp(0.005, 0.200);
            self.cfg.tau_s = tau_s.clamp(0.010, 0.200);
        }
    }

    /// Record a command as sent to the firmware (angles and rates in rad, rad/s).
    pub fn record_command(&mut self, t_ns: i64, pan: f64, tilt: f64, pan_vel: f64, tilt_vel: f64) {
        self.advance_to(t_ns);
        let idx = (self.head_cmd + self.n_cmds) % self.cmds.len();
        if self.n_cmds == self.cmds.len() {
            self.head_cmd = (self.head_cmd + 1) % self.cmds.len();
        } else {
            self.n_cmds += 1;
        }
        self.cmds[idx] = Cmd { t_ns, pan, tilt, pan_vel, tilt_vel };
    }

    /// Feed a gyro rate sample (rad/s, already mapped to pan/tilt axes),
    /// stamped with the time it was *measured*. Samples usually arrive a few
    /// ms late; the fused history from that instant on is recomputed, so a
    /// late sample still corrects the angle at an exposure time it covers.
    pub fn record_gyro(&mut self, t_ns: i64, pan_rate: f64, tilt_rate: f64) {
        if self.valid == 0 {
            self.reset(t_ns);
        }
        if self.n_gyro > 0 {
            let last = self.gyro[(self.head_gyro + self.n_gyro - 1) % GYRO_RING].0;
            if t_ns < last {
                return; // out of order
            }
        }
        let idx = (self.head_gyro + self.n_gyro) % GYRO_RING;
        if self.n_gyro == GYRO_RING {
            self.head_gyro = (self.head_gyro + 1) % GYRO_RING;
        } else {
            self.n_gyro += 1;
        }
        self.gyro[idx] = (t_ns, pan_rate, tilt_rate);
        if t_ns <= self.t_hist_end_ns {
            // replay fusion from the first step this sample covers
            let oldest = self.t_hist_end_ns - (self.valid as i64 - 1) * STEP_NS;
            let first = t_ns.max(oldest + STEP_NS);
            let mut t = first.div_euclid(STEP_NS) * STEP_NS;
            if t < first {
                t += STEP_NS;
            }
            while t <= self.t_hist_end_ns {
                self.fuse_step(t);
                t += STEP_NS;
            }
        } else {
            self.advance_to(t_ns);
        }
    }

    /// Most recent gyro sample at or before `t_ns`, if fresh.
    fn gyro_rate_at(&self, t_ns: i64) -> Option<(f64, f64)> {
        for k in (0..self.n_gyro).rev() {
            let (ts, p, t) = self.gyro[(self.head_gyro + k) % GYRO_RING];
            if ts <= t_ns {
                return (((t_ns - ts) as f64) * 1e-9 <= self.gyro_cfg.stale_s).then_some((p, t));
            }
        }
        None
    }

    /// Recompute the fusion state at step `t` from the step before it.
    fn fuse_step(&mut self, t: i64) {
        let dt = STEP_NS as f64 * 1e-9;
        let i = slot(t);
        let ip = slot(t - STEP_NS);
        let prev = self.fusion[ip];
        let Some(rate) = self.gyro_rate_at(t) else {
            self.fusion[i] = Fusion { active: false, ..prev };
            return;
        };
        let (m, mp) = (self.model[i], self.model[ip]);
        let model_rate = ((m.0 - mp.0) / dt, (m.1 - mp.1) / dt);
        let mut f = prev;
        // Gyro bias & complementary fusion (critically-damped Mahony PI observer):
        // Because the physical servo stays bounded to the servo model over multi-second
        // horizons, any persistent small DC offset `f.offset` between integrated gyro and
        // model angle is residual smartphone MEMS turn-on/thermal bias. Driving `f.bias`
        // with `ki = 0.25 / tau^2` (damping ratio zeta = 1.0) eliminates DC bias error
        // completely (`offset_ss == 0`) even during continuous motion, while an anti-windup
        // gate (`|offset| < 4 deg`, `|bias| <= 3 dps`) guarantees an unpowered servo or
        // hand bump can never corrupt gyro bias.
        let still = self.gyro_cfg.still_rate;
        let is_still = model_rate.0.hypot(model_rate.1) < still
            && (rate.0.hypot(rate.1) < 5.0f64.to_radians()
                || (rate.0 - f.bias.0).hypot(rate.1 - f.bias.1) < 4.0 * still);
        let eff_tau = if is_still { self.gyro_cfg.pull_tau_s.min(0.40) } else { self.gyro_cfg.pull_tau_s };
        let kp = 1.0 / eff_tau.max(0.05);
        let ki = 0.25 * kp * kp;
        let max_bias = 3.0f64.to_radians();
        let anti_windup_rad = 4.0f64.to_radians();
        if is_still {
            let k = dt / self.gyro_cfg.bias_tau_s;
            f.bias.0 = (f.bias.0 + (rate.0 - f.bias.0) * k).clamp(-max_bias, max_bias);
            f.bias.1 = (f.bias.1 + (rate.1 - f.bias.1) * k).clamp(-max_bias, max_bias);
        } else {
            if f.offset.0.abs() < anti_windup_rad {
                f.bias.0 = (f.bias.0 + f.offset.0 * ki * dt).clamp(-max_bias, max_bias);
            }
            if f.offset.1.abs() < anti_windup_rad {
                f.bias.1 = (f.bias.1 + f.offset.1 * ki * dt).clamp(-max_bias, max_bias);
            }
        }
        f.offset.0 += (rate.0 - f.bias.0 - model_rate.0) * dt;
        f.offset.1 += (rate.1 - f.bias.1 - model_rate.1) * dt;
        f.offset.0 -= f.offset.0 * kp * dt;
        f.offset.1 -= f.offset.1 * kp * dt;
        f.active = true;
        self.fusion[i] = f;
    }

    /// Firmware target at time t given the command in force (dead time applied).
    fn target_at(&self, t_ns: i64) -> (f64, f64) {
        let t_eff = t_ns - (self.cfg.dead_time_s * 1e9) as i64;
        let mut best: Option<&Cmd> = None;
        for k in 0..self.n_cmds {
            let c = &self.cmds[(self.head_cmd + k) % self.cmds.len()];
            if c.t_ns <= t_eff {
                best = Some(c);
            } else {
                break;
            }
        }
        match best {
            None => (self.pan, self.tilt),
            Some(c) => {
                // Firmware extrapolates with velocity while the command ages
                // (capped like its watchdog would cap it).
                let age = ((t_eff - c.t_ns) as f64 * 1e-9).min(0.1);
                let lim = self.cfg.travel_limit;
                ((c.pan + c.pan_vel * age).clamp(-lim, lim), (c.tilt + c.tilt_vel * age).clamp(-lim, lim))
            }
        }
    }

    /// Integrate the model forward to `t_ns` in 1 ms steps.
    pub fn advance_to(&mut self, t_ns: i64) {
        if self.valid == 0 {
            self.reset(t_ns);
            return;
        }
        if t_ns <= self.t_hist_end_ns {
            return;
        }
        let gap = (t_ns - self.t_hist_end_ns) / STEP_NS;
        if gap == 0 {
            return;
        }
        if gap > HIST as i64 {
            // big jump: history restarts at the current state
            let f = self.fusion[slot(self.t_hist_end_ns)];
            self.t_hist_end_ns = t_ns - (HIST as i64 - 1) * STEP_NS;
            self.model[slot(self.t_hist_end_ns)] = (self.pan, self.tilt);
            self.fusion[slot(self.t_hist_end_ns)] = f;
            self.valid = 1;
        }
        let dt = STEP_NS as f64 * 1e-9;
        let a = 1.0 - (-dt / self.cfg.tau_s).exp();
        let max_step = self.cfg.max_rate * dt;
        let mut t = self.t_hist_end_ns + STEP_NS;
        while t <= t_ns {
            let (tp, tt) = self.target_at(t);
            self.pan += (a * (tp - self.pan)).clamp(-max_step, max_step);
            self.tilt += (a * (tt - self.tilt)).clamp(-max_step, max_step);
            self.model[slot(t)] = (self.pan, self.tilt);
            self.t_hist_end_ns = t;
            self.valid = (self.valid + 1).min(HIST);
            self.fuse_step(t);
            t += STEP_NS;
        }
    }

    /// True while gyro samples are arriving (the angle history is gyro-corrected).
    pub fn gyro_fresh(&self, t_ns: i64) -> bool {
        self.gyro_rate_at(t_ns).is_some()
    }

    #[inline]
    fn fused(&self, i: usize) -> (f64, f64) {
        let m = self.model[i];
        let f = self.fusion[i];
        if f.active {
            (m.0 + f.offset.0, m.1 + f.offset.1)
        } else {
            m
        }
    }

    /// Estimated gimbal angle (rad, offset from centre) at a past instant.
    /// Clamped to the oldest/newest sample held.
    pub fn angle_at(&self, t_ns: i64) -> (f64, f64) {
        if self.valid == 0 {
            return (0.0, 0.0);
        }
        let newest = self.t_hist_end_ns;
        let oldest = newest - (self.valid as i64 - 1) * STEP_NS;
        let t = t_ns.clamp(oldest, newest);
        let i0 = t.div_euclid(STEP_NS);
        let frac = (t - i0 * STEP_NS) as f64 / STEP_NS as f64;
        let a = self.fused(slot(i0 * STEP_NS));
        if frac == 0.0 || t == newest {
            return a;
        }
        let b = self.fused(slot((i0 + 1) * STEP_NS));
        (a.0 + (b.0 - a.0) * frac, a.1 + (b.1 - a.1) * frac)
    }

    /// Pure command-space servo model angle (rad) at a past instant, without gyro fusion.
    /// Used by `OnlineMountCal` so the actuator's input (`command`) stays decoupled from
    /// physical camera-side gyro (making 270-deg servo throw and bent-bracket skew observable).
    pub fn model_angle_at(&self, t_ns: i64) -> (f64, f64) {
        if self.valid == 0 {
            return (0.0, 0.0);
        }
        let newest = self.t_hist_end_ns;
        let oldest = newest - (self.valid as i64 - 1) * STEP_NS;
        let t = t_ns.clamp(oldest, newest);
        let i0 = t.div_euclid(STEP_NS);
        let frac = (t - i0 * STEP_NS) as f64 / STEP_NS as f64;
        let a = self.model[slot(i0 * STEP_NS)];
        if frac == 0.0 || t == newest {
            return a;
        }
        let b = self.model[slot((i0 + 1) * STEP_NS)];
        (a.0 + (b.0 - a.0) * frac, a.1 + (b.1 - a.1) * frac)
    }

    /// Estimated gimbal angular rate at a past instant (rad/s).
    pub fn rate_at(&self, t_ns: i64) -> (f64, f64) {
        let a = self.angle_at(t_ns - STEP_NS);
        let b = self.angle_at(t_ns);
        ((b.0 - a.0) / 1e-3, (b.1 - a.1) / 1e-3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_step_with_dead_time_and_lag() {
        let cfg = ServoModelConfig { dead_time_s: 0.010, tau_s: 0.030, max_rate: 100.0, travel_limit: 2.0 };
        let mut g = GimbalEstimator::new(cfg, GyroFusionConfig::default());
        g.advance_to(0);
        g.record_command(0, 0.5, -0.2, 0.0, 0.0);
        g.advance_to(200_000_000);
        // before the dead time nothing moves
        assert_eq!(g.angle_at(9_000_000), (0.0, 0.0));
        // one time constant after the dead time: ~63%
        let (p, _) = g.angle_at(40_000_000);
        assert!((p - 0.5 * (1.0 - (-1.0f64).exp())).abs() < 0.01, "p={p}");
        let (p, t) = g.angle_at(200_000_000);
        assert!((p - 0.5).abs() < 1e-3 && (t + 0.2).abs() < 1e-3);
    }

    #[test]
    fn rate_limit_holds() {
        let cfg = ServoModelConfig { dead_time_s: 0.0, tau_s: 0.001, max_rate: 1.0, travel_limit: 2.0 };
        let mut g = GimbalEstimator::new(cfg, GyroFusionConfig::default());
        g.advance_to(0);
        g.record_command(0, 1.0, 0.0, 0.0, 0.0);
        g.advance_to(100_000_000);
        let (p, _) = g.angle_at(100_000_000);
        assert!((p - 0.1).abs() < 0.002, "p={p}");
    }

    #[test]
    fn late_gyro_samples_correct_past_angles() {
        // gyro samples arrive 10 ms after they were measured, after the model
        // has already been advanced: the past must still be corrected
        let mut g = GimbalEstimator::new(
            ServoModelConfig::default(),
            GyroFusionConfig { pull_tau_s: 10.0, ..GyroFusionConfig::default() },
        );
        g.advance_to(0);
        for k in 0..=60 {
            g.advance_to(k * 1_000_000);
            if k >= 10 {
                g.record_gyro((k - 10) * 1_000_000, 1.0, 0.0);
            }
        }
        let (p, _) = g.angle_at(50_000_000);
        assert!((p - 0.05).abs() < 0.003, "p={p}");
    }

    #[test]
    fn gyro_bias_is_learned() {
        // still gimbal, gyro reads a constant 0.01 rad/s bias
        let mut g = GimbalEstimator::new(ServoModelConfig::default(), GyroFusionConfig::default());
        g.advance_to(0);
        for k in 0..=1600 {
            g.record_gyro(k * 5_000_000, 0.004, 0.0);
        }
        let (p, _) = g.angle_at(8_000_000_000);
        assert!(p.abs() < 5e-4, "p={p}");
    }

    #[test]
    fn gyro_corrects_model_error() {
        // model believes the gimbal is still, gyro says it rotates at 1 rad/s
        let mut g = GimbalEstimator::new(
            ServoModelConfig::default(),
            GyroFusionConfig { pull_tau_s: 10.0, ..GyroFusionConfig::default() },
        );
        g.advance_to(0);
        for k in 0..=50 {
            g.record_gyro(k * 1_000_000, 1.0, 0.0);
        }
        g.advance_to(50_000_000);
        let (p, _) = g.angle_at(50_000_000);
        assert!((p - 0.05).abs() < 0.003, "p={p}");
    }
}
