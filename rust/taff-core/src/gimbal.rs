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
    /// True optical/pacer command velocity (rad/s) for timestamp-aligned IMU system ID
    /// even when wire packets carry zero velocity (no ESP32 extrapolation).
    opt_pan_vel: f64,
    opt_tilt_vel: f64,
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
    pan_dead_time_s: f64,
    pan_tau_s: f64,
    tilt_dead_time_s: f64,
    tilt_tau_s: f64,
    pan_max_rate: f64,
    tilt_max_rate: f64,
    gyro_cfg: GyroFusionConfig,
    /// Commands, oldest first, ring holding >= 1.28 s @ 100 Hz pacer.
    cmds: [Cmd; 128],
    n_cmds: usize,
    head_cmd: usize,
    /// Servo-model angle at 1 ms steps.
    model: [(f64, f64); HIST],
    /// Gyro fusion state at the same steps (so late gyro samples can be replayed).
    fusion: [Fusion; HIST],
    /// Visual-odometry (`bg_flow`) complementary offset `(pan, tilt)` (rad) at 1 ms steps:
    /// cancels servo dead-time, stick-slip, and backlash in `IMM` whenever real-time gyro
    /// is unavailable, while leaving `model_angle_at()` 100% pure command-space.
    vis_offset: [(f64, f64); HIST],
    vis_t_end_ns: i64,
    vis_active: bool,
    t_hist_end_ns: i64,
    valid: usize,
    /// Current integrated model state.
    pan: f64,
    tilt: f64,
    /// Recent gyro samples (t_ns, pan_rate_opt, tilt_rate_opt), oldest first.
    /// `None` on an axis leaves that axis on its pure servo model without dragging offset to 0.
    gyro: [(i64, Option<f64>, Option<f64>); GYRO_RING],
    n_gyro: usize,
    head_gyro: usize,
}

#[inline]
fn slot(t_ns: i64) -> usize {
    (t_ns / STEP_NS).rem_euclid(HIST as i64) as usize
}

impl GimbalEstimator {
    /// Derive realistic loaded per-axis physical slew ceilings (rad/s) from the
    /// identified plant lag span (`dead_time + tau`), capped by `cfg.max_rate`:
    /// - Fast digital bus servos (`<= 42 ms`, e.g. STS3215): full `cfg.max_rate` (400 dps).
    /// - Loaded 6.0-6.4 V MG996R (`60-75 ms`): ~195 dps pan / ~140 dps tilt.
    /// - Sluggish 4.8 V / worn packs (`>= 165 ms`): ~150 dps pan / ~110 dps tilt.
    ///
    /// Prevents `GimbalEstimator` from racing 2x faster than a rate-saturated analog servo
    /// and injecting phantom target velocity into `z = gpan + ep` (Take 20 fix).
    fn compute_axis_rate_cap(base_max_rate: f64, span_s: f64, is_tilt: bool) -> f64 {
        let analog = ((span_s - 0.038) / 0.014).clamp(0.0, 1.0);
        if analog <= 0.0 {
            return base_max_rate;
        }
        let slow = ((span_s - 0.060) / 0.105).clamp(0.0, 1.0);
        let phys_dps = if is_tilt { 140.0 - 30.0 * slow } else { 210.0 - 60.0 * slow };
        let phys_rad = phys_dps.to_radians();
        let blended = base_max_rate + (phys_rad - base_max_rate) * analog;
        blended.min(base_max_rate)
    }

    fn refresh_axis_rate_caps(&mut self) {
        self.pan_max_rate = Self::compute_axis_rate_cap(
            self.cfg.max_rate,
            self.pan_dead_time_s + self.pan_tau_s,
            false,
        );
        self.tilt_max_rate = Self::compute_axis_rate_cap(
            self.cfg.max_rate,
            self.tilt_dead_time_s + self.tilt_tau_s,
            true,
        );
    }

    pub fn new(cfg: ServoModelConfig, gyro_cfg: GyroFusionConfig) -> Self {
        let mut s = Self {
            pan_dead_time_s: cfg.dead_time_s,
            pan_tau_s: cfg.tau_s,
            tilt_dead_time_s: cfg.dead_time_s,
            tilt_tau_s: cfg.tau_s,
            pan_max_rate: cfg.max_rate,
            tilt_max_rate: cfg.max_rate,
            cfg,
            gyro_cfg,
            cmds: [Cmd::default(); 128],
            n_cmds: 0,
            head_cmd: 0,
            model: [(0.0, 0.0); HIST],
            fusion: [Fusion::default(); HIST],
            vis_offset: [(0.0, 0.0); HIST],
            vis_t_end_ns: i64::MIN,
            vis_active: false,
            t_hist_end_ns: i64::MIN,
            valid: 0,
            pan: 0.0,
            tilt: 0.0,
            gyro: [(0, None, None); GYRO_RING],
            n_gyro: 0,
            head_gyro: 0,
        };
        s.refresh_axis_rate_caps();
        s
    }

    pub fn reset(&mut self, t_ns: i64) {
        self.n_cmds = 0;
        self.valid = 1;
        self.pan = 0.0;
        self.tilt = 0.0;
        self.t_hist_end_ns = t_ns;
        self.model[slot(t_ns)] = (0.0, 0.0);
        self.fusion[slot(t_ns)] = Fusion::default();
        self.vis_offset = [(0.0, 0.0); HIST];
        self.vis_t_end_ns = i64::MIN;
        self.vis_active = false;
        self.n_gyro = 0;
        self.head_gyro = 0;
    }

    /// Update the nominal servo model lag `(dead_time_s, tau_s)` online for both axes
    /// from live system identification (adapts across battery voltages, servos, and firmware).
    pub fn set_servo_lag(&mut self, dead_time_s: f64, tau_s: f64) {
        if dead_time_s.is_finite() && tau_s.is_finite() {
            let dt = dead_time_s.clamp(0.005, 0.220);
            let tau = tau_s.clamp(0.010, 0.220);
            self.cfg.dead_time_s = dt;
            self.cfg.tau_s = tau;
            self.pan_dead_time_s = dt;
            self.pan_tau_s = tau;
            self.tilt_dead_time_s = dt;
            self.tilt_tau_s = tau;
            self.refresh_axis_rate_caps();
        }
    }

    /// Update per-axis servo model lag `(pan_dt, pan_tau, tilt_dt, tilt_tau)` online.
    /// `None` preserves that axis's current identified/configured value.
    pub fn set_axis_servo_lag(
        &mut self,
        pan: Option<(f64, f64)>,
        tilt: Option<(f64, f64)>,
    ) {
        if let Some((dt, tau)) = pan {
            if dt.is_finite() && tau.is_finite() {
                self.pan_dead_time_s = dt.clamp(0.005, 0.220);
                self.pan_tau_s = tau.clamp(0.010, 0.220);
                self.cfg.dead_time_s = self.pan_dead_time_s;
                self.cfg.tau_s = self.pan_tau_s;
            }
        }
        if let Some((dt, tau)) = tilt {
            if dt.is_finite() && tau.is_finite() {
                self.tilt_dead_time_s = dt.clamp(0.005, 0.220);
                self.tilt_tau_s = tau.clamp(0.010, 0.220);
            }
        }
        self.refresh_axis_rate_caps();
    }

    /// Current effective servo time constant (s), max across pan/tilt.
    pub fn effective_tau_s(&self) -> f64 {
        self.pan_tau_s.max(self.tilt_tau_s)
    }

    /// Current effective total servo span `dead_time + tau` (s), max across pan/tilt.
    pub fn effective_span_s(&self) -> f64 {
        (self.pan_dead_time_s + self.pan_tau_s).max(self.tilt_dead_time_s + self.tilt_tau_s)
    }

    /// Record a command as sent to the firmware (angles and rates in rad, rad/s).
    pub fn record_command(&mut self, t_ns: i64, pan: f64, tilt: f64, pan_vel: f64, tilt_vel: f64) {
        self.record_command_with_optical_vel(t_ns, pan, tilt, pan_vel, tilt_vel, pan_vel, tilt_vel);
    }

    /// Record a wire command plus its true optical command velocity (rad/s) for
    /// exact timestamp-aligned IMU cross-correlation even across HTTP/Wi-Fi batching jitter.
    #[allow(clippy::too_many_arguments)]
    pub fn record_command_with_optical_vel(
        &mut self,
        t_ns: i64,
        pan: f64,
        tilt: f64,
        pan_vel: f64,
        tilt_vel: f64,
        opt_pan_vel: f64,
        opt_tilt_vel: f64,
    ) {
        self.advance_to(t_ns);
        let idx = (self.head_cmd + self.n_cmds) % self.cmds.len();
        if self.n_cmds == self.cmds.len() {
            self.head_cmd = (self.head_cmd + 1) % self.cmds.len();
        } else {
            self.n_cmds += 1;
        }
        self.cmds[idx] = Cmd { t_ns, pan, tilt, pan_vel, tilt_vel, opt_pan_vel, opt_tilt_vel };
    }

    /// True optical command velocity (deg/s) that was in force at historical instant `t_ns`.
    pub fn commanded_vel_dps_at(&self, t_ns: i64) -> (f64, f64) {
        let mut best: Option<&Cmd> = None;
        for k in 0..self.n_cmds {
            let c = &self.cmds[(self.head_cmd + k) % self.cmds.len()];
            if c.t_ns <= t_ns {
                best = Some(c);
            } else {
                break;
            }
        }
        match best {
            Some(c) if (t_ns - c.t_ns) <= 250_000_000 => {
                (c.opt_pan_vel.to_degrees(), c.opt_tilt_vel.to_degrees())
            }
            _ => (0.0, 0.0),
        }
    }

    /// Reset gyro fusion offsets (e.g. after correcting an inverted browser gyro axis).
    pub fn reset_gyro_fusion(&mut self) {
        self.n_gyro = 0;
        self.head_gyro = 0;
        for f in &mut self.fusion {
            *f = Fusion::default();
        }
    }

    /// Reset visual-odometry complementary offsets (e.g. after a servo polarity flip).
    pub fn reset_visual_fusion(&mut self) {
        self.vis_offset = [(0.0, 0.0); HIST];
        self.vis_t_end_ns = i64::MIN;
        self.vis_active = false;
    }

    /// Feed a high-confidence static-background optical rotation increment `(d_pan_rad, d_tilt_rad)`
    /// measured across `[t_prev_ns, t_curr_ns]` (exact exposure timestamps, gimbal-aligned radians).
    ///
    /// Complementary-fuses optical camera motion against `model_angle_at()` (`pull_tau = 0.65 s`)
    /// so `angle_at(t_exp)` tracks true physical camera rotation with zero servo-lag or backlash
    /// mismatch even when real-time phone gyro is unavailable or lagged. `model_angle_at()` remains
    /// pure command-space so `OnlineMountCal` stays completely uncoupled.
    pub fn record_visual_motion(
        &mut self,
        t_prev_ns: i64,
        t_curr_ns: i64,
        d_pan_rad: f64,
        d_tilt_rad: f64,
    ) {
        if self.valid == 0 || t_curr_ns <= t_prev_ns || !d_pan_rad.is_finite() || !d_tilt_rad.is_finite() {
            return;
        }
        let dt_s = (t_curr_ns - t_prev_ns) as f64 * 1e-9;
        if !(0.004..=0.15).contains(&dt_s) {
            return;
        }
        let newest = self.t_hist_end_ns;
        let oldest = newest - (self.valid as i64 - 1) * STEP_NS;
        if t_curr_ns < oldest || t_prev_ns < oldest {
            return;
        }
        let t_end = t_curr_ns.min(newest);
        let t_start = t_prev_ns.max(oldest);
        if t_end <= t_start {
            return;
        }
        let (mp0, mt0) = self.model_angle_at(t_start);
        let (mp1, mt1) = self.model_angle_at(t_end);
        let prev_off = if self.vis_active && (t_start - self.vis_t_end_ns).abs() <= 180_000_000 {
            self.vis_offset[slot(t_start)]
        } else {
            (0.0, 0.0)
        };
        // Fast dynamic motion gets a 0.65 s tether so servo lag & backlash cancel cleanly in IMM;
        // once physical camera motion settles (< 2.5 dps) while commands creep (< 8 dps), tighten
        // pull_tau to 0.14 s so static gear-backlash residuals bleed out and let IMM settle to 0.0 deg.
        let vis_speed_dps = d_pan_rad.hypot(d_tilt_rad).to_degrees() / dt_s;
        let mod_speed_dps = (mp1 - mp0).hypot(mt1 - mt0).to_degrees() / dt_s;
        let pull_tau = if vis_speed_dps < 2.5 && mod_speed_dps < 8.0 { 0.14 } else { 0.65 };
        let pull_decay = (-dt_s / pull_tau).exp();
        let max_off = 20.0f64.to_radians();
        let new_off = (
            ((prev_off.0 + (d_pan_rad - (mp1 - mp0))) * pull_decay).clamp(-max_off, max_off),
            ((prev_off.1 + (d_tilt_rad - (mt1 - mt0))) * pull_decay).clamp(-max_off, max_off),
        );
        // Linearly interpolate vis_offset across [t_start, t_end] so rolling-shutter lookups
        // within a few ms of t_exp remain smooth and monotonic.
        let step_start = t_start.div_euclid(STEP_NS) * STEP_NS;
        let step_end = t_end.div_euclid(STEP_NS) * STEP_NS;
        let span = (step_end - step_start).max(STEP_NS) as f64;
        let mut t = step_start;
        while t <= step_end {
            let f = ((t - step_start) as f64 / span).clamp(0.0, 1.0);
            self.vis_offset[slot(t)] = (
                prev_off.0 + (new_off.0 - prev_off.0) * f,
                prev_off.1 + (new_off.1 - prev_off.1) * f,
            );
            t += STEP_NS;
        }
        // Gently bleed vis_offset forward from t_end to t_hist_end_ns until the next frame arrives.
        let step_decay = (-1e-3f64 / 0.35).exp();
        let mut cur = new_off;
        let mut tf = step_end + STEP_NS;
        while tf <= newest {
            cur = (cur.0 * step_decay, cur.1 * step_decay);
            self.vis_offset[slot(tf)] = cur;
            tf += STEP_NS;
        }
        self.vis_t_end_ns = t_end;
        self.vis_active = true;
    }

    /// True while recent visual-odometry (`bg_flow`) fusion is anchoring `angle_at(t_ns)`.
    pub fn visual_gyro_fresh(&self, t_ns: i64) -> bool {
        self.vis_active && (t_ns - self.vis_t_end_ns).abs() <= 150_000_000
    }

    /// Feed a gyro rate sample (rad/s, already mapped to pan/tilt axes),
    /// stamped with the time it was *measured*. Samples usually arrive a few
    /// ms late; the fused history from that instant on is recomputed, so a
    /// late sample still corrects the angle at an exposure time it covers.
    pub fn record_gyro(&mut self, t_ns: i64, pan_rate: f64, tilt_rate: f64) {
        self.record_gyro_axes(t_ns, Some(pan_rate), Some(tilt_rate));
    }

    /// Feed per-axis optional gyro rates (`None` leaves that axis purely on the servo model
    /// until its sign is visually verified, preventing an uncalibrated 0 dps axis from fighting
    /// commanded motion).
    pub fn record_gyro_axes(
        &mut self,
        t_ns: i64,
        pan_rate: Option<f64>,
        tilt_rate: Option<f64>,
    ) {
        if pan_rate.is_none() && tilt_rate.is_none() {
            return;
        }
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
            // Never replay severely stale (>90 ms old) HTTP burst samples into history:
            // replaying 200+ ms bursts after offset decay causes single-frame `gest` teleports.
            if self.t_hist_end_ns - t_ns > 90_000_000 {
                return;
            }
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

    /// Most recent per-axis optional gyro sample at or before `t_ns`, if fresh (rad/s).
    pub fn gyro_rates_opt_at(&self, t_ns: i64) -> Option<(Option<f64>, Option<f64>)> {
        for k in (0..self.n_gyro).rev() {
            let (ts, p, t) = self.gyro[(self.head_gyro + k) % GYRO_RING];
            if ts <= t_ns {
                return (((t_ns - ts) as f64) * 1e-9 <= self.gyro_cfg.stale_s
                    && (p.is_some() || t.is_some()))
                .then_some((p, t));
            }
        }
        None
    }

    /// Most recent gyro sample at or before `t_ns`, if fresh (rad/s).
    pub fn gyro_rate_at(&self, t_ns: i64) -> Option<(f64, f64)> {
        self.gyro_rates_opt_at(t_ns).map(|(p, t)| (p.unwrap_or(0.0), t.unwrap_or(0.0)))
    }

    /// Recompute the fusion state at step `t` from the step before it.
    fn fuse_step(&mut self, t: i64) {
        let dt = STEP_NS as f64 * 1e-9;
        let i = slot(t);
        let ip = slot(t - STEP_NS);
        let prev = self.fusion[ip];
        let bleed_kp = 1.0 / self.gyro_cfg.pull_tau_s.clamp(0.05, 0.25);
        let Some((rp_opt, rt_opt)) = self.gyro_rates_opt_at(t) else {
            // Smoothly bleed fusion offset back to the servo model during momentary
            // Wi-Fi/HTTP IMU gaps instead of dropping `active=false` and teleporting `gest`.
            let mut f = prev;
            f.offset.0 -= f.offset.0 * bleed_kp * dt;
            f.offset.1 -= f.offset.1 * bleed_kp * dt;
            f.active = prev.active && f.offset.0.hypot(f.offset.1) > 1e-4;
            self.fusion[i] = f;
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
        let (mod_p, gyro_p, raw_p) = match rp_opt {
            Some(rp) => (model_rate.0, rp - f.bias.0, rp),
            None => (0.0, 0.0, 0.0),
        };
        let (mod_t, gyro_t, raw_t) = match rt_opt {
            Some(rt) => (model_rate.1, rt - f.bias.1, rt),
            None => (0.0, 0.0, 0.0),
        };
        let mod_speed = mod_p.hypot(mod_t);
        let gyro_speed = gyro_p.hypot(gyro_t);
        let raw_speed = raw_p.hypot(raw_t);
        let is_still = mod_speed < still
            && (raw_speed < 5.0f64.to_radians() || gyro_speed < 4.0 * still);
        // When physical shaft rotation has genuinely stopped (`gyro < 2.0 dps`) while commands
        // are only creeping to take up gear backlash (`model < 7.0 dps`) with a small static
        // backlash residual (`|offset| < 2.2 deg`), tighten `pull_tau_s` so static backlash
        // bleeds out cleanly in <0.4 s without hurting mid-run power-drop hold (`|offset| >= 2.2 deg`).
        let settling_still = gyro_speed < 2.0f64.to_radians()
            && mod_speed < 7.0f64.to_radians()
            && f.offset.0.hypot(f.offset.1) < 2.2f64.to_radians();
        let eff_tau = if is_still || settling_still {
            self.gyro_cfg.pull_tau_s.min(0.20)
        } else {
            self.gyro_cfg.pull_tau_s
        };
        let kp = 1.0 / eff_tau.max(0.05);
        let ki = 0.25 * kp * kp;
        let max_bias = 3.0f64.to_radians();
        let anti_windup_rad = 4.0f64.to_radians();
        let max_off = 25.0f64.to_radians();

        if let Some(rp) = rp_opt {
            if is_still {
                let k = dt / self.gyro_cfg.bias_tau_s;
                f.bias.0 = (f.bias.0 + (rp - f.bias.0) * k).clamp(-max_bias, max_bias);
            } else if !settling_still && f.offset.0.abs() < anti_windup_rad {
                f.bias.0 = (f.bias.0 + f.offset.0 * ki * dt).clamp(-max_bias, max_bias);
            }
            f.offset.0 = (f.offset.0 + (rp - f.bias.0 - model_rate.0) * dt - f.offset.0 * kp * dt)
                .clamp(-max_off, max_off);
        } else {
            f.offset.0 -= f.offset.0 * bleed_kp * dt;
        }

        if let Some(rt) = rt_opt {
            if is_still {
                let k = dt / self.gyro_cfg.bias_tau_s;
                f.bias.1 = (f.bias.1 + (rt - f.bias.1) * k).clamp(-max_bias, max_bias);
            } else if !settling_still && f.offset.1.abs() < anti_windup_rad {
                f.bias.1 = (f.bias.1 + f.offset.1 * ki * dt).clamp(-max_bias, max_bias);
            }
            f.offset.1 = (f.offset.1 + (rt - f.bias.1 - model_rate.1) * dt - f.offset.1 * kp * dt)
                .clamp(-max_off, max_off);
        } else {
            f.offset.1 -= f.offset.1 * bleed_kp * dt;
        }
        f.active = true;
        self.fusion[i] = f;
    }

    /// Firmware target for one axis at time `t_ns` given per-axis dead time.
    fn target_axis_at(&self, t_ns: i64, dead_time_s: f64, is_tilt: bool) -> f64 {
        let t_eff = t_ns - (dead_time_s * 1e9) as i64;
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
            None => {
                if is_tilt {
                    self.tilt
                } else {
                    self.pan
                }
            }
            Some(c) => {
                // Firmware extrapolates with velocity while the command ages
                // (capped like its watchdog would cap it).
                let age = ((t_eff - c.t_ns) as f64 * 1e-9).min(0.1);
                let lim = self.cfg.travel_limit;
                let (pos, vel) = if is_tilt { (c.tilt, c.tilt_vel) } else { (c.pan, c.pan_vel) };
                (pos + vel * age).clamp(-lim, lim)
            }
        }
    }

    /// Firmware target at time t given per-axis dead times.
    fn target_at(&self, t_ns: i64) -> (f64, f64) {
        (
            self.target_axis_at(t_ns, self.pan_dead_time_s, false),
            self.target_axis_at(t_ns, self.tilt_dead_time_s, true),
        )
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
            self.vis_offset = [(0.0, 0.0); HIST];
            self.vis_active = false;
            self.valid = 1;
        }
        let dt = STEP_NS as f64 * 1e-9;
        let a_pan = 1.0 - (-dt / self.pan_tau_s).exp();
        let a_tilt = 1.0 - (-dt / self.tilt_tau_s).exp();
        let vis_decay = (-dt / 0.35).exp();
        let max_step_pan = self.pan_max_rate * dt;
        let max_step_tilt = self.tilt_max_rate * dt;
        let mut t = self.t_hist_end_ns + STEP_NS;
        while t <= t_ns {
            let (tp, tt) = self.target_at(t);
            self.pan += (a_pan * (tp - self.pan)).clamp(-max_step_pan, max_step_pan);
            self.tilt += (a_tilt * (tt - self.tilt)).clamp(-max_step_tilt, max_step_tilt);
            let idx = slot(t);
            self.model[idx] = (self.pan, self.tilt);
            if self.vis_active {
                let prev_v = self.vis_offset[slot(t - STEP_NS)];
                self.vis_offset[idx] = (prev_v.0 * vis_decay, prev_v.1 * vis_decay);
            } else {
                self.vis_offset[idx] = (0.0, 0.0);
            }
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
        } else if self.vis_active && (self.t_hist_end_ns - self.vis_t_end_ns) <= 220_000_000 {
            let v = self.vis_offset[i];
            (m.0 + v.0, m.1 + v.1)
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

    #[test]
    fn visual_motion_cancels_model_lag_and_bleeds_static_backlash() {
        // Model thinks servo has 150 ms lag, while physical camera (via bg_flow) actually
        // responds in 40 ms with a 1 deg static backlash residual when stopped.
        let cfg = ServoModelConfig {
            dead_time_s: 0.075,
            tau_s: 0.075,
            max_rate: 400f64.to_radians(),
            travel_limit: 90f64.to_radians(),
        };
        let mut g = GimbalEstimator::new(cfg, GyroFusionConfig::default());
        g.advance_to(0);
        let mut true_p = 0.0f64;
        let mut prev_t = 0i64;
        let mut prev_true = 0.0f64;
        // Phase 1 (0..0.4s): fast ramp to 20 deg — visual motion must track true_p while
        // model_angle_at() stays pure command-space (lagging behind).
        for k in 1..=20i64 {
            let t = k * 20_000_000;
            let cmd = (k as f64 * 1.0).min(20.0).to_radians();
            g.record_command(t, cmd, 0.0, 0.0, 0.0);
            true_p = ((k - 2).max(0) as f64 * 1.0).min(19.0).to_radians(); // 40 ms lag + 1 deg static backlash
            g.record_visual_motion(prev_t, t, true_p - prev_true, 0.0);
            prev_t = t;
            prev_true = true_p;
        }
        let (fused_p, _) = g.angle_at(prev_t);
        let (model_p, _) = g.model_angle_at(prev_t);
        assert!(g.visual_gyro_fresh(prev_t));
        let fused_err = (fused_p - true_p).abs().to_degrees();
        let model_err = (model_p - true_p).abs().to_degrees();
        assert!(
            fused_err < 0.45 * model_err && model_err > 3.0,
            "visual-gyro must slash model lag error while leaving model_angle_at uncoupled: fused_err={fused_err:.2}d model_err={model_err:.2}d"
        );
        // Phase 2 (0.4..1.4s): settled still — static backlash residual must bleed out cleanly.
        for k in 21..=70i64 {
            let t = k * 20_000_000;
            g.record_command(t, 20.0f64.to_radians(), 0.0, 0.0, 0.0);
            g.record_visual_motion(prev_t, t, 0.0, 0.0);
            prev_t = t;
        }
        let (settled_fused, _) = g.angle_at(prev_t);
        let (settled_model, _) = g.model_angle_at(prev_t);
        assert!(
            (settled_fused - settled_model).abs().to_degrees() < 0.15,
            "static backlash offset must bleed cleanly at rest: fused={:.2}d model={:.2}d",
            settled_fused.to_degrees(),
            settled_model.to_degrees()
        );
    }
}
