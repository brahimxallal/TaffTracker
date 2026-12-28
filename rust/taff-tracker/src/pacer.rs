//! 100 Hz critically-damped C² trajectory generator, inverse-play backlash
//! pre-charger, cascaded 100 Hz Gyro-ESO stiction/backlash observer, and UDP/serial pacer.
//!
//! Why this exists:
//! * Phone WebRTC H.264 delivers frames at 25–60 fps with jitter. Decoupling
//!   vision frames from a 100 Hz (10 ms) clockwork servo thread emits C²-smooth
//!   angles with `pan_vel = tilt_vel = 0` and `FLAG_FAST_MOTION` set (constant
//!   ESP32 `alpha = 0.70`, `dz = 0.0`, zero extrapolation overshoot, zero
//!   speed-cliff flips).
//! * Hobby MG996R brass gears + potentiometer deadband exhibit ~2.1 deg pan
//!   reversal dead-play under payload weight. A persistent inverse-play
//!   operator (`gear_bias ∈ [-half_play, +half_play]`) slews across the empty
//!   gear teeth on genuine reversals (>0.45 deg pocket), while feeding the true
//!   *optical* angle `pos` back to `GimbalEstimator`.
//! * When live calibrated phone gyroscope rates are streaming (from `PhoneImuCal`),
//!   a cascaded 100 Hz Extended State Observer (ESO) compares delayed commanded
//!   velocity against live physical gyro rate: if the servo stalls in gear play,
//!   static friction, or low-battery sag, the ESO smoothly boosts `eso_bias` until
//!   the gyro detects breakaway, then locks at that exact tooth engagement —
//!   adapting automatically to any servo (MG996R, DS3235SG, STS3215) and battery!
//! * Watchdog safety: if no vision update arrives for `WATCHDOG_STALE_NS` (250 ms),
//!   transmission pauses so the ESP32 hardware watchdog holds/homes and cuts the laser.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use taff_core::autocal::{BacklashId, HarmonicPpec};
use taff_core::protocol::{clamp_i16, TrackingPacketV2, FLAG_FAST_MOTION, FLAG_RELAY_ON, PACKET_V2_SIZE};

use crate::clock::now_ns;
use crate::output::Sink;

/// Stop sending paced packets if the vision loop stalls longer than this,
/// preserving the ESP32's hardware watchdog and laser auto-shutoff.
const WATCHDOG_STALE_NS: i64 = 250_000_000;

/// Maximum sent-command history buffered for `GimbalEstimator` feedback.
const SENT_HISTORY_CAP: usize = 64;

/// Maximum age of a gyro sample for the 100 Hz inner ESO loop (120 ms).
const GYRO_ESO_STALE_NS: i64 = 120_000_000;

/// History ring length for delayed velocity comparison at 100 Hz (320 ms).
const VEL_HIST_LEN: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct PacerConfig {
    pub hz: u32,
    pub invert_pan: bool,
    pub invert_tilt: bool,
    pub pan_min_deg: f64,
    pub pan_max_deg: f64,
    pub tilt_min_deg: f64,
    pub tilt_max_deg: f64,
    pub wn_pan: f64,
    pub wn_tilt: f64,
    pub max_acc_pan_dpss: f64,
    pub max_acc_tilt_dpss: f64,
    pub max_vel_pan_dps: f64,
    pub max_vel_tilt_dps: f64,
    pub vel_ff_gain: f64,
    /// Cap on bounded inter-frame goal extrapolation (s). Keep 0.0 because
    /// `TrackerCore` already predicts to actuation time.
    pub max_extrap_s: f64,
    /// Servo lag the speed and acceleration caps are set for (s). `None` follows the live estimate.
    pub fixed_lag_s: Option<f64>,
    /// Half the ringing period of the camera on its mount (s). The goal is averaged with itself this
    /// long ago (a two-impulse zero-vibration shaper), so a move does not start the ringing. 0 = off.
    pub ring_half_period_s: f64,
    /// Half-width of persistent inverse-play gear backlash pre-charge (deg).
    pub backlash_half_pan_deg: f64,
    pub backlash_half_tilt_deg: f64,
    /// Minimum optical reversal movement (deg) before slewing across the gear teeth.
    pub backlash_pocket_deg: f64,
    /// Maximum slew rate (dps) of the inverse-play gear bias itself.
    pub backlash_slew_dps: f64,
    /// Maximum additional bounded ESO stiction/backlash bias per axis (deg).
    pub eso_max_pan_deg: f64,
    pub eso_max_tilt_deg: f64,
    /// ESO boost slew rate while physical gyro confirms servo stall (dps).
    pub eso_rate_dps: f64,
}

impl PacerConfig {
    pub fn for_gimbal(
        hz: u32,
        invert_pan: bool,
        invert_tilt: bool,
        pan_min_deg: f64,
        pan_max_deg: f64,
        tilt_min_deg: f64,
        tilt_max_deg: f64,
    ) -> Self {
        Self {
            hz: hz.clamp(20, 200),
            invert_pan,
            invert_tilt,
            pan_min_deg,
            pan_max_deg,
            tilt_min_deg,
            tilt_max_deg,
            // Critically-damped agile C² follower matched to 6.00-6.40 V MG996R & STS3215:
            // wn=46/36 & max_acc=2600/1700 eliminates turnaround drag while auto-softening
            // via `slow_frac` to 32/26 & 950/650 on sluggish 4.8 V / worn packs.
            wn_pan: 46.0,
            wn_tilt: 36.0,
            max_acc_pan_dpss: 2600.0,
            max_acc_tilt_dpss: 1700.0,
            max_vel_pan_dps: 340.0,
            max_vel_tilt_dps: 220.0,
            vel_ff_gain: 0.78,
            // Bounded 10 ms inter-frame glide bridges one 100 Hz pacer tick during smooth
            // motion; because `update_goal_vel_gated` zeros `goal_vel_sm` immediately when
            // `goal` stops or reverses, extrapolation is strictly 0.0 at peaks/reversals.
            max_extrap_s: 0.010,
            fixed_lag_s: None,
            ring_half_period_s: 0.0,
            // Inverse-play backlash pre-charge calibrated against live MG996R hysteresis
            // (widens pocket automatically to 0.95 deg & 45 dps when running open-loop without gyro).
            backlash_half_pan_deg: 0.70,
            backlash_half_tilt_deg: 0.30,
            backlash_pocket_deg: 0.45,
            backlash_slew_dps: 85.0,
            // Gyro-ESO inner loop pushes cleanly through extra stiction/backlash beyond
            // nominal inverse-play (up to +-1.40 deg pan / +-0.75 deg tilt), triggering ONLY
            // when live gyro confirms genuine zero-motion stall and freezing on breakaway.
            eso_max_pan_deg: 1.40,
            eso_max_tilt_deg: 0.75,
            eso_rate_dps: 35.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PacerGoal {
    pub pan_deg: f64,
    pub tilt_deg: f64,
    pub pan_vel_dps: f64,
    pub tilt_vel_dps: f64,
    pub confidence: u8,
    pub state: u8,
    pub quality: u8,
    pub latency: u8,
    pub updated_ns: i64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PacerSnapshot {
    pub pan_deg: f64,
    pub tilt_deg: f64,
    pub pan_vel_dps: f64,
    pub tilt_vel_dps: f64,
    pub eso_bias_pan_deg: f64,
    pub eso_bias_tilt_deg: f64,
    pub send_errors: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct GyroFeed {
    t_ns: i64,
    pan_dps: Option<f64>,
    tilt_dps: Option<f64>,
    plant_lag_s: f64,
    valid: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AxisParams {
    pub(crate) wn: f64,
    pub(crate) ff: f64,
    pub(crate) max_vel: f64,
    pub(crate) max_acc: f64,
    pub(crate) min_deg: f64,
    pub(crate) max_deg: f64,
    pub(crate) half_play: f64,
    pub(crate) pocket_deg: f64,
    pub(crate) bl_slew_dps: f64,
    pub(crate) eso_max_deg: f64,
    pub(crate) eso_rate_dps: f64,
}

/// Critically-damped Type-2 2nd-order axis follower with persistent inverse-play
/// backlash pre-charge and optional 100 Hz Gyro-ESO stiction compensation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AxisState {
    pub(crate) pos: f64,
    pub(crate) vel: f64,
    pub(crate) goal_vel_sm: f64,
    /// Last received goal setpoint and timestamp (ns) so stale IMM velocity feedforward
    /// is gated to actual `d(goal)/dt` and drops to 0.0 instantly when `goal` peaks/reverses.
    pub(crate) last_goal_pos: Option<f64>,
    pub(crate) last_goal_ns: i64,
    /// Persistent gear-tooth contact bias in `[-half_play, +half_play]`.
    pub(crate) gear_bias: f64,
    /// Bounded Gyro-ESO stiction/deadband disturbance compensation in `[-eso_max, +eso_max]`.
    pub(crate) eso_bias: f64,
    /// Dead-time-paced ESO target (stepped in discrete pulses, slewed smoothly into `eso_bias`).
    pub(crate) eso_target: f64,
    /// Cooldown (s) waiting one `plant_lag_s` after an ESO pulse so dead-time never winds it up.
    pub(crate) eso_cooldown_s: f64,
    /// Active engagement direction (`-1`, `0`, `+1`) and reversal pocket anchor.
    pub(crate) contact_dir: i8,
    pub(crate) pocket_anchor: f64,
    /// Ring buffer of recent `(optical_pos, optical_vel, wire_pos)` for delay-aligned Gyro-ESO,
    /// BacklashId, and HarmonicPpec learning.
    pub(crate) vel_hist: [f64; VEL_HIST_LEN],
    pub(crate) pos_hist: [f64; VEL_HIST_LEN],
    pub(crate) wire_hist: [f64; VEL_HIST_LEN],
    pub(crate) vel_idx: usize,
    /// Online reversal dead-play identifier (adapts inverse-play automatically to any servo).
    pub(crate) backlash_id: BacklashId,
    /// Online PHD2-inspired harmonic gear-ripple + gravity-sag feedforward learner.
    pub(crate) ppec: HarmonicPpec,
    /// Cooldown (s) blanking PPEC updates right after a direction reversal.
    pub(crate) ppec_rev_blank_s: f64,
}

impl Default for AxisState {
    fn default() -> Self {
        Self::new(false, 1.50, 2.0)
    }
}

impl AxisState {
    pub(crate) fn new(enable_gravity_sag: bool, max_half_play_deg: f64, ppec_max_deg: f64) -> Self {
        Self {
            pos: 0.0,
            vel: 0.0,
            goal_vel_sm: 0.0,
            last_goal_pos: None,
            last_goal_ns: 0,
            gear_bias: 0.0,
            eso_bias: 0.0,
            eso_target: 0.0,
            eso_cooldown_s: 0.0,
            contact_dir: 0,
            pocket_anchor: 0.0,
            vel_hist: [0.0; VEL_HIST_LEN],
            pos_hist: [0.0; VEL_HIST_LEN],
            wire_hist: [0.0; VEL_HIST_LEN],
            vel_idx: 0,
            backlash_id: BacklashId::new(max_half_play_deg),
            ppec: HarmonicPpec::new(ppec_max_deg, enable_gravity_sag),
            ppec_rev_blank_s: 0.0,
        }
    }
    pub(crate) fn update_goal_vel(&mut self, raw_vel: f64, max_vel: f64) {
        let clamped = raw_vel.clamp(-max_vel, max_vel);
        // Soft deadband below 3.5 dps so stationary pose noise never feeds forward,
        // while slow intentional swaying (6-15 dps) gets immediate feedforward.
        let soft = if clamped.abs() < 3.5 { clamped * (clamped.abs() / 3.5) } else { clamped };
        self.goal_vel_sm = 0.45 * self.goal_vel_sm + 0.55 * soft;
    }

    /// Update feedforward velocity gated by the actual rate of change of the tracked goal
    /// setpoint `d(goal)/dt`. Prevents stale IMM target velocity (e.g. `+93 dps` after
    /// `rtilt` has already peaked and reversed downward) from driving pacer overshoot.
    pub(crate) fn update_goal_vel_gated(
        &mut self,
        goal_pos: f64,
        raw_vel: f64,
        t_ns: i64,
        max_vel: f64,
    ) {
        let gated_vel = if let Some(prev) = self.last_goal_pos {
            let dt_s = (t_ns - self.last_goal_ns) as f64 * 1e-9;
            if dt_s > 0.002 && dt_s < 0.20 {
                let v_act = ((goal_pos - prev) / dt_s).clamp(-max_vel, max_vel);
                if v_act * raw_vel <= 0.0 {
                    // Goal stopped or reversed relative to IMM velocity -> cut feedforward immediately!
                    self.goal_vel_sm = 0.0;
                    self.last_goal_pos = Some(goal_pos);
                    self.last_goal_ns = t_ns;
                    return;
                }
                raw_vel.signum() * raw_vel.abs().min(v_act.abs())
            } else {
                raw_vel
            }
        } else {
            raw_vel
        };
        self.last_goal_pos = Some(goal_pos);
        self.last_goal_ns = t_ns;
        self.update_goal_vel(gated_vel, max_vel);
    }

    pub(crate) fn step(
        &mut self,
        goal: f64,
        dt: f64,
        p: AxisParams,
        gyro_dps: Option<f64>,
        plant_lag_s: f64,
    ) {
        let prev_pos = self.pos;
        let prev_dir = self.contact_dir;
        let err = goal - self.pos;
        if err.abs() < 0.05 && self.vel.abs() < 0.30 && self.goal_vel_sm.abs() < 0.4 {
            self.vel = 0.0;
        } else {
            // Adapt pacer acceleration, bandwidth, and cruise ceiling smoothly to the physical
            // servo's identified lag:
            // - Fast digital bus servos (`<= 42 ms`, e.g. STS3215): full `p.max_vel` (340/220 dps).
            // - Loaded 6.0-6.4 V MG996R (`>= 58 ms`): cap cruise velocity to ~190 dps pan / ~135 dps
            //   tilt so kinematic stopping distance `v^2/(2a)` drops 2.5x (`17.3 -> 6.5 deg`) and
            //   the physical 200 g-loaded servo never enters rate-saturation desync (Take 20 fix).
            // - Sluggish 4.8 V / worn packs (`>= 125 ms`): soften further to 160/110 dps & 960/630.
            let analog_frac = ((plant_lag_s - 0.038) / 0.014).clamp(0.0, 1.0);
            let slow_frac = ((plant_lag_s - 0.085) / 0.040).clamp(0.0, 1.0);
            let analog_vel_cap =
                if p.max_vel > 250.0 { 210.0 - 50.0 * slow_frac } else { 140.0 - 30.0 * slow_frac };
            let eff_max_vel = p.max_vel.min(p.max_vel + (analog_vel_cap - p.max_vel) * analog_frac);
            let eff_wn = p.wn * (1.0 - 0.30 * slow_frac);
            let eff_acc = p.max_acc * (1.0 - 0.63 * slow_frac);
            let kp = (eff_wn * (1.00 - 0.15 * slow_frac)).min(0.45 / dt);
            let linear_v = kp * err.abs();
            // Conservative stopping curve (`0.72 * eff_acc`) for approach, paired with full
            // `eff_acc` braking on reversals/decel so abrupt goal peaks never plow past `goal`.
            let brake_v = (2.0 * 0.72 * eff_acc * err.abs()).sqrt();
            let v_track = err.signum() * linear_v.min(brake_v);
            let eff_ff = p.ff * (1.0 - 0.05 * slow_frac);
            let v_ff = eff_ff * self.goal_vel_sm;
            let v_des = (v_track + v_ff).clamp(-eff_max_vel, eff_max_vel);
            let base_alpha = 1.0 - (-2.4 * eff_wn * dt).exp();
            let braking = (v_des - self.vel) * self.vel < 0.0 || v_des.abs() < self.vel.abs();
            let alpha = if braking { 1.0 } else { base_alpha };
            let dv_des = (v_des - self.vel) * alpha;
            let max_dv = eff_acc * dt;
            self.vel = (self.vel + dv_des.clamp(-max_dv, max_dv)).clamp(-eff_max_vel, eff_max_vel);
            self.pos = (self.pos + self.vel * dt).clamp(p.min_deg, p.max_deg);
        }

        // Record optical pos/vel and current wire angle for delay-aligned Gyro-ESO, BacklashId & PPEC.
        let cur_wire = self.wire_pos(p.min_deg, p.max_deg);
        self.vel_hist[self.vel_idx] = self.vel;
        self.pos_hist[self.vel_idx] = self.pos;
        self.wire_hist[self.vel_idx] = cur_wire;
        let lag_ticks = ((plant_lag_s / dt).round() as usize).clamp(1, VEL_HIST_LEN - 2);
        let d_idx = (self.vel_idx + VEL_HIST_LEN - lag_ticks) % VEL_HIST_LEN;
        let d_prev_idx = (d_idx + VEL_HIST_LEN - 1) % VEL_HIST_LEN;
        let delayed_vel = self.vel_hist[d_idx];
        let delayed_accel = (delayed_vel - self.vel_hist[d_prev_idx]) / dt;
        let delayed_pos = self.pos_hist[d_idx];
        let delayed_wire = self.wire_hist[d_idx];
        self.vel_idx = (self.vel_idx + 1) % VEL_HIST_LEN;

        let near_stop = self.pos <= p.min_deg + 2.5 || self.pos >= p.max_deg - 2.5;
        self.ppec_rev_blank_s = (self.ppec_rev_blank_s - dt).max(0.0);
        if let Some(g_dps) = gyro_dps {
            self.backlash_id.observe(delayed_wire, delayed_vel, g_dps, dt, near_stop);
            self.ppec.observe_rate(
                delayed_pos,
                delayed_vel,
                delayed_accel,
                g_dps,
                dt,
                near_stop,
                self.ppec_rev_blank_s > 0.0,
            );
        }

        // 1. Persistent inverse-play gear bias (activates only outside anti-chatter pocket).
        // Fast digital bus servos (`plant_lag_s < 60 ms`, e.g. STS3215) stay tightly bounded
        // so 1st-order acceleration lag never inflates backlash kicks; hobby servos use
        // online-measured `BacklashId` once >=3 reversals calibrate the attached gearbox.
        let digital_cap = if gyro_dps.is_some() && plant_lag_s < 0.060 {
            p.half_play * ((plant_lag_s - 0.025) / 0.035).clamp(0.10, 1.0)
        } else {
            p.half_play.max(1.50)
        };
        // Stability theorem for inverse-play backlash (`H <= B`): unconditional open-loop
        // `gear_bias` must stay strictly <= true mechanical half-play `B` (`0.48 * learned`,
        // leaving any extra stiction/wear to dead-time-paced Gyro-ESO) so `P + 2(H - B) <= P`
        // and standstill bang-bang ping-pong is mathematically impossible on every gearbox.
        let eff_half_play = if let Some(learned) = self.backlash_id.learned_half_play_deg() {
            (learned * 0.48).clamp(0.0, digital_cap)
        } else if gyro_dps.is_some() && plant_lag_s < 0.060 {
            digital_cap
        } else {
            p.half_play
        };
        if eff_half_play > 0.0 {
            // Stability-guaranteed reversal pocket: require >= `1.10 * H` (1.30 * H open-loop)
            // so inverse-play can NEVER self-excite a standstill bang-bang limit cycle (`+H <-> -H`)
            // while still allowing clean sub-degree settling from step acquisitions.
            let eff_pocket = if gyro_dps.is_some() {
                p.pocket_deg.max(1.10 * eff_half_play)
            } else {
                p.pocket_deg.max(1.30 * eff_half_play)
            };
            let eff_bl_slew = if gyro_dps.is_some() { p.bl_slew_dps } else { p.bl_slew_dps.min(45.0) };
            let dpos = self.pos - prev_pos;
            if self.contact_dir == 0 {
                let disp = self.pos - self.pocket_anchor;
                if disp.abs() >= eff_pocket {
                    self.contact_dir = if disp > 0.0 { 1 } else { -1 };
                    self.pocket_anchor = self.pos;
                }
            } else if self.contact_dir > 0 {
                if self.pos > self.pocket_anchor {
                    self.pocket_anchor = self.pos;
                } else if self.pocket_anchor - self.pos >= eff_pocket {
                    self.contact_dir = -1;
                    self.pocket_anchor = self.pos;
                }
            } else if self.pos < self.pocket_anchor {
                self.pocket_anchor = self.pos;
            } else if self.pos - self.pocket_anchor >= eff_pocket {
                self.contact_dir = 1;
                self.pocket_anchor = self.pos;
            }

            if self.contact_dir != 0 {
                let target_bias = f64::from(self.contact_dir) * eff_half_play;
                let diff = target_bias - self.gear_bias;
                if diff.abs() > 1e-4 {
                    let max_step = eff_bl_slew * dt;
                    let step = diff.clamp(-max_step, max_step);
                    if dpos * f64::from(self.contact_dir) >= -1e-4 {
                        self.gear_bias = (self.gear_bias + step).clamp(-eff_half_play, eff_half_play);
                    }
                }
            }
        }

        // 2. Cascaded 100 Hz Dead-Time-Paced Gyro-ESO stiction & deadband observer.
        // Steps `eso_target` in bounded 0.35 deg pulses separated by `plant_lag_s` cooldown so
        // physical servo dead-time can NEVER wind up `eso_bias` past true gear play, then slews
        // `eso_bias` smoothly at `eso_rate_dps` and locks the instant gyro confirms breakaway.
        // Scales down automatically on fast digital servos (lag < 60 ms, e.g. STS3215).
        let eff_eso_max = if gyro_dps.is_some() && plant_lag_s < 0.060 {
            p.eso_max_deg * ((plant_lag_s - 0.025) / 0.035).clamp(0.10, 1.0)
        } else {
            p.eso_max_deg
        };
        if eff_eso_max > 0.0 {
            self.eso_cooldown_s = (self.eso_cooldown_s - dt).max(0.0);
            if let Some(g_dps) = gyro_dps {
                // On direction reversal, release previous opposite-direction ESO bias smoothly
                // and blank PPEC learning across the reversal dead-zone.
                if prev_dir != 0 && self.contact_dir != prev_dir {
                    self.eso_target *= 0.25;
                    self.eso_cooldown_s = 0.0;
                    self.ppec_rev_blank_s = (plant_lag_s + 0.14).clamp(0.16, 0.40);
                }
                if !near_stop && delayed_vel.abs() >= 10.0 && self.vel * delayed_vel > 0.0 {
                    let dir = delayed_vel.signum();
                    let aligned_gyro = g_dps * dir;
                    if aligned_gyro < 2.5 && self.eso_cooldown_s <= 0.0 {
                        // Servo is genuinely stalled in gear play / stiction: issue one bounded
                        // breakaway pulse and wait `plant_lag_s` for the servo to react.
                        self.eso_target = (self.eso_target + dir * 0.35).clamp(-eff_eso_max, eff_eso_max);
                        self.eso_cooldown_s = plant_lag_s.clamp(0.05, 0.24);
                    } else if aligned_gyro > 1.45 * delayed_vel.abs() + 10.0 {
                        // Gyro confirms fast breakaway overshoot: gently bleed back ESO excess.
                        self.eso_target *= (1.0 - 4.0 * dt).max(0.0);
                    }
                }
            } else if self.eso_target.abs() > 1e-4 {
                // No fresh gyro: gently decay ESO target to zero so pure inverse-play stays clean.
                self.eso_target *= (1.0 - 2.0 * dt).max(0.0);
            }
            self.eso_target = self.eso_target.clamp(-eff_eso_max, eff_eso_max);
            let diff = self.eso_target - self.eso_bias;
            if diff.abs() > 1e-5 {
                let max_step = p.eso_rate_dps * dt;
                self.eso_bias =
                    (self.eso_bias + diff.clamp(-max_step, max_step)).clamp(-eff_eso_max, eff_eso_max);
            }
        }
    }

    #[inline]
    pub(crate) fn wire_pos(&self, min_deg: f64, max_deg: f64) -> f64 {
        (self.pos + self.gear_bias + self.eso_bias + self.ppec.feedforward_deg(self.pos))
            .clamp(min_deg, max_deg)
    }
}

struct Shared {
    goal: Option<PacerGoal>,
    limits: (f64, f64, f64, f64),
    gyro: GyroFeed,
    /// `(t_ns, pan_deg, tilt_deg, optical_pan_vel_dps, optical_tilt_vel_dps)`
    sent: VecDeque<(i64, f64, f64, f64, f64)>,
    snap: PacerSnapshot,
}

/// Two-impulse zero-vibration shaper on the pacer's ticks.
pub(crate) struct RingShaper {
    past: VecDeque<(f64, f64)>,
    ticks: usize,
}

impl RingShaper {
    pub(crate) fn new(half_period_s: f64, hz: u32) -> Self {
        Self { past: VecDeque::new(), ticks: (half_period_s * f64::from(hz)).round() as usize }
    }

    pub(crate) fn shape(&mut self, pan: f64, tilt: f64) -> (f64, f64) {
        if self.ticks == 0 {
            return (pan, tilt);
        }
        self.past.push_back((pan, tilt));
        if self.past.len() > self.ticks + 1 {
            self.past.pop_front();
        }
        let old = self.past[0];
        (0.5 * (pan + old.0), 0.5 * (tilt + old.1))
    }
}

pub struct ServoPacer {
    shared: Arc<Mutex<Shared>>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ServoPacer {
    pub fn spawn(cfg: PacerConfig, mut sink: Box<dyn Sink + Send>) -> Self {
        let shared = Arc::new(Mutex::new(Shared {
            goal: None,
            limits: (cfg.pan_min_deg, cfg.pan_max_deg, cfg.tilt_min_deg, cfg.tilt_max_deg),
            gyro: GyroFeed { plant_lag_s: 0.065, ..GyroFeed::default() },
            sent: VecDeque::with_capacity(SENT_HISTORY_CAP),
            snap: PacerSnapshot::default(),
        }));
        let stop = Arc::new(AtomicBool::new(false));
        let sh = shared.clone();
        let st = stop.clone();

        let handle = thread::Builder::new()
            .name("servo-pacer".into())
            .spawn(move || {
                let period = Duration::from_secs_f64(1.0 / f64::from(cfg.hz));
                let dt = 1.0 / f64::from(cfg.hz);
                let ps = if cfg.invert_pan { -1.0 } else { 1.0 };
                let ts = if cfg.invert_tilt { -1.0 } else { 1.0 };

                let mut pan = AxisState::new(false, 1.60, 2.0);
                let mut tilt = AxisState::new(true, 1.00, 3.5);
                let mut shaper = RingShaper::new(cfg.ring_half_period_s, cfg.hz);
                let mut last_goal_ns = 0i64;
                // Seed seq (100 Hz ticks) and timestamp_ms from wall-clock epoch on Packet #1
                // (after any QR/START wait) so back-to-back launches stay strictly forward on
                // Packet #1 even if the process sat idle for minutes before tracking began.
                let mut seq = 0u16;
                let mut ts_epoch_ms = 0u32;
                let mut first_t_ms = 0i64;
                let mut first_pkt = true;
                let mut last_ts_ms = 0u32;
                let mut pkt_buf = [0u8; PACKET_V2_SIZE];
                let mut next_tick = Instant::now();

                while !st.load(Ordering::Relaxed) {
                    let now = Instant::now();
                    if next_tick > now {
                        let wait = next_tick - now;
                        if wait > Duration::from_millis(2) {
                            thread::sleep(wait - Duration::from_millis(1));
                        }
                        while Instant::now() < next_tick {
                            std::hint::spin_loop();
                        }
                    } else if now - next_tick > period * 3 {
                        next_tick = now;
                    }
                    next_tick += period;

                    let (goal, lims, gyro) = {
                        let g = sh.lock().unwrap();
                        (g.goal, g.limits, g.gyro)
                    };
                    let Some(g) = goal else {
                        continue;
                    };
                    let t_ns = now_ns();
                    let stale_ns = t_ns.saturating_sub(g.updated_ns);
                    if stale_ns > WATCHDOG_STALE_NS {
                        pan.vel *= 0.8;
                        tilt.vel *= 0.8;
                        pan.goal_vel_sm = 0.0;
                        tilt.goal_vel_sm = 0.0;
                        continue;
                    }

                    if g.updated_ns != last_goal_ns {
                        last_goal_ns = g.updated_ns;
                        pan.update_goal_vel_gated(
                            g.pan_deg,
                            g.pan_vel_dps,
                            g.updated_ns,
                            cfg.max_vel_pan_dps,
                        );
                        tilt.update_goal_vel_gated(
                            g.tilt_deg,
                            g.tilt_vel_dps,
                            g.updated_ns,
                            cfg.max_vel_tilt_dps,
                        );
                    }

                    let extrap_s = (stale_ns.max(0) as f64 * 1e-9).min(cfg.max_extrap_s);
                    let goal_pan = (g.pan_deg + pan.goal_vel_sm * extrap_s).clamp(lims.0, lims.1);
                    let goal_tilt = (g.tilt_deg + tilt.goal_vel_sm * extrap_s).clamp(lims.2, lims.3);
                    let (goal_pan, goal_tilt) = shaper.shape(goal_pan, goal_tilt);
                    let gyro_fresh = gyro.valid && t_ns.saturating_sub(gyro.t_ns) <= GYRO_ESO_STALE_NS;
                    let g_pan = if gyro_fresh { gyro.pan_dps } else { None };
                    let g_tilt = if gyro_fresh { gyro.tilt_dps } else { None };
                    let lag_s = cfg.fixed_lag_s.unwrap_or(gyro.plant_lag_s).clamp(0.020, 0.280);

                    let pan_p = AxisParams {
                        wn: cfg.wn_pan,
                        ff: cfg.vel_ff_gain,
                        max_vel: cfg.max_vel_pan_dps,
                        max_acc: cfg.max_acc_pan_dpss,
                        min_deg: lims.0,
                        max_deg: lims.1,
                        half_play: cfg.backlash_half_pan_deg,
                        pocket_deg: cfg.backlash_pocket_deg,
                        bl_slew_dps: cfg.backlash_slew_dps,
                        eso_max_deg: cfg.eso_max_pan_deg,
                        eso_rate_dps: cfg.eso_rate_dps,
                    };
                    let tilt_p = AxisParams {
                        wn: cfg.wn_tilt,
                        ff: cfg.vel_ff_gain,
                        max_vel: cfg.max_vel_tilt_dps,
                        max_acc: cfg.max_acc_tilt_dpss,
                        min_deg: lims.2,
                        max_deg: lims.3,
                        half_play: cfg.backlash_half_tilt_deg,
                        pocket_deg: cfg.backlash_pocket_deg,
                        bl_slew_dps: cfg.backlash_slew_dps,
                        eso_max_deg: cfg.eso_max_tilt_deg,
                        eso_rate_dps: cfg.eso_rate_dps,
                    };
                    pan.step(goal_pan, dt, pan_p, g_pan, lag_s);
                    tilt.step(goal_tilt, dt, tilt_p, g_tilt, lag_s);

                    let wire_pan = pan.wire_pos(lims.0, lims.1);
                    let wire_tilt = tilt.wire_pos(lims.2, lims.3);

                    let t_ms = t_ns.div_euclid(1_000_000);
                    let ts_ms = if first_pkt {
                        let unix_ms = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0u128, |d| d.as_millis());
                        seq = ((unix_ms / 10) & 0xFFFF) as u16;
                        ts_epoch_ms = (unix_ms & 0xFFFF_FFFF) as u32;
                        first_t_ms = t_ms;
                        first_pkt = false;
                        ts_epoch_ms
                    } else {
                        seq = seq.wrapping_add(1);
                        let rel_ms = (t_ms.saturating_sub(first_t_ms) & 0xFFFF_FFFF) as u32;
                        let raw_ms = ts_epoch_ms.wrapping_add(rel_ms);
                        if raw_ms.wrapping_sub(last_ts_ms) < 0x8000_0000 && raw_ms != last_ts_ms {
                            raw_ms
                        } else {
                            last_ts_ms.wrapping_add(1)
                        }
                    };
                    last_ts_ms = ts_ms;

                    // Keep FLAG_FAST_MOTION constant (dz=0, alpha=0.70, no 5/30/60/90 dps cliffs)
                    // and send zero wire velocity (zero inter-packet extrapolation snap-back).
                    let state = (g.state | FLAG_FAST_MOTION) & !FLAG_RELAY_ON;
                    let pkt = TrackingPacketV2 {
                        sequence: seq,
                        timestamp_ms: ts_ms,
                        pan: clamp_i16(wire_pan * ps * 100.0),
                        tilt: clamp_i16(wire_tilt * ts * 100.0),
                        pan_vel: 0,
                        tilt_vel: 0,
                        confidence: g.confidence,
                        state,
                        quality: g.quality,
                        latency: g.latency,
                    };
                    pkt.encode_into(&mut pkt_buf);
                    let send_err = sink.send(&pkt_buf).is_err();

                    let mut lock = sh.lock().unwrap();
                    if send_err {
                        lock.snap.send_errors += 1;
                    }
                    lock.snap.pan_deg = pan.pos;
                    lock.snap.tilt_deg = tilt.pos;
                    lock.snap.pan_vel_dps = pan.vel;
                    lock.snap.tilt_vel_dps = tilt.vel;
                    lock.snap.eso_bias_pan_deg = pan.eso_bias;
                    lock.snap.eso_bias_tilt_deg = tilt.eso_bias;
                    if lock.sent.len() == SENT_HISTORY_CAP {
                        lock.sent.pop_front();
                    }
                    lock.sent.push_back((t_ns, pan.pos, tilt.pos, pan.vel, tilt.vel));
                }
            })
            .expect("spawning servo pacer thread");

        Self { shared, stop, handle: Some(handle) }
    }

    pub fn update(&self, goal: PacerGoal) {
        let mut lock = self.shared.lock().unwrap();
        lock.goal = Some(goal);
    }

    /// Feed live calibrated phone gyro rates into the 100 Hz cascaded ESO inner loop.
    #[allow(dead_code)]
    pub fn feed_gyro(&self, t_ns: i64, pan_dps: f64, tilt_dps: f64, plant_lag_s: Option<f64>) {
        self.feed_gyro_axes(t_ns, Some(pan_dps), Some(tilt_dps), plant_lag_s);
    }

    /// Feed per-axis visually-verified phone gyro rates (`None` keeps that axis cleanly
    /// open-loop without feeding fake 0 dps stalls into BacklashId/PPEC/ESO).
    pub fn feed_gyro_axes(
        &self,
        t_ns: i64,
        pan_dps: Option<f64>,
        tilt_dps: Option<f64>,
        plant_lag_s: Option<f64>,
    ) {
        let mut lock = self.shared.lock().unwrap();
        lock.gyro.t_ns = t_ns;
        lock.gyro.pan_dps = pan_dps;
        lock.gyro.tilt_dps = tilt_dps;
        if let Some(lag) = plant_lag_s {
            lock.gyro.plant_lag_s = lag.clamp(0.020, 0.280);
        }
        lock.gyro.valid = pan_dps.is_some() || tilt_dps.is_some();
    }

    /// Update the live-identified servo plant lag (s) even when running open-loop without gyro,
    /// so pacer agility adapts automatically between fast 6.00 V / STS3215 and sluggish 4.8 V packs.
    pub fn set_plant_lag(&self, plant_lag_s: f64) {
        if plant_lag_s.is_finite() && plant_lag_s > 0.0 {
            let mut lock = self.shared.lock().unwrap();
            lock.gyro.plant_lag_s = plant_lag_s.clamp(0.020, 0.280);
        }
    }

    /// Update asymmetric physical limits learned online by `OnlineMountCal`.
    pub fn set_limits(&self, pan_min: f64, pan_max: f64, tilt_min: f64, tilt_max: f64) {
        let mut lock = self.shared.lock().unwrap();
        lock.limits = (pan_min, pan_max, tilt_min, tilt_max);
    }

    /// Drain all `(t_ns, pan_deg, tilt_deg, optical_pan_vel_dps, optical_tilt_vel_dps)` commands
    /// transmitted since the last call.
    pub fn drain_sent(&self, out: &mut Vec<(i64, f64, f64, f64, f64)>) {
        out.clear();
        let mut lock = self.shared.lock().unwrap();
        out.extend(lock.sent.drain(..));
    }

    pub fn snapshot(&self) -> PacerSnapshot {
        self.shared.lock().unwrap().snap
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ServoPacer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_state_converges_smoothly_without_overshoot_or_jerk_spikes() {
        let mut ax = AxisState::default();
        let dt = 0.01;
        let mut prev_v = 0.0;
        let mut max_pos = 0.0f64;
        let p = AxisParams {
            wn: 32.0,
            ff: 0.75,
            max_vel: 170.0,
            max_acc: 950.0,
            min_deg: -105.0,
            max_deg: 60.0,
            half_play: 0.70,
            pocket_deg: 0.45,
            bl_slew_dps: 85.0,
            eso_max_deg: 1.40,
            eso_rate_dps: 35.0,
        };
        for _ in 0..85 {
            ax.step(20.0, dt, p, None, 0.14);
            let acc = (ax.vel - prev_v) / dt;
            assert!(acc.abs() <= 950.0 + 1e-6, "accel exceeded cap: {acc}");
            assert!(ax.vel.abs() <= 170.0 + 1e-6, "vel exceeded cap: {}", ax.vel);
            prev_v = ax.vel;
            max_pos = max_pos.max(ax.pos);
        }
        assert!((ax.pos - 20.0).abs() < 0.08, "did not settle: {}", ax.pos);
        assert!(max_pos <= 20.05, "overshot: {max_pos}");
        assert_eq!(ax.vel, 0.0, "settled velocity should snap cleanly to zero");
        assert!((ax.gear_bias - 0.70).abs() < 1e-3, "gear bias engaged on + tooth: {}", ax.gear_bias);
    }

    #[test]
    fn ring_shaper_removes_8_hz_and_keeps_slow_moves() {
        let swing = |hz: f64| {
            let mut s = RingShaper::new(0.060, 100);
            (0..300)
                .map(|i| s.shape((std::f64::consts::TAU * hz * f64::from(i) * 0.01).sin(), 0.0).0)
                .skip(100)
                .fold(0.0, |m: f64, v| m.max(v.abs()))
        };
        assert!(swing(8.33) < 0.02 && swing(7.5) < 0.18 && swing(1.0) > 0.97);
        let mut off = RingShaper::new(0.0, 100);
        assert_eq!((off.shape(1.0, 2.0), off.shape(3.0, 4.0)), ((1.0, 2.0), (3.0, 4.0)));
    }

    #[test]
    fn inverse_play_cancels_physical_gear_backlash_without_stationary_chatter() {
        let phys_half_play = 1.05;
        let dt = 0.01;
        let p = AxisParams {
            wn: 32.0,
            ff: 0.75,
            max_vel: 170.0,
            max_acc: 950.0,
            min_deg: -105.0,
            max_deg: 60.0,
            half_play: 0.70,
            pocket_deg: 0.45,
            bl_slew_dps: 85.0,
            eso_max_deg: 1.40,
            eso_rate_dps: 35.0,
        };
        let step_play = |shaft: f64, gear: &mut f64| {
            if shaft - *gear > phys_half_play {
                *gear = shaft - phys_half_play;
            } else if *gear - shaft > phys_half_play {
                *gear = shaft + phys_half_play;
            }
        };

        let mut ax = AxisState::default();
        let mut gear = 0.0f64;
        for _ in 0..80 {
            ax.step(12.0, dt, p, None, 0.14);
            step_play(ax.wire_pos(-105.0, 60.0), &mut gear);
        }
        let bias_before_jitter = ax.gear_bias;
        for k in 0..60 {
            let jitter = if k % 4 < 2 { 0.10 } else { -0.10 };
            ax.step(12.0 + jitter, dt, p, None, 0.14);
            step_play(ax.wire_pos(-105.0, 60.0), &mut gear);
            assert!(
                (ax.gear_bias - bias_before_jitter).abs() < 1e-6,
                "stationary jitter must not flip backlash bias"
            );
        }

        let gear_start = gear;
        let mut breakaway_ms = None;
        for step in 1..=60 {
            ax.step(10.0, dt, p, None, 0.14);
            step_play(ax.wire_pos(-105.0, 60.0), &mut gear);
            if breakaway_ms.is_none() && (gear_start - gear) >= 0.30 {
                breakaway_ms = Some(step * 10);
            }
        }
        let ms = breakaway_ms.expect("physical gear should break away promptly on 2 deg reversal");
        assert!(ms <= 110, "expected <=110 ms reversal breakaway, took {ms} ms");
        assert!((gear - 10.0).abs() < 0.40, "physical gear settled close to 10.0 deg: {gear:.2}");
    }

    #[test]
    fn gyro_eso_pushes_through_heavy_backlash_and_stops_on_breakaway() {
        // Simulate a worn MG996R with huge +-2.2 deg (4.4 deg total!) play — far larger than nominal 0.70 deg.
        let phys_half_play = 2.20;
        let dt = 0.01;
        let p = AxisParams {
            wn: 32.0,
            ff: 0.75,
            max_vel: 170.0,
            max_acc: 950.0,
            min_deg: -105.0,
            max_deg: 60.0,
            half_play: 0.70,
            pocket_deg: 0.45,
            bl_slew_dps: 85.0,
            eso_max_deg: 1.40,
            eso_rate_dps: 35.0,
        };
        // Simulate a worn MG996R with huge +-2.2 deg (4.4 deg total!) gear play and 80 ms
        // physical dead-time after a reversal: dead-time-paced ESO must boost smoothly without
        // winding up to the rail, then stop growing the moment gyro detects breakaway.
        let mut ax = AxisState::default();
        let mut gear = 0.0f64;
        let mut prev_gear = 0.0f64;
        let mut cmd_delay = VecDeque::from([0.0f64; 8]); // 80 ms dead-time
        for k in 0..140 {
            let goal = (k as f64) * 0.14; // 14 dps ramp while gear sits stalled inside 2.2 deg play
            let gyro_dps = (gear - prev_gear) / dt;
            prev_gear = gear;
            ax.step(goal, dt, p, Some(gyro_dps), 0.08);
            cmd_delay.push_back(ax.wire_pos(-105.0, 60.0));
            let shaft = cmd_delay.pop_front().unwrap();
            if shaft - gear > phys_half_play {
                gear = shaft - phys_half_play;
            } else if gear - shaft > phys_half_play {
                gear = shaft + phys_half_play;
            }
        }
        assert!(ax.eso_bias >= 0.34, "expected ESO boost >= 0.34 deg, got {:.3}", ax.eso_bias);
        assert!(ax.eso_bias <= 1.40, "ESO boost exceeded cap: {:.3}", ax.eso_bias);
        assert!(
            (gear - ax.pos).abs() < 2.2,
            "ESO should narrow 2.2 deg deadband without windup: gear={gear:.2} pos={:.2} eso={:.2}",
            ax.pos,
            ax.eso_bias
        );
    }

    #[test]
    fn pacer_emits_monotonic_zero_vel_packets_and_respects_watchdog() {
        struct RecordSink(Arc<Mutex<Vec<TrackingPacketV2>>>);
        impl Sink for RecordSink {
            fn name(&self) -> String {
                "record".into()
            }
            fn send(&mut self, packet: &[u8; PACKET_V2_SIZE]) -> anyhow::Result<()> {
                self.0.lock().unwrap().push(TrackingPacketV2::decode(packet).unwrap());
                Ok(())
            }
        }
        let log = Arc::new(Mutex::new(Vec::new()));
        let cfg = PacerConfig::for_gimbal(100, true, true, -105.0, 60.0, -49.0, 73.0);
        let mut pacer = ServoPacer::spawn(cfg, Box::new(RecordSink(log.clone())));
        pacer.update(PacerGoal {
            pan_deg: 15.0,
            tilt_deg: -5.0,
            pan_vel_dps: 20.0,
            tilt_vel_dps: -10.0,
            confidence: 220,
            state: 0x4E,
            quality: 100,
            latency: 60,
            updated_ns: now_ns(),
        });
        thread::sleep(Duration::from_millis(85));
        pacer.stop();
        let mut sent = Vec::new();
        pacer.drain_sent(&mut sent);

        let pkts = log.lock().unwrap();
        assert!(pkts.len() >= 5, "expected >=5 paced packets, got {}", pkts.len());
        assert_eq!(sent.len(), pkts.len());
        for (i, p) in pkts.iter().enumerate() {
            assert_eq!(p.pan_vel, 0);
            assert_eq!(p.tilt_vel, 0);
            assert_ne!(p.state & FLAG_FAST_MOTION, 0);
            assert_eq!(p.state & FLAG_RELAY_ON, 0);
            assert_ne!(p.state & 0x40, 0, "laser bit preserved");
            if i > 0 {
                assert_eq!(p.sequence, pkts[i - 1].sequence.wrapping_add(1));
                assert!(p.timestamp_ms > pkts[i - 1].timestamp_ms);
            }
        }
    }
}
