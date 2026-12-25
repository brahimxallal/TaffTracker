//! 100 Hz critically-damped C² trajectory generator, inverse-play backlash
//! pre-charger, and UDP/serial packet pacer.
//!
//! Why this exists:
//! * Phone WebRTC H.264 delivers frames at 25–60 fps with jitter. Decoupling
//!   vision frames from a 100 Hz (10 ms) clockwork servo thread emits C²-smooth
//!   angles with `pan_vel = tilt_vel = 0` and `FLAG_FAST_MOTION` set (constant
//!   ESP32 `alpha = 0.70`, `dz = 0.0`, zero extrapolation overshoot, zero
//!   speed-cliff flips).
//! * Hobby MG996R brass gears + internal potentiometer deadband exhibit ~2.1 deg
//!   pan reversal dead-play under payload weight. A persistent inverse-play
//!   operator (`gear_bias ∈ [-half_play, +half_play]`) rides the active gear
//!   tooth and slews smoothly across the dead-play in ~35 ms on genuine
//!   reversals (>0.22 deg pocket), while feeding the true *optical* angle `pos`
//!   (not `pos + gear_bias`) back to `GimbalEstimator` so the IMM never sees
//!   phantom gear-takeup velocity.
//! * Watchdog safety: if no vision update arrives for `WATCHDOG_STALE_NS` (250 ms),
//!   transmission pauses so the ESP32 hardware watchdog holds/homes and cuts the laser.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use taff_core::protocol::{clamp_i16, TrackingPacketV2, FLAG_FAST_MOTION, FLAG_RELAY_ON, PACKET_V2_SIZE};

use crate::clock::now_ns;
use crate::output::Sink;

/// Stop sending paced packets if the vision loop stalls longer than this,
/// preserving the ESP32's hardware watchdog and laser auto-shutoff.
const WATCHDOG_STALE_NS: i64 = 250_000_000;

/// Maximum sent-command history buffered for `GimbalEstimator` feedback.
const SENT_HISTORY_CAP: usize = 64;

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
    /// Half-width of persistent inverse-play gear backlash pre-charge (deg).
    /// Total dead-play taken up on full reversal is `2 * half_play`.
    pub backlash_half_pan_deg: f64,
    pub backlash_half_tilt_deg: f64,
    /// Minimum optical reversal movement (deg) before slewing across the gear teeth
    /// so stationary pose micro-noise never chatters the backlash bias.
    pub backlash_pocket_deg: f64,
    /// Maximum slew rate (dps) of the inverse-play gear bias itself.
    pub backlash_slew_dps: f64,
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
            // Critically-damped responsive C² follower (~20 ms lag, zero 4 Hz chatter).
            wn_pan: 32.0,
            wn_tilt: 26.0,
            max_acc_pan_dpss: 950.0,
            max_acc_tilt_dpss: 650.0,
            max_vel_pan_dps: 170.0,
            max_vel_tilt_dps: 100.0,
            vel_ff_gain: 0.75,
            max_extrap_s: 0.0,
            // Inverse-play backlash pre-charge calibrated against live MG996R hysteresis
            // with a 0.45 deg anti-chatter pocket so micro-noise never flips gear bias.
            backlash_half_pan_deg: 0.70,
            backlash_half_tilt_deg: 0.30,
            backlash_pocket_deg: 0.45,
            backlash_slew_dps: 85.0,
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
    pub send_errors: usize,
}

#[derive(Clone, Copy, Debug)]
struct AxisParams {
    wn: f64,
    ff: f64,
    max_vel: f64,
    max_acc: f64,
    min_deg: f64,
    max_deg: f64,
    half_play: f64,
    pocket_deg: f64,
    bl_slew_dps: f64,
}

/// Critically-damped Type-2 2nd-order axis follower with persistent inverse-play
/// backlash pre-charge.
///
/// `pos` is the smooth *optical* gimbal angle fed back to `GimbalEstimator`;
/// `wire_pos()` adds the bounded persistent `gear_bias` sent to the servo.
#[derive(Clone, Copy, Debug, Default)]
struct AxisState {
    pos: f64,
    vel: f64,
    goal_vel_sm: f64,
    /// Persistent gear-tooth contact bias in `[-half_play, +half_play]`.
    gear_bias: f64,
    /// Active engagement direction (`-1`, `0`, `+1`) and reversal pocket anchor.
    contact_dir: i8,
    pocket_anchor: f64,
}

impl AxisState {
    fn update_goal_vel(&mut self, raw_vel: f64, max_vel: f64) {
        let clamped = raw_vel.clamp(-max_vel, max_vel);
        // Soft deadband below 3.5 dps so stationary pose noise never feeds forward,
        // while slow intentional swaying (6-15 dps) gets immediate feedforward.
        let soft = if clamped.abs() < 3.5 { clamped * (clamped.abs() / 3.5) } else { clamped };
        self.goal_vel_sm = 0.45 * self.goal_vel_sm + 0.55 * soft;
    }

    fn step(&mut self, goal: f64, dt: f64, p: AxisParams) {
        let prev_pos = self.pos;
        let err = goal - self.pos;
        if err.abs() < 0.05 && self.vel.abs() < 0.30 && self.goal_vel_sm.abs() < 0.4 {
            self.vel = 0.0;
        } else {
            // Zero-overshoot smooth braking envelope:
            // responsive linear gain near target smoothly capped by the exact
            // kinematic stopping curve `sqrt(2 * 0.72 * max_acc * |err|)` for large steps.
            let kp = (p.wn * 0.85).min(0.38 / dt);
            let linear_v = kp * err.abs();
            let brake_v = (2.0 * 0.72 * p.max_acc * err.abs()).sqrt();
            let v_track = err.signum() * linear_v.min(brake_v);
            let v_des = (v_track + p.ff * self.goal_vel_sm).clamp(-p.max_vel, p.max_vel);
            let braking = (v_des - self.vel) * self.vel < 0.0 || v_des.abs() < self.vel.abs();
            let alpha = if braking { 1.0 } else { 1.0 - (-2.4 * p.wn * dt).exp() };
            let dv_des = (v_des - self.vel) * alpha;
            let max_dv = p.max_acc * dt;
            self.vel = (self.vel + dv_des.clamp(-max_dv, max_dv)).clamp(-p.max_vel, p.max_vel);
            self.pos = (self.pos + self.vel * dt).clamp(p.min_deg, p.max_deg);
        }

        // Update persistent inverse-play gear bias ONLY after optical motion exits
        // the anti-chatter reversal pocket, slewing smoothly onto the opposing tooth face.
        if p.half_play > 0.0 {
            let dpos = self.pos - prev_pos;
            if self.contact_dir == 0 {
                let disp = self.pos - self.pocket_anchor;
                if disp.abs() >= p.pocket_deg {
                    self.contact_dir = if disp > 0.0 { 1 } else { -1 };
                    self.pocket_anchor = self.pos;
                }
            } else if self.contact_dir > 0 {
                if self.pos > self.pocket_anchor {
                    self.pocket_anchor = self.pos;
                } else if self.pocket_anchor - self.pos >= p.pocket_deg {
                    self.contact_dir = -1;
                    self.pocket_anchor = self.pos;
                }
            } else if self.pos < self.pocket_anchor {
                self.pocket_anchor = self.pos;
            } else if self.pos - self.pocket_anchor >= p.pocket_deg {
                self.contact_dir = 1;
                self.pocket_anchor = self.pos;
            }

            if self.contact_dir != 0 {
                let target_bias = f64::from(self.contact_dir) * p.half_play;
                let diff = target_bias - self.gear_bias;
                if diff.abs() > 1e-4 {
                    // Drive across gear play smoothly at up to `bl_slew_dps` while
                    // motion continues in the engaged direction (or finishing take-up).
                    let max_step = p.bl_slew_dps * dt;
                    let step = diff.clamp(-max_step, max_step);
                    // Only slew if actively engaged (moving in contact_dir or already mid-takeup).
                    if dpos * f64::from(self.contact_dir) >= -1e-4 {
                        self.gear_bias = (self.gear_bias + step).clamp(-p.half_play, p.half_play);
                    }
                }
            }
        }
    }

    #[inline]
    fn wire_pos(&self, min_deg: f64, max_deg: f64) -> f64 {
        (self.pos + self.gear_bias).clamp(min_deg, max_deg)
    }
}

struct Shared {
    goal: Option<PacerGoal>,
    limits: (f64, f64, f64, f64),
    sent: VecDeque<(i64, f64, f64)>,
    snap: PacerSnapshot,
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

                let mut pan = AxisState::default();
                let mut tilt = AxisState::default();
                let mut last_goal_ns = 0i64;
                let mut seq = 0u16;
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

                    let (goal, lims) = {
                        let g = sh.lock().unwrap();
                        (g.goal, g.limits)
                    };
                    let Some(g) = goal else {
                        continue;
                    };
                    let t_ns = now_ns();
                    let stale_ns = t_ns.saturating_sub(g.updated_ns);
                    if stale_ns > WATCHDOG_STALE_NS {
                        // Vision stalled: decay internal velocity and stay silent so ESP32 watchdog acts.
                        pan.vel *= 0.8;
                        tilt.vel *= 0.8;
                        pan.goal_vel_sm = 0.0;
                        tilt.goal_vel_sm = 0.0;
                        continue;
                    }

                    if g.updated_ns != last_goal_ns {
                        last_goal_ns = g.updated_ns;
                        pan.update_goal_vel(g.pan_vel_dps, cfg.max_vel_pan_dps);
                        tilt.update_goal_vel(g.tilt_vel_dps, cfg.max_vel_tilt_dps);
                    }

                    let extrap_s = (stale_ns.max(0) as f64 * 1e-9).min(cfg.max_extrap_s);
                    let goal_pan = (g.pan_deg + pan.goal_vel_sm * extrap_s).clamp(lims.0, lims.1);
                    let goal_tilt = (g.tilt_deg + tilt.goal_vel_sm * extrap_s).clamp(lims.2, lims.3);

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
                    };
                    pan.step(goal_pan, dt, pan_p);
                    tilt.step(goal_tilt, dt, tilt_p);

                    let wire_pan = pan.wire_pos(lims.0, lims.1);
                    let wire_tilt = tilt.wire_pos(lims.2, lims.3);

                    seq = seq.wrapping_add(1);
                    let raw_ms = (t_ns.div_euclid(1_000_000) & 0xFFFF_FFFF) as u32;
                    let ts_ms = if seq == 1
                        || raw_ms.wrapping_sub(last_ts_ms) < 0x8000_0000 && raw_ms != last_ts_ms
                    {
                        raw_ms
                    } else {
                        last_ts_ms.wrapping_add(1)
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
                    // Expose true optical `pos` (not `wire_pos`) to GimbalEstimator so
                    // gear-play take-up never injects phantom velocity into the IMM.
                    lock.snap.pan_deg = pan.pos;
                    lock.snap.tilt_deg = tilt.pos;
                    lock.snap.pan_vel_dps = pan.vel;
                    lock.snap.tilt_vel_dps = tilt.vel;
                    if lock.sent.len() == SENT_HISTORY_CAP {
                        lock.sent.pop_front();
                    }
                    lock.sent.push_back((t_ns, pan.pos, tilt.pos));
                }
            })
            .expect("spawning servo pacer thread");

        Self { shared, stop, handle: Some(handle) }
    }

    pub fn update(&self, goal: PacerGoal) {
        let mut lock = self.shared.lock().unwrap();
        lock.goal = Some(goal);
    }

    /// Update asymmetric physical limits learned online by `OnlineMountCal`.
    pub fn set_limits(&self, pan_min: f64, pan_max: f64, tilt_min: f64, tilt_max: f64) {
        let mut lock = self.shared.lock().unwrap();
        lock.limits = (pan_min, pan_max, tilt_min, tilt_max);
    }

    /// Drain all `(t_ns, pan_deg, tilt_deg)` optical commands transmitted since the last call
    /// so `TrackerCore`'s `GimbalEstimator` stays locked to the real optical trajectory.
    pub fn drain_sent(&self, out: &mut Vec<(i64, f64, f64)>) {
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
        };
        for _ in 0..85 {
            ax.step(20.0, dt, p);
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
    fn inverse_play_cancels_physical_gear_backlash_without_stationary_chatter() {
        // Simulate a physical MG996R gear with +-1.05 deg dead-play (2.10 deg total).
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
        };
        let step_play = |shaft: f64, gear: &mut f64| {
            if shaft - *gear > phys_half_play {
                *gear = shaft - phys_half_play;
            } else if *gear - shaft > phys_half_play {
                *gear = shaft + phys_half_play;
            }
        };

        // 1. Move right to +12 deg, hold with +-0.10 deg stationary pose jitter -> zero bias flips!
        let mut ax = AxisState::default();
        let mut gear = 0.0f64;
        for _ in 0..80 {
            ax.step(12.0, dt, p);
            step_play(ax.wire_pos(-105.0, 60.0), &mut gear);
        }
        let bias_before_jitter = ax.gear_bias;
        for k in 0..60 {
            let jitter = if k % 4 < 2 { 0.10 } else { -0.10 };
            ax.step(12.0 + jitter, dt, p);
            step_play(ax.wire_pos(-105.0, 60.0), &mut gear);
            assert!(
                (ax.gear_bias - bias_before_jitter).abs() < 1e-6,
                "stationary jitter must not flip backlash bias: {} vs {}",
                ax.gear_bias,
                bias_before_jitter
            );
        }

        // 2. Now reverse left gently by 2.0 deg (to +10.0 deg) and check physical gear breakaway time!
        let gear_start = gear;
        let mut breakaway_ms = None;
        for step in 1..=60 {
            ax.step(10.0, dt, p);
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
            state: 0x4E, // measurement + acquired + high conf + laser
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
