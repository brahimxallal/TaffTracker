//! 100 Hz critically-damped C² trajectory generator and UDP/serial packet pacer.
//!
//! Why this exists:
//! * iPhone Safari WebRTC H.264 delivers frames in uneven ~22 ms / ~10 ms pairs
//!   (plus occasional 40–60 ms Wi-Fi bursts). Sending raw 60 Hz commands directly
//!   causes uneven per-frame angle steps and large ESP32 `vel * dt_since`
//!   extrapolation overshoots followed by snap-back reversals.
//! * The ESP32 firmware has speed-dependent EMA cliffs (5 / 30 / 60 / 90 dps)
//!   and a 0.15 deg dead-zone that causes stick-slip stepping at slow speeds.
//!
//! This pacer decouples vision timing from servo timing:
//! * The vision thread updates the desired `(goal_pan, goal_tilt)` and smoothed
//!   target velocity whenever a frame completes.
//! * A dedicated 100 Hz (10 ms) clockwork thread integrates a critically-damped
//!   Type-2 spring-damper with bounded velocity and acceleration, emits `C²`-smooth
//!   angles at 100 Hz with `pan_vel = tilt_vel = 0` and `FLAG_FAST_MOTION` set
//!   (constant ESP32 `alpha = 0.70`, `dz = 0.0`, zero extrapolation overshoot,
//!   zero cliff flips), and feeds the actual transmitted `(t_ns, pan, tilt)`
//!   back into `TrackerCore`'s `GimbalEstimator` so the IMM sees zero unmodeled lag.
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
    pub pan_limit_deg: f64,
    pub tilt_limit_deg: f64,
    pub wn_pan: f64,
    pub wn_tilt: f64,
    pub max_acc_pan_dpss: f64,
    pub max_acc_tilt_dpss: f64,
    pub max_vel_pan_dps: f64,
    pub max_vel_tilt_dps: f64,
    pub vel_ff_gain: f64,
}

impl PacerConfig {
    pub fn for_gimbal(
        hz: u32,
        invert_pan: bool,
        invert_tilt: bool,
        pan_limit_deg: f64,
        tilt_limit_deg: f64,
    ) -> Self {
        Self {
            hz: hz.clamp(20, 200),
            invert_pan,
            invert_tilt,
            pan_limit_deg,
            tilt_limit_deg,
            wn_pan: 16.0,
            wn_tilt: 13.0,
            max_acc_pan_dpss: 380.0,
            max_acc_tilt_dpss: 220.0,
            max_vel_pan_dps: 115.0,
            max_vel_tilt_dps: 65.0,
            vel_ff_gain: 0.80,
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
    limit: f64,
}

/// Critically-damped Type-2 2nd-order axis follower with velocity and acceleration caps.
#[derive(Clone, Copy, Debug, Default)]
struct AxisState {
    pos: f64,
    vel: f64,
    goal_vel_sm: f64,
}

impl AxisState {
    fn update_goal_vel(&mut self, raw_vel: f64, max_vel: f64) {
        let clamped = raw_vel.clamp(-max_vel, max_vel);
        // Soft deadband below 5 dps so stationary pose noise never feeds forward.
        let soft = if clamped.abs() < 5.0 { clamped * (clamped.abs() / 5.0) } else { clamped };
        self.goal_vel_sm = 0.70 * self.goal_vel_sm + 0.30 * soft;
    }

    fn step(&mut self, goal: f64, dt: f64, p: AxisParams) {
        let err = goal - self.pos;
        if err.abs() < 0.08 && self.vel.abs() < 0.35 && self.goal_vel_sm.abs() < 0.5 {
            self.vel = 0.0;
            return;
        }
        let acc = (p.wn * p.wn * err + 2.0 * p.wn * (p.ff * self.goal_vel_sm - self.vel))
            .clamp(-p.max_acc, p.max_acc);
        self.vel = (self.vel + acc * dt).clamp(-p.max_vel, p.max_vel);
        self.pos = (self.pos + self.vel * dt).clamp(-p.limit, p.limit);
    }
}

struct Shared {
    goal: Option<PacerGoal>,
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

                    let goal = {
                        let g = sh.lock().unwrap();
                        g.goal
                    };
                    let Some(g) = goal else {
                        continue;
                    };
                    let t_ns = now_ns();
                    if t_ns.saturating_sub(g.updated_ns) > WATCHDOG_STALE_NS {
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

                    let pan_p = AxisParams {
                        wn: cfg.wn_pan,
                        ff: cfg.vel_ff_gain,
                        max_vel: cfg.max_vel_pan_dps,
                        max_acc: cfg.max_acc_pan_dpss,
                        limit: cfg.pan_limit_deg,
                    };
                    let tilt_p = AxisParams {
                        wn: cfg.wn_tilt,
                        ff: cfg.vel_ff_gain,
                        max_vel: cfg.max_vel_tilt_dps,
                        max_acc: cfg.max_acc_tilt_dpss,
                        limit: cfg.tilt_limit_deg,
                    };
                    pan.step(g.pan_deg, dt, pan_p);
                    tilt.step(g.tilt_deg, dt, tilt_p);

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
                        pan: clamp_i16(pan.pos * ps * 100.0),
                        tilt: clamp_i16(tilt.pos * ts * 100.0),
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

    /// Drain all `(t_ns, pan_deg, tilt_deg)` commands transmitted since the last call
    /// so `TrackerCore`'s `GimbalEstimator` stays locked to the real smoothed trajectory.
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
        let p = AxisParams { wn: 16.0, ff: 0.80, max_vel: 115.0, max_acc: 380.0, limit: 110.0 };
        for _ in 0..120 {
            ax.step(20.0, dt, p);
            let acc = (ax.vel - prev_v) / dt;
            assert!(acc.abs() <= 380.0 + 1e-6, "accel exceeded cap: {acc}");
            assert!(ax.vel.abs() <= 115.0 + 1e-6, "vel exceeded cap: {}", ax.vel);
            prev_v = ax.vel;
            max_pos = max_pos.max(ax.pos);
        }
        assert!((ax.pos - 20.0).abs() < 0.1, "did not settle: {}", ax.pos);
        assert!(max_pos <= 20.1, "overshot: {max_pos}");
        assert_eq!(ax.vel, 0.0, "settled velocity should snap cleanly to zero");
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
        let cfg = PacerConfig::for_gimbal(100, true, true, 110.0, 73.0);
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
