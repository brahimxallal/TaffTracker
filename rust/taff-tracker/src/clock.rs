//! Host monotonic clock and phone-to-host timestamp mapping.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::Instant;

static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Host monotonic time in ns since the first call. All pipeline times use it.
pub fn now_ns() -> i64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as i64
}

/// Maps a remote clock (Android `SENSOR_TIMESTAMP`, elapsedRealtime base) onto
/// the host clock.
///
/// `received - remote` is the clock offset plus a delay that is never
/// negative, so its minimum over a window is the offset plus the *smallest*
/// delay (exposure, readout, encode, USB). That smallest delay is not
/// observable from timestamps alone: it comes from `min_delay_ns`, measured
/// once with the LED test in DESIGN-RUST.md. The window follows slow drift
/// between the two crystals.
#[derive(Debug, Clone)]
pub struct OffsetEstimator {
    window_ns: i64,
    min_delay_ns: i64,
    // (received_ns, offset) with offsets increasing from front to back.
    q: VecDeque<(i64, i64)>,
}

impl OffsetEstimator {
    pub fn new() -> Self {
        Self::with(5_000_000_000, 25_000_000)
    }

    pub fn with(window_ns: i64, min_delay_ns: i64) -> Self {
        Self { window_ns, min_delay_ns, q: VecDeque::with_capacity(512) }
    }

    pub fn set_min_delay_ns(&mut self, ns: i64) {
        self.min_delay_ns = ns;
    }

    /// Feed one sample and return `remote_ns` on the host clock.
    pub fn map_to_host(&mut self, remote_ns: i64, received_ns: i64) -> i64 {
        let off = received_ns - remote_ns;
        while let Some(&(_, o)) = self.q.back() {
            if o >= off {
                self.q.pop_back();
            } else {
                break;
            }
        }
        self.q.push_back((received_ns, off));
        while let Some(&(t, _)) = self.q.front() {
            if received_ns - t > self.window_ns && self.q.len() > 1 {
                self.q.pop_front();
            } else {
                break;
            }
        }
        let min_off = self.q.front().map(|&(_, o)| o).unwrap_or(off);
        remote_ns + min_off - self.min_delay_ns
    }
}

impl Default for OffsetEstimator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_offset_from_jittery_delays() {
        let mut e = OffsetEstimator::with(5_000_000_000, 10_000_000);
        let offset = 7_000_000_000i64; // host = remote + offset
        let mut last = 0;
        for i in 0..300i64 {
            let remote = i * 16_666_667;
            // delay 10 ms + 0..20 ms jitter
            let delay = 10_000_000 + (i * 7919 % 20) * 1_000_000;
            last = e.map_to_host(remote, remote + offset + delay) - (remote + offset);
        }
        assert!(last.abs() < 1_000_000, "error {last} ns");
    }

    #[test]
    fn now_is_monotonic() {
        let a = now_ns();
        let b = now_ns();
        assert!(b >= a);
    }
}
