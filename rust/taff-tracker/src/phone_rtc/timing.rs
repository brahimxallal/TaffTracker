//! Clock synchronization, RTP-to-PTS mapping, and late `frame_time` joins
//! (docs/ANDROID-CAMERA-DESIGN.md, "Trustworthy timing").
//!
//! Pure logic: no I/O, threads or system clock reads. All timestamps are `i64`
//! nanoseconds (host monotonic clock or Android elapsed realtime), except RTP
//! timestamps (32-bit 90 kHz) and GStreamer buffer PTS (`u64` nanoseconds).

use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

use super::proto::FrameTime;
use super::types::{SensorTimebase, TimingLabel};

/// Bounds controlling clock sync acceptance, drift uncertainty, and map memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimingConfig {
    pub max_sync_samples: usize,
    pub max_sync_age_ns: i64,
    pub max_rtt_ns: i64,
    pub max_drift_ppm: f64,
    pub jump_threshold_ns: i64,
    pub max_capture_age_ns: i64,
    pub map_capacity: usize,
}

impl Default for TimingConfig {
    fn default() -> Self {
        Self {
            max_sync_samples: 16,
            max_sync_age_ns: 5_000_000_000,
            max_rtt_ns: 200_000_000,
            max_drift_ppm: 200.0,
            jump_threshold_ns: 20_000_000,
            max_capture_age_ns: 2_000_000_000,
            map_capacity: 256,
        }
    }
}

/// Key tying RTP media packets to `frame_time` metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RtpKey {
    pub ssrc: u32,
    pub rtp_timestamp: u32,
}

/// Signed 32-bit difference for wrap-aware 90 kHz RTP timestamps (RFC 3550).
#[inline]
pub fn rtp_ts_diff(a: u32, b: u32) -> i32 {
    a.wrapping_sub(b) as i32
}

/// Wrap-aware comparison for 32-bit RTP timestamps within half the 32-bit range.
#[inline]
pub fn rtp_ts_cmp(a: u32, b: u32) -> Ordering {
    rtp_ts_diff(a, b).cmp(&0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncReject {
    NonMonotonic,
    NegativeRtt,
    ExcessiveRtt,
    ClockJump,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnknownReason {
    NoSync,
    StaleSync,
    ClockJump,
    UnknownTimebase,
    UnknownExposure,
    MissingRtpMapping,
    AmbiguousMapping,
    MissingMetadata,
    ImpossibleAge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockEstimate {
    pub phone_minus_host_ns: i64,
    pub network_rtt_ns: i64,
    pub half_rtt_ns: i64,
    pub drift_bound_ns: i64,
    pub uncertainty_ns: i64,
    pub sample_host_ns: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedTiming {
    pub host_capture_ns: i64,
    pub result_age_ns: i64,
    pub uncertainty_ns: i64,
    /// True because `SENSOR_TIMESTAMP` is first-row exposure start on rolling-shutter sensors.
    pub rolling_shutter: bool,
    /// Its own `frame_time` had not arrived, so this comes from the RTP distance to another picture.
    pub by_reference: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimingDetail {
    Mapped(MappedTiming),
    Unknown(UnknownReason),
}

impl TimingDetail {
    pub fn label(self) -> TimingLabel {
        match self {
            TimingDetail::Mapped(_) => TimingLabel::Mapped,
            TimingDetail::Unknown(_) => TimingLabel::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimingJoin {
    pub key: Option<RtpKey>,
    pub pts_ns: u64,
    pub capture_seq: Option<u64>,
    pub label: TimingLabel,
    pub detail: TimingDetail,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry<V> {
    Unique(V),
    Ambiguous,
}

struct BoundedMap<K, V> {
    cap: usize,
    map: HashMap<K, Entry<V>>,
    order: VecDeque<K>,
}

impl<K: Copy + Eq + Hash, V: Copy + Eq> BoundedMap<K, V> {
    fn new(cap: usize) -> Self {
        Self { cap: cap.max(1), map: HashMap::new(), order: VecDeque::new() }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }

    /// Inserts `(k, v)`. Identical repeats are idempotent; distinct values mark `k` ambiguous.
    fn insert(&mut self, key: K, val: V) -> Entry<V> {
        if let Some(slot) = self.map.get_mut(&key) {
            match *slot {
                Entry::Unique(old) if old == val => return Entry::Unique(old),
                _ => {
                    *slot = Entry::Ambiguous;
                    return Entry::Ambiguous;
                }
            }
        }
        while self.map.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            } else {
                break;
            }
        }
        self.map.insert(key, Entry::Unique(val));
        self.order.push_back(key);
        Entry::Unique(val)
    }

    fn get(&self, key: &K) -> Option<Entry<V>> {
        self.map.get(key).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SyncSample {
    host_receive_ns: i64,
    phone_minus_host_ns: i64,
    network_rtt_ns: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecodedFrame {
    pts_ns: u64,
    host_ready_ns: i64,
}

/// A percentile of this value means "this or more".
pub const SPREAD_MAX_MS: f64 = 2_000.0;

/// Distribution of a duration in steps of 0.1 ms, so p50 and p95 cover a run of any length in fixed
/// memory. Durations outside the range count at its nearest end.
pub(super) struct Spread {
    steps: Vec<u32>,
    count: u64,
}

impl Spread {
    const STEP_NS: i64 = 100_000;
    const FIRST: i64 = -1_000;
    const LAST: i64 = SPREAD_MAX_MS as i64 * 10;

    pub(super) fn new() -> Self {
        Self { steps: vec![0; (Self::LAST - Self::FIRST + 1) as usize], count: 0 }
    }

    pub(super) fn add(&mut self, ns: i64) {
        let step = ns.saturating_add(Self::STEP_NS / 2).div_euclid(Self::STEP_NS);
        self.steps[(step.clamp(Self::FIRST, Self::LAST) - Self::FIRST) as usize] += 1;
        self.count += 1;
    }

    /// The nearest-rank percentile in milliseconds; `None` without samples.
    pub(super) fn percentile(&self, percent: u64) -> Option<f64> {
        let rank = (self.count * percent).div_ceil(100).max(1);
        let mut seen = 0;
        let at = self.steps.iter().position(|&n| {
            seen += u64::from(n);
            seen >= rank
        })?;
        Some((at as i64 + Self::FIRST) as f64 / 10.0)
    }
}

/// One part of the way from the camera to the PC, over the whole run.
struct LatencyPart {
    spread: Spread,
    impossible: u64,
}

impl LatencyPart {
    fn new() -> Self {
        Self { spread: Spread::new(), impossible: 0 }
    }

    /// Takes a sample that may be wrong by `uncertainty_ns`; a more negative one is only counted.
    fn add(&mut self, ns: i64, uncertainty_ns: i64) -> bool {
        let possible = ns >= -uncertainty_ns;
        if possible {
            self.spread.add(ns);
        } else {
            self.impossible += 1;
        }
        possible
    }

    /// `None` if the part never applied.
    fn summary(&self) -> Option<PartSummary> {
        (self.spread.count + self.impossible > 0).then(|| PartSummary {
            p50_ms: self.spread.percentile(50),
            p95_ms: self.spread.percentile(95),
            samples: self.spread.count,
            impossible: self.impossible,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartSummary {
    pub p50_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub samples: u64,
    /// Samples left out because they were negative beyond their uncertainty.
    pub impossible: u64,
}

/// Where the time of the pictures went. A part is `None` if no picture could be measured for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatencySummary {
    /// Mid-exposure to encoder output, on the phone's clock alone.
    pub capture_to_encoder: Option<PartSummary>,
    /// Encoder output to the first RTP packet at the depayloader. Crosses clocks.
    pub encoder_to_arrival: Option<PartSummary>,
    /// First RTP packet to the decoded picture handed over, on the PC's clock alone.
    pub arrival_to_decoded: Option<PartSummary>,
    /// p50 and p95 of the clock sync uncertainty of the `encoder_to_arrival` samples.
    pub sync_uncertainty_ms: Option<(f64, f64)>,
}

struct LatencySplit {
    capture_to_encoder: LatencyPart,
    encoder_to_arrival: LatencyPart,
    arrival_to_decoded: LatencyPart,
    sync_uncertainty: Spread,
}

impl LatencySplit {
    fn new() -> Self {
        Self {
            capture_to_encoder: LatencyPart::new(),
            encoder_to_arrival: LatencyPart::new(),
            arrival_to_decoded: LatencyPart::new(),
            sync_uncertainty: Spread::new(),
        }
    }
}

/// Loss and jitter of the incoming stream, from the cumulative counters of webrtcbin's stats.
#[derive(Default)]
pub struct InboundQuality {
    lost_packets: u64,
    jitter_ns: i64,
    last: Option<(u32, i64)>,
}

impl InboundQuality {
    /// Takes the counters of stream `ssrc`. Only growth between two samples of the same stream is
    /// loss: the first sample after a new SSRC or `restart` is where counting starts.
    pub fn record(&mut self, ssrc: u32, lost: i64, jitter_s: f64) {
        if let Some((last_ssrc, last_lost)) = self.last {
            if last_ssrc == ssrc {
                self.lost_packets += lost.saturating_sub(last_lost).max(0) as u64;
            }
        }
        self.last = Some((ssrc, lost));
        self.jitter_ns = (jitter_s * 1e9) as i64;
    }

    /// Call when the stream starts anew (mode change or connection change).
    pub fn restart(&mut self) {
        self.last = None;
        self.jitter_ns = 0;
    }

    /// Packets lost since the receiver was opened; never decreases.
    pub fn lost_packets(&self) -> u64 {
        self.lost_packets
    }

    pub fn jitter_ns(&self) -> i64 {
        self.jitter_ns
    }
}

/// Access units inside the decoder: PTS and time of entry, in decode order.
#[derive(Default)]
pub struct DecodeQueue {
    waiting: VecDeque<(u64, i64)>,
    /// How long each of the latest finished pictures was inside, since the last report.
    finished: VecDeque<i64>,
    starting: bool,
}

impl DecodeQueue {
    /// An H.264 decoder can hold 16 pictures at most.
    const CAPACITY: usize = 16;
    /// Half a second at 120 pictures per second, which is the time between two reports.
    const MAX_FINISHED: usize = 64;
    /// A decoder drops a damaged access unit without a word. If nothing follows it, only its age
    /// tells that it will never come out.
    const GIVE_UP_NS: i64 = 1_000_000_000;

    /// The decoder is about to be set up for a new format. That delays the next picture once and is
    /// not a queue.
    pub fn starting(&mut self) {
        self.starting = true;
    }

    pub fn entered(&mut self, pts_ns: u64, now_ns: i64) {
        if std::mem::take(&mut self.starting) {
            return;
        }
        if self.waiting.len() >= Self::CAPACITY {
            self.waiting.pop_front();
        }
        self.waiting.push_back((pts_ns, now_ns));
    }

    /// Nothing is reordered, so whatever entered before this picture was dropped.
    pub fn left(&mut self, pts_ns: u64, now_ns: i64) {
        if let Some(at) = self.waiting.iter().position(|&(pts, _)| pts == pts_ns) {
            if self.finished.len() >= Self::MAX_FINISHED {
                self.finished.pop_front();
            }
            self.finished.push_back(now_ns - self.waiting[at].1);
            self.waiting.drain(..=at);
        }
    }

    /// Call when the reference chain broke: what is inside will not be waited for.
    pub fn clear(&mut self) {
        self.waiting.clear();
    }

    /// The median time in the decoder since the last call, or the oldest wait so far if that is longer.
    /// The phone lowers its bitrate at every high value, so one late picture must not decide.
    pub fn take_age_ns(&mut self, now_ns: i64) -> i64 {
        self.waiting.retain(|&(_, entered)| now_ns - entered <= Self::GIVE_UP_NS);
        let oldest = self.waiting.front().map_or(0, |&(_, entered)| now_ns - entered);
        self.finished.make_contiguous().sort_unstable();
        let median = self.finished.get(self.finished.len().saturating_sub(1) / 2).copied().unwrap_or(0);
        self.finished.clear();
        oldest.max(median)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.waiting.len()
    }
}

/// The mapped picture with the newest RTP time. The RTP time is the camera's clock in steps of 90 kHz,
/// so every other picture of its SSRC was captured as far from it as their RTP times are apart.
#[derive(Clone, Copy)]
struct Reference {
    key: RtpKey,
    /// Its mid-exposure on the phone's clock.
    capture_ns: i128,
}

/// Mid-exposure of the picture on the phone's clock.
fn mid_exposure(ft: &FrameTime) -> Result<i128, UnknownReason> {
    if ft.timebase != SensorTimebase::Realtime {
        return Err(UnknownReason::UnknownTimebase);
    }
    let exposure_ns = ft.exposure_ns.filter(|&e| e > 0).ok_or(UnknownReason::UnknownExposure)?;
    Ok(i128::from(ft.sensor_ns) + i128::from(exposure_ns) / 2)
}

/// Clock offset estimator and bounded RTP/PTS/`frame_time` correlator.
pub struct TimingEstimator {
    cfg: TimingConfig,
    samples: VecDeque<SyncSample>,
    invalidated: Option<UnknownReason>,
    rtp_to_pts: BoundedMap<RtpKey, u64>,
    pts_to_rtp: BoundedMap<u64, RtpKey>,
    decoded_by_key: BoundedMap<RtpKey, DecodedFrame>,
    frame_times: BoundedMap<RtpKey, FrameTime>,
    arrivals: BoundedMap<RtpKey, i64>,
    reference: Option<Reference>,
    split: LatencySplit,
}

impl TimingEstimator {
    pub fn new(cfg: TimingConfig) -> Self {
        let cap = cfg.map_capacity.max(1);
        let cfg = TimingConfig { max_sync_samples: cfg.max_sync_samples.max(1), map_capacity: cap, ..cfg };
        Self {
            cfg,
            samples: VecDeque::new(),
            invalidated: None,
            rtp_to_pts: BoundedMap::new(cap),
            pts_to_rtp: BoundedMap::new(cap),
            decoded_by_key: BoundedMap::new(cap),
            frame_times: BoundedMap::new(cap),
            arrivals: BoundedMap::new(cap),
            reference: None,
            split: LatencySplit::new(),
        }
    }

    /// Clears clock sync and all timestamp correlation maps (call when the connection changes).
    pub fn reset(&mut self) {
        self.samples.clear();
        self.invalidated = None;
        self.reset_frames();
    }

    /// Clears only the correlation maps (call on a mode change, which restarts neither clock).
    pub fn reset_frames(&mut self) {
        self.rtp_to_pts.clear();
        self.pts_to_rtp.clear();
        self.decoded_by_key.clear();
        self.frame_times.clear();
        self.arrivals.clear();
        self.reference = None;
    }

    fn drift_bound_ns(&self, age_ns: i64) -> i64 {
        if age_ns <= 0 || !self.cfg.max_drift_ppm.is_finite() || self.cfg.max_drift_ppm <= 0.0 {
            return 0;
        }
        let raw = (age_ns as f64) * self.cfg.max_drift_ppm * 1e-6;
        if !raw.is_finite() || raw >= i64::MAX as f64 {
            i64::MAX
        } else {
            raw.ceil() as i64
        }
    }

    fn sample_estimate(&self, s: SyncSample, now_ns: i64) -> Option<ClockEstimate> {
        let age_ns = i128::from(now_ns) - i128::from(s.host_receive_ns);
        if age_ns < 0 || age_ns > i128::from(self.cfg.max_sync_age_ns) {
            return None;
        }
        let half_rtt_ns = ((i128::from(s.network_rtt_ns) + 1) / 2).min(i128::from(i64::MAX)) as i64;
        let drift_bound_ns = self.drift_bound_ns(age_ns as i64);
        let uncertainty_ns = half_rtt_ns.saturating_add(drift_bound_ns);
        Some(ClockEstimate {
            phone_minus_host_ns: s.phone_minus_host_ns,
            network_rtt_ns: s.network_rtt_ns,
            half_rtt_ns,
            drift_bound_ns,
            uncertainty_ns,
            sample_host_ns: s.host_receive_ns,
        })
    }

    /// Records a `ping`/`pong` measurement (`h0, p1, p2, h3` in ns).
    ///
    /// `phone_minus_host = ((p1 - h0) + (p2 - h3)) / 2`
    /// `network_rtt      = (h3 - h0) - (p2 - p1)`
    pub fn record_pong(
        &mut self,
        host_send_ns: i64,
        phone_receive_ns: i64,
        phone_reply_ns: i64,
        host_receive_ns: i64,
    ) -> Result<ClockEstimate, SyncReject> {
        let total_host = i128::from(host_receive_ns) - i128::from(host_send_ns);
        let phone_proc = i128::from(phone_reply_ns) - i128::from(phone_receive_ns);
        if total_host < 0 || phone_proc < 0 {
            return Err(SyncReject::NonMonotonic);
        }
        let rtt_i128 = total_host - phone_proc;
        if rtt_i128 < 0 {
            return Err(SyncReject::NegativeRtt);
        }
        if rtt_i128 > i128::from(self.cfg.max_rtt_ns) {
            return Err(SyncReject::ExcessiveRtt);
        }
        let offset_i128 = ((i128::from(phone_receive_ns) - i128::from(host_send_ns))
            + (i128::from(phone_reply_ns) - i128::from(host_receive_ns)))
            / 2;
        let (Ok(network_rtt_ns), Ok(phone_minus_host_ns)) =
            (i64::try_from(rtt_i128), i64::try_from(offset_i128))
        else {
            return Err(SyncReject::NonMonotonic);
        };

        if let Some(last) = self.samples.back() {
            if host_receive_ns < last.host_receive_ns {
                self.samples.clear();
                self.invalidated = Some(UnknownReason::ClockJump);
                return Err(SyncReject::ClockJump);
            }
        }
        if let Ok(prev) = self.clock_estimate(host_receive_ns) {
            let new_half_rtt = (rtt_i128 + 1) / 2;
            let allowed =
                i128::from(self.cfg.jump_threshold_ns) + i128::from(prev.uncertainty_ns) + new_half_rtt;
            let delta = (i128::from(phone_minus_host_ns) - i128::from(prev.phone_minus_host_ns)).abs();
            if delta > allowed {
                self.samples.clear();
                self.invalidated = Some(UnknownReason::ClockJump);
                return Err(SyncReject::ClockJump);
            }
        }

        while self.samples.len() >= self.cfg.max_sync_samples {
            self.samples.pop_front();
        }
        self.samples.push_back(SyncSample { host_receive_ns, phone_minus_host_ns, network_rtt_ns });
        self.invalidated = None;
        self.clock_estimate(host_receive_ns).map_err(|_| SyncReject::NonMonotonic)
    }

    /// Best fresh clock estimate at `now_ns`: lowest total uncertainty (`half_rtt + drift`),
    /// breaking ties in favour of the most recent sample.
    pub fn clock_estimate(&self, now_ns: i64) -> Result<ClockEstimate, UnknownReason> {
        if let Some(reason) = self.invalidated {
            return Err(reason);
        }
        let Some(latest) = self.samples.back() else {
            return Err(UnknownReason::NoSync);
        };
        if now_ns < latest.host_receive_ns {
            return Err(UnknownReason::ClockJump);
        }
        let mut best: Option<ClockEstimate> = None;
        for &sample in &self.samples {
            let Some(est) = self.sample_estimate(sample, now_ns) else {
                continue;
            };
            let better = match best {
                None => true,
                Some(cur) => {
                    est.uncertainty_ns < cur.uncertainty_ns
                        || (est.uncertainty_ns == cur.uncertainty_ns
                            && est.sample_host_ns >= cur.sample_host_ns)
                }
            };
            if better {
                best = Some(est);
            }
        }
        best.ok_or(UnknownReason::StaleSync)
    }

    /// Sender/depay side association: `(ssrc, rtp_timestamp) -> pts_ns`.
    pub fn record_rtp_pts(&mut self, key: RtpKey, pts_ns: u64) {
        self.rtp_to_pts.insert(key, pts_ns);
        self.pts_to_rtp.insert(pts_ns, key);
    }

    /// `record_rtp_pts` for a packet at the depayloader; the picture's first one is its arrival.
    pub fn record_rtp_arrival(&mut self, key: RtpKey, pts_ns: u64, host_arrival_ns: i64) {
        self.record_rtp_pts(key, pts_ns);
        if self.arrivals.get(&key).is_none() {
            self.arrivals.insert(key, host_arrival_ns);
        }
    }

    /// Forgets the latency split so far.
    pub fn restart_split(&mut self) {
        self.split = LatencySplit::new();
    }

    /// The latency split of every picture measured since `restart_split`.
    pub fn latency_summary(&self) -> LatencySummary {
        let spread = &self.split.sync_uncertainty;
        LatencySummary {
            capture_to_encoder: self.split.capture_to_encoder.summary(),
            encoder_to_arrival: self.split.encoder_to_arrival.summary(),
            arrival_to_decoded: self.split.arrival_to_decoded.summary(),
            sync_uncertainty_ms: spread.percentile(50).zip(spread.percentile(95)),
        }
    }

    /// Receiver/decode side association: `pts_ns -> (ssrc, rtp_timestamp)`.
    pub fn record_decoded_pts(&mut self, pts_ns: u64, key: RtpKey) {
        self.pts_to_rtp.insert(pts_ns, key);
        self.rtp_to_pts.insert(key, pts_ns);
    }

    fn resolve_key_for_pts(&self, pts_ns: u64) -> Result<RtpKey, UnknownReason> {
        let key = match self.pts_to_rtp.get(&pts_ns) {
            Some(Entry::Unique(k)) => k,
            Some(Entry::Ambiguous) => return Err(UnknownReason::AmbiguousMapping),
            None => return Err(UnknownReason::MissingRtpMapping),
        };
        match self.rtp_to_pts.get(&key) {
            Some(Entry::Unique(p)) if p == pts_ns => Ok(key),
            Some(_) => Err(UnknownReason::AmbiguousMapping),
            None => Err(UnknownReason::MissingRtpMapping),
        }
    }

    fn resolve_pts_for_key(&self, key: RtpKey) -> Result<u64, UnknownReason> {
        let pts_ns = match self.rtp_to_pts.get(&key) {
            Some(Entry::Unique(p)) => p,
            Some(Entry::Ambiguous) => return Err(UnknownReason::AmbiguousMapping),
            None => return Err(UnknownReason::MissingRtpMapping),
        };
        match self.pts_to_rtp.get(&pts_ns) {
            Some(Entry::Unique(k)) if k == key => Ok(pts_ns),
            Some(_) => Err(UnknownReason::AmbiguousMapping),
            None => Err(UnknownReason::MissingRtpMapping),
        }
    }

    /// Evaluates one `FrameTime` against clock sync, exposure, timebase, and plausible age.
    pub fn evaluate_frame_time(&self, ft: &FrameTime, host_ready_ns: i64, now_ns: i64) -> TimingDetail {
        match mid_exposure(ft) {
            Ok(capture_ns) => self.map_capture(capture_ns, host_ready_ns, now_ns, false),
            Err(reason) => TimingDetail::Unknown(reason),
        }
    }

    /// Times a picture whose `frame_time` is still on its way.
    fn evaluate_by_reference(&self, key: RtpKey, host_ready_ns: i64) -> TimingDetail {
        let capture_ns = self.reference.filter(|r| r.key.ssrc == key.ssrc).and_then(|r| {
            let apart_ns = i64::from(rtp_ts_diff(key.rtp_timestamp, r.key.rtp_timestamp)) * 100_000 / 9;
            (apart_ns.abs() <= self.cfg.max_sync_age_ns).then(|| r.capture_ns + i128::from(apart_ns))
        });
        match capture_ns {
            Some(capture_ns) => self.map_capture(capture_ns, host_ready_ns, host_ready_ns, true),
            None => TimingDetail::Unknown(UnknownReason::MissingMetadata),
        }
    }

    /// Maps a mid-exposure on the phone's clock to the host clock.
    fn map_capture(
        &self,
        capture_ns: i128,
        host_ready_ns: i64,
        now_ns: i64,
        by_reference: bool,
    ) -> TimingDetail {
        let sync = match self.clock_estimate(now_ns) {
            Ok(est) => est,
            Err(reason) => return TimingDetail::Unknown(reason),
        };
        let host_capture_i128 = capture_ns - i128::from(sync.phone_minus_host_ns);
        let Ok(host_capture_ns) = i64::try_from(host_capture_i128) else {
            return TimingDetail::Unknown(UnknownReason::ImpossibleAge);
        };
        let age_i128 = i128::from(host_ready_ns) - host_capture_i128;
        if age_i128 < -i128::from(sync.uncertainty_ns) || age_i128 > i128::from(self.cfg.max_capture_age_ns) {
            return TimingDetail::Unknown(UnknownReason::ImpossibleAge);
        }
        let Ok(result_age_ns) = i64::try_from(age_i128) else {
            return TimingDetail::Unknown(UnknownReason::ImpossibleAge);
        };
        TimingDetail::Mapped(MappedTiming {
            host_capture_ns,
            result_age_ns,
            uncertainty_ns: sync.uncertainty_ns,
            rolling_shutter: true,
            by_reference,
        })
    }

    /// Samples the parts that need the phone's `frame_time`, once per picture.
    fn sample_phone_parts(&mut self, key: RtpKey, ft: &FrameTime, now_ns: i64) {
        if ft.timebase == SensorTimebase::Realtime {
            if let Some(exposure_ns) = ft.exposure_ns.filter(|&e| e > 0) {
                let capture_ns = ft.sensor_ns.saturating_add(exposure_ns / 2);
                self.split.capture_to_encoder.add(ft.encoder_output_ns.saturating_sub(capture_ns), 0);
            }
        }
        // `encoder_output_ns` is on the clock of the pongs whatever the sensor's timebase is.
        if let (Some(Entry::Unique(arrival_ns)), Ok(sync)) =
            (self.arrivals.get(&key), self.clock_estimate(now_ns))
        {
            // The clocks may have drifted between the pong and the arrival, whichever came first.
            let apart_ns = now_ns.saturating_sub(arrival_ns.min(sync.sample_host_ns));
            let uncertainty_ns = sync.half_rtt_ns.saturating_add(self.drift_bound_ns(apart_ns));
            let arrival_phone_ns = arrival_ns.saturating_add(sync.phone_minus_host_ns);
            let transit_ns = arrival_phone_ns.saturating_sub(ft.encoder_output_ns);
            if self.split.encoder_to_arrival.add(transit_ns, uncertainty_ns) {
                self.split.sync_uncertainty.add(uncertainty_ns);
            }
        }
    }

    fn make_join(
        &mut self,
        key: RtpKey,
        frame: DecodedFrame,
        ft_entry: Entry<FrameTime>,
        now_ns: i64,
    ) -> TimingJoin {
        let (capture_seq, detail) = match ft_entry {
            Entry::Ambiguous => (None, TimingDetail::Unknown(UnknownReason::AmbiguousMapping)),
            Entry::Unique(ft) => {
                let detail = self.evaluate_frame_time(&ft, frame.host_ready_ns, now_ns);
                let newest = self.reference.is_none_or(|r| {
                    r.key.ssrc != key.ssrc || rtp_ts_cmp(key.rtp_timestamp, r.key.rtp_timestamp).is_gt()
                });
                if let (TimingDetail::Mapped(_), Ok(capture_ns), true) = (detail, mid_exposure(&ft), newest) {
                    self.reference = Some(Reference { key, capture_ns });
                }
                (Some(ft.capture_seq), detail)
            }
        };
        TimingJoin { key: Some(key), pts_ns: frame.pts_ns, capture_seq, label: detail.label(), detail }
    }

    /// Records a decoded frame by its buffer PTS. Joins immediately if matching
    /// `frame_time` metadata already arrived; otherwise the reference times it, or it is
    /// `MissingMetadata`.
    pub fn record_decoded_frame(&mut self, pts_ns: u64, host_ready_ns: i64) -> TimingJoin {
        let key = match self.resolve_key_for_pts(pts_ns) {
            Ok(k) => k,
            Err(reason) => {
                let detail = TimingDetail::Unknown(reason);
                return TimingJoin { key: None, pts_ns, capture_seq: None, label: detail.label(), detail };
            }
        };
        let frame = DecodedFrame { pts_ns, host_ready_ns };
        if self.decoded_by_key.get(&key).is_none() {
            if let Some(Entry::Unique(arrival_ns)) = self.arrivals.get(&key) {
                self.split.arrival_to_decoded.add(host_ready_ns.saturating_sub(arrival_ns), 0);
            }
            if let Some(Entry::Unique(ft)) = self.frame_times.get(&key) {
                self.sample_phone_parts(key, &ft, host_ready_ns);
            }
        }
        match self.decoded_by_key.insert(key, frame) {
            Entry::Ambiguous => {
                let detail = TimingDetail::Unknown(UnknownReason::AmbiguousMapping);
                return TimingJoin {
                    key: Some(key),
                    pts_ns,
                    capture_seq: None,
                    label: detail.label(),
                    detail,
                };
            }
            Entry::Unique(_) => {}
        }
        match self.frame_times.get(&key) {
            Some(ft_entry) => self.make_join(key, frame, ft_entry, host_ready_ns),
            None => {
                let detail = self.evaluate_by_reference(key, host_ready_ns);
                TimingJoin { key: Some(key), pts_ns, capture_seq: None, label: detail.label(), detail }
            }
        }
    }

    /// Records a (possibly late) `frame_time` message keyed strictly by `(ssrc, rtp_timestamp)`.
    /// Returns `Some(TimingJoin)` when a matching decoded frame is already known.
    pub fn record_frame_time(&mut self, ft: FrameTime, now_ns: i64) -> Option<TimingJoin> {
        let key = RtpKey { ssrc: ft.ssrc, rtp_timestamp: ft.rtp_timestamp };
        if self.frame_times.get(&key).is_none()
            && matches!(self.decoded_by_key.get(&key), Some(Entry::Unique(_)))
        {
            self.sample_phone_parts(key, &ft, now_ns);
        }
        let ft_entry = self.frame_times.insert(key, ft);
        let decoded = self.decoded_by_key.get(&key)?;
        match decoded {
            Entry::Ambiguous => {
                let detail = TimingDetail::Unknown(UnknownReason::AmbiguousMapping);
                Some(TimingJoin {
                    key: Some(key),
                    pts_ns: 0,
                    capture_seq: None,
                    label: detail.label(),
                    detail,
                })
            }
            Entry::Unique(frame) => match self.resolve_pts_for_key(key) {
                Ok(pts_ns) if pts_ns == frame.pts_ns => Some(self.make_join(key, frame, ft_entry, now_ns)),
                Ok(_) => {
                    let detail = TimingDetail::Unknown(UnknownReason::AmbiguousMapping);
                    Some(TimingJoin {
                        key: Some(key),
                        pts_ns: frame.pts_ns,
                        capture_seq: None,
                        label: detail.label(),
                        detail,
                    })
                }
                Err(reason) => {
                    let detail = TimingDetail::Unknown(reason);
                    Some(TimingJoin {
                        key: Some(key),
                        pts_ns: frame.pts_ns,
                        capture_seq: None,
                        label: detail.label(),
                        detail,
                    })
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;
    const S: i64 = 1_000_000_000;
    const OFFSET: i64 = 500 * S;

    fn pong(
        est: &mut TimingEstimator,
        h0: i64,
        one_way_up: i64,
        proc_ns: i64,
        one_way_down: i64,
        offset: i64,
    ) -> Result<ClockEstimate, SyncReject> {
        let p1 = h0 + one_way_up + offset;
        let p2 = p1 + proc_ns;
        let h3 = h0 + one_way_up + proc_ns + one_way_down;
        est.record_pong(h0, p1, p2, h3)
    }

    fn ft(
        ssrc: u32,
        rtp_timestamp: u32,
        capture_seq: u64,
        sensor_host_ns: i64,
        exposure_ns: Option<i64>,
        timebase: SensorTimebase,
    ) -> FrameTime {
        FrameTime {
            ssrc,
            rtp_timestamp,
            capture_seq,
            sensor_ns: sensor_host_ns + OFFSET,
            exposure_ns,
            encoder_output_ns: sensor_host_ns + OFFSET + 10 * MS,
            timebase,
        }
    }

    #[test]
    fn offset_recovery_prefers_recent_low_rtt_and_includes_drift() {
        let mut est = TimingEstimator::new(TimingConfig::default());
        let h0 = 10 * S;
        // High-RTT sample (20 ms RTT, asymmetric jitter).
        let hi = pong(&mut est, h0, 18 * MS, MS, 2 * MS, OFFSET).unwrap();
        assert_eq!(hi.network_rtt_ns, 20 * MS);
        assert_eq!(hi.half_rtt_ns, 10 * MS);
        assert_eq!(hi.phone_minus_host_ns, OFFSET + 8 * MS);

        // Low-RTT symmetric sample (4 ms RTT) at h0 + 100 ms.
        let lo = pong(&mut est, h0 + 100 * MS, 2 * MS, MS, 2 * MS, OFFSET).unwrap();
        assert_eq!(lo.phone_minus_host_ns, OFFSET);
        assert_eq!(lo.half_rtt_ns, 2 * MS);
        assert_eq!(lo.drift_bound_ns, 0);

        // 2 seconds later, crystal drift at 200 ppm adds 0.4 ms uncertainty.
        let later = est.clock_estimate(h0 + 100 * MS + 5 * MS + 2 * S).unwrap();
        assert_eq!(later.phone_minus_host_ns, OFFSET);
        assert_eq!(later.half_rtt_ns, 2 * MS);
        assert_eq!(later.drift_bound_ns, 400_000);
        assert_eq!(later.uncertainty_ns, 2 * MS + 400_000);
    }

    #[test]
    fn negative_bogus_rtt_and_non_monotonic_pongs_are_rejected() {
        let mut est = TimingEstimator::new(TimingConfig::default());
        assert_eq!(est.record_pong(100, 1000, 1200, 150), Err(SyncReject::NegativeRtt));
        assert_eq!(est.record_pong(200, 1000, 1000, 100), Err(SyncReject::NonMonotonic));
        assert_eq!(est.record_pong(100, 1000, 900, 200), Err(SyncReject::NonMonotonic));
        assert_eq!(est.record_pong(100, 1000, 1000, 100 + 250 * MS), Err(SyncReject::ExcessiveRtt));
        assert_eq!(est.clock_estimate(100 + 250 * MS), Err(UnknownReason::NoSync));
    }

    #[test]
    fn clock_jump_and_stale_sync_invalidate_estimate() {
        let cfg = TimingConfig { max_sync_age_ns: 2 * S, ..TimingConfig::default() };
        let mut est = TimingEstimator::new(cfg);
        let h0 = 10 * S;
        pong(&mut est, h0, 2 * MS, MS, 2 * MS, OFFSET).unwrap();
        assert!(est.clock_estimate(h0 + 500 * MS).is_ok());

        // Stale after max_sync_age_ns.
        assert_eq!(est.clock_estimate(h0 + 5 * MS + 2 * S + 1), Err(UnknownReason::StaleSync));

        // Fresh sample with a 100 ms offset jump invalidates sync.
        assert_eq!(
            pong(&mut est, h0 + 500 * MS, 2 * MS, MS, 2 * MS, OFFSET + 100 * MS),
            Err(SyncReject::ClockJump)
        );
        assert_eq!(est.clock_estimate(h0 + 505 * MS), Err(UnknownReason::ClockJump));
    }

    #[test]
    fn rtp_timestamp_wrap_ordering() {
        let before = u32::MAX - 1500;
        let after = 1500;
        assert_eq!(rtp_ts_diff(after, before), 3001);
        assert_eq!(rtp_ts_cmp(after, before), Ordering::Greater);
        assert_eq!(rtp_ts_cmp(before, after), Ordering::Less);
        assert_eq!(rtp_ts_cmp(after, after), Ordering::Equal);
    }

    #[test]
    fn late_frame_time_join_uses_midpoint_and_never_matches_by_arrival_order() {
        let mut est = TimingEstimator::new(TimingConfig::default());
        let h0 = 10 * S;
        pong(&mut est, h0, 2 * MS, MS, 2 * MS, OFFSET).unwrap();

        let k1 = RtpKey { ssrc: 7, rtp_timestamp: u32::MAX - 100 };
        let k2 = RtpKey { ssrc: 7, rtp_timestamp: 2899 }; // wrapped +3000 ticks
        est.record_rtp_pts(k1, 1_000);
        est.record_rtp_pts(k2, 2_000);

        let j1 = est.record_decoded_frame(1_000, h0 + 40 * MS);
        let j2 = est.record_decoded_frame(2_000, h0 + 73 * MS);
        assert_eq!(j1.label, TimingLabel::Unknown);
        assert_eq!(j1.detail, TimingDetail::Unknown(UnknownReason::MissingMetadata));
        assert_eq!(j2.label, TimingLabel::Unknown);

        // Metadata for frame 2 arrives FIRST; must join k2 (pts 2000), never k1!
        let m2 = est
            .record_frame_time(
                ft(7, k2.rtp_timestamp, 2, h0 + 50 * MS, Some(8 * MS), SensorTimebase::Realtime),
                h0 + 80 * MS,
            )
            .unwrap();
        assert_eq!(m2.key, Some(k2));
        assert_eq!(m2.pts_ns, 2_000);
        assert_eq!(m2.capture_seq, Some(2));
        assert_eq!(m2.label, TimingLabel::Mapped);
        let TimingDetail::Mapped(t2) = m2.detail else { panic!("expected mapped") };
        assert_eq!(t2.host_capture_ns, h0 + 54 * MS);
        assert_eq!(t2.result_age_ns, 19 * MS);
        assert!(t2.rolling_shutter);
        assert!(t2.uncertainty_ns >= 2 * MS);

        // Metadata for frame 1 arrives later; joins k1.
        let m1 = est
            .record_frame_time(
                ft(7, k1.rtp_timestamp, 1, h0 + 16 * MS, Some(4 * MS), SensorTimebase::Realtime),
                h0 + 85 * MS,
            )
            .unwrap();
        assert_eq!(m1.key, Some(k1));
        assert_eq!(m1.pts_ns, 1_000);
        let TimingDetail::Mapped(t1) = m1.detail else { panic!("expected mapped") };
        assert_eq!(t1.host_capture_ns, h0 + 18 * MS);
        assert_eq!(t1.result_age_ns, 22 * MS);
    }

    #[test]
    fn metadata_arriving_before_decode_still_joins_by_key() {
        let mut est = TimingEstimator::new(TimingConfig::default());
        let h0 = 10 * S;
        pong(&mut est, h0, 2 * MS, MS, 2 * MS, OFFSET).unwrap();

        let k = RtpKey { ssrc: 9, rtp_timestamp: 42_000 };
        assert!(est
            .record_frame_time(
                ft(9, 42_000, 10, h0 + 10 * MS, Some(6 * MS), SensorTimebase::Realtime),
                h0 + 18 * MS,
            )
            .is_none());
        est.record_decoded_pts(9_999, k);
        let join = est.record_decoded_frame(9_999, h0 + 30 * MS);
        assert_eq!(join.label, TimingLabel::Mapped);
        assert_eq!(join.capture_seq, Some(10));
        let TimingDetail::Mapped(m) = join.detail else { panic!("expected mapped") };
        assert_eq!(m.host_capture_ns, h0 + 13 * MS);
        assert_eq!(m.result_age_ns, 17 * MS);
    }

    #[test]
    fn unknown_timebase_missing_exposure_and_impossible_age_stay_unknown() {
        let mut est = TimingEstimator::new(TimingConfig::default());
        let h0 = 10 * S;
        pong(&mut est, h0, 2 * MS, MS, 2 * MS, OFFSET).unwrap();

        let k = RtpKey { ssrc: 1, rtp_timestamp: 90_000 };
        est.record_rtp_pts(k, 5_000);
        est.record_decoded_frame(5_000, h0 + 50 * MS);

        assert_eq!(
            est.evaluate_frame_time(
                &ft(1, 90_000, 1, h0 + 30 * MS, Some(4 * MS), SensorTimebase::Unknown),
                h0 + 50 * MS,
                h0 + 55 * MS
            ),
            TimingDetail::Unknown(UnknownReason::UnknownTimebase)
        );
        assert_eq!(
            est.evaluate_frame_time(
                &ft(1, 90_000, 1, h0 + 30 * MS, None, SensorTimebase::Realtime),
                h0 + 50 * MS,
                h0 + 55 * MS
            ),
            TimingDetail::Unknown(UnknownReason::UnknownExposure)
        );
        // Capture in the future beyond uncertainty.
        assert_eq!(
            est.evaluate_frame_time(
                &ft(1, 90_000, 1, h0 + 80 * MS, Some(4 * MS), SensorTimebase::Realtime),
                h0 + 50 * MS,
                h0 + 55 * MS
            ),
            TimingDetail::Unknown(UnknownReason::ImpossibleAge)
        );
        // Capture older than max_capture_age_ns.
        assert_eq!(
            est.evaluate_frame_time(
                &ft(1, 90_000, 1, h0 - 3 * S, Some(4 * MS), SensorTimebase::Realtime),
                h0 + 50 * MS,
                h0 + 55 * MS
            ),
            TimingDetail::Unknown(UnknownReason::ImpossibleAge)
        );
    }

    #[test]
    fn ambiguous_mapping_and_capacity_eviction_and_reset() {
        let cfg = TimingConfig { map_capacity: 2, ..TimingConfig::default() };
        let mut est = TimingEstimator::new(cfg);
        let h0 = 10 * S;
        pong(&mut est, h0, 2 * MS, MS, 2 * MS, OFFSET).unwrap();

        let k1 = RtpKey { ssrc: 1, rtp_timestamp: 100 };
        let k2 = RtpKey { ssrc: 1, rtp_timestamp: 200 };
        // Same key, identical PTS is idempotent (fragmented AU).
        est.record_rtp_pts(k1, 10);
        est.record_rtp_pts(k1, 10);
        assert_eq!(
            est.record_decoded_frame(10, h0 + 20 * MS).detail,
            TimingDetail::Unknown(UnknownReason::MissingMetadata)
        );

        // Conflicting key for same PTS marks ambiguous.
        est.record_rtp_pts(k2, 10);
        assert_eq!(
            est.record_decoded_frame(10, h0 + 20 * MS).detail,
            TimingDetail::Unknown(UnknownReason::AmbiguousMapping)
        );

        // Conflicting frame_time for same RTP key marks ambiguous.
        let k0 = RtpKey { ssrc: 1, rtp_timestamp: 50 };
        est.record_rtp_pts(k0, 5);
        assert_eq!(
            est.record_decoded_frame(5, h0 + 20 * MS).detail,
            TimingDetail::Unknown(UnknownReason::MissingMetadata)
        );
        let first = est
            .record_frame_time(
                ft(1, 50, 1, h0 + 10 * MS, Some(4 * MS), SensorTimebase::Realtime),
                h0 + 25 * MS,
            )
            .unwrap();
        assert_eq!(first.label, TimingLabel::Mapped);
        let conflict = est
            .record_frame_time(
                ft(1, 50, 2, h0 + 11 * MS, Some(4 * MS), SensorTimebase::Realtime),
                h0 + 26 * MS,
            )
            .unwrap();
        assert_eq!(conflict.detail, TimingDetail::Unknown(UnknownReason::AmbiguousMapping));

        // Reset clears maps and clock sync.
        est.reset();
        assert_eq!(est.clock_estimate(h0 + 25 * MS), Err(UnknownReason::NoSync));
        assert_eq!(
            est.record_decoded_frame(10, h0 + 25 * MS).detail,
            TimingDetail::Unknown(UnknownReason::MissingRtpMapping)
        );

        // Bounded capacity evicts oldest entry.
        let k3 = RtpKey { ssrc: 1, rtp_timestamp: 300 };
        let k4 = RtpKey { ssrc: 1, rtp_timestamp: 400 };
        let k5 = RtpKey { ssrc: 1, rtp_timestamp: 500 };
        est.record_rtp_pts(k3, 30);
        est.record_rtp_pts(k4, 40);
        est.record_rtp_pts(k5, 50);
        assert_eq!(
            est.record_decoded_frame(30, h0 + 25 * MS).detail,
            TimingDetail::Unknown(UnknownReason::MissingRtpMapping)
        );
        assert_eq!(
            est.record_decoded_frame(50, h0 + 25 * MS).detail,
            TimingDetail::Unknown(UnknownReason::MissingMetadata)
        );
    }

    /// Pictures 0 to 299 of a phone at 60 pictures per second, 30 ms after their capture, with the
    /// `frame_time` `late_ns` after the picture. Returns the true capture time of each and its timing
    /// when it was decoded.
    fn decoded_before_their_metadata(first_rtp: u32, late_ns: i64) -> Vec<(i64, TimingDetail)> {
        let mut est = TimingEstimator::new(TimingConfig::default());
        let mut on_the_way = VecDeque::new();
        let mut seen = Vec::new();
        for i in 0..300u32 {
            let capture = 10 * S + i64::from(i) * 1_000_000_000 / 60;
            let decoded = capture + 30 * MS;
            if i % 12 == 0 {
                // The way back takes longer, which puts the clock off by 0.25 ms.
                pong(&mut est, capture, MS, 0, MS + MS / 2, OFFSET).unwrap();
            }
            while on_the_way.front().is_some_and(|&(due, _)| due <= decoded) {
                let (due, time) = on_the_way.pop_front().unwrap();
                let TimingDetail::Mapped(m) = est.record_frame_time(time, due).unwrap().detail else {
                    panic!("its own frame_time maps a picture as ever")
                };
                assert!(!m.by_reference);
            }
            let k = RtpKey { ssrc: 7, rtp_timestamp: first_rtp.wrapping_add(i * 1500) };
            est.record_rtp_arrival(k, u64::from(i), capture + 25 * MS);
            let join = est.record_decoded_frame(u64::from(i), decoded);
            seen.push((capture, join.detail));
            let start = capture - 4 * MS;
            let time = ft(7, k.rtp_timestamp, i.into(), start, Some(8 * MS), SensorTimebase::Realtime);
            on_the_way.push_back((decoded + late_ns, time));
        }
        seen
    }

    #[test]
    fn a_picture_decoded_before_its_frame_time_is_mapped_by_its_rtp_distance() {
        // The second start wraps after 20 pictures. After 40 ms the metadata is three pictures late.
        for (first_rtp, late_ns, unmapped) in [(5_000, 5 * MS, 1), (u32::MAX - 30_000, 40 * MS, 3)] {
            let seen = decoded_before_their_metadata(first_rtp, late_ns);
            let (first, rest) = seen.split_at(unmapped);
            for (_, detail) in first {
                assert_eq!(*detail, TimingDetail::Unknown(UnknownReason::MissingMetadata));
            }
            let mut last: Option<(i64, i64)> = None;
            for &(capture, detail) in rest {
                let TimingDetail::Mapped(m) = detail else { panic!("{detail:?}") };
                assert!(m.by_reference);
                assert!((m.host_capture_ns - capture).abs() < MS, "{} ns off", m.host_capture_ns - capture);
                assert_eq!(m.result_age_ns, capture + 30 * MS - m.host_capture_ns);
                if let Some((last_capture, last_host)) = last {
                    let distance = m.host_capture_ns - last_host;
                    assert!((distance - (capture - last_capture)).abs() < 20_000, "{distance} ns apart");
                }
                last = Some((capture, m.host_capture_ns));
            }
        }
    }

    /// Clock sync at 10 s, and a picture of SSRC 1 captured at 10 s with RTP time 90000 and this
    /// `frame_time`.
    fn after_one_picture(exposure_ns: Option<i64>, timebase: SensorTimebase) -> TimingEstimator {
        let mut est = TimingEstimator::new(TimingConfig::default());
        pong(&mut est, 10 * S, MS, 0, MS, OFFSET).unwrap();
        decode(&mut est, 1, 90_000, 10 * S + 30 * MS);
        let start = 10 * S - 4 * MS;
        est.record_frame_time(ft(1, 90_000, 1, start, exposure_ns, timebase), 10 * S + 35 * MS).unwrap();
        est
    }

    fn decode(est: &mut TimingEstimator, ssrc: u32, rtp_timestamp: u32, at: i64) -> TimingDetail {
        let pts_ns = u64::from(ssrc) << 32 | u64::from(rtp_timestamp);
        est.record_rtp_pts(RtpKey { ssrc, rtp_timestamp }, pts_ns);
        est.record_decoded_frame(pts_ns, at).detail
    }

    fn capture_of(detail: TimingDetail) -> i64 {
        let TimingDetail::Mapped(m) = detail else { panic!("{detail:?}") };
        m.host_capture_ns
    }

    #[test]
    fn a_picture_older_than_the_reference_is_mapped_and_does_not_replace_it() {
        let mut est = after_one_picture(Some(8 * MS), SensorTimebase::Realtime);
        assert_eq!(capture_of(decode(&mut est, 1, 87_300, 10 * S + 40 * MS)), 10 * S - 30 * MS);
        // Its own metadata says 1 ms later, because it was exposed for 2 ms longer.
        let own = ft(1, 87_300, 0, 10 * S - 34 * MS, Some(10 * MS), SensorTimebase::Realtime);
        let join = est.record_frame_time(own, 10 * S + 45 * MS).unwrap();
        assert_eq!(capture_of(join.detail), 10 * S - 29 * MS);
        assert_eq!(capture_of(decode(&mut est, 1, 92_700, 10 * S + 60 * MS)), 10 * S + 30 * MS);
    }

    #[test]
    fn a_reference_counts_only_for_its_own_ssrc() {
        let mut est = after_one_picture(Some(8 * MS), SensorTimebase::Realtime);
        let missing = TimingDetail::Unknown(UnknownReason::MissingMetadata);
        assert_eq!(decode(&mut est, 2, 500, 10 * S + 60 * MS), missing);
        let own = ft(2, 500, 2, 10 * S + 26 * MS, Some(8 * MS), SensorTimebase::Realtime);
        est.record_frame_time(own, 10 * S + 65 * MS).unwrap();
        assert_eq!(capture_of(decode(&mut est, 2, 3_200, 10 * S + 90 * MS)), 10 * S + 60 * MS);
        assert_eq!(decode(&mut est, 1, 95_400, 10 * S + 95 * MS), missing);
    }

    #[test]
    fn without_a_timebase_or_an_exposure_there_is_no_reference() {
        for (exposure_ns, timebase) in
            [(None, SensorTimebase::Realtime), (Some(8 * MS), SensorTimebase::Unknown)]
        {
            let mut est = after_one_picture(exposure_ns, timebase);
            let next = decode(&mut est, 1, 91_500, 10 * S + 50 * MS);
            assert_eq!(next, TimingDetail::Unknown(UnknownReason::MissingMetadata));
        }
    }

    #[test]
    fn a_reset_forgets_the_reference() {
        for reset in [TimingEstimator::reset, TimingEstimator::reset_frames] {
            let mut est = after_one_picture(Some(8 * MS), SensorTimebase::Realtime);
            reset(&mut est);
            pong(&mut est, 10 * S + 40 * MS, MS, 0, MS, OFFSET).unwrap();
            let next = decode(&mut est, 1, 91_500, 10 * S + 50 * MS);
            assert_eq!(next, TimingDetail::Unknown(UnknownReason::MissingMetadata));
        }
    }

    #[test]
    fn a_reference_lasts_no_longer_than_a_clock_estimate() {
        let mut est = after_one_picture(Some(8 * MS), SensorTimebase::Realtime);
        let synced = 10 * S + 2 * MS;
        // 4.98 s and 5.01 s after the reference.
        let (usable, too_far) = (90_000 + 448_200, 90_000 + 450_900);
        assert_eq!(capture_of(decode(&mut est, 1, usable, synced + 5 * S)), 14 * S + 980 * MS);
        assert_eq!(
            decode(&mut est, 1, usable + 1, synced + 5 * S + 1),
            TimingDetail::Unknown(UnknownReason::StaleSync)
        );
        pong(&mut est, 15 * S + 10 * MS, MS, 0, MS, OFFSET).unwrap();
        assert_eq!(
            decode(&mut est, 1, too_far, 15 * S + 40 * MS),
            TimingDetail::Unknown(UnknownReason::MissingMetadata)
        );
    }

    #[test]
    fn a_picture_mapped_by_a_reference_must_have_a_plausible_age() {
        let mut est = after_one_picture(Some(8 * MS), SensorTimebase::Realtime);
        let impossible = TimingDetail::Unknown(UnknownReason::ImpossibleAge);
        // Captured at 10.5 s: half the round trip of 2 ms too early, and 2 s later.
        assert_eq!(decode(&mut est, 1, 135_000, 10 * S + 498 * MS), impossible);
        assert_eq!(capture_of(decode(&mut est, 1, 135_001, 10 * S + 499 * MS + MS / 2)) / MS, 10_500);
        assert_eq!(decode(&mut est, 1, 135_002, 12 * S + 501 * MS), impossible);
    }

    #[test]
    fn only_growth_of_one_streams_counter_is_loss() {
        let mut q = InboundQuality::default();
        q.record(1, 40, 0.0005);
        assert_eq!((q.lost_packets(), q.jitter_ns()), (0, 500_000), "counting starts at the first sample");
        q.record(1, 43, 0.002);
        assert_eq!((q.lost_packets(), q.jitter_ns()), (3, 2 * MS));
        q.record(2, 900, 0.0);
        assert_eq!(q.lost_packets(), 3, "another stream has its own counter");
        q.record(2, 901, 0.0);
        assert_eq!(q.lost_packets(), 4);
        q.record(2, -1, 0.0);
        q.record(2, 2, 0.03);
        assert_eq!(q.lost_packets(), 7, "a counter that starts again goes on from there");
        q.restart();
        assert_eq!((q.lost_packets(), q.jitter_ns()), (7, 0));
        q.record(2, 500, 0.0);
        assert_eq!(q.lost_packets(), 7, "a mode change may jump the counter");
    }

    #[test]
    fn decode_queue_age_is_the_median_decode_or_the_oldest_wait() {
        let mut q = DecodeQueue::default();
        assert_eq!(q.take_age_ns(0), 0);
        let decode = |q: &mut DecodeQueue, first: u64, times_ms: &[i64]| {
            for (pts, ms) in (first..).zip(times_ms) {
                let now = pts as i64 * 50 * MS;
                q.entered(pts, now);
                q.left(pts, now + ms * MS);
            }
        };
        let mut one_late = [4; 31];
        one_late[17] = 40;
        decode(&mut q, 0, &one_late);
        assert_eq!(q.take_age_ns(2 * S), 4 * MS, "one late picture is not a queue");
        assert_eq!(q.take_age_ns(2 * S), 0, "each report covers only the time since the last one");
        decode(&mut q, 40, &[4, 40]);
        assert_eq!(q.take_age_ns(3 * S), 4 * MS);
        decode(&mut q, 60, &[40; 10]);
        assert_eq!(q.take_age_ns(4 * S), 40 * MS, "the decoder is too slow");

        decode(&mut q, 80, &[4; 10]);
        q.entered(90, 4_500 * MS);
        q.entered(91, 4_533 * MS);
        assert_eq!(q.take_age_ns(4_700 * MS), 200 * MS, "90 is still inside");

        // No report leaves before the media connection is verified.
        decode(&mut q, 100, &[4; 1000]);
        assert_eq!(q.finished.len(), 64);
    }

    #[test]
    fn a_dropped_access_unit_does_not_stay_the_oldest() {
        let mut q = DecodeQueue::default();
        // 1 never comes out. Nothing is reordered, so 2 coming out proves that it was dropped.
        q.entered(1, 0);
        q.entered(2, 33 * MS);
        q.left(2, 35 * MS);
        assert_eq!(q.take_age_ns(500 * MS), 2 * MS);
        // The last one before a silence never comes out either.
        q.entered(3, S);
        assert_eq!(q.take_age_ns(S + 20 * MS), 20 * MS);
        assert_eq!(q.take_age_ns(2 * S + 1), 0);
        assert_eq!(q.take_age_ns(9 * S), 0);
        // A loss ends the reference chain; what is inside will not be waited for.
        q.entered(4, 10 * S);
        q.clear();
        assert_eq!(q.take_age_ns(10 * S + 50 * MS), 0);
        // A decoder that swallows everything.
        for i in 0..1000 {
            q.entered(100 + i, 11 * S + i as i64 * MS);
        }
        assert_eq!(q.len(), 16);
    }

    #[test]
    fn the_first_picture_of_a_new_format_is_not_queueing() {
        let mut q = DecodeQueue::default();
        q.starting();
        q.entered(1, 0);
        assert_eq!(q.take_age_ns(200 * MS), 0);
        q.left(1, 300 * MS);
        q.entered(2, 310 * MS);
        q.left(2, 312 * MS);
        assert_eq!(q.take_age_ns(320 * MS), 2 * MS);
    }

    #[test]
    fn spread_reports_the_nearest_rank_to_a_tenth_of_a_millisecond() {
        let mut s = Spread::new();
        assert_eq!(s.percentile(50), None);
        for i in (1..=100).rev() {
            s.add(i * MS);
        }
        assert_eq!((s.percentile(50), s.percentile(95)), (Some(50.0), Some(95.0)));
        let mut s = Spread::new();
        for ns in [-120_000, -40_000, 40_000, 1_449_000, i64::MAX] {
            s.add(ns);
        }
        let all = [1, 21, 41, 61, 81].map(|p| s.percentile(p).unwrap());
        assert_eq!(all, [-0.1, 0.0, 0.0, 1.4, 2000.0]);
    }

    /// Exact nearest-rank percentile of `v` in milliseconds.
    fn exact(v: &[i64], percent: usize) -> f64 {
        let mut v = v.to_vec();
        v.sort_unstable();
        v[(v.len() * percent).div_ceil(100) - 1] as f64 / 1e6
    }

    fn close(got: Option<f64>, want: f64, tolerance_ms: f64) {
        let got = got.expect("samples");
        assert!((got - want).abs() <= tolerance_ms + 0.051, "got {got} ms, want {want} ms");
    }

    #[test]
    fn the_latency_split_matches_a_phone_with_its_own_drifting_clock() {
        // Phone clock: 1234 s ahead at host time 0 and 60 ppm fast.
        let phone = |host_ns: i64| host_ns + 1_234 * S + (host_ns as f64 * 60e-6) as i64;
        let mut state = 7u64;
        let mut random = |low: i64, high: i64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            low + (state >> 33) as i64 % (high - low)
        };
        let mut est = TimingEstimator::new(TimingConfig::default());
        let (mut encode, mut network, mut decode) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..900i64 {
            let capture = 100 * S + i * 33_333_333;
            if i % 6 == 0 {
                let (up, down) = (random(MS, 3 * MS), random(MS, 3 * MS));
                let (h0, p) = (capture - 20 * MS, capture - 20 * MS + up);
                est.record_pong(h0, phone(p), phone(p + 50_000), p + 50_000 + down).unwrap();
            }
            let exposure = random(2 * MS, 16 * MS);
            let encoded = capture + random(20 * MS, 45 * MS);
            let arrival = encoded + random(2 * MS, 12 * MS);
            let ready = arrival + random(MS, 9 * MS);
            let k = RtpKey { ssrc: 9, rtp_timestamp: (i as u32).wrapping_mul(3000).wrapping_sub(90_000) };
            let ft = FrameTime {
                ssrc: k.ssrc,
                rtp_timestamp: k.rtp_timestamp,
                capture_seq: i as u64,
                sensor_ns: phone(capture - exposure / 2),
                exposure_ns: Some(exposure),
                encoder_output_ns: phone(encoded),
                timebase: SensorTimebase::Realtime,
            };
            let pts = 1_000 + i as u64;
            // The metadata comes before the packets, between packets and picture, or after both,
            // and twice.
            if i % 3 == 0 {
                assert!(est.record_frame_time(ft, arrival - MS / 2).is_none());
            }
            est.record_rtp_arrival(k, pts, arrival);
            est.record_rtp_arrival(k, pts, arrival + MS / 2);
            if i % 3 == 1 {
                est.record_frame_time(ft, arrival + MS / 2);
            }
            est.record_decoded_frame(pts, ready);
            est.record_frame_time(ft, ready + 4 * MS);
            encode.push(encoded - capture);
            network.push(arrival - encoded);
            decode.push(ready - arrival);
        }
        let all = est.latency_summary();
        let (part1, part2, part3) = (
            all.capture_to_encoder.unwrap(),
            all.encoder_to_arrival.unwrap(),
            all.arrival_to_decoded.unwrap(),
        );
        for part in [part1, part2, part3] {
            assert_eq!((part.samples, part.impossible), (900, 0));
        }
        // One clock each: exact but for the drift inside the interval.
        close(part1.p50_ms, exact(&encode, 50), 0.01);
        close(part1.p95_ms, exact(&encode, 95), 0.01);
        close(part3.p50_ms, exact(&decode, 50), 0.0);
        close(part3.p95_ms, exact(&decode, 95), 0.0);
        let (p50, p95) = all.sync_uncertainty_ms.unwrap();
        assert!((1.0..3.5).contains(&p50) && (p50..3.5).contains(&p95), "{p50} {p95}");
        close(part2.p50_ms, exact(&network, 50), p95);
        close(part2.p95_ms, exact(&network, 95), p95);
    }

    #[test]
    fn each_latency_part_needs_only_its_own_clock() {
        let mut est = TimingEstimator::new(TimingConfig::default());
        let time = 10 * S;
        let key_of = |n: u32| RtpKey { ssrc: 1, rtp_timestamp: n };
        let picture = |est: &mut TimingEstimator, n: u32, ft: Option<FrameTime>| {
            est.record_rtp_arrival(key_of(n), u64::from(n), time + 40 * MS);
            if let Some(ft) = ft {
                est.record_frame_time(ft, time + 41 * MS);
            }
            est.record_decoded_frame(u64::from(n), time + 43 * MS);
        };
        let samples = |part: Option<PartSummary>| part.map_or((0, 0), |p| (p.samples, p.impossible));

        // No metadata (the self-test): the PC's own part only.
        picture(&mut est, 1, None);
        let all = est.latency_summary();
        assert_eq!(
            (all.capture_to_encoder, all.encoder_to_arrival, all.sync_uncertainty_ms),
            (None, None, None)
        );
        assert_eq!(samples(all.arrival_to_decoded), (1, 0));
        assert_eq!(all.arrival_to_decoded.unwrap().p50_ms, Some(3.0));

        // No clock sync: the phone's own part works, the crossing one does not.
        picture(&mut est, 2, Some(ft(1, 2, 2, time, Some(4 * MS), SensorTimebase::Realtime)));
        let all = est.latency_summary();
        assert_eq!(all.capture_to_encoder.unwrap().p50_ms, Some(8.0));
        assert_eq!(samples(all.encoder_to_arrival), (0, 0));

        // Unknown sensor clock: the crossing part works, the phone's own one does not.
        pong(&mut est, time, MS, 0, MS, OFFSET).unwrap();
        picture(&mut est, 3, Some(ft(1, 3, 3, time, Some(4 * MS), SensorTimebase::Unknown)));
        let all = est.latency_summary();
        assert_eq!(samples(all.capture_to_encoder), (1, 0));
        assert_eq!(all.encoder_to_arrival.unwrap().p50_ms, Some(30.0));

        // Sent just after it arrived is within the uncertainty of 1 ms, 20 ms after is impossible.
        // Encoded before it was captured is impossible on one clock.
        let mut close_call = ft(1, 4, 4, time, None, SensorTimebase::Unknown);
        close_call.encoder_output_ns = time + 40 * MS + OFFSET + MS / 2;
        picture(&mut est, 4, Some(close_call));
        let mut wrong = ft(1, 5, 5, time + 70 * MS, Some(4 * MS), SensorTimebase::Realtime);
        wrong.encoder_output_ns = time + 60 * MS + OFFSET;
        picture(&mut est, 5, Some(wrong));
        let all = est.latency_summary();
        assert_eq!(samples(all.capture_to_encoder), (1, 1));
        assert_eq!(samples(all.encoder_to_arrival), (2, 1));
        assert_eq!(all.encoder_to_arrival.unwrap().p50_ms, Some(-0.5));

        // A mode change keeps the figures but not the pictures.
        est.reset_frames();
        est.record_frame_time(ft(1, 1, 1, time, None, SensorTimebase::Unknown), time + 50 * MS);
        assert_eq!(est.latency_summary(), all);
    }
}
