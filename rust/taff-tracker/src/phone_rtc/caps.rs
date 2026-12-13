//! Capability selector for the `phone-rtc` source (docs/ANDROID-CAMERA-DESIGN.md,
//! "Negotiate every phone", points 1 to 5).
//!
//! Pure functions and data: no I/O, clocks or randomness. Camera IDs, encoder
//! names and identities are opaque strings, compared only for equality.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use super::types::{
    EncoderCaps, Facing, HighSpeedMode, LensCaps, ModeCaps, ModeRequest, PhoneCaps, Rect, Rotation, Size,
};

const SIZE_720P: Size = Size { width: 1280, height: 720 };
const PIXELS_720P: u64 = 1280 * 720;
/// Rates tried, best first, for modes other than the two fixed 720p probes.
const RATES: [u32; 4] = [60, 30, 24, 15];
/// Relative slack when comparing a requested rate with a reported limit.
const RATE_TOLERANCE: f64 = 0.01;
/// Relative slack when classifying an aspect ratio.
const ASPECT_TOLERANCE: f64 = 0.01;
/// Another version of the cache file is not read: what it holds can be measured again.
const CACHE_VERSION: u32 = 1;
/// Cached modes kept over all phones, lenses and orientations; the oldest goes first.
pub const MAX_CACHE_ENTRIES: usize = 64;

/// Every tunable number of the selector. Missing fields take the defaults, so
/// it can sit inside an optional `phone_rtc` config block.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct SelectPolicy {
    pub max_candidates: usize,
    pub warmup_s: f64,
    pub sample_s: f64,
    /// Candidates whose `ProbeResult::age_before_next_ms` is within this of the best count as equal.
    pub p95_window_ms: f64,
    /// A probe whose delivered sensor rate is below this fraction of the requested
    /// rate is a stall. 0.4 keeps a 60 request that delivers a steady 30 usable.
    pub min_delivered_fraction: f64,
    /// A mode lost tracking quality if it had the target in less than this fraction of the best
    /// mode's share of pictures.
    pub min_tracked_fraction: f64,
    /// Start bitrate for 720p at 30 FPS or less, scaled by pixel count for other sizes.
    pub bitrate_720p30_bps: u32,
    /// Start bitrate for 720p above 30 FPS, scaled by pixel count for other sizes.
    pub bitrate_720p60_bps: u32,
    /// Constrained high speed is a separate experiment, off unless opted in.
    pub high_speed_opt_in: bool,
}

impl Default for SelectPolicy {
    fn default() -> Self {
        Self {
            max_candidates: 3,
            warmup_s: 2.0,
            sample_s: 5.0,
            p95_window_ms: 5.0,
            min_delivered_fraction: 0.4,
            min_tracked_fraction: 0.5,
            bitrate_720p30_bps: 4_000_000,
            bitrate_720p60_bps: 6_000_000,
            high_speed_opt_in: false,
        }
    }
}

/// Which lens to use: the first rear lens, or an explicit opaque ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LensChoice {
    Auto,
    Id(String),
}

/// The user's size preference in `choose`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SizePreference {
    /// 720p wins only among candidates within the p95 window of the best.
    #[default]
    Auto,
    /// Any usable 720p candidate wins, even outside the p95 window.
    Prefer720p,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aspect {
    Wide16x9,
    /// Allowed; resolved by its own stream geometry.
    Standard4x3,
    Other,
}

impl Aspect {
    pub fn of(size: Size) -> Aspect {
        let close = |num: f64, den: f64| {
            let want = num / den;
            let got = f64::from(size.width) / f64::from(size.height);
            ((got - want) / want).abs() <= ASPECT_TOLERANCE
        };
        if size.height == 0 {
            Aspect::Other
        } else if close(16.0, 9.0) {
            Aspect::Wide16x9
        } else if close(4.0, 3.0) {
            Aspect::Standard4x3
        } else {
            Aspect::Other
        }
    }

    fn rank(self) -> u8 {
        match self {
            Aspect::Wide16x9 => 0,
            Aspect::Standard4x3 => 1,
            Aspect::Other => 2,
        }
    }
}

/// One mode to probe, with what is known and unknown about it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// Ready to send as `select`. A requested rate is never a measurement.
    pub request: ModeRequest,
    /// The encoder the plan assumed (hardware preferred). `ModeRequest` does not carry it.
    pub encoder: String,
    pub hardware_encoder: bool,
    pub aspect: Aspect,
    /// Rate allowed by the camera's minimum frame duration; `None` means unknown.
    pub camera_max_fps: Option<f64>,
    /// False when the lens reported no AE FPS ranges.
    pub ae_known: bool,
}

impl Candidate {
    /// True only when both the frame duration and the AE ranges were reported.
    pub fn rate_known(&self) -> bool {
        self.camera_max_fps.is_some() && self.ae_known
    }

    pub fn is_720p(&self) -> bool {
        self.request.size == SIZE_720P
    }
}

impl std::fmt::Display for Candidate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ModeRequest { size, fps, high_speed, .. } = &self.request;
        write!(f, "{}x{}@{fps}", size.width, size.height)?;
        f.write_str(if *high_speed { " (high speed)" } else { "" })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum CapsError {
    NoLens,
    UnknownLens { id: String, available: Vec<String> },
    NoCandidate { lens_id: String, reason: &'static str },
    NoUsableProbe(String),
    Cache(String),
}

impl std::fmt::Display for CapsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CapsError::NoLens => write!(f, "the phone reported no camera lens"),
            CapsError::UnknownLens { id, available } => {
                write!(f, "lens {id:?} is not on this phone; available lenses: {available:?}")
            }
            CapsError::NoCandidate { lens_id, reason } => {
                write!(f, "no usable mode on lens {lens_id:?}: {reason}")
            }
            CapsError::NoUsableProbe(why) => write!(f, "every probed mode failed: {why}"),
            CapsError::Cache(why) => write!(f, "settings cache is unreadable: {why}"),
        }
    }
}

impl std::error::Error for CapsError {}

/// The first `Facing::Back` lens in reported order (or the first lens when
/// there is none), or the lens with the given opaque ID.
pub fn select_lens<'a>(caps: &'a PhoneCaps, choice: &LensChoice) -> Result<&'a LensCaps, CapsError> {
    match choice {
        LensChoice::Id(id) => {
            caps.lenses.iter().find(|l| &l.id == id).ok_or_else(|| CapsError::UnknownLens {
                id: id.clone(),
                available: caps.lenses.iter().map(|l| l.id.clone()).collect(),
            })
        }
        LensChoice::Auto => caps
            .lenses
            .iter()
            .find(|l| l.facing == Facing::Back)
            .or_else(|| caps.lenses.first())
            .ok_or(CapsError::NoLens),
    }
}

/// Up to `policy.max_candidates` modes to probe on `lens`, best first.
///
/// Order: 1280x720 at 60, 1280x720 at 30, then the nearest smaller 16:9 mode at
/// its best rate. If none of those fits, every reported mode is ranked by
/// aspect, rate and cost (distance from the 720p pixel budget, smaller first).
/// With the opt-in, the last slot goes to the best advertised high-speed pair.
pub fn candidates(
    caps: &PhoneCaps,
    lens: &LensCaps,
    policy: &SelectPolicy,
) -> Result<Vec<Candidate>, CapsError> {
    let mut out: Vec<Candidate> = Vec::new();
    if let Some(m) = lens.modes.iter().find(|m| m.size == SIZE_720P) {
        out.extend([60, 30].iter().filter_map(|&fps| candidate(caps, lens, m, fps, policy)));
    }
    let lower_wide = lens
        .modes
        .iter()
        .filter(|m| Aspect::of(m.size) == Aspect::Wide16x9 && pixels(m.size) < PIXELS_720P)
        .filter_map(|m| best_rate(caps, lens, m, policy))
        .fold(None, |best: Option<Candidate>, c| match best {
            Some(b) if pixels(b.request.size) >= pixels(c.request.size) => Some(b),
            _ => Some(c),
        });
    out.extend(lower_wide);

    if out.is_empty() {
        let mut ranked: Vec<Candidate> =
            lens.modes.iter().filter_map(|m| best_rate(caps, lens, m, policy)).collect();
        ranked.sort_by(|a, b| {
            a.aspect
                .rank()
                .cmp(&b.aspect.rank())
                .then(b.request.fps.cmp(&a.request.fps))
                .then(b.rate_known().cmp(&a.rate_known()))
                .then(cost(a.request.size).cmp(&cost(b.request.size)))
        });
        out = ranked;
    }
    out.dedup_by(|a, b| a.request.size == b.request.size && a.request.fps == b.request.fps);

    let limit = policy.max_candidates.max(1);
    let high_speed = if policy.high_speed_opt_in { best_high_speed(caps, lens, policy) } else { None };
    match high_speed {
        // Only in addition to at least one ordinary candidate.
        Some(hs) if limit > 1 && !out.is_empty() => {
            out.truncate(limit - 1);
            out.push(hs);
        }
        _ => out.truncate(limit),
    }

    if out.is_empty() {
        let reason = if lens.modes.is_empty() {
            "the lens reports no encoder-surface sizes"
        } else if !lens
            .modes
            .iter()
            .any(|m| caps.encoders.iter().any(|e| encoder_max_fps(e, m.size).is_some()))
        {
            "no AVC encoder accepts any of the lens sizes"
        } else {
            "no rate fits the camera frame duration, AE ranges and encoder limits together"
        };
        return Err(CapsError::NoCandidate { lens_id: lens.id.clone(), reason });
    }
    Ok(out)
}

fn pixels(s: Size) -> u64 {
    u64::from(s.width) * u64::from(s.height)
}

/// Sizes at or below the 720p budget first (largest first), then larger ones (smallest first).
fn cost(s: Size) -> (bool, u64) {
    let p = pixels(s);
    (p > PIXELS_720P, p.abs_diff(PIXELS_720P))
}

fn encoder_max_fps(enc: &EncoderCaps, size: Size) -> Option<f64> {
    enc.sizes.iter().find(|s| s.size == size).and_then(|s| s.max_fps).filter(|f| f.is_finite() && *f > 0.0)
}

/// The first encoder, hardware before software, that accepts `size` at `fps`.
fn encoder_for(caps: &PhoneCaps, size: Size, fps: u32) -> Option<&EncoderCaps> {
    let fits = |e: &&EncoderCaps| {
        encoder_max_fps(e, size).is_some_and(|max| f64::from(fps) <= max * (1.0 + RATE_TOLERANCE))
    };
    let hardware = caps.encoders.iter().filter(|e| e.hardware).find(fits);
    hardware.or_else(|| caps.encoders.iter().filter(|e| !e.hardware).find(fits))
}

fn start_bitrate(policy: &SelectPolicy, size: Size, fps: u32, enc: &EncoderCaps) -> u32 {
    let base = if fps > 30 { policy.bitrate_720p60_bps } else { policy.bitrate_720p30_bps };
    let scaled = (f64::from(base) * pixels(size) as f64 / PIXELS_720P as f64).round() as u32;
    if enc.bitrate_max_bps > 0 && enc.bitrate_min_bps <= enc.bitrate_max_bps {
        scaled.clamp(enc.bitrate_min_bps, enc.bitrate_max_bps)
    } else {
        scaled
    }
}

/// `mode` at `fps` if no known camera, AE or encoder limit rejects it.
fn candidate(
    caps: &PhoneCaps,
    lens: &LensCaps,
    mode: &ModeCaps,
    fps: u32,
    policy: &SelectPolicy,
) -> Option<Candidate> {
    let camera_max_fps = mode.min_frame_duration_ns.filter(|&ns| ns > 0).map(|ns| 1e9 / ns as f64);
    if camera_max_fps.is_some_and(|max| f64::from(fps) > max * (1.0 + RATE_TOLERANCE)) {
        return None;
    }
    let ae_known = !lens.ae_fps_ranges.is_empty();
    if ae_known && !lens.ae_fps_ranges.iter().any(|r| r.min <= fps && fps <= r.max) {
        return None;
    }
    let enc = encoder_for(caps, mode.size, fps)?;
    Some(Candidate {
        request: ModeRequest {
            lens_id: lens.id.clone(),
            size: mode.size,
            fps,
            high_speed: false,
            bitrate_bps: start_bitrate(policy, mode.size, fps, enc),
        },
        encoder: enc.name.clone(),
        hardware_encoder: enc.hardware,
        aspect: Aspect::of(mode.size),
        camera_max_fps,
        ae_known,
    })
}

fn best_rate(caps: &PhoneCaps, lens: &LensCaps, mode: &ModeCaps, policy: &SelectPolicy) -> Option<Candidate> {
    RATES.iter().find_map(|&fps| candidate(caps, lens, mode, fps, policy))
}

/// The advertised high-speed pair `hs` at its highest rate, if an encoder accepts it.
fn high_speed_candidate(
    caps: &PhoneCaps,
    lens: &LensCaps,
    hs: &HighSpeedMode,
    policy: &SelectPolicy,
) -> Option<Candidate> {
    let fps = hs.fps.max;
    let enc = encoder_for(caps, hs.size, fps)?;
    Some(Candidate {
        request: ModeRequest {
            lens_id: lens.id.clone(),
            size: hs.size,
            fps,
            high_speed: true,
            bitrate_bps: start_bitrate(policy, hs.size, fps, enc),
        },
        encoder: enc.name.clone(),
        hardware_encoder: enc.hardware,
        aspect: Aspect::of(hs.size),
        camera_max_fps: Some(f64::from(fps)),
        ae_known: true,
    })
}

/// The best advertised high-speed pair the encoder accepts: 720p first, then the highest rate.
fn best_high_speed(caps: &PhoneCaps, lens: &LensCaps, policy: &SelectPolicy) -> Option<Candidate> {
    lens.high_speed
        .iter()
        .filter_map(|hs| high_speed_candidate(caps, lens, hs, policy))
        .min_by(|a, b| b.is_720p().cmp(&a.is_720p()).then(b.request.fps.cmp(&a.request.fps)))
}

/// `size` at `fps` on `lens`, if the phone offers it: as an ordinary mode or, with `high_speed`,
/// as an advertised high-speed pair.
pub fn offered(
    caps: &PhoneCaps,
    lens: &LensCaps,
    size: Size,
    fps: u32,
    high_speed: bool,
    policy: &SelectPolicy,
) -> Option<Candidate> {
    if high_speed {
        let mut pairs = lens.high_speed.iter().filter(|hs| hs.size == size && hs.fps.max == fps);
        pairs.find_map(|hs| high_speed_candidate(caps, lens, hs, policy))
    } else {
        candidate(caps, lens, lens.modes.iter().find(|m| m.size == size)?, fps, policy)
    }
}

/// What `lens` offers at the usual rates, for an error message.
pub fn offered_modes(caps: &PhoneCaps, lens: &LensCaps, policy: &SelectPolicy) -> String {
    let ordinary = lens.modes.iter().filter_map(|m| {
        let fits = |fps: &u32| candidate(caps, lens, m, *fps, policy).is_some();
        let rates: Vec<String> = RATES.iter().filter(|fps| fits(fps)).map(u32::to_string).collect();
        let Size { width, height } = m.size;
        (!rates.is_empty()).then(|| format!("{width}x{height}@{}", rates.join("/")))
    });
    let high_speed = lens
        .high_speed
        .iter()
        .filter_map(|hs| high_speed_candidate(caps, lens, hs, policy).map(|c| c.to_string()));
    let all: Vec<String> = ordinary.chain(high_speed).collect();
    if all.is_empty() {
        "none".to_owned()
    } else {
        all.join(", ")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeFailure {
    Configuration,
    BrokenGeometry,
    Stall,
}

/// What one candidate's probe measured over its sample window (after warm-up).
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeResult {
    pub candidate: Candidate,
    pub sample_s: f64,
    /// The part of it in which the link failed for a moment and no picture came.
    pub paused_s: f64,
    pub unique_sensor_timestamps: u64,
    pub encoded_pictures: u64,
    pub decoded_frames: u64,
    pub inference_results: u64,
    /// Trustworthy p95 frame age; `None` means timing is unknown.
    pub p95_age_ms: Option<f64>,
    pub tracking_quality_held: bool,
    pub failure: Option<ProbeFailure>,
}

/// Measured rates, per second of sample time.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rates {
    /// The delivered rate: unique sensor timestamps, not the requested rate.
    pub sensor_fps: f64,
    pub encoded_fps: f64,
    pub decoded_fps: f64,
    pub inference_fps: f64,
}

impl ProbeResult {
    pub fn rates(&self) -> Rates {
        let per_s = |n: u64| if self.sample_s > 0.0 { n as f64 / self.sample_s } else { 0.0 };
        Rates {
            sensor_fps: per_s(self.unique_sensor_timestamps),
            encoded_fps: per_s(self.encoded_pictures),
            decoded_fps: per_s(self.decoded_frames),
            inference_fps: per_s(self.inference_results),
        }
    }

    /// A reported failure, no inference results, or a delivered sensor rate below
    /// `policy.min_delivered_fraction` of the request rejects the probe.
    pub fn rejection(&self, policy: &SelectPolicy) -> Option<ProbeFailure> {
        let min_fps = policy.min_delivered_fraction * f64::from(self.candidate.request.fps);
        let stalled = !(self.sample_s.is_finite() && self.sample_s > 0.0)
            || self.unique_sensor_timestamps == 0
            || self.inference_results == 0
            || self.rates().sensor_fps < min_fps;
        self.failure.or(stalled.then_some(ProbeFailure::Stall))
    }

    fn trusted_p95(&self) -> Option<f64> {
        self.p95_age_ms.filter(|v| v.is_finite() && *v >= 0.0)
    }

    /// How old the tracker's newest result is just before the next one: the p95 age plus the mean time
    /// between results while pictures come. `None` if the age is unknown.
    pub fn age_before_next_ms(&self) -> Option<f64> {
        let between_ms = (self.sample_s - self.paused_s) * 1000.0 / self.inference_results as f64;
        self.trusted_p95().map(|p95| p95 + between_ms).filter(|v| v.is_finite())
    }
}

/// The selected mode and what was actually measured for it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub candidate: Candidate,
    pub rates: Rates,
    pub p95_age_ms: Option<f64>,
    /// False when a usable probe had no trustworthy timing: latency is unverified.
    pub latency_verified: bool,
}

impl Choice {
    pub fn requested_fps(&self) -> u32 {
        self.candidate.request.fps
    }

    pub fn delivered_fps(&self) -> f64 {
        self.rates.sensor_fps
    }
}

/// Pick a mode from probe results.
///
/// Failed and stalled probes, and probes that lost tracking quality, are
/// rejected; if none is left the result is an error. With trustworthy timing
/// for all that remain, their `age_before_next_ms` are compared: 720p wins
/// among those within `policy.p95_window_ms` of the best; then the lowest
/// wins. If one age is unknown, stable 720p is kept and latency is marked
/// unverified.
///
/// A probe of a few seconds cannot certify thermal stability; that needs the
/// sustained run of the release comparison.
pub fn choose(
    policy: &SelectPolicy,
    preference: SizePreference,
    results: &[ProbeResult],
) -> Result<Choice, CapsError> {
    let usable: Vec<&ProbeResult> = results.iter().filter(|r| r.rejection(policy).is_none()).collect();
    if usable.is_empty() {
        let why: Vec<String> = results
            .iter()
            .map(|r| {
                let s = r.candidate.request.size;
                let kind = r.rejection(policy).unwrap_or(ProbeFailure::Stall);
                format!("{}x{}@{}: {kind:?}", s.width, s.height, r.candidate.request.fps)
            })
            .collect();
        let why = if why.is_empty() { "nothing was probed".to_owned() } else { why.join(", ") };
        return Err(CapsError::NoUsableProbe(why));
    }
    let held: Vec<&ProbeResult> = usable.into_iter().filter(|r| r.tracking_quality_held).collect();
    if held.is_empty() {
        return Err(CapsError::NoUsableProbe("no running mode held tracking quality".to_owned()));
    }

    let ages: Option<Vec<f64>> = held.iter().map(|r| r.age_before_next_ms()).collect();
    let best_age = ages.and_then(|ages| ages.into_iter().min_by(f64::total_cmp));

    let (pick, verified) = match best_age {
        Some(best) => {
            let any_720p = held.iter().any(|r| r.candidate.is_720p());
            let pool: Vec<&ProbeResult> = held
                .into_iter()
                .filter(|r| match preference {
                    SizePreference::Prefer720p if any_720p => r.candidate.is_720p(),
                    _ => r.age_before_next_ms().is_some_and(|age| age <= best + policy.p95_window_ms),
                })
                .collect();
            let age = |r: &ProbeResult| r.age_before_next_ms().unwrap_or(f64::MAX);
            let pick = pool.into_iter().min_by(|a, b| prefer_720p(a, b).then(age(a).total_cmp(&age(b))));
            (pick, true)
        }
        // A mode without an age would lose against any that has one.
        None => {
            let pick = held
                .into_iter()
                .min_by(|a, b| prefer_720p(a, b).then(b.rates().sensor_fps.total_cmp(&a.rates().sensor_fps)));
            (pick, false)
        }
    };
    let pick = pick.ok_or_else(|| CapsError::NoUsableProbe("no candidate qualified".to_owned()))?;
    Ok(Choice {
        candidate: pick.candidate.clone(),
        rates: pick.rates(),
        p95_age_ms: if verified { pick.trusted_p95() } else { None },
        latency_verified: verified,
    })
}

fn prefer_720p(a: &ProbeResult, b: &ProbeResult) -> Ordering {
    b.candidate.is_720p().cmp(&a.candidate.is_720p())
}

/// Everything that must match before cached settings apply. All strings are opaque.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SettingsKey {
    /// The paired phone identity.
    pub identity: String,
    pub lens_id: String,
    pub crop: Rect,
    pub rotation: Rotation,
    pub capability_revision: String,
    pub decoder: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct CacheEntry {
    key: SettingsKey,
    choice: Choice,
}

/// In-memory cache of successful settings. Only a `Choice` can be stored, and a
/// lookup hits only when every key part matches, so one phone never inherits
/// another phone's entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SettingsCache {
    version: u32,
    /// Oldest first.
    entries: Vec<CacheEntry>,
}

impl Default for SettingsCache {
    fn default() -> Self {
        Self { version: CACHE_VERSION, entries: Vec::new() }
    }
}

impl SettingsCache {
    /// Store or replace the successful settings for `key`.
    pub fn store(&mut self, key: SettingsKey, choice: Choice) {
        self.entries.retain(|e| e.key != key);
        if self.entries.len() >= MAX_CACHE_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push(CacheEntry { key, choice });
    }

    /// The entries of one phone, lens, capability revision and decoder, newest first. Crop and
    /// rotation are open: the phone reports them only once a mode runs.
    pub fn newest<'a>(
        &'a self,
        identity: &'a str,
        lens_id: &'a str,
        capability_revision: &'a str,
        decoder: &'a str,
    ) -> impl Iterator<Item = (&'a SettingsKey, &'a Choice)> {
        let matches = move |k: &SettingsKey| {
            k.identity == identity
                && k.lens_id == lens_id
                && k.capability_revision == capability_revision
                && k.decoder == decoder
        };
        self.entries.iter().rev().filter(move |e| matches(&e.key)).map(|e| (&e.key, &e.choice))
    }

    pub fn lookup(&self, key: &SettingsKey) -> Option<&Choice> {
        self.entries.iter().find(|e| &e.key == key).map(|e| &e.choice)
    }

    /// Drop the entry after a failed startup so the next start probes again.
    /// Returns whether an entry was removed.
    pub fn invalidate(&mut self, key: &SettingsKey) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| &e.key != key);
        self.entries.len() != before
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn to_json(&self) -> Result<String, CapsError> {
        serde_json::to_string(self).map_err(|e| CapsError::Cache(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<SettingsCache, CapsError> {
        let mut cache: SettingsCache =
            serde_json::from_str(text).map_err(|e| CapsError::Cache(e.to_string()))?;
        if cache.version != CACHE_VERSION {
            return Err(CapsError::Cache(format!("version {} is not {CACHE_VERSION}", cache.version)));
        }
        let surplus = cache.entries.len().saturating_sub(MAX_CACHE_ENTRIES);
        cache.entries.drain(..surplus);
        Ok(cache)
    }
}

/// Startup decision produced by [`plan_session`]: either reuse a validated
/// cache entry or probe ranked candidates. Call [`SettingsCache::invalidate`]
/// if applying a cached choice fails at startup.
#[derive(Clone, Debug, PartialEq)]
pub enum ModePlan {
    Cached(Choice),
    Probe(Vec<Candidate>),
}

/// Resolve the startup mode plan: reuse a cached [`Choice`] only when the key
/// matches the selected lens, the current capability revision, and every field
/// in `cache`; otherwise return ranked candidates to probe.
pub fn plan_session(
    cache: &SettingsCache,
    key: &SettingsKey,
    caps: &PhoneCaps,
    lens_choice: &LensChoice,
    policy: &SelectPolicy,
) -> Result<ModePlan, CapsError> {
    let lens = select_lens(caps, lens_choice)?;
    if key.lens_id == lens.id && key.capability_revision == caps.capability_revision {
        if let Some(choice) = cache.lookup(key) {
            return Ok(ModePlan::Cached(choice.clone()));
        }
    }
    candidates(caps, lens, policy).map(ModePlan::Probe)
}

#[cfg(test)]
mod tests {
    use super::super::types::{EncoderSizeCaps, FpsRange, SensorTimebase};
    use super::*;

    const S720: Size = SIZE_720P;

    fn size(width: u32, height: u32) -> Size {
        Size { width, height }
    }

    /// A mode whose minimum frame duration allows `fps`; `None` means not reported.
    fn mode(width: u32, height: u32, fps: Option<i64>) -> ModeCaps {
        ModeCaps { size: size(width, height), min_frame_duration_ns: fps.map(|f| 1_000_000_000 / f) }
    }

    fn lens(id: &str, facing: Facing, modes: Vec<ModeCaps>, ae: &[(u32, u32)]) -> LensCaps {
        LensCaps {
            id: id.to_owned(),
            facing,
            active_array: size(4000, 3000),
            sensor_orientation: Rotation::R90,
            physical_size_mm: Some([6.4, 4.8]),
            pixel_array: Some(size(4000, 3000)),
            focal_lengths_mm: vec![4.7],
            max_digital_zoom: Some(8.0),
            ae_fps_ranges: ae.iter().map(|&(min, max)| FpsRange { min, max }).collect(),
            modes,
            high_speed: vec![],
            stabilization_off_supported: true,
            timebase: SensorTimebase::Realtime,
        }
    }

    fn encoder(name: &str, hardware: bool, sizes: &[(u32, u32, Option<f64>)]) -> EncoderCaps {
        EncoderCaps {
            name: name.to_owned(),
            hardware,
            low_latency: true,
            bitrate_min_bps: 64_000,
            bitrate_max_bps: 40_000_000,
            sizes: sizes
                .iter()
                .map(|&(w, h, max_fps)| EncoderSizeCaps { size: size(w, h), max_fps })
                .collect(),
        }
    }

    fn phone(lenses: Vec<LensCaps>, encoders: Vec<EncoderCaps>) -> PhoneCaps {
        PhoneCaps { lenses, encoders, capability_revision: "rev-a".to_owned() }
    }

    fn all_sizes_encoder(max_fps: f64) -> EncoderCaps {
        let sizes: Vec<(u32, u32, Option<f64>)> =
            [(1920, 1080), (1280, 720), (1024, 768), (960, 540), (640, 480), (640, 360), (352, 288)]
                .iter()
                .map(|&(w, h)| (w, h, Some(max_fps)))
                .collect();
        encoder("hw-avc", true, &sizes)
    }

    fn plan(caps: &PhoneCaps, policy: &SelectPolicy) -> Vec<Candidate> {
        let l = select_lens(caps, &LensChoice::Auto).unwrap();
        candidates(caps, l, policy).unwrap()
    }

    fn modes_of(c: &[Candidate]) -> Vec<(u32, u32, u32)> {
        c.iter().map(|c| (c.request.size.width, c.request.size.height, c.request.fps)).collect()
    }

    fn probe(c: &Candidate, sensor: u64, p95: Option<f64>) -> ProbeResult {
        ProbeResult {
            candidate: c.clone(),
            sample_s: 5.0,
            paused_s: 0.0,
            unique_sensor_timestamps: sensor,
            encoded_pictures: sensor,
            decoded_frames: sensor,
            inference_results: sensor,
            p95_age_ms: p95,
            tracking_quality_held: true,
            failure: None,
        }
    }

    #[test]
    fn policy_defaults_and_partial_config() {
        let p: SelectPolicy = serde_json::from_str("{}").unwrap();
        assert_eq!(p, SelectPolicy::default());
        assert_eq!((p.max_candidates, p.warmup_s, p.sample_s, p.p95_window_ms), (3, 2.0, 5.0, 5.0));
        assert_eq!(
            (p.bitrate_720p30_bps, p.bitrate_720p60_bps, p.high_speed_opt_in),
            (4_000_000, 6_000_000, false)
        );
        let p: SelectPolicy = serde_json::from_str(r#"{"high_speed_opt_in":true}"#).unwrap();
        assert!(p.high_speed_opt_in && p.max_candidates == 3);
    }

    #[test]
    fn opaque_camera_ids_still_select_correctly() {
        let modes = || vec![mode(1280, 720, Some(30))];
        let caps = phone(
            vec![
                lens("selfie/β", Facing::Front, modes(), &[(30, 30)]),
                lens("zz:main", Facing::Back, modes(), &[(30, 30)]),
                lens("aa:tele", Facing::Back, modes(), &[(30, 30)]),
            ],
            vec![all_sizes_encoder(60.0)],
        );
        assert_eq!(select_lens(&caps, &LensChoice::Auto).unwrap().id, "zz:main");
        assert_eq!(select_lens(&caps, &LensChoice::Id("aa:tele".into())).unwrap().id, "aa:tele");
        let err = select_lens(&caps, &LensChoice::Id("0".into())).unwrap_err();
        assert!(matches!(err, CapsError::UnknownLens { .. }));
        assert!(err.to_string().contains("zz:main"), "{err}");
        assert!(plan(&caps, &SelectPolicy::default()).iter().all(|c| c.request.lens_id == "zz:main"));
        assert_eq!(select_lens(&phone(vec![], vec![]), &LensChoice::Auto).unwrap_err(), CapsError::NoLens);
    }

    #[test]
    fn device_720p30_only() {
        let caps = phone(
            vec![lens(
                "x",
                Facing::Back,
                vec![mode(1280, 720, Some(30)), mode(640, 360, Some(30))],
                &[(15, 30), (30, 30)],
            )],
            vec![all_sizes_encoder(60.0)],
        );
        let c = plan(&caps, &SelectPolicy::default());
        assert_eq!(modes_of(&c), vec![(1280, 720, 30), (640, 360, 30)]);
        assert!(c.iter().all(Candidate::rate_known));
        assert_eq!(c[0].request.bitrate_bps, 4_000_000);
    }

    #[test]
    fn device_720p60_prefers_hardware_encoder() {
        let modes = vec![
            mode(1920, 1080, Some(30)),
            mode(1280, 720, Some(60)),
            mode(960, 540, Some(60)),
            mode(640, 360, Some(60)),
        ];
        let software = encoder("sw-avc", false, &[(1280, 720, Some(60.0)), (960, 540, Some(60.0))]);
        let caps = phone(
            vec![lens("x", Facing::Back, modes, &[(30, 30), (60, 60)])],
            vec![software, all_sizes_encoder(60.0)],
        );
        let c = plan(&caps, &SelectPolicy::default());
        assert_eq!(modes_of(&c), vec![(1280, 720, 60), (1280, 720, 30), (960, 540, 60)]);
        assert!(c.iter().all(|c| c.encoder == "hw-avc" && c.hardware_encoder));
        assert_eq!(c[0].request.bitrate_bps, 6_000_000);
        assert_eq!(c[1].request.bitrate_bps, 4_000_000);
        assert_eq!(c[2].request.bitrate_bps, 3_375_000);
    }

    #[test]
    fn bitrate_is_clamped_to_encoder_range() {
        let mut enc = all_sizes_encoder(60.0);
        enc.bitrate_max_bps = 5_000_000;
        let caps =
            phone(vec![lens("x", Facing::Back, vec![mode(1280, 720, Some(60))], &[(60, 60)])], vec![enc]);
        assert_eq!(plan(&caps, &SelectPolicy::default())[0].request.bitrate_bps, 5_000_000);
    }

    #[test]
    fn device_without_720p_ranks_actual_modes() {
        let modes = vec![
            mode(352, 288, Some(30)),
            mode(640, 480, Some(30)),
            mode(1024, 768, Some(30)),
            mode(1920, 1080, Some(30)),
        ];
        let caps = phone(vec![lens("x", Facing::Back, modes, &[(15, 30)])], vec![all_sizes_encoder(60.0)]);
        let c = plan(&caps, &SelectPolicy::default());
        assert_eq!(modes_of(&c), vec![(1920, 1080, 30), (1024, 768, 30), (640, 480, 30)]);
        assert_eq!(c[1].aspect, Aspect::Standard4x3);
        assert!(c.iter().all(|c| !c.is_720p()));
    }

    #[test]
    fn rotated_front_camera_only() {
        let mut front = lens("f", Facing::Front, vec![mode(1280, 720, Some(30))], &[(30, 30)]);
        front.sensor_orientation = Rotation::R270;
        let caps = phone(vec![front], vec![all_sizes_encoder(30.0)]);
        assert_eq!(select_lens(&caps, &LensChoice::Auto).unwrap().id, "f");
        assert_eq!(modes_of(&plan(&caps, &SelectPolicy::default())), vec![(1280, 720, 30)]);
    }

    #[test]
    fn missing_metadata_keeps_candidates_with_unknown_rate() {
        let caps = phone(
            vec![lens("x", Facing::Back, vec![mode(1280, 720, None), mode(640, 360, None)], &[])],
            vec![all_sizes_encoder(60.0)],
        );
        let c = plan(&caps, &SelectPolicy::default());
        assert_eq!(modes_of(&c), vec![(1280, 720, 60), (1280, 720, 30), (640, 360, 60)]);
        assert!(c.iter().all(|c| !c.rate_known() && c.camera_max_fps.is_none() && !c.ae_known));

        // A zero duration built in code is unknown too, never a rate.
        let zero = ModeCaps { size: S720, min_frame_duration_ns: Some(0) };
        let caps =
            phone(vec![lens("x", Facing::Back, vec![zero], &[(30, 60)])], vec![all_sizes_encoder(60.0)]);
        assert!(plan(&caps, &SelectPolicy::default()).iter().all(|c| c.camera_max_fps.is_none()));
    }

    #[test]
    fn encoder_that_rejects_every_720p_size() {
        let modes = vec![mode(1280, 720, Some(60)), mode(640, 360, Some(30))];
        let hw = encoder("hw-avc", true, &[(1280, 720, None), (640, 360, Some(30.0))]);
        let sw = encoder("sw-avc", false, &[(640, 360, Some(30.0))]);
        let caps = phone(vec![lens("x", Facing::Back, modes.clone(), &[(15, 30), (60, 60)])], vec![hw, sw]);
        assert_eq!(modes_of(&plan(&caps, &SelectPolicy::default())), vec![(640, 360, 30)]);

        let none = encoder("hw-avc", true, &[(1280, 720, None)]);
        let caps = phone(vec![lens("x", Facing::Back, modes, &[(15, 30)])], vec![none]);
        let l = select_lens(&caps, &LensChoice::Auto).unwrap();
        let err = candidates(&caps, l, &SelectPolicy::default()).unwrap_err();
        assert!(err.to_string().contains("no AVC encoder accepts"), "{err}");
    }

    #[test]
    fn high_speed_ignored_unless_opted_in() {
        let mut l = lens(
            "x",
            Facing::Back,
            vec![mode(1280, 720, Some(60)), mode(640, 360, Some(60))],
            &[(30, 30), (60, 60)],
        );
        l.high_speed = vec![HighSpeedMode { size: S720, fps: FpsRange { min: 120, max: 120 } }];
        let caps = phone(vec![l.clone()], vec![all_sizes_encoder(120.0)]);
        let off = plan(&caps, &SelectPolicy::default());
        assert!(off.iter().all(|c| !c.request.high_speed && c.request.fps <= 60));

        let opt_in = SelectPolicy { high_speed_opt_in: true, ..SelectPolicy::default() };
        let on = plan(&caps, &opt_in);
        assert_eq!(on.len(), 3);
        assert!(on[2].request.high_speed && on[2].request.fps == 120);

        // Opt-in never invents a high-speed pair the lens did not advertise.
        l.high_speed.clear();
        let caps = phone(vec![l], vec![all_sizes_encoder(120.0)]);
        assert!(plan(&caps, &opt_in).iter().all(|c| !c.request.high_speed && c.request.fps <= 60));
    }

    #[test]
    fn high_speed_never_takes_the_only_slot() {
        let mut l = lens("x", Facing::Back, vec![mode(1280, 720, Some(60))], &[(30, 60)]);
        l.high_speed = vec![HighSpeedMode { size: S720, fps: FpsRange { min: 120, max: 120 } }];
        let caps = phone(vec![l.clone()], vec![all_sizes_encoder(120.0)]);
        let one = SelectPolicy { max_candidates: 1, high_speed_opt_in: true, ..SelectPolicy::default() };
        assert_eq!(modes_of(&plan(&caps, &one)), vec![(1280, 720, 60)]);
        assert!(!plan(&caps, &one)[0].request.high_speed);

        // A lens with no usable ordinary mode gets no high-speed experiment either.
        l.modes.clear();
        let caps = phone(vec![l.clone()], vec![all_sizes_encoder(120.0)]);
        let opt_in = SelectPolicy { high_speed_opt_in: true, ..SelectPolicy::default() };
        assert!(candidates(&caps, &l, &opt_in).is_err());
    }

    fn two_candidates() -> (Candidate, Candidate) {
        let caps = phone(
            vec![lens(
                "x",
                Facing::Back,
                vec![mode(1280, 720, Some(60)), mode(640, 360, Some(60))],
                &[(30, 30), (60, 60)],
            )],
            vec![all_sizes_encoder(60.0)],
        );
        let c = plan(&caps, &SelectPolicy::default());
        (c[0].clone(), c[2].clone())
    }

    #[test]
    fn sixty_request_that_delivered_thirty_reports_thirty() {
        let (hd60, _) = two_candidates();
        let choice =
            choose(&SelectPolicy::default(), SizePreference::Auto, &[probe(&hd60, 150, Some(40.0))]).unwrap();
        assert_eq!(choice.requested_fps(), 60);
        assert!((choice.delivered_fps() - 30.0).abs() < 1e-9);
        assert!(choice.latency_verified);

        // A slightly unsteady 30 (149 frames in 5 s) is still usable, not a stall.
        let choice =
            choose(&SelectPolicy::default(), SizePreference::Auto, &[probe(&hd60, 149, None)]).unwrap();
        assert!((choice.delivered_fps() - 29.8).abs() < 1e-9);
    }

    #[test]
    fn near_stalled_probe_is_rejected_timed_and_untimed() {
        let (hd60, small) = two_candidates();
        let p = SelectPolicy::default();
        // 3 unique sensor timestamps in 5 s is 0.6 FPS against a 60 FPS request.
        for (hd_p95, small_p95) in [(None, None), (Some(30.0), Some(31.0))] {
            let results = [probe(&hd60, 3, hd_p95), probe(&small, 300, small_p95)];
            let choice = choose(&p, SizePreference::Auto, &results).unwrap();
            assert!(!choice.candidate.is_720p(), "near-stalled 720p must not win");
            assert!((choice.delivered_fps() - 60.0).abs() < 1e-9);
        }
        let err = choose(&p, SizePreference::Prefer720p, &[probe(&hd60, 3, Some(30.0))]).unwrap_err();
        assert!(err.to_string().contains("Stall"), "{err}");
    }

    #[test]
    fn quality_failed_everywhere_is_an_error() {
        let (hd60, small) = two_candidates();
        let mut a = probe(&hd60, 300, Some(30.0));
        let mut b = probe(&small, 300, Some(20.0));
        a.tracking_quality_held = false;
        b.tracking_quality_held = false;
        let err = choose(&SelectPolicy::default(), SizePreference::Auto, &[a, b]).unwrap_err();
        assert!(matches!(err, CapsError::NoUsableProbe(_)));
        assert!(err.to_string().contains("tracking quality"), "{err}");
    }

    #[test]
    fn unknown_timing_keeps_720p_and_marks_latency_unverified() {
        let (hd60, small) = two_candidates();
        let results = [probe(&small, 300, None), probe(&hd60, 290, None)];
        let choice = choose(&SelectPolicy::default(), SizePreference::Auto, &results).unwrap();
        assert!(choice.candidate.is_720p());
        assert!(!choice.latency_verified && choice.p95_age_ms.is_none());
    }

    #[test]
    fn one_unknown_age_makes_every_age_incomparable() {
        let (hd60, small) = two_candidates();
        let p = SelectPolicy::default();
        for unknown in [None, Some(f64::NAN)] {
            let results = [probe(&hd60, 300, unknown), probe(&small, 300, Some(20.0))];
            for preference in [SizePreference::Auto, SizePreference::Prefer720p] {
                let choice = choose(&p, preference, &results).unwrap();
                assert_eq!(choice.candidate, hd60);
                assert!(!choice.latency_verified && choice.p95_age_ms.is_none());
            }
        }

        // The age of a mode that is out of the running is not needed.
        let mut lost = probe(&hd60, 300, None);
        lost.tracking_quality_held = false;
        for out in [probe(&hd60, 3, None), lost] {
            let choice = choose(&p, SizePreference::Auto, &[out, probe(&small, 300, Some(20.0))]).unwrap();
            assert_eq!((choice.candidate, choice.p95_age_ms), (small.clone(), Some(20.0)));
            assert!(choice.latency_verified);
        }
    }

    #[test]
    fn choice_prefers_720p_within_the_p95_window() {
        let (hd60, small) = two_candidates();
        let p = SelectPolicy::default();
        let near = [probe(&small, 300, Some(37.0)), probe(&hd60, 300, Some(41.0))];
        assert!(choose(&p, SizePreference::Auto, &near).unwrap().candidate.is_720p());

        let far = [probe(&small, 300, Some(37.0)), probe(&hd60, 300, Some(50.0))];
        assert!(!choose(&p, SizePreference::Auto, &far).unwrap().candidate.is_720p());
        assert!(choose(&p, SizePreference::Prefer720p, &far).unwrap().candidate.is_720p());

        let mut lost = probe(&hd60, 300, Some(37.0));
        lost.tracking_quality_held = false;
        assert!(!choose(&p, SizePreference::Auto, &[probe(&small, 300, Some(39.0)), lost])
            .unwrap()
            .candidate
            .is_720p());
    }

    #[test]
    fn a_lower_rate_must_make_up_for_its_longer_wait() {
        let (hd60, small) = two_candidates();
        let mut hd30 = hd60.clone();
        hd30.request.fps = 30;
        let p = SelectPolicy::default();
        let pick = |results: &[ProbeResult]| choose(&p, SizePreference::Auto, results).unwrap();

        let [at60, at30] = [probe(&hd60, 300, Some(29.5)), probe(&hd30, 150, Some(22.5))];
        for results in [[at60.clone(), at30.clone()], [at30.clone(), at60.clone()]] {
            let choice = pick(&results);
            assert_eq!(choice.candidate, hd60);
            assert_eq!(choice.p95_age_ms, Some(29.5), "the stored age is the plain one");
        }
        let much_newer = probe(&hd30, 150, Some(12.0));
        assert_eq!(pick(&[at60.clone(), much_newer]).candidate, hd30);

        // A detector that manages 20 pictures per second makes the camera rate worthless.
        let slow = |result: ProbeResult| ProbeResult { inference_results: 100, ..result };
        assert_eq!(pick(&[slow(at60), slow(at30)]).candidate, hd30);

        // The same sum decides whether 720p is close enough to the best.
        let near = [probe(&small, 300, Some(20.0)), probe(&hd30, 150, Some(8.0))];
        assert_eq!(pick(&near).candidate, hd30);
        let far = [probe(&small, 300, Some(20.0)), probe(&hd30, 150, Some(18.0))];
        assert_eq!(pick(&far).candidate, small);
    }

    #[test]
    fn failed_probes_are_rejected() {
        let (hd60, small) = two_candidates();
        let p = SelectPolicy::default();
        let mut broken = probe(&hd60, 300, Some(20.0));
        broken.failure = Some(ProbeFailure::BrokenGeometry);
        let stalled = probe(&small, 0, Some(10.0));
        let err = choose(&p, SizePreference::Auto, &[broken.clone(), stalled]).unwrap_err();
        assert!(err.to_string().contains("BrokenGeometry") && err.to_string().contains("Stall"), "{err}");

        let mut config = probe(&small, 300, Some(30.0));
        config.failure = Some(ProbeFailure::Configuration);
        let ok = probe(&small, 300, Some(45.0));
        let choice = choose(&p, SizePreference::Auto, &[broken, config, ok]).unwrap();
        assert_eq!(choice.p95_age_ms, Some(45.0));
    }

    fn key(identity: &str) -> SettingsKey {
        SettingsKey {
            identity: identity.to_owned(),
            lens_id: "zz:main".to_owned(),
            crop: Rect { x: 0, y: 375, width: 4000, height: 2250 },
            rotation: Rotation::R90,
            capability_revision: "rev-a".to_owned(),
            decoder: "nvh264dec".to_owned(),
        }
    }

    #[test]
    fn second_identity_does_not_inherit_cached_settings() {
        let (hd60, _) = two_candidates();
        let choice =
            choose(&SelectPolicy::default(), SizePreference::Auto, &[probe(&hd60, 300, Some(35.0))]).unwrap();
        let mut cache = SettingsCache::default();
        cache.store(key("phone-1"), choice.clone());
        assert_eq!(cache.lookup(&key("phone-1")), Some(&choice));
        assert_eq!(cache.lookup(&key("phone-2")), None);

        let variants = [
            SettingsKey { lens_id: "aa:tele".into(), ..key("phone-1") },
            SettingsKey { crop: Rect { x: 0, y: 0, width: 4000, height: 3000 }, ..key("phone-1") },
            SettingsKey { rotation: Rotation::R270, ..key("phone-1") },
            SettingsKey { capability_revision: "rev-b".into(), ..key("phone-1") },
            SettingsKey { decoder: "avdec_h264".into(), ..key("phone-1") },
        ];
        for k in &variants {
            assert_eq!(cache.lookup(k), None, "{k:?}");
        }

        let restored = SettingsCache::from_json(&cache.to_json().unwrap()).unwrap();
        assert_eq!(restored, cache);
        assert_eq!(restored.lookup(&key("phone-2")), None);
        assert!(SettingsCache::from_json("not json").is_err());

        assert!(cache.invalidate(&key("phone-1")));
        assert!(!cache.invalidate(&key("phone-1")));
        assert!(cache.is_empty());
    }

    #[test]
    fn an_offer_covers_ordinary_modes_and_advertised_high_speed_pairs() {
        let mut l = lens(
            "x",
            Facing::Back,
            vec![mode(1280, 720, Some(60)), mode(640, 360, Some(30))],
            &[(15, 30), (60, 60)],
        );
        l.high_speed = vec![
            HighSpeedMode { size: S720, fps: FpsRange { min: 30, max: 120 } },
            HighSpeedMode { size: size(1920, 1080), fps: FpsRange { min: 240, max: 240 } },
        ];
        let caps = phone(vec![l.clone()], vec![all_sizes_encoder(120.0)]);
        let p = SelectPolicy::default();
        // The offer is the same candidate that the ranking makes.
        assert_eq!(offered(&caps, &l, S720, 60, false, &p).as_ref(), Some(&plan(&caps, &p)[0]));
        for (s, fps, high_speed, want) in [
            (S720, 30, false, true),
            (S720, 120, false, false),
            (S720, 120, true, true),
            (S720, 60, true, false),
            (size(640, 360), 60, false, false),
            (size(960, 540), 30, false, false),
            // Advertised by the camera, but no encoder keeps up with it.
            (size(1920, 1080), 240, true, false),
        ] {
            let got = offered(&caps, &l, s, fps, high_speed, &p);
            assert_eq!(got.is_some(), want, "{s:?}@{fps} high speed {high_speed}");
            assert!(got.is_none_or(|c| c.request.high_speed == high_speed && c.request.fps == fps));
        }
        assert_eq!(
            offered_modes(&caps, &l, &p),
            "1280x720@60/30/24/15, 640x360@30/24/15, 1280x720@120 (high speed)"
        );
        l.modes.clear();
        l.high_speed.clear();
        assert_eq!(offered_modes(&caps, &l, &p), "none");
    }

    #[test]
    fn the_newest_entry_of_a_phone_is_found_without_crop_and_rotation() {
        let (hd60, small) = two_candidates();
        let policy = SelectPolicy::default();
        let choice = |c: &Candidate| choose(&policy, SizePreference::Auto, &[probe(c, 300, None)]).unwrap();
        let portrait = key("phone-1");
        let landscape = SettingsKey { rotation: Rotation::R0, ..key("phone-1") };
        let mut cache = SettingsCache::default();
        cache.store(portrait.clone(), choice(&hd60));
        cache.store(landscape.clone(), choice(&small));
        cache.store(key("phone-2"), choice(&hd60));
        cache.store(SettingsKey { decoder: "avdec_h264".into(), ..key("phone-1") }, choice(&hd60));

        let of = |cache: &SettingsCache, k: &SettingsKey| -> Vec<Rotation> {
            cache
                .newest(&k.identity, &k.lens_id, &k.capability_revision, &k.decoder)
                .map(|(k, _)| k.rotation)
                .collect()
        };
        assert_eq!(of(&cache, &key("phone-1")), [Rotation::R0, Rotation::R90]);
        cache.store(portrait, choice(&hd60));
        assert_eq!(of(&cache, &key("phone-1")), [Rotation::R90, Rotation::R0], "stored again means newest");
        for other in [
            SettingsKey { identity: "phone-3".into(), ..key("phone-1") },
            SettingsKey { lens_id: "aa:tele".into(), ..key("phone-1") },
            SettingsKey { capability_revision: "rev-b".into(), ..key("phone-1") },
            SettingsKey { decoder: "other".into(), ..key("phone-1") },
        ] {
            assert!(of(&cache, &other).is_empty(), "{other:?}");
        }
    }

    #[test]
    fn the_cache_is_bounded_and_refuses_another_version() {
        let (hd60, _) = two_candidates();
        let choice =
            choose(&SelectPolicy::default(), SizePreference::Auto, &[probe(&hd60, 300, None)]).unwrap();
        let mut cache = SettingsCache::default();
        for i in 0..MAX_CACHE_ENTRIES + 3 {
            cache.store(key(&format!("phone-{i}")), choice.clone());
        }
        assert_eq!(cache.len(), MAX_CACHE_ENTRIES);
        assert_eq!(cache.lookup(&key("phone-2")), None, "the oldest entries go first");
        assert!(cache.lookup(&key("phone-3")).is_some());

        let json = cache.to_json().unwrap();
        assert_eq!(SettingsCache::from_json(&json).unwrap(), cache);
        let other = json.replacen("\"version\":1", "\"version\":2", 1);
        assert_ne!(other, json);
        assert!(SettingsCache::from_json(&other).is_err());
        assert!(SettingsCache::from_json(r#"{"entries":[]}"#).is_err(), "no version");
    }

    #[test]
    fn plan_session_reuses_matching_cache_and_falls_back_to_probe_otherwise() {
        let caps = phone(
            vec![
                lens(
                    "zz:main",
                    Facing::Back,
                    vec![mode(1280, 720, Some(60)), mode(640, 360, Some(60))],
                    &[(30, 30), (60, 60)],
                ),
                lens("aa:tele", Facing::Back, vec![mode(1280, 720, Some(30))], &[(30, 30)]),
            ],
            vec![all_sizes_encoder(60.0)],
        );
        let policy = SelectPolicy::default();
        let expected_main = candidates(&caps, &caps.lenses[0], &policy).unwrap();
        let expected_tele = candidates(&caps, &caps.lenses[1], &policy).unwrap();
        let choice =
            choose(&policy, SizePreference::Auto, &[probe(&expected_main[0], 300, Some(35.0))]).unwrap();
        let base_key = key("phone-1");
        let mut cache = SettingsCache::default();

        // Missing cache falls back to probing.
        assert_eq!(
            plan_session(&cache, &base_key, &caps, &LensChoice::Auto, &policy).unwrap(),
            ModePlan::Probe(expected_main.clone())
        );

        // Matching entry hits cache.
        cache.store(base_key.clone(), choice.clone());
        assert_eq!(
            plan_session(&cache, &base_key, &caps, &LensChoice::Auto, &policy).unwrap(),
            ModePlan::Cached(choice)
        );

        // Changed decoder, revision, crop, rotation, or identity misses cache and probes.
        let misses = [
            SettingsKey { identity: "phone-2".into(), ..base_key.clone() },
            SettingsKey { crop: Rect { x: 0, y: 0, width: 4000, height: 3000 }, ..base_key.clone() },
            SettingsKey { rotation: Rotation::R270, ..base_key.clone() },
            SettingsKey { capability_revision: "rev-b".into(), ..base_key.clone() },
            SettingsKey { decoder: "avdec_h264".into(), ..base_key.clone() },
        ];
        for k in &misses {
            assert_eq!(
                plan_session(&cache, k, &caps, &LensChoice::Auto, &policy).unwrap(),
                ModePlan::Probe(expected_main.clone()),
                "{k:?}"
            );
        }

        // Bumped PhoneCaps capability_revision invalidates reuse even if caller still holds old key.
        let mut bumped = caps.clone();
        bumped.capability_revision = "rev-b".into();
        assert_eq!(
            plan_session(&cache, &base_key, &bumped, &LensChoice::Auto, &policy).unwrap(),
            ModePlan::Probe(expected_main.clone())
        );

        // Mismatched explicit lens misses cache and probes the requested lens.
        assert_eq!(
            plan_session(&cache, &base_key, &caps, &LensChoice::Id("aa:tele".into()), &policy).unwrap(),
            ModePlan::Probe(expected_tele)
        );
        // Unknown lens errors rather than hitting cache.
        assert!(matches!(
            plan_session(&cache, &base_key, &caps, &LensChoice::Id("missing".into()), &policy),
            Err(CapsError::UnknownLens { .. })
        ));

        // After invalidating on startup failure, next plan falls back to probing.
        assert!(cache.invalidate(&base_key));
        assert_eq!(
            plan_session(&cache, &base_key, &caps, &LensChoice::Auto, &policy).unwrap(),
            ModePlan::Probe(expected_main)
        );
    }
}
