//! Finds the camera mode for a paired phone: probes the candidates once, remembers the winner and
//! reuses it (docs/ANDROID-CAMERA-DESIGN.md, "Negotiate every phone", points 3 to 5).
//!
//! Pure state machine: time arrives as nanoseconds, and the caller performs the returned commands
//! in order. What pictures arrive is counted in a `Tally`, which the media threads fill.

use std::collections::HashSet;

use super::caps::{
    candidates, choose, offered, offered_modes, select_lens, Candidate, Choice, LensChoice, ProbeFailure,
    ProbeResult, SelectPolicy, SettingsCache, SettingsKey, SizePreference,
};
use super::timing::Spread;
use super::types::{LensCaps, ModeRequest, PhoneCaps, Rect, Rotation, Size};

/// So many gaps are forgiven per mode. With more, waiting for a better link might never end.
const MAX_GAPS: u32 = 3;
/// Without an accepted picture for this long, a sample pauses. The slowest rate is 15 per second.
const PAUSE_NS: i64 = 200_000_000;

/// How long the phone and the media connection may take, in nanoseconds.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// `select` to `configured`. The phone does not report a failed camera configuration.
    pub configured_ns: i64,
    /// `configured` to the first accepted picture.
    pub first_picture_ns: i64,
    /// The same for the first mode of a session, which also sets up the media connection.
    pub very_first_picture_ns: i64,
    /// The same for any mode while the decoder is starting: a busy PC is not the phone's fault.
    pub decoder_start_ns: i64,
    /// Without an accepted picture for this long, a running mode has stopped delivering.
    pub silence_ns: i64,
    /// Without a picture and a message for this long, the phone is out of reach. It answers a ping
    /// every 200 ms.
    pub gap_ns: i64,
    /// The first `configured` to the media connection: offer, answer and ICE.
    pub connection_ns: i64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            configured_ns: 5_000_000_000,
            first_picture_ns: 5_000_000_000,
            very_first_picture_ns: 10_000_000_000,
            decoder_start_ns: 30_000_000_000,
            silence_ns: 2_000_000_000,
            gap_ns: 1_000_000_000,
            connection_ns: 15_000_000_000,
        }
    }
}

/// Work for the caller, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Select(ModeRequest),
    /// Print this line.
    Say(String),
    /// Write the cache to its file.
    Save,
    /// End the session. With `retry` a new one can mend it, so the phone may reconnect.
    End {
        reason: String,
        retry: bool,
    },
}

/// What the phone's `configured` says about the running mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Applied {
    pub crop: Rect,
    pub rotation: Rotation,
    /// `GeometryError::is_broken_geometry`.
    pub broken: bool,
}

/// What the receiver sees at a tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Seen {
    /// `None` between `select` and its `configured`.
    pub configured: Option<Applied>,
    pub media_up: bool,
    /// An IDR of the running mode went into the decoder, and no picture has come out since.
    pub decoder_starting: bool,
    /// Time since the phone last said anything.
    pub since_message_ns: i64,
    /// Pictures inferred, and those of them with a target, since the program started.
    pub inferred: u64,
    pub tracked: u64,
}

/// Counts the pictures of the running mode.
#[derive(Default)]
pub struct Tally {
    last_accepted_ns: Option<i64>,
    /// Open only while a candidate is sampled.
    window: Option<Window>,
}

struct Window {
    sensor_ns: HashSet<i64>,
    encoded: u64,
    decoded: u64,
    ages: Spread,
    /// When the last picture was accepted, or the window opened.
    last_ns: i64,
    paused_ns: i64,
}

impl Window {
    /// Call for every accepted picture and at the end.
    fn progress(&mut self, now_ns: i64) {
        let since_last = now_ns - self.last_ns;
        if since_last >= PAUSE_NS {
            self.paused_ns += since_last;
        }
        self.last_ns = now_ns;
    }
}

impl Tally {
    /// Call when the phone has configured a new mode.
    pub fn new_mode(&mut self) {
        *self = Self::default();
    }

    /// A picture of the current mode passed the media gate.
    pub fn accepted(&mut self, now_ns: i64) {
        self.last_accepted_ns = Some(now_ns);
        if let Some(w) = &mut self.window {
            w.progress(now_ns);
        }
    }

    pub fn captured(&mut self, sensor_ns: i64) {
        if let Some(w) = &mut self.window {
            w.sensor_ns.insert(sensor_ns);
        }
    }

    pub fn encoded(&mut self) {
        if let Some(w) = &mut self.window {
            w.encoded += 1;
        }
    }

    pub fn decoded(&mut self) {
        if let Some(w) = &mut self.window {
            w.decoded += 1;
        }
    }

    /// The age of an accepted picture whose timing can be trusted.
    pub fn aged(&mut self, age_ns: i64) {
        if let Some(w) = &mut self.window {
            w.ages.add(age_ns);
        }
    }

    /// The sensor timestamps and p95 age in the open window.
    #[cfg(all(test, feature = "phone-rtc-gst"))]
    pub(super) fn sampled(&self) -> (usize, Option<f64>) {
        let w = self.window.as_ref().unwrap();
        (w.sensor_ns.len(), w.ages.percentile(95))
    }

    pub(super) fn open(&mut self, now_ns: i64) {
        self.window = Some(Window {
            sensor_ns: HashSet::new(),
            encoded: 0,
            decoded: 0,
            ages: Spread::new(),
            last_ns: now_ns,
            paused_ns: 0,
        });
    }

    fn silent(&self, now_ns: i64, limit_ns: i64) -> bool {
        self.last_accepted_ns.is_none_or(|last| now_ns - last >= limit_ns)
    }
}

/// Why the current mode was selected.
enum Goal {
    /// `--phone-rtc-mode`.
    Fixed,
    /// It won an earlier probe. `second`: the first entry was for another crop or rotation.
    Cached { key: SettingsKey, choice: Choice, second: bool },
    /// It is the next candidate.
    Probe,
    /// It won the probe of this session.
    Winner(Choice),
    /// No candidate passed the probe; this one delivered pictures.
    Fallback,
}

#[derive(Clone, Copy)]
enum Step {
    /// Waiting for `configured`.
    Configuring {
        since: i64,
    },
    /// The mode before this one was refused at its `configured`. `select` must wait until the media
    /// connection is up: the phone negotiates it once per session.
    Held,
    /// Waiting for the first accepted picture. The decoder was last seen starting at `decoder`.
    Starting {
        since: i64,
        decoder: i64,
    },
    WarmingUp {
        since: i64,
    },
    Sampling {
        since: i64,
        inferred: u64,
        tracked: u64,
    },
    Done,
}

struct Probed {
    result: ProbeResult,
    /// Pictures of the sample window with a target.
    tracked: u64,
}

/// One session with a phone.
struct Run {
    caps: PhoneCaps,
    lens: LensCaps,
    decoder: String,
    candidates: Vec<Candidate>,
    probed: Vec<Probed>,
    /// The first candidate that delivered a picture.
    delivered: Option<Candidate>,
    mode: Candidate,
    goal: Goal,
    step: Step,
    /// Set while the phone runs `mode` and it has not failed.
    applied: Option<Applied>,
    first_configured: Option<i64>,
    media_since: Option<i64>,
    /// The phone is out of reach now, and how often that has happened since `mode` was chosen.
    in_gap: bool,
    gaps: u32,
}

impl Run {
    fn key(&self, identity: &str, applied: Applied) -> SettingsKey {
        SettingsKey {
            identity: identity.to_owned(),
            lens_id: self.lens.id.clone(),
            crop: applied.crop,
            rotation: applied.rotation,
            capability_revision: self.caps.capability_revision.clone(),
            decoder: self.decoder.clone(),
        }
    }

    /// Makes `mode` the current mode. If it already runs, it is not selected again.
    fn go(&mut self, goal: Goal, mode: Candidate, at: &Moment) -> Vec<Command> {
        let runs = self.applied.is_some() && self.mode == mode;
        self.goal = goal;
        self.mode = mode;
        self.gaps = 0;
        if runs {
            self.step = Step::Starting { since: at.now, decoder: at.now };
            return Vec::new();
        }
        self.applied = None;
        if self.first_configured.is_some() && !at.seen.media_up {
            self.step = Step::Held;
            return Vec::new();
        }
        self.select(at.now)
    }

    fn select(&mut self, now: i64) -> Vec<Command> {
        self.step = Step::Configuring { since: now };
        vec![Command::Select(self.mode.request.clone())]
    }
}

struct Moment<'a> {
    now: i64,
    seen: &'a Seen,
    tally: &'a mut Tally,
}

/// Chooses the mode of every session with one paired phone.
pub struct ModeProbe {
    policy: SelectPolicy,
    /// The paired phone. Never print it.
    identity: String,
    /// The size and rate of `--phone-rtc-mode`: no probe, and the cache is neither read nor written.
    fixed: Option<(Size, u32)>,
    cache: SettingsCache,
    pub limits: Limits,
    /// `None` before the phone's caps and after the end.
    run: Option<Run>,
}

impl ModeProbe {
    pub fn new(
        policy: SelectPolicy,
        identity: String,
        fixed: Option<(Size, u32)>,
        cache: SettingsCache,
    ) -> Self {
        Self { policy, identity, fixed, cache, limits: Limits::default(), run: None }
    }

    pub fn cache(&self) -> &SettingsCache {
        &self.cache
    }

    /// True while a mode is being selected, started or probed; its deadlines are kept here.
    pub fn pending(&self) -> bool {
        self.run.as_ref().is_some_and(|run| !matches!(run.step, Step::Done))
    }

    /// True while the pictures belong to a mode that is only being tried.
    pub fn probing(&self) -> bool {
        self.run
            .as_ref()
            .is_some_and(|run| matches!((&run.goal, run.step), (Goal::Probe, _) | (_, Step::Held)))
    }

    /// Call when the phone disconnected; `start` begins anew.
    pub fn disconnected(&mut self) {
        self.run = None;
    }

    /// Call with the caps of a newly connected phone and the decoder in use.
    pub fn start(&mut self, caps: &PhoneCaps, decoder: &str, now_ns: i64) -> Vec<Command> {
        let first = select_lens(caps, &LensChoice::Auto)
            .map_err(|e| e.to_string())
            .and_then(|lens| Ok((lens, self.first_mode(caps, lens, decoder)?)));
        let (lens, (goal, mode, candidates)) = match first {
            Ok(first) => first,
            Err(reason) => return vec![Command::End { reason, retry: false }],
        };
        let mut run = Run {
            caps: caps.clone(),
            lens: lens.clone(),
            decoder: decoder.to_owned(),
            candidates,
            probed: Vec::new(),
            delivered: None,
            mode,
            goal,
            step: Step::Done,
            applied: None,
            first_configured: None,
            media_since: None,
            in_gap: false,
            gaps: 0,
        };
        let commands = run.select(now_ns);
        self.run = Some(run);
        commands
    }

    /// Call often, and right after every message of the phone.
    pub fn tick(&mut self, now_ns: i64, seen: &Seen, tally: &mut Tally) -> Vec<Command> {
        let Some(mut run) = self.run.take() else { return Vec::new() };
        let commands = self.advance(&mut run, &mut Moment { now: now_ns, seen, tally });
        if !matches!(commands.last(), Some(Command::End { .. })) {
            self.run = Some(run);
        }
        commands
    }

    fn first_mode(
        &self,
        caps: &PhoneCaps,
        lens: &LensCaps,
        decoder: &str,
    ) -> Result<(Goal, Candidate, Vec<Candidate>), String> {
        if let Some((size, fps)) = self.fixed {
            let rotated = Size { width: size.height, height: size.width };
            let mode = [size, rotated]
                .into_iter()
                .flat_map(|s| [false, true].into_iter().map(move |hs| (s, hs)))
                .find_map(|(s, high_speed)| offered(caps, lens, s, fps, high_speed, &self.policy))
                .ok_or_else(|| {
                    let all = offered_modes(caps, lens, &self.policy);
                    format!("the phone does not offer {}x{}@{fps}; it offers: {all}", size.width, size.height)
                })?;
            return Ok((Goal::Fixed, mode, Vec::new()));
        }
        let candidates = candidates(caps, lens, &self.policy).map_err(|e| e.to_string())?;
        let cached = self
            .cache
            .newest(&self.identity, &lens.id, &caps.capability_revision, decoder)
            .find_map(|(key, choice)| {
                let goal = Goal::Cached { key: key.clone(), choice: choice.clone(), second: false };
                Some((goal, self.offered_again(caps, lens, choice)?))
            });
        let (goal, mode) = cached.unwrap_or_else(|| (Goal::Probe, candidates[0].clone()));
        Ok((goal, mode, candidates))
    }

    /// The mode of an earlier choice if the phone still offers it.
    fn offered_again(&self, caps: &PhoneCaps, lens: &LensCaps, choice: &Choice) -> Option<Candidate> {
        let ModeRequest { size, fps, high_speed, .. } = choice.candidate.request;
        if high_speed && !self.policy.high_speed_opt_in {
            return None;
        }
        offered(caps, lens, size, fps, high_speed, &self.policy)
    }

    fn advance(&mut self, run: &mut Run, at: &mut Moment) -> Vec<Command> {
        let (now, seen) = (at.now, at.seen);
        if seen.media_up {
            run.media_since.get_or_insert(now);
        } else if run.first_configured.is_some_and(|since| now - since >= self.limits.connection_ns) {
            let reason = "the phone's media connection did not come up".to_owned();
            return vec![Command::End { reason, retry: true }];
        }
        let gap_ns = self.limits.gap_ns;
        let in_gap = seen.since_message_ns >= gap_ns && at.tally.silent(now, gap_ns);
        run.gaps += u32::from(in_gap && !run.in_gap);
        run.in_gap = in_gap;
        if in_gap && run.gaps <= MAX_GAPS {
            // The gap is not the mode's fault, and a sample with it says nothing. The mode begins anew
            // when the phone is back; the session gives up a phone that stays away.
            match run.step {
                Step::Held | Step::Done => {}
                Step::Configuring { .. } => run.step = Step::Configuring { since: now },
                Step::Starting { .. } | Step::WarmingUp { .. } | Step::Sampling { .. } => {
                    at.tally.new_mode();
                    run.step = Step::Starting { since: now, decoder: now };
                }
            }
            return Vec::new();
        }
        match run.step {
            Step::Configuring { since } => match seen.configured {
                Some(applied) => {
                    run.first_configured.get_or_insert(now);
                    run.applied = Some(applied);
                    run.step = Step::Starting { since: now, decoder: now };
                    self.configured(run, applied, at)
                }
                None if now - since >= self.limits.configured_ns => {
                    self.failed(run, ProbeFailure::Configuration, at)
                }
                None => Vec::new(),
            },
            Step::Held if seen.media_up => run.select(now),
            Step::Held | Step::Done => Vec::new(),
            Step::Starting { since, mut decoder } => {
                if at.tally.last_accepted_ns.is_some() {
                    return self.started(run, now);
                }
                // Until the media connection is up, only its own deadline applies.
                let Some(media_since) = run.media_since else { return Vec::new() };
                let Limits { first_picture_ns, very_first_picture_ns, .. } = self.limits;
                let deadline = if since < media_since {
                    (since + very_first_picture_ns).max(media_since + first_picture_ns)
                } else {
                    since + first_picture_ns
                };
                if seen.decoder_starting {
                    decoder = now;
                    run.step = Step::Starting { since, decoder };
                }
                // A picture that came out of the decoder still has to be taken.
                let decoded = (decoder + self.limits.silence_ns).min(since + self.limits.decoder_start_ns);
                if now >= deadline.max(decoded) {
                    self.failed(run, ProbeFailure::Stall, at)
                } else {
                    Vec::new()
                }
            }
            Step::WarmingUp { .. } | Step::Sampling { .. }
                if at.tally.silent(now, self.limits.silence_ns) =>
            {
                self.failed(run, ProbeFailure::Stall, at)
            }
            Step::WarmingUp { since } => {
                if now - since >= seconds(self.policy.warmup_s) {
                    at.tally.open(now);
                    run.step = Step::Sampling { since: now, inferred: seen.inferred, tracked: seen.tracked };
                }
                Vec::new()
            }
            Step::Sampling { since, .. } => {
                if now - since >= seconds(self.policy.sample_s) {
                    self.probed(run, None, at)
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// The phone runs `run.mode` and has said how.
    fn configured(&mut self, run: &mut Run, applied: Applied, at: &mut Moment) -> Vec<Command> {
        if matches!(run.goal, Goal::Fixed) {
            return Vec::new();
        }
        if applied.broken {
            return self.failed(run, ProbeFailure::BrokenGeometry, at);
        }
        let Goal::Cached { key, second, .. } = &run.goal else { return Vec::new() };
        let real = run.key(&self.identity, applied);
        if *key == real {
            return Vec::new();
        }
        if !second {
            if let Some(choice) = self.cache.lookup(&real) {
                if let Some(mode) = self.offered_again(&run.caps, &run.lens, choice) {
                    let goal = Goal::Cached { key: real, choice: choice.clone(), second: true };
                    return run.go(goal, mode, at);
                }
            }
        }
        self.next(run, at)
    }

    /// The first picture of `run.mode` was accepted.
    fn started(&mut self, run: &mut Run, now: i64) -> Vec<Command> {
        run.step = Step::Done;
        match &run.goal {
            Goal::Probe => {
                run.step = Step::WarmingUp { since: now };
                run.delivered.get_or_insert_with(|| run.mode.clone());
                Vec::new()
            }
            Goal::Fallback => Vec::new(),
            Goal::Fixed => vec![Command::Say(format!("camera mode {} (fixed)", run.mode))],
            Goal::Cached { choice, .. } => vec![Command::Say(chosen_line(choice, "cached"))],
            Goal::Winner(choice) => {
                if let Some(applied) = run.applied {
                    self.cache.store(run.key(&self.identity, applied), choice.clone());
                }
                vec![Command::Say(chosen_line(choice, "probed")), Command::Save]
            }
        }
    }

    /// `run.mode` cannot be used.
    fn failed(&mut self, run: &mut Run, failure: ProbeFailure, at: &mut Moment) -> Vec<Command> {
        run.applied = None;
        let what = format!("{}: {}", run.mode, describe(failure));
        let mut commands = Vec::new();
        match &run.goal {
            Goal::Probe => return self.probed(run, Some(failure), at),
            Goal::Fixed => {
                return vec![Command::End { reason: format!("camera mode {what}"), retry: false }];
            }
            Goal::Fallback => {
                return vec![Command::End { reason: format!("camera mode {what}"), retry: true }];
            }
            Goal::Cached { key, .. } => {
                self.cache.invalidate(key);
                commands.push(Command::Say(format!("cached camera mode {what}; probing again")));
                commands.push(Command::Save);
                commands.extend(self.next(run, at));
            }
            Goal::Winner(_) => {
                commands.push(Command::Say(format!("chosen camera mode {what}; choosing again")));
                for probed in run.probed.iter_mut().filter(|p| p.result.candidate == run.mode) {
                    probed.result.failure = Some(failure);
                }
                commands.extend(self.decide(run, at));
            }
        }
        commands
    }

    /// The probe of `run.mode` is over.
    fn probed(&mut self, run: &mut Run, failure: Option<ProbeFailure>, at: &mut Moment) -> Vec<Command> {
        let mut window = at.tally.window.take();
        if let Some(w) = &mut window {
            w.progress(at.now);
        }
        let count = |n: fn(&Window) -> u64| window.as_ref().map_or(0, n);
        let (sample_s, inferred, tracked) = match run.step {
            Step::Sampling { since, inferred, tracked } => {
                ((at.now - since) as f64 / 1e9, at.seen.inferred - inferred, at.seen.tracked - tracked)
            }
            _ => (0.0, 0, 0),
        };
        let result = ProbeResult {
            candidate: run.mode.clone(),
            sample_s,
            paused_s: window.as_ref().map_or(0.0, |w| w.paused_ns as f64 / 1e9),
            unique_sensor_timestamps: count(|w| w.sensor_ns.len() as u64),
            encoded_pictures: count(|w| w.encoded),
            decoded_frames: count(|w| w.decoded),
            inference_results: inferred,
            p95_age_ms: window.as_ref().and_then(|w| w.ages.percentile(95)),
            tracking_quality_held: true,
            failure,
        };
        let mut commands = vec![Command::Say(probe_line(&result, tracked, &self.policy))];
        run.probed.push(Probed { result, tracked });
        commands.extend(self.next(run, at));
        commands
    }

    /// Probes the next candidate, or decides after the last one.
    fn next(&mut self, run: &mut Run, at: &mut Moment) -> Vec<Command> {
        match run.candidates.get(run.probed.len()).cloned() {
            Some(mode) => run.go(Goal::Probe, mode, at),
            None => self.decide(run, at),
        }
    }

    fn decide(&mut self, run: &mut Run, at: &mut Moment) -> Vec<Command> {
        let share = |p: &Probed| p.tracked as f64 / p.result.inference_results.max(1) as f64;
        let usable = run.probed.iter().filter(|p| p.result.rejection(&self.policy).is_none());
        let least = self.policy.min_tracked_fraction * usable.map(share).fold(0.0, f64::max);
        for probed in &mut run.probed {
            // An empty scene (`least` is 0) says nothing about the mode.
            probed.result.tracking_quality_held = share(probed) >= least;
        }
        let results: Vec<ProbeResult> = run.probed.iter().map(|p| p.result.clone()).collect();
        match (choose(&self.policy, SizePreference::Auto, &results), run.delivered.clone()) {
            (Ok(choice), _) => {
                let mode = choice.candidate.clone();
                run.go(Goal::Winner(choice), mode, at)
            }
            (Err(e), Some(mode)) => {
                let notice = format!("warning: {e}; the preview stays on {mode}, which is not remembered");
                let mut commands = vec![Command::Say(notice)];
                commands.extend(run.go(Goal::Fallback, mode, at));
                commands
            }
            (Err(e), None) => vec![Command::End { reason: e.to_string(), retry: false }],
        }
    }
}

fn seconds(s: f64) -> i64 {
    (s * 1e9) as i64
}

fn describe(failure: ProbeFailure) -> &'static str {
    match failure {
        ProbeFailure::Configuration => "the phone did not configure it",
        ProbeFailure::BrokenGeometry => "its geometry is broken",
        ProbeFailure::Stall => "it delivered no pictures or too few",
    }
}

fn age(p95_age_ms: Option<f64>) -> String {
    p95_age_ms.map_or("unknown".to_owned(), |ms| format!("{ms:.1} ms"))
}

fn probe_line(result: &ProbeResult, tracked: u64, policy: &SelectPolicy) -> String {
    let rates = result.rates();
    let failure = result.rejection(policy).map(|f| format!("; failed: {}", describe(f))).unwrap_or_default();
    let compared = result.age_before_next_ms();
    let compared =
        compared.map(|ms| format!(", {ms:.1} ms with the time to the next result")).unwrap_or_default();
    format!(
        "probe {}: sensor {:.1}, encoded {:.1}, decoded {:.1}, inference {:.1} per s, target in {tracked} of \
         {}; p95 age {}{compared}{failure}",
        result.candidate,
        rates.sensor_fps,
        rates.encoded_fps,
        rates.decoded_fps,
        rates.inference_fps,
        result.inference_results,
        age(result.p95_age_ms),
    )
}

fn chosen_line(choice: &Choice, source: &str) -> String {
    let unverified = if choice.latency_verified { "" } else { " (latency unverified)" };
    format!(
        "camera mode {} ({source}): measured {:.1} pictures/s, p95 age {}{unverified}",
        choice.candidate,
        choice.delivered_fps(),
        age(choice.p95_age_ms)
    )
}

#[cfg(test)]
mod tests {
    use super::super::types::{
        EncoderCaps, EncoderSizeCaps, Facing, FpsRange, HighSpeedMode, ModeCaps, SensorTimebase,
    };
    use super::*;

    const MS: i64 = 1_000_000;
    const TICK: i64 = 10 * MS;
    const DECODER: &str = "nvh264dec";

    fn size(width: u32, height: u32) -> Size {
        Size { width, height }
    }

    /// Offers 1280x720 and 960x540 at 60, 30 and 24, and 1280x720 at 120 as high speed, so the
    /// candidates are 1280x720@60, 1280x720@30 and 960x540@60.
    fn caps() -> PhoneCaps {
        let sizes = [size(1280, 720), size(960, 540)];
        PhoneCaps {
            lenses: vec![LensCaps {
                id: "x".into(),
                facing: Facing::Back,
                active_array: size(4000, 3000),
                sensor_orientation: Rotation::R90,
                physical_size_mm: None,
                pixel_array: None,
                focal_lengths_mm: Vec::new(),
                max_digital_zoom: None,
                ae_fps_ranges: vec![FpsRange { min: 24, max: 60 }],
                modes: sizes.map(|size| ModeCaps { size, min_frame_duration_ns: Some(16_666_666) }).to_vec(),
                high_speed: vec![HighSpeedMode {
                    size: size(1280, 720),
                    fps: FpsRange { min: 120, max: 120 },
                }],
                stabilization_off_supported: true,
                timebase: SensorTimebase::Realtime,
            }],
            encoders: vec![EncoderCaps {
                name: "enc".into(),
                hardware: true,
                low_latency: true,
                bitrate_min_bps: 1,
                bitrate_max_bps: 40_000_000,
                sizes: sizes.map(|size| EncoderSizeCaps { size, max_fps: Some(120.0) }).to_vec(),
            }],
            capability_revision: "rev-a".into(),
        }
    }

    const LANDSCAPE: Applied = Applied {
        crop: Rect { x: 0, y: 375, width: 4000, height: 2250 },
        rotation: Rotation::R0,
        broken: false,
    };
    const PORTRAIT: Applied = Applied { rotation: Rotation::R90, ..LANDSCAPE };
    const BROKEN: Applied = Applied { broken: true, ..LANDSCAPE };

    /// What the phone delivers for a while.
    #[derive(Clone, Copy)]
    struct Stream {
        fps: f64,
        age_ms: Option<i64>,
        /// Share of the pictures in which the tracker has a target.
        tracked: f64,
    }

    const GOOD: Stream = Stream { fps: 60.0, age_ms: Some(40), tracked: 0.0 };

    /// The phone, the media path and the tracker around a `ModeProbe`.
    struct Rig {
        probe: ModeProbe,
        tally: Tally,
        seen: Seen,
        now: i64,
        pictures: f64,
        tracked: f64,
        selects: Vec<String>,
        lines: Vec<String>,
        saves: usize,
        end: Option<(String, bool)>,
    }

    impl Rig {
        fn with(policy: SelectPolicy, fixed: Option<(Size, u32)>, cache: SettingsCache) -> Self {
            Rig {
                probe: ModeProbe::new(policy, "secret-phone".into(), fixed, cache),
                tally: Tally::default(),
                seen: Seen::default(),
                now: 1_000 * MS,
                pictures: 0.0,
                tracked: 0.0,
                selects: Vec::new(),
                lines: Vec::new(),
                saves: 0,
                end: None,
            }
        }

        fn start(cache: SettingsCache) -> Self {
            Self::with(SelectPolicy::default(), None, cache).connect(&caps())
        }

        fn fixed(size: Size, fps: u32) -> Self {
            Self::with(SelectPolicy::default(), Some((size, fps)), probed_cache()).connect(&caps())
        }

        fn connect(mut self, caps: &PhoneCaps) -> Self {
            let commands = self.probe.start(caps, DECODER, self.now);
            self.perform(commands);
            self
        }

        fn perform(&mut self, commands: Vec<Command>) {
            for command in commands {
                assert!(self.end.is_none(), "{command:?} after the end");
                match command {
                    Command::Select(mode) => {
                        assert!(
                            self.seen.configured.is_none() || self.seen.media_up,
                            "select while the first offer is negotiated"
                        );
                        self.seen.configured = None;
                        let hs = if mode.high_speed { " hs" } else { "" };
                        self.selects.push(format!("{}@{}{hs}", mode.size.height, mode.fps));
                    }
                    Command::Say(line) => {
                        assert!(!line.contains("secret-phone"), "{line}");
                        self.lines.push(line);
                    }
                    Command::Save => self.saves += 1,
                    Command::End { reason, retry } => self.end = Some((reason, retry)),
                }
            }
        }

        fn tick(&mut self) {
            let commands = self.probe.tick(self.now, &self.seen, &mut self.tally);
            self.perform(commands);
        }

        /// Time passes without a picture, while the phone answers the pings.
        fn wait(&mut self, ms: i64) {
            for _ in 0..ms * MS / TICK {
                self.now += TICK;
                self.seen.since_message_ns = self.now % (200 * MS);
                self.tick();
            }
        }

        /// Time passes without anything from the phone.
        fn gap(&mut self, ms: i64) {
            for _ in 0..ms * MS / TICK {
                self.now += TICK;
                self.seen.since_message_ns += TICK;
                self.tick();
            }
            self.seen.since_message_ns = 0;
        }

        fn configured(&mut self, applied: Applied) {
            assert!(self.seen.configured.is_none(), "nothing was selected");
            self.seen.configured = Some(applied);
            self.tally.new_mode();
            self.tick();
        }

        fn connected(&mut self) {
            self.now += TICK;
            self.seen.media_up = true;
            self.tick();
        }

        fn deliver(&mut self, stream: Stream, ms: i64) {
            for _ in 0..ms * MS / TICK {
                self.now += TICK;
                self.pictures += stream.fps * TICK as f64 / 1e9;
                while self.pictures >= 1.0 {
                    self.pictures -= 1.0;
                    self.tally.captured(self.now + self.seen.inferred as i64);
                    self.tally.encoded();
                    self.tally.decoded();
                    self.tally.accepted(self.now);
                    if let Some(age_ms) = stream.age_ms {
                        self.tally.aged(age_ms * MS);
                    }
                    self.seen.inferred += 1;
                    self.tracked += stream.tracked;
                    self.seen.tracked = self.tracked as u64;
                }
                self.tick();
            }
        }

        /// One candidate from `configured` to the end of its sample window.
        fn probe_one(&mut self, stream: Stream) {
            self.configured(LANDSCAPE);
            if !self.seen.media_up {
                self.connected();
            }
            self.deliver(stream, 7_400);
        }

        fn selected(&self) -> &str {
            self.selects.last().unwrap()
        }

        fn line(&self) -> &str {
            self.lines.last().unwrap()
        }
    }

    /// The cache after a session that chose 1280x720@60 in landscape.
    fn probed_cache() -> SettingsCache {
        let mut rig = Rig::start(SettingsCache::default());
        for _ in 0..3 {
            rig.probe_one(GOOD);
        }
        rig.configured(LANDSCAPE);
        rig.deliver(GOOD, 100);
        assert_eq!((rig.saves, rig.probe.cache().len()), (1, 1));
        rig.probe.cache().clone()
    }

    fn cached_modes(cache: &SettingsCache) -> Vec<(Rotation, String)> {
        cache
            .newest("secret-phone", "x", "rev-a", DECODER)
            .map(|(k, c)| (k.rotation, c.candidate.to_string()))
            .collect()
    }

    #[test]
    fn every_candidate_is_probed_and_an_earlier_winner_is_selected_again() {
        let mut rig = Rig::start(SettingsCache::default());
        assert_eq!(rig.selects, ["720@60"]);
        rig.configured(LANDSCAPE);
        rig.wait(300);
        rig.connected();
        rig.wait(200);
        // Warm-up counts from the first picture, and what arrives during it is not sampled.
        rig.deliver(Stream { age_ms: Some(500), ..GOOD }, 1_900);
        rig.deliver(GOOD, 5_000);
        assert!(rig.lines.is_empty() && rig.selects.len() == 1);
        rig.deliver(GOOD, 200);
        assert_eq!(rig.lines.len(), 1);
        assert!(
            rig.line().starts_with(
                "probe 1280x720@60: sensor 60.0, encoded 60.0, decoded 60.0, inference 60.0 per s, target in 0"
            ),
            "{}",
            rig.line()
        );
        assert!(
            rig.line().ends_with("; p95 age 40.0 ms, 56.7 ms with the time to the next result"),
            "{}",
            rig.line()
        );
        assert_eq!(rig.selects, ["720@60", "720@30"]);
        rig.probe_one(Stream { fps: 30.0, age_ms: Some(42), ..GOOD });
        assert!(rig.probe.pending() && rig.probe.probing() && rig.selected() == "540@60");
        rig.probe_one(Stream { age_ms: Some(39), ..GOOD });
        assert_eq!(rig.lines.len(), 3);

        assert_eq!(rig.selects, ["720@60", "720@30", "540@60", "720@60"]);
        assert!(rig.probe.pending() && !rig.probe.probing(), "the winner is not a probe any more");
        assert_eq!(rig.saves, 0, "it has not started yet");
        rig.wait(500);
        rig.configured(PORTRAIT);
        assert!(rig.probe.pending());
        rig.deliver(GOOD, 100);
        assert!(!rig.probe.pending() && !rig.probe.probing());
        assert_eq!(rig.line(), "camera mode 1280x720@60 (probed): measured 60.0 pictures/s, p95 age 40.0 ms");
        assert_eq!((rig.lines.len(), rig.saves), (4, 1));
        assert_eq!(cached_modes(rig.probe.cache()), [(Rotation::R90, "1280x720@60".to_owned())]);
        rig.wait(60_000);
        assert_eq!((rig.selects.len(), rig.lines.len(), rig.end), (4, 4, None), "the machine is done");
    }

    #[test]
    fn a_winner_that_runs_already_is_not_selected_again() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.probe_one(Stream { age_ms: Some(60), ..GOOD });
        rig.probe_one(Stream { fps: 30.0, age_ms: Some(70), ..GOOD });
        rig.probe_one(Stream { age_ms: Some(40), ..GOOD });
        assert_eq!(rig.selects.len(), 3);
        assert!(!rig.probe.pending() && !rig.probe.probing());
        assert!(rig.line().starts_with("camera mode 960x540@60 (probed)"), "{}", rig.line());
        assert_eq!(cached_modes(rig.probe.cache()), [(Rotation::R0, "960x540@60".to_owned())]);
        assert!(rig.tally.window.is_none(), "nothing is counted after the probe");
    }

    #[test]
    fn unknown_timing_is_said_and_the_choice_stays_unverified() {
        let mut rig = Rig::start(SettingsCache::default());
        for _ in 0..3 {
            rig.probe_one(Stream { age_ms: None, ..GOOD });
        }
        assert!(rig.line().ends_with("; p95 age unknown"), "{}", rig.line());
        rig.probe_one(GOOD);
        assert!(rig.line().ends_with("p95 age unknown (latency unverified)"), "{}", rig.line());
    }

    #[test]
    fn a_mode_that_is_not_configured_is_skipped_after_five_seconds() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.wait(4_900);
        assert_eq!(rig.selects.len(), 1);
        rig.wait(200);
        assert_eq!(rig.selects, ["720@60", "720@30"]);
        assert!(rig.line().contains("sensor 0.0") && rig.line().contains("the phone did not configure it"));
        rig.probe_one(GOOD);
        rig.wait(5_100);
        // The only usable one no longer runs.
        assert_eq!(rig.selects, ["720@60", "720@30", "540@60", "720@30"]);
        assert!(rig.end.is_none());
    }

    #[test]
    fn broken_geometry_skips_a_mode_at_once() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.probe_one(GOOD);
        rig.configured(BROKEN);
        assert_eq!(rig.selects, ["720@60", "720@30", "540@60"]);
        assert!(rig.line().contains("its geometry is broken"), "{}", rig.line());
    }

    #[test]
    fn a_mode_refused_before_the_connection_is_up_is_left_only_after_it() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.configured(BROKEN);
        rig.wait(3_000);
        assert_eq!(rig.selects.len(), 1);
        assert!(rig.probe.pending() && rig.probe.probing());
        rig.connected();
        assert_eq!(rig.selects, ["720@60", "720@30"]);
        // It had the connection from the start, so it gets the usual five seconds.
        rig.configured(LANDSCAPE);
        rig.wait(5_100);
        assert_eq!(rig.selected(), "540@60");
    }

    #[test]
    fn the_first_mode_gets_ten_seconds_and_the_next_ones_five() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.configured(LANDSCAPE);
        rig.wait(1_000);
        rig.connected();
        rig.wait(8_800);
        assert_eq!(rig.selects.len(), 1);
        rig.deliver(GOOD, 7_200);
        assert_eq!(rig.selects, ["720@60", "720@30"]);
        assert!(!rig.line().contains("failed"), "{}", rig.line());
        rig.configured(LANDSCAPE);
        rig.wait(4_900);
        assert_eq!(rig.selects.len(), 2);
        rig.wait(200);
        assert_eq!(rig.selects, ["720@60", "720@30", "540@60"]);
        assert!(rig.line().ends_with("failed: it delivered no pictures or too few"), "{}", rig.line());
    }

    #[test]
    fn a_slow_decoder_start_does_not_count_against_the_mode() {
        // The second start of each ends just before the usual deadline.
        for (first, start_ms) in [(true, 20_000), (true, 9_300), (false, 20_000), (false, 4_300)] {
            let mut rig = Rig::start(SettingsCache::default());
            if !first {
                rig.probe_one(GOOD);
            }
            let selects = rig.selects.len();
            rig.configured(LANDSCAPE);
            rig.connected();
            rig.wait(500);
            rig.seen.decoder_starting = true;
            rig.wait(start_ms);
            // The picture is out, but the reader has not taken it yet.
            rig.seen.decoder_starting = false;
            rig.wait(1_500);
            assert_eq!(rig.selects.len(), selects);
            rig.deliver(GOOD, 7_200);
            assert_eq!(rig.selects.len(), selects + 1);
            assert!(!rig.line().contains("failed"), "{}", rig.line());
        }
    }

    #[test]
    fn a_decoder_that_never_delivers_is_given_up_after_thirty_seconds() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.configured(LANDSCAPE);
        rig.connected();
        rig.seen.decoder_starting = true;
        rig.wait(29_800);
        assert_eq!(rig.selects.len(), 1);
        rig.wait(300);
        assert_eq!(rig.selects, ["720@60", "720@30"]);
        assert!(rig.line().ends_with("failed: it delivered no pictures or too few"), "{}", rig.line());

        // What came out of the decoder was of no use, so the usual limit for a running mode applies.
        rig.configured(LANDSCAPE);
        rig.wait(10_000);
        rig.seen.decoder_starting = false;
        rig.wait(1_900);
        assert_eq!(rig.selects.len(), 2);
        rig.wait(200);
        assert_eq!(rig.selects.len(), 3);
        // A decoder that starts quickly changes nothing.
        rig.configured(LANDSCAPE);
        rig.seen.decoder_starting = true;
        rig.wait(1_000);
        rig.seen.decoder_starting = false;
        rig.wait(3_900);
        assert!(rig.end.is_none());
        rig.wait(200);
        assert!(rig.end.is_some());
    }

    #[test]
    fn a_slow_connection_does_not_count_against_the_first_mode() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.configured(LANDSCAPE);
        rig.wait(12_000);
        rig.connected();
        rig.wait(4_900);
        assert_eq!(rig.selects.len(), 1);
        rig.wait(200);
        assert_eq!(rig.selects.len(), 2);
    }

    #[test]
    fn a_mode_that_stops_delivering_is_skipped() {
        for running_ms in [500, 4_000] {
            let mut rig = Rig::start(SettingsCache::default());
            rig.configured(LANDSCAPE);
            rig.connected();
            rig.deliver(GOOD, running_ms);
            rig.wait(1_900);
            assert_eq!(rig.selects.len(), 1);
            rig.wait(200);
            assert_eq!(rig.selects, ["720@60", "720@30"]);
            assert!(rig.line().contains("failed: it delivered no pictures or too few"), "{}", rig.line());
        }
    }

    #[test]
    fn a_wifi_gap_does_not_count_against_the_mode() {
        // Before the first picture, in the warm-up and in the sample.
        for running_ms in [0, 500, 4_000] {
            let mut rig = Rig::start(SettingsCache::default());
            rig.configured(LANDSCAPE);
            rig.connected();
            rig.deliver(GOOD, running_ms);
            rig.gap(2_500);
            // The phone is heard again before the decoder has an IDR.
            rig.wait(1_000);
            rig.deliver(GOOD, 6_900);
            assert_eq!((rig.lines.len(), rig.selects.len()), (0, 1), "the warm-up did not start again");
            rig.deliver(GOOD, 200);
            assert!(rig.line().starts_with("probe 1280x720@60: sensor 60.0,"), "{}", rig.line());
            assert!(!rig.line().contains("failed"), "{}", rig.line());
            rig.probe_one(Stream { fps: 30.0, ..GOOD });
            rig.probe_one(GOOD);
            assert_eq!(rig.selects, ["720@60", "720@30", "540@60", "720@60"]);
        }
    }

    #[test]
    fn a_short_pause_in_the_sample_does_not_make_the_mode_look_slower() {
        // In the middle, and one that lasts until the sample is over.
        for (before_ms, gap_ms, wait_ms, after_ms) in [(4_000, 900, 300, 2_000), (6_300, 0, 900, 0)] {
            let mut rig = Rig::start(SettingsCache::default());
            rig.configured(LANDSCAPE);
            rig.connected();
            rig.deliver(GOOD, before_ms);
            rig.gap(gap_ms);
            rig.wait(wait_ms);
            rig.deliver(GOOD, after_ms);
            assert!(rig.line().contains("; p95 age 40.0 ms, 56."), "{}", rig.line());
            rig.probe_one(Stream { fps: 30.0, ..GOOD });
            rig.probe_one(GOOD);
            assert_eq!(rig.selected(), "720@60");
        }
    }

    #[test]
    fn a_link_that_keeps_failing_does_not_keep_the_probe_forever() {
        // With pictures in between, and without any.
        for (deliver_ms, wait_ms) in [(3_000, 0), (0, 3_900)] {
            let mut rig = Rig::start(SettingsCache::default());
            rig.configured(LANDSCAPE);
            rig.connected();
            let mut gaps = 0;
            while rig.selects.len() == 1 {
                assert!(gaps < 6);
                rig.deliver(GOOD, deliver_ms);
                rig.wait(wait_ms);
                rig.gap(1_100);
                gaps += 1;
            }
            assert!(gaps > 3, "the first three are forgiven");
            assert_eq!(rig.line().contains("failed"), deliver_ms == 0, "{}", rig.line());
            // The next mode is forgiven its own; the first of them is over.
            rig.configured(LANDSCAPE);
            for _ in 0..2 {
                rig.wait(3_900);
                rig.gap(1_100);
            }
            assert_eq!(rig.selects, ["720@60", "720@30"]);
        }
    }

    #[test]
    fn a_wifi_gap_does_not_count_against_a_chosen_mode() {
        let mut rig = Rig::start(probed_cache());
        rig.gap(2_500);
        rig.wait(4_000);
        rig.configured(LANDSCAPE);
        rig.connected();
        rig.gap(2_500);
        rig.wait(4_000);
        rig.deliver(GOOD, 100);
        assert!(rig.line().starts_with("camera mode 1280x720@60 (cached)"), "{}", rig.line());
        assert_eq!((rig.selects.len(), rig.probe.cache().len()), (1, 1));
    }

    #[test]
    fn a_mode_whose_pictures_do_not_come_back_after_a_gap_is_skipped() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.configured(LANDSCAPE);
        rig.connected();
        rig.deliver(GOOD, 500);
        rig.gap(2_500);
        rig.wait(4_900);
        assert_eq!(rig.selects.len(), 1);
        rig.wait(200);
        assert_eq!(rig.selects, ["720@60", "720@30"]);
    }

    #[test]
    fn without_a_connection_the_session_ends_and_may_be_tried_again() {
        for first in [LANDSCAPE, BROKEN] {
            let mut rig = Rig::start(SettingsCache::default());
            rig.configured(first);
            rig.wait(14_900);
            assert!(rig.end.is_none() && rig.selects.len() == 1);
            rig.wait(200);
            let (reason, retry) = rig.end.unwrap();
            assert!(retry && reason.contains("connection"), "{reason}");
            assert!(!rig.probe.pending());
        }
    }

    #[test]
    fn if_no_mode_passes_the_first_that_delivered_stays() {
        // Far too few pictures from every candidate, and none at all from the first.
        let poor = Stream { fps: 3.0, ..GOOD };
        let mut rig = Rig::start(SettingsCache::default());
        rig.configured(LANDSCAPE);
        rig.connected();
        rig.wait(10_100);
        rig.probe_one(poor);
        rig.probe_one(poor);
        assert_eq!(rig.selects, ["720@60", "720@30", "540@60", "720@30"]);
        assert!(rig.line().starts_with("warning: every probed mode failed"), "{}", rig.line());
        assert!(rig.line().contains("stays on 1280x720@30"), "{}", rig.line());
        assert!(!rig.probe.probing());
        rig.probe_one(poor);
        assert!(!rig.probe.pending());
        assert_eq!((rig.lines.len(), rig.saves, rig.probe.cache().len()), (4, 0, 0));

        // The preview mode that does not come back ends the session, but a new one may help.
        let mut rig = Rig::start(SettingsCache::default());
        (0..3).for_each(|_| rig.probe_one(poor));
        rig.wait(5_100);
        assert!(rig.end.is_some_and(|(_, retry)| retry));
    }

    #[test]
    fn a_running_mode_that_fails_the_probe_is_kept_without_a_new_select() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.wait(5_100);
        rig.wait(5_100);
        rig.probe_one(Stream { fps: 3.0, ..GOOD });
        assert_eq!(rig.selects, ["720@60", "720@30", "540@60"]);
        assert!(rig.line().contains("stays on 960x540@60"), "{}", rig.line());
        assert!(!rig.probe.pending() && rig.saves == 0);
    }

    #[test]
    fn without_a_single_picture_the_session_ends() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.wait(5_100);
        rig.configured(BROKEN);
        rig.connected();
        rig.configured(LANDSCAPE);
        rig.wait(5_100);
        let (reason, retry) = rig.end.unwrap();
        assert!(!retry, "it says why, and another session would do the same");
        for part in ["1280x720@60: Configuration", "1280x720@30: BrokenGeometry", "960x540@60: Stall"] {
            assert!(reason.contains(part), "{reason}");
        }
    }

    #[test]
    fn a_winner_that_does_not_start_again_makes_room_for_the_next_best() {
        let mut rig = Rig::start(SettingsCache::default());
        (0..3).for_each(|_| rig.probe_one(GOOD));
        assert_eq!(rig.selected(), "720@60");
        rig.wait(5_100);
        assert_eq!(rig.selected(), "720@30");
        rig.configured(LANDSCAPE);
        rig.deliver(GOOD, 100);
        assert!(rig.line().starts_with("camera mode 1280x720@30 (probed)"), "{}", rig.line());
        assert_eq!(cached_modes(rig.probe.cache()), [(Rotation::R0, "1280x720@30".to_owned())]);
    }

    #[test]
    fn a_mode_that_loses_the_target_does_not_win() {
        // The first mode would win on size and age, but holds the target too rarely.
        let run = |tracked: [f64; 3], factor: Option<f64>| {
            let mut policy = SelectPolicy::default();
            policy.min_tracked_fraction = factor.unwrap_or(policy.min_tracked_fraction);
            let mut rig = Rig::with(policy, None, SettingsCache::default()).connect(&caps());
            for (share, age_ms) in tracked.into_iter().zip([30, 50, 90]) {
                rig.probe_one(Stream { tracked: share, age_ms: Some(age_ms), ..GOOD });
            }
            rig.selected().to_owned()
        };
        assert_eq!(run([0.45, 1.0, 1.0], None), "720@30");
        assert_eq!(run([0.55, 1.0, 1.0], None), "720@60");
        assert_eq!(run([0.0, 0.2, 0.0], None), "720@30");
        assert_eq!(run([0.0, 0.0, 0.0], None), "720@60", "an empty scene says nothing");
        assert_eq!(run([0.55, 1.0, 1.0], Some(0.8)), "720@30");
    }

    #[test]
    fn a_cached_mode_runs_without_a_probe() {
        let cache = probed_cache();
        let mut rig = Rig::start(cache.clone());
        assert!(rig.probe.pending() && !rig.probe.probing());
        rig.configured(LANDSCAPE);
        rig.connected();
        rig.deliver(GOOD, 100);
        assert!(!rig.probe.pending());
        assert_eq!(
            rig.lines,
            ["camera mode 1280x720@60 (cached): measured 60.0 pictures/s, p95 age 40.0 ms"]
        );
        assert_eq!((rig.selects.len(), rig.saves), (1, 0));
        assert_eq!(*rig.probe.cache(), cache);
    }

    #[test]
    fn a_cached_mode_the_phone_no_longer_offers_is_not_used() {
        let mut restricted = caps();
        restricted.lenses[0].ae_fps_ranges = vec![FpsRange { min: 24, max: 30 }];
        let mut rig = Rig::with(SelectPolicy::default(), None, probed_cache()).connect(&restricted);
        assert_eq!(rig.selects, ["720@30"]);
        assert!(rig.probe.probing());
        rig.configured(LANDSCAPE);
        rig.connected();
        rig.deliver(GOOD, 7_100);
        assert_eq!(rig.selects, ["720@30", "540@30"]);
    }

    #[test]
    fn a_cached_high_speed_mode_needs_the_opt_in_again() {
        let opt_in = SelectPolicy { high_speed_opt_in: true, ..SelectPolicy::default() };
        let mut rig = Rig::with(opt_in.clone(), None, SettingsCache::default()).connect(&caps());
        rig.probe_one(Stream { age_ms: Some(60), ..GOOD });
        rig.probe_one(Stream { age_ms: Some(60), ..GOOD });
        assert_eq!(rig.selected(), "720@120 hs");
        rig.probe_one(Stream { fps: 90.0, age_ms: Some(20), ..GOOD });
        let cache = rig.probe.cache().clone();
        assert_eq!(cached_modes(&cache), [(Rotation::R0, "1280x720@120 (high speed)".to_owned())]);
        assert_eq!(Rig::with(opt_in, None, cache.clone()).connect(&caps()).selects, ["720@120 hs"]);
        assert_eq!(Rig::start(cache).selects, ["720@60"]);
    }

    #[test]
    fn another_rotation_uses_the_entry_measured_for_it() {
        // Landscape has 1280x720@60; portrait gets 960x540@60, which makes it the newest entry.
        let mut rig = Rig::start(probed_cache());
        rig.configured(PORTRAIT);
        rig.connected();
        assert!(rig.probe.probing(), "1280x720@60 runs already and is the first candidate");
        assert_eq!(rig.selects, ["720@60"]);
        rig.deliver(Stream { age_ms: Some(60), ..GOOD }, 7_100);
        rig.configured(PORTRAIT);
        rig.deliver(Stream { age_ms: Some(60), ..GOOD }, 7_100);
        rig.configured(PORTRAIT);
        rig.deliver(GOOD, 7_100);
        let cache = rig.probe.cache().clone();
        let both = [(Rotation::R90, "960x540@60".to_owned()), (Rotation::R0, "1280x720@60".to_owned())];
        assert_eq!(cached_modes(&cache), both, "the entry of the other rotation stays");

        // The phone is back in landscape. Its offer arrives two seconds after `configured`.
        let mut rig = Rig::start(cache.clone());
        assert_eq!(rig.selects, ["540@60"]);
        rig.configured(LANDSCAPE);
        rig.wait(2_000);
        assert_eq!(rig.selects.len(), 1);
        rig.connected();
        assert_eq!(rig.selects, ["540@60", "720@60"]);
        rig.configured(LANDSCAPE);
        rig.deliver(GOOD, 100);
        assert_eq!(rig.lines.len(), 1);
        assert!(rig.line().starts_with("camera mode 1280x720@60 (cached)"), "{}", rig.line());
        assert_eq!(*rig.probe.cache(), cache);
    }

    #[test]
    fn a_rotation_without_an_entry_is_probed_after_the_connection_is_up() {
        // The newest entry is not the first candidate, so the probe needs another mode.
        let mut rig = Rig::start(SettingsCache::default());
        rig.probe_one(Stream { age_ms: Some(60), ..GOOD });
        rig.probe_one(Stream { age_ms: Some(60), ..GOOD });
        rig.probe_one(GOOD);
        let mut rig = Rig::start(rig.probe.cache().clone());
        assert_eq!(rig.selects, ["540@60"]);
        rig.configured(PORTRAIT);
        assert!(rig.probe.probing());
        rig.wait(2_000);
        assert_eq!(rig.selects.len(), 1);
        rig.connected();
        assert_eq!(rig.selects, ["540@60", "720@60"]);
        (0..3).for_each(|_| rig.probe_one(GOOD));
        assert_eq!(rig.selected(), "720@60");
    }

    #[test]
    fn a_phone_that_turns_at_every_select_is_probed_in_the_end() {
        let mut cache = probed_cache();
        let landscape = cache.newest("secret-phone", "x", "rev-a", DECODER).next();
        let (key, choice) = landscape.map(|(k, c)| (k.clone(), c.clone())).unwrap();
        let small = offered(&caps(), &caps().lenses[0], size(960, 540), 60, false, &SelectPolicy::default());
        cache.store(
            SettingsKey { rotation: Rotation::R90, ..key },
            Choice { candidate: small.unwrap(), ..choice },
        );
        let mut rig = Rig::start(cache);
        assert_eq!(rig.selects, ["540@60"]);
        rig.configured(LANDSCAPE);
        rig.connected();
        assert_eq!(rig.selected(), "720@60");
        rig.configured(PORTRAIT);
        assert!(rig.probe.probing() && rig.selects.len() == 2);
    }

    #[test]
    fn a_cached_mode_that_fails_to_start_is_forgotten_and_probed() {
        for failure in ["configuration", "geometry", "stall"] {
            let mut rig = Rig::start(probed_cache());
            match failure {
                "configuration" => rig.wait(5_100),
                "geometry" => {
                    rig.configured(BROKEN);
                    rig.connected();
                }
                _ => {
                    rig.configured(LANDSCAPE);
                    rig.connected();
                    rig.wait(10_100);
                }
            }
            assert_eq!((rig.probe.cache().len(), rig.saves), (0, 1), "{failure}");
            assert_eq!(rig.selects, ["720@60", "720@60"], "{failure}");
            assert!(rig.line().starts_with("cached camera mode 1280x720@60: "), "{}", rig.line());
            assert!(rig.probe.probing());
            (0..3).for_each(|_| rig.probe_one(GOOD));
            rig.probe_one(GOOD);
            assert_eq!((rig.probe.cache().len(), rig.saves), (1, 2), "{failure}");
        }
    }

    #[test]
    fn a_fixed_mode_is_neither_probed_nor_cached() {
        let before = probed_cache();
        for (want, fps) in [("540@30", 30), ("540@24", 24), ("540@60", 60)] {
            let mut rig = Rig::fixed(size(960, 540), fps);
            assert_eq!(rig.selects, [want]);
            assert!(rig.probe.pending() && !rig.probe.probing());
            // The owner chose it, so only the usual warning about its geometry applies.
            rig.configured(BROKEN);
            rig.connected();
            rig.deliver(GOOD, 100);
            assert!(!rig.probe.pending());
            assert_eq!(rig.lines, [format!("camera mode 960x{want} (fixed)")]);
            assert_eq!((rig.selects.len(), rig.saves), (1, 0));
            assert_eq!(*rig.probe.cache(), before);
        }
    }

    #[test]
    fn a_fixed_mode_opts_in_to_high_speed_only_if_no_ordinary_mode_fits() {
        assert_eq!(Rig::fixed(size(1280, 720), 60).selects, ["720@60"]);
        assert_eq!(Rig::fixed(size(1280, 720), 120).selects, ["720@120 hs"]);
    }

    #[test]
    fn a_fixed_mode_matches_portrait_rotated_dimensions() {
        let mut portrait = caps();
        for m in &mut portrait.lenses[0].modes {
            m.size = Size { width: m.size.height, height: m.size.width };
        }
        for e in &mut portrait.encoders {
            for s in &mut e.sizes {
                s.size = Size { width: s.size.height, height: s.size.width };
            }
        }
        let rig = Rig::with(SelectPolicy::default(), Some((size(1280, 720), 60)), probed_cache())
            .connect(&portrait);
        assert_eq!(rig.selects, ["1280@60"]);
        assert!(rig.end.is_none());
    }

    #[test]
    fn a_fixed_mode_that_is_not_offered_or_does_not_start_ends_the_session() {
        let rig = Rig::fixed(size(1920, 1080), 30);
        assert!(rig.selects.is_empty() && !rig.probe.pending());
        assert_eq!(
            rig.end,
            Some((
                "the phone does not offer 1920x1080@30; it offers: 1280x720@60/30/24, 960x540@60/30/24, \
                 1280x720@120 (high speed)"
                    .to_owned(),
                false
            ))
        );
        let mut rig = Rig::fixed(size(1280, 720), 120);
        rig.wait(5_100);
        let (reason, _) = rig.end.unwrap();
        assert_eq!(reason, "camera mode 1280x720@120 (high speed): the phone did not configure it");
        assert_eq!(rig.saves, 0);
    }

    #[test]
    fn a_phone_without_a_usable_mode_ends_the_session() {
        let mut none = caps();
        none.lenses[0].modes.clear();
        let rig = Rig::with(SelectPolicy::default(), None, probed_cache()).connect(&none);
        assert!(rig.end.is_some_and(|(reason, retry)| !retry && reason.contains("no usable mode")));
        none.lenses.clear();
        let rig = Rig::with(SelectPolicy::default(), None, probed_cache()).connect(&none);
        assert!(rig.end.is_some_and(|(reason, _)| reason.contains("no camera lens")));
    }

    #[test]
    fn a_disconnect_clears_the_way_for_the_next_connection() {
        let mut rig = Rig::start(SettingsCache::default());
        rig.probe_one(GOOD);
        rig.probe.disconnected();
        assert!(!rig.probe.pending() && !rig.probe.probing());
        rig.wait(20_000);
        assert_eq!(rig.selects.len(), 2);
        rig.seen = Seen { configured: None, media_up: false, ..rig.seen };
        let mut rig = rig.connect(&caps());
        assert_eq!(rig.selected(), "720@60");
        rig.configured(LANDSCAPE);
        rig.wait(14_000);
        assert!(rig.end.is_none(), "the deadlines count from the new connection");
    }
}
