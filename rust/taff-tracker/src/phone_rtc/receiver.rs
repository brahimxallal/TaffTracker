//! phone-rtc media receiver on GStreamer `webrtcbin`, plus a same-host self-test sender.
//!
//! Pipeline: webrtcbin -> rtph264depay -> caps(au) -> h264parse -> nvh264dec | avdec_h264 -> appsink.
//! Signalling and media gating run through `session::Session`. Every SDP, candidate and the
//! selected ICE pair goes through the `session` policy checks. Nothing here prints SDP,
//! candidates or addresses.

use std::collections::VecDeque;
use std::net::Ipv4Addr;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use gst::prelude::*;
use gst_webrtc::{WebRTCICEConnectionState, WebRTCSDPType, WebRTCSessionDescription, WebRTCStatsType};
use gstreamer as gst;
use gstreamer_app as gst_app;
use gstreamer_sdp as gst_sdp;
use gstreamer_video as gst_video;
use gstreamer_webrtc as gst_webrtc;
use taff_core::camera::CameraModel;

use super::caps::SettingsCache;
use super::frames::{repack, YuvLayout};
use super::geometry::{GeometryError, StreamGeometry};
use super::probe::{Applied, Command, ModeProbe, Seen, Tally};
use super::proto::{Body, CandidateLine, Envelope, Health, IceCandidate, Sdp};
use super::session::{
    check_selected_pair, Action, CandidateType, Event, LanPolicy, SelectedPair, Session, SessionError, State,
    Transport, MAX_EARLY_CANDIDATES,
};
use super::sps::without_reorder_delay;
use super::timing::{
    DecodeQueue, InboundQuality, LatencySummary, PartSummary, RtpKey, TimingConfig, TimingDetail,
    TimingEstimator, SPREAD_MAX_MS,
};
use super::types::{
    ColorMatrix, ColorRange, ConfiguredStream, EncoderCaps, EncoderSizeCaps, Facing, FpsRange, Generation,
    LensCaps, ModeCaps, ModeRequest, PhoneCaps, Rect, Rotation, SensorTimebase, Size, StreamOrientation,
};
use crate::capture::{Frame, InferenceCounts, PixelFormat, Source, TimingSource, YuvMatrix, YuvRange};
use crate::clock::now_ns;

const FIRST_FRAME_TIMEOUT: Duration = Duration::from_secs(10);
const FRAME_TIMEOUT: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(50);
const PROMISE_TIMEOUT: Duration = Duration::from_secs(5);
const TICK_INTERVAL: Duration = Duration::from_millis(100);
const PING_INTERVAL: Duration = Duration::from_millis(200);
const HEALTH_INTERVAL: Duration = Duration::from_millis(500);
const PAIR_RECHECK_INTERVAL: Duration = Duration::from_secs(1);
const ICE_GRACE_NS: i64 = 2_000_000_000;
const MAX_TRACKED_IDR_PTS: usize = 64;
/// Bounds each queue between the phone's connection and the signalling thread.
pub const MAX_QUEUED_INPUTS: usize = 64;

/// One legacy signalling message on the `Signal` seam.
#[derive(Debug)]
pub enum Signal {
    Sdp(Sdp),
    Ice(IceCandidate),
}

/// One event arriving on the `Session`-driven control seam. A message comes with its arrival time.
#[derive(Debug)]
pub enum SessionInput {
    Connected { session: String },
    Disconnected,
    Message(Envelope, i64),
}

/// Why a session ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    pub reason: String,
    /// A new session would end the same way, so the phone was told to stop.
    pub fatal: bool,
}

/// What the signalling thread waits for.
enum Wake {
    Input(SessionInput),
    InputsClosed,
    ReferenceLost,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub jitter_latency_ms: u32,
    pub policy: LanPolicy,
}

/// Chooses the camera mode of a paired phone. Without it the receiver takes `choose_mode`'s.
pub struct Modes {
    probe: ModeProbe,
    /// Puts the cache where the next session finds it.
    save: Box<dyn FnMut(&SettingsCache) + Send>,
    counts: Arc<InferenceCounts>,
    decoder: &'static str,
}

impl Modes {
    pub fn new(
        probe: ModeProbe,
        save: Box<dyn FnMut(&SettingsCache) + Send>,
        counts: Arc<InferenceCounts>,
    ) -> Self {
        Self { probe, save, counts, decoder: "" }
    }

    fn start(&mut self, rtc: &gst::Element, shared: &Shared, caps: &PhoneCaps) {
        let commands = self.probe.start(caps, self.decoder, now_ns());
        self.perform(rtc, shared, commands);
    }

    fn tick(&mut self, rtc: &gst::Element, shared: &Shared) {
        let seen = {
            let s = shared.session.lock().unwrap();
            let broken = matches!(s.geometry(), Some(Err(e)) if e.is_broken_geometry());
            Seen {
                configured: s.configured().map(|c| Applied { crop: c.crop, rotation: c.rotation, broken }),
                media_up: s.media_connected(),
                decoder_starting: shared.decoder_starting(&s),
                since_message_ns: now_ns() - s.last_feedback_ns(),
                inferred: self.counts.inferred.load(SeqCst),
                tracked: self.counts.tracked.load(SeqCst),
            }
        };
        let commands = self.probe.tick(now_ns(), &seen, &mut shared.tally.lock().unwrap());
        self.perform(rtc, shared, commands);
    }

    fn perform(&mut self, rtc: &gst::Element, shared: &Shared, commands: Vec<Command>) {
        for command in commands {
            match command {
                Command::Select(mode) => select_mode(rtc, shared, mode),
                Command::Say(line) => eprintln!("phone-rtc: {line}"),
                Command::Save => (self.save)(self.probe.cache()),
                Command::End { reason, retry: false } => stop_session(rtc, shared, reason),
                Command::End { reason, retry: true } => abandon_session(rtc, shared, reason),
            }
        }
        let probing = self.probe.probing();
        if shared.probing.swap(probing, SeqCst) && !probing {
            // The latency split at the end of the run is about the chosen mode.
            shared.timing.lock().unwrap().restart_split();
        }
        shared.mode_pending.store(self.probe.pending(), SeqCst);
    }
}

struct Shared {
    /// The program ends. A session that ends by itself sets `fault` instead.
    stop: Arc<AtomicBool>,
    session: Mutex<Session>,
    out: Mutex<mpsc::Sender<Envelope>>,
    early_local: Mutex<Vec<IceCandidate>>,
    offer_applied: AtomicBool,
    ice_connected: AtomicBool,
    pair_dirty: AtomicBool,
    pair_ok: AtomicBool,
    /// When this connection first had a selected pair that waited for the phone's `ice` message.
    unsignalled_since: Mutex<Option<i64>>,
    media_up: AtomicBool,
    reset_epoch: AtomicU64,
    reference_lost: AtomicBool,
    /// The signalling thread's inbox; unset while no such thread runs.
    wake: OnceLock<mpsc::SyncSender<Wake>>,
    /// webrtcbin's receive src pad, upstream of `depay_sink`, used to send RFC 4585 RTCP PLI
    /// without re-entering `depay_sink`'s loss-detection probe.
    rtc_src_pad: Mutex<Option<gst::Pad>>,
    pli_logged: AtomicBool,
    /// The IDRs that entered the decoder since the reference chain last broke.
    idr_pts: Mutex<VecDeque<u64>>,
    /// The picture whose packets are arriving, and the PTS they carry.
    last_picture: Mutex<Option<(RtpKey, u64)>>,
    /// The lowest PTS a picture of the current mode can have; older ones were still under way to or
    /// in the decoder when the phone configured it.
    first_pts: AtomicU64,
    /// The size of the pictures that go into the decoder, and the PTS of the latest that came out.
    parsed_size: Mutex<Option<Size>>,
    decoded_pts: AtomicU64,
    /// What the mode probe counts.
    tally: Mutex<Tally>,
    /// The mode probe is selecting, starting or measuring a mode and keeps the deadlines for it.
    mode_pending: AtomicBool,
    /// The current mode is only being tried.
    probing: AtomicBool,
    decode_queue: Mutex<DecodeQueue>,
    timing: Mutex<TimingEstimator>,
    inbound: Mutex<InboundQuality>,
    media_ssrc: AtomicU32,
    rtp_packets: AtomicU64,
    mapped_frames: AtomicU64,
    /// Those of them whose `frame_time` came after the picture.
    mapped_by_reference: AtomicU64,
    unmapped_frames: AtomicU64,
    last_uncertainty_ns: AtomicU64,
    rejected_remote: AtomicU64,
    rejected_local: AtomicU64,
    idr_requests: AtomicU64,
    stale_frames_dropped: AtomicU64,
    unverified_dropped: AtomicU64,
    fault: Mutex<Option<Fault>>,
    #[cfg(test)]
    geometry_notices: Mutex<Vec<String>>,
    #[cfg(test)]
    last_buffer_pts_ns: AtomicU64,
    #[cfg(test)]
    last_buffer_is_idr: AtomicBool,
    #[cfg(test)]
    packet_lost_events: AtomicU64,
    #[cfg(test)]
    pts_to_rtp_ts: Mutex<std::collections::HashMap<u64, u32>>,
    #[cfg(test)]
    parse_delta_units: AtomicU64,
}

/// What a frame needs to know about the stream it came from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FrameGeometry {
    id: Option<u64>,
    camera: Option<CameraModel>,
}

impl FrameGeometry {
    fn of(session: &Session) -> Self {
        match session.geometry() {
            Some(Ok(g)) => Self { id: Some(g.geometry_id()), camera: Some(g.camera()) },
            _ => Self { id: session.configured().map(|c| c.geometry_id), camera: None },
        }
    }
}

impl Shared {
    fn new(policy: LanPolicy, out: mpsc::Sender<Envelope>, stop: Arc<AtomicBool>) -> Self {
        Self {
            stop,
            session: Mutex::new(Session::new(policy)),
            out: Mutex::new(out),
            early_local: Mutex::new(Vec::new()),
            offer_applied: AtomicBool::new(false),
            ice_connected: AtomicBool::new(false),
            pair_dirty: AtomicBool::new(false),
            pair_ok: AtomicBool::new(false),
            unsignalled_since: Mutex::new(None),
            media_up: AtomicBool::new(false),
            reset_epoch: AtomicU64::new(0),
            reference_lost: AtomicBool::new(false),
            wake: OnceLock::new(),
            rtc_src_pad: Mutex::new(None),
            pli_logged: AtomicBool::new(false),
            idr_pts: Mutex::new(VecDeque::new()),
            last_picture: Mutex::new(None),
            first_pts: AtomicU64::new(0),
            parsed_size: Mutex::new(None),
            decoded_pts: AtomicU64::new(0),
            tally: Mutex::new(Tally::default()),
            mode_pending: AtomicBool::new(false),
            probing: AtomicBool::new(false),
            decode_queue: Mutex::new(DecodeQueue::default()),
            timing: Mutex::new(TimingEstimator::new(TimingConfig::default())),
            inbound: Mutex::new(InboundQuality::default()),
            media_ssrc: AtomicU32::new(0),
            rtp_packets: AtomicU64::new(0),
            mapped_frames: AtomicU64::new(0),
            mapped_by_reference: AtomicU64::new(0),
            unmapped_frames: AtomicU64::new(0),
            last_uncertainty_ns: AtomicU64::new(0),
            rejected_remote: AtomicU64::new(0),
            rejected_local: AtomicU64::new(0),
            idr_requests: AtomicU64::new(0),
            stale_frames_dropped: AtomicU64::new(0),
            unverified_dropped: AtomicU64::new(0),
            fault: Mutex::new(None),
            #[cfg(test)]
            geometry_notices: Mutex::new(Vec::new()),
            #[cfg(test)]
            last_buffer_pts_ns: AtomicU64::new(0),
            #[cfg(test)]
            last_buffer_is_idr: AtomicBool::new(false),
            #[cfg(test)]
            packet_lost_events: AtomicU64::new(0),
            #[cfg(test)]
            pts_to_rtp_ts: Mutex::new(std::collections::HashMap::new()),
            #[cfg(test)]
            parse_delta_units: AtomicU64::new(0),
        }
    }

    /// Ends the session; the first reason counts. `last_words` tell the phone that it is over for good.
    /// They have left when anybody can see the end, and after another end they never leave.
    fn fail(&self, reason: String, last_words: Vec<Envelope>) {
        self.fault.lock().unwrap().get_or_insert_with(|| {
            let fatal = !last_words.is_empty();
            for env in last_words {
                send_envelope(self, env);
            }
            Fault { reason: redact_sensitive(&reason), fatal }
        });
    }

    fn over(&self) -> bool {
        self.stop.load(SeqCst) || self.fault.lock().unwrap().is_some()
    }

    fn sync_media_up(&self, state: State) {
        self.media_up.store(matches!(state, State::WaitingForIdr | State::Streaming), SeqCst);
    }

    /// Sends an upstream GstForceKeyUnit into webrtcbin's receive pad so GStreamer transmits an
    /// RFC 4585 RTCP PLI to the remote peer. Needed for browser/iOS Safari WebRTC senders whose JS
    /// API cannot request a VideoToolbox IDR directly.
    fn request_pli(&self) {
        if let Some(pad) = self.rtc_src_pad.lock().unwrap().clone() {
            let ev = gst_video::UpstreamForceKeyUnitEvent::builder().all_headers(true).build();
            let accepted = pad.send_event(ev);
            if !self.pli_logged.swap(true, SeqCst) {
                eprintln!("phone-rtc: sent RTCP PLI upstream force-key-unit (accepted={accepted})");
            }
        }
    }

    /// Wakes the signalling thread, which asks the phone for an IDR. Safe on a streaming thread.
    fn request_recovery(&self) {
        if !self.reference_lost.swap(true, SeqCst) {
            if let Some(wake) = self.wake.get() {
                // A thread that still has a full inbox looks after each message of it.
                let _ = wake.try_send(Wake::ReferenceLost);
            }
        }
    }

    /// The streaming thread found the reference chain broken; only a later IDR mends it.
    fn chain_broken(&self) {
        self.idr_pts.lock().unwrap().clear();
        self.decode_queue.lock().unwrap().clear();
        self.request_recovery();
    }

    /// The media gate, plus the geometry of the accepted generation read under the same lock,
    /// so a mode change right after it cannot give the frame another geometry.
    fn accept_frame(&self, session: &str, generation: Generation) -> Option<FrameGeometry> {
        let s = self.session.lock().unwrap();
        s.accepts_frame(session, generation).then(|| {
            self.tally.lock().unwrap().accepted(now_ns());
            FrameGeometry::of(&s)
        })
    }

    /// An IDR of the current mode went into the decoder, and no picture has come out since. The size
    /// tells it from a late IDR of the mode before.
    fn decoder_starting(&self, session: &Session) -> bool {
        let idr = self.idr_pts.lock().unwrap().back().copied();
        idr.is_some_and(|idr| idr >= self.first_pts.load(SeqCst) && idr > self.decoded_pts.load(SeqCst))
            && *self.parsed_size.lock().unwrap() == session.configured().map(|c| c.size)
    }

    /// A connectivity check that overtakes the phone's `ice` message makes the phone's side of the
    /// pair peer-reflexive; libnice corrects that when the message arrives. Until then the pair is
    /// neither verified nor refused, for `ICE_GRACE_NS` from the first such pair of the connection.
    fn awaits_ice(&self, pair: &SelectedPair, policy: &LanPolicy, now: i64) -> bool {
        let signalled = SelectedPair { remote: CandidateType::Host, ..*pair };
        pair.remote == CandidateType::Prflx
            && check_selected_pair(&signalled, policy).is_ok()
            && now - *self.unsignalled_since.lock().unwrap().get_or_insert(now) < ICE_GRACE_NS
    }

    fn has_configured_size(&self, sample: &gst::Sample) -> bool {
        self.session.lock().unwrap().configured().map(|c| c.size) == sample.caps().and_then(picture_size)
    }

    fn session_snapshot(&self) -> (State, Option<String>, Generation) {
        let s = self.session.lock().unwrap();
        (s.state(), s.session_id().map(str::to_owned), s.generation())
    }
}

pub struct Receiver {
    pipeline: gst::Pipeline,
    appsink: gst_app::AppSink,
    shared: Arc<Shared>,
    signalling: Option<JoinHandle<()>>,
    forwarder: Option<JoinHandle<()>>,
    adapter: Option<JoinHandle<()>>,
    selftest: Option<SelfTest>,
    seq: u64,
    last_reset_epoch: u64,
    logged_caps: bool,
}

fn make(factory: &str) -> Result<gst::Element> {
    gst::ElementFactory::make(factory)
        .build()
        .with_context(|| format!("GStreamer element {factory} is missing"))
}

static DECODER: OnceLock<&str> = OnceLock::new();

/// Older versions of webrtcbin do not compare the sender's certificate with the one in the offer, so
/// whoever answers at the phone's address could send the pictures.
fn check_gstreamer(version: (u32, u32, u32)) -> Result<()> {
    if version < (1, 28, 5) {
        let (major, minor, micro) = version;
        bail!(
            "GStreamer {major}.{minor}.{micro} does not check that the pictures come from the paired phone; \
             install 1.28.5 or newer"
        );
    }
    Ok(())
}

/// The H.264 decoder that every session of this program uses. The first call opens NVDEC to see whether
/// it works. That can take seconds, so a source does it before a phone can connect.
pub(super) fn decoder() -> Result<&'static str> {
    gst::init().context("GStreamer init")?;
    let (major, minor, micro, _) = gst::version();
    check_gstreamer((major, minor, micro))?;
    Ok(DECODER.get_or_init(|| {
        let (decoder, why) = pick_decoder();
        eprintln!("phone-rtc: decoder {decoder} ({why})");
        decoder
    }))
}

fn pick_decoder() -> (&'static str, &'static str) {
    match gst::ElementFactory::make("nvh264dec").build() {
        Ok(dec) => {
            let ok = dec.set_state(gst::State::Ready).is_ok();
            let _ = dec.set_state(gst::State::Null);
            if ok {
                ("nvh264dec", "NVDEC available")
            } else {
                ("avdec_h264", "nvh264dec could not open NVDEC")
            }
        }
        Err(_) => ("avdec_h264", "nvh264dec is not installed"),
    }
}

/// UDP only: turn off ICE-TCP on webrtcbin's ICE agent (set by name; not in the 0.23 bindings).
fn disable_ice_tcp(rtc: &gst::Element) -> bool {
    let ice = rtc.property::<gst::glib::Object>("ice-agent");
    if ice.find_property("ice-tcp").is_some() {
        ice.set_property("ice-tcp", false);
        true
    } else {
        false
    }
}

fn webrtcbin(name: &str) -> Result<gst::Element> {
    let rtc = gst::ElementFactory::make("webrtcbin")
        .name(name)
        .property_from_str("bundle-policy", "max-bundle")
        .build()
        .context("GStreamer element webrtcbin is missing")?;
    if !disable_ice_tcp(&rtc) {
        eprintln!(
            "phone-rtc: warning: this GStreamer cannot disable ICE-TCP; TCP candidates are refused by policy"
        );
    }
    Ok(rtc)
}

fn is_sensitive_sdp_line(line: &str) -> bool {
    let t = line.trim_start();
    let lower = t.to_ascii_lowercase();
    lower.starts_with("a=candidate:")
        || lower.starts_with("candidate:")
        || lower.starts_with("v=0")
        || lower.starts_with("o=")
        || lower.starts_with("c=")
        || lower.starts_with("a=fingerprint:")
        || lower.starts_with("a=ice-pwd:")
        || lower.starts_with("a=ice-ufrag:")
}

fn is_ipv4_octet(s: &str) -> bool {
    !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit()) && s.parse::<u8>().is_ok()
}

fn parse_ipv4_at(bytes: &[u8], start: usize) -> Option<usize> {
    if start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'.') {
        return None;
    }
    let mut i = start;
    for oct in 0..4 {
        let seg_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let seg = std::str::from_utf8(&bytes[seg_start..i]).ok()?;
        if !is_ipv4_octet(seg) {
            return None;
        }
        if oct < 3 {
            if i >= bytes.len() || bytes[i] != b'.' {
                return None;
            }
            i += 1;
        }
    }
    if i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.') {
        return None;
    }
    // Consume optional :port suffix immediately attached to the IPv4 literal.
    if i + 1 < bytes.len() && bytes[i] == b':' && bytes[i + 1].is_ascii_digit() {
        let mut j = i + 1;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j - (i + 1) <= 5 && (j == bytes.len() || !bytes[j].is_ascii_alphanumeric()) {
            i = j;
        }
    }
    Some(i)
}

fn is_ipv6_char(b: u8) -> bool {
    b.is_ascii_hexdigit() || b == b':' || b == b'.' || b == b'%'
}

fn looks_like_ipv6(token: &str) -> bool {
    let base = token.split('%').next().unwrap_or(token);
    if !base.contains(':') {
        return false;
    }
    if base.contains("::") {
        let mut parts = base.split("::");
        let left = parts.next().unwrap_or("");
        let right = parts.next().unwrap_or("");
        if parts.next().is_some() {
            return false;
        }
        let ok_side = |side: &str| {
            side.is_empty()
                || side.split(':').all(|g| {
                    (!g.is_empty() && g.len() <= 4 && g.bytes().all(|b| b.is_ascii_hexdigit()))
                        || (g.contains('.') && parse_ipv4_at(g.as_bytes(), 0) == Some(g.len()))
                })
        };
        return ok_side(left) && ok_side(right);
    }
    let groups: Vec<&str> = base.split(':').collect();
    groups.len() == 8
        && groups.iter().all(|g| !g.is_empty() && g.len() <= 4 && g.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn parse_ipv6_at(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes[start] == b'[' {
        let close = bytes[start + 1..].iter().position(|&b| b == b']')? + start + 1;
        let inner = std::str::from_utf8(&bytes[start + 1..close]).ok()?;
        let stripped = inner.split('%').next().unwrap_or(inner);
        if looks_like_ipv6(stripped) {
            let mut end = close + 1;
            if end + 1 < bytes.len() && bytes[end] == b':' && bytes[end + 1].is_ascii_digit() {
                let mut j = end + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j - (end + 1) <= 5 {
                    end = j;
                }
            }
            return Some(end);
        }
        return None;
    }
    if start > 0 && bytes[start - 1].is_ascii_alphanumeric() {
        return None;
    }
    let mut end = start;
    while end < bytes.len() && (is_ipv6_char(bytes[end]) || bytes[end] == b'_' || bytes[end] == b'-') {
        end += 1;
    }
    // Trim trailing punctuation like '.' or ':' that belongs to surrounding prose.
    let mut trimmed_end = end;
    while trimmed_end > start && matches!(bytes[trimmed_end - 1], b'.' | b':') {
        if trimmed_end - start >= 2 && bytes[trimmed_end - 1] == b':' && bytes[trimmed_end - 2] == b':' {
            break;
        }
        trimmed_end -= 1;
    }
    if trimmed_end == start {
        return None;
    }
    let candidate = std::str::from_utf8(&bytes[start..trimmed_end]).ok()?;
    let (ip_part, zone_ok) = match candidate.split_once('%') {
        Some((ip, zone)) => (
            ip,
            !zone.is_empty() && zone.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
        ),
        None => (candidate, true),
    };
    if zone_ok && looks_like_ipv6(ip_part) {
        Some(trimmed_end)
    } else {
        None
    }
}

fn redact_line(line: &str) -> String {
    if is_sensitive_sdp_line(line) {
        return "<redacted>".to_string();
    }
    let lower = line.to_ascii_lowercase();
    let inline_cut = lower.find("a=candidate:").or_else(|| lower.find("candidate:"));
    let (scan, redacted_tail) = match inline_cut {
        Some(idx) => (&line[..idx], true),
        None => (line, false),
    };
    let bytes = scan.as_bytes();
    let mut out = String::with_capacity(scan.len() + if redacted_tail { 10 } else { 0 });
    let mut i = 0;
    while i < bytes.len() {
        if let Some(end) = parse_ipv6_at(bytes, i) {
            out.push_str("<ip>");
            i = end;
            continue;
        }
        if let Some(end) = parse_ipv4_at(bytes, i) {
            out.push_str("<ip>");
            i = end;
            continue;
        }
        let ch = scan[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    if redacted_tail {
        out.push_str("<redacted>");
    }
    out
}

/// Redacts IPv4/IPv6 literals and raw SDP/ICE-candidate lines before logging or storing errors.
pub(crate) fn redact_sensitive(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for chunk in text.split_inclusive('\n') {
        let (body, ending) = if let Some(b) = chunk.strip_suffix("\r\n") {
            (b, "\r\n")
        } else if let Some(b) = chunk.strip_suffix('\n') {
            (b, "\n")
        } else {
            (chunk, "")
        };
        out.push_str(&redact_line(body));
        out.push_str(ending);
    }
    if text.is_empty() {
        return String::new();
    }
    out
}

/// Extracts `(ssrc, rtp_timestamp)` from an RFC 3550 fixed RTP header (version 2, valid CSRC count).
pub(crate) fn parse_rtp_key(buf: &[u8]) -> Option<RtpKey> {
    if buf.len() < 12 || (buf[0] >> 6) != 2 {
        return None;
    }
    let cc = usize::from(buf[0] & 0x0f);
    if 12 + 4 * cc > buf.len() {
        return None;
    }
    let rtp_timestamp = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let ssrc = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
    Some(RtpKey { ssrc, rtp_timestamp })
}

/// Extracts an RFC 3550 fixed RTP header: `(ssrc, timestamp, sequence)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn parse_rtp_header(packet: &[u8]) -> Option<(u32, u32, u16)> {
    if packet.len() < 12 || (packet[0] >> 6) != 2 {
        return None;
    }
    let seq = u16::from_be_bytes([packet[2], packet[3]]);
    let timestamp = u32::from_be_bytes([packet[4], packet[5], packet[6], packet[7]]);
    let ssrc = u32::from_be_bytes([packet[8], packet[9], packet[10], packet[11]]);
    Some((ssrc, timestamp, seq))
}

fn map_colorimetry(
    matrix: gst_video::VideoColorMatrix,
    range: gst_video::VideoColorRange,
) -> (YuvMatrix, YuvRange, bool) {
    let (m, m_ok) = match matrix {
        gst_video::VideoColorMatrix::Bt601 => (YuvMatrix::Bt601, true),
        gst_video::VideoColorMatrix::Bt709 => (YuvMatrix::Bt709, true),
        _ => (YuvMatrix::Bt601, false),
    };
    let (r, r_ok) = match range {
        gst_video::VideoColorRange::Range16_235 => (YuvRange::Limited, true),
        gst_video::VideoColorRange::Range0_255 => (YuvRange::Full, true),
        _ => (YuvRange::Limited, false),
    };
    (m, r, m_ok && r_ok)
}

fn promise_reply_error(s: &gst::StructureRef) -> Option<String> {
    let val = s.value("error").ok()?;
    if let Ok(err) = val.get::<gst::glib::Error>() {
        return Some(redact_sensitive(err.message()));
    }
    val.serialize().ok().map(|g| redact_sensitive(&g))
}

/// Runs create-offer or create-answer and waits (bounded) for the description.
fn create_description(
    rtc: &gst::Element,
    signal: &str,
    field: &'static str,
) -> Result<WebRTCSessionDescription> {
    let (tx, rx) = mpsc::channel();
    let p = gst::Promise::with_change_func(move |reply| {
        let r = match reply {
            Ok(Some(s)) => {
                if let Some(err) = promise_reply_error(s) {
                    Err(err)
                } else {
                    s.get::<WebRTCSessionDescription>(field).map_err(|e| redact_sensitive(&e.to_string()))
                }
            }
            Ok(None) => Err("empty reply".to_string()),
            Err(e) => Err(format!("{e:?}")),
        };
        let _ = tx.send(r);
    });
    rtc.emit_by_name::<()>(signal, &[&None::<gst::Structure>, &p]);
    rx.recv_timeout(PROMISE_TIMEOUT)
        .map_err(|_| anyhow!("{signal} timed out"))?
        .map_err(|e| anyhow!("{signal} failed: {e}"))
}

/// Runs set-remote-description or set-local-description and waits (bounded) for completion.
fn set_description(rtc: &gst::Element, signal: &str, desc: &WebRTCSessionDescription) -> Result<()> {
    let (tx, rx) = mpsc::channel();
    let p = gst::Promise::with_change_func(move |reply| {
        let r = match reply {
            Ok(Some(s)) => match promise_reply_error(s) {
                Some(err) => Err(err),
                None => Ok(()),
            },
            Ok(None) => Ok(()),
            Err(e) => Err(format!("{e:?}")),
        };
        let _ = tx.send(r);
    });
    rtc.emit_by_name::<()>(signal, &[desc, &p]);
    rx.recv_timeout(PROMISE_TIMEOUT)
        .map_err(|_| anyhow!("{signal} timed out"))?
        .map_err(|e| anyhow!("{signal} failed: {e}"))
}

fn description(ty: WebRTCSDPType, sdp: &Sdp) -> Result<WebRTCSessionDescription> {
    let msg =
        gst_sdp::SDPMessage::parse_buffer(sdp.0.as_bytes()).map_err(|_| anyhow!("SDP does not parse"))?;
    Ok(WebRTCSessionDescription::new(ty, msg))
}

fn add_candidate(rtc: &gst::Element, c: &IceCandidate) {
    let line = c.candidate.0.strip_prefix("a=").unwrap_or(&c.candidate.0);
    rtc.emit_by_name::<()>("add-ice-candidate", &[&c.sdp_mline_index.unwrap_or(0), &line]);
}

fn ice_candidate(mline: u32, line: String) -> IceCandidate {
    IceCandidate { candidate: CandidateLine(line), sdp_mid: None, sdp_mline_index: Some(mline) }
}

fn get_stats(rtc: &gst::Element) -> Option<gst::Structure> {
    let (tx, rx) = mpsc::channel();
    let p = gst::Promise::with_change_func(move |reply| {
        let _ = tx.send(reply.ok().flatten().map(|s| s.to_owned()));
    });
    rtc.emit_by_name::<()>("get-stats", &[&None::<gst::Pad>, &p]);
    rx.recv_timeout(Duration::from_secs(2)).ok().flatten()
}

fn field_str(s: &gst::StructureRef, f: &str) -> String {
    s.value(f)
        .ok()
        .and_then(|v| v.serialize().ok())
        .map(|g| g.trim_matches('"').to_lowercase())
        .unwrap_or_default()
}

fn non_empty_str(s: &gst::StructureRef, f: &str) -> Option<String> {
    s.get::<String>(f).ok().filter(|v| !v.is_empty())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct StatEntry {
    stat_type: Option<WebRTCStatsType>,
    id: Option<String>,
    selected_candidate_pair_id: Option<String>,
    local_candidate_id: Option<String>,
    remote_candidate_id: Option<String>,
    candidate_type: Option<String>,
    address: Option<String>,
    protocol: Option<String>,
    selected: bool,
    nominated: bool,
    state: Option<String>,
}

fn parse_stat_entries(stats: &gst::StructureRef) -> Vec<StatEntry> {
    stats
        .iter()
        .filter_map(|(_, v)| v.get::<gst::Structure>().ok())
        .map(|s| StatEntry {
            stat_type: s.get::<WebRTCStatsType>("type").ok(),
            id: non_empty_str(&s, "id"),
            selected_candidate_pair_id: s.get::<String>("selected-candidate-pair-id").ok(),
            local_candidate_id: non_empty_str(&s, "local-candidate-id"),
            remote_candidate_id: non_empty_str(&s, "remote-candidate-id"),
            candidate_type: s.value("candidate-type").ok().map(|_| field_str(&s, "candidate-type")),
            address: s.value("address").ok().map(|_| field_str(&s, "address")),
            protocol: s.value("protocol").ok().map(|_| field_str(&s, "protocol")),
            selected: s.get::<bool>("selected").unwrap_or(false),
            nominated: s.get::<bool>("nominated").unwrap_or(false),
            state: s.value("state").ok().map(|_| field_str(&s, "state")),
        })
        .collect()
}

/// Picks the selected candidate-pair ID without falling back to an arbitrary pair.
fn select_pair_id(entries: &[StatEntry]) -> Option<&str> {
    if let Some(id) = entries
        .iter()
        .filter(|e| e.stat_type == Some(WebRTCStatsType::Transport))
        .find_map(|e| e.selected_candidate_pair_id.as_deref())
    {
        return (!id.is_empty()).then_some(id);
    }
    let mut explicit = entries.iter().filter(|e| {
        e.stat_type == Some(WebRTCStatsType::CandidatePair)
            && (e.selected || (e.nominated && e.state.as_deref() == Some("succeeded")))
    });
    let first = explicit.next()?;
    if explicit.next().is_some() {
        return None;
    }
    first.id.as_deref()
}

fn find_stat_entry<'a>(entries: &'a [StatEntry], id: &str) -> Option<&'a StatEntry> {
    entries.iter().find(|e| e.id.as_deref() == Some(id))
}

fn selected_pair_from_entries(entries: &[StatEntry]) -> Result<Option<SelectedPair>, &'static str> {
    let Some(pair_id) = select_pair_id(entries) else { return Ok(None) };
    let ends = find_stat_entry(entries, pair_id).and_then(|p| {
        let local = find_stat_entry(entries, p.local_candidate_id.as_deref()?)?;
        let remote = find_stat_entry(entries, p.remote_candidate_id.as_deref()?)?;
        Some((local, remote))
    });
    let Some((local, remote)) = ends else { return Ok(None) };
    let kind = |e: &StatEntry| match e.candidate_type.as_deref().unwrap_or("") {
        "host" => Ok(CandidateType::Host),
        "srflx" => Ok(CandidateType::Srflx),
        "prflx" => Ok(CandidateType::Prflx),
        "relay" => Ok(CandidateType::Relay),
        _ => Err("unknown candidate type in stats"),
    };
    let addr = |e: &StatEntry| {
        e.address
            .as_deref()
            .unwrap_or("")
            .parse::<Ipv4Addr>()
            .map_err(|_| "selected pair address is not IPv4")
    };
    let transport = match local.protocol.as_deref().unwrap_or("") {
        "udp" => Transport::Udp,
        "tcp" => Transport::Tcp,
        _ => return Err("unknown transport in stats"),
    };
    Ok(Some(SelectedPair {
        local: kind(local)?,
        remote: kind(remote)?,
        transport,
        local_address: addr(local)?,
        remote_address: addr(remote)?,
    }))
}

/// Packets lost on the way, also those that were sent again in time, and `jitter` (seconds) of
/// incoming stream `ssrc`. webrtcbin takes both numbers from the jitter buffer, so a packet that is
/// only late is not counted.
fn inbound_counters(stats: &gst::StructureRef, ssrc: u32) -> Option<(i64, f64)> {
    let stream = stats.iter().filter_map(|(_, v)| v.get::<gst::Structure>().ok()).find(|s| {
        s.get::<WebRTCStatsType>("type") == Ok(WebRTCStatsType::InboundRtp)
            && s.get::<u32>("ssrc") == Ok(ssrc)
    })?;
    let repaired = stream.get::<u64>("packets-repaired").unwrap_or(0);
    Some((stream.get::<i64>("packets-lost").ok()? + repaired as i64, stream.get("jitter").ok()?))
}

fn choose_mode(caps: &PhoneCaps) -> ModeRequest {
    let preferred = Size { width: 1280, height: 720 };
    if let Some(lens) = caps.lenses.first() {
        let size = lens
            .modes
            .iter()
            .find(|m| m.size == preferred)
            .or_else(|| lens.modes.first())
            .map(|m| m.size)
            .unwrap_or(preferred);
        let fps = lens.ae_fps_ranges.iter().map(|r| r.max).max().unwrap_or(60).min(60);
        return ModeRequest {
            lens_id: lens.id.clone(),
            size,
            fps,
            high_speed: false,
            bitrate_bps: 6_000_000,
        };
    }
    ModeRequest { lens_id: "0".into(), size: preferred, fps: 60, high_speed: false, bitrate_bps: 6_000_000 }
}

fn step_session(shared: &Shared, event: Event) -> Result<Vec<Action>, SessionError> {
    step_session_at(shared, event, now_ns())
}

fn step_session_at(shared: &Shared, event: Event, now: i64) -> Result<Vec<Action>, SessionError> {
    let mut s = shared.session.lock().unwrap();
    let had_geometry = s.geometry().is_some();
    let res = s.handle(event, now);
    if !had_geometry && s.geometry().is_some() {
        // A new mode: every picture so far is from the previous one.
        shared.idr_pts.lock().unwrap().clear();
        let first_pts = shared.last_picture.lock().unwrap().map_or(0, |(_, pts)| pts + 1);
        shared.first_pts.store(first_pts, SeqCst);
        shared.tally.lock().unwrap().new_mode();
    }
    shared.sync_media_up(s.state());
    shared.rejected_remote.store(s.rejected_candidates(), SeqCst);
    // Only the `configured` message sets a geometry, so this happens once per generation.
    let notices = match (s.configured(), s.geometry()) {
        (Some(configured), Some(geometry)) if !had_geometry => geometry_notices(configured, geometry),
        _ => Vec::new(),
    };
    drop(s);
    for notice in notices {
        eprintln!("phone-rtc: {notice}");
        #[cfg(test)]
        shared.geometry_notices.lock().unwrap().push(notice);
    }
    res
}

/// What the user should know about the geometry of a newly configured stream.
fn geometry_notices(
    configured: &ConfiguredStream,
    geometry: &Result<StreamGeometry, GeometryError>,
) -> Vec<String> {
    let mut notices = Vec::new();
    let rotation = u16::from(configured.rotation);
    match geometry {
        Ok(g) => {
            notices.push(format!(
                "camera geometry from the phone's lens data: FOV {:.1} x {:.1} deg, rotation {rotation} deg",
                g.hfov_deg(),
                g.vfov_deg()
            ));
            if g.geometry_id() != configured.geometry_id {
                notices.push(
                    "warning: contract drift: the phone's geometry ID differs from the one computed here, \
                     which is used"
                        .into(),
                );
            }
        }
        Err(e) if e.is_broken_geometry() => {
            notices.push(format!("warning: angles are not trustworthy, camera.fov is used: {e}"));
        }
        Err(e) => notices.push(format!("camera.fov is used: {e}")),
    }
    if configured.stream_orientation == StreamOrientation::Sensor && configured.rotation != Rotation::R0 {
        notices.push(format!(
            "the detector sees a sideways picture (it still needs a {rotation} deg turn), so detection will \
             be worse; mount the phone in landscape"
        ));
    }
    notices
}

fn send_envelope(shared: &Shared, env: Envelope) {
    if matches!(env.body, Body::RequestIdr) {
        shared.idr_requests.fetch_add(1, SeqCst);
        shared.request_pli();
    }
    let _ = shared.out.lock().unwrap().send(env);
}

fn flush_early_local(rtc: &gst::Element, shared: &Shared) {
    let pending = {
        let state = shared.session.lock().unwrap().state();
        if state < State::Probing {
            return;
        }
        std::mem::take(&mut *shared.early_local.lock().unwrap())
    };
    for c in pending {
        match step_session(shared, Event::LocalCandidate(c)) {
            Ok(actions) => execute_actions(rtc, shared, actions),
            Err(e) => shared.fail(format!("phone-rtc: local candidate error: {e}"), Vec::new()),
        }
    }
}

fn handle_remote_offer(rtc: &gst::Element, shared: &Shared, sdp: &Sdp, early_ice: &[IceCandidate]) {
    let desc = match description(WebRTCSDPType::Offer, sdp) {
        Ok(d) => d,
        Err(e) => {
            stop_session(rtc, shared, format!("offer refused: {e:#}"));
            return;
        }
    };
    if let Err(e) = set_description(rtc, "set-remote-description", &desc) {
        abandon_session(rtc, shared, format!("set-remote-description failed: {e:#}"));
        return;
    }
    shared.offer_applied.store(true, SeqCst);
    for c in early_ice {
        add_candidate(rtc, c);
    }
    let answer = match create_description(rtc, "create-answer", "answer") {
        Ok(a) => a,
        Err(e) => {
            abandon_session(rtc, shared, format!("create-answer failed: {e:#}"));
            return;
        }
    };
    let text = match answer.sdp().as_text() {
        Ok(t) => t,
        Err(_) => {
            abandon_session(rtc, shared, "answer SDP has no text form".into());
            return;
        }
    };
    match step_session(shared, Event::LocalAnswer(Sdp(text))) {
        Ok(actions) => {
            let mut answer_to_send = None;
            let mut others = Vec::new();
            for action in actions {
                match action {
                    Action::Send(env) if matches!(env.body, Body::Answer { .. }) => {
                        answer_to_send = Some(env);
                    }
                    other => others.push(other),
                }
            }
            if let Some(env) = answer_to_send {
                if let Err(e) = set_description(rtc, "set-local-description", &answer) {
                    abandon_session(rtc, shared, format!("set-local-description failed: {e:#}"));
                    return;
                }
                send_envelope(shared, env);
                eprintln!("phone-rtc: applied remote offer, sent local answer");
            }
            execute_actions(rtc, shared, others);
        }
        Err(e) => {
            abandon_session(rtc, shared, format!("local answer rejected: {e}"));
        }
    }
}

fn reset_frame_state(shared: &Shared) {
    shared.reset_epoch.fetch_add(1, SeqCst);
    shared.reference_lost.store(false, SeqCst);
    shared.idr_pts.lock().unwrap().clear();
    shared.decode_queue.lock().unwrap().clear();
    shared.inbound.lock().unwrap().restart();
    let state = shared.session.lock().unwrap().state();
    if matches!(state, State::Idle | State::Paired) {
        shared.timing.lock().unwrap().reset();
        shared.offer_applied.store(false, SeqCst);
        shared.pair_ok.store(false, SeqCst);
        *shared.unsignalled_since.lock().unwrap() = None;
        shared.early_local.lock().unwrap().clear();
    } else {
        shared.timing.lock().unwrap().reset_frames();
    }
}

fn deliver_timing_body(shared: &Shared, body: Body, now: i64) {
    match body {
        Body::Pong { host_send_ns, phone_receive_ns, phone_reply_ns } => {
            let _ = shared.timing.lock().unwrap().record_pong(
                host_send_ns,
                phone_receive_ns,
                phone_reply_ns,
                now,
            );
        }
        Body::FrameTime(ft) => {
            let join = shared.timing.lock().unwrap().record_frame_time(ft, now);
            let mut tally = shared.tally.lock().unwrap();
            tally.captured(ft.sensor_ns);
            if let Some(TimingDetail::Mapped(m)) = join.map(|join| join.detail) {
                tally.aged(m.result_age_ns);
            }
        }
        _ => {}
    }
}

/// Gives every picture a PTS of its own. The jitter buffer gives a late picture and the next one the
/// same PTS. h264parse then removes the second one and the decoder makes up times for that picture and
/// those after it, so an IDR is not recognized and the RTP timestamps are lost.
fn separate_pts(shared: &Shared, buf: &mut gst::Buffer) {
    let key = buf.map_readable().ok().and_then(|map| parse_rtp_key(&map));
    let (Some(pts), Some(key)) = (buf.pts().map(|pts| pts.nseconds()), key) else { return };
    let mut last = shared.last_picture.lock().unwrap();
    let own = match *last {
        Some((last_key, last_pts)) if last_key == key => last_pts,
        Some((_, last_pts)) => pts.max(last_pts + 1),
        None => pts,
    };
    if last.is_none_or(|(last_key, _)| last_key != key) {
        shared.tally.lock().unwrap().encoded();
    }
    *last = Some((key, own));
    if own != pts {
        buf.make_mut().set_pts(gst::ClockTime::from_nseconds(own));
    }
}

fn record_rtp_buffer(shared: &Shared, buf: &gst::BufferRef) {
    let (Some(pts), Ok(map)) = (buf.pts(), buf.map_readable()) else { return };
    let Some(key) = parse_rtp_key(&map) else { return };
    let pts_ns = pts.nseconds();
    shared.media_ssrc.store(key.ssrc, SeqCst);
    shared.timing.lock().unwrap().record_rtp_arrival(key, pts_ns, now_ns());
    #[cfg(test)]
    {
        let mut m = shared.pts_to_rtp_ts.lock().unwrap();
        if m.len() > 512 {
            m.clear();
        }
        m.insert(pts_ns, key.rtp_timestamp);
    }
}

fn apply_decoded_metadata(
    shared: &Shared,
    geometry: FrameGeometry,
    pts_ns: Option<u64>,
    now: i64,
    out: &mut Frame,
) {
    out.timing.received_ns = now;
    let mapped = pts_ns.and_then(|pts| {
        let join = shared.timing.lock().unwrap().record_decoded_frame(pts, now);
        match join.detail {
            TimingDetail::Mapped(m) => Some(m),
            TimingDetail::Unknown(_) => None,
        }
    });
    if let Some(m) = mapped {
        out.timing.exposure_mid_ns = m.host_capture_ns;
        out.timing_source = TimingSource::Mapped;
        shared.mapped_frames.fetch_add(1, SeqCst);
        shared.last_uncertainty_ns.store(u64::try_from(m.uncertainty_ns).unwrap_or(0), SeqCst);
        if m.by_reference {
            // The tally gets its age when its own `frame_time` arrives.
            shared.mapped_by_reference.fetch_add(1, SeqCst);
        } else {
            shared.tally.lock().unwrap().aged(m.result_age_ns);
        }
    } else {
        out.timing.exposure_mid_ns = now;
        out.timing_source = TimingSource::Unmapped;
        shared.unmapped_frames.fetch_add(1, SeqCst);
    }
    out.geometry_id = geometry.id;
    // A picture of another size is not the configured stream, so its model would not fit.
    out.camera =
        geometry.camera.filter(|c| (c.width, c.height) == (f64::from(out.width), f64::from(out.height)));
}

fn execute_actions(rtc: &gst::Element, shared: &Shared, actions: Vec<Action>) {
    execute_actions_at(rtc, shared, actions, now_ns());
}

/// `arrived_ns` is the time of the message that led to the actions.
fn execute_actions_at(rtc: &gst::Element, shared: &Shared, actions: Vec<Action>, arrived_ns: i64) {
    let mut pending_offer: Option<Sdp> = None;
    let mut pending_early_ice: Vec<IceCandidate> = Vec::new();
    let ends = matches!(actions.last(), Some(Action::Stop(_)));
    let mut last_words = Vec::new();
    for action in actions {
        match action {
            Action::Send(env) if ends => last_words.push(env),
            Action::Send(env) => send_envelope(shared, env),
            Action::SetRemoteDescription(sdp) => {
                pending_offer = Some(sdp);
            }
            Action::AddIceCandidate(c) => {
                if pending_offer.is_some() {
                    pending_early_ice.push(c);
                } else {
                    add_candidate(rtc, &c);
                }
            }
            Action::StartProbe(caps) => select_mode(rtc, shared, choose_mode(&caps)),
            Action::ResetFrameState => reset_frame_state(shared),
            Action::Deliver(body) => deliver_timing_body(shared, body, arrived_ns),
            Action::Stop(reason) => {
                shared.pair_ok.store(false, SeqCst);
                shared.media_up.store(false, SeqCst);
                shared.fail(format!("phone-rtc: {reason}"), std::mem::take(&mut last_words));
            }
        }
    }
    if let Some(sdp) = pending_offer {
        handle_remote_offer(rtc, shared, &sdp, &pending_early_ice);
        flush_early_local(rtc, shared);
    }
}

fn select_mode(rtc: &gst::Element, shared: &Shared, mode: ModeRequest) {
    match step_session(shared, Event::Select(mode)) {
        Ok(actions) => execute_actions(rtc, shared, actions),
        Err(e) => abandon_session(rtc, shared, format!("select failed: {e}")),
    }
}

/// Ends the session for a reason that a new one cannot fix, and tells the phone to stop.
fn stop_session(rtc: &gst::Element, shared: &Shared, reason: String) {
    execute_actions(rtc, shared, stop_actions(shared, reason));
}

fn stop_actions(shared: &Shared, reason: String) -> Vec<Action> {
    let reason = redact_sensitive(&reason);
    step_session(shared, Event::Stop { reason: reason.clone() })
        .unwrap_or_else(|_| vec![Action::Stop(reason)])
}

/// Ends the session for a reason that a new one can fix. The phone only sees the connection close, and
/// comes back.
fn abandon_session(rtc: &gst::Element, shared: &Shared, reason: String) {
    let reason = redact_sensitive(&reason);
    let actions = step_session(shared, Event::Abandon { reason: reason.clone() })
        .unwrap_or_else(|_| vec![Action::Stop(reason)]);
    execute_actions(rtc, shared, actions);
}

fn drain_reference_lost(shared: &Shared) -> Option<Vec<Action>> {
    if !shared.reference_lost.swap(false, SeqCst) {
        return None;
    }
    let (state, session, generation) = shared.session_snapshot();
    if !matches!(state, State::WaitingForIdr | State::Streaming) {
        return None;
    }
    let session = session?;
    step_session(shared, Event::ReferenceLost { session, generation }).ok()
}

fn verify_pair(rtc: &gst::Element, shared: &Shared, policy: &LanPolicy) {
    let stats = get_stats(rtc);
    let ssrc = shared.media_ssrc.load(SeqCst);
    if let Some((lost, jitter_s)) = stats.as_ref().and_then(|stats| inbound_counters(stats, ssrc)) {
        shared.inbound.lock().unwrap().record(ssrc, lost, jitter_s);
    }
    let pair = stats.map_or(Ok(None), |stats| selected_pair_from_entries(&parse_stat_entries(&stats)));
    // `Ok(None)` while there is no verified pair yet.
    match pair.map(|pair| pair.filter(|pair| !shared.awaits_ice(pair, policy, now_ns()))) {
        Ok(None) => {
            shared.pair_ok.store(false, SeqCst);
            shared.pair_dirty.store(true, SeqCst);
        }
        Ok(Some(pair)) => {
            let state = shared.session.lock().unwrap().state();
            if matches!(state, State::Negotiating | State::Probing | State::WaitingForIdr | State::Streaming)
            {
                match step_session(shared, Event::SelectedPair(pair)) {
                    Ok(actions) => {
                        let stopped = actions.iter().any(|a| matches!(a, Action::Stop(_)));
                        execute_actions(rtc, shared, actions);
                        if !stopped && !shared.pair_ok.swap(true, SeqCst) {
                            eprintln!(
                                "phone-rtc: selected pair {:?}/{:?} {:?} passed the LAN policy \
                                 (candidates refused so far: total {}, local {})",
                                pair.local,
                                pair.remote,
                                pair.transport,
                                shared.rejected_remote.load(SeqCst),
                                shared.rejected_local.load(SeqCst)
                            );
                            // If the sender's initial IDR landed before pair verification finished,
                            // nudge an immediate RTCP PLI instead of waiting for the first tick timeout.
                            if shared.session.lock().unwrap().state() == State::WaitingForIdr
                                && shared.idr_pts.lock().unwrap().is_empty()
                            {
                                shared.request_pli();
                            }
                        }
                    }
                    Err(SessionError::InvalidTransition { .. }) => {
                        // Pair appeared before offer/configured finished: fail fast on policy violations.
                        if let Err(e) = check_selected_pair(&pair, policy) {
                            stop_session(rtc, shared, format!("selected ICE pair refused: {e}"));
                        } else {
                            shared.pair_ok.store(false, SeqCst);
                            shared.pair_dirty.store(true, SeqCst);
                        }
                    }
                    Err(e) => stop_session(rtc, shared, format!("selected pair check failed: {e}")),
                }
            } else if let Err(e) = check_selected_pair(&pair, policy) {
                stop_session(rtc, shared, format!("selected ICE pair refused: {e}"));
            } else {
                shared.pair_ok.store(false, SeqCst);
                shared.pair_dirty.store(true, SeqCst);
            }
        }
        Err(e) => stop_session(rtc, shared, e.to_string()),
    }
}

/// Passes the inputs on to the signalling thread, which can wait for only one channel and must
/// also hear about losses at once.
fn forward_inputs(inputs: mpsc::Receiver<SessionInput>, wake: mpsc::SyncSender<Wake>, shared: Arc<Shared>) {
    while !shared.over() {
        let next = match inputs.recv_timeout(POLL) {
            Ok(input) => Wake::Input(input),
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => Wake::InputsClosed,
        };
        let last = matches!(next, Wake::InputsClosed);
        if wake.send(next).is_err() || last {
            return;
        }
    }
}

fn receiver_signalling(
    rtc: gst::Element,
    rx: mpsc::Receiver<Wake>,
    shared: Arc<Shared>,
    policy: LanPolicy,
    poll: Duration,
    mut modes: Option<Modes>,
) {
    let mut last_tick = Instant::now();
    let mut last_ping = Instant::now();
    let mut last_health = Instant::now();
    let mut last_health_frames: u64 = 0;
    let mut last_pair_check: Option<Instant> = None;

    while !shared.over() {
        match rx.recv_timeout(poll) {
            Ok(Wake::Input(SessionInput::Connected { session })) => {
                match step_session(&shared, Event::Connected { session }) {
                    Ok(actions) => {
                        execute_actions(&rtc, &shared, actions);
                        last_ping = Instant::now();
                    }
                    Err(e) => abandon_session(&rtc, &shared, format!("connection refused: {e}")),
                }
            }
            Ok(Wake::Input(SessionInput::Disconnected)) => match step_session(&shared, Event::Disconnected) {
                Ok(actions) => {
                    execute_actions(&rtc, &shared, actions);
                    last_pair_check = None;
                    if let Some(modes) = &mut modes {
                        modes.probe.disconnected();
                    }
                }
                Err(e) => {
                    shared.pair_ok.store(false, SeqCst);
                    shared.fail(format!("phone-rtc: disconnect error: {e}"), Vec::new());
                }
            },
            Ok(Wake::Input(SessionInput::Message(env, arrived_ns))) => {
                match step_session(&shared, Event::Message(env)) {
                    Ok(actions) => {
                        match (actions.as_slice(), &mut modes) {
                            ([Action::StartProbe(caps)], Some(modes)) => modes.start(&rtc, &shared, caps),
                            _ => execute_actions_at(&rtc, &shared, actions, arrived_ns),
                        }
                        flush_early_local(&rtc, &shared);
                    }
                    Err(SessionError::Protocol(pe)) => {
                        let mut actions = step_session(&shared, Event::SendError(pe)).unwrap_or_default();
                        actions.extend(stop_actions(&shared, format!("protocol error: {pe}")));
                        execute_actions(&rtc, &shared, actions);
                    }
                    Err(e) => stop_session(&rtc, &shared, format!("message rejected: {e}")),
                }
            }
            Ok(Wake::ReferenceLost) | Err(RecvTimeoutError::Timeout) => {}
            Ok(Wake::InputsClosed) | Err(RecvTimeoutError::Disconnected) => {
                if !shared.stop.load(SeqCst) {
                    shared.pair_ok.store(false, SeqCst);
                    shared.fail("phone-rtc: signalling channel disconnected".into(), Vec::new());
                }
                break;
            }
        }

        if let Some(actions) = drain_reference_lost(&shared) {
            execute_actions(&rtc, &shared, actions);
        }

        if shared.ice_connected.load(SeqCst)
            && (shared.pair_dirty.swap(false, SeqCst)
                || last_pair_check.is_none_or(|t| t.elapsed() >= PAIR_RECHECK_INTERVAL))
        {
            last_pair_check = Some(Instant::now());
            verify_pair(&rtc, &shared, &policy);
        }

        if last_tick.elapsed() >= TICK_INTERVAL {
            last_tick = Instant::now();
            if let Ok(actions) = step_session(&shared, Event::Tick) {
                execute_actions(&rtc, &shared, actions);
            }
        }

        // A phone that is gone says nothing about the mode.
        if shared.over() {
            break;
        }
        if let Some(modes) = &mut modes {
            modes.tick(&rtc, &shared);
        }

        if last_ping.elapsed() >= PING_INTERVAL {
            last_ping = Instant::now();
            let has_session = shared.session.lock().unwrap().session_id().is_some();
            if has_session {
                if let Ok(actions) = step_session(&shared, Event::Ping) {
                    execute_actions(&rtc, &shared, actions);
                }
            }
        }

        if last_health.elapsed() >= HEALTH_INTERVAL && shared.media_up.load(SeqCst) {
            let dt = last_health.elapsed().as_secs_f64();
            last_health = Instant::now();
            let total_frames = shared.mapped_frames.load(SeqCst) + shared.unmapped_frames.load(SeqCst);
            let delta = total_frames.saturating_sub(last_health_frames);
            last_health_frames = total_frames;
            let delivered_fps = if dt > 0.0 { delta as f64 / dt } else { 0.0 };
            let (lost_packets, jitter_ns) = {
                let inbound = shared.inbound.lock().unwrap();
                (inbound.lost_packets(), inbound.jitter_ns())
            };
            let decode_queue_age_ns = shared.decode_queue.lock().unwrap().take_age_ns(now_ns());
            let health = Health { lost_packets, jitter_ns, decode_queue_age_ns, delivered_fps };
            if let Ok(actions) = step_session(&shared, Event::Health(health)) {
                execute_actions(&rtc, &shared, actions);
            }
        }
    }
}

fn spawn_legacy_signal_adapter(
    legacy_in: mpsc::Receiver<Signal>,
    legacy_out: mpsc::Sender<Signal>,
    session_tx: mpsc::Sender<SessionInput>,
    session_rx: mpsc::Receiver<Envelope>,
    shared: Arc<Shared>,
) -> std::io::Result<JoinHandle<()>> {
    std::thread::Builder::new().name("phone-rtc-signal-adapter".into()).spawn(move || {
        let session = "legacy-1".to_string();
        let mut seq = 0u64;
        let mut next_seq = || {
            seq += 1;
            seq
        };
        let mut started = false;
        let mut offered = false;
        let mut pending_ice: Vec<IceCandidate> = Vec::new();
        let mut current_gen = Generation(0);

        let send_env = |generation: Generation, body: Body, next_seq: &mut dyn FnMut() -> u64| {
            let _ = session_tx.send(SessionInput::Message(
                Envelope { session: session.clone(), generation, seq: next_seq(), body },
                now_ns(),
            ));
        };

        while !shared.over() {
            while let Ok(env) = session_rx.try_recv() {
                current_gen = env.generation;
                match env.body {
                    Body::Select(_) => {
                        send_env(env.generation, Body::Configured(default_configured()), &mut next_seq);
                    }
                    Body::Answer { sdp } => {
                        let _ = legacy_out.send(Signal::Sdp(sdp));
                    }
                    Body::Ice(c) => {
                        let _ = legacy_out.send(Signal::Ice(c));
                    }
                    Body::Ping { host_send_ns } => {
                        let now = now_ns();
                        send_env(
                            env.generation,
                            Body::Pong { host_send_ns, phone_receive_ns: now, phone_reply_ns: now },
                            &mut next_seq,
                        );
                    }
                    Body::Stop { .. } | Body::Error { .. } => return,
                    Body::RequestIdr | Body::Health(_) => {}
                    Body::Caps(_)
                    | Body::Configured(_)
                    | Body::Offer { .. }
                    | Body::Pong { .. }
                    | Body::FrameTime(_) => {}
                }
            }
            match legacy_in.recv_timeout(POLL) {
                Ok(Signal::Sdp(sdp)) => {
                    if !started {
                        started = true;
                        let _ = session_tx.send(SessionInput::Connected { session: session.clone() });
                        send_env(Generation(0), Body::Caps(default_caps()), &mut next_seq);
                        // Wait briefly for StartProbe -> Select -> Configured before Offer.
                        let deadline = Instant::now() + Duration::from_secs(2);
                        while current_gen == Generation(0) && Instant::now() < deadline && !shared.over() {
                            if let Ok(env) = session_rx.recv_timeout(POLL) {
                                current_gen = env.generation;
                                if matches!(env.body, Body::Select(_)) {
                                    send_env(
                                        env.generation,
                                        Body::Configured(default_configured()),
                                        &mut next_seq,
                                    );
                                    break;
                                }
                            }
                        }
                    }
                    offered = true;
                    send_env(current_gen, Body::Offer { sdp }, &mut next_seq);
                    for c in pending_ice.drain(..) {
                        send_env(current_gen, Body::Ice(c), &mut next_seq);
                    }
                }
                Ok(Signal::Ice(c)) => {
                    if offered {
                        send_env(current_gen, Body::Ice(c), &mut next_seq);
                    } else {
                        pending_ice.push(c);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    drop(session_tx);
                    return;
                }
            }
        }
    })
}

fn default_caps() -> PhoneCaps {
    PhoneCaps {
        lenses: vec![LensCaps {
            id: "0".into(),
            facing: Facing::Back,
            active_array: Size { width: 1280, height: 720 },
            sensor_orientation: Rotation::R0,
            physical_size_mm: None,
            pixel_array: None,
            focal_lengths_mm: Vec::new(),
            max_digital_zoom: None,
            ae_fps_ranges: vec![FpsRange { min: 60, max: 60 }],
            modes: vec![ModeCaps { size: Size { width: 1280, height: 720 }, min_frame_duration_ns: None }],
            high_speed: Vec::new(),
            stabilization_off_supported: true,
            timebase: SensorTimebase::Unknown,
        }],
        encoders: vec![EncoderCaps {
            name: "x264enc".into(),
            hardware: false,
            low_latency: true,
            bitrate_min_bps: 500_000,
            bitrate_max_bps: 20_000_000,
            sizes: vec![EncoderSizeCaps { size: Size { width: 1280, height: 720 }, max_fps: Some(60.0) }],
        }],
        capability_revision: "selftest-1".into(),
    }
}

fn default_configured() -> ConfiguredStream {
    ConfiguredStream {
        lens_id: "0".into(),
        size: Size { width: 1280, height: 720 },
        fps: FpsRange { min: 60, max: 60 },
        crop: Rect { x: 0, y: 0, width: 1280, height: 720 },
        rotation: Rotation::R0,
        mirrored: false,
        color_range: ColorRange::Limited,
        color_matrix: ColorMatrix::Bt709,
        encoder: "x264enc".into(),
        geometry_id: 1,
        stream_orientation: StreamOrientation::Upright,
    }
}

fn picture_size(caps: &gst::CapsRef) -> Option<Size> {
    let info = gst_video::VideoInfo::from_caps(caps).ok()?;
    Some(Size { width: info.width(), height: info.height() })
}

fn is_event_named(event: &gst::Event, name: &str) -> bool {
    event.structure().is_some_and(|s| s.name() == name)
}

/// Replaces an access unit whose SPS lets the decoder hold pictures back (see `sps`).
fn declare_no_reordering(unit: &mut gst::Buffer) {
    let Some(data) = unit.map_readable().ok().and_then(|map| without_reorder_delay(&map)) else { return };
    let mut rewritten = gst::Buffer::from_mut_slice(data);
    let kept = gst::BufferCopyFlags::FLAGS | gst::BufferCopyFlags::TIMESTAMPS | gst::BufferCopyFlags::META;
    if unit.copy_into(rewritten.make_mut(), kept, ..).is_ok() {
        *unit = rewritten;
    }
}

/// Builds `rtph264depay -> caps(au) -> h264parse -> decoder -> appsink` and attaches
/// RTP/loss probes onto `depay`. Returns `(depay_sink_pad, appsink)`.
fn build_receive_chain(
    pipeline: &gst::Pipeline,
    decoder: &str,
    shared: &Arc<Shared>,
) -> Result<(gst::Pad, gst_app::AppSink)> {
    let depay = gst::ElementFactory::make("rtph264depay")
        .property("wait-for-keyframe", true)
        .property("request-keyframe", true)
        .build()
        .context("GStreamer element rtph264depay is missing")?;
    // wait-for-keyframe only takes effect when rtph264depay outputs access units, and the SPS
    // rewrite below reads Annex B.
    let aucaps = gst::ElementFactory::make("capsfilter")
        .property(
            "caps",
            gst::Caps::builder("video/x-h264")
                .field("stream-format", "byte-stream")
                .field("alignment", "au")
                .build(),
        )
        .build()?;
    let parse = make("h264parse")?;
    let dec = make(decoder)?;
    let sink = gst_app::AppSink::builder()
        .caps(&gst::Caps::builder("video/x-raw").field("format", gst::List::new(["NV12", "I420"])).build())
        .sync(false)
        .max_buffers(1)
        .build();
    // Oldest-buffer eviction: leaky-type (GStreamer 1.28) is newer than the 0.23 bindings.
    if sink.find_property("leaky-type").is_some() {
        sink.set_property_from_str("leaky-type", "downstream");
    } else {
        sink.set_drop(true);
    }
    pipeline.add_many([&depay, &aucaps, &parse, &dec, sink.upcast_ref()])?;
    gst::Element::link_many([&depay, &aucaps, &parse, &dec, sink.upcast_ref()])?;

    let depay_sink = depay.static_pad("sink").context("rtph264depay sink pad")?;
    {
        let shared = shared.clone();
        depay_sink.add_probe(
            gst::PadProbeType::BUFFER
                | gst::PadProbeType::BUFFER_LIST
                | gst::PadProbeType::EVENT_DOWNSTREAM
                | gst::PadProbeType::EVENT_UPSTREAM,
            move |_, info| {
                match &mut info.data {
                    Some(gst::PadProbeData::Buffer(buf)) => {
                        shared.rtp_packets.fetch_add(1, SeqCst);
                        separate_pts(&shared, buf);
                        record_rtp_buffer(&shared, buf);
                    }
                    Some(gst::PadProbeData::BufferList(list)) => {
                        shared.rtp_packets.fetch_add(1, SeqCst);
                        list.make_mut().foreach_mut(|mut buf, _| {
                            separate_pts(&shared, &mut buf);
                            record_rtp_buffer(&shared, &buf);
                            ControlFlow::Continue(Some(buf))
                        });
                    }
                    Some(gst::PadProbeData::Event(ev)) => {
                        if is_event_named(ev, "GstRTPPacketLost") {
                            #[cfg(test)]
                            shared.packet_lost_events.fetch_add(1, SeqCst);
                            shared.chain_broken();
                        } else if ev.is_upstream() && is_event_named(ev, "GstForceKeyUnit") {
                            // Downstream, this event announces an IDR instead of asking for one.
                            shared.chain_broken();
                        }
                    }
                    _ => {}
                }
                gst::PadProbeReturn::Ok
            },
        );
    }
    let depay_src = depay.static_pad("src").context("rtph264depay src pad")?;
    {
        let shared = shared.clone();
        depay_src.add_probe(gst::PadProbeType::BUFFER | gst::PadProbeType::EVENT_UPSTREAM, move |_, info| {
            match &mut info.data {
                Some(gst::PadProbeData::Buffer(buf)) => {
                    if buf.flags().contains(gst::BufferFlags::CORRUPTED) {
                        shared.chain_broken();
                    }
                    declare_no_reordering(buf);
                }
                Some(gst::PadProbeData::Event(ev)) if is_event_named(ev, "GstForceKeyUnit") => {
                    shared.chain_broken();
                }
                _ => {}
            }
            gst::PadProbeReturn::Ok
        });
    }
    // nvh264dec clears DELTA_UNIT on decoded raw frames, so record IDR PTS before decoding.
    let parse_src = parse.static_pad("src").context("h264parse src pad")?;
    {
        let shared = shared.clone();
        parse_src.add_probe(
            gst::PadProbeType::BUFFER | gst::PadProbeType::EVENT_DOWNSTREAM,
            move |_, info| {
                if let Some(gst::PadProbeData::Event(ev)) = &info.data {
                    if let gst::EventView::Caps(ev) = ev.view() {
                        shared.decode_queue.lock().unwrap().starting();
                        let new_size = picture_size(ev.caps());
                        let mut slot = shared.parsed_size.lock().unwrap();
                        if *slot != new_size {
                            if let Some(sz) = new_size {
                                eprintln!("phone-rtc: parsed H.264 stream {}x{}", sz.width, sz.height);
                            }
                            *slot = new_size;
                        }
                    }
                }
                if let Some(gst::PadProbeData::Buffer(buf)) = &info.data {
                    if let Some(pts) = buf.pts() {
                        shared.decode_queue.lock().unwrap().entered(pts.nseconds(), now_ns());
                    }
                    let flags = buf.flags();
                    if flags.contains(gst::BufferFlags::CORRUPTED) {
                        shared.chain_broken();
                    } else if flags.contains(gst::BufferFlags::DELTA_UNIT) {
                        #[cfg(test)]
                        shared.parse_delta_units.fetch_add(1, SeqCst);
                    } else if let Some(pts) = buf.pts() {
                        let pts_ns = pts.nseconds();
                        let mut q = shared.idr_pts.lock().unwrap();
                        if q.len() >= MAX_TRACKED_IDR_PTS {
                            q.pop_front();
                        }
                        q.push_back(pts_ns);
                    }
                }
                gst::PadProbeReturn::Ok
            },
        );
    }
    {
        let shared = shared.clone();
        dec.static_pad("src").context("decoder src pad")?.add_probe(
            gst::PadProbeType::BUFFER,
            move |_, info| {
                if let Some(gst::PadProbeData::Buffer(buf)) = &info.data {
                    if let Some(pts) = buf.pts() {
                        shared.decode_queue.lock().unwrap().left(pts.nseconds(), now_ns());
                        shared.decoded_pts.store(pts.nseconds(), SeqCst);
                    }
                    shared.tally.lock().unwrap().decoded();
                }
                gst::PadProbeReturn::Ok
            },
        );
    }
    Ok((depay_sink, sink))
}

impl Receiver {
    /// Starts the receive pipeline driven directly by `SessionInput`/`Envelope`.
    pub fn open_session_with_stop(
        opts: &Options,
        signals_in: mpsc::Receiver<SessionInput>,
        signals_out: mpsc::Sender<Envelope>,
        stop: Arc<AtomicBool>,
    ) -> Result<Self> {
        Self::open_with_modes(opts, signals_in, signals_out, stop, None)
    }

    /// As `open_session_with_stop`; `modes` chooses the camera mode.
    pub fn open_with_modes(
        opts: &Options,
        signals_in: mpsc::Receiver<SessionInput>,
        signals_out: mpsc::Sender<Envelope>,
        stop: Arc<AtomicBool>,
        modes: Option<Modes>,
    ) -> Result<Self> {
        let decoder = decoder()?;

        let pipeline = gst::Pipeline::with_name("phone-rtc-receiver");
        let rtc = webrtcbin("phone-rtc-recv")?;
        // Must be set before rtpbin creates its jitter buffers.
        rtc.set_property("latency", opts.jitter_latency_ms);
        // A lost packet is sent again, or every picture up to the next key frame would be lost with it.
        rtc.connect("on-new-transceiver", false, |v| {
            v[1].get::<gst::Object>().expect("a transceiver").set_property("do-nack", true);
            None
        });
        rtc.connect("deep-element-added", false, |v| {
            let element = v[2].get::<gst::Element>().expect("an element");
            match element.factory().map(|f| f.name()).as_deref() {
                Some("rtpjitterbuffer") => {
                    // Ask as soon as a gap shows, because the wait for the packet is short.
                    element.set_property("rtx-delay", 0i32);
                    // Asking for the next packet in advance would give up a picture that is only late.
                    element.set_property("rtx-next-seqnum", false);
                }
                // The first packet that is sent again starts a stream of its own and would be held
                // back until a second one follows. Encryption has already proved who sent it.
                Some("rtpsession") => element.set_property("probation", 0u32),
                _ => {}
            }
            None
        });
        pipeline.add(&rtc)?;

        let shared = Arc::new(Shared::new(opts.policy, signals_out, stop));
        let (depay_sink, sink) = build_receive_chain(&pipeline, decoder, &shared)?;
        {
            rtc.connect_notify(Some("connection-state"), move |rtc, _| {
                let st = rtc.property::<gst_webrtc::WebRTCPeerConnectionState>("connection-state");
                eprintln!("phone-rtc: DTLS/PC state -> {st:?}");
            });
            let shared = shared.clone();
            rtc.connect_pad_added(move |_, pad| {
                eprintln!("phone-rtc: pad-added dir={:?}", pad.direction());
                if pad.direction() == gst::PadDirection::Src {
                    if pad.link(&depay_sink).is_err() {
                        shared.fail(
                            "phone-rtc: could not link the incoming stream to the depayloader".into(),
                            Vec::new(),
                        );
                    } else {
                        *shared.rtc_src_pad.lock().unwrap() = Some(pad.clone());
                    }
                }
            });
        }
        {
            let shared = shared.clone();
            // The closure must not own `rtc`, which owns the closure.
            rtc.connect("on-ice-candidate", false, move |v| {
                let mline = v[1].get::<u32>().unwrap_or(0);
                let line = v[2].get::<String>().unwrap_or_default();
                if !line.is_empty() {
                    let cand = ice_candidate(mline, line);
                    let state = shared.session.lock().unwrap().state();
                    if state < State::Probing {
                        let mut early = shared.early_local.lock().unwrap();
                        if early.len() < MAX_EARLY_CANDIDATES {
                            early.push(cand);
                        } else {
                            shared.rejected_local.fetch_add(1, SeqCst);
                        }
                    } else {
                        let before = shared.session.lock().unwrap().rejected_candidates();
                        match step_session(&shared, Event::LocalCandidate(cand)) {
                            Ok(actions) => {
                                let after = shared.session.lock().unwrap().rejected_candidates();
                                if after > before {
                                    shared.rejected_local.fetch_add(after - before, SeqCst);
                                }
                                if let Ok(rtc) = v[0].get::<gst::Element>() {
                                    execute_actions(&rtc, &shared, actions);
                                }
                            }
                            Err(_) => {
                                shared.rejected_local.fetch_add(1, SeqCst);
                            }
                        }
                    }
                }
                None
            });
        }
        {
            let shared = shared.clone();
            rtc.connect_notify(Some("ice-connection-state"), move |rtc, _| {
                let state = rtc.property::<WebRTCICEConnectionState>("ice-connection-state");
                eprintln!("phone-rtc: ICE state -> {state:?}");
                let up = matches!(
                    state,
                    WebRTCICEConnectionState::Connected | WebRTCICEConnectionState::Completed
                );
                shared.ice_connected.store(up, SeqCst);
                shared.pair_dirty.store(true, SeqCst);
                if !up {
                    shared.pair_ok.store(false, SeqCst);
                }
            });
        }

        pipeline.set_state(gst::State::Playing).context("starting the phone-rtc receiver")?;
        let (wake_tx, wake_rx) = mpsc::sync_channel(MAX_QUEUED_INPUTS);
        let _ = shared.wake.set(wake_tx.clone());
        let forwarder = {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name("phone-rtc-inputs".into())
                .spawn(move || forward_inputs(signals_in, wake_tx, shared))?
        };
        let signalling = {
            let (rtc, shared, policy) = (rtc.clone(), shared.clone(), opts.policy);
            let modes = modes.map(|modes| Modes { decoder, ..modes });
            std::thread::Builder::new()
                .name("phone-rtc-signalling".into())
                .spawn(move || receiver_signalling(rtc, wake_rx, shared, policy, POLL, modes))?
        };
        let receiver = Self {
            pipeline,
            appsink: sink,
            shared,
            signalling: Some(signalling),
            forwarder: Some(forwarder),
            adapter: None,
            selftest: None,
            seq: 0,
            last_reset_epoch: 0,
            logged_caps: false,
        };
        #[cfg(test)]
        if let Some(opened) = tests::OPENED.lock().unwrap().as_mut() {
            opened(&receiver);
        }
        Ok(receiver)
    }

    /// Starts the receive pipeline on the legacy `Signal` seam with a shared stop flag.
    pub fn open_with_stop(
        opts: &Options,
        signals_in: mpsc::Receiver<Signal>,
        signals_out: mpsc::Sender<Signal>,
        stop: Arc<AtomicBool>,
    ) -> Result<Self> {
        let (sess_in_tx, sess_in_rx) = mpsc::channel();
        let (sess_out_tx, sess_out_rx) = mpsc::channel();
        let mut rx = Self::open_session_with_stop(opts, sess_in_rx, sess_out_tx, stop)?;
        let shared = rx.shared.clone();
        rx.adapter =
            Some(spawn_legacy_signal_adapter(signals_in, signals_out, sess_in_tx, sess_out_rx, shared)?);
        Ok(rx)
    }

    /// Starts the receive pipeline and its signalling thread on the legacy `Signal` seam.
    pub fn open(
        opts: &Options,
        signals_in: mpsc::Receiver<Signal>,
        signals_out: mpsc::Sender<Signal>,
    ) -> Result<Self> {
        Self::open_with_stop(opts, signals_in, signals_out, Arc::new(AtomicBool::new(false)))
    }

    /// The receiver wired in-process to a test-pattern sender on this host, with cooperative stop.
    pub fn open_selftest_with_stop(opts: &Options, stop: Arc<AtomicBool>) -> Result<Self> {
        let (to_recv_tx, to_recv_rx) = mpsc::channel();
        let (to_send_tx, to_send_rx) = mpsc::channel();
        let mut rx = Self::open_session_with_stop(opts, to_recv_rx, to_send_tx, stop.clone())?;
        rx.selftest = Some(SelfTest::start(to_send_rx, to_recv_tx, stop, "selftest-1".into())?);
        Ok(rx)
    }

    /// The receiver wired in-process to a test-pattern sender on this host.
    pub fn open_selftest(opts: &Options) -> Result<Self> {
        Self::open_selftest_with_stop(opts, Arc::new(AtomicBool::new(false)))
    }

    /// Cooperative stop flag shared with the signalling thread and self-test sender.
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        self.shared.stop.clone()
    }

    /// Ends the session because of `error`, unless it has ended already. Returns why it ended.
    pub fn end(&self, error: &anyhow::Error) -> Fault {
        self.shared.fail(format!("{error:#}"), Vec::new());
        self.shared.fault.lock().unwrap().clone().expect("the session has just ended")
    }

    fn check_health(&self) -> Result<()> {
        if let Some(fault) = &*self.shared.fault.lock().unwrap() {
            bail!("{}", fault.reason);
        }
        let bus = self.pipeline.bus().context("receiver bus")?;
        while let Some(msg) = bus.pop() {
            if let gst::MessageView::Error(e) = msg.view() {
                let from = msg.src().map(|s| s.name().to_string()).unwrap_or_default();
                bail!("phone-rtc: {from}: {}", redact_sensitive(&e.error().to_string()));
            }
        }
        if self.shared.stop.load(SeqCst) {
            bail!("phone-rtc: stopped");
        }
        Ok(())
    }

    fn sync_reset_epoch(&mut self) -> bool {
        let epoch = self.shared.reset_epoch.load(SeqCst);
        if epoch == self.last_reset_epoch {
            return false;
        }
        self.last_reset_epoch = epoch;
        self.seq = 0;
        self.logged_caps = false;
        while self.appsink.try_pull_sample(gst::ClockTime::ZERO).is_some() {}
        true
    }

    fn stall_reason(&self, waited: Duration) -> String {
        let s = &self.shared;
        let state = s.session.lock().unwrap().state();
        let stage = if !s.offer_applied.load(SeqCst) {
            "signalling (no offer applied)"
        } else if !s.ice_connected.load(SeqCst) {
            "ICE not connected"
        } else if s.rtp_packets.load(SeqCst) == 0 {
            "no RTP at the depayloader"
        } else if !s.pair_ok.load(SeqCst) {
            "selected ICE pair not verified"
        } else if self.seq == 0 && !s.idr_pts.lock().unwrap().is_empty() {
            "decoder start (an IDR went in, no picture came out)"
        } else if state == State::WaitingForIdr {
            "waiting for a clean IDR frame"
        } else {
            "depayload/parse/decode (RTP arrives, no decoded frame)"
        };
        format!("phone-rtc: no frame within {} ms; stage: {stage}", waited.as_millis())
    }

    fn log_caps(&mut self, caps: &gst::CapsRef, info: &gst_video::VideoInfo) {
        if self.logged_caps {
            return;
        }
        self.logged_caps = true;
        let memory = caps.features(0).map(|f| f.to_string()).unwrap_or_else(|| "memory:SystemMemory".into());
        let c = info.colorimetry();
        let (_, _, known) = map_colorimetry(c.matrix(), c.range());
        eprintln!(
            "phone-rtc: decoded {:?} {}x{} {memory}, colorimetry {c} (matrix {:?}, range {:?})",
            info.format(),
            info.width(),
            info.height(),
            c.matrix(),
            c.range()
        );
        if !known {
            eprintln!(
                "phone-rtc: warning: unknown or unsupported colorimetry; falling back to BT.601 limited range"
            );
        }
    }

    fn deliver(&mut self, sample: &gst::Sample, geometry: FrameGeometry, out: &mut Frame) -> Result<()> {
        let buffer = sample.buffer().context("phone-rtc: sample without a buffer")?;
        let caps = sample.caps().context("phone-rtc: sample without caps")?;
        let info =
            gst_video::VideoInfo::from_caps(caps).context("phone-rtc: decoded caps are not raw video")?;
        let (layout, format) = match info.format() {
            gst_video::VideoFormat::Nv12 => (YuvLayout::Nv12, PixelFormat::Nv12),
            gst_video::VideoFormat::I420 => (YuvLayout::I420, PixelFormat::I420),
            f => bail!("phone-rtc: unexpected decoded format {f:?}"),
        };
        let c = info.colorimetry();
        let (matrix, range, _) = map_colorimetry(c.matrix(), c.range());
        let first = !self.logged_caps;
        self.log_caps(caps, &info);
        let map = buffer.map_readable().context("phone-rtc: mapping the decoded frame")?;
        let meta = buffer.meta::<gst_video::VideoMeta>();
        let (offsets, strides) = match &meta {
            Some(m) => (m.offset(), m.stride()),
            None => (info.offset(), info.stride()),
        };
        repack(layout, info.width(), info.height(), &map, offsets, strides, &mut out.data)
            .map_err(|e| anyhow!("phone-rtc: decoded frame layout: {e}"))?;
        self.seq += 1;
        let now = now_ns();
        out.width = info.width();
        out.height = info.height();
        out.format = format;
        out.matrix = matrix;
        out.range = range;
        out.seq = self.seq;
        apply_decoded_metadata(&self.shared, geometry, buffer.pts().map(|p| p.nseconds()), now, out);
        if first && geometry.camera.is_some() && out.camera.is_none() {
            eprintln!(
                "phone-rtc: warning: angles are not trustworthy, camera.fov is used: the decoded picture does \
                 not have the configured size"
            );
        }
        out.truth = None;
        #[cfg(test)]
        {
            self.shared.last_buffer_pts_ns.store(buffer.pts().map(|t| t.nseconds()).unwrap_or(0), SeqCst);
            let idr_hit = buffer
                .pts()
                .map(|p| p.nseconds())
                .is_some_and(|pts_ns| self.shared.idr_pts.lock().unwrap().contains(&pts_ns));
            self.shared.last_buffer_is_idr.store(idr_hit, SeqCst);
        }
        Ok(())
    }
}

impl Source for Receiver {
    fn name(&self) -> &'static str {
        "phone-rtc"
    }

    fn next_frame(&mut self, out: &mut Frame) -> Result<()> {
        let limit = if self.seq == 0 { FIRST_FRAME_TIMEOUT } else { FRAME_TIMEOUT };
        let mut start = Instant::now();
        loop {
            self.check_health()?;
            let _ = self.sync_reset_epoch();
            if self.shared.mode_pending.load(SeqCst) {
                start = Instant::now();
            }
            if let Some(actions) = drain_reference_lost(&self.shared) {
                for action in actions {
                    if let Action::Send(env) = action {
                        send_envelope(&self.shared, env);
                    }
                }
            }
            let waited = start.elapsed();
            if waited >= limit {
                bail!(self.stall_reason(waited));
            }
            let wait = (limit - waited).min(POLL);
            let Some(sample) =
                self.appsink.try_pull_sample(gst::ClockTime::from_nseconds(wait.as_nanos() as u64))
            else {
                if self.appsink.is_eos() {
                    bail!("phone-rtc: stream ended");
                }
                continue;
            };
            if self.sync_reset_epoch() {
                self.shared.stale_frames_dropped.fetch_add(1, SeqCst);
                continue;
            }
            if !self.shared.pair_ok.load(SeqCst) {
                // Media before the selected pair passed the policy is not used.
                self.shared.unverified_dropped.fetch_add(1, SeqCst);
                continue;
            }
            let Some(buffer) = sample.buffer() else { continue };
            let flags = buffer.flags();
            let pts_ns = buffer.pts().map(|p| p.nseconds());
            if flags.contains(gst::BufferFlags::CORRUPTED) {
                self.shared.idr_pts.lock().unwrap().retain(|&idr| pts_ns.is_some_and(|pts| idr > pts));
                self.shared.request_recovery();
                self.shared.stale_frames_dropped.fetch_add(1, SeqCst);
                continue;
            }
            let (state, session_opt, generation) = self.shared.session_snapshot();
            let Some(session_id) = session_opt else {
                self.shared.stale_frames_dropped.fetch_add(1, SeqCst);
                continue;
            };
            // Read after the generation: if the mode changes in between, the media gate below refuses
            // the picture.
            let first_pts = self.shared.first_pts.load(SeqCst);
            // While a mode is chosen, pictures of the one before it can still be on their way.
            let late = self.shared.mode_pending.load(SeqCst) && !self.shared.has_configured_size(&sample);
            if late || pts_ns.is_some_and(|pts| pts < first_pts) {
                let n = self.shared.stale_frames_dropped.fetch_add(1, SeqCst) + 1;
                if n == 1 || n % 120 == 0 {
                    let got = sample.caps().and_then(picture_size);
                    let want = self.shared.session.lock().unwrap().configured().map(|c| c.size);
                    eprintln!(
                        "phone-rtc: stale drop #{n} (late_size={late}, got={got:?}, want={want:?}, pts={pts_ns:?}, first_pts={first_pts})"
                    );
                }
                continue;
            }
            if state == State::WaitingForIdr {
                // The appsink keeps only the newest picture, so the IDR itself may be gone already.
                let after_idr = pts_ns.is_some_and(|pts| {
                    self.shared.idr_pts.lock().unwrap().iter().any(|&idr| first_pts <= idr && idr <= pts)
                });
                if !after_idr {
                    let n = self.shared.stale_frames_dropped.fetch_add(1, SeqCst) + 1;
                    if n == 1 || n % 120 == 0 {
                        let idr_cnt = self.shared.idr_pts.lock().unwrap().len();
                        eprintln!(
                            "phone-rtc: waiting-for-IDR drop #{n} (idr_pts_len={idr_cnt}, pts={pts_ns:?}, first_pts={first_pts})"
                        );
                    }
                    continue;
                }
                if let Err(e) =
                    step_session(&self.shared, Event::IdrDecoded { session: session_id.clone(), generation })
                {
                    self.shared.fail(format!("phone-rtc: IDR state error: {e}"), Vec::new());
                    continue;
                }
            }
            let Some(geometry) = self.shared.accept_frame(&session_id, generation) else {
                self.shared.stale_frames_dropped.fetch_add(1, SeqCst);
                continue;
            };
            // Read before the reset check, which refuses the picture if another mode was selected.
            out.probing = self.shared.probing.load(SeqCst);
            if self.last_reset_epoch != self.shared.reset_epoch.load(SeqCst) {
                self.shared.stale_frames_dropped.fetch_add(1, SeqCst);
                continue;
            }
            return self.deliver(&sample, geometry, out);
        }
    }
}

impl Drop for Receiver {
    fn drop(&mut self) {
        self.shared.fail("phone-rtc: receiver closed".into(), Vec::new());
        drop(self.selftest.take());
        self.shared.rtc_src_pad.lock().unwrap().take();
        let _ = self.pipeline.set_state(gst::State::Null);
        if let Some(t) = self.signalling.take() {
            let _ = t.join();
        }
        if let Some(t) = self.forwarder.take() {
            let _ = t.join();
        }
        if let Some(t) = self.adapter.take() {
            let _ = t.join();
        }
        let mapped = self.shared.mapped_frames.load(SeqCst);
        let unmapped = self.shared.unmapped_frames.load(SeqCst);
        let uncertainty = if mapped > 0 {
            format!("{} ns", self.shared.last_uncertainty_ns.load(SeqCst))
        } else {
            "n/a".to_string()
        };
        eprintln!(
            "phone-rtc: rtp_packets: {}, lost on the way: {}, ice_connected: {}, pair_ok: {}, \
             offer_applied: {}, candidates refused by policy: total {}, local {}; \
             frames dropped before pair check: {}, stale/pre-IDR dropped: {}, idr requests: {}; \
             timing mapped: {} ({} of them by RTP time, before their frame_time), unmapped: {}, \
             last uncertainty: {}",
            self.shared.rtp_packets.load(SeqCst),
            self.shared.inbound.lock().map_or(0, |inbound| inbound.lost_packets()),
            self.shared.ice_connected.load(SeqCst),
            self.shared.pair_ok.load(SeqCst),
            self.shared.offer_applied.load(SeqCst),
            self.shared.rejected_remote.load(SeqCst),
            self.shared.rejected_local.load(SeqCst),
            self.shared.unverified_dropped.load(SeqCst),
            self.shared.stale_frames_dropped.load(SeqCst),
            self.shared.idr_requests.load(SeqCst),
            mapped,
            self.shared.mapped_by_reference.load(SeqCst),
            unmapped,
            uncertainty,
        );
        let split = self.shared.timing.lock().ok().map(|timing| timing.latency_summary());
        if let Some(report) = split.as_ref().and_then(latency_report) {
            eprintln!("phone-rtc: {report}");
        }
    }
}

/// The latency split as printed at the end of a run; `None` if no picture was measured.
fn latency_report(all: &LatencySummary) -> Option<String> {
    let line = |name: &str, part: &PartSummary, extra: String| {
        let ms = |v: Option<f64>| match v {
            None => "-".to_string(),
            Some(v) if v >= SPREAD_MAX_MS => format!(">={v:.1}"),
            Some(v) => format!("{v:.1}"),
        };
        format!(
            "\n  {name}: p50 {}, p95 {}, {} samples, {} impossible left out{extra}",
            ms(part.p50_ms),
            ms(part.p95_ms),
            part.samples,
            part.impossible
        )
    };
    let sync = all
        .sync_uncertainty_ms
        .map(|(p50, p95)| format!("; clock sync uncertainty p50 {p50:.1}, p95 {p95:.1}"))
        .unwrap_or_default();
    let parts = [
        ("mid-exposure to encoder output (phone clock)", &all.capture_to_encoder, String::new()),
        ("encoder output to first packet at the PC (both clocks)", &all.encoder_to_arrival, sync),
        ("first packet to decoded picture (PC clock)", &all.arrival_to_decoded, String::new()),
    ];
    let lines: String = parts
        .into_iter()
        .filter_map(|(name, part, extra)| part.as_ref().map(|part| line(name, part, extra)))
        .collect();
    (!lines.is_empty()).then(|| format!("phone latency split in ms:{lines}"))
}

/// Same-host test sender: videotestsrc 1280x720@60 -> x264enc -> h264parse -> rtph264pay -> webrtcbin.
struct SelfTest {
    pipeline: gst::Pipeline,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl SelfTest {
    fn start(
        rx: mpsc::Receiver<Envelope>,
        out: mpsc::Sender<SessionInput>,
        stop: Arc<AtomicBool>,
        session_id: String,
    ) -> Result<Self> {
        let pipeline = gst::Pipeline::with_name("phone-rtc-selftest");
        let src = gst::ElementFactory::make("videotestsrc").property("is-live", true).build()?;
        let vcaps = gst::ElementFactory::make("capsfilter")
            .property(
                "caps",
                gst::Caps::builder("video/x-raw")
                    .field("width", 1280i32)
                    .field("height", 720i32)
                    .field("framerate", gst::Fraction::new(60, 1))
                    .build(),
            )
            .build()?;
        let enc = gst::ElementFactory::make("x264enc")
            .property_from_str("tune", "zerolatency")
            .property_from_str("speed-preset", "ultrafast")
            .property("bframes", 0u32)
            .property("key-int-max", 60u32)
            .property("bitrate", 6000u32)
            .build()
            .context("GStreamer element x264enc is missing")?;
        let parse = gst::ElementFactory::make("h264parse")
            .property("config-interval", -1i32)
            .build()
            .context("GStreamer element h264parse is missing")?;
        let pay = gst::ElementFactory::make("rtph264pay")
            .property("config-interval", -1i32)
            .property("mtu", 1200u32)
            .property("pt", 96u32)
            .property_from_str("aggregate-mode", "zero-latency")
            .build()?;
        let rtpcaps = gst::ElementFactory::make("capsfilter")
            .property(
                "caps",
                gst::Caps::builder("application/x-rtp")
                    .field("media", "video")
                    .field("encoding-name", "H264")
                    .field("payload", 96i32)
                    .field("clock-rate", 90000i32)
                    .field("packetization-mode", "1")
                    .build(),
            )
            .build()?;
        let rtc = webrtcbin("phone-rtc-selftest-send")?;
        pipeline.add_many([&src, &vcaps, &enc, &parse, &pay, &rtpcaps, &rtc])?;
        gst::Element::link_many([&src, &vcaps, &enc, &parse, &pay, &rtpcaps])?;
        let sink_pad = rtc.request_pad_simple("sink_%u").context("webrtcbin sink pad")?;
        rtpcaps.static_pad("src").context("capsfilter src pad")?.link(&sink_pad)?;
        rtc.emit_by_name::<Option<gst_webrtc::WebRTCRTPTransceiver>>("get-transceiver", &[&0i32])
            .context("self-test transceiver")?
            .set_property("direction", gst_webrtc::WebRTCRTPTransceiverDirection::Sendonly);

        let local_ice_tx = out.clone();
        let ice_queue = Arc::new(Mutex::new((Generation(0), false, Vec::<IceCandidate>::new())));
        {
            let (ice_queue, session_id) = (ice_queue.clone(), session_id.clone());
            let seq = Arc::new(AtomicU64::new(1000));
            rtc.connect("on-ice-candidate", false, move |v| {
                let line = v[2].get::<String>().unwrap_or_default();
                if !line.is_empty() {
                    let cand = ice_candidate(v[1].get::<u32>().unwrap_or(0), line);
                    let mut q = ice_queue.lock().unwrap();
                    if q.1 {
                        let s = seq.fetch_add(1, SeqCst);
                        let _ = local_ice_tx.send(SessionInput::Message(
                            Envelope {
                                session: session_id.clone(),
                                generation: q.0,
                                seq: s,
                                body: Body::Ice(cand),
                            },
                            now_ns(),
                        ));
                    } else {
                        q.2.push(cand);
                    }
                }
                None
            });
        }
        let (neg_tx, neg_rx) = mpsc::channel::<()>();
        rtc.connect("on-negotiation-needed", false, move |_| {
            let _ = neg_tx.send(());
            None
        });

        pipeline.set_state(gst::State::Playing).context("starting the self-test sender")?;
        let enc_src = enc.static_pad("src").context("x264enc src pad")?;
        let thread = {
            let (stop, bus) = (stop.clone(), pipeline.bus().context("self-test bus")?);
            std::thread::Builder::new().name("phone-rtc-selftest".into()).spawn(move || {
                if let Err(e) = selftest_signalling(
                    &rtc,
                    &enc_src,
                    &neg_rx,
                    &rx,
                    &out,
                    &stop,
                    &bus,
                    &session_id,
                    &ice_queue,
                ) {
                    eprintln!("phone-rtc self-test sender: {}", redact_sensitive(&format!("{e:#}")));
                }
            })?
        };
        Ok(Self { pipeline, stop, thread: Some(thread) })
    }
}

#[allow(clippy::too_many_arguments)]
fn selftest_signalling(
    rtc: &gst::Element,
    enc_src: &gst::Pad,
    neg: &mpsc::Receiver<()>,
    rx: &mpsc::Receiver<Envelope>,
    out: &mpsc::Sender<SessionInput>,
    stop: &AtomicBool,
    bus: &gst::Bus,
    session_id: &str,
    ice_queue: &Mutex<(Generation, bool, Vec<IceCandidate>)>,
) -> Result<()> {
    let mut seq = 0u64;
    let mut next_seq = || {
        seq += 1;
        seq
    };
    let send = |generation: Generation, body: Body, next_seq: &mut dyn FnMut() -> u64| -> Result<()> {
        out.send(SessionInput::Message(
            Envelope { session: session_id.to_owned(), generation, seq: next_seq(), body },
            now_ns(),
        ))
        .map_err(|_| anyhow!("signalling channel closed"))
    };

    out.send(SessionInput::Connected { session: session_id.to_owned() })
        .map_err(|_| anyhow!("signalling channel closed"))?;
    send(Generation(0), Body::Caps(default_caps()), &mut next_seq)?;

    let mut generation = Generation(0);
    let mut configured = false;
    let mut offer_sent = false;
    let mut answered = false;
    let mut early_remote = Vec::new();
    let mut neg_ready = false;

    while !stop.load(SeqCst) {
        while let Some(msg) = bus.pop() {
            if let gst::MessageView::Error(e) = msg.view() {
                bail!("{}", redact_sensitive(&e.error().to_string()));
            }
        }
        if !neg_ready && neg.try_recv().is_ok() {
            neg_ready = true;
        }
        if configured && neg_ready && !offer_sent {
            let offer = create_description(rtc, "create-offer", "offer")?;
            set_description(rtc, "set-local-description", &offer)?;
            let text = offer.sdp().as_text().map_err(|_| anyhow!("offer SDP has no text form"))?;
            send(generation, Body::Offer { sdp: Sdp(text) }, &mut next_seq)?;
            offer_sent = true;
            let queued = {
                let mut q = ice_queue.lock().unwrap();
                q.0 = generation;
                q.1 = true;
                std::mem::take(&mut q.2)
            };
            for c in queued {
                send(generation, Body::Ice(c), &mut next_seq)?;
            }
        }
        match rx.recv_timeout(POLL) {
            Ok(env) => match env.body {
                Body::Select(_) => {
                    generation = env.generation;
                    send(generation, Body::Configured(default_configured()), &mut next_seq)?;
                    configured = true;
                }
                Body::Answer { sdp } if !answered => {
                    let desc = description(WebRTCSDPType::Answer, &sdp)?;
                    set_description(rtc, "set-remote-description", &desc)?;
                    answered = true;
                    early_remote.drain(..).for_each(|c: IceCandidate| add_candidate(rtc, &c));
                }
                Body::Ice(c) if answered => add_candidate(rtc, &c),
                Body::Ice(c) => early_remote.push(c),
                Body::Ping { host_send_ns } => {
                    let now = now_ns();
                    send(
                        generation,
                        Body::Pong { host_send_ns, phone_receive_ns: now, phone_reply_ns: now },
                        &mut next_seq,
                    )?;
                }
                Body::RequestIdr => {
                    let ev = gst_video::UpstreamForceKeyUnitEvent::builder().all_headers(true).build();
                    let _ = enc_src.send_event(ev);
                }
                Body::Stop { .. } | Body::Error { .. } => return Ok(()),
                _ => {}
            },
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                if stop.load(SeqCst) {
                    return Ok(());
                }
                bail!("signalling channel disconnected");
            }
        }
    }
    Ok(())
}

impl Drop for SelfTest {
    fn drop(&mut self) {
        self.stop.store(true, SeqCst);
        let _ = self.pipeline.set_state(gst::State::Null);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn cand(id: &str, typ: &str, proto: &str, ip: &str) -> StatEntry {
        StatEntry {
            stat_type: Some(WebRTCStatsType::LocalCandidate),
            id: Some(id.into()),
            candidate_type: Some(typ.into()),
            protocol: Some(proto.into()),
            address: Some(ip.into()),
            ..Default::default()
        }
    }

    fn pair(id: &str, local: &str, remote: &str) -> StatEntry {
        StatEntry {
            stat_type: Some(WebRTCStatsType::CandidatePair),
            id: Some(id.into()),
            local_candidate_id: Some(local.into()),
            remote_candidate_id: Some(remote.into()),
            ..Default::default()
        }
    }

    #[test]
    fn redact_sensitive_masks_ips_and_sdp_without_mangling_versions() {
        let msg = "failed to connect to 192.168.1.20:5000 and [fe80::1]:54321 from 2001:db8::1 (gst 1.28.9)";
        let out = redact_sensitive(msg);
        assert!(!out.contains("192.168.1.20"), "{out}");
        assert!(!out.contains("5000"), "{out}");
        assert!(!out.contains("fe80::1"), "{out}");
        assert!(!out.contains("2001:db8::1"), "{out}");
        assert!(out.contains("1.28.9"), "{out}");

        let sdp = "bad line\r\na=candidate:1 1 udp 100 10.0.0.2 12345 typ host\r\nv=0\r\no=- 1 2 IN IP4 10.0.0.2\r\nc=IN IP4 10.0.0.2\r\n";
        let out = redact_sensitive(sdp);
        assert!(!out.contains("10.0.0.2"), "{out}");
        assert!(!out.contains("candidate:"), "{out}");
        assert!(out.contains("bad line"), "{out}");

        let inline = "err candidate:1 1 udp 100 127.0.0.1 9000 typ host";
        assert_eq!(redact_sensitive(inline), "err <redacted>");
    }

    #[test]
    fn selected_pair_refuses_arbitrary_fallback_and_honors_transport_id() {
        let mut arb = pair("p-arb", "l1", "r1");
        arb.state = Some("in-progress".into());
        let sel = pair("p-sel", "l2", "r2");
        let entries = vec![
            arb.clone(),
            sel,
            cand("l1", "relay", "tcp", "127.0.0.1"),
            cand("r1", "relay", "tcp", "127.0.0.1"),
            cand("l2", "host", "udp", "127.0.0.1"),
            cand("r2", "host", "udp", "127.0.0.1"),
            StatEntry {
                stat_type: Some(WebRTCStatsType::Transport),
                selected_candidate_pair_id: Some("p-sel".into()),
                ..Default::default()
            },
        ];
        let got = selected_pair_from_entries(&entries).unwrap().unwrap();
        assert_eq!(got.local, CandidateType::Host);
        assert_eq!(got.transport, Transport::Udp);

        // No transport field and only unselected pair -> Ok(None), never arbitrary fallback.
        let only_arb =
            vec![arb, cand("l1", "host", "udp", "127.0.0.1"), cand("r1", "host", "udp", "127.0.0.1")];
        assert_eq!(selected_pair_from_entries(&only_arb), Ok(None));

        // Empty selected-candidate-pair-id on Transport -> Ok(None) even if a pair claims selected=true.
        let mut p_sel = pair("p1", "l2", "r2");
        p_sel.selected = true;
        let empty_t = vec![
            StatEntry {
                stat_type: Some(WebRTCStatsType::Transport),
                selected_candidate_pair_id: Some(String::new()),
                ..Default::default()
            },
            p_sel.clone(),
            cand("l2", "host", "udp", "127.0.0.1"),
            cand("r2", "host", "udp", "127.0.0.1"),
        ];
        assert_eq!(selected_pair_from_entries(&empty_t), Ok(None));

        // Absent transport field + unique nominated+succeeded -> Ok(Some).
        let mut p_nom = pair("p2", "l2", "r2");
        p_nom.nominated = true;
        p_nom.state = Some("succeeded".into());
        let ok_nom = vec![
            p_nom.clone(),
            cand("l2", "host", "udp", "127.0.0.1"),
            cand("r2", "host", "udp", "127.0.0.1"),
        ];
        assert!(selected_pair_from_entries(&ok_nom).unwrap().is_some());

        // Ambiguous multiple selected/nominated pairs -> Ok(None).
        let ambig = vec![
            p_sel,
            p_nom,
            cand("l2", "host", "udp", "127.0.0.1"),
            cand("r2", "host", "udp", "127.0.0.1"),
        ];
        assert_eq!(selected_pair_from_entries(&ambig), Ok(None));
    }

    #[test]
    fn colorimetry_maps_known_pairs_and_flags_unknown() {
        assert_eq!(
            map_colorimetry(gst_video::VideoColorMatrix::Bt709, gst_video::VideoColorRange::Range16_235),
            (YuvMatrix::Bt709, YuvRange::Limited, true)
        );
        assert_eq!(
            map_colorimetry(gst_video::VideoColorMatrix::Bt709, gst_video::VideoColorRange::Range0_255),
            (YuvMatrix::Bt709, YuvRange::Full, true)
        );
        assert_eq!(
            map_colorimetry(gst_video::VideoColorMatrix::Bt601, gst_video::VideoColorRange::Range0_255),
            (YuvMatrix::Bt601, YuvRange::Full, true)
        );
        assert_eq!(
            map_colorimetry(gst_video::VideoColorMatrix::Unknown, gst_video::VideoColorRange::Unknown),
            (YuvMatrix::Bt601, YuvRange::Limited, false)
        );
    }

    #[test]
    fn rtp_header_parser_reads_ssrc_timestamp_and_seq() {
        let mut pkt = [0u8; 12];
        pkt[0] = 0x80; // version 2
        pkt[2..4].copy_from_slice(&0x1234u16.to_be_bytes());
        pkt[4..8].copy_from_slice(&0xAABB_CCDDu32.to_be_bytes());
        pkt[8..12].copy_from_slice(&0x1122_3344u32.to_be_bytes());
        assert_eq!(parse_rtp_header(&pkt), Some((0x1122_3344, 0xAABB_CCDD, 0x1234)));
        assert_eq!(parse_rtp_header(&pkt[..11]), None);
        pkt[0] = 0x00;
        assert_eq!(parse_rtp_header(&pkt), None);
    }

    #[test]
    fn parse_rtp_key_validates_version_and_csrc_length() {
        let mut pkt = [0u8; 20];
        pkt[0] = 0x80; // version 2, cc = 0
        pkt[4..8].copy_from_slice(&0x0102_0304u32.to_be_bytes());
        pkt[8..12].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
        assert_eq!(parse_rtp_key(&pkt[..12]), Some(RtpKey { ssrc: 0xDEAD_BEEF, rtp_timestamp: 0x0102_0304 }));

        // Two CSRCs require 12 + 4 * 2 = 20 bytes.
        pkt[0] = 0x82; // version 2, cc = 2
        assert_eq!(parse_rtp_key(&pkt[..20]), Some(RtpKey { ssrc: 0xDEAD_BEEF, rtp_timestamp: 0x0102_0304 }));
        assert_eq!(parse_rtp_key(&pkt[..19]), None);

        // Short header (< 12 bytes).
        pkt[0] = 0x80;
        assert_eq!(parse_rtp_key(&pkt[..11]), None);
        assert_eq!(parse_rtp_key(&[]), None);

        // Wrong RTP version (v1 and v3).
        pkt[0] = 0x40;
        assert_eq!(parse_rtp_key(&pkt[..12]), None);
        pkt[0] = 0xC0;
        assert_eq!(parse_rtp_key(&pkt[..12]), None);
    }

    fn make_rtp_buffer(ssrc: u32, rtp_ts: u32, pts_ns: Option<u64>) -> gst::Buffer {
        let mut pkt = [0u8; 12];
        pkt[0] = 0x80; // version 2, cc = 0
        pkt[4..8].copy_from_slice(&rtp_ts.to_be_bytes());
        pkt[8..12].copy_from_slice(&ssrc.to_be_bytes());
        let mut buf = gst::Buffer::from_mut_slice(pkt.to_vec());
        if let Some(ns) = pts_ns {
            buf.get_mut().unwrap().set_pts(gst::ClockTime::from_nseconds(ns));
        }
        buf
    }

    #[test]
    fn a_gstreamer_that_does_not_check_the_senders_certificate_is_refused() {
        for old in [(1, 24, 2), (1, 26, 11), (1, 28, 2), (1, 28, 4)] {
            let refused = check_gstreamer(old).unwrap_err().to_string();
            assert!(refused.contains("1.28.5"), "{refused}");
        }
        for new in [(1, 28, 5), (1, 28, 9), (1, 30, 0), (2, 0, 0)] {
            check_gstreamer(new).unwrap();
        }
    }

    #[test]
    fn receiver_timing_glue_maps_valid_frames_and_rejects_untrusted_cases() {
        const MS: i64 = 1_000_000;
        const S: i64 = 1_000_000_000;
        const OFFSET: i64 = 200 * S;
        const GEOM_ID: u64 = 0xCAFE_BABE_1234_5678;

        gst::init().unwrap();
        let (out_tx, _out_rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(Shared::new(loopback_policy(), out_tx, stop));

        // Drive Session to a configured stream carrying a known geometry_id.
        let _ = step_session(&shared, Event::Connected { session: "timing-1".into() }).unwrap();
        let _ = step_session(
            &shared,
            Event::Message(Envelope {
                session: "timing-1".into(),
                generation: Generation(0),
                seq: 1,
                body: Body::Caps(default_caps()),
            }),
        )
        .unwrap();
        let _ = step_session(&shared, Event::Select(choose_mode(&default_caps()))).unwrap();
        let mut cfg = default_configured();
        cfg.geometry_id = GEOM_ID;
        let _ = step_session(
            &shared,
            Event::Message(Envelope {
                session: "timing-1".into(),
                generation: Generation(1),
                seq: 2,
                body: Body::Configured(cfg),
            }),
        )
        .unwrap();

        let h0 = 10 * S;
        let h3 = h0 + 5 * MS; // 2 ms up + 1 ms phone proc + 2 ms down
        let p1 = h0 + 2 * MS + OFFSET;
        let p2 = p1 + MS;
        deliver_timing_body(
            &shared,
            Body::Pong { host_send_ns: h0, phone_receive_ns: p1, phone_reply_ns: p2 },
            h3,
        );

        let make_ft = |ssrc, rtp_timestamp, seq, sensor_host_ns, timebase| {
            Body::FrameTime(super::super::proto::FrameTime {
                ssrc,
                rtp_timestamp,
                capture_seq: seq,
                sensor_ns: sensor_host_ns + OFFSET,
                exposure_ns: Some(4 * MS),
                encoder_output_ns: sensor_host_ns + OFFSET + 10 * MS,
                timebase,
            })
        };

        let geometry = || FrameGeometry::of(&shared.session.lock().unwrap());
        let mut frame = Frame::empty();
        // 0. Missing frame_time, and no mapped picture before -> Unmapped.
        record_rtp_buffer(&shared, &make_rtp_buffer(0x1111, 87_000, Some(500_000)));
        let ready_first = h0 + 25 * MS;
        apply_decoded_metadata(&shared, geometry(), Some(500_000), ready_first, &mut frame);
        assert_eq!(frame.timing_source, TimingSource::Unmapped);
        assert_eq!(frame.timing.exposure_mid_ns, ready_first);
        assert_eq!(frame.geometry_id, Some(GEOM_ID));

        // 1. Valid Realtime + pong + matching RTP/PTS/frame_time -> Mapped with accurate midpoint.
        let buf_ok = make_rtp_buffer(0x1111, 90_000, Some(1_000_000));
        record_rtp_buffer(&shared, &buf_ok);
        deliver_timing_body(
            &shared,
            make_ft(0x1111, 90_000, 1, h0 + 20 * MS, SensorTimebase::Realtime),
            h0 + 35 * MS,
        );
        let ready_ok = h0 + 40 * MS;
        apply_decoded_metadata(&shared, geometry(), Some(1_000_000), ready_ok, &mut frame);
        assert_eq!(frame.timing_source, TimingSource::Mapped);
        assert_eq!(frame.timing.received_ns, ready_ok);
        assert_eq!(frame.timing.exposure_mid_ns, h0 + 22 * MS);
        assert_eq!(frame.geometry_id, Some(GEOM_ID));
        assert_eq!(shared.mapped_frames.load(SeqCst), 1);
        assert_eq!(shared.mapped_by_reference.load(SeqCst), 0);
        assert!(shared.last_uncertainty_ns.load(SeqCst) >= 2 * MS as u64);

        // 2. frame_time after the picture -> Mapped by the RTP distance to the picture before.
        shared.tally.lock().unwrap().open(now_ns());
        let buf_late = make_rtp_buffer(0x1111, 93_000, Some(2_000_000));
        record_rtp_buffer(&shared, &buf_late);
        let ready_late = h0 + 75 * MS;
        apply_decoded_metadata(&shared, geometry(), Some(2_000_000), ready_late, &mut frame);
        assert_eq!(frame.timing_source, TimingSource::Mapped);
        assert_eq!(frame.timing.received_ns, ready_late);
        assert_eq!(frame.timing.exposure_mid_ns, h0 + 22 * MS + 33_333_333);
        assert_eq!(shared.mapped_by_reference.load(SeqCst), 1);
        let sampled = || shared.tally.lock().unwrap().sampled();
        assert_eq!(sampled(), (0, None), "the mode probe takes the age from the picture's own frame_time");
        deliver_timing_body(
            &shared,
            make_ft(0x1111, 93_000, 2, h0 + 53 * MS, SensorTimebase::Realtime),
            h0 + 80 * MS,
        );
        assert_eq!(sampled(), (1, Some(20.0)));

        // 3. Unknown timebase -> Unmapped.
        let buf_unk = make_rtp_buffer(0x1111, 96_000, Some(3_000_000));
        record_rtp_buffer(&shared, &buf_unk);
        deliver_timing_body(
            &shared,
            make_ft(0x1111, 96_000, 3, h0 + 45 * MS, SensorTimebase::Unknown),
            h0 + 55 * MS,
        );
        let ready_unk = h0 + 60 * MS;
        apply_decoded_metadata(&shared, geometry(), Some(3_000_000), ready_unk, &mut frame);
        assert_eq!(frame.timing_source, TimingSource::Unmapped);
        assert_eq!(frame.timing.exposure_mid_ns, ready_unk);

        // 4. Ambiguous PTS (two distinct RTP timestamps share one PTS) -> Unmapped.
        let buf_amb1 = make_rtp_buffer(0x1111, 99_000, Some(4_000_000));
        let buf_amb2 = make_rtp_buffer(0x1111, 102_000, Some(4_000_000));
        record_rtp_buffer(&shared, &buf_amb1);
        record_rtp_buffer(&shared, &buf_amb2);
        deliver_timing_body(
            &shared,
            make_ft(0x1111, 99_000, 4, h0 + 55 * MS, SensorTimebase::Realtime),
            h0 + 65 * MS,
        );
        let ready_amb = h0 + 70 * MS;
        apply_decoded_metadata(&shared, geometry(), Some(4_000_000), ready_amb, &mut frame);
        assert_eq!(frame.timing_source, TimingSource::Unmapped);
        assert_eq!(frame.timing.exposure_mid_ns, ready_amb);

        // 5. Missing PTS on RTP buffer and decoded frame -> Unmapped.
        let buf_no_pts = make_rtp_buffer(0x1111, 105_000, None);
        record_rtp_buffer(&shared, &buf_no_pts);
        let ready_no_pts = h0 + 75 * MS;
        apply_decoded_metadata(&shared, geometry(), None, ready_no_pts, &mut frame);
        assert_eq!(frame.timing_source, TimingSource::Unmapped);
        assert_eq!(frame.timing.exposure_mid_ns, ready_no_pts);

        // 6. Stale sync (beyond max_sync_age_ns = 5s) -> Unmapped.
        let buf_stale = make_rtp_buffer(0x1111, 108_000, Some(6_000_000));
        record_rtp_buffer(&shared, &buf_stale);
        let stale_now = h3 + 5 * S + 1;
        deliver_timing_body(
            &shared,
            make_ft(0x1111, 108_000, 6, stale_now - 20 * MS, SensorTimebase::Realtime),
            stale_now,
        );
        apply_decoded_metadata(&shared, geometry(), Some(6_000_000), stale_now, &mut frame);
        assert_eq!(frame.timing_source, TimingSource::Unmapped);
        assert_eq!(frame.timing.exposure_mid_ns, stale_now);

        // 7. ResetFrameState clears sync and maps; Disconnected clears configured geometry_id.
        let _ = step_session(&shared, Event::Disconnected).unwrap();
        reset_frame_state(&shared);
        let reset_now = stale_now + 10 * MS;
        apply_decoded_metadata(&shared, geometry(), Some(1_000_000), reset_now, &mut frame);
        assert_eq!(frame.timing_source, TimingSource::Unmapped);
        assert_eq!(frame.timing.exposure_mid_ns, reset_now);
        assert_eq!(frame.geometry_id, None);
        assert_eq!(shared.mapped_frames.load(SeqCst), 2);
        assert_eq!(shared.unmapped_frames.load(SeqCst), 6);
    }

    #[test]
    fn the_clock_survives_a_mode_change_but_not_a_reconnect() {
        const MS: i64 = 1_000_000;
        const S: i64 = 1_000_000_000;
        const OFFSET: i64 = 200 * S;

        gst::init().unwrap();
        let (out_tx, _out_rx) = mpsc::channel();
        let shared = Shared::new(loopback_policy(), out_tx, Arc::new(AtomicBool::new(false)));
        let run = |event| {
            for action in step_session(&shared, event).unwrap() {
                if action == Action::ResetFrameState {
                    reset_frame_state(&shared);
                }
            }
        };
        let clock = |now| shared.timing.lock().unwrap().clock_estimate(now);
        let pong_at = |h0: i64| {
            let p = h0 + MS + OFFSET;
            deliver_timing_body(
                &shared,
                Body::Pong { host_send_ns: h0, phone_receive_ns: p, phone_reply_ns: p },
                h0 + 2 * MS,
            );
        };
        // The source of a frame captured at `at`, whose metadata arrives before it is decoded.
        let frame_at = |at: i64, pts: u64| {
            record_rtp_buffer(&shared, &make_rtp_buffer(0x1111, 90_000, Some(pts)));
            let ft = super::super::proto::FrameTime {
                ssrc: 0x1111,
                rtp_timestamp: 90_000,
                capture_seq: 1,
                sensor_ns: at + OFFSET,
                exposure_ns: Some(4 * MS),
                encoder_output_ns: at + OFFSET + 10 * MS,
                timebase: SensorTimebase::Realtime,
            };
            deliver_timing_body(&shared, Body::FrameTime(ft), at + 15 * MS);
            let mut frame = Frame::empty();
            apply_decoded_metadata(&shared, FrameGeometry::default(), Some(pts), at + 20 * MS, &mut frame);
            frame.timing_source
        };

        run(Event::Connected { session: "clock-1".into() });
        let caps = Body::Caps(default_caps());
        run(Event::Message(Envelope {
            session: "clock-1".into(),
            generation: Generation(0),
            seq: 1,
            body: caps,
        }));
        pong_at(10 * S);
        let synced = clock(10 * S + 2 * MS).unwrap();
        run(Event::Select(choose_mode(&default_caps())));
        assert_eq!(clock(10 * S + 2 * MS), Ok(synced), "the first select dropped the clock");
        shared.tally.lock().unwrap().open(now_ns());
        assert_eq!(frame_at(10 * S + 10 * MS, 1_000), TimingSource::Mapped);
        let sampled = shared.tally.lock().unwrap().sampled();
        assert_eq!(sampled, (1, Some(18.0)), "20 ms after its capture, 18 ms after its mid-exposure");

        // The same RTP timestamp with another PTS is ambiguous unless the maps were cleared.
        run(Event::Select(choose_mode(&default_caps())));
        assert_eq!(frame_at(10 * S + 100 * MS, 2_000), TimingSource::Mapped, "no pong since the mode change");

        let now = 11 * S;
        run(Event::Disconnected);
        assert_eq!(clock(now), Err(super::super::timing::UnknownReason::NoSync));
        pong_at(now);
        run(Event::Connected { session: "clock-2".into() });
        assert_eq!(clock(now + 2 * MS), Err(super::super::timing::UnknownReason::NoSync));
    }

    pub(in crate::phone_rtc) static GST_TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(in crate::phone_rtc) fn decoder_is_decided() -> bool {
        DECODER.get().is_some()
    }

    /// Sees every receiver right after it was opened, also one inside another source.
    type OnOpen = Box<dyn FnMut(&Receiver) + Send>;
    pub(in crate::phone_rtc) static OPENED: Mutex<Option<OnOpen>> = Mutex::new(None);

    /// What must be gone after a receiver was dropped.
    #[derive(Clone)]
    pub(in crate::phone_rtc) struct Remains {
        pipeline: gst::glib::WeakRef<gst::Pipeline>,
        rtc: gst::glib::WeakRef<gst::Element>,
        shared: std::sync::Weak<Shared>,
    }

    impl Remains {
        /// Also lets the receiver connect over loopback.
        pub(in crate::phone_rtc) fn of(rx: &Receiver) -> Self {
            let rtc = rx.pipeline.by_name("phone-rtc-recv").unwrap();
            gather_on_loopback(&rtc);
            Self {
                pipeline: rx.pipeline.downgrade(),
                rtc: rtc.downgrade(),
                shared: Arc::downgrade(&rx.shared),
            }
        }

        pub(in crate::phone_rtc) fn left(&self) -> Vec<&'static str> {
            let mut left = Vec::new();
            left.extend(self.pipeline.upgrade().map(|_| "pipeline"));
            left.extend(self.rtc.upgrade().map(|_| "webrtcbin"));
            left.extend(self.shared.upgrade().map(|_| "shared state"));
            left
        }

        /// As when an element of the running pipeline fails.
        pub(in crate::phone_rtc) fn break_pipeline(&self) {
            let rtc = self.rtc.upgrade().unwrap();
            gst::element_error!(rtc, gst::StreamError::Failed, ("broken by the test"));
        }

        /// The camera mode is still being chosen, or its first picture has not been noticed yet.
        pub(in crate::phone_rtc) fn choosing(&self) -> bool {
            self.shared.upgrade().is_some_and(|shared| shared.mode_pending.load(SeqCst))
        }

        /// The number of the last message that the host has processed.
        pub(in crate::phone_rtc) fn last_seq(&self) -> Option<u64> {
            self.shared.upgrade()?.session.lock().unwrap().last_rx_seq()
        }

        /// Runs `f` while the signalling thread can process nothing.
        pub(in crate::phone_rtc) fn while_busy(&self, f: impl FnOnce()) {
            let shared = self.shared.upgrade().unwrap();
            let _session = shared.session.lock().unwrap();
            f();
        }
    }

    pub(in crate::phone_rtc) fn loopback_policy() -> LanPolicy {
        LanPolicy::new(Ipv4Addr::LOCALHOST, 8, true).unwrap()
    }

    /// Steps a new session through caps, select, configured, offer, answer and the pair check.
    fn connect_to_waiting_for_idr(
        shared: &Shared,
        session_id: &str,
        caps: PhoneCaps,
        configured: ConfiguredStream,
    ) -> Result<(), SessionError> {
        let offer = "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=group:BUNDLE 0\r\n\
            m=video 9 UDP/TLS/RTP/SAVPF 96\r\nc=IN IP4 127.0.0.1\r\na=mid:0\r\na=sendonly\r\n\
            a=rtpmap:96 H264/90000\r\na=fmtp:96 profile-level-id=42e01f;packetization-mode=1\r\n";
        let answer = "v=0\r\no=- 2 1 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\na=group:BUNDLE 0\r\n\
            m=video 9 UDP/TLS/RTP/SAVPF 96\r\nc=IN IP4 127.0.0.1\r\na=mid:0\r\na=recvonly\r\n\
            a=rtpmap:96 H264/90000\r\na=fmtp:96 profile-level-id=42e01f;packetization-mode=1\r\n";
        step_session(shared, Event::Connected { session: session_id.into() })?;
        step_session(
            shared,
            Event::Message(Envelope {
                session: session_id.into(),
                generation: Generation(0),
                seq: 1,
                body: Body::Caps(caps.clone()),
            }),
        )?;
        step_session(shared, Event::Select(choose_mode(&caps)))?;
        step_session(
            shared,
            Event::Message(Envelope {
                session: session_id.into(),
                generation: Generation(1),
                seq: 2,
                body: Body::Configured(configured),
            }),
        )?;
        step_session(
            shared,
            Event::Message(Envelope {
                session: session_id.into(),
                generation: Generation(1),
                seq: 3,
                body: Body::Offer { sdp: Sdp(offer.into()) },
            }),
        )?;
        step_session(shared, Event::LocalAnswer(Sdp(answer.into())))?;
        step_session(
            shared,
            Event::SelectedPair(SelectedPair {
                local: CandidateType::Host,
                remote: CandidateType::Host,
                transport: Transport::Udp,
                local_address: Ipv4Addr::LOCALHOST,
                remote_address: Ipv4Addr::LOCALHOST,
            }),
        )?;
        Ok(())
    }

    /// 4000x3000 active array on an 8x6 mm sensor, so 6 mm is 3000 px and 3 mm is 1500 px.
    fn fixture_lens(id: &str, focal_mm: Option<f32>) -> LensCaps {
        LensCaps {
            id: id.into(),
            active_array: Size { width: 4000, height: 3000 },
            physical_size_mm: Some([8.0, 6.0]),
            pixel_array: Some(Size { width: 4000, height: 3000 }),
            focal_lengths_mm: focal_mm.into_iter().collect(),
            ..default_caps().lenses[0].clone()
        }
    }

    fn fixture_caps() -> PhoneCaps {
        let lenses = vec![
            fixture_lens("tele", Some(6.0)),
            fixture_lens("wide", Some(3.0)),
            fixture_lens("bare", None),
        ];
        PhoneCaps { lenses, ..default_caps() }
    }

    /// The whole sensor as 1280x960, upright.
    fn fixture_stream(lens_id: &str) -> ConfiguredStream {
        ConfiguredStream {
            lens_id: lens_id.into(),
            size: Size { width: 1280, height: 960 },
            crop: Rect { x: 0, y: 0, width: 4000, height: 3000 },
            geometry_id: 7,
            ..default_configured()
        }
    }

    fn fixture_shared(first: ConfiguredStream) -> Shared {
        let (out_tx, _) = mpsc::channel();
        let shared = Shared::new(loopback_policy(), out_tx, Arc::new(AtomicBool::new(false)));
        connect_to_waiting_for_idr(&shared, "geometry-1", fixture_caps(), first).unwrap();
        shared
    }

    fn select_next(shared: &Shared) {
        step_session(shared, Event::Select(choose_mode(&fixture_caps()))).unwrap();
    }

    fn send_configured(shared: &Shared, configured: ConfiguredStream) {
        let generation = shared.session_snapshot().2;
        let body = Body::Configured(configured);
        let env = Envelope { session: "geometry-1".into(), generation, seq: 10 + generation.0, body };
        step_session(shared, Event::Message(env)).unwrap();
    }

    /// The gate and metadata steps of `next_frame` for an IDR of the current generation.
    fn accept_current(shared: &Shared) -> Option<FrameGeometry> {
        let (_, session, generation) = shared.session_snapshot();
        let session = session.unwrap();
        let _ = step_session(shared, Event::IdrDecoded { session: session.clone(), generation });
        shared.accept_frame(&session, generation)
    }

    fn stamped(shared: &Shared, geometry: FrameGeometry) -> Frame {
        let mut frame = Frame::empty();
        (frame.width, frame.height) = (1280, 960);
        apply_decoded_metadata(shared, geometry, None, now_ns(), &mut frame);
        frame
    }

    #[test]
    fn the_phones_geometry_reaches_the_tracker_angles_and_resets_it() {
        let zoomed = ConfiguredStream {
            crop: Rect { x: 1000, y: 750, width: 2000, height: 1500 },
            ..fixture_stream("tele")
        };
        let rotated = ConfiguredStream {
            rotation: Rotation::R90,
            stream_orientation: StreamOrientation::Sensor,
            ..fixture_stream("tele")
        };
        let mirrored = ConfiguredStream { mirrored: true, ..fixture_stream("tele") };
        // The detection is a quarter of the picture width right of centre: 2 mm on the full
        // 8 mm sensor, 1 mm in the 2x crop. The tangent is that distance over the focal length.
        let (tele, wide) = (2.0f64 / 6.0, 2.0f64 / 3.0);
        let modes = [
            ("tele", fixture_stream("tele"), tele, 0.0),
            ("wide", fixture_stream("wide"), wide, 0.0),
            ("2x crop", zoomed, tele / 2.0, 0.0),
            // Turning the picture clockwise moves its right side to the bottom.
            ("quarter turn", rotated, 0.0, tele),
            ("mirrored", mirrored, -tele, 0.0),
        ];

        let cfg = crate::config::FileConfig::default();
        let mut tcfg = cfg.tracker_config();
        tcfg.auto_ctl = None;
        tcfg.assoc.birth_min_hits = 1;
        let mut person = taff_core::sim::person_at(960.0, 480.0);
        for k in &mut person.keypoints[..5] {
            (k[0], k[1]) = (960.0, 480.0);
        }

        let shared = fixture_shared(modes[0].1.clone());
        let (mut tracker, mut current_id) = (None, None);
        for (i, (name, configured, tan_pan, tan_tilt)) in modes.into_iter().enumerate() {
            if i > 0 {
                select_next(&shared);
                send_configured(&shared, configured);
            }
            for nth in 1..=3u16 {
                let frame = stamped(&shared, accept_current(&shared).unwrap());
                let core = crate::core_for_frame(&mut tracker, &mut current_id, &frame, &tcfg, &cfg);
                let out = core.step(&[person], frame.timing, frame.timing.received_ns);
                assert_eq!(out.packet.sequence, nth, "{name}: one reset per mode, none within it");
                if nth == 1 {
                    let (pan, tilt) = (tan_pan.atan().to_degrees(), tan_tilt.atan().to_degrees());
                    assert!(
                        (out.pan_deg - pan).abs() < 1e-3 && (out.tilt_deg - tilt).abs() < 1e-3,
                        "{name}: got ({}, {}), expected ({pan}, {tilt})",
                        out.pan_deg,
                        out.tilt_deg
                    );
                }
            }
        }
    }

    #[test]
    fn a_frame_keeps_the_geometry_of_its_own_generation() {
        let shared = fixture_shared(fixture_stream("tele"));
        let old = accept_current(&shared).unwrap();
        assert!(old.camera.is_some());

        select_next(&shared);
        assert!(shared.session.lock().unwrap().geometry().is_none());
        assert_eq!(accept_current(&shared), None, "no frame before the phone confirms the mode");

        // Media is already connected, so the next frame can follow this message at once.
        send_configured(&shared, fixture_stream("wide"));
        assert_eq!(shared.session_snapshot().0, State::WaitingForIdr);
        let new = accept_current(&shared).unwrap();
        let fx = |g: FrameGeometry| 1.0 / g.camera.unwrap().inv[0];
        assert!((fx(old) - 960.0).abs() < 1e-9 && (fx(new) - 480.0).abs() < 1e-9);
        assert_ne!(old.id, new.id);

        // A frame accepted just before the change is still stamped with the old geometry.
        let late = stamped(&shared, old);
        assert_eq!((late.geometry_id, late.camera), (old.id, old.camera));

        step_session(&shared, Event::Disconnected).unwrap();
        assert!(shared.session.lock().unwrap().geometry().is_none());
    }

    #[test]
    fn unknown_fov_and_broken_geometry_keep_the_config_fov_and_stay_distinct() {
        let notices = |shared: &Shared| std::mem::take(&mut *shared.geometry_notices.lock().unwrap());
        let outcome = |shared: &Shared| shared.session.lock().unwrap().geometry().cloned().unwrap();
        let cfg = crate::config::FileConfig::default();
        let config_camera = |frame: &Frame| {
            let (mut tracker, mut id) = (None, None);
            let core = crate::core_for_frame(&mut tracker, &mut id, frame, &cfg.tracker_config(), &cfg);
            *core.camera() == cfg.camera_model(1280, 960)
        };

        let shared = fixture_shared(fixture_stream("bare"));
        for _ in 0..3 {
            let frame = stamped(&shared, accept_current(&shared).unwrap());
            assert_eq!((frame.geometry_id, frame.camera), (Some(7), None));
            assert!(config_camera(&frame));
        }
        assert!(!outcome(&shared).unwrap_err().is_broken_geometry());
        let lines = notices(&shared);
        assert_eq!(lines.len(), 1, "one notice per generation: {lines:?}");
        assert!(lines[0].contains("camera.fov") && lines[0].contains("calibrate"), "{lines:?}");

        let wrong_aspect = ConfiguredStream {
            crop: Rect { x: 0, y: 0, width: 4000, height: 2250 },
            ..fixture_stream("tele")
        };
        for broken in [wrong_aspect, fixture_stream("not in the caps")] {
            select_next(&shared);
            send_configured(&shared, broken);
            for _ in 0..3 {
                let frame = stamped(&shared, accept_current(&shared).unwrap());
                assert_eq!((frame.geometry_id, frame.camera), (Some(7), None));
                assert!(config_camera(&frame));
            }
            assert!(outcome(&shared).unwrap_err().is_broken_geometry());
            let lines = notices(&shared);
            assert_eq!(lines.len(), 1, "one warning per generation: {lines:?}");
            assert!(
                lines[0].contains("not trustworthy") && lines[0].contains("broken geometry"),
                "{lines:?}"
            );
        }
    }

    #[test]
    fn resolved_geometry_is_announced_once_with_drift_and_sideways_notices() {
        let shared = fixture_shared(fixture_stream("tele"));
        let notices = || std::mem::take(&mut *shared.geometry_notices.lock().unwrap());
        let own_id = accept_current(&shared).unwrap().id.unwrap();
        assert_ne!(own_id, 7);
        let lines = notices();
        assert_eq!(lines.len(), 2, "{lines:?}");
        // 2 * atan(4 mm / 6 mm) by 2 * atan(3 mm / 6 mm).
        assert!(lines[0].contains("67.4 x 53.1 deg") && lines[0].contains("rotation 0 deg"), "{lines:?}");
        assert!(lines[1].contains("drift") && !lines[1].contains(&own_id.to_string()), "{lines:?}");

        select_next(&shared);
        send_configured(&shared, ConfiguredStream { geometry_id: own_id, ..fixture_stream("tele") });
        let lines = notices();
        assert_eq!(lines.len(), 1, "the same ID on both sides needs no warning: {lines:?}");

        for (lens, rotation, orientation, sideways) in [
            ("tele", Rotation::R90, StreamOrientation::Sensor, true),
            ("bare", Rotation::R270, StreamOrientation::Sensor, true),
            ("tele", Rotation::R0, StreamOrientation::Sensor, false),
            ("tele", Rotation::R180, StreamOrientation::Upright, false),
        ] {
            select_next(&shared);
            let stream_orientation = orientation;
            send_configured(
                &shared,
                ConfiguredStream { rotation, stream_orientation, ..fixture_stream(lens) },
            );
            let count = notices().iter().filter(|l| l.contains("landscape")).count();
            assert_eq!(count, usize::from(sideways), "{lens} {rotation:?} {orientation:?}");
        }
    }

    #[test]
    fn a_picture_of_another_size_does_not_get_the_camera_model() {
        let shared = fixture_shared(fixture_stream("tele"));
        let geometry = accept_current(&shared).unwrap();
        let mut frame = Frame::empty();
        (frame.width, frame.height) = (640, 480);
        apply_decoded_metadata(&shared, geometry, None, now_ns(), &mut frame);
        assert_eq!((frame.geometry_id, frame.camera), (geometry.id, None));
        assert!(geometry.camera.is_some());
    }

    fn is_loopback_candidate(line: &str) -> bool {
        super::super::session::check_candidate(line, &loopback_policy()).is_ok()
    }

    /// Strips SPS (type 7) and PPS (type 8) NAL units from Annex B or 4-byte-length AVC buffers.
    fn strip_sps_pps(data: &[u8]) -> Option<Vec<u8>> {
        if data.len() < 4 {
            return None;
        }
        // Check Annex B start code.
        if data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1]) {
            let mut starts = Vec::new();
            let mut i = 0;
            while i + 3 <= data.len() {
                if i + 4 <= data.len() && data[i..i + 4] == [0, 0, 0, 1] {
                    starts.push((i, 4));
                    i += 4;
                } else if data[i..i + 3] == [0, 0, 1] {
                    starts.push((i, 3));
                    i += 3;
                } else {
                    i += 1;
                }
            }
            let mut out = Vec::with_capacity(data.len());
            let mut stripped = false;
            for idx in 0..starts.len() {
                let (s, sc_len) = starts[idx];
                let e = starts.get(idx + 1).map(|(p, _)| *p).unwrap_or(data.len());
                if s + sc_len < e {
                    let nal_type = data[s + sc_len] & 0x1F;
                    if nal_type == 7 || nal_type == 8 {
                        stripped = true;
                        continue;
                    }
                }
                out.extend_from_slice(&data[s..e]);
            }
            return stripped.then_some(out);
        }
        // Assume 4-byte big-endian length-prefixed AVC.
        let mut i = 0;
        let mut out = Vec::with_capacity(data.len());
        let mut stripped = false;
        while i + 4 <= data.len() {
            let len = u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
            if i + 4 + len > data.len() {
                return None;
            }
            if len > 0 {
                let nal_type = data[i + 4] & 0x1F;
                if nal_type == 7 || nal_type == 8 {
                    stripped = true;
                    i += 4 + len;
                    continue;
                }
            }
            out.extend_from_slice(&data[i..i + 4 + len]);
            i += 4 + len;
        }
        stripped.then_some(out)
    }

    /// What the phone of `NetsimSender` does. The default answers every `select` with the same
    /// picture and reports no capture times.
    pub(in crate::phone_rtc) struct Script {
        pub(in crate::phone_rtc) caps: PhoneCaps,
        /// The brightness of all its pictures, instead of a test pattern.
        pub(in crate::phone_rtc) grey: Option<u8>,
        /// Applies the selected size and rate, and reports when each picture was captured.
        pub(in crate::phone_rtc) camera: bool,
        /// From the first `configured` to the offer.
        pub(in crate::phone_rtc) offer_delay: Duration,
        /// Fails to configure this mode, which the phone does not report.
        pub(in crate::phone_rtc) silent: Option<(u32, u32)>,
        /// Checks the connection at once, but sends no candidate of its own while this is true.
        pub(in crate::phone_rtc) hold_ice: Option<Arc<AtomicBool>>,
        /// Changes the offer on its way to the host.
        pub(in crate::phone_rtc) edit_offer: fn(String) -> String,
    }

    impl Default for Script {
        fn default() -> Self {
            Self {
                caps: default_caps(),
                grey: None,
                camera: false,
                offer_delay: Duration::ZERO,
                silent: None,
                hold_ice: None,
                edit_offer: |offer| offer,
            }
        }
    }

    /// A `select` as the phone got it: height, rate, and whether it had the host's answer by then.
    pub(in crate::phone_rtc) type Selected = (u32, u32, bool);

    fn test_video(size: Size, fps: u32) -> gst::Caps {
        gst::Caps::builder("video/x-raw")
            .field("width", size.width as i32)
            .field("height", size.height as i32)
            .field("framerate", gst::Fraction::new(fps as i32, 1))
            .build()
    }

    pub(in crate::phone_rtc) struct NetsimSender {
        pub(in crate::phone_rtc) pipeline: gst::Pipeline,
        /// RTP packets still to be dropped before they reach the network.
        drop_packets: Arc<AtomicU64>,
        health: Arc<Mutex<Vec<Health>>>,
        pub(in crate::phone_rtc) selected: Arc<Mutex<Vec<Selected>>>,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl NetsimSender {
        pub(in crate::phone_rtc) fn start(
            rx: mpsc::Receiver<Envelope>,
            out: mpsc::Sender<SessionInput>,
            stop: Arc<AtomicBool>,
            session_id: &str,
            loopback: bool,
            script: Script,
        ) -> Result<Self> {
            gst::init()?;
            let pipeline = gst::Pipeline::with_name("phone-rtc-test-sender");
            let src = gst::ElementFactory::make("videotestsrc").property("is-live", true).build()?;
            if let Some(grey) = script.grey {
                src.set_property_from_str("pattern", "solid-color");
                src.set_property("foreground-color", u32::from_be_bytes([255, grey, grey, grey]));
            }
            let vcaps = gst::ElementFactory::make("capsfilter")
                .property("caps", test_video(Size { width: 1280, height: 720 }, 60))
                // A picture of the size before is no error.
                .property_from_str("caps-change-mode", "delayed")
                .build()?;
            let enc = gst::ElementFactory::make("x264enc")
                .property_from_str("tune", "zerolatency")
                .property_from_str("speed-preset", "ultrafast")
                .property("bframes", 0u32)
                .property("key-int-max", 60u32)
                .property("bitrate", 6000u32)
                .build()?;
            let parse = gst::ElementFactory::make("h264parse").property("config-interval", -1i32).build()?;
            let pay = gst::ElementFactory::make("rtph264pay")
                .property("config-interval", -1i32)
                .property("mtu", 1200u32)
                .property("pt", 96u32)
                .property_from_str("aggregate-mode", "zero-latency")
                .build()?;
            let rtpcaps = gst::ElementFactory::make("capsfilter")
                .property(
                    "caps",
                    gst::Caps::builder("application/x-rtp")
                        .field("media", "video")
                        .field("encoding-name", "H264")
                        .field("payload", 96i32)
                        .field("clock-rate", 90000i32)
                        .field("packetization-mode", "1")
                        .build(),
                )
                .build()?;
            let rtc = webrtcbin("phone-rtc-test-send")?;
            if loopback {
                gather_on_loopback(&rtc);
            }
            // Without the connection the encoder is blocked. A camera then drops pictures; the test
            // source would make up for them later, all at once.
            let camera = gst::ElementFactory::make("queue")
                .property_from_str("leaky", "downstream")
                .property("max-size-buffers", 1u32)
                .build()?;
            pipeline.add_many([&src, &vcaps, &camera, &enc, &parse, &pay, &rtpcaps, &rtc])?;
            gst::Element::link_many([&src, &vcaps, &camera, &enc, &parse, &pay, &rtpcaps])?;
            let sink_pad = rtc.request_pad_simple("sink_%u").context("sender sink pad")?;
            rtpcaps.static_pad("src").unwrap().link(&sink_pad)?;
            let drop_packets = Arc::new(AtomicU64::new(0));
            {
                let left = drop_packets.clone();
                let types = gst::PadProbeType::BUFFER | gst::PadProbeType::BUFFER_LIST;
                rtpcaps.static_pad("src").unwrap().add_probe(types, move |_, info| {
                    let packets = match &info.data {
                        Some(gst::PadProbeData::BufferList(list)) => list.len() as u64,
                        _ => 1,
                    };
                    let budget = left.load(SeqCst);
                    if packets > budget {
                        return gst::PadProbeReturn::Ok;
                    }
                    left.store(budget - packets, SeqCst);
                    gst::PadProbeReturn::Drop
                });
            }
            let captured = Arc::new(Mutex::new(Vec::<(RtpKey, i64)>::new()));
            if script.camera {
                let captured = captured.clone();
                let last = Mutex::new(None);
                let types = gst::PadProbeType::BUFFER | gst::PadProbeType::BUFFER_LIST;
                rtpcaps.static_pad("src").unwrap().add_probe(types, move |_, info| {
                    let packet = |buf: &gst::BufferRef| {
                        let key = buf.map_readable().ok().and_then(|map| parse_rtp_key(&map));
                        if key.is_some() && std::mem::replace(&mut *last.lock().unwrap(), key) != key {
                            captured.lock().unwrap().extend(key.map(|key| (key, now_ns())));
                        }
                    };
                    match &info.data {
                        Some(gst::PadProbeData::Buffer(buf)) => packet(buf),
                        Some(gst::PadProbeData::BufferList(list)) => list.iter().for_each(packet),
                        _ => {}
                    }
                    gst::PadProbeReturn::Ok
                });
            }
            let health = Arc::new(Mutex::new(Vec::new()));
            let selected = Arc::new(Mutex::new(Vec::new()));
            let transceiver = rtc
                .emit_by_name::<Option<gst_webrtc::WebRTCRTPTransceiver>>("get-transceiver", &[&0i32])
                .context("sender transceiver")?;
            transceiver.set_property("direction", gst_webrtc::WebRTCRTPTransceiverDirection::Sendonly);
            transceiver.set_property("do-nack", true);

            let ice_queue = Arc::new(Mutex::new(Vec::<IceCandidate>::new()));
            {
                let ice_queue = ice_queue.clone();
                rtc.connect("on-ice-candidate", false, move |v| {
                    let line = v[2].get::<String>().unwrap_or_default();
                    if !line.is_empty() && is_loopback_candidate(&line) {
                        ice_queue.lock().unwrap().push(ice_candidate(v[1].get::<u32>().unwrap_or(0), line));
                    }
                    None
                });
            }
            let (neg_tx, neg_rx) = mpsc::channel::<()>();
            rtc.connect("on-negotiation-needed", false, move |_| {
                let _ = neg_tx.send(());
                None
            });
            if !script.camera {
                pipeline.set_state(gst::State::Playing)?;
            }
            let enc_src = enc.static_pad("src").unwrap();
            let sid = session_id.to_owned();
            let thread = {
                let (rtc, enc_src, stop, pipeline) =
                    (rtc.clone(), enc_src.clone(), stop.clone(), pipeline.clone());
                let (health, selected) = (health.clone(), selected.clone());
                std::thread::Builder::new().name("phone-rtc-netsim-sender".into()).spawn(move || {
                    let end = test_sender_loop(
                        &rtc, &enc_src, &vcaps, &neg_rx, &rx, &out, &stop, &pipeline, &sid, &ice_queue,
                        &health, &selected, &captured, &script,
                    );
                    if let Err(e) = end {
                        eprintln!("test sender: {e}");
                    }
                })?
            };
            Ok(Self { pipeline, drop_packets, health, selected, stop, thread: Some(thread) })
        }
    }

    /// The way from the test phone to the receiver, behind everything the phone could still resend.
    #[derive(Default)]
    struct Wire {
        /// Packets still to be lost.
        lose: AtomicU64,
        /// Holds the next packet, and so all after it, for this many milliseconds.
        hold_ms: AtomicU64,
    }

    impl NetsimSender {
        /// Call once media runs.
        fn wire(&self) -> Arc<Wire> {
            let rtc = self.pipeline.by_name("phone-rtc-test-send").unwrap().downcast::<gst::Bin>().unwrap();
            let part = |kind: &str| {
                rtc.iterate_recurse().find(|e| e.factory().is_some_and(|f| f.name() == kind)).unwrap()
            };
            // The phone turns this wait off too: it can hold back a packet that is sent again.
            part("clocksync").set_property("sync", false);
            let wire = Arc::new(Wire::default());
            let seen = wire.clone();
            let types = gst::PadProbeType::BUFFER | gst::PadProbeType::BUFFER_LIST;
            part("dtlssrtpenc").static_pad("rtp_sink_0").unwrap().add_probe(types, move |_, info| {
                let hold_ms = seen.hold_ms.swap(0, SeqCst);
                if hold_ms > 0 {
                    std::thread::sleep(Duration::from_millis(hold_ms));
                }
                // Only pictures: what is sent again has another payload type.
                // Newer Rust renames fetch_update to try_update, which Rust 1.82 does not have.
                #[allow(deprecated)]
                let lost = |buf: &gst::BufferRef| {
                    buf.map_readable().is_ok_and(|packet| packet[1] & 0x7f == 96)
                        && seen.lose.fetch_update(SeqCst, SeqCst, |n| n.checked_sub(1)).is_ok()
                };
                match &mut info.data {
                    Some(gst::PadProbeData::BufferList(list)) => {
                        list.make_mut()
                            .foreach_mut(|buf, _| ControlFlow::Continue((!lost(&buf)).then_some(buf)));
                    }
                    Some(gst::PadProbeData::Buffer(buf)) if lost(buf) => return gst::PadProbeReturn::Drop,
                    _ => {}
                }
                gst::PadProbeReturn::Ok
            });
            wire
        }
    }

    impl Drop for NetsimSender {
        fn drop(&mut self) {
            self.stop.store(true, SeqCst);
            let _ = self.pipeline.set_state(gst::State::Null);
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn test_sender_loop(
        rtc: &gst::Element,
        enc_src: &gst::Pad,
        video: &gst::Element,
        neg: &mpsc::Receiver<()>,
        rx: &mpsc::Receiver<Envelope>,
        out: &mpsc::Sender<SessionInput>,
        stop: &AtomicBool,
        pipeline: &gst::Pipeline,
        session_id: &str,
        ice_queue: &Mutex<Vec<IceCandidate>>,
        health: &Mutex<Vec<Health>>,
        selected: &Mutex<Vec<Selected>>,
        captured: &Mutex<Vec<(RtpKey, i64)>>,
        script: &Script,
    ) -> Result<()> {
        let bus = pipeline.bus().unwrap();
        let mut seq = 0u64;
        let mut next_seq = || {
            seq += 1;
            seq
        };
        let send = |generation: Generation, body: Body, next_seq: &mut dyn FnMut() -> u64| -> Result<()> {
            out.send(SessionInput::Message(
                Envelope { session: session_id.to_owned(), generation, seq: next_seq(), body },
                now_ns(),
            ))
            .map_err(|_| anyhow!("closed"))
        };
        out.send(SessionInput::Connected { session: session_id.to_owned() })?;
        send(Generation(0), Body::Caps(script.caps.clone()), &mut next_seq)?;
        let mut generation = Generation(0);
        let mut configured: Option<Instant> = None;
        let mut capture_seq = 0;
        let mut offer_sent = false;
        let mut answered = false;
        let mut early_remote = Vec::new();
        let mut pings_since_ice: Option<u32> = None;
        let mut neg_ready = false;

        while !stop.load(SeqCst) {
            while let Some(msg) = bus.pop() {
                if let gst::MessageView::Error(e) = msg.view() {
                    bail!("{}", redact_sensitive(&e.error().to_string()));
                }
            }
            if !neg_ready && neg.try_recv().is_ok() {
                neg_ready = true;
            }
            if configured.is_some_and(|at| at.elapsed() >= script.offer_delay) && neg_ready && !offer_sent {
                let offer = create_description(rtc, "create-offer", "offer")?;
                set_description(rtc, "set-local-description", &offer)?;
                let text = offer.sdp().as_text()?;
                send(generation, Body::Offer { sdp: Sdp((script.edit_offer)(text)) }, &mut next_seq)?;
                offer_sent = true;
            }
            if offer_sent && !script.hold_ice.as_ref().is_some_and(|hold| hold.load(SeqCst)) {
                let queued = std::mem::take(&mut *ice_queue.lock().unwrap());
                for c in queued {
                    send(generation, Body::Ice(c), &mut next_seq)?;
                    pings_since_ice = Some(0);
                }
            }
            for (key, at) in std::mem::take(&mut *captured.lock().unwrap()) {
                capture_seq += 1;
                let time = super::super::proto::FrameTime {
                    ssrc: key.ssrc,
                    rtp_timestamp: key.rtp_timestamp,
                    capture_seq,
                    sensor_ns: at,
                    exposure_ns: Some(1_000_000),
                    encoder_output_ns: at,
                    timebase: SensorTimebase::Unknown,
                };
                send(generation, Body::FrameTime(time), &mut next_seq)?;
            }
            // A connectivity check that overtakes the candidate message makes a peer-reflexive pair,
            // which only the tests with `hold_ice` want.
            if answered && (script.hold_ice.is_some() || pings_since_ice.is_some_and(|n| n >= 2)) {
                early_remote.drain(..).for_each(|c: IceCandidate| add_candidate(rtc, &c));
            }
            match rx.recv_timeout(POLL) {
                Ok(env) => match env.body {
                    Body::Select(mode) => {
                        selected.lock().unwrap().push((mode.size.height, mode.fps, answered));
                        if script.silent == Some((mode.size.height, mode.fps)) {
                            continue;
                        }
                        generation = env.generation;
                        let mut stream = default_configured();
                        if script.camera {
                            video.set_property("caps", test_video(mode.size, mode.fps));
                            stream.size = mode.size;
                            stream.fps = FpsRange { min: mode.fps, max: mode.fps };
                            stream.geometry_id = mode.size.height.into();
                            if configured.is_none() {
                                pipeline.set_state(gst::State::Playing)?;
                            }
                        }
                        send(generation, Body::Configured(stream), &mut next_seq)?;
                        configured.get_or_insert_with(Instant::now);
                    }
                    Body::Answer { sdp } if !answered => {
                        let desc = description(WebRTCSDPType::Answer, &sdp)?;
                        set_description(rtc, "set-remote-description", &desc)?;
                        answered = true;
                    }
                    Body::Ice(c) if is_loopback_candidate(&c.candidate.0) => early_remote.push(c),
                    Body::Ping { host_send_ns } => {
                        pings_since_ice = pings_since_ice.map(|n| n + 1);
                        let now = now_ns();
                        send(
                            generation,
                            Body::Pong { host_send_ns, phone_receive_ns: now, phone_reply_ns: now },
                            &mut next_seq,
                        )?;
                    }
                    Body::Health(h) => health.lock().unwrap().push(h),
                    Body::RequestIdr => {
                        let ev = gst_video::UpstreamForceKeyUnitEvent::builder().all_headers(true).build();
                        let _ = enc_src.send_event(ev);
                    }
                    Body::Stop { .. } | Body::Error { .. } => return Ok(()),
                    _ => {}
                },
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
        Ok(())
    }

    /// libnice skips 127.0.0.1 on Windows unless it is asked for it.
    pub(in crate::phone_rtc) fn gather_on_loopback(rtc: &gst::Element) {
        // Starts Winsock, which libnice needs to parse the address.
        let _ = std::net::UdpSocket::bind("127.0.0.1:0");
        let ice = rtc.property::<gst::glib::Object>("ice-agent");
        assert!(ice.emit_by_name::<bool>("add-local-ip-address", &[&"127.0.0.1"]));
    }

    fn open_test_pair(session_id: &str, latency_ms: u32, loopback: bool) -> Result<(Receiver, NetsimSender)> {
        open_scripted_pair(session_id, latency_ms, loopback, Script::default())
    }

    fn open_scripted_pair(
        session_id: &str,
        latency_ms: u32,
        loopback: bool,
        script: Script,
    ) -> Result<(Receiver, NetsimSender)> {
        let opts = Options { jitter_latency_ms: latency_ms, policy: loopback_policy() };
        let stop = Arc::new(AtomicBool::new(false));
        let (to_recv_tx, to_recv_rx) = mpsc::channel();
        let (to_send_tx, to_send_rx) = mpsc::channel();
        let rx = Receiver::open_session_with_stop(&opts, to_recv_rx, to_send_tx, stop.clone())?;
        if loopback {
            gather_on_loopback(&rx.pipeline.by_name("phone-rtc-recv").context("receiver webrtcbin")?);
        }
        let tx = NetsimSender::start(to_send_rx, to_recv_tx, stop, session_id, loopback, script)?;
        Ok((rx, tx))
    }

    /// Whole sessions of a paired phone: its modes are probed, chosen and remembered.
    #[cfg(feature = "phone-rtc-ws")]
    mod paired {
        use super::super::super::caps::{
            choose, offered, ProbeResult, SelectPolicy, SettingsKey, SizePreference,
        };
        use super::super::super::host::{load_modes, open_modes, HostOptions};
        use super::super::super::probe::Limits;
        use super::*;

        /// A phone whose candidates are 1280x720@60, 1280x720@30, which it cannot configure, and
        /// 640x360@60.
        fn three_mode_phone() -> Script {
            let mut caps = default_caps();
            let small = Size { width: 640, height: 360 };
            caps.lenses[0].ae_fps_ranges.push(FpsRange { min: 30, max: 30 });
            caps.lenses[0].modes.push(ModeCaps { size: small, min_frame_duration_ns: None });
            caps.encoders[0].sizes.push(EncoderSizeCaps { size: small, max_fps: Some(60.0) });
            Script { caps, camera: true, silent: Some((720, 30)), ..Script::default() }
        }

        /// One session of the paired phone "phone-key" with short probes. The choice does not depend on
        /// the load of the PC: any rate is good enough, and without a trustworthy clock 720p wins.
        struct ProbedSession {
            rx: Receiver,
            tx: NetsimSender,
            counts: Arc<InferenceCounts>,
        }

        impl ProbedSession {
            fn open(session_id: &str, store: &std::path::Path, script: Script) -> Self {
                const LONG: i64 = 60_000_000_000;
                let counts = Arc::new(InferenceCounts::default());
                let opts = HostOptions {
                    receiver: Options { jitter_latency_ms: 10, policy: loopback_policy() },
                    port: 0,
                    store_path: Some(store.to_owned()),
                    reset_identity: false,
                    qr_out_path: None,
                    web_ui: false,
                    web_url_out: None,
                    web_imu_tx: None,
                    mode: None,
                    select: any_mode_will_do(),
                    counts: counts.clone(),
                    announce: false,
                };
                let known = Arc::new(Mutex::new(load_modes(&opts)));
                let mut modes = open_modes(&opts, "phone-key", &known);
                modes.probe.limits = Limits {
                    // Longer than FRAME_TIMEOUT.
                    configured_ns: 3_000_000_000,
                    first_picture_ns: LONG,
                    very_first_picture_ns: LONG,
                    decoder_start_ns: LONG,
                    silence_ns: LONG,
                    gap_ns: LONG,
                    connection_ns: LONG,
                };
                let stop = Arc::new(AtomicBool::new(false));
                let (to_recv_tx, to_recv_rx) = mpsc::channel();
                let (to_send_tx, to_send_rx) = mpsc::channel();
                let rx = Receiver::open_with_modes(
                    &opts.receiver,
                    to_recv_rx,
                    to_send_tx,
                    stop.clone(),
                    Some(modes),
                )
                .unwrap();
                gather_on_loopback(&rx.pipeline.by_name("phone-rtc-recv").unwrap());
                let tx = NetsimSender::start(to_send_rx, to_recv_tx, stop, session_id, true, script).unwrap();
                Self { rx, tx, counts }
            }

            /// Reads pictures like the tracking loop until five of the chosen mode have arrived. Returns
            /// the height of every picture and whether it belonged to a probe.
            fn run(&mut self) -> Vec<(u32, bool)> {
                let mut frame = Frame::empty();
                let mut seen = Vec::new();
                let mut chosen = 0;
                while chosen < 5 {
                    patient_frame(&mut self.rx, &mut frame);
                    self.counts.inferred.fetch_add(1, SeqCst);
                    self.counts.tracked.fetch_add(1, SeqCst);
                    seen.push((frame.height, frame.probing));
                    if !self.rx.shared.mode_pending.load(SeqCst) {
                        chosen += 1;
                    }
                }
                seen
            }

            fn selected(&self) -> Vec<Selected> {
                self.tx.selected.lock().unwrap().clone()
            }
        }

        fn any_mode_will_do() -> SelectPolicy {
            SelectPolicy {
                warmup_s: 0.3,
                sample_s: 1.0,
                min_delivered_fraction: 0.01,
                ..SelectPolicy::default()
            }
        }

        fn mode_test_dir(name: &str) -> std::path::PathBuf {
            let dir = std::env::temp_dir().join(format!("taff-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        #[test]
        fn a_new_phone_is_probed_once_and_its_mode_is_used_again() {
            let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let dir = mode_test_dir("probed-once");
            let store = dir.join("phones.json");
            let mut first = ProbedSession::open("probe-1", &store, three_mode_phone());
            let seen = first.run();
            // The mode the phone did not configure is skipped, and the winner is selected again.
            assert_eq!(
                first.selected(),
                [(720, 60, false), (720, 30, true), (360, 60, true), (720, 60, true)]
            );
            let probed = seen.iter().take_while(|(_, probing)| *probing).count();
            let (probed, chosen) = seen.split_at(probed);
            assert!(probed.iter().any(|(height, _)| *height == 720), "a preview from the first candidate on");
            assert!(probed.iter().any(|(height, _)| *height == 360));
            assert!(chosen.iter().all(|picture| *picture == (720, false)), "{chosen:?}");
            let split = first.rx.shared.timing.lock().unwrap().latency_summary();
            let measured = split.arrival_to_decoded.map_or(0, |part| part.samples);
            assert!((1..probed.len() as u64).contains(&measured), "{measured} samples, probes not left out");
            drop(first);

            let saved = std::fs::read_to_string(dir.join("phones.modes.json")).unwrap();
            let saved = SettingsCache::from_json(&saved).unwrap();
            assert_eq!(saved.len(), 1);
            let revision = default_caps().capability_revision;
            let (_, choice) = saved.newest("phone-key", "0", &revision, pick_decoder().0).next().unwrap();
            assert_eq!((choice.candidate.request.size.height, choice.requested_fps()), (720, 60));

            let mut second = ProbedSession::open("probe-2", &store, three_mode_phone());
            let seen = second.run();
            assert_eq!(second.selected(), [(720, 60, false)]);
            assert!(seen.iter().all(|picture| *picture == (720, false)), "{seen:?}");
            drop(second);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn missing_pictures_count_against_a_mode_only_if_the_phone_is_heard() {
            const LAST_PICTURE: i64 = 2_500_000_000;
            gst::init().unwrap();
            let rtc = webrtcbin("phone-rtc-gap-test").unwrap();
            for (last_message, selected) in [(LAST_PICTURE, 0), (0, 1)] {
                let (out_tx, out_rx) = mpsc::channel();
                let shared = Shared::new(loopback_policy(), out_tx, Arc::new(AtomicBool::new(false)));
                let caps = three_mode_phone().caps;
                connect_to_waiting_for_idr(&shared, "gap-1", caps.clone(), default_configured()).unwrap();
                let probe = ModeProbe::new(
                    SelectPolicy::default(),
                    "phone-key".into(),
                    None,
                    SettingsCache::default(),
                );
                let mut modes = Modes::new(probe, Box::new(|_| {}), Arc::new(InferenceCounts::default()));
                let now = now_ns();
                modes.probe.start(&caps, "", now);
                modes.tick(&rtc, &shared);
                shared.tally.lock().unwrap().accepted(now - LAST_PICTURE);
                modes.tick(&rtc, &shared);
                let _ = out_rx.try_iter().count();

                let body = Body::Pong { host_send_ns: 0, phone_receive_ns: 0, phone_reply_ns: 0 };
                let pong = Envelope { session: "gap-1".into(), generation: Generation(1), seq: 4, body };
                step_session_at(&shared, Event::Message(pong), now - last_message).unwrap();
                modes.tick(&rtc, &shared);
                let selects = out_rx.try_iter().filter(|env| matches!(env.body, Body::Select(_))).count();
                assert_eq!(selects, selected);
            }
        }

        #[test]
        fn no_mode_is_selected_while_the_phone_still_prepares_its_offer() {
            let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            gst::init().unwrap();
            let dir = mode_test_dir("late-offer");
            let script = Script { offer_delay: Duration::from_secs(2), ..three_mode_phone() };
            let caps = &script.caps;
            let policy = any_mode_will_do();
            let small = Size { width: 640, height: 360 };
            let result = ProbeResult {
                candidate: offered(caps, &caps.lenses[0], small, 60, false, &policy).unwrap(),
                sample_s: 1.0,
                paused_s: 0.0,
                unique_sensor_timestamps: 60,
                encoded_pictures: 60,
                decoded_frames: 60,
                inference_results: 60,
                p95_age_ms: None,
                tracking_quality_held: true,
                failure: None,
            };
            let mut cache = SettingsCache::default();
            cache.store(
                SettingsKey {
                    identity: "phone-key".into(),
                    lens_id: "0".into(),
                    crop: default_configured().crop,
                    // The phone was held differently then.
                    rotation: Rotation::R180,
                    capability_revision: caps.capability_revision.clone(),
                    decoder: pick_decoder().0.into(),
                },
                choose(&policy, SizePreference::Auto, &[result]).unwrap(),
            );
            std::fs::write(dir.join("phones.modes.json"), cache.to_json().unwrap()).unwrap();

            let mut session = ProbedSession::open("late-offer", &dir.join("phones.json"), script);
            let seen = session.run();
            // The cached mode is refused at its `configured`, two seconds before the phone's offer.
            assert_eq!(
                session.selected(),
                [(360, 60, false), (720, 60, true), (720, 30, true), (360, 60, true), (720, 60, true)]
            );
            assert_eq!(seen.last(), Some(&(720, false)));
            drop(session);
            let saved = std::fs::read_to_string(dir.join("phones.modes.json")).unwrap();
            assert_eq!(SettingsCache::from_json(&saved).unwrap().len(), 2, "one for each rotation");
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn disconnected_signalling_channel_fails_and_stops_receiver() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let opts = Options { jitter_latency_ms: 10, policy: loopback_policy() };
        let (tx, rx_ch) = mpsc::channel();
        let (out_tx, _out_rx) = mpsc::channel();
        let mut recv =
            Receiver::open_session_with_stop(&opts, rx_ch, out_tx, Arc::new(AtomicBool::new(false))).unwrap();
        drop(tx);
        let mut frame = Frame::empty();
        let err = recv.next_frame(&mut frame).unwrap_err().to_string();
        assert!(err.contains("disconnected"), "unexpected error: {err}");
    }

    /// Zero-socket local media harness reusing `build_receive_chain` + `netsim` + `rtpjitterbuffer`.
    struct InProcessHarness {
        rx: Receiver,
        netsim: gst::Element,
        enc_src: gst::Pad,
        drop_params: Arc<AtomicBool>,
        sent_by_rtp_ts: Arc<Mutex<std::collections::HashMap<u32, i64>>>,
        idr_serviced: Arc<AtomicU64>,
        stop: Arc<AtomicBool>,
        responder: Option<JoinHandle<()>>,
    }

    impl InProcessHarness {
        fn open(
            session_id: &str,
            latency_ms: u32,
            min_delay_ms: i32,
            max_delay_ms: i32,
            delay_prob: f32,
        ) -> Result<Self> {
            gst::init()?;
            let (decoder, _) = pick_decoder();
            let pipeline = gst::Pipeline::with_name("phone-rtc-inproc-netsim");
            let src = gst::ElementFactory::make("videotestsrc").property("is-live", true).build()?;
            let vcaps = gst::ElementFactory::make("capsfilter")
                .property(
                    "caps",
                    gst::Caps::builder("video/x-raw")
                        .field("width", 1280i32)
                        .field("height", 720i32)
                        .field("framerate", gst::Fraction::new(60, 1))
                        .build(),
                )
                .build()?;
            let enc = gst::ElementFactory::make("x264enc")
                .property_from_str("tune", "zerolatency")
                .property_from_str("speed-preset", "ultrafast")
                .property("bframes", 0u32)
                .property("key-int-max", 60u32)
                .property("bitrate", 6000u32)
                .build()?;
            let parse = gst::ElementFactory::make("h264parse").property("config-interval", -1i32).build()?;
            let pay = gst::ElementFactory::make("rtph264pay")
                .property("config-interval", -1i32)
                .property("mtu", 1200u32)
                .property("pt", 96u32)
                .property_from_str("aggregate-mode", "zero-latency")
                .build()?;
            let rtpcaps = gst::ElementFactory::make("capsfilter")
                .property(
                    "caps",
                    gst::Caps::builder("application/x-rtp")
                        .field("media", "video")
                        .field("encoding-name", "H264")
                        .field("payload", 96i32)
                        .field("clock-rate", 90000i32)
                        .field("packetization-mode", "1")
                        .build(),
                )
                .build()?;
            let netsim = gst::ElementFactory::make("netsim")
                .property("allow-reordering", true)
                .property("delay-probability", delay_prob)
                .property("min-delay", min_delay_ms)
                .property("max-delay", max_delay_ms)
                .property("drop-probability", 0.0f32)
                .build()
                .context("netsim element missing")?;
            let jb = gst::ElementFactory::make("rtpjitterbuffer")
                .property("latency", latency_ms)
                .property("do-lost", true)
                .build()
                .context("rtpjitterbuffer element missing")?;

            let (out_tx, out_rx) = mpsc::channel();
            let stop = Arc::new(AtomicBool::new(false));
            let policy = loopback_policy();
            let shared = Arc::new(Shared::new(policy, out_tx, stop));
            let (depay_sink, sink) = build_receive_chain(&pipeline, decoder, &shared)?;
            pipeline.add_many([&src, &vcaps, &enc, &parse, &pay, &rtpcaps, &netsim, &jb])?;
            gst::Element::link_many([&src, &vcaps, &enc, &parse, &pay, &rtpcaps, &netsim, &jb])?;
            jb.static_pad("src").unwrap().link(&depay_sink)?;

            let drop_params = Arc::new(AtomicBool::new(false));
            {
                let drop_params = drop_params.clone();
                parse.static_pad("src").unwrap().add_probe(gst::PadProbeType::BUFFER, move |_, info| {
                    if !drop_params.load(SeqCst) {
                        return gst::PadProbeReturn::Ok;
                    }
                    let Some(gst::PadProbeData::Buffer(ref mut buf)) = info.data else {
                        return gst::PadProbeReturn::Ok;
                    };
                    let stripped = buf.map_readable().ok().and_then(|m| strip_sps_pps(&m));
                    if let Some(bytes) = stripped {
                        if bytes.is_empty() {
                            return gst::PadProbeReturn::Drop;
                        }
                        let mut nb = gst::Buffer::from_mut_slice(bytes);
                        {
                            let nb_ref = nb.get_mut().unwrap();
                            let _ = buf.copy_into(nb_ref, gst::BufferCopyFlags::META, 0..0);
                            nb_ref.set_pts(buf.pts());
                            nb_ref.set_dts(buf.dts());
                            nb_ref.set_duration(buf.duration());
                            nb_ref.set_flags(buf.flags());
                        }
                        *buf = nb;
                    }
                    gst::PadProbeReturn::Ok
                });
            }

            let sent_by_rtp_ts = Arc::new(Mutex::new(std::collections::HashMap::<u32, i64>::new()));
            {
                let sent_by_rtp_ts = sent_by_rtp_ts.clone();
                pay.static_pad("src").unwrap().add_probe(
                    gst::PadProbeType::BUFFER | gst::PadProbeType::BUFFER_LIST,
                    move |_, info| {
                        let now = now_ns();
                        let record = |buf: &gst::BufferRef| {
                            if let Ok(map) = buf.map_readable() {
                                if let Some((_, rtp_ts, _)) = parse_rtp_header(&map) {
                                    let mut map = sent_by_rtp_ts.lock().unwrap();
                                    if map.len() > 512 {
                                        map.clear();
                                    }
                                    map.entry(rtp_ts).or_insert(now);
                                }
                            }
                        };
                        match &info.data {
                            Some(gst::PadProbeData::Buffer(ref buf)) => record(buf),
                            Some(gst::PadProbeData::BufferList(ref list)) => {
                                list.iter().for_each(record);
                            }
                            _ => {}
                        }
                        gst::PadProbeReturn::Ok
                    },
                );
            }

            // Drive Session cleanly to WaitingForIdr with a verified loopback Host/UDP pair.
            connect_to_waiting_for_idr(&shared, session_id, default_caps(), default_configured())?;
            shared.offer_applied.store(true, SeqCst);
            shared.ice_connected.store(true, SeqCst);
            shared.pair_ok.store(true, SeqCst);

            let enc_src = enc.static_pad("src").unwrap();
            let stop = shared.stop.clone();
            let idr_serviced = Arc::new(AtomicU64::new(0));
            let responder = {
                let (enc_src, stop, idr_serviced) = (enc_src.clone(), stop.clone(), idr_serviced.clone());
                std::thread::Builder::new().name("phone-rtc-test-idr".into()).spawn(move || {
                    while !stop.load(SeqCst) {
                        match out_rx.recv_timeout(Duration::from_millis(20)) {
                            Ok(env) if matches!(env.body, Body::RequestIdr) => {
                                idr_serviced.fetch_add(1, SeqCst);
                                let ev =
                                    gst_video::UpstreamForceKeyUnitEvent::builder().all_headers(true).build();
                                let _ = enc_src.send_event(ev);
                            }
                            Ok(_) | Err(RecvTimeoutError::Timeout) => {}
                            Err(RecvTimeoutError::Disconnected) => break,
                        }
                    }
                })?
            };
            pipeline.set_state(gst::State::Playing)?;
            let rx = Receiver {
                pipeline,
                appsink: sink,
                shared,
                signalling: None,
                forwarder: None,
                adapter: None,
                selftest: None,
                seq: 0,
                last_reset_epoch: 0,
                logged_caps: false,
            };
            Ok(Self {
                rx,
                netsim,
                enc_src,
                drop_params,
                sent_by_rtp_ts,
                idr_serviced,
                stop,
                responder: Some(responder),
            })
        }

        fn force_idr(&self) {
            let ev = gst_video::UpstreamForceKeyUnitEvent::builder().all_headers(true).build();
            let _ = self.enc_src.send_event(ev);
        }
    }

    impl Drop for InProcessHarness {
        fn drop(&mut self) {
            self.stop.store(true, SeqCst);
            if let Some(t) = self.responder.take() {
                let _ = t.join();
            }
        }
    }

    /// 1280x720 access units of `frames` pictures, 30 per second, as `encoder` makes them.
    fn encoded_units(encoder: &str, frames: u32) -> Vec<gst::Buffer> {
        let pipeline = gst::parse::launch(&format!(
            "videotestsrc num-buffers={frames} ! video/x-raw,format=I420,width=1280,height=720,framerate=30/1 ! \
             {encoder} ! h264parse config-interval=-1 ! \
             video/x-h264,stream-format=byte-stream,alignment=au ! appsink name=out sync=false"
        ))
        .unwrap()
        .downcast::<gst::Pipeline>()
        .unwrap();
        let out = pipeline.by_name("out").unwrap().downcast::<gst_app::AppSink>().unwrap();
        pipeline.set_state(gst::State::Playing).unwrap();
        let mut units = Vec::new();
        while let Ok(sample) = out.pull_sample() {
            units.push(sample.buffer_owned().unwrap());
        }
        pipeline.set_state(gst::State::Null).unwrap();
        assert_eq!(units.len(), frames as usize);
        assert!(units.windows(2).all(|w| w[0].pts() < w[1].pts()), "{encoder}: this stream has B-frames");
        units
    }

    /// The real receive chain behind an `appsrc` that takes whole access units.
    struct UnitFeed {
        rx: Receiver,
        src: gst_app::AppSrc,
        /// Replaces the RTP timestamp of the packets if it is not 0.
        rtp_timestamp: Arc<AtomicU32>,
    }

    impl UnitFeed {
        fn open(decoder: &str) -> Self {
            let (out, _) = mpsc::channel();
            let shared = Arc::new(Shared::new(loopback_policy(), out, Arc::new(AtomicBool::new(false))));
            let pipeline = gst::Pipeline::new();
            let caps = gst::Caps::builder("video/x-h264")
                .field("stream-format", "byte-stream")
                .field("alignment", "au")
                .build();
            let src = gst_app::AppSrc::builder().caps(&caps).is_live(true).format(gst::Format::Time).build();
            let pay = gst::ElementFactory::make("rtph264pay")
                .property("mtu", 1200u32)
                .property_from_str("aggregate-mode", "zero-latency")
                .build()
                .unwrap();
            pipeline.add_many([src.upcast_ref(), &pay]).unwrap();
            src.link(&pay).unwrap();
            let (depay_sink, sink) = build_receive_chain(&pipeline, decoder, &shared).unwrap();
            let pay_src = pay.static_pad("src").unwrap();
            pay_src.link(&depay_sink).unwrap();
            let rtp_timestamp = Arc::new(AtomicU32::new(0));
            let wanted = rtp_timestamp.clone();
            let stamp = move |buf: &mut gst::BufferRef| {
                let timestamp = wanted.load(SeqCst);
                if timestamp != 0 {
                    buf.map_writable().unwrap()[4..8].copy_from_slice(&timestamp.to_be_bytes());
                }
            };
            let types = gst::PadProbeType::BUFFER | gst::PadProbeType::BUFFER_LIST;
            pay_src.add_probe(types, move |_, info| {
                match &mut info.data {
                    Some(gst::PadProbeData::Buffer(buf)) => stamp(buf.make_mut()),
                    Some(gst::PadProbeData::BufferList(list)) => {
                        list.make_mut().foreach_mut(|mut buf, _| {
                            stamp(buf.make_mut());
                            ControlFlow::Continue(Some(buf))
                        });
                    }
                    _ => {}
                }
                gst::PadProbeReturn::Ok
            });
            pipeline.set_state(gst::State::Playing).unwrap();
            let rx = Receiver {
                pipeline,
                appsink: sink,
                shared,
                signalling: None,
                forwarder: None,
                adapter: None,
                selftest: None,
                seq: 0,
                last_reset_epoch: 0,
                logged_caps: false,
            };
            Self { rx, src, rtp_timestamp }
        }

        fn push(&self, unit: &gst::Buffer) {
            self.src.push_buffer(unit.copy()).unwrap();
        }

        /// The next decoded picture's PTS. Only a picture that never comes waits this long.
        fn pull(&self) -> Option<gst::ClockTime> {
            self.rx.appsink.try_pull_sample(gst::ClockTime::from_seconds(60))?.buffer()?.pts()
        }
    }

    const X264: &str = "x264enc tune=zerolatency speed-preset=ultrafast bframes=0 key-int-max=15 ! \
        video/x-h264,profile=high";
    /// Picture order count type 0, which x264 uses as soon as B-frames are allowed, but none made.
    const X264_POC0: &str = "x264enc tune=zerolatency speed-preset=ultrafast bframes=1 b-adapt=true \
        key-int-max=15 option-string=\"b-bias=-90:sync-lookahead=0\" ! video/x-h264,profile=high";

    #[test]
    fn every_picture_leaves_the_decoder_before_the_next_one_is_sent() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gst::init().unwrap();
        let mut held = Vec::new();
        for decoder in ["nvh264dec", "avdec_h264"] {
            if decoder == "nvh264dec" && pick_decoder().0 != decoder {
                eprintln!("skipped nvh264dec: it cannot open here");
                continue;
            }
            for encoder in [X264, X264_POC0] {
                let feed = UnitFeed::open(decoder);
                for (i, unit) in encoded_units(encoder, 30).iter().enumerate() {
                    feed.push(unit);
                    match feed.pull() {
                        Some(pts) => assert_eq!(Some(pts), unit.pts()),
                        None => {
                            held.push(format!("{decoder} holds picture {i} of {encoder}"));
                            break;
                        }
                    }
                }
            }
        }
        assert!(held.is_empty(), "{held:#?}");
    }

    pub(in crate::phone_rtc) fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !done() {
            assert!(Instant::now() < deadline, "timed out: {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The next frame, however long it takes: on a busy PC the decoder alone can need more than
    /// `FIRST_FRAME_TIMEOUT` to start.
    fn patient_frame(rx: &mut Receiver, frame: &mut Frame) {
        wait_until("a frame", || match rx.next_frame(frame) {
            Ok(()) => true,
            Err(e) => {
                assert!(e.to_string().contains("no frame within"), "{e}");
                eprintln!("{e}");
                false
            }
        });
    }

    #[test]
    fn an_idr_that_the_appsink_overwrote_still_starts_the_stream() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gst::init().unwrap();
        let mut feed = UnitFeed::open(pick_decoder().0);
        let shared = feed.rx.shared.clone();
        connect_to_waiting_for_idr(&shared, "evict-1", default_caps(), default_configured()).unwrap();
        shared.pair_ok.store(true, SeqCst);
        feed.rx.sync_reset_epoch();
        let decoded = Arc::new(AtomicU64::new(0));
        let count = decoded.clone();
        feed.rx.appsink.static_pad("sink").unwrap().add_probe(gst::PadProbeType::BUFFER, move |_, _| {
            count.fetch_add(1, SeqCst);
            gst::PadProbeReturn::Ok
        });

        // The reader is late, as after a slow decoder start: only the last picture is left.
        let units = encoded_units(X264, 6);
        for unit in &units[..3] {
            feed.push(unit);
        }
        wait_until("three decoded pictures", || decoded.load(SeqCst) == 3);
        let mut frame = Frame::empty();
        patient_frame(&mut feed.rx, &mut frame);
        assert!(shared.last_buffer_pts_ns.load(SeqCst) > units[0].pts().unwrap().nseconds());
        assert_eq!(shared.session.lock().unwrap().state(), State::Streaming);
    }

    #[test]
    fn after_a_loss_only_a_later_idr_restarts_the_stream() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gst::init().unwrap();
        let mut feed = UnitFeed::open(pick_decoder().0);
        let shared = feed.rx.shared.clone();
        connect_to_waiting_for_idr(&shared, "loss-1", default_caps(), default_configured()).unwrap();
        shared.pair_ok.store(true, SeqCst);
        // X264 makes an IDR every 15 pictures.
        let units = encoded_units(X264, 17);
        let mut frame = Frame::empty();
        feed.push(&units[0]);
        patient_frame(&mut feed.rx, &mut frame);
        shared.reference_lost.store(false, SeqCst);

        // Downstream, this event only announces an IDR.
        let announced = gst_video::DownstreamForceKeyUnitEvent::builder().all_headers(true).build();
        assert!(feed.src.static_pad("src").unwrap().push_event(announced));
        feed.push(&units[1]);
        patient_frame(&mut feed.rx, &mut frame);
        assert!(!shared.reference_lost.load(SeqCst));

        let lost = gst::Structure::builder("GstRTPPacketLost").field("seqnum", 1u32).build();
        depay_sink_pad(&feed.rx.pipeline).send_event(gst::event::CustomDownstream::new(lost));
        assert!(shared.reference_lost.load(SeqCst));
        let requests = shared.idr_requests.load(SeqCst);
        feed.push(&units[2]);
        let err = feed.rx.next_frame(&mut frame).unwrap_err().to_string();
        assert!(err.contains("no frame within"), "{err}");
        assert_eq!(shared.session.lock().unwrap().state(), State::WaitingForIdr);
        assert_eq!(shared.idr_requests.load(SeqCst), requests + 1);

        feed.push(&units[15]);
        feed.push(&units[16]);
        patient_frame(&mut feed.rx, &mut frame);
        assert!(shared.last_buffer_pts_ns.load(SeqCst) >= units[15].pts().unwrap().nseconds());
    }

    #[test]
    fn a_picture_of_the_old_mode_in_the_decoder_is_not_taken_for_the_new_mode() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gst::init().unwrap();
        let mut feed = UnitFeed::open(pick_decoder().0);
        let shared = feed.rx.shared.clone();
        connect_to_waiting_for_idr(&shared, "switch-1", default_caps(), default_configured()).unwrap();
        shared.pair_ok.store(true, SeqCst);
        // X264 makes an IDR every 15 pictures.
        let units = encoded_units(X264, 32);
        let pts = |i: usize| units[i].pts().unwrap().nseconds();
        let mut frame = Frame::empty();
        feed.push(&units[0]);
        patient_frame(&mut feed.rx, &mut frame);

        // The last pictures of the old mode, an IDR and one more, are held up behind the depayloader.
        let is_parser = |e: &gst::Element| e.factory().is_some_and(|f| f.name() == "h264parse");
        let parser = feed.rx.pipeline.iterate_elements().into_iter().flatten().find(is_parser).unwrap();
        let types = gst::PadProbeType::BLOCK | gst::PadProbeType::BUFFER;
        let parser_sink = parser.static_pad("sink").unwrap();
        let gate = parser_sink.add_probe(types, |_, _| gst::PadProbeReturn::Ok).unwrap();
        feed.push(&units[15]);
        feed.push(&units[16]);
        wait_until("the old IDR at the depayloader", || {
            shared.last_picture.lock().unwrap().is_some_and(|(_, at)| at == pts(15))
        });

        step_session(&shared, Event::Select(choose_mode(&default_caps()))).unwrap();
        reset_frame_state(&shared);
        let body = Body::Configured(default_configured());
        let env = Envelope { session: "switch-1".into(), generation: Generation(2), seq: 9, body };
        step_session(&shared, Event::Message(env)).unwrap();
        assert_eq!(shared.session.lock().unwrap().state(), State::WaitingForIdr);

        parser_sink.remove_probe(gate);
        // The new mode starts with an IDR of its own.
        feed.push(&units[30]);
        feed.push(&units[31]);
        patient_frame(&mut feed.rx, &mut frame);
        let shown = shared.last_buffer_pts_ns.load(SeqCst);
        assert!(
            shown >= pts(30),
            "picture {} of the old mode",
            units.iter().filter(|u| u.pts().unwrap().nseconds() < shown).count()
        );
    }

    #[test]
    fn the_decoder_is_starting_only_while_it_holds_an_idr_of_the_current_mode() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gst::init().unwrap();
        let feed = UnitFeed::open(pick_decoder().0);
        let shared = feed.rx.shared.clone();
        connect_to_waiting_for_idr(&shared, "start-1", default_caps(), default_configured()).unwrap();
        // X264 makes an IDR every 15 pictures.
        let units = encoded_units(X264, 46);
        let pts = |i: usize| units[i].pts().unwrap().nseconds();
        let is_decoder = |e: &gst::Element| e.factory().is_some_and(|f| f.name() == pick_decoder().0);
        let decoder = feed.rx.pipeline.iterate_elements().into_iter().flatten().find(is_decoder).unwrap();
        let decoder = decoder.static_pad("sink").unwrap();
        // Pushes an IDR and keeps the decoder busy with it.
        let hold = |i: usize| {
            let types = gst::PadProbeType::BLOCK | gst::PadProbeType::BUFFER;
            let gate = decoder.add_probe(types, |_, _| gst::PadProbeReturn::Ok).unwrap();
            feed.push(&units[i]);
            wait_until("an IDR at the decoder", || shared.idr_pts.lock().unwrap().back() == Some(&pts(i)));
            gate
        };
        let starting = || shared.decoder_starting(&shared.session.lock().unwrap());
        // What `starting` says while the decoder is busy with an IDR.
        let start = |i: usize| {
            let gate = hold(i);
            let answer = starting();
            decoder.remove_probe(gate);
            assert_eq!(feed.pull(), units[i].pts());
            assert!(!starting(), "its picture is out");
            answer
        };
        let switch = |generation: u64, stream: ConfiguredStream| {
            step_session(&shared, Event::Select(choose_mode(&default_caps()))).unwrap();
            reset_frame_state(&shared);
            let (session, seq) = ("start-1".into(), 9 + generation);
            let body = Body::Configured(stream);
            let env = Envelope { session, generation: Generation(generation), seq, body };
            step_session(&shared, Event::Message(env)).unwrap();
        };

        assert!(!starting());
        assert!(start(0));

        // An IDR of this mode is in the decoder when the phone configures the next one. Another picture
        // of it comes after that, as from the jitter buffer.
        let gate = hold(15);
        switch(2, default_configured());
        assert!(!starting(), "an IDR of the mode before");
        feed.push(&units[16]);
        decoder.remove_probe(gate);
        wait_until("the last picture of the mode before", || feed.pull() == units[16].pts());
        assert!(!starting());
        assert!(start(30));

        // What the decoder gets is not the stream that the phone configured.
        switch(3, ConfiguredStream { size: Size { width: 640, height: 360 }, ..default_configured() });
        assert!(!start(45));
    }

    #[test]
    fn a_late_picture_of_another_size_is_not_taken_for_the_new_mode() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gst::init().unwrap();
        let mut feed = UnitFeed::open(pick_decoder().0);
        let shared = feed.rx.shared.clone();
        let small = ConfiguredStream { size: Size { width: 640, height: 360 }, ..default_configured() };
        connect_to_waiting_for_idr(&shared, "late-1", default_caps(), small).unwrap();
        shared.pair_ok.store(true, SeqCst);
        shared.mode_pending.store(true, SeqCst);
        // An IDR of the old mode and one more picture arrive after the new `configured`.
        for unit in &encoded_units(X264, 2) {
            feed.push(unit);
        }
        let new = encoded_units(&format!("videoscale ! video/x-raw,width=640,height=360 ! {X264}"), 16);
        feed.push(&new[15]);
        let mut frame = Frame::empty();
        patient_frame(&mut feed.rx, &mut frame);
        assert_eq!((frame.width, frame.height), (640, 360));
    }

    #[test]
    fn a_mode_switch_may_take_longer_than_the_frame_timeout() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gst::init().unwrap();
        let mut feed = UnitFeed::open(pick_decoder().0);
        let shared = feed.rx.shared.clone();
        connect_to_waiting_for_idr(&shared, "patience-1", default_caps(), default_configured()).unwrap();
        shared.pair_ok.store(true, SeqCst);
        let units = encoded_units(X264, 2);
        let mut frame = Frame::empty();
        feed.push(&units[0]);
        patient_frame(&mut feed.rx, &mut frame);

        shared.mode_pending.store(true, SeqCst);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(FRAME_TIMEOUT + Duration::from_millis(500));
                feed.src.push_buffer(units[1].copy()).unwrap();
            });
            feed.rx.next_frame(&mut frame).unwrap();
        });
        shared.mode_pending.store(false, SeqCst);
        assert!(feed.rx.next_frame(&mut frame).unwrap_err().to_string().contains("no frame within"));
    }

    /// The jitter buffer gives a late picture and the next one the same PTS.
    #[test]
    fn pictures_that_arrive_with_one_pts_stay_apart() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        gst::init().unwrap();
        let mut feed = UnitFeed::open(pick_decoder().0);
        let shared = feed.rx.shared.clone();
        connect_to_waiting_for_idr(&shared, "one-pts-1", default_caps(), default_configured()).unwrap();
        shared.pair_ok.store(true, SeqCst);
        // Pictures 0 and 15 are IDRs; 14 to 16 share a PTS.
        let units = encoded_units(X264, 20);
        let mut frame = Frame::empty();
        for (i, unit) in units.iter().enumerate() {
            let mut unit = unit.copy();
            let shown = match i {
                3..=5 => 3,
                14..=16 => 14,
                _ => i,
            };
            unit.make_mut().set_pts(gst::ClockTime::from_mseconds(1000 + 33 * shown as u64));
            unit.make_mut().set_dts(gst::ClockTime::NONE);
            // The payloader makes the RTP timestamp from the PTS, but a phone's differs per picture.
            feed.rtp_timestamp.store(3000 * (i as u32 + 1), SeqCst);
            feed.push(&unit);
            patient_frame(&mut feed.rx, &mut frame);
        }
        assert_eq!(shared.idr_pts.lock().unwrap().len(), 2);
        let measured = shared.timing.lock().unwrap().latency_summary().arrival_to_decoded.unwrap();
        assert_eq!(measured.samples, 20, "every picture keeps its RTP timestamp");
    }

    fn depay_sink_pad(pipeline: &gst::Pipeline) -> gst::Pad {
        let is_depay = |e: &gst::Element| e.factory().is_some_and(|f| f.name() == "rtph264depay");
        let depay = pipeline.iterate_elements().into_iter().flatten().find(is_depay).unwrap();
        depay.static_pad("sink").unwrap()
    }

    #[test]
    fn the_sps_rewrite_keeps_everything_else_of_the_buffer() {
        gst::init().unwrap();
        let mut unit = encoded_units(X264, 1).remove(0).copy_deep().unwrap();
        let other_time = gst::ClockTime::from_mseconds(77);
        {
            let unit = unit.make_mut();
            unit.set_dts(gst::ClockTime::from_mseconds(5));
            unit.set_flags(gst::BufferFlags::DISCONT | gst::BufferFlags::MARKER);
            let clock = gst::Caps::new_empty_simple("timestamp/x-test");
            gst::ReferenceTimestampMeta::add(unit, &clock, other_time, gst::ClockTime::NONE);
        }
        let mut new = unit.clone();
        declare_no_reordering(&mut new);
        assert_ne!(new.map_readable().unwrap().as_slice(), unit.map_readable().unwrap().as_slice());
        assert_eq!((new.pts(), new.dts(), new.duration()), (unit.pts(), unit.dts(), unit.duration()));
        assert_eq!(new.flags(), unit.flags());
        assert_eq!(new.meta::<gst::ReferenceTimestampMeta>().unwrap().timestamp(), other_time);
    }

    #[test]
    fn the_first_end_of_a_session_decides_whether_the_phone_is_told() {
        gst::init().unwrap();
        for told in [true, false] {
            let (out_tx, out_rx) = mpsc::channel();
            let shared = Shared::new(loopback_policy(), out_tx, Arc::new(AtomicBool::new(false)));
            connect_to_waiting_for_idr(&shared, "end-1", default_caps(), default_configured()).unwrap();
            let rtc = webrtcbin("phone-rtc-end-test").unwrap();
            if !told {
                shared.fail("phone-rtc: no frame".into(), Vec::new());
            }
            stop_session(&rtc, &shared, "refused".into());
            abandon_session(&rtc, &shared, "too late".into());
            let reason = if told { "phone-rtc: refused" } else { "phone-rtc: no frame" };
            let fault = shared.fault.lock().unwrap().clone();
            assert_eq!(fault, Some(Fault { reason: reason.into(), fatal: told }));
            let sent: Vec<bool> =
                out_rx.try_iter().map(|env| matches!(env.body, Body::Stop { .. })).collect();
            assert_eq!(sent, vec![true; usize::from(told)]);
            assert!(!shared.stop.load(SeqCst), "the program goes on");
        }
    }

    #[test]
    fn a_loss_wakes_the_signalling_thread_and_a_burst_asks_once() {
        gst::init().unwrap();
        let (out_tx, out_rx) = mpsc::channel();
        let shared = Arc::new(Shared::new(loopback_policy(), out_tx, Arc::new(AtomicBool::new(false))));
        connect_to_waiting_for_idr(&shared, "wake-1", default_caps(), default_configured()).unwrap();
        let (_, session, generation) = shared.session_snapshot();
        let session = session.unwrap();
        step_session(&shared, Event::IdrDecoded { session, generation }).unwrap();

        let (wake_tx, wake_rx) = mpsc::sync_channel(MAX_QUEUED_INPUTS);
        shared.wake.set(wake_tx.clone()).unwrap();
        // The thread looks by itself only once a minute, so only the wake-up explains an answer.
        let thread = {
            let (rtc, shared) = (webrtcbin("phone-rtc-wake-test").unwrap(), shared.clone());
            std::thread::spawn(move || {
                receiver_signalling(rtc, wake_rx, shared, loopback_policy(), Duration::from_secs(60), None)
            })
        };
        for _ in 0..50 {
            shared.chain_broken();
        }
        let answer = out_rx.recv_timeout(Duration::from_secs(20)).expect("no answer to the loss");
        assert_eq!(answer.body, Body::RequestIdr);
        assert_eq!(shared.session.lock().unwrap().state(), State::WaitingForIdr);
        wake_tx.send(Wake::InputsClosed).unwrap();
        thread.join().unwrap();
        let more = out_rx.try_iter().filter(|env| env.body == Body::RequestIdr).count();
        assert_eq!(more, 0, "a burst of losses must ask once");
    }

    #[test]
    fn a_lost_packet_is_sent_again_and_costs_no_picture() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // A long wait, so that a busy PC does not decide the result.
        let (mut rx, tx) = open_test_pair("resend-1", 5000, true).unwrap();
        let mut frame = Frame::empty();
        patient_frame(&mut rx, &mut frame);
        let (wire, shared) = (tx.wire(), rx.shared.clone());
        // What is lost before the first report counts for no one.
        wait_until("the first report", || {
            rx.next_frame(&mut frame).unwrap();
            shared.inbound.lock().unwrap().jitter_ns() > 0
        });
        let requests = shared.idr_requests.load(SeqCst);
        for _ in 0..6 {
            wire.lose.store(1, SeqCst);
            while wire.lose.load(SeqCst) > 0 {
                rx.next_frame(&mut frame).unwrap();
            }
            // One early request per report interval, which is long for these small pictures.
            for _ in 0..40 {
                rx.next_frame(&mut frame).unwrap();
            }
        }
        assert_eq!(shared.packet_lost_events.load(SeqCst), 0);
        assert_eq!(shared.idr_requests.load(SeqCst), requests, "a key frame was needed");
        // The phone still has to hear that its link loses packets.
        wait_until("the losses in the health message", || {
            rx.next_frame(&mut frame).unwrap();
            tx.health.lock().unwrap().last().is_some_and(|health| health.lost_packets >= 6)
        });
    }

    #[test]
    fn a_picture_that_is_only_late_is_not_given_up() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut rx, tx) = open_test_pair("late-1", 10, true).unwrap();
        let mut frame = Frame::empty();
        patient_frame(&mut rx, &mut frame);
        // The jitter buffer takes a while to find out when packets are due.
        for _ in 0..240 {
            rx.next_frame(&mut frame).unwrap();
        }
        let (wire, shared) = (tx.wire(), rx.shared.clone());
        for _ in 0..10 {
            wire.hold_ms.store(60, SeqCst);
            while wire.hold_ms.load(SeqCst) > 0 {
                rx.next_frame(&mut frame).unwrap();
            }
            for _ in 0..3 {
                rx.next_frame(&mut frame).unwrap();
            }
        }
        assert_eq!(shared.packet_lost_events.load(SeqCst), 0);
    }

    #[test]
    fn health_carries_the_real_loss_jitter_and_decode_time() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (mut rx, tx) = open_test_pair("health-1", 10, true).unwrap();
        let mut frame = Frame::empty();
        patient_frame(&mut rx, &mut frame);
        let shared = rx.shared.clone();
        let mut read_until = |what: &str, done: &dyn Fn(&Health) -> bool| -> Health {
            let mut last = None;
            wait_until(what, || {
                rx.next_frame(&mut frame).unwrap();
                last = tx.health.lock().unwrap().last().copied();
                last.as_ref().is_some_and(done)
            });
            last.unwrap()
        };
        let before = read_until("jitter and decode time", &|h| h.jitter_ns > 0 && h.decode_queue_age_ns > 0);
        eprintln!("healthy: {before:?}");
        // This sender has no phone clock, so only the PC's own part is measured.
        let split = shared.timing.lock().unwrap().latency_summary();
        assert!(split.arrival_to_decoded.is_some_and(|part| part.samples > 0 && part.impossible == 0));
        assert_eq!((split.capture_to_encoder, split.encoder_to_arrival), (None, None));
        // A wrong unit would be off by a factor of a thousand.
        assert!(before.jitter_ns < 1_000_000_000 && before.decode_queue_age_ns < 1_000_000_000);

        tx.drop_packets.store(40, SeqCst);
        let after = read_until("the lost packets", &|h| h.lost_packets >= before.lost_packets + 20);
        eprintln!(
            "after a loss: {after:?}, {} packets not dropped, {} loss events",
            tx.drop_packets.load(SeqCst),
            shared.packet_lost_events.load(SeqCst)
        );
    }

    #[test]
    fn the_latency_report_names_each_part_and_skips_what_was_not_measured() {
        let part = PartSummary { p50_ms: Some(30.04), p95_ms: Some(41.0), samples: 1200, impossible: 2 };
        let nothing = LatencySummary {
            capture_to_encoder: None,
            encoder_to_arrival: None,
            arrival_to_decoded: None,
            sync_uncertainty_ms: None,
        };
        assert_eq!(latency_report(&nothing), None);
        let part = PartSummary { p95_ms: Some(2000.0), ..part };
        let selftest = LatencySummary { arrival_to_decoded: Some(part), ..nothing };
        assert_eq!(
            latency_report(&selftest).unwrap(),
            "phone latency split in ms:\n  first packet to decoded picture (PC clock): \
             p50 30.0, p95 >=2000.0, 1200 samples, 2 impossible left out"
        );
        let all = LatencySummary {
            capture_to_encoder: Some(part),
            encoder_to_arrival: Some(PartSummary { p50_ms: None, p95_ms: None, samples: 0, impossible: 3 }),
            sync_uncertainty_ms: Some((0.8, 2.1)),
            ..selftest
        };
        let text = latency_report(&all).unwrap();
        assert_eq!(text.lines().count(), 4);
        assert!(
            text.contains("p50 -, p95 -, 0 samples, 3 impossible left out; clock sync uncertainty p50 0.8")
        );
    }

    #[test]
    fn webrtcbin_promise_and_phase_a2_sdp_pass_and_refuse_non_loopback() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (rx, tx) = open_test_pair("sdp-gate-1", 10, false).unwrap();
        let fault = || rx.shared.fault.lock().unwrap().clone();
        wait_until("x264enc offer, check_sdp and set-remote-description", || {
            assert_eq!(fault(), None);
            rx.shared.offer_applied.load(SeqCst)
        });
        // On Windows libnice skips 127.0.0.1 loopback, so all gathered host candidates must be refused.
        wait_until("a refused candidate", || {
            rx.shared.rejected_remote.load(SeqCst) > 0 || rx.shared.rejected_local.load(SeqCst) > 0
        });
        std::thread::sleep(Duration::from_millis(150));
        assert!(
            !rx.shared.pair_ok.load(SeqCst),
            "loopback policy must never accept unverified or non-loopback pairs"
        );
        drop(rx);
        drop(tx);
    }

    #[test]
    fn only_a_candidate_that_can_still_be_signalled_gets_time() {
        let policy = LanPolicy::new(Ipv4Addr::new(192, 168, 1, 2), 24, false).unwrap();
        let (out, _) = mpsc::channel();
        let shared = Shared::new(policy, out, Arc::new(AtomicBool::new(false)));
        let unsignalled = SelectedPair {
            local: CandidateType::Host,
            remote: CandidateType::Prflx,
            transport: Transport::Udp,
            local_address: Ipv4Addr::new(192, 168, 1, 2),
            remote_address: Ipv4Addr::new(192, 168, 1, 3),
        };
        let elsewhere = Ipv4Addr::new(10, 0, 0, 5);
        for refused in [
            SelectedPair { remote: CandidateType::Host, ..unsignalled },
            SelectedPair { remote: CandidateType::Srflx, ..unsignalled },
            SelectedPair { remote: CandidateType::Relay, ..unsignalled },
            SelectedPair { local: CandidateType::Prflx, ..unsignalled },
            SelectedPair { local: CandidateType::Relay, ..unsignalled },
            SelectedPair { transport: Transport::Tcp, ..unsignalled },
            SelectedPair { local_address: elsewhere, ..unsignalled },
            SelectedPair { remote_address: elsewhere, ..unsignalled },
        ] {
            assert!(!shared.awaits_ice(&refused, &policy, 0), "{refused:?}");
        }
        assert_eq!(*shared.unsignalled_since.lock().unwrap(), None);

        const S: i64 = 1_000_000_000;
        assert!(shared.awaits_ice(&unsignalled, &policy, 5 * S));
        assert!(shared.awaits_ice(&unsignalled, &policy, 7 * S - 1));
        assert!(!shared.awaits_ice(&unsignalled, &policy, 7 * S));
        assert!(!shared.awaits_ice(&unsignalled, &policy, 60 * S), "the time counts once per connection");
        reset_frame_state(&shared);
        assert!(shared.awaits_ice(&unsignalled, &policy, 61 * S), "a new connection");
    }

    #[test]
    fn a_late_candidate_message_delays_the_pictures_but_does_not_end_the_session() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let hold = Arc::new(AtomicBool::new(true));
        let script = Script { hold_ice: Some(hold.clone()), ..Script::default() };
        let (mut rx, _tx) = open_scripted_pair("late-ice-1", 10, true, script).unwrap();
        let shared = rx.shared.clone();
        let fault = || shared.fault.lock().unwrap().clone();
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                patient_frame(&mut rx, &mut Frame::empty());
                now_ns()
            });
            wait_until("a pair that was not signalled", || {
                assert_eq!(fault(), None);
                shared.unsignalled_since.lock().unwrap().is_some()
            });
            std::thread::sleep(Duration::from_millis(500));
            assert_eq!(fault(), None);
            assert!(!shared.pair_ok.load(SeqCst) && !reader.is_finished());
            let signalled = now_ns();
            hold.store(false, SeqCst);
            assert!(reader.join().unwrap() > signalled);
        });
        assert!(shared.pair_ok.load(SeqCst));
        eprintln!("held back: {} pictures", shared.unverified_dropped.load(SeqCst));
    }

    #[test]
    fn a_candidate_that_is_never_signalled_is_refused_after_the_grace_time() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let script = Script { hold_ice: Some(Arc::new(AtomicBool::new(true))), ..Script::default() };
        let (mut rx, _tx) = open_scripted_pair("no-ice-1", 10, true, script).unwrap();
        let shared = rx.shared.clone();
        wait_until("the refusal", || {
            assert!(rx.next_frame(&mut Frame::empty()).is_err(), "a picture without a verified pair");
            shared.fault.lock().unwrap().is_some()
        });
        let fault = shared.fault.lock().unwrap().clone().unwrap();
        assert_eq!(fault.reason, "phone-rtc: the selected pair is not host to host");
        assert!(fault.fatal);
        let since = shared.unsignalled_since.lock().unwrap().expect("refused at once");
        assert!(now_ns() - since >= ICE_GRACE_NS);
    }

    /// The check is webrtcbin's own. Without it, whoever answers at the phone's address could send the
    /// pictures.
    #[test]
    fn only_the_certificate_named_in_the_offer_may_send_pictures() {
        use gst_webrtc::WebRTCPeerConnectionState::{Connecting, New};
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut frame = Frame::empty();
        let (mut rx, tx) = open_test_pair("certificate-1", 10, true).unwrap();
        patient_frame(&mut rx, &mut frame);
        drop((rx, tx));

        let script = Script { edit_offer: name_another_certificate, ..Script::default() };
        let (mut rx, _tx) = open_scripted_pair("certificate-2", 10, true, script).unwrap();
        let rtc = rx.pipeline.by_name("phone-rtc-recv").unwrap();
        let mut connected: Option<Instant> = None;
        wait_until("three seconds with a connection", || {
            assert!(rx.next_frame(&mut frame).is_err(), "a picture from another sender");
            if rx.shared.ice_connected.load(SeqCst)
                && !matches!(rtc.property("connection-state"), New | Connecting)
            {
                connected.get_or_insert_with(Instant::now);
            }
            connected.is_some_and(|at| at.elapsed() >= Duration::from_secs(3))
        });
    }

    fn name_another_certificate(offer: String) -> String {
        const NAME: &str = "a=fingerprint:sha-256 ";
        let digit = offer.find(NAME).expect("a fingerprint") + NAME.len();
        let other = if offer[digit..].starts_with('0') { "1" } else { "0" };
        let (start, end) = (&offer[..digit], &offer[digit + 1..]);
        assert!(!end.contains(NAME), "another fingerprint");
        format!("{start}{other}{end}")
    }

    #[test]
    fn session_idr_coalescing_and_cooperative_stop() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut h = InProcessHarness::open("coalesce-1", 10, 0, 0, 0.0).unwrap();
        let mut frame = Frame::empty();
        patient_frame(&mut h.rx, &mut frame);
        let first_idr = h.rx.shared.idr_pts.lock().unwrap().front().copied();
        assert!(
            first_idr.is_some_and(|idr| idr <= h.rx.shared.last_buffer_pts_ns.load(SeqCst)),
            "the first accepted frame must be an IDR or follow one"
        );
        assert_eq!(frame.width, 1280);
        assert_eq!(frame.height, 720);
        assert_eq!(frame.timing_source, TimingSource::Unmapped);
        assert_eq!(frame.geometry_id, Some(1));
        let mut saw_delta = false;
        for _ in 0..5 {
            h.rx.next_frame(&mut frame).unwrap();
            if !h.rx.shared.last_buffer_is_idr.load(SeqCst) {
                saw_delta = true;
            }
        }
        let parse_deltas = h.rx.shared.parse_delta_units.load(SeqCst);
        eprintln!(
            "codec empirical: width={} height={} fmt={:?} matrix={:?} range={:?} parse_delta_units={parse_deltas} dec_saw_delta={saw_delta}",
            frame.width, frame.height, frame.format, frame.matrix, frame.range
        );
        assert!(parse_deltas > 0, "expected h264parse to flag P-frames with DELTA_UNIT");

        // From here on the test's own clock runs, and no live stream interferes.
        h.rx.pipeline.set_state(gst::State::Null).unwrap();
        let shared = h.rx.shared.clone();
        let (state, sid, generation) = shared.session_snapshot();
        assert_eq!(state, State::Streaming);
        let sid = sid.unwrap();
        let before = shared.idr_requests.load(SeqCst);
        let start = now_ns();
        let run = |event: Event, at_ms: i64| {
            for action in step_session_at(&shared, event, start + at_ms * 1_000_000).unwrap() {
                match action {
                    Action::Send(env) => send_envelope(&shared, env),
                    other => panic!("unexpected {other:?}"),
                }
            }
            shared.idr_requests.load(SeqCst) - before
        };
        // A phone answers pings all the time; without any answer the session would give up.
        let pong = Body::Pong { host_send_ns: start, phone_receive_ns: start, phone_reply_ns: start };
        let pong = Envelope { session: sid.clone(), generation, seq: 4, body: pong };
        for action in step_session_at(&shared, Event::Message(pong), start).unwrap() {
            assert!(matches!(action, Action::Deliver(_)));
        }

        // Coalesce 5 rapid ReferenceLost events within IDR_REQUEST_TIMEOUT_NS.
        for i in 0..5 {
            assert_eq!(run(Event::ReferenceLost { session: sid.clone(), generation }, i), 1);
        }
        // At the 500 ms timeout, Tick emits exactly one follow-up RequestIdr.
        assert_eq!(run(Event::Tick, 499), 1);
        assert_eq!(run(Event::Tick, 500), 2);
        assert_eq!(run(Event::Tick, 560), 2);

        // Cooperative stop exits next_frame promptly.
        let stop = h.rx.stop_handle();
        stop.store(true, SeqCst);
        let t0 = Instant::now();
        let err = h.rx.next_frame(&mut frame).unwrap_err().to_string();
        assert!(err.contains("stopped"), "unexpected error: {err}");
        assert!(t0.elapsed() < Duration::from_millis(400), "stop took {:?}", t0.elapsed());
    }

    #[test]
    fn reconnect_fresh_session_resets_state_and_rejects_stale_envelopes() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut h = InProcessHarness::open("reconn-1", 10, 0, 0, 0.0).unwrap();
        let mut frame = Frame::empty();
        patient_frame(&mut h.rx, &mut frame);
        for _ in 0..4 {
            h.rx.next_frame(&mut frame).unwrap();
        }
        assert_eq!(frame.seq, 5);
        // Let at least one frame queue into appsink before disconnecting.
        std::thread::sleep(Duration::from_millis(80));
        let epoch_before = h.rx.shared.reset_epoch.load(SeqCst);
        let actions = step_session(&h.rx.shared, Event::Disconnected).unwrap();
        for a in actions {
            if let Action::ResetFrameState = a {
                reset_frame_state(&h.rx.shared);
            }
        }
        assert!(h.rx.shared.reset_epoch.load(SeqCst) > epoch_before);
        // Stale message from old session "reconn-1" must be dropped and counted.
        let stale_before = h.rx.shared.session.lock().unwrap().stale_dropped();
        let _ = step_session(
            &h.rx.shared,
            Event::Message(Envelope {
                session: "reconn-1".into(),
                generation: Generation(1),
                seq: 9999,
                body: Body::Ice(ice_candidate(
                    0,
                    "candidate:1 1 udp 2122252543 127.0.0.1 55555 typ host".into(),
                )),
            }),
        )
        .unwrap();
        assert!(h.rx.shared.session.lock().unwrap().stale_dropped() > stale_before);
        let _ = step_session(&h.rx.shared, Event::Connected { session: "reconn-2".into() }).unwrap();
        assert!(h.rx.sync_reset_epoch(), "reset epoch must drain queued pre-reconnect samples");
        assert_eq!(h.rx.seq, 0);
        assert!(!h.rx.shared.session.lock().unwrap().accepts_frame("reconn-1", Generation(1)));
        assert!(!h.rx.shared.session.lock().unwrap().accepts_frame("reconn-2", Generation(0)));
        assert!(h.rx.appsink.try_pull_sample(gst::ClockTime::ZERO).is_none());
    }

    #[test]
    fn netsim_reorder_burst_loss_missing_sps_pps_and_slowdown() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 1. Packet reorder without loss.
        let mut h = InProcessHarness::open("netsim-1", 20, 1, 8, 0.5).unwrap();
        let mut frame = Frame::empty();
        patient_frame(&mut h.rx, &mut frame);
        for _ in 0..24 {
            h.rx.next_frame(&mut frame).unwrap();
        }
        eprintln!(
            "netsim reorder: delivered={}, packet_lost_events={}",
            frame.seq,
            h.rx.shared.packet_lost_events.load(SeqCst)
        );

        // 2. Burst loss hitting a forced fragmented IDR.
        let idr_before = h.rx.shared.idr_requests.load(SeqCst);
        let t_drop = Instant::now();
        h.netsim.set_property("drop-packets", 20u32);
        h.force_idr();
        let mut recovered = 0u32;
        for _ in 0..20 {
            h.rx.next_frame(&mut frame).unwrap();
            recovered += 1;
        }
        let recovery_ms = t_drop.elapsed().as_millis();
        let idr_after = h.rx.shared.idr_requests.load(SeqCst);
        eprintln!(
            "netsim burst loss: recovered_frames={recovered}, elapsed_ms={recovery_ms}, idr_reqs_delta={}, serviced={}, pkt_lost={}, stale_dropped={}",
            idr_after.saturating_sub(idr_before),
            h.idr_serviced.load(SeqCst),
            h.rx.shared.packet_lost_events.load(SeqCst),
            h.rx.shared.stale_frames_dropped.load(SeqCst),
        );
        assert!(recovered >= 10);
        assert!(idr_after > idr_before, "expected burst loss to emit RequestIdr");

        // 3. Missing SPS/PPS recovery.
        h.drop_params.store(true, SeqCst);
        h.netsim.set_property("drop-packets", 10u32);
        h.force_idr();
        std::thread::sleep(Duration::from_millis(400));
        h.drop_params.store(false, SeqCst);
        h.force_idr();
        let mut post_sps = 0u32;
        for _ in 0..10 {
            h.rx.next_frame(&mut frame).unwrap();
            post_sps += 1;
        }
        assert_eq!(post_sps, 10);

        // 4. Receiver slowdown: appsink leaky/eviction keeps latest frame instead of queueing ~27 frames.
        h.rx.next_frame(&mut frame).unwrap();
        let pts_before = h.rx.shared.last_buffer_pts_ns.load(SeqCst);
        std::thread::sleep(Duration::from_millis(450));
        h.rx.next_frame(&mut frame).unwrap();
        let pts_after = h.rx.shared.last_buffer_pts_ns.load(SeqCst);
        let jump_ms = pts_after.saturating_sub(pts_before) / 1_000_000;
        eprintln!("netsim slowdown: pts_jump_ms={jump_ms}");
        assert!(jump_ms >= 250, "expected leaky appsink to skip stale backlog, got jump_ms={jump_ms}");
    }

    #[test]
    fn netsim_latency_comparison_0_5_10_20_ms() {
        let _g = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for latency_ms in [0u32, 5, 10, 20] {
            let sid = format!("lat-{latency_ms}");
            let mut h = InProcessHarness::open(&sid, latency_ms, 1, 10, 0.5).unwrap();
            let mut frame = Frame::empty();
            let mut warmup_ok = true;
            for _ in 0..10 {
                if h.rx.next_frame(&mut frame).is_err() {
                    warmup_ok = false;
                    break;
                }
            }
            if !warmup_ok {
                eprintln!(
                    "latency={latency_ms}ms warmup_ok=false pkt_lost={} idr_serviced={} (expected when jitter exceeds buffer latency)",
                    h.rx.shared.packet_lost_events.load(SeqCst),
                    h.idr_serviced.load(SeqCst),
                );
                assert!(latency_ms < 20, "latency={latency_ms}ms must sustain frames under 1..10ms jitter");
                continue;
            }
            let mut ages_ms = Vec::new();
            let mut lost_before = h.rx.shared.packet_lost_events.load(SeqCst);
            let mut timed_out = false;
            for _ in 0..40 {
                if h.rx.next_frame(&mut frame).is_err() {
                    timed_out = true;
                    break;
                }
                let pts = h.rx.shared.last_buffer_pts_ns.load(SeqCst);
                let recv_ns = frame.timing.received_ns;
                let rtp_ts = h.rx.shared.pts_to_rtp_ts.lock().unwrap().get(&pts).copied();
                if let Some(rtp_ts) = rtp_ts {
                    if let Some(&send_ns) = h.sent_by_rtp_ts.lock().unwrap().get(&rtp_ts) {
                        ages_ms.push((recv_ns.saturating_sub(send_ns)) as f64 / 1e6);
                    }
                }
            }
            let lost_during = h.rx.shared.packet_lost_events.load(SeqCst).saturating_sub(lost_before);
            ages_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p95 = if ages_ms.is_empty() { -1.0 } else { ages_ms[((ages_ms.len() - 1) * 95) / 100] };
            lost_before = h.rx.shared.packet_lost_events.load(SeqCst);
            let t_drop = Instant::now();
            h.netsim.set_property("drop-packets", 10u32);
            h.force_idr();
            let burst_ok = h.rx.next_frame(&mut frame).is_ok();
            let rec_ms = t_drop.elapsed().as_millis();
            let lost_burst = h.rx.shared.packet_lost_events.load(SeqCst).saturating_sub(lost_before);
            eprintln!(
                "latency={latency_ms}ms samples={} timed_out={timed_out} p95_age_ms={p95:.2} jitter_lost={lost_during} burst_ok={burst_ok} burst_lost={lost_burst} burst_recovery_ms={rec_ms} idr_serviced={}",
                ages_ms.len(),
                h.idr_serviced.load(SeqCst),
            );
            if latency_ms >= 20 {
                assert!(
                    !timed_out && burst_ok,
                    "latency={latency_ms}ms should survive 1..10ms jitter and recover from burst loss"
                );
            }
        }
    }
}
