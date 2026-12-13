//! Pure `phone-rtc` session state machine plus SDP and ICE policy checks
//! (docs/ANDROID-CAMERA-DESIGN.md, "Session and control").
//!
//! No I/O, threads, clock reads or randomness: time arrives as nanoseconds and
//! the caller supplies fresh session IDs. The PC side is modelled: events go in,
//! a short list of actions comes out, and the caller performs them in order.
//! Policy errors never echo SDP, candidate or address text.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr};

use super::geometry::{GeometryError, StreamGeometry};
use super::proto::{
    Body, Envelope, Health, IceCandidate, Peer, ProtoError, Sdp, MAX_CANDIDATE_BYTES, MAX_CODE_BYTES,
    MAX_REASON_BYTES, MAX_SDP_BYTES, MAX_SESSION_ID_BYTES,
};
use super::types::{ConfiguredStream, Generation, ModeRequest, PhoneCaps};

/// Remote candidates held until the remote description is set. Overflow stops the session.
pub const MAX_EARLY_CANDIDATES: usize = 32;
/// While waiting for an IDR, another `request_idr` goes out only after this long.
pub const IDR_REQUEST_TIMEOUT_NS: i64 = 500_000_000;
/// The same for the first key frame after a mode change. It travels beside the phone's `configured`,
/// and if it arrives first it counts for the mode before and is lost.
const OVERTAKEN_IDR_TIMEOUT_NS: i64 = 100_000_000;
/// With media up, a phone that says nothing for longer than this has lost the session. A phone answers
/// every ping.
pub const FEEDBACK_TIMEOUT_NS: i64 = 3_000_000_000;
/// The same between its `caps` and the media connection, while it answers pings only between the steps of
/// its camera setup. Shorter than the mode probe's deadline for `configured`, which would take a lost
/// phone for a broken mode.
pub const SETUP_TIMEOUT_NS: i64 = 4_000_000_000;
/// The same before its `caps`: the phone asks its cameras first, and answers no ping until then.
pub const CAPS_TIMEOUT_NS: i64 = 8_000_000_000;
/// Session IDs remembered to refuse reuse. When full, new connections are refused.
pub const MAX_SESSION_IDS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum State {
    Idle,
    Paired,
    Probing,
    Negotiating,
    WaitingForIdr,
    Streaming,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateType {
    Host,
    Srflx,
    Prflx,
    Relay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Udp,
    Tcp,
}

/// The ICE pair that currently carries media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectedPair {
    pub local: CandidateType,
    pub remote: CandidateType,
    pub transport: Transport,
    pub local_address: Ipv4Addr,
    pub remote_address: Ipv4Addr,
}

/// Shortest and longest accepted LAN prefix.
pub const MIN_PREFIX_LEN: u8 = 8;
pub const MAX_PREFIX_LEN: u8 = 30;

/// The chosen LAN interface: candidates must be IPv4 hosts inside `address/prefix_len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanPolicy {
    address: Ipv4Addr,
    prefix_len: u8,
    allow_loopback: bool,
}

impl LanPolicy {
    /// Refuses prefixes outside `MIN_PREFIX_LEN..=MAX_PREFIX_LEN` and an address that is
    /// the subnet's network or broadcast address. `allow_loopback` also accepts
    /// 127.0.0.0/8 (tests and the loopback spike only).
    pub fn new(address: Ipv4Addr, prefix_len: u8, allow_loopback: bool) -> Result<Self, PolicyError> {
        if !(MIN_PREFIX_LEN..=MAX_PREFIX_LEN).contains(&prefix_len) {
            return Err(PolicyError::BadPrefix);
        }
        let policy = LanPolicy { address, prefix_len, allow_loopback };
        if policy.is_network_or_broadcast(address) {
            return Err(PolicyError::SpecialAddress);
        }
        Ok(policy)
    }

    fn mask(&self) -> u32 {
        u32::MAX << (32 - u32::from(self.prefix_len))
    }

    pub fn contains(&self, ip: Ipv4Addr) -> bool {
        u32::from(ip) & self.mask() == u32::from(self.address) & self.mask()
    }

    pub fn address(&self) -> Ipv4Addr {
        self.address
    }

    fn is_network_or_broadcast(&self, ip: Ipv4Addr) -> bool {
        let host = u32::from(ip) & !self.mask();
        host == 0 || host == !self.mask()
    }

    /// Accepts a unicast host address inside the subnet, or loopback when allowed.
    fn check_address(&self, ip: Ipv4Addr) -> Result<(), PolicyError> {
        if ip.is_unspecified() || ip.is_multicast() || ip.is_broadcast() {
            return Err(PolicyError::SpecialAddress);
        }
        if ip.is_loopback() {
            return if self.allow_loopback { Ok(()) } else { Err(PolicyError::Loopback) };
        }
        if !self.contains(ip) {
            return Err(PolicyError::OutsideSubnet);
        }
        if self.is_network_or_broadcast(ip) {
            return Err(PolicyError::SpecialAddress);
        }
        Ok(())
    }
}

/// A refused SDP, candidate or selected pair. `Display` never echoes the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyError {
    SdpTooLarge,
    /// A non-empty line that does not start with `<lowercase letter>=`.
    MalformedSdp,
    RepeatedDirection,
    HasAudio,
    HasDataChannel,
    MediaSectionCount(usize),
    NotVideo,
    BadTransport,
    Direction {
        want: &'static str,
    },
    NoH264,
    BadClockRate,
    NoPacketizationMode1,
    UnsupportedH264Profile,
    CandidateTooLarge,
    MalformedCandidate,
    NotUdp,
    NotHost(&'static str),
    NotIpv4,
    Loopback,
    OutsideSubnet,
    /// Unspecified, multicast, broadcast or the subnet's network/broadcast address.
    SpecialAddress,
    PortZero,
    BadPrefix,
    RelayPath,
    TcpPath,
    NotHostPair,
}

impl fmt::Display for PolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PolicyError::SdpTooLarge => write!(f, "SDP exceeds {MAX_SDP_BYTES} bytes"),
            PolicyError::MalformedSdp => f.write_str("SDP has a line that is not `<letter>=<value>`"),
            PolicyError::RepeatedDirection => f.write_str("SDP repeats a direction attribute"),
            PolicyError::HasAudio => f.write_str("SDP has an audio section; no microphone is allowed"),
            PolicyError::HasDataChannel => f.write_str("SDP has a data channel section"),
            PolicyError::MediaSectionCount(n) => {
                write!(f, "SDP has {n} media sections; exactly one is required")
            }
            PolicyError::NotVideo => f.write_str("the media section is not video"),
            PolicyError::BadTransport => f.write_str("the video transport must be UDP/TLS/RTP/SAVPF"),
            PolicyError::Direction { want } => write!(f, "the video section must be {want}"),
            PolicyError::NoH264 => f.write_str("no H264 payload type is offered"),
            PolicyError::BadClockRate => f.write_str("H264 RTP clock rate must be 90000"),
            PolicyError::NoPacketizationMode1 => f.write_str("no H264 payload type has packetization-mode=1"),
            PolicyError::UnsupportedH264Profile => {
                f.write_str("no packetization-mode=1 H264 payload type has a supported profile-level-id")
            }
            PolicyError::CandidateTooLarge => write!(f, "ICE candidate exceeds {MAX_CANDIDATE_BYTES} bytes"),
            PolicyError::MalformedCandidate => f.write_str("ICE candidate is malformed"),
            PolicyError::NotUdp => f.write_str("ICE candidate is not UDP"),
            PolicyError::NotHost(kind) => {
                write!(f, "ICE candidate type {kind} is refused; only host is allowed")
            }
            PolicyError::NotIpv4 => f.write_str("ICE candidate address is not an IPv4 literal"),
            PolicyError::Loopback => f.write_str("ICE candidate is loopback"),
            PolicyError::OutsideSubnet => f.write_str("ICE address is outside the chosen LAN subnet"),
            PolicyError::SpecialAddress => {
                f.write_str("ICE address is unspecified, multicast, broadcast or a network address")
            }
            PolicyError::PortZero => f.write_str("ICE candidate port is 0"),
            PolicyError::BadPrefix => {
                write!(f, "LAN prefix length must be {MIN_PREFIX_LEN} to {MAX_PREFIX_LEN}")
            }
            PolicyError::RelayPath => f.write_str("a relay path was selected; direct UDP is required"),
            PolicyError::TcpPath => f.write_str("a TCP path was selected; direct UDP is required"),
            PolicyError::NotHostPair => f.write_str("the selected pair is not host to host"),
        }
    }
}

impl std::error::Error for PolicyError {}

/// Checks the phone's offer: one send-only H.264 video section with packetization
/// mode 1, and every embedded `a=candidate` passes `check_candidate`.
pub fn check_offer(sdp: &str, policy: &LanPolicy) -> Result<(), PolicyError> {
    check_sdp(sdp, "sendonly", policy)
}

/// Checks the PC's answer: as `check_offer`, but receive-only.
pub fn check_answer(sdp: &str, policy: &LanPolicy) -> Result<(), PolicyError> {
    check_sdp(sdp, "recvonly", policy)
}

struct Media<'a> {
    kind: &'a str,
    port: &'a str,
    proto: &'a str,
    formats: Vec<&'a str>,
    direction: Option<&'a str>,
    rtpmaps: Vec<(&'a str, &'a str)>,
    fmtps: Vec<(&'a str, &'a str)>,
}

fn parse_rtpmap_h264(encoding: &str) -> Option<bool> {
    let mut parts = encoding.split('/');
    let name = parts.next()?.trim();
    if !name.eq_ignore_ascii_case("H264") {
        return None;
    }
    let clock_ok = parts.next().is_some_and(|c| c.trim() == "90000") && parts.next().is_none();
    Some(clock_ok)
}

/// Validates RFC 6184 `profile-level-id` hex against 8-bit 4:2:0 profiles decoded
/// by both `avdec_h264` and `nvh264dec`: Baseline / Constrained Baseline (`0x42`),
/// Main (`0x4d`), and High / Progressive High / Constrained High (`0x64`).
fn is_supported_h264_profile_level_id(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 6 || !bytes.iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    let Ok(raw) = u32::from_str_radix(value, 16) else {
        return false;
    };
    let profile_idc = ((raw >> 16) & 0xff) as u8;
    let iop = ((raw >> 8) & 0xff) as u8;
    let level_idc = (raw & 0xff) as u8;
    if level_idc == 0 || (iop & 0x03) != 0 {
        return false;
    }
    match profile_idc {
        // Baseline / Constrained Baseline (CS4/CS5 unused on 0x42; CS3 allowed for level 1b).
        0x42 => (iop & 0x0c) == 0,
        // Main (CS4/CS5 unused on 0x4d; CS3 allowed for level 1b).
        0x4d => (iop & 0x0c) == 0,
        // High (0x00), Progressive High (0x08), Constrained High (0x0c).
        0x64 => (iop & 0xf3) == 0,
        _ => false,
    }
}

fn check_fmtp_for_pt(video: &Media<'_>, pt: &str) -> (bool, bool) {
    let mut mode: Option<&str> = None;
    let mut mode_conflict = false;
    let mut profile: Option<&str> = None;
    let mut profile_conflict = false;
    for &(fmtp_pt, params) in &video.fmtps {
        if fmtp_pt != pt {
            continue;
        }
        for param in params.split(';') {
            let Some((k, v)) = param.split_once('=') else { continue };
            let (k, v) = (k.trim(), v.trim());
            if k.eq_ignore_ascii_case("packetization-mode") {
                match mode {
                    None => mode = Some(v),
                    Some(prev) if prev == v => {}
                    Some(_) => mode_conflict = true,
                }
            } else if k.eq_ignore_ascii_case("profile-level-id") {
                match profile {
                    None => profile = Some(v),
                    Some(prev) if prev.eq_ignore_ascii_case(v) => {}
                    Some(_) => profile_conflict = true,
                }
            }
        }
    }
    let mode1 = !mode_conflict && mode == Some("1");
    let profile_ok = !profile_conflict && profile.is_some_and(is_supported_h264_profile_level_id);
    (mode1, profile_ok)
}

fn check_sdp(sdp: &str, want: &'static str, policy: &LanPolicy) -> Result<(), PolicyError> {
    if sdp.len() > MAX_SDP_BYTES {
        return Err(PolicyError::SdpTooLarge);
    }
    let mut session_direction = None;
    let mut media: Vec<Media> = Vec::new();
    for line in sdp.lines().map(str::trim_end) {
        if line.is_empty() {
            continue;
        }
        let bytes = line.as_bytes();
        if bytes.len() < 2 || !bytes[0].is_ascii_lowercase() || bytes[1] != b'=' {
            return Err(PolicyError::MalformedSdp);
        }
        if let Some(rest) = line.strip_prefix("m=") {
            let mut parts = rest.split_whitespace();
            let kind = parts.next().unwrap_or("");
            let port = parts.next().unwrap_or("");
            let proto = parts.next().unwrap_or("");
            let formats = parts.collect();
            media.push(Media {
                kind,
                port,
                proto,
                formats,
                direction: None,
                rtpmaps: Vec::new(),
                fmtps: Vec::new(),
            });
            continue;
        }
        let Some(attr) = line.strip_prefix("a=") else { continue };
        // GStreamer skips whitespace before the name; `check_candidate` refuses it.
        if attr.trim_start().starts_with("candidate:") {
            check_candidate(attr, policy)?;
            continue;
        }
        let direction = match attr {
            "sendonly" | "recvonly" | "sendrecv" | "inactive" => Some(attr),
            _ => None,
        };
        let slot = match media.last_mut() {
            Some(m) => &mut m.direction,
            None => &mut session_direction,
        };
        if direction.is_some() {
            if slot.is_some() {
                return Err(PolicyError::RepeatedDirection);
            }
            *slot = direction;
            continue;
        }
        let Some(m) = media.last_mut() else { continue };
        if let Some((pt, encoding)) = attr.strip_prefix("rtpmap:").and_then(|v| v.split_once(' ')) {
            m.rtpmaps.push((pt.trim(), encoding.trim()));
        } else if let Some((pt, params)) = attr.strip_prefix("fmtp:").and_then(|v| v.split_once(' ')) {
            m.fmtps.push((pt.trim(), params));
        }
    }
    if media.iter().any(|m| m.kind == "audio") {
        return Err(PolicyError::HasAudio);
    }
    if media.iter().any(|m| m.kind == "application") {
        return Err(PolicyError::HasDataChannel);
    }
    if media.len() != 1 {
        return Err(PolicyError::MediaSectionCount(media.len()));
    }
    let video = &media[0];
    if video.kind != "video" {
        return Err(PolicyError::NotVideo);
    }
    if !video.port.parse::<u16>().is_ok_and(|p| p > 0) {
        return Err(PolicyError::MalformedSdp);
    }
    if video.proto != "UDP/TLS/RTP/SAVPF" {
        return Err(PolicyError::BadTransport);
    }
    if video.direction.or(session_direction).unwrap_or("sendrecv") != want {
        return Err(PolicyError::Direction { want });
    }
    let mut saw_h264 = false;
    let mut saw_90k = false;
    let mut saw_mode1 = false;
    let mut saw_supported_profile = false;
    for &pt in &video.formats {
        let mut pt_is_h264 = false;
        let mut pt_clock_ok = true;
        for &(rtpmap_pt, encoding) in &video.rtpmaps {
            if rtpmap_pt != pt {
                continue;
            }
            match parse_rtpmap_h264(encoding) {
                Some(clock_ok) => {
                    pt_is_h264 = true;
                    if !clock_ok {
                        pt_clock_ok = false;
                    }
                }
                None => pt_clock_ok = false,
            }
        }
        if !pt_is_h264 {
            continue;
        }
        saw_h264 = true;
        if !pt_clock_ok {
            continue;
        }
        saw_90k = true;
        let (mode1, profile_ok) = check_fmtp_for_pt(video, pt);
        if mode1 {
            saw_mode1 = true;
            if profile_ok {
                saw_supported_profile = true;
            }
        }
    }
    if !saw_h264 {
        return Err(PolicyError::NoH264);
    }
    if !saw_90k {
        return Err(PolicyError::BadClockRate);
    }
    if !saw_mode1 {
        return Err(PolicyError::NoPacketizationMode1);
    }
    if !saw_supported_profile {
        return Err(PolicyError::UnsupportedH264Profile);
    }
    Ok(())
}

/// Accepts only a well-formed `typ host` UDP candidate whose IPv4 address lies in
/// the policy subnet (or is loopback when `allow_loopback` is set).
pub fn check_candidate(line: &str, policy: &LanPolicy) -> Result<(), PolicyError> {
    if line.len() > MAX_CANDIDATE_BYTES {
        return Err(PolicyError::CandidateTooLarge);
    }
    let line = line.strip_prefix("a=").unwrap_or(line);
    let Some(rest) = line.strip_prefix("candidate:") else { return Err(PolicyError::MalformedCandidate) };
    // libnice gets the original line and splits it at every single space, and only there.
    let ambiguous = |c: char| c != ' ' && (c.is_whitespace() || c.is_control());
    let fields: Vec<&str> = rest.split(' ').take(8).collect();
    if rest.contains(ambiguous)
        || fields.len() < 8
        || fields[6] != "typ"
        || fields[1].parse::<u32>().is_err()
        || fields[3].parse::<u32>().is_err()
        || fields[5].parse::<u16>().is_err()
    {
        return Err(PolicyError::MalformedCandidate);
    }
    if !fields[2].eq_ignore_ascii_case("udp") {
        return Err(PolicyError::NotUdp);
    }
    match fields[7] {
        "host" => {}
        "srflx" => return Err(PolicyError::NotHost("srflx")),
        "prflx" => return Err(PolicyError::NotHost("prflx")),
        "relay" => return Err(PolicyError::NotHost("relay")),
        _ => return Err(PolicyError::MalformedCandidate),
    }
    let ip = match fields[4].parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => ip,
        _ => return Err(PolicyError::NotIpv4),
    };
    if fields[5].parse::<u16>() == Ok(0) {
        return Err(PolicyError::PortZero);
    }
    policy.check_address(ip)
}

/// Accepts only a host-to-host UDP pair with both addresses allowed by `policy`.
/// Any error means the caller must stop.
pub fn check_selected_pair(pair: &SelectedPair, policy: &LanPolicy) -> Result<(), PolicyError> {
    if pair.transport == Transport::Tcp {
        return Err(PolicyError::TcpPath);
    }
    if pair.local == CandidateType::Relay || pair.remote == CandidateType::Relay {
        return Err(PolicyError::RelayPath);
    }
    if pair.local != CandidateType::Host || pair.remote != CandidateType::Host {
        return Err(PolicyError::NotHostPair);
    }
    policy.check_address(pair.local_address)?;
    policy.check_address(pair.remote_address)
}

/// Inputs to the state machine.
#[derive(Clone, Debug)]
pub enum Event {
    /// An authenticated control connection opened. `session` must be fresh.
    Connected {
        session: String,
    },
    Disconnected,
    /// A decoded message from the phone.
    Message(Envelope),
    /// Ask the phone for a mode. Bumps the generation.
    Select(ModeRequest),
    /// The local answer was created.
    LocalAnswer(Sdp),
    /// A local ICE candidate was gathered.
    LocalCandidate(IceCandidate),
    /// ICE connected or the selected pair changed.
    SelectedPair(SelectedPair),
    /// The decoder produced a frame from an IDR.
    IdrDecoded {
        session: String,
        generation: Generation,
    },
    /// The reference chain broke (loss); frames are not decodable until the next IDR.
    ReferenceLost {
        session: String,
        generation: Generation,
    },
    Ping,
    Health(Health),
    /// Report a protocol failure to the phone as an `error` message.
    SendError(ProtoError),
    Stop {
        reason: String,
    },
    /// End a session that a new one can mend. The phone gets no `stop`: it would then stay stopped
    /// instead of reconnecting.
    Abandon {
        reason: String,
    },
    Tick,
}

impl Event {
    fn name(&self) -> &'static str {
        match self {
            Event::Connected { .. } => "connected",
            Event::Disconnected => "disconnected",
            Event::Message(env) => env.body.kind().as_str(),
            Event::Select(_) => "select",
            Event::LocalAnswer(_) => "local_answer",
            Event::LocalCandidate(_) => "local_candidate",
            Event::SelectedPair(_) => "selected_pair",
            Event::IdrDecoded { .. } => "idr_decoded",
            Event::ReferenceLost { .. } => "reference_lost",
            Event::Ping => "ping",
            Event::Health(_) => "health",
            Event::SendError(_) => "send_error",
            Event::Stop { .. } => "stop",
            Event::Abandon { .. } => "abandon",
            Event::Tick => "tick",
        }
    }
}

/// Work for the caller, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Encode and send this message to the phone.
    Send(Envelope),
    SetRemoteDescription(Sdp),
    AddIceCandidate(IceCandidate),
    /// Choose and probe modes from these capabilities, then send `Event::Select`.
    StartProbe(PhoneCaps),
    /// Drop decoded frames, timing maps and the camera model.
    ResetFrameState,
    /// A current `pong` or `frame_time` for the timing code.
    Deliver(Body),
    /// Tear down media and the connection; the session is now idle.
    Stop(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionError {
    /// The event is not valid in this state. Nothing changed.
    InvalidTransition { state: State, event: &'static str },
    /// The message broke the protocol. Report it with `Event::SendError`.
    Protocol(ProtoError),
    /// The session ID is empty, too long or reused.
    BadSessionId,
    /// `MAX_SESSION_IDS` connections were used; create a new `Session`.
    TooManySessions,
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SessionError::InvalidTransition { state, event } => {
                write!(f, "`{event}` is not valid in {state:?}")
            }
            SessionError::Protocol(e) => e.fmt(f),
            SessionError::BadSessionId => f.write_str("session ID is empty, too long or reused"),
            SessionError::TooManySessions => {
                write!(f, "all {MAX_SESSION_IDS} session IDs of this session object are used")
            }
        }
    }
}

impl std::error::Error for SessionError {}

type Step = Result<Vec<Action>, SessionError>;

/// The phone's error code if it is plain `[a-z0-9_]` text within `MAX_CODE_BYTES`.
fn safe_code(code: &str) -> &str {
    let plain = code.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    if plain && !code.is_empty() && code.len() <= MAX_CODE_BYTES {
        code
    } else {
        "invalid_code"
    }
}

/// The PC side of one paired phone.
#[derive(Debug)]
pub struct Session {
    policy: LanPolicy,
    state: State,
    session: Option<String>,
    /// Every session ID this object has accepted, to refuse reuse.
    used_sessions: Vec<String>,
    generation: Generation,
    next_seq: u64,
    last_rx_seq: Option<u64>,
    select_pending: bool,
    /// The phone's caps, kept for the whole connection.
    caps: Option<PhoneCaps>,
    /// The current configuration with its geometry, resolved once when it arrives.
    configured: Option<(ConfiguredStream, Result<StreamGeometry, GeometryError>)>,
    remote_description_set: bool,
    answer_sent: bool,
    media_connected: bool,
    early_candidates: Vec<IceCandidate>,
    /// Since when an IDR is expected (stream start or last `request_idr`).
    idr_expected_since: Option<i64>,
    /// When the phone last said something, or could not be asked.
    last_feedback_ns: i64,
    stale_dropped: u64,
    rejected_candidates: u64,
}

impl Session {
    pub fn new(policy: LanPolicy) -> Self {
        Session {
            policy,
            state: State::Idle,
            session: None,
            used_sessions: Vec::new(),
            generation: Generation(0),
            next_seq: 1,
            last_rx_seq: None,
            select_pending: false,
            caps: None,
            configured: None,
            remote_description_set: false,
            answer_sent: false,
            media_connected: false,
            early_candidates: Vec::new(),
            idr_expected_since: None,
            last_feedback_ns: 0,
            stale_dropped: 0,
            rejected_candidates: 0,
        }
    }

    pub fn state(&self) -> State {
        self.state
    }

    pub fn session_id(&self) -> Option<&str> {
        self.session.as_deref()
    }

    pub fn generation(&self) -> Generation {
        self.generation
    }

    /// The configuration the phone reported for the current generation.
    pub fn configured(&self) -> Option<&ConfiguredStream> {
        self.configured.as_ref().map(|(configured, _)| configured)
    }

    /// The geometry of `configured`, resolved with the lens data from the phone's caps.
    /// `is_broken_geometry` tells a mode to reject from a lens that only needs calibration.
    pub fn geometry(&self) -> Option<&Result<StreamGeometry, GeometryError>> {
        self.configured.as_ref().map(|(_, geometry)| geometry)
    }

    /// True once the media connection of this session is up; mode changes keep it.
    pub fn media_connected(&self) -> bool {
        self.media_connected
    }

    /// When the phone last said something, or could not be asked.
    pub fn last_feedback_ns(&self) -> i64 {
        self.last_feedback_ns
    }

    /// The last message the phone sent.
    #[cfg(test)]
    pub(super) fn last_rx_seq(&self) -> Option<u64> {
        self.last_rx_seq
    }

    /// Messages and events dropped for an old session or generation.
    pub fn stale_dropped(&self) -> u64 {
        self.stale_dropped
    }

    /// Local and remote candidates refused by the LAN policy.
    pub fn rejected_candidates(&self) -> u64 {
        self.rejected_candidates
    }

    /// Media gate: true only while streaming the current session and generation.
    pub fn accepts_frame(&self, session: &str, generation: Generation) -> bool {
        self.state == State::Streaming && self.is_current(session, generation)
    }

    pub fn handle(&mut self, event: Event, now_ns: i64) -> Step {
        let name = event.name();
        let state = self.state;
        let invalid = Err(SessionError::InvalidTransition { state, event: name });
        let media_up = matches!(state, State::WaitingForIdr | State::Streaming);
        let has_media_states = state >= State::Probing;
        match event {
            Event::Connected { session } => {
                if !(state == State::Idle || (state == State::Paired && self.session.is_none())) {
                    return invalid;
                }
                if session.is_empty()
                    || session.len() > MAX_SESSION_ID_BYTES
                    || self.used_sessions.contains(&session)
                {
                    return Err(SessionError::BadSessionId);
                }
                if self.used_sessions.len() >= MAX_SESSION_IDS {
                    return Err(SessionError::TooManySessions);
                }
                self.clear_connection();
                self.used_sessions.push(session.clone());
                self.session = Some(session);
                self.last_feedback_ns = now_ns;
                self.state = State::Paired;
                Ok(vec![Action::ResetFrameState])
            }
            Event::Disconnected => {
                if self.session.is_none() {
                    return invalid;
                }
                self.clear_connection();
                self.state = State::Paired;
                Ok(vec![Action::ResetFrameState])
            }
            Event::Message(env) => self.on_message(env, now_ns),
            Event::Select(mode) => {
                if !matches!(state, State::Probing | State::WaitingForIdr | State::Streaming) {
                    return invalid;
                }
                self.generation = Generation(self.generation.0 + 1);
                self.configured = None;
                self.select_pending = true;
                self.idr_expected_since = None;
                self.state = State::Probing;
                Ok(vec![Action::ResetFrameState, self.send(Body::Select(mode))])
            }
            Event::LocalAnswer(sdp) => {
                if state != State::Negotiating || !self.remote_description_set || self.answer_sent {
                    return invalid;
                }
                if let Err(e) = check_answer(&sdp.0, &self.policy) {
                    return Ok(self.stop_with(e.to_string()));
                }
                self.answer_sent = true;
                // No ping left while the answer was made.
                self.last_feedback_ns = now_ns;
                Ok(vec![self.send(Body::Answer { sdp })])
            }
            Event::LocalCandidate(candidate) => {
                if !has_media_states {
                    return invalid;
                }
                if check_candidate(&candidate.candidate.0, &self.policy).is_err() {
                    self.rejected_candidates += 1;
                    return Ok(Vec::new());
                }
                Ok(vec![self.send(Body::Ice(candidate))])
            }
            Event::SelectedPair(pair) => {
                let allowed = match state {
                    State::Negotiating => self.remote_description_set,
                    State::Probing => self.media_connected,
                    _ => media_up,
                };
                if !allowed {
                    return invalid;
                }
                if let Err(e) = check_selected_pair(&pair, &self.policy) {
                    return Ok(self.stop_with(e.to_string()));
                }
                self.media_connected = true;
                if state == State::Negotiating {
                    self.enter_waiting_for_idr(now_ns);
                }
                Ok(Vec::new())
            }
            Event::IdrDecoded { session, generation } => {
                if !self.is_current(&session, generation) {
                    self.stale_dropped += 1;
                    return Ok(Vec::new());
                }
                match state {
                    State::WaitingForIdr => {
                        self.idr_expected_since = None;
                        self.state = State::Streaming;
                        Ok(Vec::new())
                    }
                    State::Streaming => Ok(Vec::new()),
                    _ => invalid,
                }
            }
            Event::ReferenceLost { session, generation } => {
                if !self.is_current(&session, generation) {
                    self.stale_dropped += 1;
                    return Ok(Vec::new());
                }
                match state {
                    State::Streaming => {
                        self.state = State::WaitingForIdr;
                        Ok(self.request_idr(now_ns))
                    }
                    State::WaitingForIdr if self.idr_overdue(now_ns) => Ok(self.request_idr(now_ns)),
                    State::WaitingForIdr => Ok(Vec::new()),
                    _ => invalid,
                }
            }
            Event::Ping => {
                if self.session.is_none() {
                    return invalid;
                }
                Ok(vec![self.send(Body::Ping { host_send_ns: now_ns })])
            }
            Event::Health(health) => {
                if !media_up {
                    return invalid;
                }
                Ok(vec![self.send(Body::Health(health))])
            }
            Event::SendError(error) => {
                if self.session.is_none() {
                    return invalid;
                }
                Ok(vec![self.send(error.to_body())])
            }
            Event::Stop { reason } => {
                if state == State::Idle {
                    return invalid;
                }
                Ok(self.stop_with(reason))
            }
            Event::Abandon { reason } => {
                if state == State::Idle {
                    return invalid;
                }
                self.clear_connection();
                self.state = State::Idle;
                Ok(vec![Action::Stop(reason)])
            }
            Event::Tick => {
                let limit = match state {
                    State::Paired => CAPS_TIMEOUT_NS,
                    _ if media_up => FEEDBACK_TIMEOUT_NS,
                    _ => SETUP_TIMEOUT_NS,
                };
                if self.session.is_some() && now_ns.saturating_sub(self.last_feedback_ns) > limit {
                    // No `stop` message: TCP can deliver it long after a dropout, and the phone
                    // would then stay stopped instead of reconnecting.
                    self.clear_connection();
                    self.state = State::Idle;
                    let ms = limit / 1_000_000;
                    return Ok(vec![Action::Stop(format!("the phone said nothing for over {ms} ms"))]);
                }
                if state == State::WaitingForIdr && self.idr_overdue(now_ns) {
                    return Ok(self.request_idr(now_ns));
                }
                Ok(Vec::new())
            }
        }
    }

    fn on_message(&mut self, env: Envelope, now_ns: i64) -> Step {
        let kind = env.body.kind();
        if !kind.allowed_from(Peer::Phone) {
            return Err(SessionError::Protocol(ProtoError::WrongDirection(kind)));
        }
        if self.session.as_deref() != Some(env.session.as_str()) {
            self.stale_dropped += 1;
            return Ok(Vec::new());
        }
        if self.last_rx_seq.is_some_and(|last| env.seq <= last) {
            return Err(SessionError::Protocol(ProtoError::SeqNotIncreasing));
        }
        self.last_rx_seq = Some(env.seq);
        self.last_feedback_ns = now_ns;
        if env.generation < self.generation {
            self.stale_dropped += 1;
            return Ok(Vec::new());
        }
        if env.generation > self.generation {
            return Err(SessionError::Protocol(ProtoError::FutureGeneration));
        }
        let state = self.state;
        let invalid = Err(SessionError::InvalidTransition { state, event: kind.as_str() });
        match env.body {
            Body::Caps(caps) => {
                if state != State::Paired {
                    return invalid;
                }
                self.caps = Some(caps.clone());
                self.state = State::Probing;
                Ok(vec![Action::StartProbe(caps)])
            }
            Body::Configured(configured) => {
                if state != State::Probing || !self.select_pending {
                    return invalid;
                }
                self.select_pending = false;
                let lenses = self.caps.as_ref().map_or(&[][..], |caps| &caps.lenses);
                let geometry = match lenses.iter().find(|lens| lens.id == configured.lens_id) {
                    Some(lens) => StreamGeometry::resolve(lens, &configured, None),
                    None => Err(GeometryError::LensNotInCaps),
                };
                self.configured = Some((configured, geometry));
                if self.media_connected {
                    self.enter_waiting_for_idr(now_ns);
                    self.idr_expected_since =
                        Some(now_ns - IDR_REQUEST_TIMEOUT_NS + OVERTAKEN_IDR_TIMEOUT_NS);
                } else {
                    self.state = State::Negotiating;
                }
                Ok(Vec::new())
            }
            Body::Offer { sdp } => {
                if state != State::Negotiating || self.remote_description_set {
                    return invalid;
                }
                if let Err(e) = check_offer(&sdp.0, &self.policy) {
                    return Ok(self.stop_with(e.to_string()));
                }
                self.remote_description_set = true;
                let mut actions = vec![Action::SetRemoteDescription(sdp)];
                actions.extend(self.early_candidates.drain(..).map(Action::AddIceCandidate));
                Ok(actions)
            }
            Body::Ice(candidate) => {
                if state < State::Probing {
                    return invalid;
                }
                if check_candidate(&candidate.candidate.0, &self.policy).is_err() {
                    self.rejected_candidates += 1;
                    return Ok(Vec::new());
                }
                if self.remote_description_set {
                    return Ok(vec![Action::AddIceCandidate(candidate)]);
                }
                if self.early_candidates.len() >= MAX_EARLY_CANDIDATES {
                    let reason = format!("more than {MAX_EARLY_CANDIDATES} ICE candidates before the offer");
                    return Ok(self.stop_with(reason));
                }
                self.early_candidates.push(candidate);
                Ok(Vec::new())
            }
            // The phone's free text is never copied into the local reason.
            Body::Stop { .. } => {
                self.clear_connection();
                self.state = State::Idle;
                Ok(vec![Action::Stop("phone stopped the session".into())])
            }
            Body::Error { code, .. } => {
                self.clear_connection();
                self.state = State::Idle;
                Ok(vec![Action::Stop(format!("phone reported error {}", safe_code(&code)))])
            }
            body @ (Body::Pong { .. } | Body::FrameTime(_)) => Ok(vec![Action::Deliver(body)]),
            // PC-only types were refused by the direction check above.
            Body::Select(_)
            | Body::Answer { .. }
            | Body::Ping { .. }
            | Body::Health(_)
            | Body::RequestIdr => Err(SessionError::Protocol(ProtoError::WrongDirection(kind))),
        }
    }

    fn is_current(&self, session: &str, generation: Generation) -> bool {
        self.session.as_deref() == Some(session) && generation == self.generation
    }

    fn send(&mut self, body: Body) -> Action {
        let seq = self.next_seq;
        self.next_seq += 1;
        let session = self.session.clone().unwrap_or_default();
        Action::Send(Envelope { session, generation: self.generation, seq, body })
    }

    fn enter_waiting_for_idr(&mut self, now_ns: i64) {
        self.state = State::WaitingForIdr;
        self.idr_expected_since = Some(now_ns);
        self.last_feedback_ns = now_ns;
    }

    fn idr_overdue(&self, now_ns: i64) -> bool {
        self.idr_expected_since.is_none_or(|since| now_ns.saturating_sub(since) >= IDR_REQUEST_TIMEOUT_NS)
    }

    fn request_idr(&mut self, now_ns: i64) -> Vec<Action> {
        self.idr_expected_since = Some(now_ns);
        vec![self.send(Body::RequestIdr)]
    }

    fn stop_with(&mut self, reason: String) -> Vec<Action> {
        let mut actions = Vec::new();
        if self.session.is_some() {
            let mut end = reason.len().min(MAX_REASON_BYTES);
            while !reason.is_char_boundary(end) {
                end -= 1;
            }
            actions.push(self.send(Body::Stop { reason: reason[..end].to_owned() }));
        }
        actions.push(Action::Stop(reason));
        self.clear_connection();
        self.state = State::Idle;
        actions
    }

    /// Forgets everything tied to the connection. The generation restarts with
    /// the session: (session, generation) names a mode, and `used_sessions`
    /// keeps old session IDs from being reused.
    fn clear_connection(&mut self) {
        self.session = None;
        self.generation = Generation(0);
        self.next_seq = 1;
        self.last_rx_seq = None;
        self.select_pending = false;
        self.caps = None;
        self.configured = None;
        self.remote_description_set = false;
        self.answer_sent = false;
        self.media_connected = false;
        self.early_candidates.clear();
        self.idr_expected_since = None;
    }
}

#[cfg(test)]
mod tests {
    use super::super::proto::{decode, encode, CandidateLine, FrameTime, MessageType};
    use super::super::types::{ColorMatrix, ColorRange, FpsRange, Rect, Rotation, SensorTimebase, Size};
    use super::*;

    const T0: i64 = 10_000_000_000;
    const MS: i64 = 1_000_000;

    const GOOD_OFFER: &str = "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\na=group:BUNDLE 0\r\n\
        m=video 9 UDP/TLS/RTP/SAVPF 102 103\r\nc=IN IP4 0.0.0.0\r\na=mid:0\r\na=sendonly\r\n\
        a=rtpmap:102 H264/90000\r\na=fmtp:102 profile-level-id=42e01f;packetization-mode=1\r\n\
        a=rtpmap:103 rtx/90000\r\na=fmtp:103 apt=102\r\n";

    fn policy() -> LanPolicy {
        LanPolicy::new(Ipv4Addr::new(192, 168, 1, 10), 24, false).unwrap()
    }

    fn host_candidate(port: u16) -> IceCandidate {
        IceCandidate {
            candidate: CandidateLine(format!("candidate:1 1 udp 2122252543 192.168.1.20 {port} typ host")),
            sdp_mid: Some("0".into()),
            sdp_mline_index: Some(0),
        }
    }

    fn mode() -> ModeRequest {
        ModeRequest {
            lens_id: "0".into(),
            size: Size { width: 1280, height: 720 },
            fps: 60,
            high_speed: false,
            bitrate_bps: 6_000_000,
        }
    }

    fn configured(geometry_id: u64) -> ConfiguredStream {
        ConfiguredStream {
            lens_id: "0".into(),
            size: Size { width: 1280, height: 720 },
            fps: FpsRange { min: 30, max: 30 },
            crop: Rect { x: 0, y: 375, width: 4000, height: 2250 },
            rotation: Rotation::R90,
            mirrored: false,
            color_range: ColorRange::Limited,
            color_matrix: ColorMatrix::Bt709,
            encoder: "enc".into(),
            geometry_id,
            stream_orientation: super::super::types::StreamOrientation::Upright,
        }
    }

    fn caps() -> PhoneCaps {
        PhoneCaps { lenses: Vec::new(), encoders: Vec::new(), capability_revision: "r1".into() }
    }

    fn frame_time() -> Body {
        Body::FrameTime(FrameTime {
            ssrc: 1,
            rtp_timestamp: 90_000,
            capture_seq: 1,
            sensor_ns: 5,
            exposure_ns: Some(8 * MS),
            encoder_output_ns: 9,
            timebase: SensorTimebase::Realtime,
        })
    }

    fn pong() -> Body {
        Body::Pong { host_send_ns: 1, phone_receive_ns: 2, phone_reply_ns: 3 }
    }

    /// The phone's side of the channel: its own session, generation and seq counter.
    struct Phone {
        session: String,
        generation: Generation,
        seq: u64,
    }

    impl Phone {
        fn new(session: &str) -> Self {
            Phone { session: session.into(), generation: Generation(0), seq: 0 }
        }

        fn msg(&mut self, body: Body) -> Event {
            self.seq += 1;
            Event::Message(Envelope {
                session: self.session.clone(),
                generation: self.generation,
                seq: self.seq,
                body,
            })
        }
    }

    /// Short labels so action sequences read clearly in assertions.
    fn labels(actions: &[Action]) -> Vec<String> {
        actions
            .iter()
            .map(|a| match a {
                Action::Send(env) => format!("send:{}", env.body.kind()),
                Action::SetRemoteDescription(_) => "remote_sdp".into(),
                Action::AddIceCandidate(_) => "add_ice".into(),
                Action::StartProbe(_) => "probe".into(),
                Action::ResetFrameState => "reset".into(),
                Action::Deliver(body) => format!("deliver:{}", body.kind()),
                Action::Stop(_) => "stop".into(),
            })
            .collect()
    }

    fn step(s: &mut Session, event: Event, now: i64) -> Vec<String> {
        labels(&s.handle(event, now).unwrap())
    }

    fn sent(actions: &[Action]) -> Vec<&Envelope> {
        actions.iter().filter_map(|a| if let Action::Send(env) = a { Some(env) } else { None }).collect()
    }

    fn host_pair() -> SelectedPair {
        SelectedPair {
            local: CandidateType::Host,
            remote: CandidateType::Host,
            transport: Transport::Udp,
            local_address: Ipv4Addr::new(192, 168, 1, 10),
            remote_address: Ipv4Addr::new(192, 168, 1, 20),
        }
    }

    /// Drives a fresh connection from idle (or paired) to streaming.
    fn to_streaming(s: &mut Session, phone: &mut Phone, now: i64) {
        step(s, Event::Connected { session: phone.session.clone() }, now);
        step(s, phone.msg(Body::Caps(caps())), now);
        step(s, Event::Select(mode()), now);
        phone.generation = s.generation();
        step(s, phone.msg(Body::Configured(configured(1))), now);
        step(s, phone.msg(Body::Offer { sdp: Sdp(GOOD_OFFER.into()) }), now);
        step(s, Event::LocalAnswer(Sdp(GOOD_OFFER.replace("sendonly", "recvonly"))), now);
        step(s, Event::SelectedPair(host_pair()), now);
        step(s, Event::IdrDecoded { session: phone.session.clone(), generation: s.generation() }, now);
        assert_eq!(s.state(), State::Streaming);
    }

    #[test]
    fn happy_path_from_idle_to_streaming_emits_expected_actions() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        assert_eq!(s.state(), State::Idle);
        assert_eq!(step(&mut s, Event::Connected { session: "s1".into() }, T0), ["reset"]);
        assert_eq!(s.state(), State::Paired);
        assert_eq!(step(&mut s, phone.msg(Body::Caps(caps())), T0), ["probe"]);
        assert_eq!(s.state(), State::Probing);

        let actions = s.handle(Event::Select(mode()), T0).unwrap();
        assert_eq!(labels(&actions), ["reset", "send:select"]);
        let select = sent(&actions)[0];
        assert_eq!((select.session.as_str(), select.generation, select.seq), ("s1", Generation(1), 1));
        phone.generation = Generation(1);

        assert_eq!(step(&mut s, phone.msg(Body::Configured(configured(1))), T0), Vec::<String>::new());
        assert_eq!(s.state(), State::Negotiating);
        assert_eq!(s.configured().map(|c| c.geometry_id), Some(1));

        let offer = phone.msg(Body::Offer { sdp: Sdp(GOOD_OFFER.into()) });
        assert_eq!(step(&mut s, offer, T0), ["remote_sdp"]);
        let answer = Event::LocalAnswer(Sdp(GOOD_OFFER.replace("sendonly", "recvonly")));
        let actions = s.handle(answer, T0).unwrap();
        assert_eq!(labels(&actions), ["send:answer"]);
        assert_eq!(sent(&actions)[0].seq, 2);
        assert_eq!(step(&mut s, phone.msg(Body::Ice(host_candidate(50_000))), T0), ["add_ice"]);
        assert_eq!(step(&mut s, Event::LocalCandidate(host_candidate(50_001)), T0), ["send:ice"]);

        assert!(step(&mut s, Event::SelectedPair(host_pair()), T0).is_empty());
        assert_eq!(s.state(), State::WaitingForIdr);
        assert!(!s.accepts_frame("s1", Generation(1)));
        assert!(step(&mut s, Event::IdrDecoded { session: "s1".into(), generation: Generation(1) }, T0)
            .is_empty());
        assert_eq!(s.state(), State::Streaming);
        assert!(s.accepts_frame("s1", Generation(1)));
        assert_eq!(step(&mut s, phone.msg(frame_time()), T0), ["deliver:frame_time"]);
        assert_eq!(step(&mut s, Event::Ping, T0), ["send:ping"]);
    }

    #[test]
    fn disconnect_returns_to_paired_and_stop_returns_to_idle() {
        let mut s = Session::new(policy());
        to_streaming(&mut s, &mut Phone::new("s1"), T0);
        assert_eq!(step(&mut s, Event::Disconnected, T0), ["reset"]);
        assert_eq!(s.state(), State::Paired);
        assert_eq!(s.session_id(), None);
        assert!(s.configured().is_none());

        to_streaming(&mut s, &mut Phone::new("s2"), T0);
        let actions = s.handle(Event::Stop { reason: "user".into() }, T0).unwrap();
        assert_eq!(labels(&actions), ["send:stop", "stop"]);
        assert_eq!(s.state(), State::Idle);
        assert!(s.configured().is_none());

        let mut phone = Phone::new("s3");
        to_streaming(&mut s, &mut phone, T0);
        assert_eq!(step(&mut s, phone.msg(Body::Stop { reason: "app closed".into() }), T0), ["stop"]);
        assert_eq!(s.state(), State::Idle);
    }

    #[test]
    fn reconnect_gets_new_session_and_old_session_is_dropped() {
        let mut s = Session::new(policy());
        let mut old = Phone::new("s1");
        to_streaming(&mut s, &mut old, T0);
        let generation = s.generation();
        step(&mut s, Event::Disconnected, T0);
        assert!(!s.accepts_frame("s1", generation));
        assert_eq!(s.handle(Event::Connected { session: "s1".into() }, T0), Err(SessionError::BadSessionId));

        let mut new = Phone::new("s2");
        to_streaming(&mut s, &mut new, T0);
        assert!(s.accepts_frame("s2", s.generation()));
        assert!(!s.accepts_frame("s1", generation));
        assert!(!s.accepts_frame("s1", s.generation()));

        let dropped = s.stale_dropped();
        assert!(step(&mut s, old.msg(frame_time()), T0).is_empty());
        assert!(step(&mut s, old.msg(Body::Configured(configured(9))), T0).is_empty());
        assert!(step(&mut s, Event::IdrDecoded { session: "s1".into(), generation }, T0).is_empty());
        assert_eq!(s.stale_dropped(), dropped + 3);
        assert_eq!(s.configured().map(|c| c.geometry_id), Some(1));
    }

    #[test]
    fn mode_change_bumps_generation_and_drops_old_generation() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_streaming(&mut s, &mut phone, T0);
        let old = s.generation();

        assert_eq!(step(&mut s, Event::Select(mode()), T0), ["reset", "send:select"]);
        let new = s.generation();
        assert!(new > old);
        assert_eq!(s.state(), State::Probing);
        assert!(s.configured().is_none());
        assert!(!s.accepts_frame("s1", old));

        // Still old-generation traffic from the phone: dropped, not errors.
        let dropped = s.stale_dropped();
        assert!(step(&mut s, phone.msg(Body::Configured(configured(1))), T0).is_empty());
        assert!(step(&mut s, phone.msg(frame_time()), T0).is_empty());
        assert_eq!(s.stale_dropped(), dropped + 2);
        assert!(s.configured().is_none());

        phone.generation = new;
        assert!(step(&mut s, phone.msg(Body::Configured(configured(2))), T0).is_empty());
        assert_eq!(s.state(), State::WaitingForIdr, "media stays connected across a mode change");
        assert_eq!(s.configured().map(|c| c.geometry_id), Some(2));
        step(&mut s, Event::IdrDecoded { session: "s1".into(), generation: old }, T0);
        assert_eq!(s.state(), State::WaitingForIdr, "an old-generation IDR does not open the gate");
        step(&mut s, Event::IdrDecoded { session: "s1".into(), generation: new }, T0);
        assert!(s.accepts_frame("s1", new));
        assert!(!s.accepts_frame("s1", old));
    }

    #[test]
    fn a_key_frame_that_overtook_configured_is_replaced_soon() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_streaming(&mut s, &mut phone, T0);
        step(&mut s, Event::Select(mode()), T0);
        phone.generation = s.generation();
        step(&mut s, phone.msg(Body::Configured(configured(2))), T0);
        assert!(step(&mut s, Event::Tick, T0 + 99 * MS).is_empty());
        assert_eq!(step(&mut s, Event::Tick, T0 + 100 * MS), ["send:request_idr"]);
        assert!(step(&mut s, Event::Tick, T0 + 599 * MS).is_empty(), "then at the usual pace");
        assert_eq!(step(&mut s, Event::Tick, T0 + 600 * MS), ["send:request_idr"]);
    }

    #[test]
    fn replayed_and_reordered_seq_rejected() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_streaming(&mut s, &mut phone, T0);
        let Event::Message(env) = phone.msg(pong()) else { unreachable!() };
        assert_eq!(labels(&s.handle(Event::Message(env.clone()), T0).unwrap()), ["deliver:pong"]);
        let replay = s.handle(Event::Message(env.clone()), T0);
        assert_eq!(replay, Err(SessionError::Protocol(ProtoError::SeqNotIncreasing)));
        let older = Envelope { seq: env.seq - 1, ..env.clone() };
        assert_eq!(
            s.handle(Event::Message(older), T0),
            Err(SessionError::Protocol(ProtoError::SeqNotIncreasing))
        );
        assert_eq!(s.state(), State::Streaming);
        let next = Envelope { seq: env.seq + 1, ..env };
        assert_eq!(labels(&s.handle(Event::Message(next), T0).unwrap()), ["deliver:pong"]);
    }

    fn to_negotiating(s: &mut Session, phone: &mut Phone) {
        step(s, Event::Connected { session: phone.session.clone() }, T0);
        step(s, phone.msg(Body::Caps(caps())), T0);
        step(s, Event::Select(mode()), T0);
        phone.generation = s.generation();
        step(s, phone.msg(Body::Configured(configured(1))), T0);
        assert_eq!(s.state(), State::Negotiating);
    }

    #[test]
    fn early_ice_is_queued_then_flushed_in_order() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_negotiating(&mut s, &mut phone);
        for port in [50_001, 50_002, 50_003] {
            assert!(step(&mut s, phone.msg(Body::Ice(host_candidate(port))), T0).is_empty());
        }
        let actions = s.handle(phone.msg(Body::Offer { sdp: Sdp(GOOD_OFFER.into()) }), T0).unwrap();
        assert_eq!(labels(&actions), ["remote_sdp", "add_ice", "add_ice", "add_ice"]);
        let flushed: Vec<_> = actions[1..]
            .iter()
            .map(|a| match a {
                Action::AddIceCandidate(c) => c.clone(),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(flushed, [host_candidate(50_001), host_candidate(50_002), host_candidate(50_003)]);
        assert_eq!(step(&mut s, phone.msg(Body::Ice(host_candidate(50_004))), T0), ["add_ice"]);
    }

    #[test]
    fn early_ice_overflow_stops_negotiation() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_negotiating(&mut s, &mut phone);
        for i in 0..MAX_EARLY_CANDIDATES {
            assert!(step(&mut s, phone.msg(Body::Ice(host_candidate(40_000 + i as u16))), T0).is_empty());
        }
        let overflow = step(&mut s, phone.msg(Body::Ice(host_candidate(50_000))), T0);
        assert_eq!(overflow, ["send:stop", "stop"]);
        assert_eq!(s.state(), State::Idle);
    }

    #[test]
    fn unknown_version_and_type_produce_a_useful_error_message() {
        let mut s = Session::new(policy());
        step(&mut s, Event::Connected { session: "s1".into() }, T0);
        for (text, code) in [
            (r#"{"v":9,"type":"caps","session":"s1","generation":0,"seq":1}"#, "unsupported_version"),
            (r#"{"v":1,"type":"bogus","session":"s1","generation":0,"seq":1}"#, "unknown_type"),
        ] {
            let err = decode(text).unwrap_err();
            let actions = s.handle(Event::SendError(err), T0).unwrap();
            let Body::Error { code: sent_code, reason } = &sent(&actions)[0].body else {
                panic!("not an error")
            };
            assert_eq!(sent_code, code);
            assert!(!reason.is_empty() && !reason.contains("bogus"));
        }
        assert_eq!(s.state(), State::Paired);
    }

    #[test]
    fn message_from_the_wrong_direction_is_rejected() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_negotiating(&mut s, &mut phone);
        for body in [Body::Select(mode()), Body::RequestIdr, Body::Answer { sdp: Sdp(GOOD_OFFER.into()) }] {
            let kind = body.kind();
            let err = s.handle(phone.msg(body), T0).unwrap_err();
            assert_eq!(err, SessionError::Protocol(ProtoError::WrongDirection(kind)));
        }
        assert_eq!(s.state(), State::Negotiating);
        assert!(!MessageType::Select.allowed_from(Peer::Phone));
    }

    #[test]
    fn invalid_transition_is_rejected_without_state_change() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        step(&mut s, Event::Connected { session: "s1".into() }, T0);
        let err = s.handle(Event::Select(mode()), T0).unwrap_err();
        assert_eq!(err, SessionError::InvalidTransition { state: State::Paired, event: "select" });
        assert!(s.handle(phone.msg(Body::Offer { sdp: Sdp(GOOD_OFFER.into()) }), T0).is_err());
        assert!(s.handle(Event::Connected { session: "s9".into() }, T0).is_err());
        assert!(Session::new(policy()).handle(Event::Disconnected, T0).is_err());
        assert_eq!(s.state(), State::Paired);
    }

    #[test]
    fn offer_policy_rejects_bad_offers_and_accepts_a_non_default_payload_type() {
        let audio = format!("{GOOD_OFFER}m=audio 9 UDP/TLS/RTP/SAVPF 111\r\na=rtpmap:111 opus/48000/2\r\n");
        let two_video = format!("{GOOD_OFFER}m=video 9 UDP/TLS/RTP/SAVPF 102\r\na=sendonly\r\n");
        let data = format!("{GOOD_OFFER}m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n");
        let mode0 = GOOD_OFFER.replace("packetization-mode=1", "packetization-mode=0");
        let no_fmtp = GOOD_OFFER.replace(";packetization-mode=1", "");
        let sendrecv = GOOD_OFFER.replace("a=sendonly", "a=sendrecv");
        let no_direction = GOOD_OFFER.replace("a=sendonly\r\n", "");
        let vp8 = GOOD_OFFER.replace("H264/90000", "VP8/90000");
        assert_eq!(check_offer(&audio, &policy()), Err(PolicyError::HasAudio));
        assert_eq!(check_offer(&two_video, &policy()), Err(PolicyError::MediaSectionCount(2)));
        assert_eq!(check_offer(&data, &policy()), Err(PolicyError::HasDataChannel));
        assert_eq!(check_offer(&mode0, &policy()), Err(PolicyError::NoPacketizationMode1));
        assert_eq!(check_offer(&no_fmtp, &policy()), Err(PolicyError::NoPacketizationMode1));
        assert_eq!(check_offer(&sendrecv, &policy()), Err(PolicyError::Direction { want: "sendonly" }));
        assert_eq!(check_offer(&no_direction, &policy()), Err(PolicyError::Direction { want: "sendonly" }));
        assert_eq!(check_offer(&vp8, &policy()), Err(PolicyError::NoH264));
        assert_eq!(check_offer("", &policy()), Err(PolicyError::MediaSectionCount(0)));
        assert_eq!(check_offer(&"a".repeat(MAX_SDP_BYTES + 1), &policy()), Err(PolicyError::SdpTooLarge));

        let unusual_pt = GOOD_OFFER.replace("102", "126");
        assert_eq!(check_offer(&unusual_pt, &policy()), Ok(()));
        assert_eq!(check_offer(GOOD_OFFER, &policy()), Ok(()));
        // H264 rtpmap whose payload type is not on the m= line does not count.
        let orphan = GOOD_OFFER.replace("SAVPF 102 103", "SAVPF 103");
        assert_eq!(check_offer(&orphan, &policy()), Err(PolicyError::NoH264));
        // The answer must be receive-only.
        assert_eq!(check_answer(&GOOD_OFFER.replace("sendonly", "recvonly"), &policy()), Ok(()));
        assert_eq!(check_answer(GOOD_OFFER, &policy()), Err(PolicyError::Direction { want: "recvonly" }));
    }

    #[test]
    fn offer_policy_requires_savpf_90khz_and_supported_h264_profile() {
        for bad_proto in ["RTP/AVP", "TCP/TLS/RTP/SAVPF", "RTP/SAVPF", "FAKE_PROTO"] {
            let sdp = GOOD_OFFER.replace("UDP/TLS/RTP/SAVPF", bad_proto);
            let err = check_offer(&sdp, &policy()).unwrap_err();
            assert_eq!(err, PolicyError::BadTransport, "{bad_proto}");
            assert_eq!(err.to_string(), "the video transport must be UDP/TLS/RTP/SAVPF");
            assert_eq!(
                check_answer(&sdp.replace("sendonly", "recvonly"), &policy()),
                Err(PolicyError::BadTransport)
            );
        }

        for bad_rate in ["H264/48000", "H264/8000", "H264/90000/1", "H264"] {
            let sdp = GOOD_OFFER.replace("H264/90000", bad_rate);
            let err = check_offer(&sdp, &policy()).unwrap_err();
            assert_eq!(err, PolicyError::BadClockRate, "{bad_rate}");
            assert_eq!(err.to_string(), "H264 RTP clock rate must be 90000");
        }

        let missing_profile = GOOD_OFFER.replace("profile-level-id=42e01f;", "");
        assert_eq!(check_offer(&missing_profile, &policy()), Err(PolicyError::UnsupportedH264Profile));

        for bad_profile in [
            "6e001f",  // High 10
            "7a001f",  // High 4:2:2
            "f4001f",  // High 4:4:4
            "58001f",  // Extended
            "42e01",   // truncated
            "42e01ff", // too long
            "42e0zz",  // non-hex
            "42e000",  // level 0
            "42e31f",  // reserved_zero_2bits non-zero
            "420c1f",  // CS4/CS5 invalid on Baseline
            "4d0c1f",  // CS4/CS5 invalid on Main
        ] {
            let sdp = GOOD_OFFER.replace("42e01f", bad_profile);
            let err = check_offer(&sdp, &policy()).unwrap_err();
            assert_eq!(err, PolicyError::UnsupportedH264Profile, "{bad_profile}");
            assert!(!err.to_string().contains(bad_profile));
        }

        let dup_profile = GOOD_OFFER.replace(
            "profile-level-id=42e01f;packetization-mode=1",
            "profile-level-id=42e01f;packetization-mode=1;profile-level-id=6e001f",
        );
        assert_eq!(check_offer(&dup_profile, &policy()), Err(PolicyError::UnsupportedH264Profile));

        let dup_rtpmap = GOOD_OFFER
            .replace("a=rtpmap:102 H264/90000\r\n", "a=rtpmap:102 H264/90000\r\na=rtpmap:102 H264/48000\r\n");
        assert_eq!(check_offer(&dup_rtpmap, &policy()), Err(PolicyError::BadClockRate));

        for ok_profile in [
            "42e01f", "42E01F", "42c01f", "42001f", "42801f", "42100b", "4d001f", "4d4029", "64001f",
            "64081f", "640c2a",
        ] {
            let sdp = GOOD_OFFER.replace("42e01f", ok_profile).replace("H264/90000", "h264/90000");
            assert_eq!(check_offer(&sdp, &policy()), Ok(()), "{ok_profile}");
        }

        // Non-default PT with supported profile and 90 kHz passes.
        let pt126 = GOOD_OFFER.replace("102", "126").replace("42e01f", "640032");
        assert_eq!(check_offer(&pt126, &policy()), Ok(()));

        // Offer with an unsupported PT alongside a supported PT still passes.
        let multi = format!(
            "{GOOD_OFFER}a=rtpmap:104 H264/90000\r\na=fmtp:104 profile-level-id=6e001f;packetization-mode=1\r\n"
        )
        .replace("SAVPF 102 103", "SAVPF 102 103 104");
        assert_eq!(check_offer(&multi, &policy()), Ok(()));
    }

    #[test]
    fn bad_offer_stops_the_session_without_leaking_sdp() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_negotiating(&mut s, &mut phone);
        let audio = format!("{GOOD_OFFER}m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n");
        let actions = s.handle(phone.msg(Body::Offer { sdp: Sdp(audio) }), T0).unwrap();
        assert_eq!(labels(&actions), ["send:stop", "stop"]);
        let Some(Action::Stop(reason)) = actions.last() else { unreachable!() };
        assert!(!reason.contains("opus") && !reason.contains("m=") && !reason.contains("0.0.0.0"));
        assert_eq!(s.state(), State::Idle);
    }

    #[test]
    fn candidate_policy_accepts_only_in_subnet_host_udp() {
        let p = policy();
        let c = |text: &str| check_candidate(text, &p);
        assert_eq!(c("candidate:1 1 udp 2122252543 192.168.1.20 50432 typ host"), Ok(()));
        assert_eq!(c("a=candidate:1 1 UDP 2122252543 192.168.1.20 50432 typ host generation 0"), Ok(()));
        assert_eq!(
            c("candidate:2 1 udp 1686052607 203.0.113.7 50432 typ srflx raddr 192.168.1.20 rport 50432"),
            Err(PolicyError::NotHost("srflx"))
        );
        assert_eq!(
            c("candidate:3 1 udp 41885439 192.168.1.30 3478 typ relay"),
            Err(PolicyError::NotHost("relay"))
        );
        assert_eq!(
            c("candidate:4 1 udp 1845501695 192.168.1.20 50432 typ prflx"),
            Err(PolicyError::NotHost("prflx"))
        );
        assert_eq!(
            c("candidate:5 1 tcp 1518280447 192.168.1.20 9 typ host tcptype active"),
            Err(PolicyError::NotUdp)
        );
        assert_eq!(c("candidate:6 1 udp 2122252543 3f2a1b.local 50432 typ host"), Err(PolicyError::NotIpv4));
        assert_eq!(c("candidate:7 1 udp 2122252543 fe80::1 50432 typ host"), Err(PolicyError::NotIpv4));
        assert_eq!(
            c("candidate:8 1 udp 2122252543 192.168.2.20 50432 typ host"),
            Err(PolicyError::OutsideSubnet)
        );
        assert_eq!(c("candidate:9 1 udp 2122252543 127.0.0.1 50432 typ host"), Err(PolicyError::Loopback));
        assert_eq!(
            c("candidate:1 1 udp 2122252543 192.168.1.20 typ host"),
            Err(PolicyError::MalformedCandidate)
        );
        assert_eq!(
            c("candidate:1 1 udp 2122252543 192.168.1.20 99999 typ host"),
            Err(PolicyError::MalformedCandidate)
        );
        assert_eq!(c("1 1 udp 2122252543 192.168.1.20 50432 typ host"), Err(PolicyError::MalformedCandidate));
        assert_eq!(c(&"x".repeat(MAX_CANDIDATE_BYTES + 1)), Err(PolicyError::CandidateTooLarge));

        let spike = LanPolicy::new(Ipv4Addr::new(192, 168, 1, 10), 24, true).unwrap();
        assert_eq!(check_candidate("candidate:9 1 udp 2122252543 127.0.0.1 50432 typ host", &spike), Ok(()));
        let reason = c("candidate:8 1 udp 2122252543 192.168.2.20 50432 typ host").unwrap_err().to_string();
        assert!(!reason.contains("192.168"));
    }

    #[test]
    fn a_candidate_may_not_hide_an_address_behind_other_whitespace() {
        // libnice splits on single spaces only and would read the address 203.0.113.7.
        let tabbed =
            "candidate:1\t1\tudp\t1\t192.168.1.20\t50432\ttyp\thost 1 udp 1 203.0.113.7 50432 typ host";
        let good = "candidate:1 1 udp 2122252543 192.168.1.20 50432 typ host";
        let mut refused = vec![tabbed.to_owned(), good.replace(" typ", "  typ")];
        for hidden in ['\t', '\r', '\n', '\0', '\u{b}', '\u{a0}', '\u{2003}'] {
            refused.push(good.replace("typ ", &format!("typ{hidden}")));
            refused.push(format!("{good} generation{hidden}0"));
        }
        for line in refused {
            assert_eq!(check_candidate(&line, &policy()), Err(PolicyError::MalformedCandidate), "{line:?}");
        }
        assert_eq!(check_candidate(good, &policy()), Ok(()));
        // GStreamer finds the candidate also after a space.
        for line in [format!("a={tabbed}"), format!("a= {good}"), format!("a=\t{good}")] {
            let offer = format!("{GOOD_OFFER}{line}\r\n");
            assert_eq!(check_offer(&offer, &policy()), Err(PolicyError::MalformedCandidate), "{line:?}");
        }
    }

    #[test]
    fn rejected_candidates_are_dropped_and_counted_not_forwarded() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_negotiating(&mut s, &mut phone);
        let relay = IceCandidate {
            candidate: CandidateLine("candidate:3 1 udp 41885439 192.168.1.30 3478 typ relay".into()),
            sdp_mid: None,
            sdp_mline_index: None,
        };
        assert!(step(&mut s, phone.msg(Body::Ice(relay.clone())), T0).is_empty());
        assert!(step(&mut s, Event::LocalCandidate(relay), T0).is_empty());
        assert_eq!(s.rejected_candidates(), 2);
        let actions = s.handle(phone.msg(Body::Offer { sdp: Sdp(GOOD_OFFER.into()) }), T0).unwrap();
        assert_eq!(labels(&actions), ["remote_sdp"]);
    }

    #[test]
    fn relay_or_tcp_selected_pair_stops_the_session() {
        let relay = SelectedPair { remote: CandidateType::Relay, ..host_pair() };
        let tcp = SelectedPair { transport: Transport::Tcp, ..host_pair() };
        assert_eq!(check_selected_pair(&relay, &policy()), Err(PolicyError::RelayPath));
        assert_eq!(check_selected_pair(&tcp, &policy()), Err(PolicyError::TcpPath));
        assert_eq!(check_selected_pair(&host_pair(), &policy()), Ok(()));

        // At connection time.
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_negotiating(&mut s, &mut phone);
        step(&mut s, phone.msg(Body::Offer { sdp: Sdp(GOOD_OFFER.into()) }), T0);
        assert_eq!(step(&mut s, Event::SelectedPair(relay), T0), ["send:stop", "stop"]);
        assert_eq!(s.state(), State::Idle);

        // When the pair changes while streaming.
        to_streaming(&mut s, &mut Phone::new("s2"), T0);
        assert!(step(&mut s, Event::SelectedPair(host_pair()), T0).is_empty());
        assert_eq!(step(&mut s, Event::SelectedPair(tcp), T0), ["send:stop", "stop"]);
        assert_eq!(s.state(), State::Idle);
    }

    #[test]
    fn streaming_starts_only_after_an_idr() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_negotiating(&mut s, &mut phone);
        let idr = || Event::IdrDecoded { session: "s1".into(), generation: Generation(1) };
        assert!(s.handle(idr(), T0).is_err(), "no IDR before the media path is up");
        step(&mut s, phone.msg(Body::Offer { sdp: Sdp(GOOD_OFFER.into()) }), T0);
        step(&mut s, Event::SelectedPair(host_pair()), T0);
        assert_eq!(s.state(), State::WaitingForIdr);
        assert!(!s.accepts_frame("s1", Generation(1)));
        step(&mut s, idr(), T0);
        assert_eq!(s.state(), State::Streaming);
        assert!(s.accepts_frame("s1", Generation(1)));
    }

    #[test]
    fn repeated_recovery_events_emit_one_request_idr() {
        let mut s = Session::new(policy());
        to_streaming(&mut s, &mut Phone::new("s1"), T0);
        let g = s.generation();
        let lost = || Event::ReferenceLost { session: "s1".into(), generation: g };
        assert_eq!(step(&mut s, lost(), T0), ["send:request_idr"]);
        assert_eq!(s.state(), State::WaitingForIdr);
        assert!(!s.accepts_frame("s1", g), "gate closed until the next IDR");
        assert!(step(&mut s, lost(), T0 + MS).is_empty());
        assert!(step(&mut s, lost(), T0 + 100 * MS).is_empty());
        assert!(step(&mut s, Event::Tick, T0 + IDR_REQUEST_TIMEOUT_NS - 1).is_empty());
        assert_eq!(step(&mut s, Event::Tick, T0 + IDR_REQUEST_TIMEOUT_NS), ["send:request_idr"]);
        assert!(step(&mut s, lost(), T0 + IDR_REQUEST_TIMEOUT_NS + MS).is_empty());
        step(&mut s, Event::IdrDecoded { session: "s1".into(), generation: g }, T0 + 600 * MS);
        assert!(s.accepts_frame("s1", g));
        assert!(step(&mut s, Event::Tick, T0 + 2 * IDR_REQUEST_TIMEOUT_NS).is_empty());
    }

    #[test]
    fn feedback_timeout_stops_the_session() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        to_streaming(&mut s, &mut phone, T0);
        let t1 = T0 + 1_000 * MS;
        assert_eq!(step(&mut s, phone.msg(pong()), t1), ["deliver:pong"]);
        assert!(step(&mut s, Event::Tick, t1 + FEEDBACK_TIMEOUT_NS).is_empty());
        // The silent phone gets no "stop": it would obey one that TCP delivers after a dropout.
        assert_eq!(step(&mut s, Event::Tick, t1 + FEEDBACK_TIMEOUT_NS + 1), ["stop"]);
        assert_eq!(s.state(), State::Idle);
    }

    #[test]
    fn a_phone_may_not_fall_silent_in_any_state() {
        type Stage = fn(&mut Session, &mut Phone);
        let connected: Stage = |s, _| {
            step(s, Event::Connected { session: "s1".into() }, T0);
        };
        let probing: Stage = |s, phone| {
            step(s, Event::Connected { session: "s1".into() }, T0);
            step(s, phone.msg(Body::Caps(caps())), T0);
        };
        let streaming: Stage = |s, phone| to_streaming(s, phone, T0);
        for (name, stage, limit) in [
            ("connected", connected, CAPS_TIMEOUT_NS),
            ("probing", probing, SETUP_TIMEOUT_NS),
            ("negotiating", to_negotiating, SETUP_TIMEOUT_NS),
            ("streaming", streaming, FEEDBACK_TIMEOUT_NS),
        ] {
            let mut s = Session::new(policy());
            let mut phone = Phone::new("s1");
            stage(&mut s, &mut phone);
            let heard = T0 + 1_000 * MS;
            step(&mut s, phone.msg(pong()), heard);
            assert!(!step(&mut s, Event::Tick, heard + limit).contains(&"stop".into()), "{name}");
            // Without a "stop" for the phone, which may come back.
            assert_eq!(step(&mut s, Event::Tick, heard + limit + 1), ["stop"], "{name}");
            assert_eq!(s.state(), State::Idle, "{name}");
        }
        assert!(step(&mut Session::new(policy()), Event::Tick, i64::MAX).is_empty(), "nobody is connected");
    }

    #[test]
    fn every_message_and_the_time_for_the_answer_count_against_silence() {
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        step(&mut s, Event::Connected { session: "s1".into() }, T0);
        let mut now = T0 + CAPS_TIMEOUT_NS;
        step(&mut s, phone.msg(Body::Caps(caps())), now);
        step(&mut s, Event::Select(mode()), now);
        phone.generation = s.generation();
        for body in [Body::Configured(configured(7)), Body::Offer { sdp: Sdp(GOOD_OFFER.into()) }] {
            now += SETUP_TIMEOUT_NS;
            assert!(step(&mut s, Event::Tick, now).is_empty());
            step(&mut s, phone.msg(body), now);
        }
        // No ping leaves while the host makes its answer.
        now += 10 * SETUP_TIMEOUT_NS;
        assert_eq!(
            step(&mut s, Event::LocalAnswer(Sdp(GOOD_OFFER.replace("sendonly", "recvonly"))), now),
            ["send:answer"]
        );
        assert!(step(&mut s, Event::Tick, now + SETUP_TIMEOUT_NS).is_empty());
        assert_eq!(step(&mut s, Event::Tick, now + SETUP_TIMEOUT_NS + 1), ["stop"]);
    }

    #[test]
    fn an_abandoned_session_leaves_the_phone_free_to_reconnect() {
        let mut s = Session::new(policy());
        to_negotiating(&mut s, &mut Phone::new("s1"));
        // As after a feedback timeout, the phone would obey a "stop" and not come back.
        let actions = s.handle(Event::Abandon { reason: "no connection".into() }, T0).unwrap();
        assert_eq!(actions, [Action::Stop("no connection".into())]);
        assert_eq!((s.state(), s.session_id()), (State::Idle, None));
        assert!(s.handle(Event::Abandon { reason: String::new() }, T0).is_err());
        to_streaming(&mut s, &mut Phone::new("s2"), T0);
    }

    #[test]
    fn a_long_stop_reason_is_cut_only_for_the_phone() {
        let mut s = Session::new(policy());
        to_streaming(&mut s, &mut Phone::new("s1"), T0);
        let reason = format!("a{}", "\u{e9}".repeat(MAX_REASON_BYTES));
        let actions = s.handle(Event::Stop { reason: reason.clone() }, T0).unwrap();
        let env = sent(&actions)[0];
        assert!(encode(env).is_ok(), "the phone never hears of the stop");
        let Body::Stop { reason: for_phone } = &env.body else { panic!("not a stop") };
        assert!(reason.starts_with(for_phone.as_str()) && for_phone.len() == MAX_REASON_BYTES - 1);
        assert_eq!(actions.last(), Some(&Action::Stop(reason)));
    }

    #[test]
    fn the_offer_may_come_again_with_a_later_configured() {
        let offer = || Body::Offer { sdp: Sdp(GOOD_OFFER.into()) };
        let mut s = Session::new(policy());
        let mut phone = Phone::new("s1");
        step(&mut s, Event::Connected { session: "s1".into() }, T0);
        step(&mut s, phone.msg(Body::Caps(caps())), T0);
        step(&mut s, Event::Select(mode()), T0);
        // The first mode was given up before its `configured` and offer arrived.
        step(&mut s, Event::Select(mode()), T0);
        phone.generation = Generation(1);
        assert!(step(&mut s, phone.msg(Body::Configured(configured(1))), T0).is_empty());
        assert!(step(&mut s, phone.msg(offer()), T0).is_empty());
        assert!(step(&mut s, phone.msg(Body::Ice(host_candidate(50_000))), T0).is_empty());
        assert_eq!((s.state(), s.media_connected()), (State::Probing, false));

        phone.generation = Generation(2);
        step(&mut s, phone.msg(Body::Configured(configured(2))), T0);
        assert_eq!(
            s.handle(Event::Select(mode()), T0).unwrap_err().to_string(),
            "`select` is not valid in Negotiating"
        );
        assert_eq!(step(&mut s, phone.msg(offer()), T0), ["remote_sdp"]);
        assert_eq!(step(&mut s, phone.msg(Body::Ice(host_candidate(50_000))), T0), ["add_ice"]);
        step(&mut s, Event::LocalAnswer(Sdp(GOOD_OFFER.replace("sendonly", "recvonly"))), T0);
        step(&mut s, Event::SelectedPair(host_pair()), T0);
        assert_eq!((s.state(), s.media_connected()), (State::WaitingForIdr, true));
        step(&mut s, Event::Select(mode()), T0);
        assert!(s.media_connected(), "the connection outlives a mode change");
    }

    #[test]
    fn outgoing_seq_increases_by_one_and_restarts_per_session() {
        let mut s = Session::new(policy());
        to_streaming(&mut s, &mut Phone::new("s1"), T0);
        let seqs: Vec<u64> = (0..3).map(|_| sent(&s.handle(Event::Ping, T0).unwrap())[0].seq).collect();
        assert_eq!(seqs, [3, 4, 5], "select and answer used 1 and 2");
        step(&mut s, Event::Disconnected, T0);
        step(&mut s, Event::Connected { session: "s2".into() }, T0);
        let first = sent(&s.handle(Event::Ping, T0).unwrap())[0].clone();
        assert_eq!((first.session.as_str(), first.seq), ("s2", 1));
    }

    #[test]
    fn sdp_with_an_embedded_non_lan_candidate_is_refused() {
        for candidate in [
            "a=candidate:3 1 udp 41885439 192.168.1.30 3478 typ relay\r\n",
            "a=candidate:5 1 tcp 1518280447 192.168.1.20 9 typ host tcptype active\r\n",
            "a=candidate:8 1 udp 2122252543 10.0.0.5 50432 typ host\r\n",
        ] {
            let offer = format!("{GOOD_OFFER}{candidate}");
            assert!(check_offer(&offer, &policy()).is_err(), "offer with {candidate:?} passed");
            assert!(check_answer(&offer.replace("sendonly", "recvonly"), &policy()).is_err());
            let mut s = Session::new(policy());
            let mut phone = Phone::new("s1");
            to_negotiating(&mut s, &mut phone);
            assert_eq!(step(&mut s, phone.msg(Body::Offer { sdp: Sdp(offer) }), T0), ["send:stop", "stop"]);
        }
        let good = format!("{GOOD_OFFER}a=candidate:1 1 udp 2122252543 192.168.1.20 50432 typ host\r\n");
        assert_eq!(check_offer(&good, &policy()), Ok(()));
    }

    #[test]
    fn selected_pair_must_be_host_host_udp_inside_the_subnet() {
        for (local, remote) in [
            (CandidateType::Prflx, CandidateType::Prflx),
            (CandidateType::Srflx, CandidateType::Srflx),
            (CandidateType::Host, CandidateType::Prflx),
        ] {
            let pair = SelectedPair { local, remote, ..host_pair() };
            assert_eq!(check_selected_pair(&pair, &policy()), Err(PolicyError::NotHostPair));
        }
        let outside = SelectedPair { remote_address: Ipv4Addr::new(10, 0, 0, 5), ..host_pair() };
        assert_eq!(check_selected_pair(&outside, &policy()), Err(PolicyError::OutsideSubnet));
        let broadcast = SelectedPair { local_address: Ipv4Addr::new(192, 168, 1, 255), ..host_pair() };
        assert_eq!(check_selected_pair(&broadcast, &policy()), Err(PolicyError::SpecialAddress));

        // The session stops when such a pair is selected while streaming.
        let mut s = Session::new(policy());
        to_streaming(&mut s, &mut Phone::new("s1"), T0);
        let prflx = SelectedPair { local: CandidateType::Prflx, remote: CandidateType::Prflx, ..host_pair() };
        assert_eq!(step(&mut s, Event::SelectedPair(prflx), T0), ["send:stop", "stop"]);
        assert_eq!(s.state(), State::Idle);
    }

    #[test]
    fn sdp_lines_with_leading_whitespace_or_repeated_direction_are_refused() {
        let hidden_audio = format!("{GOOD_OFFER} m=audio 9 UDP/TLS/RTP/SAVPF 111\r\n");
        let hidden_data = format!("{GOOD_OFFER}\tm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n");
        let two_directions = GOOD_OFFER.replace("a=sendonly", "a=sendrecv\r\na=sendonly");
        assert_eq!(check_offer(&hidden_audio, &policy()), Err(PolicyError::MalformedSdp));
        assert_eq!(check_offer(&hidden_data, &policy()), Err(PolicyError::MalformedSdp));
        assert_eq!(check_offer(&two_directions, &policy()), Err(PolicyError::RepeatedDirection));
        let session_level_twice = GOOD_OFFER.replace("t=0 0\r\n", "t=0 0\r\na=sendonly\r\na=sendonly\r\n");
        assert_eq!(check_offer(&session_level_twice, &policy()), Err(PolicyError::RepeatedDirection));
    }

    #[test]
    fn any_earlier_session_id_is_refused_not_only_the_last() {
        let mut s = Session::new(policy());
        let mut a = Phone::new("A");
        to_streaming(&mut s, &mut a, T0);
        step(&mut s, Event::Disconnected, T0);
        to_streaming(&mut s, &mut Phone::new("B"), T0);
        step(&mut s, Event::Disconnected, T0);
        assert_eq!(s.handle(Event::Connected { session: "A".into() }, T0), Err(SessionError::BadSessionId));
        assert!(step(&mut s, a.msg(frame_time()), T0).is_empty());
    }

    #[test]
    fn session_id_memory_is_bounded_and_refuses_when_full() {
        let mut s = Session::new(policy());
        for i in 0..MAX_SESSION_IDS {
            step(&mut s, Event::Connected { session: format!("id-{i}") }, T0);
            step(&mut s, Event::Disconnected, T0);
        }
        assert_eq!(
            s.handle(Event::Connected { session: "fresh".into() }, T0),
            Err(SessionError::TooManySessions)
        );
        assert_eq!(
            s.handle(Event::Connected { session: "id-0".into() }, T0),
            Err(SessionError::BadSessionId)
        );
    }

    #[test]
    fn phone_stop_and_error_text_is_not_echoed_into_the_stop_action() {
        let stop_reason = |body: Body| {
            let mut s = Session::new(policy());
            let mut phone = Phone::new("s1");
            to_streaming(&mut s, &mut phone, T0);
            match s.handle(phone.msg(body), T0).unwrap().as_slice() {
                [Action::Stop(reason)] => reason.clone(),
                other => panic!("unexpected {other:?}"),
            }
        };
        let stop = stop_reason(Body::Stop { reason: "leak 192.168.1.20".into() });
        assert!(!stop.contains("192.168") && !stop.contains("leak"), "{stop}");
        let error =
            stop_reason(Body::Error { code: "camera_lost".into(), reason: "leak 192.168.1.20".into() });
        assert!(
            error.contains("camera_lost") && !error.contains("192.168") && !error.contains("leak"),
            "{error}"
        );
        let bad_code = stop_reason(Body::Error { code: "Leak 10.0.0.1".into(), reason: String::new() });
        assert!(bad_code.contains("invalid_code") && !bad_code.contains("10.0.0.1"), "{bad_code}");
    }

    #[test]
    fn candidate_policy_refuses_special_addresses_and_port_zero() {
        let p = policy();
        for address in ["192.168.1.255", "192.168.1.0", "0.0.0.0"] {
            let line = format!("candidate:1 1 udp 2122252543 {address} 50432 typ host");
            assert!(check_candidate(&line, &p).is_err(), "{address} accepted");
        }
        assert_eq!(
            check_candidate("candidate:1 1 udp 2122252543 192.168.1.20 0 typ host", &p),
            Err(PolicyError::PortZero)
        );
        let lan = Ipv4Addr::new(192, 168, 1, 10);
        for prefix in [0, 7, 31, 32] {
            assert_eq!(LanPolicy::new(lan, prefix, false), Err(PolicyError::BadPrefix), "/{prefix} accepted");
        }
        assert_eq!(
            LanPolicy::new(Ipv4Addr::new(192, 168, 1, 255), 24, false),
            Err(PolicyError::SpecialAddress)
        );
        let wide = LanPolicy::new(Ipv4Addr::new(10, 1, 2, 3), 8, false).unwrap();
        for address in ["8.8.8.8", "224.0.0.1", "255.255.255.255", "10.255.255.255", "10.0.0.0"] {
            let line = format!("candidate:1 1 udp 2122252543 {address} 50432 typ host");
            assert!(check_candidate(&line, &wide).is_err(), "{address} accepted under /8");
        }
        assert_eq!(check_candidate("candidate:1 1 udp 2122252543 10.200.0.1 50432 typ host", &wide), Ok(()));
    }
}
