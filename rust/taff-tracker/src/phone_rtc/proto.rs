//! Versioned JSON control messages for `phone-rtc` (docs/ANDROID-CAMERA-DESIGN.md,
//! "Session and control").
//!
//! Every message is one JSON object with `v`, `type`, `session`, `generation` and
//! `seq` plus the fields of its type. Nanosecond values travel as decimal strings.
//! Video never travels on this channel. Sizes are bounded before parsing, and no
//! `Debug` or `Display` output here contains SDP or candidate text.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::types::{ns, ns_opt, ConfiguredStream, Generation, ModeRequest, PhoneCaps, SensorTimebase};

/// The only protocol version this host speaks.
pub const PROTOCOL_VERSION: u64 = 1;
/// Whole message, checked before parsing.
pub const MAX_MESSAGE_BYTES: usize = 64 * 1024;
pub const MAX_SDP_BYTES: usize = 16 * 1024;
pub const MAX_CANDIDATE_BYTES: usize = 512;
pub const MAX_MID_BYTES: usize = 32;
pub const MAX_SESSION_ID_BYTES: usize = 64;
/// Lens IDs, encoder names and the capability revision.
pub const MAX_NAME_BYTES: usize = 128;
pub const MAX_CODE_BYTES: usize = 64;
pub const MAX_REASON_BYTES: usize = 512;
/// Any list inside `caps` (lenses, encoders, modes, rates, focal lengths, sizes).
pub const MAX_LIST_LEN: usize = 64;

/// Which end sent a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Peer {
    Phone,
    Pc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MessageType {
    Caps,
    Select,
    Configured,
    Offer,
    Answer,
    Ice,
    Stop,
    Error,
    Ping,
    Pong,
    FrameTime,
    Health,
    RequestIdr,
}

impl MessageType {
    pub const ALL: [MessageType; 13] = [
        MessageType::Caps,
        MessageType::Select,
        MessageType::Configured,
        MessageType::Offer,
        MessageType::Answer,
        MessageType::Ice,
        MessageType::Stop,
        MessageType::Error,
        MessageType::Ping,
        MessageType::Pong,
        MessageType::FrameTime,
        MessageType::Health,
        MessageType::RequestIdr,
    ];

    /// The `type` value on the wire.
    pub fn as_str(self) -> &'static str {
        match self {
            MessageType::Caps => "caps",
            MessageType::Select => "select",
            MessageType::Configured => "configured",
            MessageType::Offer => "offer",
            MessageType::Answer => "answer",
            MessageType::Ice => "ice",
            MessageType::Stop => "stop",
            MessageType::Error => "error",
            MessageType::Ping => "ping",
            MessageType::Pong => "pong",
            MessageType::FrameTime => "frame_time",
            MessageType::Health => "health",
            MessageType::RequestIdr => "request_idr",
        }
    }

    pub fn parse(text: &str) -> Option<MessageType> {
        MessageType::ALL.iter().copied().find(|t| t.as_str() == text)
    }

    /// Whether `from` may send this type. `ice`, `stop` and `error` go both ways.
    pub fn allowed_from(self, from: Peer) -> bool {
        match self {
            MessageType::Ice | MessageType::Stop | MessageType::Error => true,
            MessageType::Caps
            | MessageType::Configured
            | MessageType::Offer
            | MessageType::Pong
            | MessageType::FrameTime => from == Peer::Phone,
            MessageType::Select
            | MessageType::Answer
            | MessageType::Ping
            | MessageType::Health
            | MessageType::RequestIdr => from == Peer::Pc,
        }
    }
}

impl fmt::Display for MessageType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// SDP text. `Debug` prints only the length.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Sdp(pub String);

impl fmt::Debug for Sdp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sdp(<{} bytes>)", self.0.len())
    }
}

/// One ICE candidate attribute value (`candidate:...`). `Debug` prints only the length.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CandidateLine(pub String);

impl fmt::Debug for CandidateLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CandidateLine(<{} bytes>)", self.0.len())
    }
}

/// The `ice` message payload: one local candidate of the sender.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IceCandidate {
    pub candidate: CandidateLine,
    #[serde(default)]
    pub sdp_mid: Option<String>,
    #[serde(default)]
    pub sdp_mline_index: Option<u32>,
}

/// The `frame_time` message payload: capture timing of one encoded picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameTime {
    pub ssrc: u32,
    /// 90 kHz RTP timestamp of the picture.
    pub rtp_timestamp: u32,
    pub capture_seq: u64,
    /// Camera2 `SENSOR_TIMESTAMP` (first-row exposure start).
    #[serde(with = "ns")]
    pub sensor_ns: i64,
    /// Exposure of this capture. `None` when unknown.
    #[serde(default, with = "ns_opt")]
    pub exposure_ns: Option<i64>,
    #[serde(with = "ns")]
    pub encoder_output_ns: i64,
    /// Clock quality: only `Realtime` maps to the host clock.
    pub timebase: SensorTimebase,
}

/// The `health` message payload: receiver statistics.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Health {
    /// Cumulative RTP packets lost.
    pub lost_packets: u64,
    #[serde(with = "ns")]
    pub jitter_ns: i64,
    #[serde(with = "ns")]
    pub decode_queue_age_ns: i64,
    /// Decoded frames per second delivered to the latest-frame slot.
    pub delivered_fps: f64,
}

/// The type-specific part of a message. Serialized with its `type` tag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Body {
    Caps(PhoneCaps),
    Select(ModeRequest),
    Configured(ConfiguredStream),
    Offer {
        sdp: Sdp,
    },
    Answer {
        sdp: Sdp,
    },
    Ice(IceCandidate),
    Stop {
        reason: String,
    },
    Error {
        code: String,
        reason: String,
    },
    Ping {
        #[serde(with = "ns")]
        host_send_ns: i64,
    },
    Pong {
        #[serde(with = "ns")]
        host_send_ns: i64,
        #[serde(with = "ns")]
        phone_receive_ns: i64,
        #[serde(with = "ns")]
        phone_reply_ns: i64,
    },
    FrameTime(FrameTime),
    Health(Health),
    RequestIdr,
}

impl Body {
    pub fn kind(&self) -> MessageType {
        match self {
            Body::Caps(_) => MessageType::Caps,
            Body::Select(_) => MessageType::Select,
            Body::Configured(_) => MessageType::Configured,
            Body::Offer { .. } => MessageType::Offer,
            Body::Answer { .. } => MessageType::Answer,
            Body::Ice(_) => MessageType::Ice,
            Body::Stop { .. } => MessageType::Stop,
            Body::Error { .. } => MessageType::Error,
            Body::Ping { .. } => MessageType::Ping,
            Body::Pong { .. } => MessageType::Pong,
            Body::FrameTime(_) => MessageType::FrameTime,
            Body::Health(_) => MessageType::Health,
            Body::RequestIdr => MessageType::RequestIdr,
        }
    }
}

/// One session message. `v` is implied: `encode` writes `PROTOCOL_VERSION`.
#[derive(Clone, Debug, PartialEq)]
pub struct Envelope {
    pub session: String,
    pub generation: Generation,
    /// Per sender and session, strictly increasing.
    pub seq: u64,
    pub body: Body,
}

/// Why a message was refused. `Display` never echoes message content, so it is
/// safe to log and to send back as an `error` reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtoError {
    TooLarge {
        bytes: usize,
    },
    Malformed,
    UnsupportedVersion,
    UnknownType,
    /// A header field (`v`, `type`, `session`, `generation`, `seq`) or payload value is missing or invalid.
    InvalidField(&'static str),
    /// The type's own fields did not parse.
    InvalidBody(MessageType),
    FieldTooLarge(&'static str),
    WrongDirection(MessageType),
    SeqNotIncreasing,
    FutureGeneration,
}

impl ProtoError {
    /// Machine-readable code for the `error` message.
    pub fn code(&self) -> &'static str {
        match self {
            ProtoError::TooLarge { .. } => "too_large",
            ProtoError::Malformed => "malformed",
            ProtoError::UnsupportedVersion => "unsupported_version",
            ProtoError::UnknownType => "unknown_type",
            ProtoError::InvalidField(_) => "invalid_field",
            ProtoError::InvalidBody(_) => "invalid_body",
            ProtoError::FieldTooLarge(_) => "field_too_large",
            ProtoError::WrongDirection(_) => "wrong_direction",
            ProtoError::SeqNotIncreasing => "seq_not_increasing",
            ProtoError::FutureGeneration => "future_generation",
        }
    }

    /// The `error` message body to send back to the peer.
    pub fn to_body(self) -> Body {
        Body::Error { code: self.code().to_string(), reason: self.to_string() }
    }
}

impl fmt::Display for ProtoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProtoError::TooLarge { bytes } => {
                write!(f, "message of {bytes} bytes exceeds the {MAX_MESSAGE_BYTES} byte limit")
            }
            ProtoError::Malformed => f.write_str("message is not a JSON object"),
            ProtoError::UnsupportedVersion => {
                write!(f, "unsupported protocol version; this host speaks v{PROTOCOL_VERSION}")
            }
            ProtoError::UnknownType => f.write_str("unknown message type"),
            ProtoError::InvalidField(name) => write!(f, "field `{name}` is missing or invalid"),
            ProtoError::InvalidBody(t) => write!(f, "`{t}` fields are missing or malformed"),
            ProtoError::FieldTooLarge(name) => write!(f, "field `{name}` exceeds its size or length limit"),
            ProtoError::WrongDirection(t) => write!(f, "`{t}` is not accepted from this peer"),
            ProtoError::SeqNotIncreasing => f.write_str("seq did not increase (replay or reorder)"),
            ProtoError::FutureGeneration => f.write_str("generation is newer than the last select"),
        }
    }
}

impl std::error::Error for ProtoError {}

/// Serializes one message, enforcing every size bound.
pub fn encode(env: &Envelope) -> Result<String, ProtoError> {
    validate(env)?;
    let Value::Object(mut map) =
        serde_json::to_value(&env.body).map_err(|_| ProtoError::InvalidBody(env.body.kind()))?
    else {
        return Err(ProtoError::InvalidBody(env.body.kind()));
    };
    map.insert("v".into(), Value::from(PROTOCOL_VERSION));
    map.insert("session".into(), Value::from(env.session.clone()));
    map.insert("generation".into(), Value::from(env.generation.0));
    map.insert("seq".into(), Value::from(env.seq));
    let text = Value::Object(map).to_string();
    if text.len() > MAX_MESSAGE_BYTES {
        return Err(ProtoError::TooLarge { bytes: text.len() });
    }
    Ok(text)
}

/// Parses one message. The size is checked before parsing and the version before
/// anything else is interpreted. Does not check direction: see `decode_from`.
pub fn decode(text: &str) -> Result<Envelope, ProtoError> {
    if text.len() > MAX_MESSAGE_BYTES {
        return Err(ProtoError::TooLarge { bytes: text.len() });
    }
    let Ok(Value::Object(mut map)) = serde_json::from_str::<Value>(text) else {
        return Err(ProtoError::Malformed);
    };
    let v = map.get("v").and_then(Value::as_u64).ok_or(ProtoError::InvalidField("v"))?;
    if v != PROTOCOL_VERSION {
        return Err(ProtoError::UnsupportedVersion);
    }
    let kind = map.get("type").and_then(Value::as_str).ok_or(ProtoError::InvalidField("type"))?;
    let kind = MessageType::parse(kind).ok_or(ProtoError::UnknownType)?;
    let session = take_string(&mut map, "session")?;
    let generation = Generation(take_u64(&mut map, "generation")?);
    let seq = take_u64(&mut map, "seq")?;
    map.remove("v");
    let body: Body = serde_json::from_value(Value::Object(map)).map_err(|_| ProtoError::InvalidBody(kind))?;
    let env = Envelope { session, generation, seq, body };
    validate(&env)?;
    Ok(env)
}

/// `decode` plus the direction check: a type `from` may not send is refused.
pub fn decode_from(text: &str, from: Peer) -> Result<Envelope, ProtoError> {
    let env = decode(text)?;
    let kind = env.body.kind();
    if !kind.allowed_from(from) {
        return Err(ProtoError::WrongDirection(kind));
    }
    Ok(env)
}

fn take_string(map: &mut Map<String, Value>, name: &'static str) -> Result<String, ProtoError> {
    match map.remove(name) {
        Some(Value::String(s)) => Ok(s),
        _ => Err(ProtoError::InvalidField(name)),
    }
}

fn take_u64(map: &mut Map<String, Value>, name: &'static str) -> Result<u64, ProtoError> {
    map.remove(name).and_then(|v| v.as_u64()).ok_or(ProtoError::InvalidField(name))
}

fn check_len(name: &'static str, text: &str, max: usize) -> Result<(), ProtoError> {
    if text.len() > max {
        return Err(ProtoError::FieldTooLarge(name));
    }
    Ok(())
}

fn check_list<T>(name: &'static str, list: &[T]) -> Result<(), ProtoError> {
    if list.len() > MAX_LIST_LEN {
        return Err(ProtoError::FieldTooLarge(name));
    }
    Ok(())
}

fn check_caps(caps: &PhoneCaps) -> Result<(), ProtoError> {
    check_len("capability_revision", &caps.capability_revision, MAX_NAME_BYTES)?;
    check_list("lenses", &caps.lenses)?;
    check_list("encoders", &caps.encoders)?;
    for lens in &caps.lenses {
        check_len("id", &lens.id, MAX_NAME_BYTES)?;
        check_list("focal_lengths_mm", &lens.focal_lengths_mm)?;
        check_list("ae_fps_ranges", &lens.ae_fps_ranges)?;
        check_list("modes", &lens.modes)?;
        check_list("high_speed", &lens.high_speed)?;
    }
    for encoder in &caps.encoders {
        check_len("name", &encoder.name, MAX_NAME_BYTES)?;
        check_list("sizes", &encoder.sizes)?;
    }
    Ok(())
}

fn validate(env: &Envelope) -> Result<(), ProtoError> {
    if env.session.is_empty() {
        return Err(ProtoError::InvalidField("session"));
    }
    check_len("session", &env.session, MAX_SESSION_ID_BYTES)?;
    match &env.body {
        Body::Caps(caps) => check_caps(caps),
        Body::Select(mode) => check_len("lens_id", &mode.lens_id, MAX_NAME_BYTES),
        Body::Configured(c) => {
            check_len("lens_id", &c.lens_id, MAX_NAME_BYTES)?;
            check_len("encoder", &c.encoder, MAX_NAME_BYTES)
        }
        Body::Offer { sdp } | Body::Answer { sdp } => check_len("sdp", &sdp.0, MAX_SDP_BYTES),
        Body::Ice(c) => {
            check_len("candidate", &c.candidate.0, MAX_CANDIDATE_BYTES)?;
            match &c.sdp_mid {
                Some(mid) => check_len("sdp_mid", mid, MAX_MID_BYTES),
                None => Ok(()),
            }
        }
        Body::Stop { reason } => check_len("reason", reason, MAX_REASON_BYTES),
        Body::Error { code, reason } => {
            check_len("code", code, MAX_CODE_BYTES)?;
            check_len("reason", reason, MAX_REASON_BYTES)
        }
        Body::Health(h) => {
            if h.delivered_fps.is_finite() && h.delivered_fps >= 0.0 {
                Ok(())
            } else {
                Err(ProtoError::InvalidField("delivered_fps"))
            }
        }
        Body::Ping { .. } | Body::Pong { .. } | Body::FrameTime(_) | Body::RequestIdr => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VECTORS: &str = include_str!("proto_vectors.json");
    const SDP_TEXT: &str = "v=0\r\no=- 4611 2 IN IP4 192.168.1.20\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\n\
                            a=rtpmap:102 H264/90000\r\na=fingerprint:sha-256 AB:CD\r\n";
    const CANDIDATE_TEXT: &str = "candidate:842163049 1 udp 2122260223 192.168.1.20 50432 typ host";

    fn envelope(body: Body) -> Envelope {
        Envelope { session: "s-1".into(), generation: Generation(3), seq: 7, body }
    }

    fn vectors() -> Map<String, Value> {
        match serde_json::from_str(VECTORS).unwrap() {
            Value::Object(map) => map,
            _ => panic!("vector file must be an object"),
        }
    }

    #[test]
    fn golden_vectors_cover_every_type_and_round_trip() {
        let vectors = vectors();
        assert_eq!(vectors.len(), MessageType::ALL.len());
        for kind in MessageType::ALL {
            let example = vectors.get(kind.as_str()).unwrap_or_else(|| panic!("no vector for {kind}"));
            let env = decode(&example.to_string()).unwrap_or_else(|e| panic!("{kind}: {e}"));
            assert_eq!(env.body.kind(), kind);
            let again: Value = serde_json::from_str(&encode(&env).unwrap()).unwrap();
            assert_eq!(&again, example, "{kind} did not round-trip");
        }
    }

    #[test]
    fn nanoseconds_are_decimal_strings_on_the_wire() {
        let env = envelope(Body::Ping { host_send_ns: 1_234_567_890_123 });
        let value: Value = serde_json::from_str(&encode(&env).unwrap()).unwrap();
        assert_eq!(value["host_send_ns"], Value::from("1234567890123"));
        assert_eq!(value["v"], Value::from(PROTOCOL_VERSION));
        assert_eq!(value["type"], Value::from("ping"));
    }

    #[test]
    fn unknown_version_is_refused_with_a_useful_error() {
        let err =
            decode(r#"{"v":2,"type":"no_such_type","session":"s","generation":0,"seq":1}"#).unwrap_err();
        assert_eq!(err, ProtoError::UnsupportedVersion, "version is checked before the type");
        let Body::Error { code, reason } = err.to_body() else { panic!("not an error body") };
        assert_eq!(code, "unsupported_version");
        assert!(reason.contains("v1"));
        assert_eq!(decode(r#"{"type":"ping"}"#).unwrap_err(), ProtoError::InvalidField("v"));
    }

    #[test]
    fn unknown_type_is_refused_with_a_useful_error() {
        let err =
            decode(r#"{"v":1,"type":"secret_payload","session":"s","generation":0,"seq":1}"#).unwrap_err();
        assert_eq!(err, ProtoError::UnknownType);
        let Body::Error { code, reason } = err.to_body() else { panic!("not an error body") };
        assert_eq!(code, "unknown_type");
        assert!(!reason.contains("secret_payload"));
    }

    #[test]
    fn oversize_message_is_rejected_before_parsing() {
        // Not JSON at all: a parse attempt would report Malformed instead.
        let text = "x".repeat(MAX_MESSAGE_BYTES + 1);
        assert_eq!(decode(&text).unwrap_err(), ProtoError::TooLarge { bytes: MAX_MESSAGE_BYTES + 1 });
    }

    #[test]
    fn oversize_fields_and_lists_are_rejected() {
        let big = envelope(Body::Offer { sdp: Sdp("a".repeat(MAX_SDP_BYTES + 1)) });
        assert_eq!(encode(&big).unwrap_err(), ProtoError::FieldTooLarge("sdp"));
        let mut caps: Value = vectors()["caps"].clone();
        let lens = caps["lenses"][0].clone();
        caps["lenses"] = Value::Array(vec![lens; MAX_LIST_LEN + 1]);
        assert_eq!(decode(&caps.to_string()).unwrap_err(), ProtoError::FieldTooLarge("lenses"));
    }

    #[test]
    fn malformed_body_error_does_not_echo_content() {
        let text = r#"{"v":1,"type":"ping","session":"s","generation":0,"seq":1,"host_send_ns":"leak-me"}"#;
        let err = decode(text).unwrap_err();
        assert_eq!(err, ProtoError::InvalidBody(MessageType::Ping));
        assert!(!err.to_string().contains("leak-me"));
        assert!(!format!("{err:?}").contains("leak-me"));
        assert_eq!(decode("not json").unwrap_err(), ProtoError::Malformed);
    }

    #[test]
    fn wrong_direction_is_rejected() {
        let select = vectors()["select"].to_string();
        assert_eq!(
            decode_from(&select, Peer::Phone).unwrap_err(),
            ProtoError::WrongDirection(MessageType::Select)
        );
        assert!(decode_from(&select, Peer::Pc).is_ok());
        let offer = vectors()["offer"].to_string();
        assert_eq!(
            decode_from(&offer, Peer::Pc).unwrap_err(),
            ProtoError::WrongDirection(MessageType::Offer)
        );
        for kind in [MessageType::Ice, MessageType::Stop, MessageType::Error] {
            assert!(kind.allowed_from(Peer::Phone) && kind.allowed_from(Peer::Pc));
        }
    }

    #[test]
    fn debug_output_hides_sdp_and_candidate_text() {
        let ice = IceCandidate {
            candidate: CandidateLine(CANDIDATE_TEXT.into()),
            sdp_mid: Some("0".into()),
            sdp_mline_index: Some(0),
        };
        for body in [
            Body::Offer { sdp: Sdp(SDP_TEXT.into()) },
            Body::Answer { sdp: Sdp(SDP_TEXT.into()) },
            Body::Ice(ice),
        ] {
            let shown = format!("{:?}", envelope(body));
            for secret in
                ["192.168", "typ host", "candidate:842", "50432", "v=0", "H264", "fingerprint", "AB:CD"]
            {
                assert!(!shown.contains(secret), "Debug leaked {secret:?}: {shown}");
            }
        }
        assert_eq!(format!("{:?}", Sdp("abc".into())), "Sdp(<3 bytes>)");
    }

    #[test]
    fn header_fields_are_required() {
        for missing in ["session", "generation", "seq"] {
            let mut value = vectors()["request_idr"].clone();
            value.as_object_mut().unwrap().remove(missing);
            assert!(
                matches!(decode(&value.to_string()), Err(ProtoError::InvalidField(name)) if name == missing)
            );
        }
    }
}
