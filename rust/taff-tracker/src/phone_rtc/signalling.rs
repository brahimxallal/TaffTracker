//! Local WSS signalling, self-signed TLS identity, and device-bound QR pairing
//! for `phone-rtc` (docs/ANDROID-CAMERA-DESIGN.md, "Pairing contract").
//!
//! No external STUN/TURN or cloud endpoints. No addresses, invite tokens, device
//! credentials, certificate fingerprints, SDP, ICE candidates, or secrets are
//! ever emitted by `Debug`, `Display`, or errors.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs::File;
use std::io::{self, ErrorKind, Read as _, Write as _};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Context as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;
use mio::{Events, Interest, Poll, Token, Waker};
use rcgen::{
    date_time_ymd, BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, KeyPair,
    KeyUsagePurpose, PKCS_ECDSA_P256_SHA256,
};
use ring::signature::{UnparsedPublicKey, ECDSA_P256_SHA256_ASN1};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tungstenite::handshake::HandshakeError;
use tungstenite::http::StatusCode;
use tungstenite::protocol::WebSocketConfig;
use tungstenite::{Error as WsError, Message, WebSocket};

use super::private_file::write_private_file;
use super::proto::{MAX_MESSAGE_BYTES, PROTOCOL_VERSION};
use super::session::{check_candidate, LanPolicy};
use super::types::ns;
use crate::clock::now_ns;

/// Maximum UTF-8 size of a QR pairing payload JSON document.
pub const MAX_QR_PAYLOAD_BYTES: usize = 1024;
/// Maximum UTF-8 size of a pre-authentication handshake JSON frame.
pub const MAX_HANDSHAKE_MESSAGE_BYTES: usize = 4096;
/// Maximum UTF-8 size of a persisted pairing store JSON document.
pub const MAX_STORE_BYTES: usize = 32 * 1024;
/// Maximum size of the persisted TLS identity JSON document.
pub const MAX_IDENTITY_BYTES: usize = 8 * 1024;
/// Maximum length of a `device_id` or `session_id` in bytes.
pub const MAX_DEVICE_ID_BYTES: usize = 64;
/// Maximum number of paired devices held in `PairingStore`.
pub const MAX_PAIRED_DEVICES: usize = 32;
/// Maximum number of concurrent pending operator approval requests.
pub const MAX_PENDING: usize = 8;
/// Maximum number of remembered revoked device IDs.
pub const MAX_REVOKED_DEVICES: usize = 64;
/// Maximum number of concurrent WSS connections accepted by `SignallingServer`.
pub const MAX_CONNECTIONS: usize = 4;
/// Maximum concurrent unauthenticated connections (leaves at least 1 slot free).
pub const MAX_UNAUTH_CONNECTIONS: usize = MAX_CONNECTIONS - 1;
/// Maximum concurrent unauthenticated handshakes allowed per source IPv4.
pub const MAX_UNAUTH_PER_IP: usize = 1;
/// Maximum invitation TTL (10 minutes).
pub const MAX_INVITE_TTL_NS: i64 = 10 * 60 * 1_000_000_000;
/// Maximum time allowed for TLS upgrade, WS upgrade, and `pair_request`.
pub const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
/// Maximum time a connection waits for operator approval while `pending`.
pub const APPROVAL_TIMEOUT: Duration = Duration::from_secs(60);
/// Poll interval for nonblocking listener accept, `stop`, and revocation checks.
pub const POLL_INTERVAL: Duration = Duration::from_millis(25);
/// Short sleep during nonblocking TLS/WS handshake polling.
const IO_POLL_STEP: Duration = Duration::from_millis(5);
/// Backoff when rejecting disallowed peers or hitting connection capacity.
const REJECT_BACKOFF: Duration = Duration::from_millis(10);
/// Cap outgoing frames drained per session loop tick so reads/revocation stay prompt.
const MAX_OUT_DRAIN_PER_TICK: usize = 16;
/// Per-session bounded channel capacity (messages).
pub const SESSION_QUEUE_CAPACITY: usize = 64;
/// How long the host may leave a full session queue untouched before the session ends.
pub const QUEUE_FULL_TIMEOUT: Duration = Duration::from_secs(2);
/// How long the last message of the host may take to reach the phone.
pub const FAREWELL_TIMEOUT: Duration = Duration::from_millis(500);
/// Domain separation prefix for pairing ECDSA-P256-SHA256 signatures.
pub const PAIRING_DOMAIN: &[u8] = b"taff-rtc-pair-v1\0";
/// Length of an uncompressed SEC1 P-256 public key (`0x04 || X || Y`).
pub const PUBLIC_KEY_SEC1_LEN: usize = 65;
/// Maximum accepted DER-encoded ECDSA P-256 signature length in bytes.
pub const MAX_SIGNATURE_BYTES: usize = 96;
/// Length of SHA-256 digests, server certificate pins, invites, and challenges.
pub const HASH_LEN: usize = 32;
/// Random byte length used to generate fresh session IDs (22-char base64url).
const SESSION_ID_RANDOM_LEN: usize = 16;
/// Maximum number of resolved approval decisions buffered for waiting sockets.
const MAX_RESOLVED_DECISIONS: usize = MAX_PENDING * 4;
/// Exact WebSocket endpoint path for signalling (no query string allowed).
pub const WS_PATH: &str = "/rtc";
/// Seconds per UTC day for certificate validity bounding.
const SECS_PER_DAY: i64 = 86_400;
/// Certificate validity window in days past generation (10 years). The phone checks only the
/// pinned hash, so an expiry would add nothing but a forced re-pairing.
const CERT_VALIDITY_DAYS: i64 = 3_652;
/// iOS Safari (Apple HT210176) rejects leaf certificates valid for more than 398 days.
const WEB_CERT_VALIDITY_DAYS: i64 = 365;
/// Maximum HTTP header size accepted when distinguishing browser GET requests from WSS upgrades.
const MAX_HTTP_HEAD_BYTES: usize = 8192;
/// Concurrent unauthenticated connections per LAN IP allowed in browser web-UI mode
/// (browsers open parallel GET /, /favicon.ico, POST /rtc/send, GET /rtc/poll keep-alive sockets).
const WEB_MAX_UNAUTH_PER_IP: usize = 8;
/// Long-poll wait for outbound signalling messages over HTTPS fetch.
/// Kept short (15 ms) so iOS Safari HTTP/1.1 connection pools never stall concurrent `/rtc/imu` POSTs.
const WEB_POLL_TIMEOUT: Duration = Duration::from_millis(15);
/// Idle keep-alive timeout for browser HTTPS connections.
const WEB_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(15);
/// Version of the persisted TLS identity JSON document.
const IDENTITY_FILE_VERSION: u64 = 1;
/// Version of the CA-backed browser TLS identity JSON document.
const WEB_IDENTITY_FILE_VERSION: u64 = 2;

/// Current wall-clock time as Unix nanoseconds (saturating to `i64::MAX`).
pub fn unix_now_ns() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos().min(i64::MAX as u128) as i64
}

/// Constant-time byte-slice equality backed by `ring::constant_time`.
/// (`subtle` is not a direct dep; ring 0.17.14 deprecates this internal helper.)
#[allow(deprecated)]
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    ring::constant_time::verify_slices_are_equal(a, b).is_ok()
}

/// Computes SHA-256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> [u8; HASH_LEN] {
    Sha256::digest(bytes).into()
}

/// Short operator-facing fingerprint: first 8 bytes of SHA-256(public_key) as lowercase hex.
pub fn key_fingerprint_short(public_key: &[u8; PUBLIC_KEY_SEC1_LEN]) -> String {
    let digest = sha256(public_key);
    let mut out = String::with_capacity(16);
    for byte in &digest[..8] {
        use fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Howard Hinnant civil-from-days conversion for UTC certificate validity dates.
fn civil_from_days(days_since_unix_epoch: i64) -> (i32, u8, u8) {
    let z = days_since_unix_epoch + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + i64::from(m <= 2)) as i32;
    (year, m as u8, d as u8)
}

fn random_bytes<const N: usize>() -> Result<[u8; N], PairingError> {
    let mut buf = [0u8; N];
    getrandom::getrandom(&mut buf).map_err(|_| PairingError::RandomFailure)?;
    Ok(buf)
}

fn decode_b64url_exact<const N: usize>(text: &str) -> Option<[u8; N]> {
    let bytes = URL_SAFE_NO_PAD.decode(text).ok()?;
    let array: [u8; N] = bytes.try_into().ok()?;
    if URL_SAFE_NO_PAD.encode(array) != text {
        return None;
    }
    Some(array)
}

fn decode_b64url_bounded(text: &str, max_len: usize) -> Option<Vec<u8>> {
    if text.is_empty() || text.len() > max_len.saturating_mul(2) {
        return None;
    }
    let bytes = URL_SAFE_NO_PAD.decode(text).ok()?;
    if bytes.is_empty() || bytes.len() > max_len {
        return None;
    }
    if URL_SAFE_NO_PAD.encode(&bytes) != text {
        return None;
    }
    Some(bytes)
}

fn is_valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_DEVICE_ID_BYTES
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn is_valid_sec1_p256_uncompressed(key: &[u8]) -> bool {
    key.len() == PUBLIC_KEY_SEC1_LEN && key[0] == 0x04
}

fn check_unicast_addr(addr: Ipv4Addr, port: u16) -> Result<(), PairingError> {
    if port == 0 || addr.is_unspecified() || addr.is_multicast() || addr.is_broadcast() {
        return Err(PairingError::InvalidAddress);
    }
    Ok(())
}

/// Checks whether `addr` is permitted by `policy` (reuses `session::check_candidate`).
pub(crate) fn check_policy_addr(addr: Ipv4Addr, policy: &LanPolicy) -> Result<(), PairingError> {
    let candidate = format!("candidate:1 1 udp 1 {addr} 1 typ host");
    check_candidate(&candidate, policy).map_err(|_| PairingError::InvalidAddress)
}

fn parse_ws_endpoint(endpoint: &str) -> Result<(Ipv4Addr, u16), PairingError> {
    let rest = endpoint.strip_prefix("wss://").ok_or(PairingError::InvalidEndpoint)?;
    let host_port = rest.strip_suffix(WS_PATH).ok_or(PairingError::InvalidEndpoint)?;
    if host_port.contains(['/', '?', '#', '@', '[', ']'])
        || host_port.bytes().any(|b| b.is_ascii_whitespace())
    {
        return Err(PairingError::InvalidEndpoint);
    }
    let (host, port_str) = host_port.split_once(':').ok_or(PairingError::InvalidEndpoint)?;
    let ip: Ipv4Addr = host.parse().map_err(|_| PairingError::InvalidEndpoint)?;
    if host != ip.to_string() {
        return Err(PairingError::InvalidEndpoint);
    }
    if port_str.is_empty() || port_str.starts_with('0') || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(PairingError::InvalidEndpoint);
    }
    let port: u16 = port_str.parse().map_err(|_| PairingError::InvalidEndpoint)?;
    if port == 0 {
        return Err(PairingError::InvalidEndpoint);
    }
    Ok((ip, port))
}

/// Redacted UDP-path diagnosis for operator UI. Never suggests public firewall rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UdpDiagnosis {
    Ok,
    CandidatesRejected,
    IceBlocked,
    NoMediaPackets,
}

impl UdpDiagnosis {
    pub fn is_blocked(self) -> bool {
        !matches!(self, UdpDiagnosis::Ok)
    }

    pub fn message(self) -> &'static str {
        match self {
            UdpDiagnosis::Ok => "direct UDP media path is active",
            UdpDiagnosis::CandidatesRejected => {
                "local ICE candidates were rejected by the LAN policy; verify both devices share the same local subnet or fall back to DroidCam"
            }
            UdpDiagnosis::IceBlocked => {
                "direct UDP connection failed; Wi-Fi AP isolation or the local firewall may be blocking peer UDP — verify same-LAN access or fall back to DroidCam"
            }
            UdpDiagnosis::NoMediaPackets => {
                "ICE connected but no RTP packets arrived; the local firewall or access point may be dropping UDP media — fall back to DroidCam"
            }
        }
    }
}

/// Classifies whether UDP media appears blocked without leaking addresses or secrets.
pub fn diagnose_udp_blocked(ice_connected: bool, rtp_packets: u64, rejected_candidates: u64) -> UdpDiagnosis {
    if !ice_connected {
        if rejected_candidates > 0 {
            UdpDiagnosis::CandidatesRejected
        } else {
            UdpDiagnosis::IceBlocked
        }
    } else if rtp_packets == 0 {
        UdpDiagnosis::NoMediaPackets
    } else {
        UdpDiagnosis::Ok
    }
}

/// Machine-readable pre-session failure codes sent on `pair_response`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasonCode {
    UnsupportedVersion,
    Malformed,
    SessionMismatch,
    InvalidPublicKey,
    InvalidSignature,
    MissingInvitation,
    InvalidInvitation,
    ExpiredInvitation,
    ReplayedInvitation,
    UnknownDevice,
    IdentityChanged,
    Revoked,
    Denied,
    TooManyDevices,
    TooManyPending,
}

impl ReasonCode {
    pub fn as_str(self) -> &'static str {
        match self {
            ReasonCode::UnsupportedVersion => "unsupported_version",
            ReasonCode::Malformed => "malformed",
            ReasonCode::SessionMismatch => "session_mismatch",
            ReasonCode::InvalidPublicKey => "invalid_public_key",
            ReasonCode::InvalidSignature => "invalid_signature",
            ReasonCode::MissingInvitation => "missing_invitation",
            ReasonCode::InvalidInvitation => "invalid_invitation",
            ReasonCode::ExpiredInvitation => "expired_invitation",
            ReasonCode::ReplayedInvitation => "replayed_invitation",
            ReasonCode::UnknownDevice => "unknown_device",
            ReasonCode::IdentityChanged => "identity_changed",
            ReasonCode::Revoked => "revoked",
            ReasonCode::Denied => "denied",
            ReasonCode::TooManyDevices => "too_many_devices",
            ReasonCode::TooManyPending => "too_many_pending",
        }
    }
}

/// Pairing validation and state errors. Never echoes inputs or secrets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairingError {
    TooLarge,
    Malformed,
    UnsupportedVersion,
    InvalidEndpoint,
    InvalidAddress,
    InvalidCertPin,
    InvalidInvitation,
    ExpiredInvitation,
    ReplayedInvitation,
    MissingInvitation,
    InvalidDeviceId,
    InvalidSessionId,
    SessionMismatch,
    InvalidPublicKey,
    InvalidSignature,
    UnknownDevice,
    Revoked,
    Denied,
    NotPending,
    ApprovalKeyMismatch,
    TooManyDevices,
    TooManyPending,
    TooManyRevoked,
    InvalidTtl,
    RandomFailure,
}

impl PairingError {
    pub fn reason_code(self) -> ReasonCode {
        match self {
            PairingError::UnsupportedVersion => ReasonCode::UnsupportedVersion,
            PairingError::SessionMismatch => ReasonCode::SessionMismatch,
            PairingError::InvalidPublicKey => ReasonCode::InvalidPublicKey,
            PairingError::InvalidSignature => ReasonCode::InvalidSignature,
            PairingError::MissingInvitation => ReasonCode::MissingInvitation,
            PairingError::InvalidInvitation => ReasonCode::InvalidInvitation,
            PairingError::ExpiredInvitation => ReasonCode::ExpiredInvitation,
            PairingError::ReplayedInvitation => ReasonCode::ReplayedInvitation,
            PairingError::UnknownDevice => ReasonCode::UnknownDevice,
            PairingError::Revoked => ReasonCode::Revoked,
            PairingError::Denied => ReasonCode::Denied,
            PairingError::TooManyDevices => ReasonCode::TooManyDevices,
            PairingError::TooManyPending => ReasonCode::TooManyPending,
            PairingError::TooLarge
            | PairingError::Malformed
            | PairingError::InvalidEndpoint
            | PairingError::InvalidAddress
            | PairingError::InvalidCertPin
            | PairingError::InvalidDeviceId
            | PairingError::InvalidSessionId
            | PairingError::NotPending
            | PairingError::ApprovalKeyMismatch
            | PairingError::TooManyRevoked
            | PairingError::InvalidTtl
            | PairingError::RandomFailure => ReasonCode::Malformed,
        }
    }
}

impl fmt::Display for PairingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            PairingError::TooLarge => "pairing payload exceeds size limit",
            PairingError::Malformed => "pairing payload is malformed",
            PairingError::UnsupportedVersion => "unsupported pairing protocol version",
            PairingError::InvalidEndpoint => "pairing endpoint must be wss://<ipv4>:<port>/rtc",
            PairingError::InvalidAddress => "pairing IPv4 address is refused by LAN policy",
            PairingError::InvalidCertPin => "certificate fingerprint must be 32-byte base64url",
            PairingError::InvalidInvitation => "invitation token is invalid",
            PairingError::ExpiredInvitation => "invitation token has expired",
            PairingError::ReplayedInvitation => "invitation token was already used",
            PairingError::MissingInvitation => "invitation token is required for new pairing",
            PairingError::InvalidDeviceId => "device ID is invalid",
            PairingError::InvalidSessionId => "session ID is invalid",
            PairingError::SessionMismatch => "session ID does not match active challenge",
            PairingError::InvalidPublicKey => "public key must be 65-byte uncompressed SEC1 P-256",
            PairingError::InvalidSignature => "device signature verification failed",
            PairingError::UnknownDevice => "device is not paired",
            PairingError::Revoked => "device has been revoked",
            PairingError::Denied => "pairing request denied",
            PairingError::NotPending => "no matching pending approval request",
            PairingError::ApprovalKeyMismatch => "approval key fingerprint does not match pending request",
            PairingError::TooManyDevices => "paired device limit reached",
            PairingError::TooManyPending => "pending approval limit reached",
            PairingError::TooManyRevoked => "revoked device list limit reached",
            PairingError::InvalidTtl => "invitation TTL must be positive and within limit",
            PairingError::RandomFailure => "cryptographic RNG failed",
        })
    }
}

impl std::error::Error for PairingError {}

/// Errors raised by `ServerIdentity` or `SignallingServer`. Never echoes IPs or secrets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignallingError {
    InvalidBindAddress,
    CertGenerationFailed,
    TlsConfigFailed,
    BindFailed,
    SpawnFailed,
    IdentityTooLarge,
    IdentityMalformed,
    IdentityUnsupportedVersion,
    IdentityKeyMismatch,
}

impl fmt::Display for SignallingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            SignallingError::InvalidBindAddress => "signalling bind address refused by LAN policy",
            SignallingError::CertGenerationFailed => "failed to generate self-signed TLS identity",
            SignallingError::TlsConfigFailed => "failed to configure rustls TLS server",
            SignallingError::BindFailed => "failed to bind local signalling listener",
            SignallingError::SpawnFailed => "failed to start signalling listener thread",
            SignallingError::IdentityTooLarge => "TLS identity exceeds the size limit",
            SignallingError::IdentityMalformed => "TLS identity is malformed",
            SignallingError::IdentityUnsupportedVersion => "unsupported TLS identity version",
            SignallingError::IdentityKeyMismatch => "TLS identity key does not belong to its certificate",
        })
    }
}

impl std::error::Error for SignallingError {}

/// QR pairing payload exchanged out-of-band. `Debug` and `Display` redact all
/// sensitive fields (endpoint IP, certificate pin, and invite token).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QrPayload {
    pub v: u64,
    pub ws_endpoint: String,
    pub cert_sha256: String,
    pub invite: String,
    #[serde(with = "ns")]
    pub expires_at_ns: i64,
}

impl fmt::Debug for QrPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QrPayload")
            .field("v", &self.v)
            .field("ws_endpoint", &"<redacted>")
            .field("cert_sha256", &"<redacted>")
            .field("invite", &"<redacted>")
            .field("expires_at_ns", &self.expires_at_ns)
            .finish()
    }
}

impl fmt::Display for QrPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "QrPayload(v={}, expires_at_ns={})", self.v, self.expires_at_ns)
    }
}

impl QrPayload {
    pub fn new(
        addr: Ipv4Addr,
        port: u16,
        cert_sha256: &[u8; HASH_LEN],
        invite: &[u8; HASH_LEN],
        expires_at_ns: i64,
    ) -> Result<Self, PairingError> {
        check_unicast_addr(addr, port)?;
        Ok(Self {
            v: PROTOCOL_VERSION,
            ws_endpoint: format!("wss://{addr}:{port}{WS_PATH}"),
            cert_sha256: URL_SAFE_NO_PAD.encode(cert_sha256),
            invite: URL_SAFE_NO_PAD.encode(invite),
            expires_at_ns,
        })
    }

    pub fn parse_cert_sha256(&self) -> Result<[u8; HASH_LEN], PairingError> {
        decode_b64url_exact::<HASH_LEN>(&self.cert_sha256).ok_or(PairingError::InvalidCertPin)
    }

    pub fn parse_invite(&self) -> Result<[u8; HASH_LEN], PairingError> {
        decode_b64url_exact::<HASH_LEN>(&self.invite).ok_or(PairingError::InvalidInvitation)
    }

    pub fn encode(&self) -> Result<String, PairingError> {
        if self.v != PROTOCOL_VERSION {
            return Err(PairingError::UnsupportedVersion);
        }
        let (addr, port) = parse_ws_endpoint(&self.ws_endpoint)?;
        check_unicast_addr(addr, port)?;
        self.parse_cert_sha256()?;
        self.parse_invite()?;
        let json = serde_json::to_string(self).map_err(|_| PairingError::Malformed)?;
        if json.len() > MAX_QR_PAYLOAD_BYTES {
            return Err(PairingError::TooLarge);
        }
        Ok(json)
    }

    pub fn decode(text: &str, policy: &LanPolicy) -> Result<Self, PairingError> {
        if text.len() > MAX_QR_PAYLOAD_BYTES {
            return Err(PairingError::TooLarge);
        }
        let value: Value = serde_json::from_str(text).map_err(|_| PairingError::Malformed)?;
        let Some(v) = value.get("v").and_then(Value::as_u64) else {
            return Err(PairingError::Malformed);
        };
        if v != PROTOCOL_VERSION {
            return Err(PairingError::UnsupportedVersion);
        }
        let payload: Self = serde_json::from_value(value).map_err(|_| PairingError::Malformed)?;
        let (addr, port) = parse_ws_endpoint(&payload.ws_endpoint)?;
        check_unicast_addr(addr, port)?;
        check_policy_addr(addr, policy)?;
        payload.parse_cert_sha256()?;
        payload.parse_invite()?;
        Ok(payload)
    }
}

/// Builds the exact domain-separated message signed by the phone's P-256 key:
/// `b"taff-rtc-pair-v1\0" || cert_sha256[32] || session_len(u16 BE) || session || challenge[32] || device_len(u16 BE) || device_id`.
pub fn build_pairing_signing_message(
    cert_sha256: &[u8; HASH_LEN],
    session_id: &str,
    challenge: &[u8; HASH_LEN],
    device_id: &str,
) -> Result<Vec<u8>, PairingError> {
    if !is_valid_id(session_id) {
        return Err(PairingError::InvalidSessionId);
    }
    if !is_valid_id(device_id) {
        return Err(PairingError::InvalidDeviceId);
    }
    let s_bytes = session_id.as_bytes();
    let d_bytes = device_id.as_bytes();
    let total = PAIRING_DOMAIN.len() + HASH_LEN + 2 + s_bytes.len() + HASH_LEN + 2 + d_bytes.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(PAIRING_DOMAIN);
    out.extend_from_slice(cert_sha256);
    out.extend_from_slice(&(s_bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(s_bytes);
    out.extend_from_slice(challenge);
    out.extend_from_slice(&(d_bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(d_bytes);
    Ok(out)
}

/// Pre-session pairing response status.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairStatus {
    Accepted,
    Pending,
    Denied,
}

/// Server -> phone challenge message. `Debug` redacts the session and challenge.
#[derive(Clone, PartialEq, Eq)]
pub struct PairChallenge {
    pub session: String,
    pub challenge: String,
}

impl fmt::Debug for PairChallenge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairChallenge")
            .field("session", &"<redacted>")
            .field("challenge", &"<redacted>")
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PairChallengeWire {
    v: u64,
    #[serde(rename = "type")]
    msg_type: String,
    session: String,
    challenge: String,
}

impl PairChallenge {
    pub fn from_raw(session: String, challenge: &[u8; HASH_LEN]) -> Result<Self, PairingError> {
        if !is_valid_id(&session) {
            return Err(PairingError::InvalidSessionId);
        }
        Ok(Self { session, challenge: URL_SAFE_NO_PAD.encode(challenge) })
    }

    pub fn encode(&self) -> Result<String, PairingError> {
        if !is_valid_id(&self.session) {
            return Err(PairingError::InvalidSessionId);
        }
        decode_b64url_exact::<HASH_LEN>(&self.challenge).ok_or(PairingError::Malformed)?;
        let wire = PairChallengeWire {
            v: PROTOCOL_VERSION,
            msg_type: "pair_challenge".to_string(),
            session: self.session.clone(),
            challenge: self.challenge.clone(),
        };
        let json = serde_json::to_string(&wire).map_err(|_| PairingError::Malformed)?;
        if json.len() > MAX_HANDSHAKE_MESSAGE_BYTES {
            return Err(PairingError::TooLarge);
        }
        Ok(json)
    }

    pub fn decode(text: &str) -> Result<Self, PairingError> {
        let value = parse_handshake_v1(text)?;
        let wire: PairChallengeWire = serde_json::from_value(value).map_err(|_| PairingError::Malformed)?;
        if wire.msg_type != "pair_challenge" {
            return Err(PairingError::Malformed);
        }
        if !is_valid_id(&wire.session) {
            return Err(PairingError::InvalidSessionId);
        }
        decode_b64url_exact::<HASH_LEN>(&wire.challenge).ok_or(PairingError::Malformed)?;
        Ok(Self { session: wire.session, challenge: wire.challenge })
    }
}

/// Phone -> server pairing request. `Debug` redacts all sensitive fields.
#[derive(Clone, PartialEq, Eq)]
pub struct PairRequest {
    pub session: String,
    pub device_id: String,
    pub public_key: String,
    pub signature: String,
    pub invite: Option<String>,
}

impl fmt::Debug for PairRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairRequest")
            .field("session", &"<redacted>")
            .field("device_id", &"<redacted>")
            .field("public_key", &"<redacted>")
            .field("signature", &"<redacted>")
            .field("has_invite", &self.invite.is_some())
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PairRequestWire {
    v: u64,
    #[serde(rename = "type")]
    msg_type: String,
    session: String,
    device_id: String,
    public_key: String,
    signature: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    invite: Option<String>,
}

impl PairRequest {
    pub fn encode(&self) -> Result<String, PairingError> {
        if !is_valid_id(&self.session) {
            return Err(PairingError::InvalidSessionId);
        }
        if !is_valid_id(&self.device_id) {
            return Err(PairingError::InvalidDeviceId);
        }
        let wire = PairRequestWire {
            v: PROTOCOL_VERSION,
            msg_type: "pair_request".to_string(),
            session: self.session.clone(),
            device_id: self.device_id.clone(),
            public_key: self.public_key.clone(),
            signature: self.signature.clone(),
            invite: self.invite.clone(),
        };
        let json = serde_json::to_string(&wire).map_err(|_| PairingError::Malformed)?;
        if json.len() > MAX_HANDSHAKE_MESSAGE_BYTES {
            return Err(PairingError::TooLarge);
        }
        Ok(json)
    }

    pub fn decode(text: &str) -> Result<Self, PairingError> {
        let value = parse_handshake_v1(text)?;
        let wire: PairRequestWire = serde_json::from_value(value).map_err(|_| PairingError::Malformed)?;
        if wire.msg_type != "pair_request" {
            return Err(PairingError::Malformed);
        }
        if !is_valid_id(&wire.session) {
            return Err(PairingError::InvalidSessionId);
        }
        if !is_valid_id(&wire.device_id) {
            return Err(PairingError::InvalidDeviceId);
        }
        Ok(Self {
            session: wire.session,
            device_id: wire.device_id,
            public_key: wire.public_key,
            signature: wire.signature,
            invite: wire.invite,
        })
    }
}

/// Server -> phone pairing response. `Debug` redacts the session identifier.
#[derive(Clone, PartialEq, Eq)]
pub struct PairResponse {
    pub session: String,
    pub status: PairStatus,
    pub reason_code: Option<ReasonCode>,
}

impl fmt::Debug for PairResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairResponse")
            .field("session", &"<redacted>")
            .field("status", &self.status)
            .field("reason_code", &self.reason_code)
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PairResponseWire {
    v: u64,
    #[serde(rename = "type")]
    msg_type: String,
    session: String,
    status: PairStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reason_code: Option<ReasonCode>,
}

impl PairResponse {
    pub fn accepted(session: String) -> Self {
        Self { session, status: PairStatus::Accepted, reason_code: None }
    }

    pub fn pending(session: String, reason_code: Option<ReasonCode>) -> Self {
        Self { session, status: PairStatus::Pending, reason_code }
    }

    pub fn denied(session: String, reason_code: ReasonCode) -> Self {
        Self { session, status: PairStatus::Denied, reason_code: Some(reason_code) }
    }

    pub fn encode(&self) -> Result<String, PairingError> {
        if !is_valid_id(&self.session) {
            return Err(PairingError::InvalidSessionId);
        }
        let wire = PairResponseWire {
            v: PROTOCOL_VERSION,
            msg_type: "pair_response".to_string(),
            session: self.session.clone(),
            status: self.status,
            reason_code: self.reason_code,
        };
        let json = serde_json::to_string(&wire).map_err(|_| PairingError::Malformed)?;
        if json.len() > MAX_HANDSHAKE_MESSAGE_BYTES {
            return Err(PairingError::TooLarge);
        }
        Ok(json)
    }

    pub fn decode(text: &str) -> Result<Self, PairingError> {
        let value = parse_handshake_v1(text)?;
        let wire: PairResponseWire = serde_json::from_value(value).map_err(|_| PairingError::Malformed)?;
        if wire.msg_type != "pair_response" {
            return Err(PairingError::Malformed);
        }
        if !is_valid_id(&wire.session) {
            return Err(PairingError::InvalidSessionId);
        }
        Ok(Self { session: wire.session, status: wire.status, reason_code: wire.reason_code })
    }
}

fn parse_handshake_v1(text: &str) -> Result<Value, PairingError> {
    if text.len() > MAX_HANDSHAKE_MESSAGE_BYTES {
        return Err(PairingError::TooLarge);
    }
    let value: Value = serde_json::from_str(text).map_err(|_| PairingError::Malformed)?;
    let Some(v) = value.get("v").and_then(Value::as_u64) else {
        return Err(PairingError::Malformed);
    };
    if v != PROTOCOL_VERSION {
        return Err(PairingError::UnsupportedVersion);
    }
    Ok(value)
}

/// Stored single-use invitation state (hash only — raw token is never persisted).
#[derive(Clone, PartialEq, Eq)]
pub struct Invitation {
    token_hash: [u8; HASH_LEN],
    pub expires_at_ns: i64,
    expires_at: Instant,
    pub used: bool,
}

impl fmt::Debug for Invitation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Invitation")
            .field("token_hash", &"<redacted>")
            .field("expires_at_ns", &self.expires_at_ns)
            .field("used", &self.used)
            .finish()
    }
}

/// Newly issued raw invitation token returned once to build a QR payload.
#[derive(Clone, PartialEq, Eq)]
pub struct IssuedInvitation {
    token: [u8; HASH_LEN],
    pub expires_at_ns: i64,
}

impl fmt::Debug for IssuedInvitation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IssuedInvitation")
            .field("token", &"<redacted>")
            .field("expires_at_ns", &self.expires_at_ns)
            .finish()
    }
}

impl IssuedInvitation {
    pub fn token(&self) -> &[u8; HASH_LEN] {
        &self.token
    }

    pub fn token_b64(&self) -> String {
        URL_SAFE_NO_PAD.encode(self.token)
    }

    pub fn to_qr_payload(
        &self,
        addr: Ipv4Addr,
        port: u16,
        cert_sha256: &[u8; HASH_LEN],
    ) -> Result<QrPayload, PairingError> {
        QrPayload::new(addr, port, cert_sha256, &self.token, self.expires_at_ns)
    }
}

/// Paired device record bound to its uncompressed 65-byte SEC1 P-256 public key.
#[derive(Clone, PartialEq, Eq)]
pub struct PairedDevice {
    pub device_id: String,
    public_key: [u8; PUBLIC_KEY_SEC1_LEN],
    pub paired_at_ns: i64,
    pub last_seen_ns: i64,
}

impl PairedDevice {
    pub fn public_key(&self) -> &[u8; PUBLIC_KEY_SEC1_LEN] {
        &self.public_key
    }

    pub fn key_fingerprint_short(&self) -> String {
        key_fingerprint_short(&self.public_key)
    }
}

impl fmt::Debug for PairedDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairedDevice")
            .field("device_id", &"<redacted>")
            .field("public_key", &"<redacted>")
            .field("paired_at_ns", &self.paired_at_ns)
            .field("last_seen_ns", &self.last_seen_ns)
            .finish()
    }
}

impl fmt::Display for PairedDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PairedDevice(<redacted>)")
    }
}

/// Operator approval prompt for a new device, revoked re-pair, or changed identity key.
#[derive(Clone, PartialEq, Eq)]
pub struct ApprovalRequest {
    pub device_id: String,
    pub key_fingerprint_short: String,
    pub is_identity_change: bool,
    pub was_revoked: bool,
}

impl fmt::Debug for ApprovalRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApprovalRequest")
            .field("device_id", &"<redacted>")
            .field("key_fingerprint_short", &"<redacted>")
            .field("is_identity_change", &self.is_identity_change)
            .field("was_revoked", &self.was_revoked)
            .finish()
    }
}

/// Outcome of verifying a `PairRequest` against `PairingState`.
#[derive(Clone, PartialEq, Eq)]
pub enum PairOutcome {
    AcceptedReturning { device_id: String },
    PendingApproval(ApprovalRequest),
    IdentityChanged(ApprovalRequest),
}

impl fmt::Debug for PairOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PairOutcome::AcceptedReturning { .. } => {
                f.debug_struct("PairOutcome::AcceptedReturning").field("device_id", &"<redacted>").finish()
            }
            PairOutcome::PendingApproval(req) => {
                f.debug_tuple("PairOutcome::PendingApproval").field(req).finish()
            }
            PairOutcome::IdentityChanged(req) => {
                f.debug_tuple("PairOutcome::IdentityChanged").field(req).finish()
            }
        }
    }
}

/// Resolution status observed by a waiting connection while `pending`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingResolution {
    Pending,
    Approved,
    Denied,
}

#[derive(Clone)]
struct PendingEntry {
    request: ApprovalRequest,
    public_key: [u8; PUBLIC_KEY_SEC1_LEN],
    expires_at: Instant,
}

/// Bounded JSON-serializable store of paired and revoked device identities.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct PairingStore {
    devices: BTreeMap<String, PairedDevice>,
    revoked: BTreeSet<String>,
}

impl fmt::Debug for PairingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairingStore")
            .field("devices", &self.devices.len())
            .field("revoked", &self.revoked.len())
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PairedDeviceWire {
    device_id: String,
    public_key: String,
    #[serde(with = "ns")]
    paired_at_ns: i64,
    #[serde(with = "ns")]
    last_seen_ns: i64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PairingStoreWire {
    v: u64,
    devices: BTreeMap<String, PairedDeviceWire>,
    revoked: Vec<String>,
}

impl PairingStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn devices(&self) -> &BTreeMap<String, PairedDevice> {
        &self.devices
    }

    pub fn revoked(&self) -> &BTreeSet<String> {
        &self.revoked
    }

    pub fn to_json(&self) -> Result<String, PairingError> {
        if self.devices.len() > MAX_PAIRED_DEVICES {
            return Err(PairingError::TooManyDevices);
        }
        if self.revoked.len() > MAX_REVOKED_DEVICES {
            return Err(PairingError::TooManyRevoked);
        }
        let mut devices = BTreeMap::new();
        for (id, dev) in &self.devices {
            devices.insert(
                id.clone(),
                PairedDeviceWire {
                    device_id: dev.device_id.clone(),
                    public_key: URL_SAFE_NO_PAD.encode(dev.public_key),
                    paired_at_ns: dev.paired_at_ns,
                    last_seen_ns: dev.last_seen_ns,
                },
            );
        }
        let wire = PairingStoreWire {
            v: PROTOCOL_VERSION,
            devices,
            revoked: self.revoked.iter().cloned().collect(),
        };
        let json = serde_json::to_string(&wire).map_err(|_| PairingError::Malformed)?;
        if json.len() > MAX_STORE_BYTES {
            return Err(PairingError::TooLarge);
        }
        Ok(json)
    }

    pub fn from_json(text: &str) -> Result<Self, PairingError> {
        if text.len() > MAX_STORE_BYTES {
            return Err(PairingError::TooLarge);
        }
        let value: Value = serde_json::from_str(text).map_err(|_| PairingError::Malformed)?;
        let Some(v) = value.get("v").and_then(Value::as_u64) else {
            return Err(PairingError::Malformed);
        };
        if v != PROTOCOL_VERSION {
            return Err(PairingError::UnsupportedVersion);
        }
        let wire: PairingStoreWire = serde_json::from_value(value).map_err(|_| PairingError::Malformed)?;
        if wire.devices.len() > MAX_PAIRED_DEVICES {
            return Err(PairingError::TooManyDevices);
        }
        if wire.revoked.len() > MAX_REVOKED_DEVICES {
            return Err(PairingError::TooManyRevoked);
        }
        let mut revoked = BTreeSet::new();
        for id in wire.revoked {
            if !is_valid_id(&id) {
                return Err(PairingError::InvalidDeviceId);
            }
            revoked.insert(id);
        }
        let mut devices = BTreeMap::new();
        for (key, dev) in wire.devices {
            if !is_valid_id(&key) || key != dev.device_id || revoked.contains(&key) {
                return Err(PairingError::InvalidDeviceId);
            }
            let public_key = decode_b64url_exact::<PUBLIC_KEY_SEC1_LEN>(&dev.public_key)
                .filter(|k| is_valid_sec1_p256_uncompressed(k))
                .ok_or(PairingError::InvalidPublicKey)?;
            devices.insert(
                key,
                PairedDevice {
                    device_id: dev.device_id,
                    public_key,
                    paired_at_ns: dev.paired_at_ns,
                    last_seen_ns: dev.last_seen_ns,
                },
            );
        }
        Ok(Self { devices, revoked })
    }
}

/// Pure pairing state machine enforcing single-use invitations, device-bound
/// ECDSA P-256 credentials, explicit operator approval, identity-change alerts,
/// revocation, and bounded storage.
pub struct PairingState {
    cert_sha256: [u8; HASH_LEN],
    invitation: Option<Invitation>,
    store: PairingStore,
    /// Pending requests keyed by connection `session_id` so disconnect only cancels its own request.
    pending: BTreeMap<String, PendingEntry>,
    /// Resolved approval decisions keyed by `session_id` for waiting sockets.
    resolved: VecDeque<(String, PendingResolution)>,
    /// At most one active authenticated session per `device_id` (`device_id -> session_id`).
    active_sessions: BTreeMap<String, String>,
}

impl fmt::Debug for PairingState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairingState")
            .field("cert_sha256", &"<redacted>")
            .field("has_invitation", &self.invitation.is_some())
            .field("store", &self.store)
            .field("pending", &self.pending.len())
            .field("active_sessions", &self.active_sessions.len())
            .finish()
    }
}

impl PairingState {
    pub fn new(cert_sha256: [u8; HASH_LEN]) -> Self {
        Self::with_store(cert_sha256, PairingStore::new())
    }

    pub fn with_store(cert_sha256: [u8; HASH_LEN], store: PairingStore) -> Self {
        Self {
            cert_sha256,
            invitation: None,
            store,
            pending: BTreeMap::new(),
            resolved: VecDeque::new(),
            active_sessions: BTreeMap::new(),
        }
    }

    pub fn cert_sha256(&self) -> &[u8; HASH_LEN] {
        &self.cert_sha256
    }

    pub fn store(&self) -> &PairingStore {
        &self.store
    }

    pub fn invitation(&self) -> Option<&Invitation> {
        self.invitation.as_ref()
    }

    pub fn device_count(&self) -> usize {
        self.store.devices.len()
    }

    pub fn is_revoked(&self, device_id: &str) -> bool {
        self.store.revoked.contains(device_id)
    }

    pub fn pending_approvals(&mut self) -> Vec<ApprovalRequest> {
        self.purge_expired_pending(Instant::now());
        self.pending.values().map(|e| e.request.clone()).collect()
    }

    pub fn purge_expired_pending(&mut self, now: Instant) {
        let expired: Vec<String> =
            self.pending.iter().filter(|(_, e)| now >= e.expires_at).map(|(sid, _)| sid.clone()).collect();
        for sid in expired {
            self.pending.remove(&sid);
        }
    }

    /// Generates a fresh CSPRNG single-use invitation and invalidates any previous one.
    pub fn issue_invitation(&mut self, now_ns: i64, ttl_ns: i64) -> Result<IssuedInvitation, PairingError> {
        if ttl_ns <= 0 || ttl_ns > MAX_INVITE_TTL_NS {
            return Err(PairingError::InvalidTtl);
        }
        let expires_at_ns = now_ns.checked_add(ttl_ns).ok_or(PairingError::InvalidTtl)?;
        let expires_at = Instant::now() + Duration::from_nanos(ttl_ns as u64);
        let token = random_bytes::<HASH_LEN>()?;
        let token_hash = sha256(&token);
        self.invitation = Some(Invitation { token_hash, expires_at_ns, expires_at, used: false });
        Ok(IssuedInvitation { token, expires_at_ns })
    }

    /// Issues a fresh QR payload with the same certificate pin and invalidates any old invite.
    pub fn on_ip_change(
        &mut self,
        new_addr: Ipv4Addr,
        port: u16,
        now_ns: i64,
        ttl_ns: i64,
    ) -> Result<QrPayload, PairingError> {
        check_unicast_addr(new_addr, port)?;
        let issued = self.issue_invitation(now_ns, ttl_ns)?;
        issued.to_qr_payload(new_addr, port, &self.cert_sha256)
    }

    /// Verifies a `PairRequest` signature, device key, invite freshness/replay, and approval state.
    ///
    /// Without `invite`, only already-paired non-revoked devices with matching keys succeed;
    /// unknown, revoked, and mismatched-key attempts all return generic `PairingError::Denied`.
    /// `IdentityChanged` requires a valid unused unexpired `invite`.
    pub fn verify_pair_request(
        &mut self,
        expected_session: &str,
        challenge: &[u8; HASH_LEN],
        req: &PairRequest,
        now_ns: i64,
    ) -> Result<PairOutcome, PairingError> {
        self.verify_pair_request_with_ttl(expected_session, challenge, req, now_ns, APPROVAL_TIMEOUT)
    }

    fn verify_pair_request_with_ttl(
        &mut self,
        expected_session: &str,
        challenge: &[u8; HASH_LEN],
        req: &PairRequest,
        now_ns: i64,
        pending_ttl: Duration,
    ) -> Result<PairOutcome, PairingError> {
        let now_mono = Instant::now();
        self.purge_expired_pending(now_mono);

        if !is_valid_id(expected_session) {
            return Err(PairingError::InvalidSessionId);
        }
        if !ct_eq(req.session.as_bytes(), expected_session.as_bytes()) {
            return Err(PairingError::SessionMismatch);
        }
        if !is_valid_id(&req.device_id) {
            return Err(PairingError::InvalidDeviceId);
        }
        let public_key = decode_b64url_exact::<PUBLIC_KEY_SEC1_LEN>(&req.public_key)
            .filter(|k| is_valid_sec1_p256_uncompressed(k))
            .ok_or(PairingError::InvalidPublicKey)?;
        let signature = decode_b64url_bounded(&req.signature, MAX_SIGNATURE_BYTES)
            .ok_or(PairingError::InvalidSignature)?;
        let msg =
            build_pairing_signing_message(&self.cert_sha256, expected_session, challenge, &req.device_id)?;
        UnparsedPublicKey::new(&ECDSA_P256_SHA256_ASN1, &public_key)
            .verify(&msg, &signature)
            .map_err(|_| PairingError::InvalidSignature)?;

        let Some(invite_b64) = req.invite.as_deref() else {
            // Invite-less attempts never reveal whether the device is unknown, revoked, or key-changed.
            let is_matching_active = !self.store.revoked.contains(&req.device_id)
                && self.store.devices.get(&req.device_id).is_some_and(|d| ct_eq(&d.public_key, &public_key));
            if is_matching_active {
                if let Some(existing) = self.store.devices.get_mut(&req.device_id) {
                    existing.last_seen_ns = now_ns;
                }
                return Ok(PairOutcome::AcceptedReturning { device_id: req.device_id.clone() });
            }
            return Err(PairingError::Denied);
        };

        let invite_bytes =
            decode_b64url_exact::<HASH_LEN>(invite_b64).ok_or(PairingError::InvalidInvitation)?;
        let presented_hash = sha256(&invite_bytes);
        let inv_check = {
            let inv = self.invitation.as_ref().ok_or(PairingError::InvalidInvitation)?;
            if !ct_eq(&inv.token_hash, &presented_hash) {
                return Err(PairingError::InvalidInvitation);
            }
            if inv.used {
                return Err(PairingError::ReplayedInvitation);
            }
            if now_ns >= inv.expires_at_ns || now_mono >= inv.expires_at {
                return Err(PairingError::ExpiredInvitation);
            }
            true
        };

        let existing_matches =
            self.store.devices.get(&req.device_id).map(|d| ct_eq(&d.public_key, &public_key));
        if existing_matches == Some(true) && !self.store.revoked.contains(&req.device_id) {
            if inv_check {
                if let Some(inv) = self.invitation.as_mut() {
                    inv.used = true;
                }
            }
            if let Some(existing) = self.store.devices.get_mut(&req.device_id) {
                existing.last_seen_ns = now_ns;
            }
            return Ok(PairOutcome::AcceptedReturning { device_id: req.device_id.clone() });
        }

        let is_identity_change = existing_matches == Some(false);
        let was_revoked = self.store.revoked.contains(&req.device_id);
        // Check device and pending capacity BEFORE burning the invitation.
        if existing_matches.is_none() && self.store.devices.len() >= MAX_PAIRED_DEVICES {
            return Err(PairingError::TooManyDevices);
        }
        if self.pending.contains_key(expected_session) || self.pending.len() >= MAX_PENDING {
            return Err(PairingError::TooManyPending);
        }

        // Capacity checks passed; burn the single-use invite before waiting on approval.
        if let Some(inv) = self.invitation.as_mut() {
            inv.used = true;
        }
        let request = ApprovalRequest {
            device_id: req.device_id.clone(),
            key_fingerprint_short: key_fingerprint_short(&public_key),
            is_identity_change,
            was_revoked,
        };
        self.pending.insert(
            expected_session.to_string(),
            PendingEntry { request: request.clone(), public_key, expires_at: now_mono + pending_ttl },
        );
        if is_identity_change {
            Ok(PairOutcome::IdentityChanged(request))
        } else {
            Ok(PairOutcome::PendingApproval(request))
        }
    }

    fn approve_inner(
        &mut self,
        device_id: &str,
        approve_key: &str,
        now_ns: i64,
        allow_revoked: bool,
    ) -> Result<(), PairingError> {
        self.purge_expired_pending(Instant::now());
        let Some(session_id) =
            self.pending.iter().find(|(_, e)| e.request.device_id == device_id).map(|(sid, _)| sid.clone())
        else {
            return Err(PairingError::NotPending);
        };
        let Some(entry) = self.pending.get(&session_id) else {
            return Err(PairingError::NotPending);
        };
        if !ct_eq(entry.request.key_fingerprint_short.as_bytes(), approve_key.as_bytes()) {
            return Err(PairingError::ApprovalKeyMismatch);
        }
        if !allow_revoked && (entry.request.was_revoked || self.store.revoked.contains(device_id)) {
            return Err(PairingError::Revoked);
        }
        if !self.store.devices.contains_key(device_id) && self.store.devices.len() >= MAX_PAIRED_DEVICES {
            return Err(PairingError::TooManyDevices);
        }
        let entry = self.pending.remove(&session_id).ok_or(PairingError::NotPending)?;
        let paired_at_ns = self.store.devices.get(device_id).map_or(now_ns, |d| d.paired_at_ns);
        if allow_revoked {
            self.store.revoked.remove(device_id);
        }
        self.store.devices.insert(
            device_id.to_string(),
            PairedDevice {
                device_id: device_id.to_string(),
                public_key: entry.public_key,
                paired_at_ns,
                last_seen_ns: now_ns,
            },
        );
        self.record_resolution(session_id, PendingResolution::Approved);
        // Any other pending sessions for the same device_id are explicitly denied.
        let others: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, e)| e.request.device_id == device_id)
            .map(|(sid, _)| sid.clone())
            .collect();
        for sid in others {
            self.pending.remove(&sid);
            self.record_resolution(sid, PendingResolution::Denied);
        }
        Ok(())
    }

    /// Approves a non-revoked pending pairing or identity-change request matching `approve_key`.
    /// Refuses revoked devices with `PairingError::Revoked`; use `approve_revoked` to opt in.
    pub fn approve(&mut self, device_id: &str, approve_key: &str, now_ns: i64) -> Result<(), PairingError> {
        self.approve_inner(device_id, approve_key, now_ns, false)
    }

    /// Explicitly approves re-pairing a previously revoked device whose fingerprint matches `approve_key`.
    pub fn approve_revoked(
        &mut self,
        device_id: &str,
        approve_key: &str,
        now_ns: i64,
    ) -> Result<(), PairingError> {
        self.approve_inner(device_id, approve_key, now_ns, true)
    }

    /// Explicitly denies and removes all pending pairing requests for `device_id`.
    pub fn deny(&mut self, device_id: &str) -> Result<(), PairingError> {
        self.purge_expired_pending(Instant::now());
        let matching: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, e)| e.request.device_id == device_id)
            .map(|(sid, _)| sid.clone())
            .collect();
        if matching.is_empty() {
            return Err(PairingError::NotPending);
        }
        for sid in matching {
            self.pending.remove(&sid);
            self.record_resolution(sid, PendingResolution::Denied);
        }
        Ok(())
    }

    fn record_resolution(&mut self, session_id: String, resolution: PendingResolution) {
        while self.resolved.len() >= MAX_RESOLVED_DECISIONS {
            self.resolved.pop_front();
        }
        self.resolved.push_back((session_id, resolution));
    }

    /// Checks whether the pending approval owned by `session_id` has resolved.
    pub fn take_resolution(&mut self, session_id: &str) -> PendingResolution {
        self.purge_expired_pending(Instant::now());
        if self.pending.contains_key(session_id) {
            return PendingResolution::Pending;
        }
        if let Some(pos) = self.resolved.iter().position(|(sid, _)| sid == session_id) {
            if let Some((_, res)) = self.resolved.remove(pos) {
                return res;
            }
        }
        PendingResolution::Denied
    }

    /// Clears only the pending request owned by `session_id`.
    pub fn clear_pending_for_session(&mut self, session_id: &str) {
        self.pending.remove(session_id);
        self.resolved.retain(|(sid, _)| sid != session_id);
    }

    /// Removes a paired device, terminates active/pending sessions, and records it as revoked.
    /// Returns `Err(PairingError::TooManyRevoked)` instead of silently dropping past `MAX_REVOKED_DEVICES`.
    pub fn revoke(&mut self, device_id: &str) -> Result<bool, PairingError> {
        if !is_valid_id(device_id) {
            return Err(PairingError::InvalidDeviceId);
        }
        if !self.store.revoked.contains(device_id) && self.store.revoked.len() >= MAX_REVOKED_DEVICES {
            return Err(PairingError::TooManyRevoked);
        }
        let removed_device = self.store.devices.remove(device_id).is_some();
        let pending_sids: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, e)| e.request.device_id == device_id)
            .map(|(sid, _)| sid.clone())
            .collect();
        let removed_pending = !pending_sids.is_empty();
        for sid in pending_sids {
            self.pending.remove(&sid);
            self.record_resolution(sid, PendingResolution::Denied);
        }
        self.active_sessions.remove(device_id);
        self.store.revoked.insert(device_id.to_string());
        Ok(removed_device || removed_pending)
    }

    /// Registers `session_id` as the sole active session for `device_id` if authorized.
    pub fn activate_session(
        &mut self,
        device_id: &str,
        session_id: &str,
        key: &[u8; PUBLIC_KEY_SEC1_LEN],
    ) -> bool {
        if self.store.revoked.contains(device_id) {
            return false;
        }
        if !self.store.devices.get(device_id).is_some_and(|d| ct_eq(&d.public_key, key)) {
            return false;
        }
        self.active_sessions.insert(device_id.to_string(), session_id.to_string());
        true
    }

    /// Removes `session_id` if it is still the active session for `device_id`.
    pub fn deactivate_session(&mut self, device_id: &str, session_id: &str) {
        if self.active_sessions.get(device_id).is_some_and(|sid| sid == session_id) {
            self.active_sessions.remove(device_id);
        }
    }

    /// Returns true only while `device_id` is paired with `key` and `session_id` is its active session.
    pub fn is_session_authorized(
        &self,
        device_id: &str,
        session_id: &str,
        key: &[u8; PUBLIC_KEY_SEC1_LEN],
    ) -> bool {
        if self.store.revoked.contains(device_id) {
            return false;
        }
        self.store.devices.get(device_id).is_some_and(|d| ct_eq(&d.public_key, key))
            && self.active_sessions.get(device_id).is_some_and(|sid| sid == session_id)
    }
}

/// `ring` is pinned for MSRV 1.82 and `x86_64-pc-windows-gnu` (no `aws-lc-rs`).
#[allow(deprecated)]
fn ring_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// On-disk form of `ServerIdentity`. It holds the private key, so it has no `Debug`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct IdentityWire {
    v: u64,
    cert_der: String,
    key_pkcs8: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WebCaWire {
    v: u64,
    not_before_day: i64,
    not_after_day: i64,
    cert_der: String,
    key_pkcs8: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WebIdentityWire {
    v: u64,
    lan_ip: String,
    expires_day: i64,
    cert_der: String,
    ca_cert_der: String,
    key_pkcs8: String,
}

fn build_local_ca_params(not_before_day: i64, not_after_day: i64) -> CertificateParams {
    let mut params = CertificateParams::default();
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    params.distinguished_name.push(DnType::CommonName, "TAFF Local Camera CA");
    params.distinguished_name.push(DnType::OrganizationName, "TAFF Tracker");
    let (y1, m1, d1) = civil_from_days(not_before_day);
    let (y2, m2, d2) = civil_from_days(not_after_day);
    params.not_before = date_time_ymd(y1, m1, d1);
    params.not_after = date_time_ymd(y2, m2, d2);
    params
}

fn generate_local_ca() -> Result<(rcgen::Certificate, KeyPair, Vec<u8>, i64, i64), SignallingError> {
    let ca_key =
        KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).map_err(|_| SignallingError::CertGenerationFailed)?;
    let today = (unix_now_ns() / (SECS_PER_DAY * 1_000_000_000)).max(0);
    let nb = today.saturating_sub(1);
    let na = today.saturating_add(CERT_VALIDITY_DAYS);
    let params = build_local_ca_params(nb, na);
    let ca_cert = params.self_signed(&ca_key).map_err(|_| SignallingError::CertGenerationFailed)?;
    let ca_der = ca_cert.der().to_vec();
    Ok((ca_cert, ca_key, ca_der, nb, na))
}

fn load_or_create_local_ca(
    ca_path: &Path,
    reset: bool,
) -> anyhow::Result<(rcgen::Certificate, KeyPair, Vec<u8>)> {
    let today = (unix_now_ns() / (SECS_PER_DAY * 1_000_000_000)).max(0);
    if !reset {
        if let Ok(f) = File::open(ca_path) {
            let mut raw = Vec::new();
            if f.take(MAX_IDENTITY_BYTES as u64 + 1).read_to_end(&mut raw).is_ok()
                && raw.len() <= MAX_IDENTITY_BYTES
            {
                if let Ok(wire) = serde_json::from_slice::<WebCaWire>(&raw) {
                    if wire.v == 1 && wire.not_after_day >= today + 30 {
                        if let (Some(cert_der), Some(key_pkcs8)) = (
                            decode_b64url_bounded(&wire.cert_der, MAX_IDENTITY_BYTES),
                            decode_b64url_bounded(&wire.key_pkcs8, MAX_IDENTITY_BYTES),
                        ) {
                            let pk = PrivatePkcs8KeyDer::from(key_pkcs8);
                            if let Ok(ca_key) = KeyPair::from_pkcs8_der_and_sign_algo(&pk, &PKCS_ECDSA_P256_SHA256)
                            {
                                let params = build_local_ca_params(wire.not_before_day, wire.not_after_day);
                                if let Ok(ca_cert) = params.self_signed(&ca_key) {
                                    return Ok((ca_cert, ca_key, cert_der));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let (ca_cert, ca_key, ca_der, nb, na) = generate_local_ca()?;
    let wire = WebCaWire {
        v: 1,
        not_before_day: nb,
        not_after_day: na,
        cert_der: URL_SAFE_NO_PAD.encode(&ca_der),
        key_pkcs8: URL_SAFE_NO_PAD.encode(ca_key.serialize_der()),
    };
    let json = serde_json::to_string(&wire).map_err(|_| SignallingError::IdentityMalformed)?;
    write_private_file(ca_path, json.as_bytes()).context("saving the TAFF local Root CA")?;
    Ok((ca_cert, ca_key, ca_der))
}

fn new_ca_signed_web_leaf(
    lan_ip: Ipv4Addr,
    ca_cert: &rcgen::Certificate,
    ca_key: &KeyPair,
) -> Result<(Vec<u8>, Vec<u8>, i64), SignallingError> {
    let leaf_key =
        KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).map_err(|_| SignallingError::CertGenerationFailed)?;
    let sans = vec!["taff-tracker.local".to_string(), "localhost".to_string(), lan_ip.to_string()];
    let mut params = CertificateParams::new(sans).map_err(|_| SignallingError::CertGenerationFailed)?;
    params.is_ca = IsCa::NoCa;
    params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    params.distinguished_name.push(DnType::CommonName, format!("TAFF Camera ({lan_ip})"));
    params.distinguished_name.push(DnType::OrganizationName, "TAFF Tracker");
    let today = (unix_now_ns() / (SECS_PER_DAY * 1_000_000_000)).max(0);
    let expires_day = today.saturating_add(WEB_CERT_VALIDITY_DAYS);
    let (y1, m1, d1) = civil_from_days(today.saturating_sub(1));
    let (y2, m2, d2) = civil_from_days(expires_day);
    params.not_before = date_time_ymd(y1, m1, d1);
    params.not_after = date_time_ymd(y2, m2, d2);
    let cert =
        params.signed_by(&leaf_key, ca_cert, ca_key).map_err(|_| SignallingError::CertGenerationFailed)?;
    Ok((cert.der().to_vec(), leaf_key.serialize_der(), expires_day))
}

/// Builds a standard Apple Configuration Profile (`.mobileconfig`) containing the local
/// Root CA DER certificate so iOS/iPadOS devices can install & trust it with one tap.
pub fn build_apple_mobileconfig(ca_der: &[u8]) -> Vec<u8> {
    let b64 = STANDARD.encode(ca_der);
    let mut wrapped = String::with_capacity(b64.len() + b64.len() / 64 + 8);
    for chunk in b64.as_bytes().chunks(64) {
        if let Ok(s) = std::str::from_utf8(chunk) {
            wrapped.push_str("\t\t\t\t");
            wrapped.push_str(s);
            wrapped.push('\n');
        }
    }
    let xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
         <plist version=\"1.0\">\n\
         <dict>\n\
         \t<key>PayloadContent</key>\n\
         \t<array>\n\
         \t\t<dict>\n\
         \t\t\t<key>PayloadCertificateFileName</key>\n\
         \t\t\t<string>TAFF-Local-CA.cer</string>\n\
         \t\t\t<key>PayloadContent</key>\n\
         \t\t\t<data>\n\
         {wrapped}\
         \t\t\t</data>\n\
         \t\t\t<key>PayloadDescription</key>\n\
         \t\t\t<string>Local LAN Root CA for TAFF Vision Tracker camera HTTPS (no cloud traffic).</string>\n\
         \t\t\t<key>PayloadDisplayName</key>\n\
         \t\t\t<string>TAFF Local Camera CA</string>\n\
         \t\t\t<key>PayloadIdentifier</key>\n\
         \t\t\t<string>local.taff.tracker.ca.root</string>\n\
         \t\t\t<key>PayloadType</key>\n\
         \t\t\t<string>com.apple.security.root</string>\n\
         \t\t\t<key>PayloadUUID</key>\n\
         \t\t\t<string>7A4F01CA-10CA-4E01-9A00-000000000001</string>\n\
         \t\t\t<key>PayloadVersion</key>\n\
         \t\t\t<integer>1</integer>\n\
         \t\t</dict>\n\
         \t</array>\n\
         \t<key>PayloadDescription</key>\n\
         \t<string>Removes HTTPS browser warnings when connecting any phone to your local TAFF PC on Wi-Fi.</string>\n\
         \t<key>PayloadDisplayName</key>\n\
         \t<string>TAFF Local Camera Trust</string>\n\
         \t<key>PayloadIdentifier</key>\n\
         \t<string>local.taff.tracker.profile</string>\n\
         \t<key>PayloadOrganization</key>\n\
         \t<string>TAFF Tracker (Local LAN)</string>\n\
         \t<key>PayloadRemovalDisallowed</key>\n\
         \t<false/>\n\
         \t<key>PayloadType</key>\n\
         \t<string>Configuration</string>\n\
         \t<key>PayloadUUID</key>\n\
         \t<string>7A4F01CA-10CA-4E01-9A00-000000000002</string>\n\
         \t<key>PayloadVersion</key>\n\
         \t<integer>1</integer>\n\
         </dict>\n\
         </plist>\n"
    );
    xml.into_bytes()
}

/// A fresh self-signed P-256 certificate (DER) and its private key (PKCS#8 DER).
fn new_self_signed_with(
    sans: Vec<String>,
    validity_days: i64,
) -> Result<(Vec<u8>, Vec<u8>, i64), SignallingError> {
    let key_pair =
        KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).map_err(|_| SignallingError::CertGenerationFailed)?;
    let mut params = CertificateParams::new(sans).map_err(|_| SignallingError::CertGenerationFailed)?;
    let today = (unix_now_ns() / (SECS_PER_DAY * 1_000_000_000)).max(0);
    let expires_day = today.saturating_add(validity_days);
    let (y1, m1, d1) = civil_from_days(today.saturating_sub(1));
    let (y2, m2, d2) = civil_from_days(expires_day);
    params.not_before = date_time_ymd(y1, m1, d1);
    params.not_after = date_time_ymd(y2, m2, d2);
    let cert = params.self_signed(&key_pair).map_err(|_| SignallingError::CertGenerationFailed)?;
    Ok((cert.der().to_vec(), key_pair.serialize_der(), expires_day))
}

fn new_self_signed() -> Result<(Vec<u8>, Vec<u8>), SignallingError> {
    let (cert, key, _) = new_self_signed_with(vec!["taff-tracker.local".to_string()], CERT_VALIDITY_DAYS)?;
    Ok((cert, key))
}

/// Self-signed or local-CA-signed ECDSA P-256 TLS identity generated locally for `SignallingServer`.
pub struct ServerIdentity {
    cert_der: Vec<u8>,
    ca_cert_der: Option<Vec<u8>>,
    cert_sha256: [u8; HASH_LEN],
    tls_config: Arc<ServerConfig>,
}

impl fmt::Debug for ServerIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServerIdentity")
            .field("cert_sha256", &"<redacted>")
            .field("der_len", &self.cert_der.len())
            .field("has_ca", &self.ca_cert_der.is_some())
            .finish()
    }
}

impl ServerIdentity {
    pub fn generate() -> Result<Self, SignallingError> {
        let (cert_der, key_pkcs8) = new_self_signed()?;
        Self::from_der(cert_der, key_pkcs8)
    }

    /// Generates an ephemeral CA-backed 365-day P-256 certificate whose SAN includes `lan_ip`.
    pub fn generate_for_web(lan_ip: Ipv4Addr) -> Result<Self, SignallingError> {
        let (ca_cert, ca_key, ca_der, _, _) = generate_local_ca()?;
        let (cert_der, key_pkcs8, _) = new_ca_signed_web_leaf(lan_ip, &ca_cert, &ca_key)?;
        Self::from_der_chain(cert_der, Some(ca_der), key_pkcs8)
    }

    /// Loads or creates the browser-mode TLS identity signed by a persistent local Root CA
    /// (`taff-local-ca.json` in the same directory). Once a phone trusts the local Root CA once,
    /// browser warnings disappear permanently across IP changes and 365-day leaf renewals.
    pub fn load_or_create_for_web(
        path: &Path,
        lan_ip: Ipv4Addr,
        reset: bool,
    ) -> anyhow::Result<(Self, bool)> {
        let today = (unix_now_ns() / (SECS_PER_DAY * 1_000_000_000)).max(0);
        if !reset {
            if let Ok(Some(identity)) = Self::read_web_file(path, lan_ip, today + 30) {
                return Ok((identity, false));
            }
        }
        let ca_path = path.with_file_name("taff-local-ca.json");
        let (ca_cert, ca_key, ca_der) = load_or_create_local_ca(&ca_path, reset)?;
        let (cert_der, key_pkcs8, expires_day) = new_ca_signed_web_leaf(lan_ip, &ca_cert, &ca_key)?;
        let wire = WebIdentityWire {
            v: WEB_IDENTITY_FILE_VERSION,
            lan_ip: lan_ip.to_string(),
            expires_day,
            cert_der: URL_SAFE_NO_PAD.encode(&cert_der),
            ca_cert_der: URL_SAFE_NO_PAD.encode(&ca_der),
            key_pkcs8: URL_SAFE_NO_PAD.encode(&key_pkcs8),
        };
        let identity = Self::from_der_chain(cert_der, Some(ca_der), key_pkcs8)?;
        let json = serde_json::to_string(&wire).map_err(|_| SignallingError::IdentityMalformed)?;
        write_private_file(path, json.as_bytes()).context("saving the web TLS identity")?;
        Ok((identity, true))
    }

    fn read_web_file(path: &Path, lan_ip: Ipv4Addr, min_expires_day: i64) -> anyhow::Result<Option<Self>> {
        let file = match File::open(path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            opened => opened?,
        };
        let mut raw = Vec::new();
        file.take(MAX_IDENTITY_BYTES as u64 + 1).read_to_end(&mut raw)?;
        if raw.len() > MAX_IDENTITY_BYTES {
            return Ok(None);
        }
        let Ok(wire) = serde_json::from_slice::<WebIdentityWire>(&raw) else {
            return Ok(None);
        };
        if wire.v != WEB_IDENTITY_FILE_VERSION
            || wire.lan_ip != lan_ip.to_string()
            || wire.expires_day < min_expires_day
        {
            return Ok(None);
        }
        let Some(cert_der) = decode_b64url_bounded(&wire.cert_der, MAX_IDENTITY_BYTES) else {
            return Ok(None);
        };
        let Some(ca_cert_der) = decode_b64url_bounded(&wire.ca_cert_der, MAX_IDENTITY_BYTES) else {
            return Ok(None);
        };
        let Some(key_pkcs8) = decode_b64url_bounded(&wire.key_pkcs8, MAX_IDENTITY_BYTES) else {
            return Ok(None);
        };
        Ok(Some(Self::from_der_chain(cert_der, Some(ca_cert_der), key_pkcs8)?))
    }

    /// Loads the identity kept at `path`, or creates it when the file is missing or `reset` is set.
    /// Returns true for a new identity. A bad file is never replaced without `reset`: to a paired
    /// phone a new certificate looks like an impostor.
    pub fn load_or_create(path: &Path, reset: bool) -> anyhow::Result<(Self, bool)> {
        if !reset {
            let kept = Self::read_file(path).with_context(|| {
                format!(
                    "TLS identity file {} was refused; --phone-rtc-reset-identity replaces it, and every paired phone must then scan a new QR code",
                    path.display()
                )
            })?;
            if let Some(identity) = kept {
                return Ok((identity, false));
            }
        }
        let (cert_der, key_pkcs8) = new_self_signed()?;
        let wire = IdentityWire {
            v: IDENTITY_FILE_VERSION,
            cert_der: URL_SAFE_NO_PAD.encode(&cert_der),
            key_pkcs8: URL_SAFE_NO_PAD.encode(&key_pkcs8),
        };
        let identity = Self::from_der(cert_der, key_pkcs8)?;
        let json = serde_json::to_string(&wire).map_err(|_| SignallingError::IdentityMalformed)?;
        write_private_file(path, json.as_bytes()).context("saving the TLS identity")?;
        Ok((identity, true))
    }

    /// `None` when the file does not exist.
    fn read_file(path: &Path) -> anyhow::Result<Option<Self>> {
        let file = match File::open(path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            opened => opened?,
        };
        let mut raw = Vec::new();
        file.take(MAX_IDENTITY_BYTES as u64 + 1).read_to_end(&mut raw)?;
        if raw.len() > MAX_IDENTITY_BYTES {
            return Err(SignallingError::IdentityTooLarge.into());
        }
        let malformed = SignallingError::IdentityMalformed;
        let value: Value = serde_json::from_slice(&raw).map_err(|_| malformed)?;
        if value.get("v").and_then(Value::as_u64).ok_or(malformed)? != IDENTITY_FILE_VERSION {
            return Err(SignallingError::IdentityUnsupportedVersion.into());
        }
        let wire: IdentityWire = serde_json::from_value(value).map_err(|_| malformed)?;
        let cert_der = decode_b64url_bounded(&wire.cert_der, MAX_IDENTITY_BYTES).ok_or(malformed)?;
        let key_pkcs8 = decode_b64url_bounded(&wire.key_pkcs8, MAX_IDENTITY_BYTES).ok_or(malformed)?;
        Ok(Some(Self::from_der(cert_der, key_pkcs8)?))
    }

    /// rustls refuses a key that does not belong to the certificate.
    fn from_der(cert_der: Vec<u8>, key_pkcs8: Vec<u8>) -> Result<Self, SignallingError> {
        Self::from_der_chain(cert_der, None, key_pkcs8)
    }

    fn from_der_chain(
        cert_der: Vec<u8>,
        ca_cert_der: Option<Vec<u8>>,
        key_pkcs8: Vec<u8>,
    ) -> Result<Self, SignallingError> {
        let cert_sha256 = sha256(&cert_der);
        let provider = ring_crypto_provider();
        let mut chain = vec![CertificateDer::from(cert_der.clone())];
        if let Some(ca) = &ca_cert_der {
            chain.push(CertificateDer::from(ca.clone()));
        }
        // TLS 1.2 stays enabled for Android API 26-27 compatibility; ring TLS 1.2 suites are AEAD+PFS only.
        let tls_config = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|_| SignallingError::TlsConfigFailed)?
            .with_no_client_auth()
            .with_single_cert(chain, PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_pkcs8)))
            .map_err(|e| match e {
                rustls::Error::InconsistentKeys(_) => SignallingError::IdentityKeyMismatch,
                _ => SignallingError::TlsConfigFailed,
            })?;
        Ok(Self { cert_der, ca_cert_der, cert_sha256, tls_config: Arc::new(tls_config) })
    }

    pub fn cert_der(&self) -> &[u8] {
        &self.cert_der
    }

    pub fn ca_cert_der(&self) -> Option<&[u8]> {
        self.ca_cert_der.as_deref()
    }

    pub fn cert_sha256(&self) -> &[u8; HASH_LEN] {
        &self.cert_sha256
    }

    pub fn cert_sha256_b64(&self) -> String {
        URL_SAFE_NO_PAD.encode(self.cert_sha256)
    }

    pub fn tls_config(&self) -> Arc<ServerConfig> {
        Arc::clone(&self.tls_config)
    }
}

/// An authenticated post-pairing WSS control channel.
pub struct AcceptedSession {
    pub session_id: String,
    pub device_id: String,
    /// Every message with the time at which it was read from the socket.
    pub rx: mpsc::Receiver<(i64, String)>,
    pub tx: SessionSender,
}

/// Outbound half of a session: a bounded queue that wakes the session loop.
pub struct SessionSender {
    queue: mpsc::SyncSender<String>,
    waker: Waker,
}

impl SessionSender {
    pub fn new(queue: mpsc::SyncSender<String>, waker: Waker) -> Self {
        Self { queue, waker }
    }

    /// Never blocks. An error means that the queue is full or the session has ended.
    pub fn try_send(&self, text: String) -> Result<(), mpsc::TrySendError<String>> {
        self.queue.try_send(text)?;
        // A failed wake only delays the message until the next `POLL_INTERVAL`.
        let _ = self.waker.wake();
        Ok(())
    }
}

impl fmt::Debug for AcceptedSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AcceptedSession")
            .field("session_id", &"<redacted>")
            .field("device_id", &"<redacted>")
            .finish()
    }
}

struct ConnectionBudget {
    total: usize,
    unauth_total: usize,
    max_unauth_per_ip: usize,
    per_ip_unauth: BTreeMap<Ipv4Addr, usize>,
    per_ip_total: BTreeMap<Ipv4Addr, usize>,
}

impl Default for ConnectionBudget {
    fn default() -> Self {
        Self::new(MAX_UNAUTH_PER_IP)
    }
}

impl ConnectionBudget {
    fn new(max_unauth_per_ip: usize) -> Self {
        Self {
            total: 0,
            unauth_total: 0,
            max_unauth_per_ip,
            per_ip_unauth: BTreeMap::new(),
            per_ip_total: BTreeMap::new(),
        }
    }

    fn try_acquire(&mut self, peer_ip: Ipv4Addr) -> bool {
        let max_total = if self.max_unauth_per_ip > MAX_UNAUTH_PER_IP {
            MAX_CONNECTIONS.max(self.max_unauth_per_ip + 4)
        } else {
            MAX_CONNECTIONS
        };
        let max_unauth = max_total.saturating_sub(1);
        if self.total >= max_total || self.unauth_total >= max_unauth {
            return false;
        }
        let ip_unauth = self.per_ip_unauth.get(&peer_ip).copied().unwrap_or(0);
        if ip_unauth >= self.max_unauth_per_ip {
            return false;
        }
        self.total += 1;
        self.unauth_total += 1;
        *self.per_ip_unauth.entry(peer_ip).or_insert(0) += 1;
        *self.per_ip_total.entry(peer_ip).or_insert(0) += 1;
        true
    }

    fn promote(&mut self, peer_ip: Ipv4Addr) {
        self.unauth_total = self.unauth_total.saturating_sub(1);
        dec_ip_count(&mut self.per_ip_unauth, peer_ip);
    }

    fn release(&mut self, peer_ip: Ipv4Addr, authenticated: bool) {
        self.total = self.total.saturating_sub(1);
        dec_ip_count(&mut self.per_ip_total, peer_ip);
        if !authenticated {
            self.unauth_total = self.unauth_total.saturating_sub(1);
            dec_ip_count(&mut self.per_ip_unauth, peer_ip);
        }
    }
}

fn dec_ip_count(map: &mut BTreeMap<Ipv4Addr, usize>, ip: Ipv4Addr) {
    if let Some(count) = map.get_mut(&ip) {
        if *count <= 1 {
            map.remove(&ip);
        } else {
            *count -= 1;
        }
    }
}

struct ConnGuard {
    budget: Arc<Mutex<ConnectionBudget>>,
    peer_ip: Ipv4Addr,
    authenticated: bool,
}

impl ConnGuard {
    fn try_acquire(budget: &Arc<Mutex<ConnectionBudget>>, peer_ip: Ipv4Addr) -> Option<Self> {
        let mut guard = budget.lock().ok()?;
        if !guard.try_acquire(peer_ip) {
            return None;
        }
        Some(Self { budget: Arc::clone(budget), peer_ip, authenticated: false })
    }

    fn promote_authenticated(&mut self) {
        if !self.authenticated {
            if let Ok(mut guard) = self.budget.lock() {
                guard.promote(self.peer_ip);
            }
            self.authenticated = true;
        }
    }
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.budget.lock() {
            guard.release(self.peer_ip, self.authenticated);
        }
    }
}

/// RAII guard that removes an unresolved `PendingEntry` on any early return or panic.
struct PendingGuard<'a> {
    pairing: &'a Arc<Mutex<PairingState>>,
    session_id: String,
    armed: bool,
}

impl<'a> PendingGuard<'a> {
    fn new(pairing: &'a Arc<Mutex<PairingState>>, session_id: String) -> Self {
        Self { pairing, session_id, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            if let Ok(mut guard) = self.pairing.lock() {
                guard.clear_pending_for_session(&self.session_id);
            }
        }
    }
}

/// Synchronous local WSS signalling server bound strictly to one allowed IPv4 interface.
pub struct SignallingServer {
    local_addr: SocketAddr,
    accepted_rx: mpsc::Receiver<AcceptedSession>,
    budget: Arc<Mutex<ConnectionBudget>>,
    stop: Arc<AtomicBool>,
    listener_thread: Option<JoinHandle<()>>,
}

impl SignallingServer {
    pub fn bind(
        addr: Ipv4Addr,
        port: u16,
        policy: LanPolicy,
        identity: ServerIdentity,
        pairing: Arc<Mutex<PairingState>>,
        stop: Arc<AtomicBool>,
    ) -> Result<Self, SignallingError> {
        Self::bind_inner(addr, port, policy, identity, pairing, stop, HANDSHAKE_TIMEOUT, None, None)
    }

    /// Binds on `addr:port` serving `web_html` on HTTPS `GET /` and WebSocket signalling on `WSS /rtc`.
    pub fn bind_with_web(
        addr: Ipv4Addr,
        port: u16,
        policy: LanPolicy,
        identity: ServerIdentity,
        pairing: Arc<Mutex<PairingState>>,
        stop: Arc<AtomicBool>,
        web_html: Arc<Vec<u8>>,
    ) -> Result<Self, SignallingError> {
        Self::bind_inner(addr, port, policy, identity, pairing, stop, HANDSHAKE_TIMEOUT, Some(web_html), None)
    }

    /// Binds on `addr:port` serving `web_html` plus the authenticated binary `POST /rtc/imu` telemetry path.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_with_web_and_imu(
        addr: Ipv4Addr,
        port: u16,
        policy: LanPolicy,
        identity: ServerIdentity,
        pairing: Arc<Mutex<PairingState>>,
        stop: Arc<AtomicBool>,
        web_html: Arc<Vec<u8>>,
        imu_tx: Option<mpsc::SyncSender<WebImuSample>>,
    ) -> Result<Self, SignallingError> {
        Self::bind_inner(
            addr,
            port,
            policy,
            identity,
            pairing,
            stop,
            HANDSHAKE_TIMEOUT,
            Some(web_html),
            imu_tx,
        )
    }

    fn bind_with_handshake_timeout(
        addr: Ipv4Addr,
        port: u16,
        policy: LanPolicy,
        identity: ServerIdentity,
        pairing: Arc<Mutex<PairingState>>,
        stop: Arc<AtomicBool>,
        handshake_timeout: Duration,
    ) -> Result<Self, SignallingError> {
        Self::bind_inner(addr, port, policy, identity, pairing, stop, handshake_timeout, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_inner(
        addr: Ipv4Addr,
        port: u16,
        policy: LanPolicy,
        identity: ServerIdentity,
        pairing: Arc<Mutex<PairingState>>,
        stop: Arc<AtomicBool>,
        handshake_timeout: Duration,
        web_html: Option<Arc<Vec<u8>>>,
        imu_tx: Option<mpsc::SyncSender<WebImuSample>>,
    ) -> Result<Self, SignallingError> {
        if addr.is_unspecified() || addr.is_multicast() || addr.is_broadcast() {
            return Err(SignallingError::InvalidBindAddress);
        }
        check_policy_addr(addr, &policy).map_err(|_| SignallingError::InvalidBindAddress)?;
        let listener =
            TcpListener::bind(SocketAddrV4::new(addr, port)).map_err(|_| SignallingError::BindFailed)?;
        listener.set_nonblocking(true).map_err(|_| SignallingError::BindFailed)?;
        let local_addr = listener.local_addr().map_err(|_| SignallingError::BindFailed)?;
        let (accepted_tx, accepted_rx) = mpsc::sync_channel(MAX_CONNECTIONS);
        let max_per_ip = if web_html.is_some() { WEB_MAX_UNAUTH_PER_IP } else { MAX_UNAUTH_PER_IP };
        let budget = Arc::new(Mutex::new(ConnectionBudget::new(max_per_ip)));
        let tls_config = identity.tls_config();
        let ca_cert_der = identity.ca_cert_der().map(|b| b.to_vec());
        let stop_clone = Arc::clone(&stop);
        let budget_clone = Arc::clone(&budget);

        let web_hub = web_html
            .as_ref()
            .map(|_| Arc::new(Mutex::new(WebSessionHub { imu_tx, ca_cert_der, ..Default::default() })));

        let listener_thread = thread::Builder::new()
            .name("phone-rtc-wss".to_string())
            .spawn(move || {
                run_accept_loop(
                    listener,
                    policy,
                    tls_config,
                    pairing,
                    stop_clone,
                    budget_clone,
                    accepted_tx,
                    handshake_timeout,
                    web_html,
                    web_hub,
                );
            })
            .map_err(|_| SignallingError::SpawnFailed)?;

        Ok(Self { local_addr, accepted_rx, budget, stop, listener_thread: Some(listener_thread) })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn local_port(&self) -> u16 {
        self.local_addr.port()
    }

    pub fn active_connections(&self) -> usize {
        self.budget.lock().map_or(0, |b| b.total)
    }

    pub fn try_accept(&self) -> Option<AcceptedSession> {
        self.accepted_rx.try_recv().ok()
    }

    pub fn accept_timeout(&self, timeout: Duration) -> Option<AcceptedSession> {
        self.accepted_rx.recv_timeout(timeout).ok()
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.listener_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for SignallingServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Spawns a LAN-only plain-HTTP trust helper on `addr:trust_port` so any phone can install
/// the persistent local `TAFF Local Camera CA` with ZERO scary HTTPS browser warning first,
/// then jump directly into `https://<addr>:<https_port>/?invite=...` with a green padlock forever.
pub fn spawn_trust_http_server(
    addr: Ipv4Addr,
    trust_port: u16,
    https_port: u16,
    policy: LanPolicy,
    ca_cert_der: Vec<u8>,
    invite_token: Option<String>,
    stop: Arc<AtomicBool>,
) -> Option<JoinHandle<()>> {
    if trust_port == 0 || check_policy_addr(addr, &policy).is_err() {
        return None;
    }
    let listener = TcpListener::bind(SocketAddrV4::new(addr, trust_port)).ok()?;
    listener.set_nonblocking(true).ok()?;
    let mobileconfig = Arc::new(build_apple_mobileconfig(&ca_cert_der));
    let ca_der = Arc::new(ca_cert_der);
    let cam_url = match invite_token {
        Some(inv) if !inv.is_empty() => format!("https://{addr}:{https_port}/?invite={inv}"),
        _ => format!("https://{addr}:{https_port}/"),
    };
    let page_html = Arc::new(
        format!(
            "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">\
             <meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">\
             <meta name=\"theme-color\" content=\"#0a0b0d\"><title>TAFF-01 TRUST SETUP</title>\
             <style>*{{box-sizing:border-box;margin:0;padding:0}}\
             body{{min-height:100dvh;background:#0a0b0d;color:#f4f5f7;font-family:system-ui,-apple-system,sans-serif;\
             display:flex;align-items:center;justify-content:center;padding:20px;-webkit-font-smoothing:antialiased}}\
             .card{{width:100%;max-width:440px;background:#111318;border:1px solid rgba(255,255,255,.14);padding:22px}}\
             .k{{font-family:ui-monospace,monospace;font-size:10px;letter-spacing:.14em;color:#8e95a3;text-transform:uppercase}}\
             h1{{font-size:20px;font-weight:700;letter-spacing:-.02em;margin:6px 0 10px}}\
             p{{font-size:13.5px;line-height:1.48;color:#c5cbd6;margin-bottom:14px}}\
             .btn{{display:block;width:100%;padding:14px 16px;text-align:center;text-decoration:none;font-weight:700;\
             font-size:13px;letter-spacing:.08em;text-transform:uppercase;border:1px solid transparent;margin-bottom:10px}}\
             .btn-p{{background:#f4f5f7;color:#0a0b0d}}\
             .btn-g{{background:#16a34a;color:#041108}}\
             .btn-s{{background:transparent;color:#f4f5f7;border-color:rgba(255,255,255,.22)}}\
             ol{{padding-left:18px;font-size:12.5px;line-height:1.55;color:#aeb6c4;margin:8px 0 16px}}\
             li{{margin-bottom:4px}}strong{{color:#f4f5f7}}\
             .sep{{height:1px;background:rgba(255,255,255,.1);margin:14px 0}}\
             </style></head><body><main class=\"card\">\
             <div class=\"k\">TAFF-01 // 1-TIME LAN CERTIFICATE</div>\
             <h1>REMOVE HTTPS WARNING FOREVER</h1>\
             <p>Install this local-only certificate once on your phone. Zero cloud traffic — removes the red browser warning permanently on Wi-Fi.</p>\
             <a id=\"dl\" class=\"btn btn-p\" href=\"/taff-ca.crt\">1. INSTALL TAFF TRUST CERTIFICATE</a>\
             <ol id=\"steps\"></ol>\
             <div class=\"sep\"></div>\
             <a class=\"btn btn-g\" href=\"{cam_url}\">2. OPEN FULL-SCREEN CAMERA</a>\
             <a class=\"btn btn-s\" href=\"/taff-ca.mobileconfig\">iOS PROFILE (.MOBILECONFIG)</a>\
             <a class=\"btn btn-s\" href=\"/taff-ca.crt\">ANDROID / DESKTOP CERT (.CRT)</a>\
             <script>\
             const isIOS=/iPad|iPhone|iPod/i.test(navigator.userAgent)||(navigator.platform==='MacIntel'&&navigator.maxTouchPoints>1);\
             const dl=document.getElementById('dl'), st=document.getElementById('steps');\
             if(isIOS){{dl.href='/taff-ca.mobileconfig';dl.textContent='1. INSTALL APPLE TRUST PROFILE';\
             st.innerHTML='<li>Tap <strong>Allow</strong> when Safari downloads the profile.</li>\
             <li>Open <strong>Settings → Profile Downloaded → Install</strong>.</li>\
             <li>Open <strong>Settings → General → About → Certificate Trust Settings</strong> and toggle <strong>TAFF Local Camera CA</strong> ON.</li>\
             <li>Come back and tap <strong>OPEN FULL-SCREEN CAMERA</strong> — green padlock forever.</li>';}}\
             else{{dl.href='/taff-ca.crt';dl.textContent='1. DOWNLOAD ANDROID CA CERTIFICATE';\
             st.innerHTML='<li>Tap button above to download <strong>TAFF-Local-CA.crt</strong>.</li>\
             <li>Open <strong>Settings → Security → Encryption &amp; credentials → Install a certificate → CA certificate</strong> and pick the file.</li>\
             <li>Come back and tap <strong>OPEN FULL-SCREEN CAMERA</strong> — zero red warning forever.</li>';}}\
             </script></main></body></html>"
        )
        .into_bytes(),
    );

    thread::Builder::new()
        .name("phone-rtc-trust-http".to_string())
        .spawn(move || {
            while !stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, peer)) => {
                        if peer_ipv4_allowed(peer, &policy).is_none() {
                            drop(stream);
                            continue;
                        }
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                        let mut buf = [0u8; 2048];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        if n == 0 {
                            continue;
                        }
                        let req_line = std::str::from_utf8(&buf[..n])
                            .ok()
                            .and_then(|s| s.lines().next())
                            .unwrap_or("");
                        let mut parts = req_line.split_whitespace();
                        let method = parts.next().unwrap_or("");
                        let target = parts.next().unwrap_or("");
                        let path = target.split_once('?').map_or(target, |(p, _)| p);
                        let (status, ctype, extra_hdr, body): (&str, &str, &str, &[u8]) =
                            match (method, path) {
                                ("GET", "/" | "/trust" | "/index.html") => (
                                    "200 OK",
                                    "text/html; charset=utf-8",
                                    "",
                                    page_html.as_slice(),
                                ),
                                ("GET", "/taff-ca.mobileconfig") => (
                                    "200 OK",
                                    "application/x-apple-aspen-config",
                                    "Content-Disposition: attachment; filename=\"TAFF-Local-CA.mobileconfig\"\r\n",
                                    mobileconfig.as_slice(),
                                ),
                                ("GET", "/taff-ca.crt") => (
                                    "200 OK",
                                    "application/x-x509-ca-cert",
                                    "Content-Disposition: attachment; filename=\"TAFF-Local-CA.crt\"\r\n",
                                    ca_der.as_slice(),
                                ),
                                _ => ("404 Not Found", "text/plain", "", b"not found"),
                            };
                        let hdr = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\n{extra_hdr}Cache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(body);
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => thread::sleep(POLL_INTERVAL),
                    Err(_) => thread::sleep(POLL_INTERVAL),
                }
            }
        })
        .ok()
}

fn peer_ipv4_allowed(peer: SocketAddr, policy: &LanPolicy) -> Option<Ipv4Addr> {
    match peer {
        SocketAddr::V4(v4) => {
            let ip = *v4.ip();
            check_policy_addr(ip, policy).ok().map(|()| ip)
        }
        SocketAddr::V6(_) => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_accept_loop(
    listener: TcpListener,
    policy: LanPolicy,
    tls_config: Arc<ServerConfig>,
    pairing: Arc<Mutex<PairingState>>,
    stop: Arc<AtomicBool>,
    budget: Arc<Mutex<ConnectionBudget>>,
    accepted_tx: mpsc::SyncSender<AcceptedSession>,
    handshake_timeout: Duration,
    web_html: Option<Arc<Vec<u8>>>,
    web_hub: Option<Arc<Mutex<WebSessionHub>>>,
) {
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::Acquire) {
        workers.retain(|h| !h.is_finished());
        match listener.accept() {
            Ok((stream, peer)) => {
                // Reject peers outside policy before TLS handshake or slot allocation.
                let Some(peer_ip) = peer_ipv4_allowed(peer, &policy) else {
                    drop(stream);
                    thread::sleep(REJECT_BACKOFF);
                    continue;
                };
                let Some(conn_guard) = ConnGuard::try_acquire(&budget, peer_ip) else {
                    drop(stream);
                    thread::sleep(REJECT_BACKOFF);
                    continue;
                };
                let tls_clone = Arc::clone(&tls_config);
                let pairing_clone = Arc::clone(&pairing);
                let stop_clone = Arc::clone(&stop);
                let tx_clone = accepted_tx.clone();
                let web_clone = web_html.clone();
                let hub_clone = web_hub.clone();
                if let Ok(handle) =
                    thread::Builder::new().name("phone-rtc-ws-conn".to_string()).spawn(move || {
                        handle_connection(
                            stream,
                            conn_guard,
                            tls_clone,
                            pairing_clone,
                            stop_clone,
                            tx_clone,
                            handshake_timeout,
                            web_clone,
                            hub_clone,
                        );
                    })
                {
                    workers.push(handle);
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => thread::sleep(POLL_INTERVAL),
            Err(_) => thread::sleep(POLL_INTERVAL),
        }
    }
    for handle in workers {
        let _ = handle.join();
    }
}

fn is_transient_io(err: &io::Error) -> bool {
    matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted)
}

fn sleep_step(deadline: Instant, max_step: Duration) {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let wait = remaining.min(max_step);
    if !wait.is_zero() {
        thread::sleep(wait);
    }
}

fn complete_tls_handshake(
    mut stream: TcpStream,
    tls_config: Arc<ServerConfig>,
    stop: &AtomicBool,
    deadline: Instant,
) -> Option<StreamOwned<ServerConnection, TcpStream>> {
    let mut conn = ServerConnection::new(tls_config).ok()?;
    while conn.is_handshaking() {
        if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
            return None;
        }
        match conn.complete_io(&mut stream) {
            Ok(_) => {}
            Err(e) if is_transient_io(&e) => sleep_step(deadline, IO_POLL_STEP),
            Err(_) => return None,
        }
    }
    Some(StreamOwned::new(conn, stream))
}

fn reject_path_response() -> ErrorResponse {
    Response::builder().status(StatusCode::NOT_FOUND).body(Some("not found".to_string())).unwrap_or_else(
        |_| Response::builder().status(StatusCode::NOT_FOUND).body(None).expect("static response"),
    )
}

/// TLS stream with an optional already-peeked HTTP header prefix so HTTPS GET /
/// and WSS /rtc can share the same LAN-only listener in browser mode.
struct TlsTransport {
    prefix: Vec<u8>,
    pos: usize,
    inner: StreamOwned<ServerConnection, TcpStream>,
}

impl TlsTransport {
    fn new(inner: StreamOwned<ServerConnection, TcpStream>, prefix: Vec<u8>) -> Self {
        Self { prefix, pos: 0, inner }
    }

    fn sock(&self) -> &TcpStream {
        &self.inner.sock
    }
}

impl io::Read for TlsTransport {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.prefix.len() {
            let n = (self.prefix.len() - self.pos).min(buf.len());
            buf[..n].copy_from_slice(&self.prefix[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        self.inner.read(buf)
    }
}

impl io::Write for TlsTransport {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct WebPendingEntry {
    challenge: [u8; HASH_LEN],
    created: Instant,
    waiting_approval: Option<(String, [u8; PUBLIC_KEY_SEC1_LEN])>,
}

struct WebActiveSession {
    device_id: String,
    key: [u8; PUBLIC_KEY_SEC1_LEN],
    in_tx: mpsc::SyncSender<(i64, String)>,
    out_rx: mpsc::Receiver<String>,
    _poll: Poll,
}

/// One 6-DOF browser IMU sample received over authenticated HTTPS `POST /rtc/imu`.
/// Binary wire format per record: 32 bytes LE (`[f64 phone_ms, f32 gx, gy, gz (deg/s), f32 ax, ay, az (m/s²)]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WebImuSample {
    pub arrived_ns: i64,
    pub phone_ms: f64,
    pub gyro_dps: [f64; 3],
    pub accel_mps2: [f64; 3],
}

const WEB_IMU_RECORD_BYTES: usize = 32;
const WEB_IMU_MAX_BATCH: usize = 32;

/// Same-origin HTTPS fetch signalling sessions for iOS Safari (whose WebSocket stack does not
/// inherit click-through self-signed TLS trust from the page load).
#[derive(Default)]
struct WebSessionHub {
    pending: BTreeMap<String, WebPendingEntry>,
    active: BTreeMap<String, Arc<Mutex<WebActiveSession>>>,
    imu_tx: Option<mpsc::SyncSender<WebImuSample>>,
    ca_cert_der: Option<Vec<u8>>,
}

impl WebSessionHub {
    fn prune_pending(&mut self) {
        let cutoff = Instant::now().checked_sub(APPROVAL_TIMEOUT);
        if let Some(c) = cutoff {
            self.pending.retain(|_, v| v.created >= c);
        }
        while self.pending.len() >= MAX_PENDING * 2 {
            let Some(oldest) = self.pending.iter().min_by_key(|(_, v)| v.created).map(|(k, _)| k.clone())
            else {
                break;
            };
            self.pending.remove(&oldest);
        }
    }
}

fn activate_web_session(
    hub: &Arc<Mutex<WebSessionHub>>,
    pairing: &Arc<Mutex<PairingState>>,
    accepted_tx: &mpsc::SyncSender<AcceptedSession>,
    session_id: &str,
    device_id: &str,
    session_key: [u8; PUBLIC_KEY_SEC1_LEN],
) -> bool {
    let activated =
        pairing.lock().is_ok_and(|mut guard| guard.activate_session(device_id, session_id, &session_key));
    if !activated {
        return false;
    }
    let Ok(poll) = Poll::new() else {
        if let Ok(mut g) = pairing.lock() {
            g.deactivate_session(device_id, session_id);
        }
        return false;
    };
    let Ok(waker) = Waker::new(poll.registry(), Token(0)) else {
        if let Ok(mut g) = pairing.lock() {
            g.deactivate_session(device_id, session_id);
        }
        return false;
    };
    let (in_tx, in_rx) = mpsc::sync_channel(SESSION_QUEUE_CAPACITY);
    let (out_tx, out_rx) = mpsc::sync_channel(SESSION_QUEUE_CAPACITY);
    let session = AcceptedSession {
        session_id: session_id.to_owned(),
        device_id: device_id.to_owned(),
        rx: in_rx,
        tx: SessionSender::new(out_tx, waker),
    };
    if accepted_tx.try_send(session).is_err() {
        if let Ok(mut g) = pairing.lock() {
            g.deactivate_session(device_id, session_id);
        }
        return false;
    }
    let active = Arc::new(Mutex::new(WebActiveSession {
        device_id: device_id.to_owned(),
        key: session_key,
        in_tx,
        out_rx,
        _poll: poll,
    }));
    if let Ok(mut h) = hub.lock() {
        h.pending.remove(session_id);
        h.active.insert(session_id.to_owned(), active);
    }
    true
}

fn read_http_head_buf(
    stream: &mut StreamOwned<ServerConnection, TcpStream>,
    carry: &mut Vec<u8>,
    stop: &AtomicBool,
    deadline: Instant,
) -> Option<(Vec<u8>, usize)> {
    let mut chunk = [0u8; 2048];
    loop {
        if let Some(pos) = carry.windows(4).position(|w| w == b"\r\n\r\n") {
            let head_end = pos + 4;
            let head = carry[..head_end].to_vec();
            carry.drain(..head_end);
            return Some((head, head_end));
        }
        if carry.len() >= MAX_HTTP_HEAD_BYTES || stop.load(Ordering::Acquire) || Instant::now() >= deadline {
            return None;
        }
        match stream.read(&mut chunk) {
            Ok(0) => return None,
            Ok(n) => carry.extend_from_slice(&chunk[..n]),
            Err(e) if is_transient_io(&e) => sleep_step(deadline, IO_POLL_STEP),
            Err(_) => return None,
        }
    }
}

fn read_http_body(
    stream: &mut StreamOwned<ServerConnection, TcpStream>,
    carry: &mut Vec<u8>,
    content_len: usize,
    stop: &AtomicBool,
    deadline: Instant,
) -> Option<Vec<u8>> {
    if content_len > MAX_MESSAGE_BYTES * 4 {
        return None;
    }
    let mut chunk = [0u8; 2048];
    while carry.len() < content_len {
        if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
            return None;
        }
        match stream.read(&mut chunk) {
            Ok(0) => return None,
            Ok(n) => carry.extend_from_slice(&chunk[..n]),
            Err(e) if is_transient_io(&e) => sleep_step(deadline, IO_POLL_STEP),
            Err(_) => return None,
        }
    }
    let body = carry[..content_len].to_vec();
    carry.drain(..content_len);
    Some(body)
}

fn parse_content_length(head: &[u8]) -> usize {
    let Ok(text) = std::str::from_utf8(head) else {
        return 0;
    };
    for line in text.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                return v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }
    0
}

fn client_wants_close(head: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(head) else {
        return true;
    };
    for line in text.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("connection") && v.to_ascii_lowercase().contains("close") {
                return true;
            }
        }
    }
    false
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key && !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn write_http_response(
    stream: &mut StreamOwned<ServerConnection, TcpStream>,
    status: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
    stop: &AtomicBool,
    deadline: Instant,
) -> bool {
    let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: {conn_hdr}\r\n\r\n",
        body.len()
    );
    write_all_with_deadline(stream, hdr.as_bytes(), stop, deadline)
        && write_all_with_deadline(stream, body, stop, deadline)
}

fn write_all_with_deadline(
    stream: &mut StreamOwned<ServerConnection, TcpStream>,
    mut data: &[u8],
    stop: &AtomicBool,
    deadline: Instant,
) -> bool {
    while !data.is_empty() && !stop.load(Ordering::Acquire) && Instant::now() < deadline {
        match stream.write(data) {
            Ok(0) => return false,
            Ok(n) => data = &data[n..],
            Err(e) if is_transient_io(&e) => sleep_step(deadline, IO_POLL_STEP),
            Err(_) => return false,
        }
    }
    if !data.is_empty() {
        return false;
    }
    while !stop.load(Ordering::Acquire) && Instant::now() < deadline {
        match stream.flush() {
            Ok(()) => return true,
            Err(e) if is_transient_io(&e) => sleep_step(deadline, IO_POLL_STEP),
            Err(_) => return false,
        }
    }
    false
}

fn is_websocket_upgrade(head: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(head) else {
        return false;
    };
    text.lines().skip(1).any(|line| {
        let Some((k, v)) = line.split_once(':') else { return false };
        k.trim().eq_ignore_ascii_case("upgrade") && v.trim().eq_ignore_ascii_case("websocket")
    })
}

#[allow(clippy::too_many_arguments)]
fn serve_web_http_loop(
    stream: &mut StreamOwned<ServerConnection, TcpStream>,
    first_head: Vec<u8>,
    mut carry: Vec<u8>,
    html: &[u8],
    hub: &Arc<Mutex<WebSessionHub>>,
    pairing: &Arc<Mutex<PairingState>>,
    accepted_tx: &mpsc::SyncSender<AcceptedSession>,
    stop: &AtomicBool,
) {
    let mut head_opt = Some(first_head);
    while !stop.load(Ordering::Acquire) {
        let head = match head_opt.take() {
            Some(h) => h,
            None => {
                let Some((h, _)) =
                    read_http_head_buf(stream, &mut carry, stop, Instant::now() + WEB_KEEPALIVE_TIMEOUT)
                else {
                    break;
                };
                h
            }
        };
        let req_deadline = Instant::now() + HANDSHAKE_TIMEOUT;
        let content_len = parse_content_length(&head);
        let Some(body) = read_http_body(stream, &mut carry, content_len, stop, req_deadline) else {
            break;
        };
        let keep_alive = !client_wants_close(&head);
        let req_line = std::str::from_utf8(&head).ok().and_then(|s| s.lines().next()).unwrap_or("");
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("");
        let (path, query) = target.split_once('?').unwrap_or((target, ""));

        let ok = match (method, path) {
            ("GET", "/" | "/index.html") => write_http_response(
                stream,
                "200 OK",
                "text/html; charset=utf-8",
                html,
                keep_alive,
                stop,
                req_deadline,
            ),
            ("GET", "/taff-ca.crt") => {
                let ca_bytes = hub.lock().ok().and_then(|h| h.ca_cert_der.clone());
                match ca_bytes {
                    Some(der) => write_http_response(
                        stream,
                        "200 OK",
                        "application/x-x509-ca-cert",
                        &der,
                        keep_alive,
                        stop,
                        req_deadline,
                    ),
                    None => write_http_response(
                        stream,
                        "404 Not Found",
                        "text/plain",
                        b"no local CA",
                        keep_alive,
                        stop,
                        req_deadline,
                    ),
                }
            }
            ("GET", "/taff-ca.mobileconfig") => {
                let ca_bytes = hub.lock().ok().and_then(|h| h.ca_cert_der.clone());
                match ca_bytes {
                    Some(der) => {
                        let profile = build_apple_mobileconfig(&der);
                        write_http_response(
                            stream,
                            "200 OK",
                            "application/x-apple-aspen-config",
                            &profile,
                            keep_alive,
                            stop,
                            req_deadline,
                        )
                    }
                    None => write_http_response(
                        stream,
                        "404 Not Found",
                        "text/plain",
                        b"no local CA",
                        keep_alive,
                        stop,
                        req_deadline,
                    ),
                }
            }
            ("POST", "/rtc/open") => {
                let resp = (|| -> Option<String> {
                    let sid_raw = random_bytes::<SESSION_ID_RANDOM_LEN>().ok()?;
                    let challenge = random_bytes::<HASH_LEN>().ok()?;
                    let session_id = URL_SAFE_NO_PAD.encode(sid_raw);
                    let msg = PairChallenge::from_raw(session_id.clone(), &challenge).ok()?;
                    let json = msg.encode().ok()?;
                    if let Ok(mut h) = hub.lock() {
                        h.prune_pending();
                        h.pending.insert(
                            session_id,
                            WebPendingEntry { challenge, created: Instant::now(), waiting_approval: None },
                        );
                    }
                    Some(json)
                })();
                match resp {
                    Some(json) => write_http_response(
                        stream,
                        "200 OK",
                        "application/json",
                        json.as_bytes(),
                        keep_alive,
                        stop,
                        req_deadline,
                    ),
                    None => write_http_response(
                        stream,
                        "500 Internal Server Error",
                        "application/json",
                        b"{}",
                        false,
                        stop,
                        req_deadline,
                    ),
                }
            }
            ("POST", "/rtc/auth") => {
                let json = handle_web_auth(&body, hub, pairing, accepted_tx);
                write_http_response(
                    stream,
                    "200 OK",
                    "application/json",
                    json.as_bytes(),
                    keep_alive,
                    stop,
                    req_deadline,
                )
            }
            ("GET", "/rtc/poll") => {
                let sid = query_param(query, "session").unwrap_or("");
                let (status, json) = handle_web_poll(sid, hub, pairing, accepted_tx, stop);
                write_http_response(
                    stream,
                    status,
                    "application/json",
                    json.as_bytes(),
                    keep_alive && status.starts_with("200"),
                    stop,
                    Instant::now() + HANDSHAKE_TIMEOUT,
                )
            }
            ("POST", "/rtc/send") => {
                let sid = query_param(query, "session").unwrap_or("");
                let status = handle_web_send(sid, &body, hub, pairing, stop);
                write_http_response(
                    stream,
                    status,
                    "application/json",
                    b"{}",
                    keep_alive && status.starts_with("200"),
                    stop,
                    req_deadline,
                )
            }
            ("POST", "/rtc/imu") => {
                let sid = query_param(query, "session").unwrap_or("");
                let status = handle_web_imu(sid, &body, hub, pairing);
                write_http_response(
                    stream,
                    status,
                    "application/json",
                    b"{}",
                    keep_alive && status.starts_with("200"),
                    stop,
                    req_deadline,
                )
            }
            ("POST", "/rtc/close") => {
                if let Some(sid) = query_param(query, "session") {
                    close_web_session(sid, hub, pairing);
                }
                write_http_response(
                    stream,
                    "200 OK",
                    "application/json",
                    b"{}",
                    keep_alive,
                    stop,
                    req_deadline,
                )
            }
            _ => write_http_response(
                stream,
                "404 Not Found",
                "text/plain",
                b"not found",
                keep_alive,
                stop,
                req_deadline,
            ),
        };
        if !ok || !keep_alive {
            break;
        }
    }
    stream.conn.send_close_notify();
    let _ = write_all_with_deadline(stream, &[], stop, Instant::now() + Duration::from_millis(200));
}

fn handle_web_auth(
    body: &[u8],
    hub: &Arc<Mutex<WebSessionHub>>,
    pairing: &Arc<Mutex<PairingState>>,
    accepted_tx: &mpsc::SyncSender<AcceptedSession>,
) -> String {
    let Ok(text) = std::str::from_utf8(body) else {
        return PairResponse::denied("invalid".into(), ReasonCode::Malformed).encode().unwrap_or_default();
    };
    let req = match PairRequest::decode(text) {
        Ok(r) => r,
        Err(e) => {
            return PairResponse::denied("invalid".into(), e.reason_code()).encode().unwrap_or_default();
        }
    };
    let session_id = req.session.clone();
    let Some(session_key) = decode_b64url_exact::<PUBLIC_KEY_SEC1_LEN>(&req.public_key) else {
        return PairResponse::denied(session_id, ReasonCode::InvalidPublicKey).encode().unwrap_or_default();
    };
    let challenge = hub.lock().ok().and_then(|h| h.pending.get(&session_id).map(|e| e.challenge));
    let Some(challenge) = challenge else {
        return PairResponse::denied(session_id, ReasonCode::Malformed).encode().unwrap_or_default();
    };
    let outcome = pairing
        .lock()
        .map_err(|_| PairingError::Denied)
        .and_then(|mut g| g.verify_pair_request(&session_id, &challenge, &req, unix_now_ns()));
    match outcome {
        Ok(PairOutcome::AcceptedReturning { device_id }) => {
            if activate_web_session(hub, pairing, accepted_tx, &session_id, &device_id, session_key) {
                PairResponse::accepted(session_id).encode().unwrap_or_default()
            } else {
                PairResponse::denied(session_id, ReasonCode::Denied).encode().unwrap_or_default()
            }
        }
        Ok(PairOutcome::PendingApproval(ap)) => {
            if let Ok(mut h) = hub.lock() {
                if let Some(e) = h.pending.get_mut(&session_id) {
                    e.waiting_approval = Some((ap.device_id, session_key));
                }
            }
            PairResponse::pending(session_id, None).encode().unwrap_or_default()
        }
        Ok(PairOutcome::IdentityChanged(ap)) => {
            if let Ok(mut h) = hub.lock() {
                if let Some(e) = h.pending.get_mut(&session_id) {
                    e.waiting_approval = Some((ap.device_id, session_key));
                }
            }
            PairResponse::pending(session_id, Some(ReasonCode::IdentityChanged)).encode().unwrap_or_default()
        }
        Err(e) => {
            if let Ok(mut h) = hub.lock() {
                h.pending.remove(&session_id);
            }
            PairResponse::denied(session_id, e.reason_code()).encode().unwrap_or_default()
        }
    }
}

fn handle_web_poll(
    sid: &str,
    hub: &Arc<Mutex<WebSessionHub>>,
    pairing: &Arc<Mutex<PairingState>>,
    accepted_tx: &mpsc::SyncSender<AcceptedSession>,
    stop: &AtomicBool,
) -> (&'static str, String) {
    if sid.is_empty() {
        return ("400 Bad Request", "[]".into());
    }
    let (pending_wait, active_arc) = match hub.lock() {
        Ok(h) => (h.pending.get(sid).and_then(|e| e.waiting_approval.clone()), h.active.get(sid).cloned()),
        Err(_) => return ("500 Internal Server Error", "[]".into()),
    };

    if let Some((dev_id, key)) = pending_wait {
        let deadline = Instant::now() + WEB_POLL_TIMEOUT;
        while !stop.load(Ordering::Acquire) && Instant::now() < deadline {
            let res = pairing.lock().map(|mut g| g.take_resolution(sid)).unwrap_or(PendingResolution::Denied);
            match res {
                PendingResolution::Approved => {
                    let resp = if activate_web_session(hub, pairing, accepted_tx, sid, &dev_id, key) {
                        PairResponse::accepted(sid.to_owned()).encode().unwrap_or_default()
                    } else {
                        PairResponse::denied(sid.to_owned(), ReasonCode::Denied).encode().unwrap_or_default()
                    };
                    return ("200 OK", format!("[{resp}]"));
                }
                PendingResolution::Denied => {
                    if let Ok(mut h) = hub.lock() {
                        h.pending.remove(sid);
                    }
                    let resp =
                        PairResponse::denied(sid.to_owned(), ReasonCode::Denied).encode().unwrap_or_default();
                    return ("200 OK", format!("[{resp}]"));
                }
                PendingResolution::Pending => sleep_step(deadline, POLL_INTERVAL),
            }
        }
        return ("200 OK", "[]".into());
    }

    let Some(active) = active_arc else {
        return ("410 Gone", "[]".into());
    };
    let Ok(guard) = active.lock() else {
        return ("500 Internal Server Error", "[]".into());
    };
    let auth_ok = pairing.lock().is_ok_and(|g| g.is_session_authorized(&guard.device_id, sid, &guard.key));
    if !auth_ok {
        drop(guard);
        close_web_session(sid, hub, pairing);
        return ("410 Gone", "[]".into());
    }
    let mut out = Vec::new();
    let deadline = Instant::now() + WEB_POLL_TIMEOUT;
    loop {
        match guard.out_rx.try_recv() {
            Ok(msg) => {
                out.push(msg);
                while out.len() < MAX_OUT_DRAIN_PER_TICK {
                    match guard.out_rx.try_recv() {
                        Ok(more) => out.push(more),
                        Err(_) => break,
                    }
                }
                break;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                drop(guard);
                close_web_session(sid, hub, pairing);
                return ("410 Gone", "[]".into());
            }
            Err(mpsc::TryRecvError::Empty) => {
                if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
                    break;
                }
                let rem = deadline.saturating_duration_since(Instant::now()).min(POLL_INTERVAL);
                match guard.out_rx.recv_timeout(rem) {
                    Ok(msg) => {
                        out.push(msg);
                        while out.len() < MAX_OUT_DRAIN_PER_TICK {
                            match guard.out_rx.try_recv() {
                                Ok(more) => out.push(more),
                                Err(_) => break,
                            }
                        }
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        drop(guard);
                        close_web_session(sid, hub, pairing);
                        return ("410 Gone", "[]".into());
                    }
                }
            }
        }
    }
    ("200 OK", format!("[{}]", out.join(",")))
}

fn parse_web_imu_batch(body: &[u8], arrived_ns: i64) -> Option<Vec<WebImuSample>> {
    if body.is_empty()
        || body.len() % WEB_IMU_RECORD_BYTES != 0
        || body.len() > WEB_IMU_RECORD_BYTES * WEB_IMU_MAX_BATCH
    {
        return None;
    }
    let count = body.len() / WEB_IMU_RECORD_BYTES;
    let mut out = Vec::with_capacity(count);
    for chunk in body.chunks_exact(WEB_IMU_RECORD_BYTES) {
        let phone_ms = f64::from_le_bytes(chunk[0..8].try_into().ok()?);
        let f = |off: usize| f32::from_le_bytes(chunk[off..off + 4].try_into().unwrap()) as f64;
        let gyro_dps = [f(8), f(12), f(16)];
        let accel_mps2 = [f(20), f(24), f(28)];
        if !phone_ms.is_finite()
            || !(0.0..=1e14).contains(&phone_ms)
            || !gyro_dps.iter().all(|v| v.is_finite() && v.abs() <= 2000.0)
            || !accel_mps2.iter().all(|v| v.is_finite() && v.abs() <= 200.0)
        {
            continue;
        }
        out.push(WebImuSample { arrived_ns, phone_ms, gyro_dps, accel_mps2 });
    }
    Some(out)
}

fn handle_web_imu(
    sid: &str,
    body: &[u8],
    hub: &Arc<Mutex<WebSessionHub>>,
    pairing: &Arc<Mutex<PairingState>>,
) -> &'static str {
    if sid.is_empty() {
        return "400 Bad Request";
    }
    let (active_arc, imu_tx) = match hub.lock() {
        Ok(h) => (h.active.get(sid).cloned(), h.imu_tx.clone()),
        Err(_) => return "500 Internal Server Error",
    };
    let Some(active) = active_arc else {
        return "410 Gone";
    };
    let (device_id, key) = match active.lock() {
        Ok(g) => (g.device_id.clone(), g.key),
        Err(_) => return "500 Internal Server Error",
    };
    if !pairing.lock().is_ok_and(|g| g.is_session_authorized(&device_id, sid, &key)) {
        close_web_session(sid, hub, pairing);
        return "410 Gone";
    }
    let arrived_ns = now_ns();
    let Some(samples) = parse_web_imu_batch(body, arrived_ns) else {
        return "400 Bad Request";
    };
    if let Some(tx) = imu_tx {
        for s in samples {
            let _ = tx.try_send(s);
        }
    }
    "200 OK"
}

fn handle_web_send(
    sid: &str,
    body: &[u8],
    hub: &Arc<Mutex<WebSessionHub>>,
    pairing: &Arc<Mutex<PairingState>>,
    stop: &AtomicBool,
) -> &'static str {
    if sid.is_empty() {
        return "400 Bad Request";
    }
    let active_arc = hub.lock().ok().and_then(|h| h.active.get(sid).cloned());
    let Some(active) = active_arc else {
        return "410 Gone";
    };
    let (in_tx, device_id, key) = match active.lock() {
        Ok(g) => (g.in_tx.clone(), g.device_id.clone(), g.key),
        Err(_) => return "500 Internal Server Error",
    };
    let auth_ok = pairing.lock().is_ok_and(|g| g.is_session_authorized(&device_id, sid, &key));
    if !auth_ok {
        close_web_session(sid, hub, pairing);
        return "410 Gone";
    }
    let Ok(text) = std::str::from_utf8(body) else {
        return "400 Bad Request";
    };
    let arrived_ns = now_ns();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.len() > MAX_MESSAGE_BYTES {
            return "413 Payload Too Large";
        }
        let deadline = Instant::now() + Duration::from_millis(250);
        let mut msg = (arrived_ns, trimmed.to_owned());
        loop {
            match in_tx.try_send(msg) {
                Ok(()) => break,
                Err(mpsc::TrySendError::Full(returned)) => {
                    if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
                        break;
                    }
                    msg = returned;
                    sleep_step(deadline, IO_POLL_STEP);
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    close_web_session(sid, hub, pairing);
                    return "410 Gone";
                }
            }
        }
    }
    "200 OK"
}

fn close_web_session(sid: &str, hub: &Arc<Mutex<WebSessionHub>>, pairing: &Arc<Mutex<PairingState>>) {
    let removed = hub.lock().ok().and_then(|mut h| {
        h.pending.remove(sid);
        h.active.remove(sid)
    });
    if let Some(active) = removed {
        if let Ok(g) = active.lock() {
            if let Ok(mut p) = pairing.lock() {
                p.deactivate_session(&g.device_id, sid);
            }
        }
    }
}

fn accept_ws_with_path(
    stream: TlsTransport,
    stop: &AtomicBool,
    deadline: Instant,
) -> Option<WebSocket<TlsTransport>> {
    let mut config = WebSocketConfig::default();
    // Enforce the smaller pre-auth limit before authentication completes.
    config.max_message_size = Some(MAX_HANDSHAKE_MESSAGE_BYTES);
    config.max_frame_size = Some(MAX_HANDSHAKE_MESSAGE_BYTES);
    let callback = |req: &Request, response: Response| -> Result<Response, ErrorResponse> {
        if req.uri().path_and_query().map(|pq| pq.as_str()) == Some(WS_PATH) {
            Ok(response)
        } else {
            Err(reject_path_response())
        }
    };
    let mut result = tungstenite::accept_hdr_with_config(stream, callback, Some(config));
    loop {
        match result {
            Ok(ws) => return Some(ws),
            Err(HandshakeError::Interrupted(mid)) => {
                if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
                    return None;
                }
                sleep_step(deadline, IO_POLL_STEP);
                result = mid.handshake();
            }
            Err(HandshakeError::Failure(_)) => return None,
        }
    }
}

fn close_ws(ws: &mut WebSocket<TlsTransport>) {
    let _ = ws.close(None);
}

/// Closes a connection on which the host has said everything, and waits a little for the phone to close
/// its side. Closing the socket with unread messages in it would reset the connection, and the phone
/// could then lose the last message of the host.
fn say_farewell(ws: &mut WebSocket<TlsTransport>, stop: &AtomicBool) {
    let deadline = Instant::now() + FAREWELL_TIMEOUT;
    close_ws(ws);
    while !stop.load(Ordering::Acquire) && Instant::now() < deadline {
        match ws.read() {
            Ok(_) => {}
            Err(WsError::Io(e)) if is_transient_io(&e) => sleep_step(deadline, IO_POLL_STEP),
            Err(_) => return,
        }
    }
}

#[derive(Clone, Copy)]
struct SessionAuth<'a> {
    pairing: &'a Arc<Mutex<PairingState>>,
    device_id: &'a str,
    session_id: &'a str,
    key: &'a [u8; PUBLIC_KEY_SEC1_LEN],
}

impl SessionAuth<'_> {
    fn is_authorized(self) -> bool {
        self.pairing.lock().is_ok_and(|g| g.is_session_authorized(self.device_id, self.session_id, self.key))
    }
}

fn ws_flush_with_deadline(
    ws: &mut WebSocket<TlsTransport>,
    stop: &AtomicBool,
    deadline: Instant,
    auth: Option<SessionAuth<'_>>,
) -> bool {
    loop {
        if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
            return false;
        }
        if auth.is_some_and(|a| !a.is_authorized()) {
            return false;
        }
        match ws.flush() {
            Ok(()) => return true,
            Err(WsError::Io(e)) if is_transient_io(&e) => sleep_step(deadline, IO_POLL_STEP),
            Err(_) => return false,
        }
    }
}

fn ws_send_with_deadline(
    ws: &mut WebSocket<TlsTransport>,
    msg: Message,
    stop: &AtomicBool,
    deadline: Instant,
    auth: Option<SessionAuth<'_>>,
) -> bool {
    match ws.write(msg) {
        Ok(()) => ws_flush_with_deadline(ws, stop, deadline, auth),
        Err(WsError::Io(e)) if is_transient_io(&e) => ws_flush_with_deadline(ws, stop, deadline, auth),
        Err(_) => false,
    }
}

fn send_pair_response(
    ws: &mut WebSocket<TlsTransport>,
    response: &PairResponse,
    stop: &AtomicBool,
    deadline: Instant,
) -> bool {
    let Ok(text) = response.encode() else {
        return false;
    };
    ws_send_with_deadline(ws, Message::Text(text.into()), stop, deadline, None)
}

fn read_pair_request(
    ws: &mut WebSocket<TlsTransport>,
    stop: &AtomicBool,
    deadline: Instant,
) -> Option<String> {
    loop {
        if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
            return None;
        }
        match ws.read() {
            Ok(Message::Text(text)) => {
                if text.len() > MAX_HANDSHAKE_MESSAGE_BYTES {
                    return None;
                }
                return Some(text.to_string());
            }
            Ok(Message::Ping(_) | Message::Pong(_)) => {
                let _ = ws_flush_with_deadline(ws, stop, deadline, None);
            }
            Err(WsError::Io(e)) if is_transient_io(&e) => sleep_step(deadline, IO_POLL_STEP),
            Ok(_) | Err(_) => return None,
        }
    }
}

fn wait_for_approval(
    ws: &mut WebSocket<TlsTransport>,
    pairing: &Arc<Mutex<PairingState>>,
    session_id: &str,
    stop: &AtomicBool,
) -> bool {
    let deadline = Instant::now() + APPROVAL_TIMEOUT;
    loop {
        if stop.load(Ordering::Acquire) || Instant::now() >= deadline {
            return false;
        }
        let resolution = match pairing.lock() {
            Ok(mut guard) => guard.take_resolution(session_id),
            Err(_) => return false,
        };
        match resolution {
            PendingResolution::Approved => return true,
            PendingResolution::Denied => return false,
            PendingResolution::Pending => {}
        }
        match ws.read() {
            Err(WsError::Io(e)) if is_transient_io(&e) => sleep_step(deadline, POLL_INTERVAL),
            Ok(Message::Ping(_) | Message::Pong(_)) => {
                let _ = ws_flush_with_deadline(ws, stop, deadline, None);
            }
            Ok(_) | Err(_) => return false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_connection(
    stream: TcpStream,
    mut conn_guard: ConnGuard,
    tls_config: Arc<ServerConfig>,
    pairing: Arc<Mutex<PairingState>>,
    stop: Arc<AtomicBool>,
    accepted_tx: mpsc::SyncSender<AcceptedSession>,
    handshake_timeout: Duration,
    web_html: Option<Arc<Vec<u8>>>,
    web_hub: Option<Arc<Mutex<WebSessionHub>>>,
) {
    // Keep the socket strictly nonblocking for the whole lifecycle; fail closed on setup error.
    if stream.set_nonblocking(true).is_err() || stream.set_nodelay(true).is_err() {
        return;
    }
    let deadline = Instant::now() + handshake_timeout;

    let Some(mut tls_stream) = complete_tls_handshake(stream, tls_config, &stop, deadline) else {
        return;
    };
    let transport = if let (Some(html), Some(hub)) = (web_html, web_hub) {
        let mut carry = Vec::with_capacity(1024);
        let Some((head, _)) = read_http_head_buf(&mut tls_stream, &mut carry, &stop, deadline) else {
            return;
        };
        if !is_websocket_upgrade(&head) {
            serve_web_http_loop(&mut tls_stream, head, carry, &html, &hub, &pairing, &accepted_tx, &stop);
            return;
        }
        let mut combined = head;
        combined.extend_from_slice(&carry);
        TlsTransport::new(tls_stream, combined)
    } else {
        TlsTransport::new(tls_stream, Vec::new())
    };
    let Some(mut ws) = accept_ws_with_path(transport, &stop, deadline) else {
        return;
    };

    let (Ok(session_raw), Ok(challenge)) =
        (random_bytes::<SESSION_ID_RANDOM_LEN>(), random_bytes::<HASH_LEN>())
    else {
        close_ws(&mut ws);
        return;
    };
    let session_id = URL_SAFE_NO_PAD.encode(session_raw);
    let Ok(challenge_msg) = PairChallenge::from_raw(session_id.clone(), &challenge) else {
        close_ws(&mut ws);
        return;
    };
    let Ok(challenge_json) = challenge_msg.encode() else {
        close_ws(&mut ws);
        return;
    };
    if !ws_send_with_deadline(&mut ws, Message::Text(challenge_json.into()), &stop, deadline, None) {
        return;
    }

    let Some(req_text) = read_pair_request(&mut ws, &stop, deadline) else {
        close_ws(&mut ws);
        return;
    };
    let req = match PairRequest::decode(&req_text) {
        Ok(r) => r,
        Err(e) => {
            let _ = send_pair_response(
                &mut ws,
                &PairResponse::denied(session_id, e.reason_code()),
                &stop,
                deadline,
            );
            close_ws(&mut ws);
            return;
        }
    };
    let Some(session_key) = decode_b64url_exact::<PUBLIC_KEY_SEC1_LEN>(&req.public_key) else {
        let _ = send_pair_response(
            &mut ws,
            &PairResponse::denied(session_id, ReasonCode::InvalidPublicKey),
            &stop,
            deadline,
        );
        close_ws(&mut ws);
        return;
    };
    let outcome = {
        let Ok(mut guard) = pairing.lock() else {
            close_ws(&mut ws);
            return;
        };
        guard.verify_pair_request(&session_id, &challenge, &req, unix_now_ns())
    };
    let device_id = match outcome {
        Ok(PairOutcome::AcceptedReturning { device_id }) => device_id,
        Ok(PairOutcome::PendingApproval(approval)) => {
            let mut pending_guard = PendingGuard::new(&pairing, session_id.clone());
            let pending_deadline = Instant::now() + APPROVAL_TIMEOUT;
            if !send_pair_response(
                &mut ws,
                &PairResponse::pending(session_id.clone(), None),
                &stop,
                pending_deadline,
            ) {
                close_ws(&mut ws);
                return;
            }
            let approved = wait_for_approval(&mut ws, &pairing, &session_id, &stop);
            pending_guard.disarm();
            if !approved {
                let _ = send_pair_response(
                    &mut ws,
                    &PairResponse::denied(session_id, ReasonCode::Denied),
                    &stop,
                    Instant::now() + handshake_timeout,
                );
                close_ws(&mut ws);
                return;
            }
            approval.device_id
        }
        Ok(PairOutcome::IdentityChanged(approval)) => {
            let mut pending_guard = PendingGuard::new(&pairing, session_id.clone());
            let pending_deadline = Instant::now() + APPROVAL_TIMEOUT;
            if !send_pair_response(
                &mut ws,
                &PairResponse::pending(session_id.clone(), Some(ReasonCode::IdentityChanged)),
                &stop,
                pending_deadline,
            ) {
                close_ws(&mut ws);
                return;
            }
            let approved = wait_for_approval(&mut ws, &pairing, &session_id, &stop);
            pending_guard.disarm();
            if !approved {
                let _ = send_pair_response(
                    &mut ws,
                    &PairResponse::denied(session_id, ReasonCode::Denied),
                    &stop,
                    Instant::now() + handshake_timeout,
                );
                close_ws(&mut ws);
                return;
            }
            approval.device_id
        }
        Err(e) => {
            let _ = send_pair_response(
                &mut ws,
                &PairResponse::denied(session_id, e.reason_code()),
                &stop,
                Instant::now() + handshake_timeout,
            );
            close_ws(&mut ws);
            return;
        }
    };

    // Re-check authorization and atomically claim the device's sole active session before accepting.
    let activated =
        pairing.lock().is_ok_and(|mut guard| guard.activate_session(&device_id, &session_id, &session_key));
    if !activated {
        let _ = send_pair_response(
            &mut ws,
            &PairResponse::denied(session_id, ReasonCode::Denied),
            &stop,
            Instant::now() + handshake_timeout,
        );
        close_ws(&mut ws);
        return;
    }

    conn_guard.promote_authenticated();
    let accepted_deadline = Instant::now() + handshake_timeout;
    if !send_pair_response(&mut ws, &PairResponse::accepted(session_id.clone()), &stop, accepted_deadline) {
        if let Ok(mut guard) = pairing.lock() {
            guard.deactivate_session(&device_id, &session_id);
        }
        close_ws(&mut ws);
        return;
    }

    // Re-check authorization right before raising message cap and publishing AcceptedSession.
    let still_ok =
        pairing.lock().is_ok_and(|guard| guard.is_session_authorized(&device_id, &session_id, &session_key));
    if !still_ok {
        if let Ok(mut guard) = pairing.lock() {
            guard.deactivate_session(&device_id, &session_id);
        }
        close_ws(&mut ws);
        return;
    }

    ws.set_config(|cfg| {
        cfg.max_message_size = Some(MAX_MESSAGE_BYTES);
        cfg.max_frame_size = Some(MAX_MESSAGE_BYTES);
    });

    let (in_tx, in_rx) = mpsc::sync_channel(SESSION_QUEUE_CAPACITY);
    let (out_tx, out_rx) = mpsc::sync_channel(SESSION_QUEUE_CAPACITY);
    let published = SessionWaiter::new(ws.get_ref().sock()).ok().and_then(|(waiter, waker)| {
        let session = AcceptedSession {
            session_id: session_id.clone(),
            device_id: device_id.clone(),
            rx: in_rx,
            tx: SessionSender::new(out_tx, waker),
        };
        accepted_tx.try_send(session).ok().map(|()| waiter)
    });
    let Some(mut waiter) = published else {
        if let Ok(mut guard) = pairing.lock() {
            guard.deactivate_session(&device_id, &session_id);
        }
        close_ws(&mut ws);
        return;
    };

    let auth =
        SessionAuth { pairing: &pairing, device_id: &device_id, session_id: &session_id, key: &session_key };
    run_session_loop(&mut ws, &mut waiter, auth, &stop, &in_tx, &out_rx);
    if let Ok(mut guard) = pairing.lock() {
        guard.deactivate_session(&device_id, &session_id);
    }
    close_ws(&mut ws);
}

/// Blocks a session loop until its socket or its outbound queue needs it.
struct SessionWaiter {
    poll: Poll,
    events: Events,
    socket: mio::net::TcpStream,
}

impl SessionWaiter {
    const SOCKET: Token = Token(0);
    const OUTBOUND: Token = Token(1);

    /// `socket` must be nonblocking. The waker ends a `wait`, also one that starts after the wake.
    fn new(socket: &TcpStream) -> io::Result<(Self, Waker)> {
        let poll = Poll::new()?;
        let waker = Waker::new(poll.registry(), Self::OUTBOUND)?;
        let mut socket = mio::net::TcpStream::from_std(socket.try_clone()?);
        poll.registry().register(&mut socket, Self::SOCKET, Interest::READABLE)?;
        Ok((Self { poll, events: Events::with_capacity(8), socket }, waker))
    }

    fn wait(&mut self, timeout: Duration) -> io::Result<()> {
        // mio reports only new arrivals; registering again also reports data that is already there.
        self.poll.registry().reregister(&mut self.socket, Self::SOCKET, Interest::READABLE)?;
        match self.poll.poll(&mut self.events, Some(timeout)) {
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(()),
            result => result,
        }
    }
}

fn run_session_loop(
    ws: &mut WebSocket<TlsTransport>,
    waiter: &mut SessionWaiter,
    auth: SessionAuth<'_>,
    stop: &AtomicBool,
    in_tx: &mpsc::SyncSender<(i64, String)>,
    out_rx: &mpsc::Receiver<String>,
) {
    // The message on its way into the queue. While it does not fit, nothing more is read, so that TCP
    // holds the phone back.
    let mut held: Option<(i64, String)> = None;
    loop {
        if stop.load(Ordering::Acquire) || !auth.is_authorized() {
            break;
        }
        let mut outbound_empty = false;
        for _ in 0..MAX_OUT_DRAIN_PER_TICK {
            if stop.load(Ordering::Acquire) || !auth.is_authorized() {
                return;
            }
            match out_rx.try_recv() {
                Ok(msg) => {
                    if msg.len() > MAX_MESSAGE_BYTES
                        || !ws_send_with_deadline(
                            ws,
                            Message::Text(msg.into()),
                            stop,
                            Instant::now() + HANDSHAKE_TIMEOUT,
                            Some(auth),
                        )
                    {
                        return;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {
                    outbound_empty = true;
                    break;
                }
                Err(mpsc::TryRecvError::Disconnected) => return say_farewell(ws, stop),
            }
        }
        if let Some(message) = held.take() {
            match in_tx.try_send(message) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(message)) => {
                    // Only this loop fills the queue, so it has been full since the message arrived.
                    if now_ns() - message.0 >= QUEUE_FULL_TIMEOUT.as_nanos() as i64 {
                        eprintln!("phone-rtc: the phone sent more than this PC could take");
                        break;
                    }
                    held = Some(message);
                    // `waiter` would return at once, because the socket stays readable.
                    thread::sleep(IO_POLL_STEP);
                    continue;
                }
                Err(mpsc::TrySendError::Disconnected(_)) => break,
            }
        }
        match ws.read() {
            Ok(Message::Text(text)) => {
                if text.len() > MAX_MESSAGE_BYTES {
                    break;
                }
                held = Some((now_ns(), text.to_string()));
            }
            Ok(Message::Ping(_) | Message::Pong(_)) => {
                let _ = ws_flush_with_deadline(ws, stop, Instant::now() + HANDSHAKE_TIMEOUT, Some(auth));
            }
            Ok(Message::Close(_) | Message::Binary(_)) => break,
            Ok(_) => break,
            Err(WsError::Io(e)) if is_transient_io(&e) => {
                // The wakes of messages still in the queue may already be used up.
                if outbound_empty && waiter.wait(POLL_INTERVAL).is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::phone_rtc::proto;
    use ring::rand::SystemRandom;
    use ring::signature::{EcdsaKeyPair, KeyPair as _, ECDSA_P256_SHA256_ASN1_SIGNING};
    use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
    use rustls::pki_types::{ServerName, UnixTime};
    use rustls::{ClientConfig, ClientConnection, DigitallySignedStruct, Error as TlsError, SignatureScheme};
    use std::fs;
    use std::io::{Read, Write};
    use std::path::PathBuf;

    fn loopback_policy() -> LanPolicy {
        LanPolicy::new(Ipv4Addr::LOCALHOST, 8, true).unwrap()
    }

    pub(in crate::phone_rtc) fn gen_p256_key() -> EcdsaKeyPair {
        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng).unwrap();
        EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref(), &rng).unwrap()
    }

    fn sign_pair_request(
        key: &EcdsaKeyPair,
        cert_sha256: &[u8; HASH_LEN],
        session: &str,
        challenge: &[u8; HASH_LEN],
        device_id: &str,
        invite: Option<String>,
    ) -> PairRequest {
        let rng = SystemRandom::new();
        let msg = build_pairing_signing_message(cert_sha256, session, challenge, device_id).unwrap();
        let sig = key.sign(&rng, &msg).unwrap();
        PairRequest {
            session: session.to_string(),
            device_id: device_id.to_string(),
            public_key: URL_SAFE_NO_PAD.encode(key.public_key().as_ref()),
            signature: URL_SAFE_NO_PAD.encode(sig.as_ref()),
            invite,
        }
    }

    #[derive(Debug)]
    struct PinVerifier {
        expected_sha256: [u8; HASH_LEN],
        provider: Arc<rustls::crypto::CryptoProvider>,
    }

    impl ServerCertVerifier for PinVerifier {
        fn verify_server_cert(
            &self,
            end_entity: &CertificateDer<'_>,
            _intermediates: &[CertificateDer<'_>],
            _server_name: &ServerName<'_>,
            _ocsp_response: &[u8],
            _now: UnixTime,
        ) -> Result<ServerCertVerified, TlsError> {
            let actual = sha256(end_entity.as_ref());
            if ct_eq(&actual, &self.expected_sha256) {
                Ok(ServerCertVerified::assertion())
            } else {
                Err(TlsError::General("certificate pin mismatch".to_string()))
            }
        }

        fn verify_tls12_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, TlsError> {
            rustls::crypto::verify_tls12_signature(
                message,
                cert,
                dss,
                &self.provider.signature_verification_algorithms,
            )
        }

        fn verify_tls13_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, TlsError> {
            rustls::crypto::verify_tls13_signature(
                message,
                cert,
                dss,
                &self.provider.signature_verification_algorithms,
            )
        }

        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            self.provider.signature_verification_algorithms.supported_schemes()
        }
    }

    fn connect_wss(
        port: u16,
        path: &str,
        pin: [u8; HASH_LEN],
    ) -> Result<WebSocket<StreamOwned<ClientConnection, TcpStream>>, String> {
        let provider = ring_crypto_provider();
        let verifier = Arc::new(PinVerifier { expected_sha256: pin, provider: Arc::clone(&provider) });
        let client_cfg = Arc::new(
            ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .unwrap()
                .dangerous()
                .with_custom_certificate_verifier(verifier)
                .with_no_client_auth(),
        );
        let tcp =
            TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).map_err(|e| e.to_string())?;
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(3)));
        let _ = tcp.set_write_timeout(Some(Duration::from_secs(3)));
        let server_name = ServerName::try_from("taff-tracker.local").unwrap().to_owned();
        let conn = ClientConnection::new(client_cfg, server_name).map_err(|e| e.to_string())?;
        let tls = StreamOwned::new(conn, tcp);
        let url = format!("wss://127.0.0.1:{port}{path}");
        let (ws, _) = tungstenite::client(url, tls).map_err(|e| e.to_string())?;
        Ok(ws)
    }

    fn read_text(ws: &mut WebSocket<StreamOwned<ClientConnection, TcpStream>>) -> String {
        loop {
            match ws.read().unwrap() {
                Message::Text(t) => return t.to_string(),
                Message::Ping(_) | Message::Pong(_) => continue,
                other => panic!("expected text frame, got {other:?}"),
            }
        }
    }

    fn wait_for_connections(server: &SignallingServer, want: usize) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while server.active_connections() != want && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(server.active_connections(), want);
    }

    fn start_test_server() -> (SignallingServer, ServerIdentity, Arc<Mutex<PairingState>>, Arc<AtomicBool>) {
        start_test_server_with_timeout(HANDSHAKE_TIMEOUT)
    }

    fn start_test_server_with_timeout(
        handshake_timeout: Duration,
    ) -> (SignallingServer, ServerIdentity, Arc<Mutex<PairingState>>, Arc<AtomicBool>) {
        let tls_id = ServerIdentity::generate().unwrap();
        let pairing = Arc::new(Mutex::new(PairingState::new(*tls_id.cert_sha256())));
        let stop = Arc::new(AtomicBool::new(false));
        let id_clone = ServerIdentity {
            cert_der: tls_id.cert_der().to_vec(),
            ca_cert_der: tls_id.ca_cert_der().map(|b| b.to_vec()),
            cert_sha256: *tls_id.cert_sha256(),
            tls_config: tls_id.tls_config(),
        };
        let server = SignallingServer::bind_with_handshake_timeout(
            Ipv4Addr::LOCALHOST,
            0,
            loopback_policy(),
            tls_id,
            Arc::clone(&pairing),
            Arc::clone(&stop),
            handshake_timeout,
        )
        .unwrap();
        (server, id_clone, pairing, stop)
    }

    #[test]
    fn qr_payload_round_trips_with_exact_wire_fields() {
        let cert = [0x11u8; HASH_LEN];
        let invite = [0x22u8; HASH_LEN];
        let payload = QrPayload::new(Ipv4Addr::LOCALHOST, 8443, &cert, &invite, 1_234_567_890).unwrap();
        let json = payload.encode().unwrap();
        assert!(json.len() <= MAX_QR_PAYLOAD_BYTES);
        assert!(json.contains(r#""expires_at_ns":"1234567890""#));
        let decoded = QrPayload::decode(&json, &loopback_policy()).unwrap();
        assert_eq!(decoded, payload);
    }

    #[test]
    fn qr_payload_rejects_bad_versions_endpoints_pins_and_oversize() {
        let cert = URL_SAFE_NO_PAD.encode([0x11u8; HASH_LEN]);
        let invite = URL_SAFE_NO_PAD.encode([0x22u8; HASH_LEN]);
        let policy = loopback_policy();
        let cases = [
            format!(
                r#"{{"v":2,"ws_endpoint":"wss://127.0.0.1:8443/rtc","cert_sha256":"{cert}","invite":"{invite}","expires_at_ns":"100"}}"#
            ),
            format!(
                r#"{{"v":1,"ws_endpoint":"ws://127.0.0.1:8443/rtc","cert_sha256":"{cert}","invite":"{invite}","expires_at_ns":"100"}}"#
            ),
            format!(
                r#"{{"v":1,"ws_endpoint":"wss://example.com:8443/rtc","cert_sha256":"{cert}","invite":"{invite}","expires_at_ns":"100"}}"#
            ),
            format!(
                r#"{{"v":1,"ws_endpoint":"wss://127.0.0.1:8443/other","cert_sha256":"{cert}","invite":"{invite}","expires_at_ns":"100"}}"#
            ),
            format!(
                r#"{{"v":1,"ws_endpoint":"wss://127.0.0.1:0/rtc","cert_sha256":"{cert}","invite":"{invite}","expires_at_ns":"100"}}"#
            ),
            format!(
                r#"{{"v":1,"ws_endpoint":"wss://10.0.0.5:8443/rtc","cert_sha256":"{cert}","invite":"{invite}","expires_at_ns":"100"}}"#
            ),
            format!(
                r#"{{"v":1,"ws_endpoint":"wss://127.0.0.1:8443/rtc","cert_sha256":"short","invite":"{invite}","expires_at_ns":"100"}}"#
            ),
            format!(
                r#"{{"v":1,"ws_endpoint":"wss://127.0.0.1:8443/rtc","cert_sha256":"{cert}","invite":"{invite}","expires_at_ns":100}}"#
            ),
            format!(
                r#"{{"v":1,"ws_endpoint":"wss://127.0.0.1:8443/rtc","cert_sha256":"{cert}","invite":"{invite}","expires_at_ns":"100","extra":1}}"#
            ),
            "x".repeat(MAX_QR_PAYLOAD_BYTES + 1),
        ];
        for bad in cases {
            assert!(QrPayload::decode(&bad, &policy).is_err(), "expected failure for {bad}");
        }
        let no_loopback = LanPolicy::new(Ipv4Addr::new(10, 1, 2, 3), 24, false).unwrap();
        let loop_qr = QrPayload::new(Ipv4Addr::LOCALHOST, 8443, &[0x11; 32], &[0x22; 32], 100)
            .unwrap()
            .encode()
            .unwrap();
        assert_eq!(QrPayload::decode(&loop_qr, &no_loopback).unwrap_err(), PairingError::InvalidAddress);
    }

    #[test]
    fn signing_message_matches_exact_domain_separated_layout() {
        let cert = [0xAAu8; HASH_LEN];
        let challenge = [0xBBu8; HASH_LEN];
        let msg = build_pairing_signing_message(&cert, "sess-1", &challenge, "dev-01").unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(b"taff-rtc-pair-v1\0");
        expected.extend_from_slice(&cert);
        expected.extend_from_slice(&6u16.to_be_bytes());
        expected.extend_from_slice(b"sess-1");
        expected.extend_from_slice(&challenge);
        expected.extend_from_slice(&6u16.to_be_bytes());
        expected.extend_from_slice(b"dev-01");
        assert_eq!(msg, expected);
        assert_eq!(msg.len(), 97);

        let key = gen_p256_key();
        let returning = sign_pair_request(&key, &cert, "sess-1", &challenge, "dev-01", None);
        let wire = returning.encode().unwrap();
        assert!(!wire.contains("\"invite\""), "returning request must omit invite: {wire}");
        assert_eq!(PairRequest::decode(&wire).unwrap(), returning);
        assert_eq!(
            PairRequest::decode(&"x".repeat(MAX_HANDSHAKE_MESSAGE_BYTES + 1)).unwrap_err(),
            PairingError::TooLarge
        );
        assert_eq!(
            PairRequest::decode(
                r#"{"v":2,"type":"pair_request","session":"s","device_id":"d","public_key":"a","signature":"b"}"#
            )
            .unwrap_err(),
            PairingError::UnsupportedVersion
        );
    }

    #[test]
    fn ct_eq_and_civil_date_helpers() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"abcd"));
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
    }

    #[test]
    fn expired_and_overlong_ttl_invites_rejected() {
        let cert = [1u8; HASH_LEN];
        let challenge = [2u8; HASH_LEN];
        let key = gen_p256_key();
        let mut state = PairingState::new(cert);
        assert_eq!(
            state.issue_invitation(1_000, MAX_INVITE_TTL_NS + 1).unwrap_err(),
            PairingError::InvalidTtl
        );
        let issued = state.issue_invitation(1_000, 500).unwrap();
        let req = sign_pair_request(&key, &cert, "s1", &challenge, "phone-1", Some(issued.token_b64()));
        assert_eq!(
            state.verify_pair_request("s1", &challenge, &req, 1_500).unwrap_err(),
            PairingError::ExpiredInvitation
        );
    }

    #[test]
    fn replayed_invite_rejected_even_before_approval() {
        let cert = [1u8; HASH_LEN];
        let challenge = [2u8; HASH_LEN];
        let key = gen_p256_key();
        let mut state = PairingState::new(cert);
        let issued = state.issue_invitation(1_000, 5_000_000_000).unwrap();
        let req = sign_pair_request(&key, &cert, "s1", &challenge, "phone-1", Some(issued.token_b64()));
        assert!(matches!(
            state.verify_pair_request("s1", &challenge, &req, 1_100).unwrap(),
            PairOutcome::PendingApproval(_)
        ));
        let req2 = sign_pair_request(&key, &cert, "s2", &challenge, "phone-1", Some(issued.token_b64()));
        assert_eq!(
            state.verify_pair_request("s2", &challenge, &req2, 1_200).unwrap_err(),
            PairingError::ReplayedInvitation
        );
    }

    #[test]
    fn wrong_signature_rejected_without_burning_invite() {
        let cert = [1u8; HASH_LEN];
        let challenge = [2u8; HASH_LEN];
        let key = gen_p256_key();
        let other_key = gen_p256_key();
        let mut state = PairingState::new(cert);
        let issued = state.issue_invitation(1_000, 5_000_000_000).unwrap();
        let mut bad =
            sign_pair_request(&other_key, &cert, "s1", &challenge, "phone-1", Some(issued.token_b64()));
        bad.public_key = URL_SAFE_NO_PAD.encode(key.public_key().as_ref());
        assert_eq!(
            state.verify_pair_request("s1", &challenge, &bad, 1_100).unwrap_err(),
            PairingError::InvalidSignature
        );
        let good = sign_pair_request(&key, &cert, "s1", &challenge, "phone-1", Some(issued.token_b64()));
        assert!(matches!(
            state.verify_pair_request("s1", &challenge, &good, 1_100).unwrap(),
            PairOutcome::PendingApproval(_)
        ));
    }

    #[test]
    fn inviteless_unknown_revoked_and_mismatched_key_return_generic_denied() {
        let cert = [3u8; HASH_LEN];
        let c = [4u8; HASH_LEN];
        let key1 = gen_p256_key();
        let key2 = gen_p256_key();
        let mut state = PairingState::new(cert);

        // Pair phone-a and revoke phone-r.
        let inv = state.issue_invitation(100, 5_000_000_000).unwrap();
        let r1 = sign_pair_request(&key1, &cert, "s1", &c, "phone-a", Some(inv.token_b64()));
        let PairOutcome::PendingApproval(ap1) = state.verify_pair_request("s1", &c, &r1, 110).unwrap() else {
            panic!("expected pending");
        };
        state.approve("phone-a", &ap1.key_fingerprint_short, 120).unwrap();

        let inv2 = state.issue_invitation(130, 5_000_000_000).unwrap();
        let r2 = sign_pair_request(&key1, &cert, "s2", &c, "phone-r", Some(inv2.token_b64()));
        let PairOutcome::PendingApproval(ap2) = state.verify_pair_request("s2", &c, &r2, 140).unwrap() else {
            panic!("expected pending");
        };
        state.approve("phone-r", &ap2.key_fingerprint_short, 150).unwrap();
        assert!(state.revoke("phone-r").unwrap());

        for req in [
            sign_pair_request(&key1, &cert, "s3", &c, "never-seen", None),
            sign_pair_request(&key1, &cert, "s3", &c, "phone-r", None),
            sign_pair_request(&key2, &cert, "s3", &c, "phone-a", None),
        ] {
            let err = state.verify_pair_request("s3", &c, &req, 200).unwrap_err();
            assert_eq!(err, PairingError::Denied);
            assert_eq!(err.reason_code(), ReasonCode::Denied);
        }
    }

    #[test]
    fn identity_change_requires_invite_and_fresh_approval() {
        let cert = [3u8; HASH_LEN];
        let c1 = [4u8; HASH_LEN];
        let c2 = [5u8; HASH_LEN];
        let key1 = gen_p256_key();
        let key2 = gen_p256_key();
        let mut state = PairingState::new(cert);
        let issued = state.issue_invitation(100, 5_000_000_000).unwrap();
        let req1 = sign_pair_request(&key1, &cert, "s1", &c1, "phone-a", Some(issued.token_b64()));
        let PairOutcome::PendingApproval(ap) = state.verify_pair_request("s1", &c1, &req1, 200).unwrap()
        else {
            panic!("expected pending");
        };
        assert!(!ap.is_identity_change);
        assert!(!ap.was_revoked);
        state.approve("phone-a", &ap.key_fingerprint_short, 250).unwrap();

        // Without invite, mismatched key returns generic Denied (no oracle).
        let swap_no_invite = sign_pair_request(&key2, &cert, "s2", &c2, "phone-a", None);
        assert_eq!(
            state.verify_pair_request("s2", &c2, &swap_no_invite, 300).unwrap_err(),
            PairingError::Denied
        );

        // With valid invite, mismatched key triggers IdentityChanged and preserves original key.
        let swap_inv = state.issue_invitation(300, 5_000_000_000).unwrap();
        let swap = sign_pair_request(&key2, &cert, "s2", &c2, "phone-a", Some(swap_inv.token_b64()));
        let PairOutcome::IdentityChanged(ap2) = state.verify_pair_request("s2", &c2, &swap, 305).unwrap()
        else {
            panic!("expected identity change");
        };
        assert!(ap2.is_identity_change);
        assert!(!ap2.was_revoked);
        assert!(state.invitation().unwrap().used);

        let orig = sign_pair_request(&key1, &cert, "s3", &c2, "phone-a", None);
        assert!(matches!(
            state.verify_pair_request("s3", &c2, &orig, 310).unwrap(),
            PairOutcome::AcceptedReturning { .. }
        ));
        assert_eq!(
            state.approve("phone-a", "0000000000000000", 320).unwrap_err(),
            PairingError::ApprovalKeyMismatch
        );
        state.approve("phone-a", &ap2.key_fingerprint_short, 330).unwrap();

        let swap_return = sign_pair_request(&key2, &cert, "s4", &c2, "phone-a", None);
        assert!(matches!(
            state.verify_pair_request("s4", &c2, &swap_return, 340).unwrap(),
            PairOutcome::AcceptedReturning { .. }
        ));
        let orig_s5 = sign_pair_request(&key1, &cert, "s5", &c2, "phone-a", None);
        assert_eq!(state.verify_pair_request("s5", &c2, &orig_s5, 350).unwrap_err(), PairingError::Denied);
    }

    #[test]
    fn explicit_denial_ip_change_and_revoked_repair_opt_in() {
        let cert = [7u8; HASH_LEN];
        let c = [8u8; HASH_LEN];
        let key = gen_p256_key();
        let mut state = PairingState::new(cert);
        let inv1 = state.issue_invitation(100, 5_000_000_000).unwrap();
        let qr2 = state.on_ip_change(Ipv4Addr::new(10, 0, 0, 9), 9443, 200, 5_000_000_000).unwrap();
        assert_eq!(qr2.parse_cert_sha256().unwrap(), cert);
        assert_eq!(
            state.on_ip_change(Ipv4Addr::UNSPECIFIED, 9443, 200, 5_000_000_000).unwrap_err(),
            PairingError::InvalidAddress
        );
        let old_req = sign_pair_request(&key, &cert, "s1", &c, "p1", Some(inv1.token_b64()));
        assert_eq!(
            state.verify_pair_request("s1", &c, &old_req, 250).unwrap_err(),
            PairingError::InvalidInvitation
        );
        let new_req = sign_pair_request(&key, &cert, "s1", &c, "p1", Some(qr2.invite.clone()));
        assert!(matches!(
            state.verify_pair_request("s1", &c, &new_req, 260).unwrap(),
            PairOutcome::PendingApproval(_)
        ));
        state.deny("p1").unwrap();
        assert_eq!(state.device_count(), 0);
        assert_eq!(state.take_resolution("s1"), PendingResolution::Denied);

        // Pair, approve, revoke, then re-pair with fresh invite: requires approve_revoked().
        let inv3 = state.issue_invitation(300, 5_000_000_000).unwrap();
        let req3 = sign_pair_request(&key, &cert, "s3", &c, "p1", Some(inv3.token_b64()));
        let PairOutcome::PendingApproval(ap3) = state.verify_pair_request("s3", &c, &req3, 310).unwrap()
        else {
            panic!("expected pending");
        };
        state.approve("p1", &ap3.key_fingerprint_short, 320).unwrap();
        assert!(state.revoke("p1").unwrap());
        assert_eq!(state.device_count(), 0);
        assert!(state.is_revoked("p1"));

        let inv4 = state.issue_invitation(400, 5_000_000_000).unwrap();
        let req4 = sign_pair_request(&key, &cert, "s4", &c, "p1", Some(inv4.token_b64()));
        let PairOutcome::PendingApproval(ap4) = state.verify_pair_request("s4", &c, &req4, 410).unwrap()
        else {
            panic!("expected pending");
        };
        assert!(ap4.was_revoked);
        assert_eq!(state.approve("p1", &ap4.key_fingerprint_short, 420).unwrap_err(), PairingError::Revoked);
        assert!(state.is_revoked("p1"));
        assert_eq!(
            state.approve_revoked("p1", "0000000000000000", 425).unwrap_err(),
            PairingError::ApprovalKeyMismatch
        );
        state.approve_revoked("p1", &ap4.key_fingerprint_short, 430).unwrap();
        assert!(!state.is_revoked("p1"));
        assert_eq!(state.device_count(), 1);
    }

    #[test]
    fn capacity_checks_do_not_burn_invite_and_pending_is_session_scoped() {
        let cert = [9u8; HASH_LEN];
        let c = [10u8; HASH_LEN];
        let mut state = PairingState::new(cert);
        for i in 0..MAX_PENDING {
            let key = gen_p256_key();
            let inv = state.issue_invitation(100, 5_000_000_000).unwrap();
            let req = sign_pair_request(
                &key,
                &cert,
                &format!("s-{i}"),
                &c,
                &format!("p-{i}"),
                Some(inv.token_b64()),
            );
            assert!(matches!(
                state.verify_pair_request(&format!("s-{i}"), &c, &req, 110).unwrap(),
                PairOutcome::PendingApproval(_)
            ));
        }
        let extra_key = gen_p256_key();
        let extra_inv = state.issue_invitation(100, 5_000_000_000).unwrap();
        let extra_req =
            sign_pair_request(&extra_key, &cert, "s-over", &c, "p-over", Some(extra_inv.token_b64()));
        assert_eq!(
            state.verify_pair_request("s-over", &c, &extra_req, 110).unwrap_err(),
            PairingError::TooManyPending
        );
        // Invite was NOT burned by TooManyPending.
        assert!(!state.invitation().unwrap().used);

        // Session-scoped clear cancels only s-0, leaving s-1 intact.
        state.clear_pending_for_session("s-0");
        assert!(state.pending.contains_key("s-1"));
        assert!(matches!(
            state.verify_pair_request("s-over", &c, &extra_req, 110).unwrap(),
            PairOutcome::PendingApproval(_)
        ));
        assert!(state.invitation().unwrap().used);

        for ap in state.pending_approvals() {
            state.approve(&ap.device_id, &ap.key_fingerprint_short, 120).unwrap();
        }
        for i in state.device_count()..MAX_PAIRED_DEVICES {
            let key = gen_p256_key();
            let inv = state.issue_invitation(100, 5_000_000_000).unwrap();
            let sid = format!("sd-{i}");
            let req = sign_pair_request(&key, &cert, &sid, &c, &format!("pd-{i}"), Some(inv.token_b64()));
            let PairOutcome::PendingApproval(ap) = state.verify_pair_request(&sid, &c, &req, 110).unwrap()
            else {
                panic!("expected pending");
            };
            state.approve(&ap.device_id, &ap.key_fingerprint_short, 120).unwrap();
        }
        assert_eq!(state.device_count(), MAX_PAIRED_DEVICES);
        let over_inv = state.issue_invitation(100, 5_000_000_000).unwrap();
        let over_req = sign_pair_request(&extra_key, &cert, "s-33", &c, "p-33", Some(over_inv.token_b64()));
        assert_eq!(
            state.verify_pair_request("s-33", &c, &over_req, 110).unwrap_err(),
            PairingError::TooManyDevices
        );
        assert!(!state.invitation().unwrap().used);

        state.revoke("pd-10").unwrap();
        let json = state.store().to_json().unwrap();
        let restored = PairingStore::from_json(&json).unwrap();
        assert_eq!(&restored, state.store());
        assert_eq!(
            PairingStore::from_json(&"x".repeat(MAX_STORE_BYTES + 1)).unwrap_err(),
            PairingError::TooLarge
        );
        assert_eq!(
            PairingStore::from_json(r#"{"v":2,"devices":{},"revoked":[]}"#).unwrap_err(),
            PairingError::UnsupportedVersion
        );
        let bad_key = URL_SAFE_NO_PAD.encode([0x02u8; PUBLIC_KEY_SEC1_LEN]);
        assert_eq!(
            PairingStore::from_json(&format!(
                r#"{{"v":1,"devices":{{"d1":{{"device_id":"d1","public_key":"{bad_key}","paired_at_ns":"1","last_seen_ns":"1"}}}},"revoked":[]}}"#
            ))
            .unwrap_err(),
            PairingError::InvalidPublicKey
        );
        let good_key = URL_SAFE_NO_PAD.encode(extra_key.public_key().as_ref());
        assert_eq!(
            PairingStore::from_json(&format!(
                r#"{{"v":1,"devices":{{"d1":{{"device_id":"d2","public_key":"{good_key}","paired_at_ns":"1","last_seen_ns":"1"}}}},"revoked":[]}}"#
            ))
            .unwrap_err(),
            PairingError::InvalidDeviceId
        );
        assert_eq!(
            PairingStore::from_json(&format!(
                r#"{{"v":1,"devices":{{"d1":{{"device_id":"d1","public_key":"{good_key}","paired_at_ns":"1","last_seen_ns":"1"}}}},"revoked":["d1"]}}"#
            ))
            .unwrap_err(),
            PairingError::InvalidDeviceId
        );
    }

    #[test]
    fn pending_guard_and_expiry_purge_and_revoke_limit() {
        let cert = [5u8; HASH_LEN];
        let c = [6u8; HASH_LEN];
        let key = gen_p256_key();
        let pairing = Arc::new(Mutex::new(PairingState::new(cert)));

        // PendingGuard cleans up on drop without disarm().
        {
            let mut g = pairing.lock().unwrap();
            let inv = g.issue_invitation(100, 5_000_000_000).unwrap();
            let req = sign_pair_request(&key, &cert, "sg-1", &c, "dev-g", Some(inv.token_b64()));
            assert!(matches!(
                g.verify_pair_request("sg-1", &c, &req, 110).unwrap(),
                PairOutcome::PendingApproval(_)
            ));
        }
        {
            let _guard = PendingGuard::new(&pairing, "sg-1".to_string());
        }
        assert!(pairing.lock().unwrap().pending_approvals().is_empty());

        // Expired pending entry purges automatically.
        {
            let mut g = pairing.lock().unwrap();
            let inv = g.issue_invitation(100, 5_000_000_000).unwrap();
            let req = sign_pair_request(&key, &cert, "sg-2", &c, "dev-exp", Some(inv.token_b64()));
            assert!(matches!(
                g.verify_pair_request_with_ttl("sg-2", &c, &req, 110, Duration::from_millis(15)).unwrap(),
                PairOutcome::PendingApproval(_)
            ));
            thread::sleep(Duration::from_millis(25));
            assert!(g.pending_approvals().is_empty());
        }

        // Revocation refuses silently dropping past MAX_REVOKED_DEVICES.
        let mut g = pairing.lock().unwrap();
        for i in 0..MAX_REVOKED_DEVICES {
            g.revoke(&format!("rev-{i}")).unwrap();
        }
        assert_eq!(g.revoke("rev-overflow").unwrap_err(), PairingError::TooManyRevoked);
    }

    #[test]
    fn diagnose_udp_blocked_redacts_and_recommends_droidcam() {
        let ok = diagnose_udp_blocked(true, 100, 0);
        assert!(!ok.is_blocked());
        for d in [
            diagnose_udp_blocked(false, 0, 2),
            diagnose_udp_blocked(false, 0, 0),
            diagnose_udp_blocked(true, 0, 0),
        ] {
            assert!(d.is_blocked());
            let msg = d.message();
            assert!(msg.contains("DroidCam"), "{msg}");
            assert!(!msg.to_ascii_lowercase().contains("public"), "{msg}");
            assert!(!msg.contains("192.168"), "{msg}");
        }
    }

    #[test]
    fn debug_and_display_redact_all_sensitive_material() {
        let id = ServerIdentity::generate().unwrap();
        let mut state = PairingState::new(*id.cert_sha256());
        let issued = state.issue_invitation(100, 5_000_000_000).unwrap();
        let qr = issued.to_qr_payload(Ipv4Addr::new(10, 42, 7, 9), 8443, id.cert_sha256()).unwrap();
        let key = gen_p256_key();
        let challenge = [0xCDu8; HASH_LEN];
        let pc = PairChallenge::from_raw("secret-sess".into(), &challenge).unwrap();
        let req = sign_pair_request(
            &key,
            id.cert_sha256(),
            "secret-sess",
            &challenge,
            "secret-dev",
            Some(issued.token_b64()),
        );
        let outcome_pending = state.verify_pair_request("secret-sess", &challenge, &req, 150).unwrap();
        let PairOutcome::PendingApproval(ref ap) = outcome_pending else {
            panic!("expected pending");
        };
        let fp = ap.key_fingerprint_short.clone();
        state.approve("secret-dev", &fp, 200).unwrap();
        let outcome_ret = PairOutcome::AcceptedReturning { device_id: "secret-dev".to_string() };
        let outcome_chg = PairOutcome::IdentityChanged(ap.clone());
        let dev = state.store().devices().get("secret-dev").unwrap();
        let resp = PairResponse::denied("secret-sess".into(), ReasonCode::InvalidSignature);

        let all_debug = format!(
            "{id:?} {issued:?} {qr:?} {qr} {pc:?} {req:?} {ap:?} {outcome_pending:?} {outcome_ret:?} {outcome_chg:?} {dev:?} {dev} {resp:?} {state:?} {:?} {:?} {} {}",
            state.store(),
            state.invitation().unwrap(),
            PairingError::InvalidSignature,
            SignallingError::BindFailed
        );
        for secret in [
            "10.42.7.9",
            &id.cert_sha256_b64(),
            &issued.token_b64(),
            &pc.challenge,
            &req.public_key,
            &req.signature,
            "secret-sess",
            "secret-dev",
            &fp,
            "v=0",
        ] {
            assert!(!all_debug.contains(secret), "leaked {secret:?} in {all_debug}");
        }
    }

    #[test]
    fn server_bind_refuses_bad_addresses_and_peer_policy_rejects_outside_subnet() {
        let stop = Arc::new(AtomicBool::new(false));
        let lan = LanPolicy::new(Ipv4Addr::new(10, 1, 2, 3), 24, false).unwrap();
        for bad in [
            Ipv4Addr::UNSPECIFIED,
            Ipv4Addr::new(224, 0, 0, 1),
            Ipv4Addr::BROADCAST,
            Ipv4Addr::LOCALHOST,
            Ipv4Addr::new(10, 1, 3, 4),
        ] {
            let id = ServerIdentity::generate().unwrap();
            let pairing = Arc::new(Mutex::new(PairingState::new(*id.cert_sha256())));
            let err = SignallingServer::bind(bad, 0, lan, id, pairing, Arc::clone(&stop)).err().unwrap();
            assert_eq!(err, SignallingError::InvalidBindAddress, "bad={bad}");
        }
        assert!(peer_ipv4_allowed(
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(10, 1, 2, 99), 5000)),
            &lan
        )
        .is_some());
        assert!(peer_ipv4_allowed(
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(10, 1, 3, 99), 5000)),
            &lan
        )
        .is_none());
        assert!(
            peer_ipv4_allowed(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 5000)), &lan).is_none()
        );
        assert!(peer_ipv4_allowed("[::1]:5000".parse::<SocketAddr>().unwrap(), &lan).is_none());
    }

    #[test]
    fn connection_budget_reserves_slot_and_caps_unauth_per_ip() {
        let mut budget = ConnectionBudget::default();
        let ip1 = Ipv4Addr::new(10, 0, 0, 1);
        let ip2 = Ipv4Addr::new(10, 0, 0, 2);
        let ip3 = Ipv4Addr::new(10, 0, 0, 3);
        let ip4 = Ipv4Addr::new(10, 0, 0, 4);
        assert!(budget.try_acquire(ip1));
        assert!(!budget.try_acquire(ip1), "second unauth from same IP must fail");
        assert!(budget.try_acquire(ip2));
        assert!(budget.try_acquire(ip3));
        // 3 unauth active leaves 1 slot reserved.
        assert!(!budget.try_acquire(ip4));
        budget.promote(ip1);
        // After ip1 promotes to authenticated, ip4 can use an unauth slot.
        assert!(budget.try_acquire(ip4));
        budget.release(ip1, true);
        budget.release(ip2, false);
        budget.release(ip3, false);
        budget.release(ip4, false);
        assert_eq!(budget.total, 0);
        assert_eq!(budget.unauth_total, 0);
    }

    #[test]
    fn slowloris_handshake_times_out_at_deadline_and_stop_joins() {
        let (mut server, _id, _pairing, _stop) = start_test_server_with_timeout(Duration::from_millis(250));
        let port = server.local_port();
        let mut raw = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
        let _ = raw.set_read_timeout(Some(Duration::from_millis(100)));
        let start = Instant::now();
        let mut closed = false;
        while start.elapsed() < Duration::from_millis(1500) {
            if raw.write_all(&[0x16]).is_err() {
                closed = true;
                break;
            }
            let mut buf = [0u8; 16];
            if matches!(raw.read(&mut buf), Ok(0)) {
                closed = true;
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }
        assert!(closed, "slowloris trickle socket must be closed at handshake deadline");
        assert!(start.elapsed() < Duration::from_millis(1500));
        server.stop();
        assert_eq!(server.active_connections(), 0);
    }

    #[test]
    fn full_accepted_queue_does_not_block_stop() {
        let tls_id = ServerIdentity::generate().unwrap();
        let pin = *tls_id.cert_sha256();
        let pairing = Arc::new(Mutex::new(PairingState::new(pin)));
        let stop = Arc::new(AtomicBool::new(false));
        let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let budget = Arc::new(Mutex::new(ConnectionBudget::default()));
        // Zero-capacity channel simulates an already full accepted_rx queue.
        let (tx, _rx) = mpsc::sync_channel(0);

        let key = gen_p256_key();
        let invite = pairing.lock().unwrap().issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let pairing_srv = Arc::clone(&pairing);
        let stop_srv = Arc::clone(&stop);
        let server_thread = thread::spawn(move || {
            let (stream, peer) = listener.accept().unwrap();
            let ip = peer_ipv4_allowed(peer, &loopback_policy()).unwrap();
            let guard = ConnGuard::try_acquire(&budget, ip).unwrap();
            handle_connection(
                stream,
                guard,
                tls_id.tls_config(),
                pairing_srv,
                stop_srv,
                tx,
                HANDSHAKE_TIMEOUT,
                None,
                None,
            );
        });

        let mut ws = connect_wss(port, WS_PATH, pin).unwrap();
        let ch = PairChallenge::decode(&read_text(&mut ws)).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let req = sign_pair_request(&key, &pin, &ch.session, &ch_raw, "phone-full", Some(invite.token_b64()));
        ws.send(Message::Text(req.encode().unwrap().into())).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Pending);
        let ap = pairing.lock().unwrap().pending_approvals().pop().unwrap();
        pairing.lock().unwrap().approve(&ap.device_id, &ap.key_fingerprint_short, unix_now_ns()).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Accepted);
        assert!(matches!(ws.read(), Ok(Message::Close(_)) | Err(_)));
        stop.store(true, Ordering::Release);
        server_thread.join().unwrap();
    }

    #[test]
    fn wss_e2e_pair_exchange_proto_vector_and_return_reconnect() {
        let (mut server, id, pairing, _stop) = start_test_server();
        let port = server.local_port();
        let pin = *id.cert_sha256();
        let invite = pairing.lock().unwrap().issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let key = gen_p256_key();

        let mut ws = connect_wss(port, WS_PATH, pin).unwrap();
        let ch = PairChallenge::decode(&read_text(&mut ws)).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let req = sign_pair_request(&key, &pin, &ch.session, &ch_raw, "phone-e2e", Some(invite.token_b64()));
        ws.send(Message::Text(req.encode().unwrap().into())).unwrap();

        let pending = PairResponse::decode(&read_text(&mut ws)).unwrap();
        assert_eq!(pending.status, PairStatus::Pending);
        assert_eq!(pending.reason_code, None);

        let ap = pairing.lock().unwrap().pending_approvals().pop().unwrap();
        pairing.lock().unwrap().approve(&ap.device_id, &ap.key_fingerprint_short, unix_now_ns()).unwrap();
        let accepted = PairResponse::decode(&read_text(&mut ws)).unwrap();
        assert_eq!(accepted.status, PairStatus::Accepted);

        let session = server.accept_timeout(Duration::from_secs(2)).unwrap();
        let vectors: Value = serde_json::from_str(include_str!("proto_vectors.json")).unwrap();
        let ping_text = vectors["ping"].to_string();
        let pong_text = vectors["pong"].to_string();
        ws.send(Message::Text(ping_text.clone().into())).unwrap();
        let (_, got_ping) = session.rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(proto::decode(&got_ping).unwrap(), proto::decode(&ping_text).unwrap());

        session.tx.try_send(pong_text.clone()).unwrap();
        let got_pong = read_text(&mut ws);
        assert_eq!(proto::decode(&got_pong).unwrap(), proto::decode(&pong_text).unwrap());

        // Returning reconnect on same device_id evicts the prior active session cleanly.
        let mut ws2 = connect_wss(port, WS_PATH, pin).unwrap();
        let ch2 = PairChallenge::decode(&read_text(&mut ws2)).unwrap();
        let ch2_raw = decode_b64url_exact::<HASH_LEN>(&ch2.challenge).unwrap();
        let req2 = sign_pair_request(&key, &pin, &ch2.session, &ch2_raw, "phone-e2e", None);
        ws2.send(Message::Text(req2.encode().unwrap().into())).unwrap();
        let accepted2 = PairResponse::decode(&read_text(&mut ws2)).unwrap();
        assert_eq!(accepted2.status, PairStatus::Accepted);
        let _s2 = server.accept_timeout(Duration::from_secs(2)).unwrap();
        let evicted = loop {
            match ws.read() {
                Ok(Message::Close(_)) | Err(_) => break true,
                Ok(Message::Ping(_) | Message::Pong(_)) => continue,
                Ok(other) => panic!("expected old session close on reconnect, got {other:?}"),
            }
        };
        assert!(evicted);
        let _ = ws2.close(None);
        server.stop();
    }

    #[test]
    fn wss_e2e_rejects_wrong_cert_pin_wrong_path_and_query_string() {
        let (mut server, id, _pairing, _stop) = start_test_server();
        let port = server.local_port();
        assert!(connect_wss(port, WS_PATH, [0xFFu8; HASH_LEN]).is_err());
        assert!(connect_wss(port, "/wrong", *id.cert_sha256()).is_err());
        assert!(connect_wss(port, "/rtc?x=1", *id.cert_sha256()).is_err());
        server.stop();
    }

    #[test]
    fn wss_e2e_revocation_closes_active_session_and_blocks_reconnect_generically() {
        let (mut server, id, pairing, _stop) = start_test_server();
        let port = server.local_port();
        let pin = *id.cert_sha256();
        let invite = pairing.lock().unwrap().issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let key = gen_p256_key();

        let mut ws = connect_wss(port, WS_PATH, pin).unwrap();
        let ch = PairChallenge::decode(&read_text(&mut ws)).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let req = sign_pair_request(&key, &pin, &ch.session, &ch_raw, "phone-rev", Some(invite.token_b64()));
        ws.send(Message::Text(req.encode().unwrap().into())).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Pending);
        let ap = pairing.lock().unwrap().pending_approvals().pop().unwrap();
        pairing.lock().unwrap().approve(&ap.device_id, &ap.key_fingerprint_short, unix_now_ns()).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Accepted);
        let _session = server.accept_timeout(Duration::from_secs(2)).unwrap();

        assert!(pairing.lock().unwrap().revoke("phone-rev").unwrap());
        let closed = loop {
            match ws.read() {
                Ok(Message::Close(_)) | Err(_) => break true,
                Ok(Message::Ping(_) | Message::Pong(_)) => continue,
                Ok(other) => panic!("expected close after revocation, got {other:?}"),
            }
        };
        assert!(closed);
        drop(ws);
        wait_for_connections(&server, 0);

        let mut ws2 = connect_wss(port, WS_PATH, pin).unwrap();
        let ch2 = PairChallenge::decode(&read_text(&mut ws2)).unwrap();
        let ch2_raw = decode_b64url_exact::<HASH_LEN>(&ch2.challenge).unwrap();
        let req2 = sign_pair_request(&key, &pin, &ch2.session, &ch2_raw, "phone-rev", None);
        ws2.send(Message::Text(req2.encode().unwrap().into())).unwrap();
        let denied = PairResponse::decode(&read_text(&mut ws2)).unwrap();
        assert_eq!(denied.status, PairStatus::Denied);
        assert_eq!(denied.reason_code, Some(ReasonCode::Denied));
        server.stop();
    }

    #[test]
    fn wss_e2e_pre_auth_4kb_limit_raises_to_64kb_post_auth() {
        let (mut server, id, pairing, _stop) = start_test_server();
        let port = server.local_port();
        let pin = *id.cert_sha256();

        // Pre-auth 4097-byte frame rejected by WS config before JSON parsing.
        let mut ws_pre = connect_wss(port, WS_PATH, pin).unwrap();
        let _ch = PairChallenge::decode(&read_text(&mut ws_pre)).unwrap();
        let _ = ws_pre.send(Message::Text("a".repeat(MAX_HANDSHAKE_MESSAGE_BYTES + 1).into()));
        assert!(matches!(ws_pre.read(), Ok(Message::Close(_)) | Err(_)));
        drop(ws_pre);
        wait_for_connections(&server, 0);

        // Post-auth accepts >4KB (16KB) and rejects >64KB (65537B).
        let invite = pairing.lock().unwrap().issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let key = gen_p256_key();
        let mut ws = connect_wss(port, WS_PATH, pin).unwrap();
        let ch = PairChallenge::decode(&read_text(&mut ws)).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let req = sign_pair_request(&key, &pin, &ch.session, &ch_raw, "phone-big", Some(invite.token_b64()));
        ws.send(Message::Text(req.encode().unwrap().into())).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Pending);
        let ap = pairing.lock().unwrap().pending_approvals().pop().unwrap();
        pairing.lock().unwrap().approve(&ap.device_id, &ap.key_fingerprint_short, unix_now_ns()).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Accepted);
        let session = server.accept_timeout(Duration::from_secs(2)).unwrap();

        let big_ok = "k".repeat(16 * 1024);
        ws.send(Message::Text(big_ok.clone().into())).unwrap();
        assert_eq!(session.rx.recv_timeout(Duration::from_secs(2)).unwrap().1, big_ok);

        let _ = ws.send(Message::Text("b".repeat(MAX_MESSAGE_BYTES + 1).into()));
        assert!(matches!(ws.read(), Ok(Message::Close(_)) | Err(_)));
        server.stop();
    }

    pub(in crate::phone_rtc) type ClientWs = WebSocket<StreamOwned<ClientConnection, TcpStream>>;

    /// Connects and asks to pair as `device_id`. Returns the socket, before any answer, and the session ID.
    pub(in crate::phone_rtc) fn request_session(
        port: u16,
        pin: [u8; HASH_LEN],
        key: &EcdsaKeyPair,
        device_id: &str,
        invite: Option<String>,
    ) -> Result<(ClientWs, String), String> {
        let mut ws = connect_wss(port, WS_PATH, pin)?;
        let first = ws.read().map_err(|e| e.to_string())?;
        let ch = PairChallenge::decode(first.to_text().unwrap()).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let req = sign_pair_request(key, &pin, &ch.session, &ch_raw, device_id, invite);
        ws.send(Message::Text(req.encode().unwrap().into())).map_err(|e| e.to_string())?;
        Ok((ws, ch.session))
    }

    /// A host at which the unknown `device_id` asks for approval.
    pub(in crate::phone_rtc) fn asking(device_id: &str, key: &EcdsaKeyPair) -> PairingState {
        let (pin, challenge) = ([1; HASH_LEN], [2; HASH_LEN]);
        let mut state = PairingState::new(pin);
        let invite = state.issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let req = sign_pair_request(key, &pin, "s", &challenge, device_id, Some(invite.token_b64()));
        state.verify_pair_request("s", &challenge, &req, unix_now_ns()).unwrap();
        state
    }

    /// The store file of a host that has paired `device_id`.
    pub(in crate::phone_rtc) fn store_with(device_id: &str, key: &EcdsaKeyPair) -> String {
        let mut state = asking(device_id, key);
        let ap = state.pending_approvals().pop().unwrap();
        state.approve(&ap.device_id, &ap.key_fingerprint_short, unix_now_ns()).unwrap();
        state.store().to_json().unwrap()
    }

    /// Pairs a new phone and returns its socket with the host side of the session.
    fn open_paired_session(
        server: &SignallingServer,
        pairing: &Arc<Mutex<PairingState>>,
        device_id: &str,
    ) -> (ClientWs, AcceptedSession) {
        let pin = *pairing.lock().unwrap().cert_sha256();
        let invite = pairing.lock().unwrap().issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let mut ws = connect_wss(server.local_port(), WS_PATH, pin).unwrap();
        let ch = PairChallenge::decode(&read_text(&mut ws)).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let key = gen_p256_key();
        let req = sign_pair_request(&key, &pin, &ch.session, &ch_raw, device_id, Some(invite.token_b64()));
        ws.send(Message::Text(req.encode().unwrap().into())).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Pending);
        let ap = pairing.lock().unwrap().pending_approvals().pop().unwrap();
        pairing.lock().unwrap().approve(&ap.device_id, &ap.key_fingerprint_short, unix_now_ns()).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Accepted);
        (ws, server.accept_timeout(Duration::from_secs(2)).unwrap())
    }

    /// Time until the host side of the session is closed; it must not deliver anything before that.
    fn time_to_close(session: &AcceptedSession) -> Duration {
        let start = Instant::now();
        let end = session.rx.recv_timeout(Duration::from_secs(3));
        assert_eq!(end, Err(mpsc::RecvTimeoutError::Disconnected));
        start.elapsed()
    }

    #[test]
    fn session_round_trips_do_not_wait_for_a_poll_interval() {
        let (mut server, _id, pairing, _stop) = start_test_server();
        let (mut ws, session) = open_paired_session(&server, &pairing, "phone-rtt");
        let phone = thread::spawn(move || {
            while let Ok(Message::Text(text)) = ws.read() {
                ws.send(Message::Text(text)).unwrap();
            }
        });
        let mut trips: Vec<Duration> = (0..50)
            .map(|i| {
                // Pings leave while the session loop is idle; back-to-back trips would catch it awake.
                thread::sleep(Duration::from_millis(5));
                let text = format!("round trip {i}");
                let start = Instant::now();
                session.tx.try_send(text.clone()).unwrap();
                assert_eq!(session.rx.recv_timeout(Duration::from_secs(2)).unwrap().1, text);
                start.elapsed()
            })
            .collect();
        trips.sort();
        println!("session round trip: median {:?}, max {:?}", trips[25], trips[49]);
        assert!(trips[25] < Duration::from_millis(5), "median {:?}", trips[25]);
        server.stop();
        phone.join().unwrap();
    }

    #[test]
    fn a_burst_from_the_host_is_sent_without_waiting_between_batches() {
        let (mut server, _id, pairing, _stop) = start_test_server();
        let (mut ws, session) = open_paired_session(&server, &pairing, "phone-burst");
        let mut bursts: Vec<Duration> = (0..20)
            .map(|_| {
                let start = Instant::now();
                for i in 0..SESSION_QUEUE_CAPACITY {
                    session.tx.try_send(i.to_string()).unwrap();
                }
                for i in 0..SESSION_QUEUE_CAPACITY {
                    assert_eq!(read_text(&mut ws), i.to_string());
                }
                start.elapsed()
            })
            .collect();
        bursts.sort();
        println!("burst: median {:?}, max {:?}", bursts[10], bursts[19]);
        // Three waits between four batches took at least 75 ms.
        assert!(bursts[10] < Duration::from_millis(50), "median {:?}", bursts[10]);
        server.stop();
    }

    #[test]
    fn a_flooding_phone_is_held_back_and_cut_off_after_the_time_limit() {
        let (mut server, _id, pairing, _stop) = start_test_server();
        let (mut ws, session) = open_paired_session(&server, &pairing, "phone-flood");
        // Nothing reads `session.rx`, so the host must stop reading instead of buffering this.
        let text = "f".repeat(1024);
        let start = Instant::now();
        let sent = (0..100_000).take_while(|_| ws.send(Message::Text(text.clone().into())).is_ok()).count();
        assert!(sent < 100_000, "the host kept accepting messages");
        assert!(start.elapsed() >= QUEUE_FULL_TIMEOUT, "cut off after {:?}", start.elapsed());
        wait_for_connections(&server, 0);
        assert_eq!(session.rx.iter().count(), SESSION_QUEUE_CAPACITY);
        server.stop();
    }

    #[test]
    fn a_burst_waits_for_a_busy_host() {
        const BURST: usize = 800;
        let (mut server, _id, pairing, _stop) = start_test_server();
        let (mut ws, session) = open_paired_session(&server, &pairing, "phone-burst-in");
        for i in 0..BURST {
            ws.send(Message::Text(i.to_string().into())).unwrap();
        }
        thread::sleep(Duration::from_millis(500));
        // The other direction goes on.
        session.tx.try_send("still here".into()).unwrap();
        assert_eq!(read_text(&mut ws), "still here");
        let busy_until = now_ns();
        let got: Vec<(i64, String)> =
            (0..BURST).map(|_| session.rx.recv_timeout(Duration::from_secs(2)).unwrap()).collect();
        assert!(got.iter().enumerate().all(|(i, (_, text))| *text == i.to_string()));
        // The message that did not fit keeps the time at which it was read, too.
        let waited = got.iter().take_while(|(arrived_ns, _)| *arrived_ns < busy_until).count();
        assert_eq!(waited, SESSION_QUEUE_CAPACITY + 1);
        server.stop();
    }

    #[test]
    fn the_last_message_of_the_host_arrives_while_the_phone_still_sends() {
        let (mut server, _id, pairing, _stop) = start_test_server();
        for i in 0..5 {
            let (mut ws, session) = open_paired_session(&server, &pairing, &format!("phone-{i}"));
            let AcceptedSession { rx, tx, .. } = session;
            tx.try_send("the last word".into()).unwrap();
            drop(tx);
            // Without a reader at the host these would reset the connection, and the phone would lose
            // what it has not read yet.
            for _ in 0..10 {
                thread::sleep(Duration::from_millis(5));
                let _ = ws.send(Message::Text("one more".into()));
            }
            assert_eq!(read_text(&mut ws), "the last word");
            assert!(matches!(ws.read(), Ok(Message::Close(_))));
            let _ = ws.flush();
            drop(ws);
            while rx.recv_timeout(Duration::from_secs(3)) != Err(mpsc::RecvTimeoutError::Disconnected) {}
        }
        server.stop();
    }

    #[test]
    fn stop_and_revocation_end_an_idle_session_promptly() {
        let (mut server, _id, pairing, _stop) = start_test_server();
        let (_ws, session) = open_paired_session(&server, &pairing, "phone-revoked");
        thread::sleep(Duration::from_millis(150));
        assert!(pairing.lock().unwrap().revoke("phone-revoked").unwrap());
        let revoked = time_to_close(&session);
        wait_for_connections(&server, 0);

        let (_ws, session) = open_paired_session(&server, &pairing, "phone-stopped");
        thread::sleep(Duration::from_millis(150));
        let start = Instant::now();
        server.stop();
        let stopped = start.elapsed();
        println!("idle session closed after: revocation {revoked:?}, stop {stopped:?}");
        assert_eq!(time_to_close(&session).as_millis(), 0, "stop must join the session thread");
        // About 60 ms is normal; a starved machine has needed more than a second.
        assert!(revoked < Duration::from_secs(3), "revocation took {revoked:?}");
        assert!(stopped < Duration::from_secs(3), "stop took {stopped:?}");
    }

    #[test]
    fn stop_is_prompt_while_a_phone_that_stopped_reading_blocks_a_write() {
        let (mut server, _id, pairing, _stop) = start_test_server();
        let (_ws, session) = open_paired_session(&server, &pairing, "phone-stalled");
        let text = "w".repeat(MAX_MESSAGE_BYTES);
        let mut last_accepted = Instant::now();
        // The queue staying full for this long means the loop is stuck on a full socket.
        while last_accepted.elapsed() < Duration::from_millis(300) {
            match session.tx.try_send(text.clone()) {
                Ok(()) => last_accepted = Instant::now(),
                Err(mpsc::TrySendError::Full(_)) => thread::sleep(Duration::from_millis(5)),
                Err(e) => panic!("session closed too early: {e}"),
            }
        }
        let start = Instant::now();
        server.stop();
        let stopped = start.elapsed();
        println!("stalled session closed after stop: {stopped:?}");
        assert!(stopped < HANDSHAKE_TIMEOUT / 2, "stop waited for the write deadline: {stopped:?}");
    }

    fn identity_test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("taff-identity-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn wss_e2e_paired_phone_reconnects_after_a_host_restart() {
        let dir = identity_test_dir("restart");
        let (identity_path, store_path) = (dir.join("phones.identity.json"), dir.join("phones.json"));
        let launch = || {
            let (identity, created) = ServerIdentity::load_or_create(&identity_path, false).unwrap();
            let pin = *identity.cert_sha256();
            let store = match fs::read_to_string(&store_path) {
                Ok(json) => PairingStore::from_json(&json).unwrap(),
                Err(_) => PairingStore::new(),
            };
            let pairing = Arc::new(Mutex::new(PairingState::with_store(pin, store)));
            let stop = Arc::new(AtomicBool::new(false));
            let policy = loopback_policy();
            let server =
                SignallingServer::bind(Ipv4Addr::LOCALHOST, 0, policy, identity, Arc::clone(&pairing), stop)
                    .unwrap();
            (server, pin, pairing, created)
        };
        let key = gen_p256_key();

        let (mut server, pin, pairing, created) = launch();
        assert!(created);
        let invite = pairing.lock().unwrap().issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let mut ws = connect_wss(server.local_port(), WS_PATH, pin).unwrap();
        let ch = PairChallenge::decode(&read_text(&mut ws)).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let req = sign_pair_request(&key, &pin, &ch.session, &ch_raw, "phone-kept", Some(invite.token_b64()));
        ws.send(Message::Text(req.encode().unwrap().into())).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Pending);
        let ap = pairing.lock().unwrap().pending_approvals().pop().unwrap();
        pairing.lock().unwrap().approve(&ap.device_id, &ap.key_fingerprint_short, unix_now_ns()).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Accepted);
        write_private_file(&store_path, pairing.lock().unwrap().store().to_json().unwrap().as_bytes())
            .unwrap();
        server.stop();
        drop((ws, server, pairing));

        // The phone still holds only the first pin and its own key, and has no invite.
        let (mut server, _, _pairing, created) = launch();
        assert!(!created);
        let mut ws = connect_wss(server.local_port(), WS_PATH, pin).unwrap();
        let ch = PairChallenge::decode(&read_text(&mut ws)).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let req = sign_pair_request(&key, &pin, &ch.session, &ch_raw, "phone-kept", None);
        ws.send(Message::Text(req.encode().unwrap().into())).unwrap();
        assert_eq!(PairResponse::decode(&read_text(&mut ws)).unwrap().status, PairStatus::Accepted);
        assert!(server.accept_timeout(Duration::from_secs(2)).is_some());
        server.stop();
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Swaps one string field of an identity file for the same field of another one.
    fn with_field_from(file: &str, other: &str, field: &str) -> String {
        let mut value: Value = serde_json::from_str(file).unwrap();
        let other: Value = serde_json::from_str(other).unwrap();
        value[field] = other[field].clone();
        value.to_string()
    }

    #[test]
    fn a_bad_identity_file_is_refused_unchanged_and_never_quoted() {
        let dir = identity_test_dir("bad");
        let path = dir.join("phones.identity.json");
        let (id, _) = ServerIdentity::load_or_create(&path, false).unwrap();
        let good = fs::read_to_string(&path).unwrap();
        let other_path = dir.join("other.identity.json");
        ServerIdentity::load_or_create(&other_path, false).unwrap();
        let other = fs::read_to_string(&other_path).unwrap();
        let fields: Value = serde_json::from_str(&good).unwrap();
        let (cert, key) = (fields["cert_der"].as_str().unwrap(), fields["key_pkcs8"].as_str().unwrap());
        assert_eq!(URL_SAFE_NO_PAD.decode(cert).unwrap(), id.cert_der());

        let cases = [
            (String::new(), "malformed"),
            (good[..good.len() - 2].to_string(), "malformed"),
            (good.replacen('{', r#"{"extra":1,"#, 1), "malformed"),
            (good.replace(key, "%%%"), "malformed"),
            (good.replace(r#""v":1"#, r#""v":2"#), "version"),
            (format!("{good}{}", " ".repeat(MAX_IDENTITY_BYTES)), "limit"),
            (with_field_from(&good, &other, "key_pkcs8"), "does not belong"),
            (with_field_from(&good, &other, "cert_der"), "does not belong"),
        ];
        for (text, reason) in cases {
            fs::write(&path, &text).unwrap();
            let err = ServerIdentity::load_or_create(&path, false).unwrap_err();
            let shown = format!("{err:#} {err:?} {err}");
            assert!(shown.contains(reason), "expected {reason:?} in {shown}");
            assert!(err.to_string().contains("phones.identity.json"), "{shown}");
            assert!(err.to_string().contains("--phone-rtc-reset-identity"), "{shown}");
            for secret in [key, cert, &id.cert_sha256_b64()] {
                assert!(
                    !shown.contains(secret) && !shown.contains(&secret[..16]),
                    "identity material leaked"
                );
            }
            assert_eq!(fs::read_to_string(&path).unwrap(), text, "the refused file changed");
        }

        // Unreadable: something is there, so it is not "missing".
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        let err = ServerIdentity::load_or_create(&path, false).unwrap_err();
        assert!(err.to_string().contains("phones.identity.json"), "{err:#}");
        assert!(path.is_dir());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn identity_reset_replaces_even_a_corrupt_file() {
        let dir = identity_test_dir("reset");
        let path = dir.join("phones.identity.json");
        let (first, created) = ServerIdentity::load_or_create(&path, false).unwrap();
        assert!(created);
        fs::write(&path, "garbage").unwrap();
        let (second, created) = ServerIdentity::load_or_create(&path, true).unwrap();
        assert!(created && second.cert_sha256() != first.cert_sha256());
        let (kept, created) = ServerIdentity::load_or_create(&path, false).unwrap();
        assert!(!created && kept.cert_sha256() == second.cert_sha256());

        let shown = format!("{kept:?}");
        let fields: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        for secret in [
            fields["key_pkcs8"].as_str().unwrap(),
            fields["cert_der"].as_str().unwrap(),
            &kept.cert_sha256_b64(),
        ] {
            assert!(!shown.contains(secret), "Debug leaked identity material");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn certificate_outlives_the_pairing() {
        let id = ServerIdentity::generate().unwrap();
        // notBefore and notAfter are the only 13-byte UTCTime (tag 0x17) values: YYMMDDHHMMSSZ.
        let years: Vec<i32> = id
            .cert_der()
            .windows(15)
            .filter(|w| w[..2] == [0x17, 13] && w[14] == b'Z')
            .map(|w| 2000 + std::str::from_utf8(&w[2..4]).unwrap().parse::<i32>().unwrap())
            .collect();
        assert_eq!(years.len(), 2);
        assert!((9..=11).contains(&(years[1] - years[0])), "{years:?}");
    }

    #[test]
    fn web_mode_serves_https_html_and_upgrades_wss_on_same_port() {
        let id = ServerIdentity::generate_for_web(Ipv4Addr::LOCALHOST).unwrap();
        let years: Vec<i32> = id
            .cert_der()
            .windows(15)
            .filter(|w| w[..2] == [0x17, 13] && w[14] == b'Z')
            .map(|w| 2000 + std::str::from_utf8(&w[2..4]).unwrap().parse::<i32>().unwrap())
            .collect();
        assert_eq!(years.len(), 2);
        assert!((1..=2).contains(&(years[1] - years[0])), "iOS cert must be <=398 days: {years:?}");

        let pin = *id.cert_sha256();
        let policy = LanPolicy::new(Ipv4Addr::LOCALHOST, 8, true).unwrap();
        let pairing = Arc::new(Mutex::new(PairingState::new(pin)));
        let invite = pairing.lock().unwrap().issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let html = Arc::new(format!("<!doctype html><html>{}</html>", id.cert_sha256_b64()).into_bytes());
        let server = SignallingServer::bind_with_web(
            Ipv4Addr::LOCALHOST,
            0,
            policy,
            id,
            Arc::clone(&pairing),
            Arc::clone(&stop),
            html,
        )
        .unwrap();
        let port = server.local_port();

        // 1. Plain HTTPS GET / returns 200 OK with HTML
        let provider = ring_crypto_provider();
        let verifier = Arc::new(PinVerifier { expected_sha256: pin, provider: Arc::clone(&provider) });
        let tls_cfg = Arc::new(
            ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .unwrap()
                .dangerous()
                .with_custom_certificate_verifier(verifier)
                .with_no_client_auth(),
        );
        let tcp = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        let conn =
            ClientConnection::new(Arc::clone(&tls_cfg), ServerName::try_from("taff-tracker.local").unwrap())
                .unwrap();
        let mut tls = StreamOwned::new(conn, tcp);
        tls.write_all(b"GET /?invite=abc HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").unwrap();
        tls.flush().unwrap();
        let mut resp = String::new();
        let _ = tls.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
        assert!(resp.contains("<!doctype html>"), "{resp}");

        // 2. Non-root GET /other returns 404
        let tcp404 = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        let conn404 =
            ClientConnection::new(Arc::clone(&tls_cfg), ServerName::try_from("taff-tracker.local").unwrap())
                .unwrap();
        let mut tls404 = StreamOwned::new(conn404, tcp404);
        tls404
            .write_all(b"GET /favicon.ico HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .unwrap();
        tls404.flush().unwrap();
        let mut resp404 = String::new();
        let _ = tls404.read_to_string(&mut resp404);
        assert!(resp404.starts_with("HTTP/1.1 404 Not Found\r\n"), "{resp404}");

        // 3. WSS /rtc upgrades and completes ECDSA P-256 pairing on the exact same port!
        let mut ws = connect_wss(port, WS_PATH, pin).unwrap();
        let ch = PairChallenge::decode(&read_text(&mut ws)).unwrap();
        let ch_raw = decode_b64url_exact::<HASH_LEN>(&ch.challenge).unwrap();
        let key = gen_p256_key();
        let req =
            sign_pair_request(&key, &pin, &ch.session, &ch_raw, "iphone-web-test", Some(invite.token_b64()));
        ws.send(Message::Text(req.encode().unwrap().into())).unwrap();
        let pending = PairResponse::decode(&read_text(&mut ws)).unwrap();
        assert_eq!(pending.status, PairStatus::Pending);
        let fp = key_fingerprint_short(key.public_key().as_ref().try_into().unwrap());
        pairing.lock().unwrap().approve("iphone-web-test", &fp, unix_now_ns()).unwrap();
        let accepted = PairResponse::decode(&read_text(&mut ws)).unwrap();
        assert_eq!(accepted.status, PairStatus::Accepted);
        assert!(server.accept_timeout(Duration::from_secs(2)).is_some());

        // 4. Same-origin HTTPS fetch signalling (iOS Safari path: POST /rtc/open -> /rtc/auth -> approve -> /rtc/poll -> /rtc/send)
        let http_req = |req_bytes: &[u8]| -> String {
            let tcp = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
            let conn = ClientConnection::new(
                Arc::clone(&tls_cfg),
                ServerName::try_from("taff-tracker.local").unwrap(),
            )
            .unwrap();
            let mut tls = StreamOwned::new(conn, tcp);
            tls.write_all(req_bytes).unwrap();
            tls.flush().unwrap();
            let mut resp = String::new();
            let _ = tls.read_to_string(&mut resp);
            resp
        };
        let open_resp = http_req(
            b"POST /rtc/open HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        let open_body = open_resp.split_once("\r\n\r\n").unwrap().1;
        let ch2 = PairChallenge::decode(open_body).unwrap();
        let ch2_raw = decode_b64url_exact::<HASH_LEN>(&ch2.challenge).unwrap();
        let invite2 = pairing.lock().unwrap().issue_invitation(unix_now_ns(), 60_000_000_000).unwrap();
        let key2 = gen_p256_key();
        let req2 =
            sign_pair_request(&key2, &pin, &ch2.session, &ch2_raw, "iphone-fetch", Some(invite2.token_b64()))
                .encode()
                .unwrap();
        let auth_http = format!(
            "POST /rtc/auth HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req2}",
            req2.len()
        );
        let auth_resp = http_req(auth_http.as_bytes());
        let auth_body = auth_resp.split_once("\r\n\r\n").unwrap().1;
        assert_eq!(PairResponse::decode(auth_body).unwrap().status, PairStatus::Pending);
        let fp2 = key_fingerprint_short(key2.public_key().as_ref().try_into().unwrap());
        pairing.lock().unwrap().approve("iphone-fetch", &fp2, unix_now_ns()).unwrap();
        let poll_http = format!(
            "GET /rtc/poll?session={} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            ch2.session
        );
        let poll_resp = http_req(poll_http.as_bytes());
        let poll_body = poll_resp.split_once("\r\n\r\n").unwrap().1;
        let msgs: Vec<Value> = serde_json::from_str(poll_body).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["status"], "accepted");
        let accepted_fetch = server.accept_timeout(Duration::from_secs(2)).unwrap();
        let ping_json = r#"{"v":1,"type":"ping","session":"x","generation":0,"seq":1,"host_send_ns":"10"}"#;
        accepted_fetch.tx.try_send(ping_json.into()).unwrap();
        let poll_resp2 = http_req(poll_http.as_bytes());
        let poll_body2 = poll_resp2.split_once("\r\n\r\n").unwrap().1;
        assert!(poll_body2.contains("\"type\":\"ping\""), "{poll_body2}");
        let pong_json = r#"{"v":1,"type":"pong","session":"x","generation":0,"seq":1,"host_send_ns":"10","phone_receive_ns":"20","phone_reply_ns":"21"}"#;
        let send_http = format!(
            "POST /rtc/send?session={} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{pong_json}\n",
            ch2.session,
            pong_json.len() + 1
        );
        let send_resp = http_req(send_http.as_bytes());
        assert!(send_resp.starts_with("HTTP/1.1 200 OK\r\n"), "{send_resp}");
        let (_, received) = accepted_fetch.rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(received, pong_json);

        stop.store(true, Ordering::Release);
    }

    #[test]
    fn parse_web_imu_batch_decodes_binary_records_and_rejects_malformed() {
        assert!(parse_web_imu_batch(&[], 100).is_none());
        assert!(parse_web_imu_batch(&[0u8; 31], 100).is_none());
        assert!(
            parse_web_imu_batch(&vec![0u8; WEB_IMU_RECORD_BYTES * (WEB_IMU_MAX_BATCH + 1)], 100).is_none()
        );

        let mut buf = Vec::new();
        for k in 0..2 {
            let t_ms = 1234.5 + k as f64 * 10.0;
            buf.extend_from_slice(&t_ms.to_le_bytes());
            for v in [1.5f32, -2.5, 3.5, 0.1, 9.81, -0.2] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        let batch = parse_web_imu_batch(&buf, 9_999_000).expect("valid batch");
        assert_eq!(batch.len(), 2);
        assert!((batch[0].phone_ms - 1234.5).abs() < 1e-6);
        assert!((batch[1].phone_ms - 1244.5).abs() < 1e-6);
        assert!((batch[0].gyro_dps[0] - 1.5).abs() < 1e-5);
        assert!((batch[0].accel_mps2[1] - 9.81).abs() < 1e-4);
        assert_eq!(batch[0].arrived_ns, 9_999_000);

        // NaN, negative phone_ms, and extreme out-of-range timestamps must be filtered out safely.
        let mut bad = Vec::new();
        bad.extend_from_slice(&(-5.0f64).to_le_bytes());
        for v in [0.0f32, 0.0, 0.0, 0.0, 9.81, 0.0] {
            bad.extend_from_slice(&v.to_le_bytes());
        }
        bad.extend_from_slice(&1e18f64.to_le_bytes());
        for v in [0.0f32, 0.0, 0.0, 0.0, 9.81, 0.0] {
            bad.extend_from_slice(&v.to_le_bytes());
        }
        let filtered = parse_web_imu_batch(&bad, 9_999_000).expect("valid framing");
        assert!(filtered.is_empty(), "out-of-range timestamps must be dropped");
    }
}
