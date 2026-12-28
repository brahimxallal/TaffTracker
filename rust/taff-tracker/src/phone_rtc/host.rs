//! Paired-phone `phone-rtc` host source wiring `SignallingServer` into `Receiver`.
//!
//! Confidentiality rule: never prints or logs IP addresses, endpoints, invite tokens,
//! certificate fingerprints, device IDs, SDP, ICE candidates, or secrets.
//! The pairing QR JSON is written only to an operator-specified local file path.

use std::fs;
use std::io::{self, BufRead, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use super::announce::Announcer;
use super::caps::{SelectPolicy, SettingsCache};
use super::private_file::write_private_file;
use super::probe::ModeProbe;
use super::proto::{self, Body, Envelope, Peer};
use super::receiver::{decoder, Modes, Options, Receiver, SessionInput, MAX_QUEUED_INPUTS};
use super::signalling::{
    spawn_trust_http_server, unix_now_ns, AcceptedSession, PairingState, PairingStore, QrPayload,
    ServerIdentity, SessionSender, SignallingServer, WebImuSample, FAREWELL_TIMEOUT,
};
use super::types::Size;
use crate::capture::{Frame, InferenceCounts, Source};
use crate::clock::now_ns;

const DEFAULT_INVITE_TTL_NS: i64 = 5 * 60 * 1_000_000_000;
const ACCEPT_POLL: Duration = Duration::from_millis(100);
/// How often an idle bridge direction checks whether it must end.
const BRIDGE_POLL: Duration = Duration::from_millis(25);
/// Without a picture for this long the host gives up, like the phone.
pub(super) const GIVE_UP_AFTER_NS: i64 = 10 * 60 * 1_000_000_000;
/// Several times what a full mode cache needs.
const MAX_MODE_FILE_BYTES: u64 = 256 * 1024;

const WEB_SENDER_HTML: &str = include_str!("web_sender.html");

/// Configuration for a live paired-phone `phone-rtc` session.
#[derive(Clone, Debug)]
pub struct HostOptions {
    pub receiver: Options,
    pub port: u16,
    pub store_path: Option<PathBuf>,
    pub reset_identity: bool,
    pub qr_out_path: Option<PathBuf>,
    /// Serve the iPhone/browser WebRTC sender over HTTPS on the same LAN port (iOS-compliant 365-day SAN cert).
    pub web_ui: bool,
    /// Optional local private file path to write the browser pairing URL (`https://<lan>:<port>/?invite=...`).
    pub web_url_out: Option<PathBuf>,
    /// Optional channel receiving authenticated 6-DOF browser IMU samples (`POST /rtc/imu`).
    pub web_imu_tx: Option<mpsc::SyncSender<WebImuSample>>,
    /// A fixed camera mode, as size and rate, instead of a probe.
    pub mode: Option<(Size, u32)>,
    pub select: SelectPolicy,
    /// Filled by the tracking loop, so that the probe can compare the modes.
    pub counts: Arc<InferenceCounts>,
    /// Announce the signalling port over DNS-SD, so that the app finds the PC again.
    pub announce: bool,
}

/// Live `phone-rtc` source: the WSS signalling server, the pairing state and one session after another.
/// A phone whose session is lost opens a new one by itself.
pub struct PairedSource {
    /// The first field, so that the service is withdrawn before the server closes.
    announcer: Option<Announcer>,
    trust_http: Option<JoinHandle<()>>,
    server: SignallingServer,
    pairing: Arc<Mutex<PairingState>>,
    opts: HostOptions,
    /// The program ends. The end of a session leaves it alone.
    stop: Arc<AtomicBool>,
    approvals: Approvals,
    /// The modes chosen so far, also in earlier runs if there is a store.
    modes: Arc<Mutex<SettingsCache>>,
    live: Option<Live>,
    /// The newest session that has not started yet.
    waiting: Option<AcceptedSession>,
    connections: u32,
    /// Of the last picture, or of the start before the first one.
    last_picture_ns: i64,
    clock: Clock,
}

type Clock = Box<dyn Fn() -> i64>;

/// Everything that belongs to one session.
struct Live {
    receiver: Receiver,
    bridge: JoinHandle<()>,
    bridge_stop: Arc<AtomicBool>,
}

impl Live {
    /// Returns when nothing of the session is left. What it had to say to the phone has left by then.
    fn close(self) {
        drop(self.receiver);
        self.bridge_stop.store(true, SeqCst);
        let _ = self.bridge.join();
    }
}

impl PairedSource {
    /// Starts to listen; `next_frame` waits for the phone.
    pub fn open_with_stop(opts: &HostOptions, stop: Arc<AtomicBool>) -> Result<Self> {
        Self::open(opts, stop, spawn_stdin_reader(), Box::new(now_ns))
    }

    /// `lines` are what the operator types.
    pub(super) fn open(
        opts: &HostOptions,
        stop: Arc<AtomicBool>,
        lines: mpsc::Receiver<String>,
        clock: Clock,
    ) -> Result<Self> {
        let store = match &opts.store_path {
            Some(path) if path.exists() => {
                let raw = fs::read_to_string(path).context("reading phone-rtc pairing store")?;
                PairingStore::from_json(&raw).map_err(|e| anyhow::anyhow!("pairing store refused: {e}"))?
            }
            _ => PairingStore::new(),
        };

        let bind_addr = opts.receiver.policy.address();
        let identity = open_identity(opts, bind_addr)?;
        let cert_sha256 = *identity.cert_sha256();
        let cert_sha256_b64 = identity.cert_sha256_b64();
        let ca_cert_der = identity.ca_cert_der().map(|b| b.to_vec());
        let pairing = Arc::new(Mutex::new(PairingState::with_store(cert_sha256, store)));
        decoder()?;

        let server = if opts.web_ui {
            let html =
                Arc::new(WEB_SENDER_HTML.replace("__TAFF_CERT_SHA256_B64__", &cert_sha256_b64).into_bytes());
            SignallingServer::bind_with_web_and_imu(
                bind_addr,
                opts.port,
                opts.receiver.policy,
                identity,
                Arc::clone(&pairing),
                Arc::clone(&stop),
                html,
                opts.web_imu_tx.clone(),
            )
            .map_err(|e| anyhow::anyhow!("signalling server bind failed: {e}"))?
        } else {
            SignallingServer::bind(
                bind_addr,
                opts.port,
                opts.receiver.policy,
                identity,
                Arc::clone(&pairing),
                Arc::clone(&stop),
            )
            .map_err(|e| anyhow::anyhow!("signalling server bind failed: {e}"))?
        };

        let port = server.local_port();
        let mut issued_invite_token: Option<String> = None;
        if opts.qr_out_path.is_some() || opts.web_url_out.is_some() {
            let issued = pairing
                .lock()
                .map_err(|_| anyhow::anyhow!("pairing state poisoned"))?
                .issue_invitation(unix_now_ns(), DEFAULT_INVITE_TTL_NS)
                .map_err(|e| anyhow::anyhow!("invitation failed: {e}"))?;
            issued_invite_token = Some(issued.token_b64().to_owned());
            if let Some(qr_path) = &opts.qr_out_path {
                let qr = issued
                    .to_qr_payload(bind_addr, port, &cert_sha256)
                    .map_err(|e| anyhow::anyhow!("QR payload build failed: {e}"))?;
                let json = qr.encode().map_err(|e| anyhow::anyhow!("QR payload encode failed: {e}"))?;
                write_private_file(qr_path, json.as_bytes()).context("writing phone-rtc pairing payload")?;
                eprintln!("phone-rtc: wrote 5-minute pairing payload to {}", qr_path.display());
            }
            if let Some(url_path) = &opts.web_url_out {
                let url = format!("https://{bind_addr}:{port}/?invite={}\n", issued.token_b64());
                write_private_file(url_path, url.as_bytes()).context("writing phone-rtc web pairing URL")?;
                eprintln!(
                    "phone-rtc: Universal WebRTC camera ready on port {port} (pairing URL written to {})",
                    url_path.display()
                );
            }
        } else if opts.web_ui {
            eprintln!(
                "phone-rtc: Universal WebRTC camera listening on port {port} (pass --phone-rtc-web-url-out <path> for a fresh invite URL)"
            );
        } else {
            eprintln!(
                "phone-rtc: listening for paired device (pass --phone-rtc-qr-out <path> to issue a fresh pairing invite)"
            );
        }

        // Plain-HTTP 1-time CA trust helper on `port + 1` (e.g. :9445) in live web-UI mode:
        // zero browser warning, 1-tap iOS .mobileconfig & Android .crt install -> green padlock forever.
        let trust_http = if opts.web_ui && opts.port > 0 {
            ca_cert_der.and_then(|ca_der| {
                let trust_port = port.checked_add(1)?;
                let h = spawn_trust_http_server(
                    bind_addr,
                    trust_port,
                    port,
                    opts.receiver.policy,
                    ca_der,
                    issued_invite_token,
                    Arc::clone(&stop),
                );
                if h.is_some() {
                    eprintln!(
                        "phone-rtc: 1-time zero-warning CA trust helper listening on HTTP port {trust_port}"
                    );
                }
                h
            })
        } else {
            None
        };

        // Only a convenience: without it the phone keeps the address it knows.
        let announcer = opts
            .announce
            .then(|| Announcer::start(bind_addr, port))
            .and_then(|started| started.map_err(|why| eprintln!("phone-rtc: {why}")).ok());

        Ok(Self {
            announcer,
            trust_http,
            server,
            pairing,
            opts: opts.clone(),
            stop,
            approvals: Approvals {
                lines,
                prompted: None,
                auto_approve_fresh_invite: opts.web_ui && opts.web_url_out.is_some(),
            },
            modes: Arc::new(Mutex::new(load_modes(opts))),
            live: None,
            waiting: None,
            connections: 0,
            last_picture_ns: clock(),
            clock,
        })
    }

    /// Waits up to `timeout` for a new session. Of several, the newest counts: the phone opens another
    /// one only when it has given the one before up.
    fn accept(&mut self, timeout: Duration) {
        let mut next = self.server.accept_timeout(timeout);
        while next.is_some() {
            self.waiting = next;
            next = self.server.try_accept();
        }
    }

    fn start(&mut self, accepted: AcceptedSession) -> Result<Live> {
        eprintln!("phone-rtc: authenticated session established");
        let (to_recv_tx, to_recv_rx) = mpsc::sync_channel(MAX_QUEUED_INPUTS);
        let (to_send_tx, to_send_rx) = mpsc::channel();
        let modes = open_modes(&self.opts, &accepted.device_id, &self.modes);
        let receiver = Receiver::open_with_modes(
            &self.opts.receiver,
            to_recv_rx,
            to_send_tx,
            self.stop.clone(),
            Some(modes),
        )?;
        let bridge_stop = Arc::new(AtomicBool::new(false));
        let stop = bridge_stop.clone();
        let bridge = thread::Builder::new()
            .name("phone-rtc-ws-bridge".into())
            .spawn(move || bridge_session(accepted, to_recv_tx, to_send_rx, stop))
            .context("spawning phone-rtc signalling bridge")?;
        self.connections += 1;
        Ok(Live { receiver, bridge, bridge_stop })
    }
}

impl Source for PairedSource {
    fn name(&self) -> &'static str {
        "phone-rtc"
    }

    fn next_frame(&mut self, out: &mut Frame) -> Result<()> {
        loop {
            if self.stop.load(SeqCst) {
                bail!("phone-rtc: stopped before phone connected");
            }
            if (self.clock)() - self.last_picture_ns >= GIVE_UP_AFTER_NS {
                bail!("phone-rtc: no picture from a paired phone for 10 minutes");
            }
            let Some(live) = &mut self.live else {
                self.accept(if self.waiting.is_some() { Duration::ZERO } else { ACCEPT_POLL });
                match self.waiting.take() {
                    Some(accepted) => self.live = Some(self.start(accepted)?),
                    None => self.approvals.poll(&self.pairing, self.opts.store_path.as_deref())?,
                }
                continue;
            };
            let Err(error) = live.receiver.next_frame(out) else {
                out.connection = self.connections;
                self.last_picture_ns = (self.clock)();
                self.accept(Duration::ZERO);
                // A phone that cannot be approved must not end the session of this one.
                if let Err(e) = self.approvals.poll(&self.pairing, self.opts.store_path.as_deref()) {
                    eprintln!("phone-rtc: {e:#}");
                }
                return Ok(());
            };
            let fault = live.receiver.end(&error);
            if let Some(live) = self.live.take() {
                live.close();
            }
            if self.stop.load(SeqCst) || fault.fatal {
                bail!(fault.reason);
            }
            eprintln!("{}; waiting for the phone's next session", fault.reason);
        }
    }
}

impl Drop for PairedSource {
    fn drop(&mut self) {
        self.stop.store(true, SeqCst);
        if let Some(live) = self.live.take() {
            live.close();
        }
        if let Some(h) = self.trust_http.take() {
            let _ = h.join();
        }
    }
}

/// Validates and prints a pairing invite QR payload directly without exposing secrets on stdout.
pub fn write_qr_payload(qr: &QrPayload, path: &Path) -> Result<()> {
    let json = qr.encode().map_err(|e| anyhow::anyhow!("QR encode failed: {e}"))?;
    write_private_file(path, json.as_bytes())
}

fn open_identity(opts: &HostOptions, bind_addr: std::net::Ipv4Addr) -> Result<ServerIdentity> {
    if opts.web_ui {
        let Some(store_path) = &opts.store_path else {
            eprintln!(
                "phone-rtc: no --phone-rtc-store, so the browser must trust and pair again after a restart"
            );
            return ServerIdentity::generate_for_web(bind_addr)
                .map_err(|e| anyhow::anyhow!("web TLS identity failed: {e}"));
        };
        let (identity, created) = ServerIdentity::load_or_create_for_web(
            &store_path.with_extension("web-identity.json"),
            bind_addr,
            opts.reset_identity,
        )?;
        if created {
            eprintln!("phone-rtc: created a 365-day CA-signed universal browser TLS identity");
        }
        return Ok(identity);
    }
    let Some(store_path) = &opts.store_path else {
        eprintln!("phone-rtc: no --phone-rtc-store, so the phone must pair again after a restart");
        return ServerIdentity::generate().map_err(|e| anyhow::anyhow!("TLS identity failed: {e}"));
    };
    let (identity, created) =
        ServerIdentity::load_or_create(&store_path.with_extension("identity.json"), opts.reset_identity)?;
    if created {
        eprintln!("phone-rtc: created a new TLS identity; every paired phone must scan a new QR code");
    }
    Ok(identity)
}

fn modes_path(opts: &HostOptions) -> Option<PathBuf> {
    opts.store_path.as_ref().map(|store| store.with_extension("modes.json"))
}

/// The modes that earlier runs chose. Without a store there are none.
pub(super) fn load_modes(opts: &HostOptions) -> SettingsCache {
    match modes_path(opts) {
        // A fixed mode does not use the cache.
        Some(path) if opts.mode.is_none() => read_modes(&path).unwrap_or_else(|why| {
            eprintln!("phone-rtc: the file of remembered camera modes {why}; the modes are probed again");
            SettingsCache::default()
        }),
        _ => SettingsCache::default(),
    }
}

/// What chooses the camera mode of the phone `identity`. Its choices go into `known`, where the next
/// session finds them, and into a file next to the pairing store if there is one.
pub(super) fn open_modes(opts: &HostOptions, identity: &str, known: &Arc<Mutex<SettingsCache>>) -> Modes {
    let path = modes_path(opts);
    let cache = known.lock().unwrap().clone();
    let known = Arc::clone(known);
    let save = move |cache: &SettingsCache| {
        *known.lock().unwrap() = cache.clone();
        let Some(path) = &path else { return };
        let saved =
            cache.to_json().map_err(Into::into).and_then(|json| write_private_file(path, json.as_bytes()));
        if let Err(e) = saved {
            eprintln!("phone-rtc: could not save the camera modes: {e:#}");
        }
    };
    let probe = ModeProbe::new(opts.select.clone(), identity.to_owned(), opts.mode, cache);
    Modes::new(probe, Box::new(save), Arc::clone(&opts.counts))
}

/// An error says why the file cannot be used. It must not quote the file, which names phones.
fn read_modes(path: &Path) -> Result<SettingsCache, &'static str> {
    let mut text = String::new();
    let read =
        fs::File::open(path).and_then(|file| file.take(MAX_MODE_FILE_BYTES + 1).read_to_string(&mut text));
    match read {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(SettingsCache::default()),
        Err(_) => Err("cannot be read"),
        Ok(_) if text.len() as u64 > MAX_MODE_FILE_BYTES => Err("is too large"),
        Ok(_) => SettingsCache::from_json(&text).map_err(|_| "is damaged or from another version"),
    }
}

fn spawn_stdin_reader() -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    let _ = thread::Builder::new().name("phone-rtc-approval-stdin".into()).spawn(move || {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(text) => {
                    if tx.send(text).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    rx
}

/// Asks the operator about phones that are not paired yet.
struct Approvals {
    lines: mpsc::Receiver<String>,
    /// The key that the last question was about.
    prompted: Option<String>,
    /// Auto-approve brand-new devices presenting a fresh 5-minute single-use web QR invite
    /// (revoked devices and identity changes still require explicit operator confirmation).
    auto_approve_fresh_invite: bool,
}

impl Approvals {
    fn poll(&mut self, pairing: &Mutex<PairingState>, store_path: Option<&Path>) -> Result<()> {
        let pending =
            pairing.lock().map_err(|_| anyhow::anyhow!("pairing state poisoned"))?.pending_approvals();
        let Some(req) = pending.first() else {
            self.prompted = None;
            return Ok(());
        };
        if self.auto_approve_fresh_invite && !req.was_revoked && !req.is_identity_change {
            let mut guard = pairing.lock().map_err(|_| anyhow::anyhow!("pairing state poisoned"))?;
            guard
                .approve(&req.device_id, &req.key_fingerprint_short, unix_now_ns())
                .map_err(|e| anyhow::anyhow!("approval failed: {e}"))?;
            if let Some(path) = store_path {
                let json =
                    guard.store().to_json().map_err(|e| anyhow::anyhow!("store serialize failed: {e}"))?;
                write_private_file(path, json.as_bytes()).context("saving phone-rtc pairing store")?;
            }
            eprintln!(
                "phone-rtc: auto-approved QR-invited browser device key_fp={}",
                req.key_fingerprint_short
            );
            self.prompted = None;
            return Ok(());
        }
        if self.prompted.as_deref() != Some(req.key_fingerprint_short.as_str()) {
            self.prompted = Some(req.key_fingerprint_short.clone());
            // What was typed before the question does not answer it.
            while self.lines.try_recv().is_ok() {}
            let kind = if req.is_identity_change {
                "IDENTITY CHANGED"
            } else if req.was_revoked {
                "REVOKED DEVICE"
            } else {
                "new device"
            };
            eprintln!(
                "phone-rtc: pending approval ({kind}, key_fp={}) — enter y to approve or n to deny",
                req.key_fingerprint_short
            );
        }
        let Ok(line) = self.lines.try_recv() else { return Ok(()) };
        let decision = line.trim().to_ascii_lowercase();
        let mut guard = pairing.lock().map_err(|_| anyhow::anyhow!("pairing state poisoned"))?;
        if decision == "y" || decision == "yes" {
            let approve_res = if req.was_revoked {
                guard.approve_revoked(&req.device_id, &req.key_fingerprint_short, unix_now_ns())
            } else {
                guard.approve(&req.device_id, &req.key_fingerprint_short, unix_now_ns())
            };
            approve_res.map_err(|e| anyhow::anyhow!("approval failed: {e}"))?;
            if let Some(path) = store_path {
                let json =
                    guard.store().to_json().map_err(|e| anyhow::anyhow!("store serialize failed: {e}"))?;
                write_private_file(path, json.as_bytes()).context("saving phone-rtc pairing store")?;
            }
            eprintln!("phone-rtc: approved device key_fp={}", req.key_fingerprint_short);
            self.prompted = None;
        } else if decision == "n" || decision == "no" {
            let _ = guard.deny(&req.device_id);
            eprintln!("phone-rtc: denied device key_fp={}", req.key_fingerprint_short);
            self.prompted = None;
        }
        Ok(())
    }
}

/// Forwards both directions until either side ends, then reports the disconnect once. Each
/// direction blocks on its own channel, so neither one delays the other. What the receiver has already
/// said still leaves; a `stop` gets a moment to reach the phone.
fn bridge_session(
    accepted: AcceptedSession,
    to_recv_tx: mpsc::SyncSender<SessionInput>,
    to_send_rx: mpsc::Receiver<Envelope>,
    stop: Arc<AtomicBool>,
) {
    let AcceptedSession { session_id, rx, tx, .. } = accepted;
    if to_recv_tx.send(SessionInput::Connected { session: session_id }).is_err() {
        return;
    }
    let ended = AtomicBool::new(false);
    let running = || !stop.load(SeqCst) && !ended.load(SeqCst);
    let told_to_stop = thread::scope(|scope| {
        let outbound = thread::Builder::new().name("phone-rtc-ws-out".into()).spawn_scoped(scope, || {
            let told_to_stop = bridge_outbound(to_send_rx, &tx, running);
            ended.store(true, SeqCst);
            told_to_stop
        });
        if outbound.is_ok() {
            bridge_inbound(&rx, &to_recv_tx, running);
        }
        ended.store(true, SeqCst);
        outbound.is_ok_and(|thread| thread.join().unwrap_or(false))
    });
    drop(tx);
    if told_to_stop {
        // The session loop needs a reader for the phone's messages until it closes the connection.
        let deadline = Instant::now() + FAREWELL_TIMEOUT;
        while Instant::now() < deadline
            && rx.recv_timeout(BRIDGE_POLL) != Err(mpsc::RecvTimeoutError::Disconnected)
        {}
    }
    let _ = to_recv_tx.try_send(SessionInput::Disconnected);
}

/// Returns whether the phone was told to stop.
fn bridge_outbound(
    to_send_rx: mpsc::Receiver<Envelope>,
    tx: &SessionSender,
    running: impl Fn() -> bool,
) -> bool {
    loop {
        match to_send_rx.recv_timeout(BRIDGE_POLL) {
            Ok(mut env) => {
                // The clock sync must not count the time this ping spent queued in the host.
                if let Body::Ping { host_send_ns } = &mut env.body {
                    *host_send_ns = now_ns();
                }
                if proto::encode(&env).is_ok_and(|json| tx.try_send(json).is_err()) {
                    return false;
                }
                if matches!(env.body, Body::Stop { .. }) {
                    return true;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) if running() => {}
            Err(_) => return false,
        }
    }
}

fn bridge_inbound(
    rx: &mpsc::Receiver<(i64, String)>,
    to_recv_tx: &mpsc::SyncSender<SessionInput>,
    running: impl Fn() -> bool,
) {
    while running() {
        match rx.recv_timeout(BRIDGE_POLL) {
            Ok((arrived_ns, raw)) => match proto::decode_from(&raw, Peer::Phone) {
                Ok(env) => {
                    // Waits while the receiver is busy. One that ends, also because the program does, lets
                    // go of the queue, maybe with its last message still on its way.
                    let _ = to_recv_tx.send(SessionInput::Message(env, arrived_ns));
                }
                Err(pe) => {
                    eprintln!("phone-rtc: dropped invalid phone message: {pe}");
                }
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::signalling::tests::{asking, gen_p256_key};
    use super::*;
    use std::net::Ipv4Addr;

    fn in_memory_sender(capacity: usize) -> (SessionSender, mpsc::Receiver<String>) {
        let (queue, queued) = mpsc::sync_channel(capacity);
        let poll = mio::Poll::new().unwrap();
        let waker = mio::Waker::new(poll.registry(), mio::Token(0)).unwrap();
        (SessionSender::new(queue, waker), queued)
    }

    #[test]
    fn bridge_forwards_valid_phone_messages_and_drops_wrong_direction() {
        let (ws_in_tx, ws_in_rx) = mpsc::sync_channel(8);
        let (ws_out_tx, ws_out_rx) = in_memory_sender(8);
        let accepted = AcceptedSession {
            session_id: "s-test".into(),
            device_id: "dev-1".into(),
            rx: ws_in_rx,
            tx: ws_out_tx,
        };
        let (to_recv_tx, to_recv_rx) = mpsc::sync_channel(8);
        let (to_send_tx, to_send_rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || bridge_session(accepted, to_recv_tx, to_send_rx, stop_bg));

        assert!(matches!(
            to_recv_rx.recv_timeout(Duration::from_secs(1)).unwrap(),
            SessionInput::Connected { session } if session == "s-test"
        ));

        // PC-only message sent by phone must be dropped by decode_from(Peer::Phone).
        let wrong_dir = r#"{"v":1,"type":"request_idr","session":"s-test","generation":1,"seq":1}"#;
        ws_in_tx.send((1, wrong_dir.to_string())).unwrap();
        let pong = r#"{"v":1,"type":"pong","session":"s-test","generation":0,"seq":2,"host_send_ns":"10","phone_receive_ns":"20","phone_reply_ns":"21"}"#;
        ws_in_tx.send((2, pong.to_string())).unwrap();

        match to_recv_rx.recv_timeout(Duration::from_secs(1)).unwrap() {
            SessionInput::Message(env, 2) => {
                assert!(matches!(env.body, proto::Body::Pong { host_send_ns: 10, .. }));
            }
            other => panic!("expected Pong message, got {other:?}"),
        }

        // Outbound envelope from receiver encodes and arrives on ws_out_rx.
        to_send_tx
            .send(Envelope {
                session: "s-test".into(),
                generation: super::super::types::Generation(0),
                seq: 1,
                body: proto::Body::Ping { host_send_ns: 42 },
            })
            .unwrap();
        let out_json = ws_out_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(out_json.contains(r#""type":"ping""#));

        // Closing ws_in emits Disconnected cleanly.
        drop(ws_in_tx);
        assert!(matches!(
            to_recv_rx.recv_timeout(Duration::from_secs(1)).unwrap(),
            SessionInput::Disconnected
        ));
        stop.store(true, SeqCst);
        handle.join().unwrap();
    }

    /// A bridge over in-memory channels: its thread, both ends of the WSS side and of the receiver side.
    struct TestBridge {
        thread: JoinHandle<()>,
        stop: Arc<AtomicBool>,
        ws_in: mpsc::SyncSender<(i64, String)>,
        ws_out: mpsc::Receiver<String>,
        from_bridge: mpsc::Receiver<SessionInput>,
        to_bridge: mpsc::Sender<Envelope>,
    }

    fn start_bridge() -> TestBridge {
        let (ws_in, rx) = mpsc::sync_channel(8);
        let (tx, ws_out) = in_memory_sender(8);
        let accepted = AcceptedSession { session_id: "s-test".into(), device_id: "dev-1".into(), rx, tx };
        let (to_recv_tx, from_bridge) = mpsc::sync_channel(8);
        let (to_bridge, to_send_rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let thread = thread::spawn(move || bridge_session(accepted, to_recv_tx, to_send_rx, stop_bg));
        let first = from_bridge.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(matches!(first, SessionInput::Connected { .. }));
        TestBridge { thread, stop, ws_in, ws_out, from_bridge, to_bridge }
    }

    fn ping(seq: u64, host_send_ns: i64) -> Envelope {
        Envelope {
            session: "s-test".into(),
            generation: super::super::types::Generation(0),
            seq,
            body: proto::Body::Ping { host_send_ns },
        }
    }

    fn pong(seq: u64) -> String {
        format!(
            r#"{{"v":1,"type":"pong","session":"s-test","generation":0,"seq":{seq},"host_send_ns":"10","phone_receive_ns":"20","phone_reply_ns":"21"}}"#
        )
    }

    #[test]
    fn bridge_round_trips_do_not_wait_for_a_poll_interval() {
        let b = start_bridge();
        let mut trips: Vec<Duration> = (1..=50)
            .map(|seq| {
                // Pings leave while the bridge is idle; back-to-back trips would catch it awake.
                thread::sleep(Duration::from_millis(5));
                let start = Instant::now();
                b.to_bridge.send(ping(seq, 42)).unwrap();
                b.ws_out.recv_timeout(Duration::from_secs(1)).unwrap();
                b.ws_in.send((0, pong(seq))).unwrap();
                let got = b.from_bridge.recv_timeout(Duration::from_secs(1)).unwrap();
                assert!(matches!(got, SessionInput::Message(..)));
                start.elapsed()
            })
            .collect();
        trips.sort();
        println!("bridge round trip: median {:?}, max {:?}", trips[25], trips[49]);
        assert!(trips[25] < Duration::from_millis(5), "median {:?}", trips[25]);
        b.stop.store(true, SeqCst);
        b.thread.join().unwrap();
    }

    #[test]
    fn bridge_stamps_a_ping_when_it_leaves_the_host() {
        let b = start_bridge();
        let before = now_ns();
        b.to_bridge.send(ping(1, before - 1_000_000_000)).unwrap();
        let sent = proto::decode(&b.ws_out.recv_timeout(Duration::from_secs(1)).unwrap()).unwrap();
        let proto::Body::Ping { host_send_ns } = sent.body else { panic!("expected a ping") };
        assert!((before..=now_ns()).contains(&host_send_ns), "the ping kept its queueing time");
        b.stop.store(true, SeqCst);
        b.thread.join().unwrap();
    }

    #[test]
    fn bridge_ends_promptly_and_reports_one_disconnect() {
        for cause in ["stop", "phone gone", "phone stopped reading"] {
            let mut b = start_bridge();
            thread::sleep(Duration::from_millis(60));
            let start = Instant::now();
            match cause {
                "stop" => b.stop.store(true, SeqCst),
                "phone gone" => b.ws_in = mpsc::sync_channel(1).0,
                _ => (1..=9).for_each(|seq| b.to_bridge.send(ping(seq, 42)).unwrap()),
            }
            b.thread.join().unwrap();
            let took = start.elapsed();
            // About 30 ms is normal; a starved machine needs far more.
            assert!(took < Duration::from_secs(3), "{cause}: took {took:?}");
            let rest: Vec<SessionInput> = b.from_bridge.iter().collect();
            assert!(matches!(rest[..], [SessionInput::Disconnected]), "{cause}: {rest:?}");
        }
    }

    #[test]
    fn a_stop_still_leaves_when_the_session_is_over() {
        for _ in 0..20 {
            let b = start_bridge();
            let body = Body::Stop { reason: "refused".into() };
            b.to_bridge.send(ping(1, 42)).unwrap();
            b.to_bridge.send(Envelope { body, ..ping(2, 0) }).unwrap();
            b.stop.store(true, SeqCst);
            let sent: Vec<bool> = b.ws_out.iter().map(|json| json.contains(r#""type":"stop""#)).collect();
            assert_eq!(sent, [false, true]);
            drop(b.ws_in);
            b.thread.join().unwrap();
        }
    }

    #[test]
    fn a_receiver_that_takes_nothing_holds_the_phone_back() {
        let b = start_bridge();
        let mut sent = 0;
        let mut last = Instant::now();
        while last.elapsed() < Duration::from_millis(300) {
            match b.ws_in.try_send((0, pong(sent + 1))) {
                Ok(()) => (sent, last) = (sent + 1, Instant::now()),
                Err(mpsc::TrySendError::Full(_)) => thread::sleep(Duration::from_millis(5)),
                Err(e) => panic!("the bridge gave up: {e}"),
            }
        }
        // Both queues and the message in between.
        assert_eq!(sent, 8 + 1 + 8);
        for seq in 1..=8 {
            let got = b.from_bridge.recv_timeout(Duration::from_secs(1)).unwrap();
            assert!(matches!(got, SessionInput::Message(env, _) if env.seq == seq));
        }

        // The end of the session, as in `Live::close`, while the bridge waits again.
        (1..=8).for_each(|n| b.ws_in.send((0, pong(sent + n))).unwrap());
        drop(b.from_bridge);
        b.stop.store(true, SeqCst);
        let start = Instant::now();
        b.thread.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(3), "took {:?}", start.elapsed());
    }

    #[test]
    fn a_line_typed_before_the_question_does_not_answer_it() {
        let pairing = Mutex::new(asking("phone-a", &gen_p256_key()));
        let (operator, lines) = mpsc::channel();
        let mut approvals = Approvals { lines, prompted: None, auto_approve_fresh_invite: false };
        let mut asks_after = |line: &str| {
            operator.send(line.into()).unwrap();
            (0..3).for_each(|_| approvals.poll(&pairing, None).unwrap());
            !pairing.lock().unwrap().pending_approvals().is_empty()
        };
        assert!(asks_after("y"), "approved without a question");
        assert!(!asks_after("y"));
    }

    #[test]
    fn write_qr_payload_creates_atomic_json_file() {
        use super::super::session::LanPolicy;
        let dir = std::env::temp_dir().join(format!("taff-host-qr-{}", std::process::id()));
        let path = dir.join("qr.json");
        let qr = QrPayload::new(Ipv4Addr::LOCALHOST, 9443, &[0x11; 32], &[0x22; 32], 12345).unwrap();
        write_qr_payload(&qr, &path).unwrap();
        let raw = fs::read_to_string(&path).unwrap();
        let policy = LanPolicy::new(Ipv4Addr::LOCALHOST, 8, true).unwrap();
        assert_eq!(QrPayload::decode(&raw, &policy).unwrap(), qr);
        let _ = fs::remove_dir_all(&dir);
    }

    fn host_options(store_path: Option<PathBuf>) -> HostOptions {
        let policy = super::super::session::LanPolicy::new(Ipv4Addr::LOCALHOST, 8, true).unwrap();
        HostOptions {
            receiver: Options { jitter_latency_ms: 10, policy },
            port: 0,
            store_path,
            reset_identity: false,
            qr_out_path: None,
            web_ui: false,
            web_url_out: None,
            web_imu_tx: None,
            mode: None,
            select: SelectPolicy::default(),
            counts: Arc::default(),
            announce: false,
        }
    }

    #[test]
    fn with_announcing_off_no_announcer_is_created() {
        let source =
            PairedSource::open_with_stop(&host_options(None), Arc::new(AtomicBool::new(true))).unwrap();
        assert!(source.announcer.is_none());
    }

    #[test]
    fn a_phone_that_connects_does_not_wait_for_the_choice_of_a_decoder() {
        let _source =
            PairedSource::open_with_stop(&host_options(None), Arc::new(AtomicBool::new(true))).unwrap();
        assert!(super::super::receiver::tests::decoder_is_decided());
    }

    #[test]
    fn an_unusable_mode_file_is_ignored_with_a_reason() {
        let dir = std::env::temp_dir().join(format!("taff-host-modes-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("phones.modes.json");
        assert_eq!(read_modes(&path), Ok(SettingsCache::default()), "a missing file is normal");
        let good = SettingsCache::default().to_json().unwrap();
        for (text, usable) in [
            (good.clone(), true),
            (good.replace("\"version\":1", "\"version\":2"), false),
            (good[..good.len() - 1].to_owned(), false),
            (String::new(), false),
            (format!("{good}{}", " ".repeat(MAX_MODE_FILE_BYTES as usize)), false),
        ] {
            fs::write(&path, &text).unwrap();
            assert_eq!(read_modes(&path).is_ok(), usable, "{:.40}", text);
        }
        fs::write(&path, [0xff, 0xfe]).unwrap();
        assert!(read_modes(&path).is_err(), "not UTF-8");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_pinned_certificate_survives_a_restart_only_with_a_store() {
        use super::super::session::LanPolicy;
        let dir = std::env::temp_dir().join(format!("taff-host-identity-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let policy = LanPolicy::new(Ipv4Addr::LOCALHOST, 8, true).unwrap();
        // Each launch is stopped before it waits for a phone; the QR payload shows the pin it served.
        let launch = |store: bool, reset_identity: bool| {
            let qr_path = dir.join("qr.json");
            let opts = HostOptions {
                reset_identity,
                qr_out_path: Some(qr_path.clone()),
                ..host_options(store.then(|| dir.join("phones.json")))
            };
            let mut source = PairedSource::open_with_stop(&opts, Arc::new(AtomicBool::new(true))).unwrap();
            let err = source.next_frame(&mut Frame::empty()).unwrap_err();
            assert!(err.to_string().contains("stopped before phone connected"), "{err:#}");
            let qr = QrPayload::decode(&fs::read_to_string(&qr_path).unwrap(), &policy).unwrap();
            qr.parse_cert_sha256().unwrap()
        };

        assert!(launch(false, false) != launch(false, false), "without a store the identity is ephemeral");
        assert!(!dir.join("phones.identity.json").exists());

        let first = launch(true, false);
        assert!(dir.join("phones.identity.json").exists());
        assert!(launch(true, false) == first, "the pin changed across a restart");
        let replaced = launch(true, true);
        assert!(replaced != first, "the reset flag must replace the identity");
        assert!(launch(true, false) == replaced);
        fs::remove_dir_all(&dir).unwrap();
    }
}
