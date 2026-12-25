//! A lost phone comes back: whole sessions between the capture thread of the program and a scripted
//! phone, through the real signalling server and WebRTC on loopback.

use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering::SeqCst};
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gstreamer::prelude::*;
use ring::signature::EcdsaKeyPair;
use tungstenite::{Error as WsError, Message};

use super::caps::SelectPolicy;
use super::host::{HostOptions, PairedSource, GIVE_UP_AFTER_NS};
use super::proto::{self, Body, Envelope, FrameTime, MessageType, Peer, Sdp};
use super::receiver::tests::{
    loopback_policy, wait_until, NetsimSender, Remains, Script, GST_TEST_LOCK, OPENED,
};
use super::receiver::{Options, SessionInput};
use super::signalling::tests::{gen_p256_key, request_session, store_with, ClientWs};
use super::signalling::{PairResponse, PairStatus, QrPayload, QUEUE_FULL_TIMEOUT};
use super::types::{
    ColorMatrix, ColorRange, ConfiguredStream, FpsRange, Generation, Rect, Rotation, SensorTimebase, Size,
    StreamOrientation,
};
use crate::capture::{CaptureThread, Frame, InferenceCounts};
use crate::clock::now_ns;

const FINAL: [MessageType; 2] = [MessageType::Stop, MessageType::Error];

struct Phone {
    name: &'static str,
    key: EcdsaKeyPair,
    port: u16,
    pin: [u8; 32],
}

impl Phone {
    /// Opens a session. The invitation is only for a phone that is not paired yet.
    fn connect(&self, invite: Option<String>) -> Result<(ClientWs, String), String> {
        let (mut ws, session) = request_session(self.port, self.pin, &self.key, self.name, invite)?;
        loop {
            let answer = ws.read().map_err(|e| e.to_string())?;
            match PairResponse::decode(answer.to_text().unwrap()).unwrap().status {
                PairStatus::Accepted => break,
                PairStatus::Pending => {
                    let _ = ws.get_ref().sock.set_read_timeout(Some(Duration::from_secs(60)));
                }
                PairStatus::Denied => return Err("denied".into()),
            }
        }
        ws.get_ref().sock.set_nonblocking(true).unwrap();
        Ok((ws, session))
    }

    /// Opens a session and streams pictures of this brightness, like the app.
    fn call(&self, grey: u8) -> Call {
        let mut accepted = None;
        wait_until("the host to accept the phone", || {
            accepted = self.connect(None).ok();
            accepted.is_some()
        });
        let (ws, session) = accepted.unwrap();
        Call::start(ws, session, grey)
    }
}

/// The connection of one session, as the phone sees it.
#[derive(Default)]
struct Line {
    hang_up: AtomicBool,
    /// Sends nothing more, but keeps the connection open.
    mute: AtomicBool,
    heard: Mutex<Vec<MessageType>>,
}

fn pump(
    mut ws: ClientWs,
    to_phone: &mpsc::Sender<Envelope>,
    from_phone: &mpsc::Receiver<SessionInput>,
    line: &Line,
) {
    while !line.hang_up.load(SeqCst) {
        for input in from_phone.try_iter() {
            if let (SessionInput::Message(env, _), false) = (input, line.mute.load(SeqCst)) {
                say(&mut ws, &env);
            }
        }
        match listen(&mut ws) {
            Ok(Some(env)) => {
                line.heard.lock().unwrap().push(env.body.kind());
                let _ = to_phone.send(env);
            }
            Ok(None) => thread::sleep(Duration::from_millis(2)),
            Err(()) => return,
        }
    }
}

fn say(ws: &mut ClientWs, env: &Envelope) {
    // An error shows again when reading.
    let _ = ws.write(Message::Text(proto::encode(env).unwrap().into()));
    let _ = ws.flush();
}

/// The next message of the host, if one is there. An error means that the connection is closed.
fn listen(ws: &mut ClientWs) -> Result<Option<Envelope>, ()> {
    match ws.read() {
        Ok(Message::Text(text)) => Ok(Some(proto::decode_from(&text, Peer::Pc).unwrap())),
        Err(WsError::Io(e)) if e.kind() == ErrorKind::WouldBlock => Ok(None),
        _ => Err(()),
    }
}

/// One session with media.
struct Call {
    sender: NetsimSender,
    line: Arc<Line>,
    session: String,
    to_host: mpsc::Sender<SessionInput>,
    pump: JoinHandle<()>,
}

impl Call {
    fn start(ws: ClientWs, session: String, grey: u8) -> Self {
        let line = Arc::new(Line::default());
        let (to_phone, from_host) = mpsc::channel();
        let (to_host, from_phone) = mpsc::channel();
        let pump = {
            let line = line.clone();
            thread::spawn(move || pump(ws, &to_phone, &from_phone, &line))
        };
        let script = Script { grey: Some(grey), camera: true, ..Script::default() };
        let stop = Arc::new(AtomicBool::new(false));
        let sender = NetsimSender::start(from_host, to_host.clone(), stop, &session, true, script).unwrap();
        Self { sender, line, session, to_host, pump }
    }

    fn ended(&self) -> bool {
        self.pump.is_finished()
    }

    fn heard(&self) -> Vec<MessageType> {
        self.line.heard.lock().unwrap().clone()
    }

    fn told_to_stay_away(&self) -> bool {
        self.heard().iter().any(|kind| FINAL.contains(kind))
    }

    fn hang_up(&self) {
        self.line.hang_up.store(true, SeqCst);
        wait_until("the phone to hang up", || self.ended());
    }

    /// Says something that the scripted phone does not say by itself.
    fn say(&self, generation: u64, seq: u64, body: Body) {
        let env = Envelope { session: self.session.clone(), generation: Generation(generation), seq, body };
        self.to_host.send(SessionInput::Message(env, now_ns())).unwrap();
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Picture {
    connection: u32,
    grey: i32,
    probing: bool,
    geometry_id: Option<u64>,
}

impl Picture {
    fn is(&self, grey: u8) -> bool {
        (self.grey - i32::from(grey)).abs() <= 6
    }
}

/// The program up to its tracking loop.
struct Host {
    cap: CaptureThread,
    phone: Phone,
    invite: String,
    /// What the operator types.
    operator: mpsc::Sender<String>,
    /// The time by which the host gives up. It stands still.
    clock: Arc<AtomicI64>,
    counts: Arc<InferenceCounts>,
    receivers: Arc<Mutex<Vec<Remains>>>,
    dir: PathBuf,
    _serial: MutexGuard<'static, ()>,
}

impl Host {
    /// Waits for the phone "phone-a", which is paired already.
    fn open(name: &str) -> Self {
        Self::open_with(name, true)
    }

    fn open_with(name: &str, paired: bool) -> Self {
        let serial = GST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("taff-reconnect-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let key = gen_p256_key();
        let store = dir.join("phones.json");
        if paired {
            fs::write(&store, store_with("phone-a", &key)).unwrap();
        }
        let receivers = Arc::new(Mutex::new(Vec::new()));
        let opened = receivers.clone();
        *OPENED.lock().unwrap() = Some(Box::new(move |rx| opened.lock().unwrap().push(Remains::of(rx))));
        let counts = Arc::new(InferenceCounts::default());
        let qr_path = dir.join("qr.json");
        let opts = HostOptions {
            receiver: Options { jitter_latency_ms: 10, policy: loopback_policy() },
            port: 0,
            store_path: paired.then_some(store),
            reset_identity: false,
            qr_out_path: Some(qr_path.clone()),
            web_ui: false,
            web_url_out: None,
            web_imu_tx: None,
            mode: None,
            select: SelectPolicy {
                warmup_s: 0.2,
                sample_s: 0.5,
                min_delivered_fraction: 0.01,
                ..SelectPolicy::default()
            },
            counts: counts.clone(),
            announce: false,
        };
        let (operator, lines) = mpsc::channel();
        let clock = Arc::new(AtomicI64::new(0));
        let time = clock.clone();
        let cap = CaptureThread::spawn_with_stop(move |stop| {
            Ok(Box::new(PairedSource::open(&opts, stop, lines, Box::new(move || time.load(SeqCst)))?))
        });
        let mut qr = None;
        wait_until("the host to listen", || {
            let text = fs::read_to_string(&qr_path).unwrap_or_default();
            qr = QrPayload::decode(&text, &loopback_policy()).ok();
            qr.is_some()
        });
        let qr = qr.unwrap();
        let port = qr.ws_endpoint.rsplit(':').next().unwrap().trim_end_matches("/rtc").parse().unwrap();
        let phone = Phone { name: "phone-a", key, port, pin: qr.parse_cert_sha256().unwrap() };
        Self { cap, phone, invite: qr.invite, operator, clock, counts, receivers, dir, _serial: serial }
    }

    /// The next picture for the tracker, if one comes soon. An error means that the program ended.
    fn picture(&self) -> Result<Option<Picture>, String> {
        let Some(frame) = self.cap.slot.take(Duration::from_millis(50)).map_err(|e| format!("{e:#}"))? else {
            return Ok(None);
        };
        self.counts.inferred.fetch_add(1, SeqCst);
        self.counts.tracked.fetch_add(1, SeqCst);
        let Frame { width, height, connection, probing, geometry_id, .. } = frame;
        let middle = (width * height / 2 + width / 2) as usize;
        let grey = (i32::from(frame.data[middle]) - 16) * 255 / 219;
        self.cap.slot.recycle(frame);
        Ok(Some(Picture { connection, grey, probing, geometry_id }))
    }

    /// Reads pictures until one of this brightness arrives. If its connection ended, the phone calls
    /// again, like the app.
    fn pictures(&self, call: &mut Call, grey: u8) -> Vec<Picture> {
        let mut seen: Vec<Picture> = Vec::new();
        wait_until("a picture of the new session", || {
            if call.ended() {
                assert!(!call.told_to_stay_away(), "{:?}", call.heard());
                *call = self.phone.call(grey);
            }
            seen.extend(self.picture().expect("the program ended"));
            seen.last().is_some_and(|picture| picture.is(grey))
        });
        seen
    }

    /// As `pictures`, until the host has chosen the mode of the phone.
    fn chosen(&self, call: &mut Call, grey: u8) -> Vec<Picture> {
        let mut seen = self.pictures(call, grey);
        while seen.last().is_some_and(|picture| picture.probing) || self.receiver().choosing() {
            seen.extend(self.pictures(call, grey));
        }
        seen
    }

    /// Reads pictures until the program ends by itself, and returns its error.
    fn end(&self) -> String {
        let mut error = None;
        wait_until("the program to end", || {
            error = self.picture().err();
            error.is_some()
        });
        error.unwrap()
    }

    fn receiver(&self) -> Remains {
        self.receivers.lock().unwrap().last().unwrap().clone()
    }

    /// Waits until every receiver is gone that was opened so far.
    fn released(&self) {
        wait_until("the old session to be released", || {
            self.receivers.lock().unwrap().iter().all(|receiver| receiver.left().is_empty())
        });
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.cap.stop();
        *OPENED.lock().unwrap() = None;
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// The names of the threads of this process that have one.
#[cfg(windows)]
fn threads() -> Vec<String> {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
    use windows_sys::Win32::System::Threading::{
        GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
    };
    #[repr(C)]
    #[derive(Default)]
    struct Entry {
        size: u32,
        usage: u32,
        thread: u32,
        process: u32,
        priorities: [i32; 2],
        flags: u32,
    }
    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, process: u32) -> *mut c_void;
        fn Thread32First(snapshot: *mut c_void, entry: *mut Entry) -> i32;
        fn Thread32Next(snapshot: *mut c_void, entry: *mut Entry) -> i32;
    }
    const THREADS: u32 = 4;
    let mut entry = Entry { size: size_of::<Entry>() as u32, ..Entry::default() };
    let mut names = Vec::new();
    // SAFETY: `Entry` is THREADENTRY32 with its size set, every handle is open while it is used, and a
    // description is a string that ends with zero and belongs to the caller.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(THREADS, 0);
        let mut more = Thread32First(snapshot, &mut entry);
        while more != 0 {
            let thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, entry.thread);
            let mut text = std::ptr::null_mut();
            if entry.process == std::process::id() && GetThreadDescription(thread, &mut text) >= 0 {
                let len = (0..).take_while(|&i| *text.add(i) != 0).count();
                names.push(String::from_utf16_lossy(std::slice::from_raw_parts(text, len)));
                LocalFree(text.cast());
            }
            CloseHandle(thread);
            more = Thread32Next(snapshot, &mut entry);
        }
        CloseHandle(snapshot);
    }
    names
}

#[cfg(not(windows))]
fn threads() -> Vec<String> {
    let tasks = fs::read_dir("/proc/self/task").unwrap().flatten();
    tasks
        .flat_map(|task| fs::read_to_string(task.path().join("comm")))
        .map(|name| name.trim().into())
        .collect()
}

fn configured() -> ConfiguredStream {
    let size = Size { width: 1280, height: 720 };
    ConfiguredStream {
        lens_id: "0".into(),
        size,
        fps: FpsRange { min: 60, max: 60 },
        crop: Rect { x: 0, y: 0, width: 1280, height: 720 },
        rotation: Rotation::R0,
        mirrored: false,
        color_range: ColorRange::Limited,
        color_matrix: ColorMatrix::Bt709,
        encoder: "enc".into(),
        geometry_id: 1,
        stream_orientation: StreamOrientation::Upright,
    }
}

fn pong(at: i64) -> Body {
    Body::Pong { host_send_ns: at, phone_receive_ns: at, phone_reply_ns: at }
}

/// Connects without media, answers the host's `select`, and says `body` at once and again and again.
/// Returns what the host said until it closed the connection.
fn violate(phone: &Phone, body: &Body, increasing: bool) -> Vec<MessageType> {
    let (mut ws, session) = phone.connect(None).unwrap();
    let mut seq = 0;
    let mut say_next = |ws: &mut ClientWs, generation: Generation, body: Body, next: bool| {
        seq += u64::from(next);
        say(ws, &Envelope { session: session.clone(), generation, seq, body });
    };
    say_next(&mut ws, Generation(0), Body::Caps(Script::default().caps), true);
    let mut heard = Vec::new();
    let mut generation = None;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match listen(&mut ws) {
            Ok(Some(env)) => {
                heard.push(env.body.kind());
                if matches!(env.body, Body::Select(_)) {
                    say_next(&mut ws, env.generation, Body::Configured(configured()), true);
                    generation = Some(env.generation);
                }
                // The app closes the connection when it is told to stop.
                if env.body.kind() == MessageType::Stop {
                    return heard;
                }
            }
            Ok(None) => thread::sleep(Duration::from_millis(1)),
            Err(()) => return heard,
        }
        if let Some(generation) = generation {
            // Over Wi-Fi the phone sends more before it reads the answer.
            for _ in 0..10 {
                say_next(&mut ws, generation, body.clone(), increasing);
                thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(Instant::now() < deadline, "the host kept the session");
    }
}

#[test]
fn pictures_flow_again_after_the_connection_was_lost() {
    let host = Host::open("lost");
    let mut call = host.phone.call(50);
    let first = *host.chosen(&mut call, 50).last().unwrap();
    call.hang_up();
    assert!(!call.told_to_stay_away(), "{:?}", call.heard());
    let mut again = host.phone.call(150);
    let seen = host.pictures(&mut again, 150);
    let (last, before) = seen.split_last().unwrap();
    assert!(before.iter().all(|p| p.connection < last.connection), "{seen:?}");
    assert_eq!(last.geometry_id, first.geometry_id, "the tracker must not need another geometry");
    assert!(!last.probing, "the mode was already chosen");
    // From now on every picture was taken after the reconnect.
    for _ in 0..20 {
        let next = host.picture().unwrap();
        assert!(next.is_none_or(|p| p.is(150) && p.connection == last.connection), "{next:?}");
    }
}

#[test]
fn a_phone_that_goes_silent_after_its_caps_is_given_up() {
    let host = Host::open("silent");
    let (mut ws, session) = host.phone.connect(None).unwrap();
    let caps = Body::Caps(Script::default().caps);
    say(&mut ws, &Envelope { session, generation: Generation(0), seq: 1, body: caps });
    let mut heard = Vec::new();
    wait_until("the host to give the silent phone up", || match listen(&mut ws) {
        Ok(message) => {
            heard.extend(message.map(|env| env.body.kind()));
            false
        }
        Err(()) => true,
    });
    assert!(heard.contains(&MessageType::Select), "{heard:?}");
    assert!(!heard.iter().any(|kind| FINAL.contains(kind)), "{heard:?}");
    let mut call = host.phone.call(100);
    host.pictures(&mut call, 100);
}

#[test]
fn a_protocol_violation_ends_the_program_and_the_phone_is_told() {
    for i in 0..20 {
        let host = Host::open("protocol");
        let phone = thread::scope(|scope| {
            let phone = scope.spawn(|| violate(&host.phone, &pong(now_ns()), false));
            let error = host.end();
            assert!(error.contains("protocol error"), "{error}");
            phone.join().unwrap()
        });
        assert!(phone.ends_with(&[MessageType::Error, MessageType::Stop]), "run {i}: {phone:?}");
    }
}

#[test]
fn an_offer_against_the_lan_policy_ends_the_program_and_the_phone_is_told() {
    let host = Host::open("policy");
    let sdp = "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 96\r\n".to_owned();
    thread::scope(|scope| {
        let phone = scope.spawn(|| violate(&host.phone, &Body::Offer { sdp: Sdp(sdp) }, true));
        let error = host.end();
        assert!(error.contains("no microphone is allowed"), "{error}");
        let heard = phone.join().unwrap();
        assert_eq!(heard.last(), Some(&MessageType::Stop), "{heard:?}");
    });
}

#[test]
fn the_end_of_the_program_leaves_the_phone_free_to_come_back() {
    let mut host = Host::open("program-end");
    let mut call = host.phone.call(50);
    host.pictures(&mut call, 50);
    host.cap.stop();
    wait_until("the connection to close", || call.ended());
    assert!(!call.told_to_stay_away(), "{:?}", call.heard());
}

#[test]
fn ten_reconnects_leave_nothing_behind() {
    let host = Host::open("ten");
    for cycle in 1..=10 {
        let grey = 20 * cycle;
        let mut call = host.phone.call(grey);
        host.pictures(&mut call, grey);
        let running = threads().iter().filter(|name| name.starts_with("phone-rtc")).count();
        assert!(running > 5, "{:?}", threads());
        call.hang_up();
        drop(call);
        host.released();
        // Only the thread that waits for the next connection stays.
        wait_until("the threads of the old session to end", || {
            threads().iter().filter(|name| name.starts_with("phone-rtc")).eq(["phone-rtc-wss"])
        });
        println!("{running} own threads in cycle {cycle}, 1 after it");
    }
}

#[test]
fn the_newest_session_replaces_the_others() {
    let host = Host::open("newest");
    let mut first = host.phone.call(50);
    host.pictures(&mut first, 50);
    // The phone connects twice more before the host can let go of the first session, which nobody
    // closed.
    let mut second = None;
    let mut third = None;
    host.receiver().while_busy(|| {
        second = Some(host.phone.call(100));
        third = Some(host.phone.call(150));
    });
    let (second, mut third) = (second.unwrap(), third.unwrap());
    let seen = host.pictures(&mut third, 150);
    assert!(seen.iter().all(|picture| !picture.is(100)), "{seen:?}");
    for old in [first, second] {
        wait_until("the old connection to close", || old.ended());
        assert!(!old.told_to_stay_away(), "{:?}", old.heard());
    }
}

#[test]
fn the_stop_of_the_program_ends_every_wait() {
    for connected_before in [false, true] {
        let mut host = Host::open("stop");
        if connected_before {
            let mut call = host.phone.call(50);
            host.pictures(&mut call, 50);
            call.hang_up();
            host.released();
        }
        thread::sleep(Duration::from_millis(300));
        assert!(host.picture().is_ok(), "the program did not wait");
        let start = Instant::now();
        host.cap.stop();
        let took = start.elapsed();
        println!("stopped after {took:?}");
        // About 100 ms is normal; a starved machine needs far more.
        assert!(took < Duration::from_secs(1), "{took:?}");
    }
}

#[test]
fn what_a_new_session_can_fix_is_final_for_neither_side() {
    let host = Host::open("recoverable");
    let reason = || "in the background".to_owned();
    for (i, what) in
        ["phone stop", "phone error", "silent phone", "frozen camera", "broken pipeline"].iter().enumerate()
    {
        let grey = 40 * (i as u8 + 1);
        let mut call = host.phone.call(grey);
        host.pictures(&mut call, grey);
        match *what {
            "phone stop" => call.say(1, 1 << 20, Body::Stop { reason: reason() }),
            "phone error" => {
                call.say(1, 1 << 20, Body::Error { code: "camera_lost".into(), reason: reason() });
            }
            "silent phone" => call.line.mute.store(true, SeqCst),
            "frozen camera" => drop(call.sender.pipeline.set_state(gstreamer::State::Paused)),
            _ => host.receiver().break_pipeline(),
        }
        wait_until("the host to close the connection", || {
            host.picture().unwrap_or_else(|e| panic!("{what} ended the program: {e}"));
            call.ended()
        });
        assert!(!call.told_to_stay_away(), "{what}: {:?}", call.heard());
    }
    let mut call = host.phone.call(10);
    host.pictures(&mut call, 10);
}

/// A session without media after the host has selected a mode.
struct Talk {
    ws: ClientWs,
    session: String,
    seq: u64,
    heard: Vec<MessageType>,
}

impl Talk {
    fn start(phone: &Phone) -> Self {
        let (ws, session) = phone.connect(None).unwrap();
        let mut talk = Self { ws, session, seq: 0, heard: Vec::new() };
        talk.say(0, Body::Caps(Script::default().caps));
        wait_until("the host to select a mode", || {
            talk.listen().unwrap();
            talk.heard.contains(&MessageType::Select)
        });
        talk
    }

    fn say(&mut self, generation: u64, body: Body) {
        self.seq += 1;
        let (session, generation) = (self.session.clone(), Generation(generation));
        say(&mut self.ws, &Envelope { session, generation, seq: self.seq, body });
    }

    fn listen(&mut self) -> Result<(), ()> {
        self.heard.extend(listen(&mut self.ws)?.map(|env| env.body.kind()));
        Ok(())
    }
}

#[test]
fn a_backlog_after_a_short_stall_does_not_end_the_session() {
    const BACKLOG: u64 = 800;
    let host = Host::open("backlog");
    let mut talk = Talk::start(&host.phone);
    talk.say(1, Body::Configured(configured()));
    host.receiver().while_busy(|| {
        for capture_seq in 1..=BACKLOG {
            let at = now_ns();
            talk.say(
                1,
                Body::FrameTime(FrameTime {
                    ssrc: 1,
                    rtp_timestamp: capture_seq as u32 * 1500,
                    capture_seq,
                    sensor_ns: at,
                    exposure_ns: Some(1_000_000),
                    encoder_output_ns: at,
                    timebase: SensorTimebase::Realtime,
                }),
            );
        }
        thread::sleep(Duration::from_millis(300));
    });
    wait_until("the host to process the backlog", || {
        let _ = talk.ws.flush();
        talk.listen().expect("the host closed the connection");
        host.receiver().last_seq() == Some(talk.seq)
    });
    talk.heard.clear();
    wait_until("the next ping", || {
        talk.listen().expect("the host closed the connection");
        talk.heard.contains(&MessageType::Ping)
    });
}

#[test]
fn a_phone_that_overfills_a_busy_host_for_too_long_loses_its_session() {
    let host = Host::open("flood");
    let mut talk = Talk::start(&host.phone);
    let start = Instant::now();
    host.receiver().while_busy(|| {
        wait_until("the host to close the connection", || {
            (0..20).for_each(|_| talk.say(1, pong(now_ns())));
            talk.listen().is_err()
        });
    });
    assert!(start.elapsed() >= QUEUE_FULL_TIMEOUT, "closed after {:?}", start.elapsed());
    assert!(!talk.heard.iter().any(|kind| FINAL.contains(kind)), "{:?}", talk.heard);
    let mut call = host.phone.call(100);
    host.pictures(&mut call, 100);
}

#[test]
fn only_an_unknown_phone_needs_the_operator_and_the_invitation() {
    let host = Host::open_with("unknown", false);
    let invite = || Some(host.invite.clone());
    let (ws, session) = thread::scope(|scope| {
        let phone = scope.spawn(|| host.phone.connect(invite()));
        wait_until("the approval", || {
            host.operator.send("y".into()).unwrap();
            phone.is_finished()
        });
        phone.join().unwrap().unwrap()
    });
    let mut call = Call::start(ws, session, 50);
    host.chosen(&mut call, 50);
    call.hang_up();

    let stranger = Phone { key: gen_p256_key(), ..host.phone };
    for invite in [None, invite()] {
        assert_eq!(stranger.connect(invite).err().as_deref(), Some("denied"));
    }
    // The host remembers the phone and its mode, though it has no file for them.
    let mut again = host.phone.call(150);
    let seen = host.pictures(&mut again, 150);
    assert!(seen.last().is_some_and(|picture| !picture.probing), "{seen:?}");
}

#[test]
fn a_new_phone_can_be_approved_while_another_one_streams() {
    let host = Host::open("second-phone");
    let mut call = host.phone.call(50);
    let streaming = host.chosen(&mut call, 50).last().unwrap().connection;
    // A file in place of the folder of the store, so that it cannot be saved: not even that may end the
    // running session.
    fs::remove_dir_all(&host.dir).unwrap();
    fs::write(&host.dir, "").unwrap();
    let second = Phone { name: "phone-b", key: gen_p256_key(), ..host.phone };
    let mut pictures = Vec::new();
    let accepted = thread::scope(|scope| {
        let asking = scope.spawn(|| second.connect(Some(host.invite.clone())));
        wait_until("the approval", || {
            host.operator.send("y".into()).unwrap();
            pictures.extend(host.picture().expect("the program ended"));
            asking.is_finished()
        });
        asking.join().unwrap()
    });
    assert!(accepted.is_ok(), "{:?}", accepted.err());
    let before = pictures.len();
    wait_until("more pictures", || {
        pictures.extend(host.picture().expect("the program ended"));
        pictures.len() >= before + 20
    });
    assert!(pictures.iter().all(|p| p.is(50) && p.connection == streaming), "{pictures:?}");
    assert!(!call.ended());
    fs::remove_file(&host.dir).unwrap();
}

#[test]
fn without_a_picture_the_host_gives_up_after_ten_minutes() {
    const LAST_SECOND: i64 = 1_000_000_000;
    let host = Host::open("give-up");
    let still_there = |what: &str| {
        let until = Instant::now() + Duration::from_millis(400);
        while Instant::now() < until {
            host.picture().unwrap_or_else(|e| panic!("{what}: {e}"));
        }
    };
    host.clock.fetch_add(GIVE_UP_AFTER_NS - LAST_SECOND, SeqCst);
    still_there("no phone for less than ten minutes");
    let mut call = host.phone.call(50);
    host.pictures(&mut call, 50);
    call.hang_up();
    host.released();
    host.clock.fetch_add(GIVE_UP_AFTER_NS - LAST_SECOND, SeqCst);
    still_there("the picture did not count");
    // A phone that connects without ever sending a picture gains no time.
    let sessions = host.receivers.lock().unwrap().len();
    drop(host.phone.connect(None).unwrap());
    wait_until("the session without a picture", || host.receivers.lock().unwrap().len() > sessions);
    host.released();
    still_there("a failed session");
    host.clock.fetch_add(LAST_SECOND, SeqCst);
    let error = host.end();
    assert!(error.contains("no picture from a paired phone for 10 minutes"), "{error}");
}
