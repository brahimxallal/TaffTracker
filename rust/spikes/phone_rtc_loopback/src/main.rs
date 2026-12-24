//! Same-host GStreamer WebRTC H.264 loopback spike.
//!
//! Sender: videotestsrc -> x264enc -> h264parse -> rtph264pay -> webrtcbin (sendonly)
//! Receiver: webrtcbin -> rtph264depay -> h264parse -> decoder -> appsink
//! Signalling is in-process. No STUN/TURN. Prints PASS/FAIL lines; exit 0 only if all pass.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use gst::prelude::*;
use gst_webrtc::{WebRTCSDPType, WebRTCSessionDescription, WebRTCStatsType};

const TARGET_FRAMES: u64 = 300;
const RUN_LIMIT: Duration = Duration::from_secs(12);
const MAP_CAP: usize = 4096;

/// (SSRC, 32-bit RTP timestamp)
type Key = (u32, u32);

struct Track {
    // Sender: one entry per distinct RTP timestamp -> (picture index, occurrences, picture PTS ns).
    sent: HashMap<Key, (u64, u32, Option<u64>)>,
    sent_order: VecDeque<Key>,
    sent_last: Option<Key>,
    sent_pictures: u64,
    // Receiver depayloader input: buffer PTS ns -> distinct keys seen with that PTS.
    recv: HashMap<u64, Vec<Key>>,
    recv_order: VecDeque<u64>,
    recv_packets: u64,
    recv_no_pts: u64,
    // Appsink.
    frames: u64,
    first: Option<Instant>,
    last: Option<Instant>,
    matched: u64,
    no_pts: u64,
    pts_unknown: u64,
    ambiguous: u64,
    not_sent: u64,
    last_idx: Option<u64>,
    increasing: bool,
}

#[derive(Default)]
struct Pending {
    remote_set: bool,
    candidates: Vec<(u32, String)>,
}

fn rtp_key(buf: &gst::BufferRef) -> Option<Key> {
    let rtp = gst_rtp::RTPBuffer::from_buffer_readable(buf).ok()?;
    Some((rtp.ssrc(), rtp.timestamp()))
}

fn record_sent(t: &mut Track, buf: &gst::BufferRef) {
    let Some(key) = rtp_key(buf) else { return };
    if t.sent_last == Some(key) {
        return;
    }
    t.sent_last = Some(key);
    let idx = t.sent_pictures;
    t.sent_pictures += 1;
    let pts = buf.pts().map(|p| p.nseconds());
    let e = t.sent.entry(key).or_insert((idx, 0, pts));
    e.1 += 1;
    if e.1 == 1 {
        t.sent_order.push_back(key);
        if t.sent_order.len() > MAP_CAP {
            let old = t.sent_order.pop_front().unwrap();
            t.sent.remove(&old);
        }
    }
}

fn record_recv(t: &mut Track, buf: &gst::BufferRef) {
    let Some(key) = rtp_key(buf) else { return };
    t.recv_packets += 1;
    let Some(pts) = buf.pts().map(|p| p.nseconds()) else {
        t.recv_no_pts += 1;
        return;
    };
    let keys = t.recv.entry(pts).or_default();
    if keys.is_empty() {
        t.recv_order.push_back(pts);
        if t.recv_order.len() > MAP_CAP {
            let old = t.recv_order.pop_front().unwrap();
            t.recv.remove(&old);
        }
    }
    let keys = t.recv.get_mut(&pts).unwrap();
    if !keys.contains(&key) {
        keys.push(key);
    }
}

fn record_frame(t: &mut Track, pts: Option<gst::ClockTime>) {
    let now = Instant::now();
    t.frames += 1;
    t.first.get_or_insert(now);
    t.last = Some(now);
    let Some(pts) = pts else {
        t.no_pts += 1;
        return;
    };
    let key = match t.recv.get(&pts.nseconds()).map(|v| v.as_slice()) {
        None | Some([]) => {
            t.pts_unknown += 1;
            return;
        }
        Some([k]) => *k,
        Some(_) => {
            t.ambiguous += 1;
            return;
        }
    };
    match t.sent.get(&key) {
        None => t.not_sent += 1,
        Some((_, n, _)) if *n > 1 => t.ambiguous += 1,
        Some((idx, _, _)) => {
            t.matched += 1;
            if let Some(last) = t.last_idx {
                if *idx <= last {
                    t.increasing = false;
                }
            }
            t.last_idx = Some(*idx);
        }
    }
}

fn add_probe(pad: &gst::Pad, track: Arc<Mutex<Track>>, sender: bool) {
    pad.add_probe(gst::PadProbeType::BUFFER | gst::PadProbeType::BUFFER_LIST, move |_, info| {
        let mut t = track.lock().unwrap();
        let f = if sender { record_sent } else { record_recv };
        match &info.data {
            Some(gst::PadProbeData::Buffer(b)) => f(&mut t, b),
            Some(gst::PadProbeData::BufferList(l)) => l.iter().for_each(|b| f(&mut t, b)),
            _ => {}
        }
        gst::PadProbeReturn::Ok
    });
}

fn count_candidate(counts: &Mutex<HashMap<String, u32>>, cand: &str) {
    let tok: Vec<&str> = cand.split_whitespace().collect();
    let proto = tok.get(2).map(|s| s.to_lowercase()).unwrap_or_default();
    let typ = tok.iter().position(|s| *s == "typ").and_then(|i| tok.get(i + 1)).copied().unwrap_or("?");
    *counts.lock().unwrap().entry(format!("{typ}/{proto}")).or_insert(0) += 1;
}

fn deliver(target: &gst::Element, pending: &Mutex<Pending>, mline: u32, cand: String) {
    let mut p = pending.lock().unwrap();
    if p.remote_set {
        drop(p);
        target.emit_by_name::<()>("add-ice-candidate", &[&mline, &cand]);
    } else {
        p.candidates.push((mline, cand));
    }
}

fn mark_remote_set(target: &gst::Element, pending: &Mutex<Pending>) {
    let queued = {
        let mut p = pending.lock().unwrap();
        p.remote_set = true;
        std::mem::take(&mut p.candidates)
    };
    for (mline, cand) in queued {
        target.emit_by_name::<()>("add-ice-candidate", &[&mline, &cand]);
    }
}

/// Round-trip through SDP text, as a real signalling channel would.
fn reparse(desc: &WebRTCSessionDescription, ty: WebRTCSDPType) -> Result<WebRTCSessionDescription> {
    let text = desc.sdp().as_text()?;
    let sdp = gst_sdp::SDPMessage::parse_buffer(text.as_bytes())?;
    Ok(WebRTCSessionDescription::new(ty, sdp))
}

fn promise_desc(
    reply: Result<Option<&gst::StructureRef>, gst::PromiseError>,
    field: &str,
) -> Result<WebRTCSessionDescription> {
    let s = reply.map_err(|e| anyhow!("promise error {e:?}"))?.ok_or_else(|| anyhow!("empty reply"))?;
    Ok(s.get::<WebRTCSessionDescription>(field)?)
}

fn pick_decoder() -> (&'static str, &'static str) {
    match gst::ElementFactory::make("nvh264dec").build() {
        Ok(dec) => {
            let ok = dec.set_state(gst::State::Ready).is_ok();
            let _ = dec.set_state(gst::State::Null);
            if ok {
                ("nvh264dec", "nvh264dec created and reached READY")
            } else {
                ("avdec_h264", "nvh264dec failed to reach READY")
            }
        }
        Err(_) => ("avdec_h264", "nvh264dec factory not available"),
    }
}

fn dtls_state(rtc: &gst::Element, send_side: bool) -> String {
    let Some(tr) = rtc.emit_by_name::<Option<gst_webrtc::WebRTCRTPTransceiver>>("get-transceiver", &[&0i32])
    else {
        return "no-transceiver".into();
    };
    let dtls: Option<gst_webrtc::WebRTCDTLSTransport> = if send_side {
        tr.property::<Option<gst_webrtc::WebRTCRTPSender>>("sender").and_then(|s| s.property("transport"))
    } else {
        tr.property::<Option<gst_webrtc::WebRTCRTPReceiver>>("receiver").and_then(|r| r.property("transport"))
    };
    match dtls {
        None => "no-transport".into(),
        Some(d) => {
            let state = d.property::<gst_webrtc::WebRTCDTLSTransportState>("state");
            let ice = d
                .property::<Option<gst_webrtc::WebRTCICETransport>>("transport")
                .map(|i| format!("{:?}", i.property::<gst_webrtc::WebRTCICEConnectionState>("state")))
                .unwrap_or_else(|| "?".into());
            format!("{state:?} (ice {ice})")
        }
    }
}

fn get_stats(rtc: &gst::Element) -> Option<gst::Structure> {
    let (tx, rx) = mpsc::channel();
    let p = gst::Promise::with_change_func(move |reply| {
        let _ = tx.send(reply.ok().flatten().map(|s| s.to_owned()));
    });
    rtc.emit_by_name::<()>("get-stats", &[&None::<gst::Pad>, &p]);
    rx.recv_timeout(Duration::from_secs(2)).ok().flatten()
}

fn stat_type(s: &gst::StructureRef) -> Option<WebRTCStatsType> {
    s.get::<WebRTCStatsType>("type").ok()
}

fn field_str(s: &gst::StructureRef, f: &str) -> String {
    s.value(f)
        .ok()
        .and_then(|v| v.serialize().ok())
        .map(|g| g.trim_matches('"').to_lowercase())
        .unwrap_or_else(|| "?".into())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct StatEntry {
    stat_type: Option<WebRTCStatsType>,
    id: Option<String>,
    selected_candidate_pair_id: Option<String>,
    local_candidate_id: Option<String>,
    remote_candidate_id: Option<String>,
    candidate_type: Option<String>,
    protocol: Option<String>,
    selected: bool,
    nominated: bool,
    state: Option<String>,
}

fn non_empty_str(s: &gst::StructureRef, f: &str) -> Option<String> {
    s.get::<String>(f).ok().filter(|v| !v.is_empty())
}

fn parse_stat_entries(stats: &gst::StructureRef) -> Vec<StatEntry> {
    stats
        .iter()
        .filter_map(|(_, v)| v.get::<gst::Structure>().ok())
        .map(|s| StatEntry {
            stat_type: stat_type(&s),
            id: non_empty_str(&s, "id"),
            selected_candidate_pair_id: s.get::<String>("selected-candidate-pair-id").ok(),
            local_candidate_id: non_empty_str(&s, "local-candidate-id"),
            remote_candidate_id: non_empty_str(&s, "remote-candidate-id"),
            candidate_type: s.value("candidate-type").ok().map(|_| field_str(&s, "candidate-type")),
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

fn selected_pair_from_entries(entries: &[StatEntry]) -> Option<(String, String, String)> {
    let pair_id = select_pair_id(entries)?;
    let pair = find_stat_entry(entries, pair_id)?;
    let local = find_stat_entry(entries, pair.local_candidate_id.as_deref()?)?;
    let remote = find_stat_entry(entries, pair.remote_candidate_id.as_deref()?)?;
    Some((
        local.candidate_type.clone().unwrap_or_else(|| "?".into()),
        remote.candidate_type.clone().unwrap_or_else(|| "?".into()),
        local.protocol.clone().unwrap_or_else(|| "?".into()),
    ))
}

/// Returns (local type, remote type, protocol) of the selected pair. Never addresses.
fn selected_pair(stats: &gst::StructureRef) -> Option<(String, String, String)> {
    selected_pair_from_entries(&parse_stat_entries(stats))
}

fn stats_shape(stats: &gst::StructureRef) -> String {
    // Debug aid: stat types and field names only, never values.
    stats
        .iter()
        .filter_map(|(_, v)| v.get::<gst::Structure>().ok())
        .map(|s| {
            let names: Vec<String> = s.fields().map(|f| f.to_string()).collect();
            format!("{:?}[{}]", stat_type(&s), names.join(","))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn crate_versions() -> String {
    let lock = include_str!("../Cargo.lock");
    let wanted = ["gstreamer", "gstreamer-app", "gstreamer-webrtc", "gstreamer-sdp", "gstreamer-rtp", "glib"];
    let mut out = Vec::new();
    let mut lines = lock.lines();
    while let Some(l) = lines.next() {
        if let Some(name) = l.strip_prefix("name = \"").and_then(|s| s.strip_suffix('"')) {
            if wanted.contains(&name) {
                if let Some(v) = lines.next().and_then(|v| v.strip_prefix("version = \"")) {
                    out.push(format!("{name} {}", v.trim_end_matches('"')));
                }
            }
        }
    }
    out.join(", ")
}

fn run() -> Result<bool> {
    gst::init()?;
    println!("INFO gstreamer runtime: {}", gst::version_string());
    println!("INFO crates: {}", crate_versions());
    let (decoder, decoder_why) = pick_decoder();

    let track = Arc::new(Mutex::new(Track {
        sent: HashMap::new(),
        sent_order: VecDeque::new(),
        sent_last: None,
        sent_pictures: 0,
        recv: HashMap::new(),
        recv_order: VecDeque::new(),
        recv_packets: 0,
        recv_no_pts: 0,
        frames: 0,
        first: None,
        last: None,
        matched: 0,
        no_pts: 0,
        pts_unknown: 0,
        ambiguous: 0,
        not_sent: 0,
        last_idx: None,
        increasing: true,
    }));
    let done = Arc::new(AtomicBool::new(false));

    // ---- sender ----
    let send_pipe = gst::Pipeline::with_name("sender");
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
    let sparse = gst::ElementFactory::make("h264parse").build()?;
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
    let send_rtc = gst::ElementFactory::make("webrtcbin")
        .name("send")
        .property_from_str("bundle-policy", "max-bundle")
        .build()?;
    send_pipe.add_many([&src, &vcaps, &enc, &sparse, &pay, &rtpcaps, &send_rtc])?;
    gst::Element::link_many([&src, &vcaps, &enc, &sparse, &pay, &rtpcaps])?;
    let sink_pad = send_rtc.request_pad_simple("sink_%u").context("webrtcbin sink pad")?;
    rtpcaps.static_pad("src").unwrap().link(&sink_pad)?;
    let tr = send_rtc
        .emit_by_name::<Option<gst_webrtc::WebRTCRTPTransceiver>>("get-transceiver", &[&0i32])
        .context("sender transceiver")?;
    tr.set_property("direction", gst_webrtc::WebRTCRTPTransceiverDirection::Sendonly);
    add_probe(&pay.static_pad("src").unwrap(), track.clone(), true);

    // ---- receiver ----
    let recv_pipe = gst::Pipeline::with_name("receiver");
    // latency must be set before the internal rtpbin creates its jitter buffers.
    let recv_rtc = gst::ElementFactory::make("webrtcbin")
        .name("recv")
        .property("latency", 10u32)
        .property_from_str("bundle-policy", "max-bundle")
        .build()?;
    recv_pipe.add(&recv_rtc)?;

    let leaky_info = Arc::new(Mutex::new(String::new()));
    {
        let track = track.clone();
        let done = done.clone();
        let leaky_info = leaky_info.clone();
        let pipe = recv_pipe.clone();
        recv_rtc.connect_pad_added(move |_, pad| {
            if pad.direction() != gst::PadDirection::Src {
                return;
            }
            let r = (|| -> Result<()> {
                let depay = gst::ElementFactory::make("rtph264depay").build()?;
                let parse = gst::ElementFactory::make("h264parse").build()?;
                let dec = gst::ElementFactory::make(decoder).build()?;
                let sink = gst::ElementFactory::make("appsink")
                    .property("sync", false)
                    .property("max-buffers", 1u32)
                    .build()?;
                // leaky-type is newer than gstreamer-rs 0.23, so set it by name if present.
                if sink.find_property("leaky-type").is_some() {
                    sink.set_property_from_str("leaky-type", "downstream");
                    *leaky_info.lock().unwrap() = "leaky-type=downstream".into();
                } else {
                    sink.set_property("drop", true);
                    *leaky_info.lock().unwrap() = "drop=true (no leaky-type)".into();
                }
                let appsink = sink.clone().dynamic_cast::<gst_app::AppSink>().unwrap();
                let track2 = track.clone();
                let done2 = done.clone();
                appsink.set_callbacks(
                    gst_app::AppSinkCallbacks::builder()
                        .new_sample(move |s| {
                            let sample = s.pull_sample().map_err(|_| gst::FlowError::Eos)?;
                            if !done2.load(Ordering::SeqCst) {
                                let mut t = track2.lock().unwrap();
                                record_frame(&mut t, sample.buffer().and_then(|b| b.pts()));
                                if t.frames >= TARGET_FRAMES {
                                    done2.store(true, Ordering::SeqCst);
                                }
                            }
                            Ok(gst::FlowSuccess::Ok)
                        })
                        .build(),
                );
                pipe.add_many([&depay, &parse, &dec, &sink])?;
                gst::Element::link_many([&depay, &parse, &dec, &sink])?;
                for e in [&depay, &parse, &dec, &sink] {
                    e.sync_state_with_parent()?;
                }
                let dsink = depay.static_pad("sink").unwrap();
                add_probe(&dsink, track.clone(), false);
                pad.link(&dsink)?;
                Ok(())
            })();
            if let Err(e) = r {
                eprintln!("ERROR receiver chain: {e:#}");
            }
        });
    }

    // ---- in-process signalling ----
    let to_send = Arc::new(Mutex::new(Pending::default()));
    let to_recv = Arc::new(Mutex::new(Pending::default()));
    let send_counts = Arc::new(Mutex::new(HashMap::new()));
    let recv_counts = Arc::new(Mutex::new(HashMap::new()));
    {
        let (recv_rtc, to_recv, counts) = (recv_rtc.clone(), to_recv.clone(), send_counts.clone());
        send_rtc.connect("on-ice-candidate", false, move |v| {
            let mline = v[1].get::<u32>().unwrap();
            let cand = v[2].get::<String>().unwrap();
            if !cand.is_empty() {
                count_candidate(&counts, &cand);
                deliver(&recv_rtc, &to_recv, mline, cand);
            }
            None
        });
    }
    {
        let (send_rtc, to_send, counts) = (send_rtc.clone(), to_send.clone(), recv_counts.clone());
        recv_rtc.connect("on-ice-candidate", false, move |v| {
            let mline = v[1].get::<u32>().unwrap();
            let cand = v[2].get::<String>().unwrap();
            if !cand.is_empty() {
                count_candidate(&counts, &cand);
                deliver(&send_rtc, &to_send, mline, cand);
            }
            None
        });
    }
    {
        let negotiated = AtomicBool::new(false);
        let (recv_rtc, to_send, to_recv) = (recv_rtc.clone(), to_send.clone(), to_recv.clone());
        send_rtc.connect("on-negotiation-needed", false, move |v| {
            if negotiated.swap(true, Ordering::SeqCst) {
                return None;
            }
            let send = v[0].get::<gst::Element>().unwrap();
            let (send2, recv, to_send, to_recv) =
                (send.clone(), recv_rtc.clone(), to_send.clone(), to_recv.clone());
            let p = gst::Promise::with_change_func(move |reply| {
                let r = (|| -> Result<()> {
                    let offer = promise_desc(reply, "offer")?;
                    send2.emit_by_name::<()>("set-local-description", &[&offer, &None::<gst::Promise>]);
                    let remote = reparse(&offer, WebRTCSDPType::Offer)?;
                    recv.emit_by_name::<()>("set-remote-description", &[&remote, &None::<gst::Promise>]);
                    mark_remote_set(&recv, &to_recv);
                    let (recv2, send3) = (recv.clone(), send2.clone());
                    let p2 = gst::Promise::with_change_func(move |reply| {
                        let r = (|| -> Result<()> {
                            let answer = promise_desc(reply, "answer")?;
                            recv2.emit_by_name::<()>(
                                "set-local-description",
                                &[&answer, &None::<gst::Promise>],
                            );
                            let remote = reparse(&answer, WebRTCSDPType::Answer)?;
                            send3.emit_by_name::<()>(
                                "set-remote-description",
                                &[&remote, &None::<gst::Promise>],
                            );
                            mark_remote_set(&send3, &to_send);
                            Ok(())
                        })();
                        if let Err(e) = r {
                            eprintln!("ERROR answer: {e:#}");
                        }
                    });
                    recv.emit_by_name::<()>("create-answer", &[&None::<gst::Structure>, &p2]);
                    Ok(())
                })();
                if let Err(e) = r {
                    eprintln!("ERROR offer: {e:#}");
                }
            });
            send.emit_by_name::<()>("create-offer", &[&None::<gst::Structure>, &p]);
            None
        });
    }

    // ---- run ----
    recv_pipe.set_state(gst::State::Playing)?;
    send_pipe.set_state(gst::State::Playing)?;
    let t0 = Instant::now();
    let buses = [("sender", send_pipe.bus().unwrap()), ("receiver", recv_pipe.bus().unwrap())];
    let mut bus_error: Option<String> = None;
    while !done.load(Ordering::SeqCst) && t0.elapsed() < RUN_LIMIT && bus_error.is_none() {
        for (name, bus) in &buses {
            while let Some(msg) = bus.pop() {
                if let gst::MessageView::Error(e) = msg.view() {
                    let from = msg.src().map(|s| s.name().to_string()).unwrap_or_default();
                    bus_error = Some(format!("{name}/{from}: {}", e.error()));
                }
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let elapsed = t0.elapsed();

    // Read state while still playing.
    let send_dtls = dtls_state(&send_rtc, true);
    let recv_dtls = dtls_state(&recv_rtc, false);
    let send_stats = get_stats(&send_rtc);
    let recv_stats = get_stats(&recv_rtc);
    let rtc_latency = recv_rtc.property::<u32>("latency");
    let mut jb = Vec::new();
    let mut rtpbin_latency = None;
    for e in recv_pipe.iterate_recurse().into_iter().flatten() {
        let fname = e.factory().map(|f| f.name().to_string()).unwrap_or_default();
        if fname == "rtpjitterbuffer" {
            jb.push(e.property::<u32>("latency"));
        } else if fname == "rtpbin" {
            rtpbin_latency = Some(e.property::<u32>("latency"));
        }
    }

    send_pipe.set_state(gst::State::Null)?;
    recv_pipe.set_state(gst::State::Null)?;

    // ---- report ----
    let t = track.lock().unwrap();
    let mut all = bus_error.is_none();
    let pf = |ok: bool| if ok { "PASS" } else { "FAIL" };
    if let Some(e) = &bus_error {
        println!("FAIL bus error: {e}");
    }
    println!(
        "INFO run {:.2}s, first frame after {}",
        elapsed.as_secs_f64(),
        t.first.map(|f| format!("{:.2}s", f.duration_since(t0).as_secs_f64())).unwrap_or_else(|| "-".into())
    );

    let fps = match (t.first, t.last) {
        (Some(a), Some(b)) if t.frames > 1 && b > a => (t.frames - 1) as f64 / (b - a).as_secs_f64(),
        _ => 0.0,
    };
    let ok = t.frames >= TARGET_FRAMES && fps >= 50.0;
    all &= ok;
    println!(
        "{} 1 frames: decoded={} fps={:.1} (target {} frames, >=50 fps)",
        pf(ok),
        t.frames,
        fps,
        TARGET_FRAMES
    );

    let ok = send_dtls.starts_with("Connected") && recv_dtls.starts_with("Connected");
    all &= ok;
    println!("{} 2 dtls: sender={} receiver={}", pf(ok), send_dtls, recv_dtls);

    let fmt_counts = |c: &Mutex<HashMap<String, u32>>| {
        let mut v: Vec<String> = c.lock().unwrap().iter().map(|(k, n)| format!("{k}={n}")).collect();
        v.sort();
        v.join(" ")
    };
    let pair = |s: &Option<gst::Structure>| match s {
        None => ("no-stats".to_string(), None),
        Some(s) => match selected_pair(s) {
            Some(p) => (format!("local={} remote={} proto={}", p.0, p.1, p.2), Some(p)),
            None => (format!("no-pair shape: {}", stats_shape(s)), None),
        },
    };
    let (sp_text, sp) = pair(&send_stats);
    let (rp_text, rp) = pair(&recv_stats);
    let host_udp = |p: &Option<(String, String, String)>| matches!(p, Some((l, r, pr)) if l == "host" && r == "host" && pr == "udp");
    let ok = host_udp(&sp) && host_udp(&rp);
    all &= ok;
    println!("{} 3 ice pair: sender[{}] receiver[{}]", pf(ok), sp_text, rp_text);
    println!("INFO   gathered sender[{}] receiver[{}]", fmt_counts(&send_counts), fmt_counts(&recv_counts));

    let ok = rtc_latency == 10;
    all &= ok;
    println!(
        "{} 4 jitter: webrtcbin.latency={} rtpbin.latency={:?} rtpjitterbuffer.latency={:?}",
        pf(ok),
        rtc_latency,
        rtpbin_latency,
        jb
    );

    let bad = t.frames - t.matched;
    let ok = t.frames > 0 && t.matched * 100 >= t.frames * 95 && t.ambiguous == 0 && t.increasing;
    all &= ok;
    println!(
        "{} 5 ts-map: matched={}/{} unmatched={} (no_pts={} pts_not_at_depay={} not_in_sender={}) ambiguous={} sender_seq_increasing={}",
        pf(ok),
        t.matched,
        t.frames,
        bad - t.ambiguous,
        t.no_pts,
        t.pts_unknown,
        t.not_sent,
        t.ambiguous,
        t.increasing
    );
    println!(
        "INFO   sender_pictures={} depay_packets={} depay_packets_without_pts={}",
        t.sent_pictures, t.recv_packets, t.recv_no_pts
    );

    let ok = t.frames > 0;
    all &= ok;
    println!("{} 6 decoder: {} ({}); appsink {}", pf(ok), decoder, decoder_why, leaky_info.lock().unwrap());
    println!("{}", if all { "RESULT PASS" } else { "RESULT FAIL" });
    Ok(all)
}

fn main() {
    let code = match run() {
        Ok(true) => 0,
        Ok(false) => 1,
        Err(e) => {
            eprintln!("ERROR {e:#}");
            2
        }
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(id: &str, typ: &str, proto: &str) -> StatEntry {
        StatEntry {
            stat_type: Some(WebRTCStatsType::LocalCandidate),
            id: Some(id.into()),
            candidate_type: Some(typ.into()),
            protocol: Some(proto.into()),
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
    fn selected_pair_prefers_transport_field_and_rejects_arbitrary_fallback() {
        let mut arbitrary = pair("p-arb", "l1", "r1");
        arbitrary.state = Some("in-progress".into());
        let chosen = pair("p-sel", "l2", "r2");
        let entries = vec![
            arbitrary,
            chosen,
            cand("l1", "relay", "tcp"),
            cand("r1", "relay", "tcp"),
            cand("l2", "host", "udp"),
            cand("r2", "host", "udp"),
            StatEntry {
                stat_type: Some(WebRTCStatsType::Transport),
                selected_candidate_pair_id: Some("p-sel".into()),
                ..Default::default()
            },
        ];
        assert_eq!(selected_pair_from_entries(&entries), Some(("host".into(), "host".into(), "udp".into())));

        let no_transport =
            vec![pair("p-arb", "l1", "r1"), cand("l1", "host", "udp"), cand("r1", "host", "udp")];
        assert_eq!(selected_pair_from_entries(&no_transport), None);
    }

    #[test]
    fn selected_pair_uses_unique_explicit_pair_only_when_transport_id_absent() {
        let mut empty_transport = StatEntry {
            stat_type: Some(WebRTCStatsType::Transport),
            selected_candidate_pair_id: Some(String::new()),
            ..Default::default()
        };
        let mut p1 = pair("p1", "l1", "r1");
        p1.selected = true;
        let entries =
            vec![empty_transport.clone(), p1.clone(), cand("l1", "host", "udp"), cand("r1", "host", "udp")];
        assert_eq!(selected_pair_from_entries(&entries), None);

        empty_transport.selected_candidate_pair_id = None;
        let entries =
            vec![empty_transport.clone(), p1.clone(), cand("l1", "host", "udp"), cand("r1", "host", "udp")];
        assert_eq!(selected_pair_from_entries(&entries), Some(("host".into(), "host".into(), "udp".into())));

        let mut p2 = pair("p2", "l1", "r1");
        p2.nominated = true;
        p2.state = Some("succeeded".into());
        let ambig = vec![
            empty_transport.clone(),
            p1,
            p2.clone(),
            cand("l1", "host", "udp"),
            cand("r1", "host", "udp"),
        ];
        assert_eq!(selected_pair_from_entries(&ambig), None);

        let nom = vec![empty_transport, p2, cand("l1", "host", "udp"), cand("r1", "host", "udp")];
        assert_eq!(selected_pair_from_entries(&nom), Some(("host".into(), "host".into(), "udp".into())));
    }
}
