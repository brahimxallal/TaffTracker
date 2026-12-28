//! TAFF Tracker host in Rust: capture -> letterbox -> YOLO-pose -> tracking
//! core (taff-core) -> 21-byte v2 packet -> ESP32-S3 gimbal.
//!
//! The host never sets the relay (GPIO 4, Active-HIGH) bit; the laser bit
//! (`FLAG_LASER_ON`, GPIO 14) stays off by default unless explicitly requested
//! via `--laser`.

mod adb;
mod appearance;
mod bg_flow;
mod capture;
mod clock;
mod config;
mod detector;
mod diag;
mod imu;
mod laser_servo;
mod output;
mod pacer;
#[cfg(feature = "phone-rtc")]
mod phone_rtc;
mod preprocess;
mod stats;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod hil_tests;

use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use taff_core::pipeline::{LaserMode, Phase, TrackerConfig, TrackerCore};
use taff_core::types::Detections;

use capture::{CaptureThread, Frame, InferenceCounts, LatestSlot, PixelFormat, Source, TimingSource};
use clock::now_ns;
use config::FileConfig;
use detector::Detector;
use stats::{FrameTimes, Stats};

#[derive(Parser, Debug)]
#[command(name = "taff-tracker", version, about = "TAFF Tracker host (Rust)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Track live and drive the gimbal until Ctrl+C (or --frames).
    Run(RunArgs),
    /// Run a fixed number of frames and print per-stage latency (p50/p95/p99).
    LatencyTest(RunArgs),
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum SourceKind {
    /// Built-in moving subject, no camera needed.
    Synthetic,
    /// A webcam index, e.g. the DroidCam virtual camera (needs --features webcam).
    Webcam,
    /// TaffCam app raw YUV over adb (TAFFYUV1).
    PhoneYuv,
    /// TaffCam H.264 over local WebRTC (needs --features phone-rtc). Output stays disabled.
    PhoneRtc,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum DetectorKind {
    /// Person from the synthetic source; optional simulated GPU time.
    Mock,
    /// ONNX model through ONNX Runtime (needs --features onnx).
    Onnx,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum TargetArg {
    Human,
    Dog,
    Object,
}

#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
enum LaserArg {
    /// Keep laser OFF (default).
    #[default]
    Off,
    /// Turn laser ON only while a target lock is actively acquired.
    Lock,
    /// Keep laser ON on every fresh packet (for boresight alignment).
    Always,
}

impl From<LaserArg> for LaserMode {
    fn from(arg: LaserArg) -> Self {
        match arg {
            LaserArg::Off => LaserMode::Off,
            LaserArg::Lock => LaserMode::OnLock,
            LaserArg::Always => LaserMode::Always,
        }
    }
}

#[derive(clap::Args, Debug)]
struct RunArgs {
    /// The same config.yaml the Python host uses.
    #[arg(long, default_value = "config.yaml")]
    config: PathBuf,
    #[arg(long, value_enum, default_value_t = SourceKind::Synthetic)]
    source: SourceKind,
    /// Webcam index (defaults to the numeric source in config.yaml).
    #[arg(long)]
    camera_index: Option<u32>,
    /// Capture size to request instead of camera.capture_width/height (webcam, synthetic).
    /// The run stops if the source delivers another size.
    #[arg(long, requires = "capture_height")]
    capture_width: Option<u32>,
    #[arg(long, requires = "capture_width")]
    capture_height: Option<u32>,
    /// Webcam only: assumed time from exposure middle to frame arrival (ms).
    /// Measure it with the LED test in DESIGN-RUST.md.
    #[arg(long, default_value_t = 60.0)]
    capture_latency_ms: f64,
    /// Phone YUV only: smallest exposure-to-arrival delay (ms), see DESIGN-RUST.md.
    #[arg(long, default_value_t = 25.0)]
    phone_min_delay_ms: f64,
    #[arg(long, value_enum, default_value_t = DetectorKind::Mock)]
    detector: DetectorKind,
    /// ONNX model exported with a fixed image size.
    #[arg(long)]
    model: Option<PathBuf>,
    /// onnxruntime.dll / libonnxruntime.so to load (else ORT_DYLIB_PATH or PATH).
    #[arg(long)]
    ort_dylib: Option<PathBuf>,
    /// onnx: auto | tensorrt | cuda | cpu
    #[arg(long, default_value = "auto")]
    provider: String,
    /// Model input size; defaults to models.image_size from config.yaml.
    #[arg(long)]
    imgsz: Option<u32>,
    /// Detection confidence threshold; defaults to tracking.confidence_threshold.
    #[arg(long)]
    conf: Option<f32>,
    /// Target schema override: human (17-kpt pose), dog (24-kpt pose), or object (any YOLO/YOLOE/RF-DETR box).
    #[arg(long, value_enum)]
    target: Option<TargetArg>,
    /// Optional class ID filter for multi-class/open-vocab detectors (e.g. 0=person, 32=sports ball).
    #[arg(long)]
    class_id: Option<u16>,
    /// Mock only: simulated inference time (ms).
    #[arg(long, default_value_t = 0.0)]
    mock_infer_ms: f64,
    /// Synthetic only: frame rate.
    #[arg(long, default_value_t = 60.0)]
    fps: f64,
    /// Packet output: auto | serial | udp | none. Tests and synthetic input default to none.
    #[arg(long)]
    output: Option<String>,
    /// Drop frames older than this estimated exposure age before inference or control (ms).
    #[arg(long)]
    max_frame_age_ms: Option<u32>,
    /// Serial port override (e.g. COM4).
    #[arg(long)]
    serial: Option<String>,
    /// Stop after this many frames (latency-test default 1800 = 30 s at 60 fps).
    #[arg(long)]
    frames: Option<usize>,
    /// Frames ignored at the start of the latency table (TensorRT warm-up).
    #[arg(long, default_value_t = 60)]
    warmup: usize,
    /// Write every frame's stage times to this CSV.
    #[arg(long)]
    csv: Option<PathBuf>,
    /// Local flight-recorder directory: writes per-frame trace.csv and sampled RGB/metadata snapshots.
    #[arg(long)]
    diag_dir: Option<PathBuf>,
    /// With --diag-dir, record 100% of every processed frame to frames_rgb24.raw + frames_meta.jsonl.
    #[arg(long, requires = "diag_dir")]
    diag_all_frames: bool,
    /// Use the phone gyro, with the phone-to-gimbal axis map, e.g. "pan=-z,tilt=x".
    #[arg(long)]
    gyro: Option<String>,
    /// Lead from packet send to servo arrival (s). Use 0 for incremental feedback only.
    #[arg(long)]
    lead_s: Option<f64>,
    /// Laser diode (GPIO 14) policy: off (default), lock (on while locked), always (alignment).
    #[arg(long, value_enum, default_value_t = LaserArg::Off)]
    laser: LaserArg,
    /// Override laser/tube boresight pan offset (deg, internal sign; negative pans left so a right-mounted laser hits center).
    #[arg(long, allow_hyphen_values = true)]
    boresight_pan: Option<f64>,
    /// Override laser/tube boresight tilt offset (deg, internal sign).
    #[arg(long, allow_hyphen_values = true)]
    boresight_tilt: Option<f64>,
    /// Dedicated C² trajectory pacer rate (Hz) for live servo output (default 100 Hz; 0 disables pacing).
    #[arg(long)]
    pacer_hz: Option<u32>,
    /// Run a safe 2.35 s startup hardware self-calibration sweep (+-12 deg pan, +-9 deg tilt)
    /// to auto-discover reversed servos, bent brackets, crooked phone clamps, FOV, lag & backlash.
    #[arg(long)]
    self_cal: bool,
    /// phone-rtc: use the same-host test-pattern sender instead of a phone (needs --features phone-rtc-gst).
    #[arg(long)]
    phone_rtc_selftest: bool,
    /// phone-rtc: the LAN interface as a.b.c.d/prefix (overrides phone_rtc.lan in config.yaml).
    #[arg(long)]
    phone_rtc_lan: Option<String>,
    /// phone-rtc: local WSS signalling port (default 9443; 0 chooses an ephemeral port).
    #[arg(long, default_value_t = 9443)]
    phone_rtc_port: u16,
    /// phone-rtc: optional local JSON file for persisted paired phone keys.
    #[arg(long)]
    phone_rtc_store: Option<PathBuf>,
    /// phone-rtc: replace the TLS identity kept next to the store. Every paired phone must then scan a new QR code.
    #[arg(long, requires = "phone_rtc_store")]
    phone_rtc_reset_identity: bool,
    /// phone-rtc: optional local file path to write a 5-minute pairing QR JSON payload.
    #[arg(long)]
    phone_rtc_qr_out: Option<PathBuf>,
    /// phone-rtc: serve the universal browser WebRTC camera UI over HTTPS on the same LAN port.
    #[arg(long, conflicts_with = "phone_rtc_selftest")]
    phone_rtc_web: bool,
    /// phone-rtc: write a 5-minute universal phone pairing URL (`https://<lan>:<port>/?invite=...`) to this private local file.
    #[arg(long, requires = "phone_rtc_web")]
    phone_rtc_web_url_out: Option<PathBuf>,
    /// phone-rtc: use this camera mode, written as WIDTHxHEIGHT@FPS, instead of probing the phone's modes.
    /// It may be a high-speed mode the phone advertises.
    #[arg(long, value_parser = parse_phone_mode, conflicts_with = "phone_rtc_selftest")]
    phone_rtc_mode: Option<(u32, u32, u32)>,
    /// phone-rtc: do not announce the paired host on the LAN (DNS-SD _taffrtc._tcp).
    #[arg(long)]
    phone_rtc_no_announce: bool,
}

/// `WIDTHxHEIGHT@FPS`.
fn parse_phone_mode(text: &str) -> Result<(u32, u32, u32), String> {
    let number = |part: &str| part.parse::<u32>().ok().filter(|&n| n > 0);
    text.split_once('@')
        .and_then(|(size, fps)| {
            let (width, height) = size.split_once('x')?;
            Some((number(width)?, number(height)?, number(fps)?))
        })
        .ok_or_else(|| "write it as WIDTHxHEIGHT@FPS, e.g. 1280x720@30".into())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Run(a) => run(a, false),
        Cmd::LatencyTest(a) => run(a, true),
    }
}

fn load_config(path: &std::path::Path) -> Result<FileConfig> {
    if path.exists() {
        let c = FileConfig::load(path)?;
        eprintln!("config: {}", path.display());
        Ok(c)
    } else {
        eprintln!("config: {} not found, using defaults", path.display());
        Ok(FileConfig::default())
    }
}

fn output_channel<'a>(a: &'a RunArgs, cfg: &'a FileConfig, latency_test: bool) -> &'a str {
    if !cfg.comms.enabled {
        return "none";
    }
    let no_commands = matches!(a.source, SourceKind::Synthetic | SourceKind::PhoneRtc);
    a.output.as_deref().unwrap_or(if latency_test || no_commands { "none" } else { &cfg.comms.channel })
}

/// Default stale-frame ceiling (ms) when `phone-rtc` drives live gimbal output
/// without an explicit `--max-frame-age-ms`. Covers healthy 30 fps Wi-Fi runs
/// (~80-150 ms) while blocking delayed ghost frames after a link stall.
const PHONE_RTC_DEFAULT_LIVE_MAX_AGE_MS: u32 = 300;

/// Only the same-host test pattern stays blocked from moving hardware; paired
/// `phone-rtc` still defaults to `--output none` unless the user explicitly asks
/// for a live channel.
fn check_output_allowed(source: SourceKind, selftest: bool, channel: &str) -> Result<()> {
    if source == SourceKind::PhoneRtc && selftest && channel != "none" {
        bail!("--phone-rtc-selftest only runs with --output none");
    }
    Ok(())
}

fn frame_age_budget_ns(a: &RunArgs, channel: &str) -> Option<i64> {
    let default_ms =
        (a.source == SourceKind::PhoneRtc && channel != "none").then_some(PHONE_RTC_DEFAULT_LIVE_MAX_AGE_MS);
    a.max_frame_age_ms.or(default_ms).map(|ms| i64::from(ms) * 1_000_000)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameOutputGate {
    /// Update the tracker and send the encoded packet to the output sink.
    TrackAndSend,
    /// Update the tracker (for probe target counts), never send to hardware.
    TrackOnly,
    /// Do not update the tracker or send to hardware (unmapped capture time
    /// during live `phone-rtc` output would corrupt lead prediction).
    Hold,
}

fn frame_output_gate(source: SourceKind, live_output: bool, frame: &Frame) -> FrameOutputGate {
    if !live_output {
        return FrameOutputGate::TrackAndSend;
    }
    if frame.probing {
        return FrameOutputGate::TrackOnly;
    }
    if source == SourceKind::PhoneRtc && frame.timing_source == TimingSource::Unmapped {
        return FrameOutputGate::Hold;
    }
    FrameOutputGate::TrackAndSend
}

fn check_phone_mode(a: &RunArgs) -> Result<()> {
    if a.phone_rtc_mode.is_some() && a.source != SourceKind::PhoneRtc {
        bail!("--phone-rtc-mode needs --source phone-rtc");
    }
    Ok(())
}

/// Only a paired phone host announces itself, unless told not to.
#[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
fn phone_rtc_announces(a: &RunArgs) -> bool {
    a.source == SourceKind::PhoneRtc && !a.phone_rtc_selftest && !a.phone_rtc_no_announce
}

/// Requested capture size: the command-line override, else config.yaml.
fn capture_size(a: &RunArgs, cfg: &FileConfig) -> (u32, u32) {
    match (a.capture_width, a.capture_height) {
        (Some(w), Some(h)) => (w, h),
        _ => (cfg.camera.capture_width, cfg.camera.capture_height),
    }
}

/// The mode this run asks the source for. phone-rtc negotiates its mode unless one is fixed.
fn requested_mode(a: &RunArgs, cfg: &FileConfig) -> Option<(u32, u32, f64)> {
    let (w, h) = capture_size(a, cfg);
    match a.source {
        SourceKind::Synthetic => Some((w, h, a.fps)),
        SourceKind::Webcam => Some((w, h, f64::from(cfg.camera.fps))),
        SourceKind::PhoneYuv => {
            Some((cfg.phone_camera.width, cfg.phone_camera.height, f64::from(cfg.phone_camera.fps)))
        }
        SourceKind::PhoneRtc => a.phone_rtc_mode.map(|(w, h, fps)| (w, h, f64::from(fps))),
    }
}

/// Report line that keeps the request apart from what arrived: a requested mode is not a measurement.
fn baseline_line(
    requested: Option<(u32, u32, f64)>,
    delivered: Option<(u32, u32, PixelFormat)>,
    frames: u64,
    elapsed_ns: i64,
) -> String {
    let req = match requested {
        Some((w, h, fps)) => format!("{w}x{h} @ {fps:.0} fps"),
        None => "negotiated mode".into(),
    };
    let del = match delivered {
        Some((w, h, f)) => format!("{w}x{h} {f:?}"),
        None => "no frames".into(),
    };
    let rate = if frames > 0 && elapsed_ns > 0 {
        format!("{:.1} frames/s", frames as f64 * 1e9 / elapsed_ns as f64)
    } else {
        "unknown rate".into()
    };
    format!("requested {req} | delivered {del} at {rate}")
}

fn check_frame_size(expected: Option<(u32, u32)>, width: u32, height: u32) -> Result<()> {
    if let Some((w, h)) = expected {
        if (width, height) != (w, h) {
            bail!("requested capture {w}x{h} but the source delivered {width}x{height}");
        }
    }
    Ok(())
}

/// Reset the tracker whenever the stream geometry identity changes (including
/// transitions between un-geometried `None` frames and a concrete `Some(id)`),
/// so stale state never carries over across a new camera model.
fn should_reset_tracker(current_geom: Option<u64>, next_geom: Option<u64>) -> bool {
    current_geom != next_geom
}

/// The tracker to use for `frame`: a fresh one after a geometry change or a reconnect, with the camera
/// model its source resolved, else the one from `camera.fov`. `current` is the connection and the
/// geometry of the frame before.
fn core_for_frame<'a>(
    tracker: &'a mut Option<TrackerCore>,
    current: &mut Option<(u32, Option<u64>)>,
    frame: &Frame,
    tcfg: &TrackerConfig,
    cfg: &FileConfig,
) -> &'a mut TrackerCore {
    if current.is_some_and(|(connection, geometry_id)| {
        connection != frame.connection || should_reset_tracker(geometry_id, frame.geometry_id)
    }) {
        *tracker = None;
    }
    *current = Some((frame.connection, frame.geometry_id));
    let camera = frame.camera.unwrap_or_else(|| cfg.camera_model(frame.width, frame.height));
    let core = tracker.get_or_insert_with(|| {
        eprintln!("source: {}x{} {:?}", frame.width, frame.height, frame.format);
        TrackerCore::new(tcfg.clone(), camera)
    });
    if *core.camera() != camera {
        core.set_camera(camera);
    }
    core
}

fn timing_source_line(source: TimingSource) -> &'static str {
    match source {
        TimingSource::Exact => "exposure times: exact (synthetic source)",
        TimingSource::Sensor => "exposure times: phone sensor timestamps; the first row and the end-to-end row include --phone-min-delay-ms, an assumption until the LED test",
        TimingSource::Mapped => "exposure times: mapped phone-rtc sensor timestamps (ping/pong clock sync, bounded uncertainty and rolling-shutter exposure midpoint; validate end-to-end delay with the LED test)",
        TimingSource::Assumed => "estimated webcam age uses --capture-latency-ms plus any excess delay visible in media timestamps",
        TimingSource::Unmapped => "exposure times: unknown (no phone clock mapping yet); the capture-age and end-to-end rows start at host receipt of the decoded frame, so they are host-only and not a capture age",
    }
}

/// What the exposure rows of the table are worth: `known` of its frames have a capture time, from
/// `source`, and `unknown` have none.
fn timing_report(source: TimingSource, known: usize, unknown: usize) -> String {
    match (known, unknown) {
        (_, 0) => timing_source_line(source).into(),
        (0, _) => timing_source_line(TimingSource::Unmapped).into(),
        _ => format!(
            "{unknown} of {} frames have no known capture time; the capture-age and end-to-end rows leave them out\n{}",
            known + unknown,
            timing_source_line(source)
        ),
    }
}

fn too_old(exposure_ns: i64, now: i64, budget_ns: Option<i64>) -> bool {
    budget_ns.is_some_and(|limit| now.saturating_sub(exposure_ns) > limit)
}

fn open_source(
    a: &RunArgs,
    cfg: &FileConfig,
    counts: Arc<InferenceCounts>,
    #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))] web_imu_tx: Option<
        mpsc::SyncSender<phone_rtc::signalling::WebImuSample>,
    >,
) -> Result<CaptureThread> {
    let src = a.source;
    let pc = cfg.phone_camera.clone();
    let ((cw, ch), fps) = (capture_size(a, cfg), a.fps);
    let cam_fps = cfg.camera.fps;
    let index = a.camera_index.or_else(|| cfg.source.parse().ok()).unwrap_or(0);
    let cap_lat = (a.capture_latency_ms * 1e6) as i64;
    let min_delay = (a.phone_min_delay_ms * 1e6) as i64;
    let _ = (index, cap_lat, cam_fps);
    #[cfg(feature = "phone-rtc-gst")]
    let rtc_opts = if src == SourceKind::PhoneRtc { Some(phone_rtc_options(a, cfg)?) } else { None };
    #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
    let rtc_host_opts = if src == SourceKind::PhoneRtc && !a.phone_rtc_selftest {
        Some(phone_rtc::host::HostOptions {
            receiver: *rtc_opts.as_ref().expect("phone-rtc options checked"),
            port: a.phone_rtc_port,
            store_path: a.phone_rtc_store.clone(),
            reset_identity: a.phone_rtc_reset_identity,
            qr_out_path: a.phone_rtc_qr_out.clone(),
            web_ui: a.phone_rtc_web,
            web_url_out: a.phone_rtc_web_url_out.clone(),
            web_imu_tx,
            mode: a
                .phone_rtc_mode
                .map(|(width, height, fps)| (phone_rtc::types::Size { width, height }, fps)),
            select: cfg.phone_rtc.select.clone(),
            counts,
            announce: phone_rtc_announces(a),
        })
    } else {
        None
    };
    #[cfg(not(feature = "phone-rtc-gst"))]
    let _ = (a.phone_rtc_selftest, &a.phone_rtc_lan);
    #[cfg(not(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws")))]
    let _ = (
        a.phone_rtc_port,
        &a.phone_rtc_store,
        a.phone_rtc_reset_identity,
        &a.phone_rtc_qr_out,
        a.phone_rtc_web,
        &a.phone_rtc_web_url_out,
        a.phone_rtc_no_announce,
        counts,
    );
    Ok(CaptureThread::spawn_with_stop(move |stop| -> Result<Box<dyn Source>> {
        Ok(match src {
            SourceKind::Synthetic => Box::new(capture::Synthetic::new(cw, ch, fps, 16_000_000)),
            SourceKind::PhoneYuv => {
                let mut s = capture::PhoneYuv::open_with_stop(
                    &capture::PhoneYuvOptions {
                        bind_host: pc.bind_host,
                        frame_port: pc.frame_port,
                        control_port: pc.control_port,
                        adb_reverse: pc.adb_reverse_enabled,
                        adb_path: pc.adb_path,
                        width: pc.width,
                        height: pc.height,
                        fps: pc.fps,
                        exposure_ns: pc.exposure_ns,
                        iso: pc.iso,
                    },
                    stop,
                )?;
                s.set_min_delay_ns(min_delay);
                Box::new(s)
            }
            SourceKind::Webcam => {
                #[cfg(feature = "webcam")]
                {
                    Box::new(capture::Webcam::open(index, cw, ch, cam_fps, cap_lat)?)
                }
                #[cfg(not(feature = "webcam"))]
                bail!("this build has no webcam support; rebuild with --features webcam")
            }
            SourceKind::PhoneRtc => {
                #[cfg(feature = "phone-rtc-gst")]
                {
                    #[cfg(feature = "phone-rtc-ws")]
                    if let Some(host_opts) = rtc_host_opts.as_ref() {
                        return Ok(Box::new(phone_rtc::host::PairedSource::open_with_stop(host_opts, stop)?));
                    }
                    let opts =
                        rtc_opts.as_ref().ok_or_else(|| anyhow::anyhow!("phone-rtc options missing"))?;
                    Box::new(phone_rtc::receiver::Receiver::open_selftest_with_stop(opts, stop)?)
                }
                #[cfg(not(feature = "phone-rtc-gst"))]
                bail!("this build has no phone-rtc media receiver; rebuild with --features phone-rtc-gst (needs GStreamer)")
            }
        })
    }))
}

/// Checked before any capture starts: a LAN interface is required; paired phone mode needs `phone-rtc-ws`.
#[cfg(feature = "phone-rtc-gst")]
fn phone_rtc_options(a: &RunArgs, cfg: &FileConfig) -> Result<phone_rtc::receiver::Options> {
    use anyhow::Context;
    #[cfg(not(feature = "phone-rtc-ws"))]
    if !a.phone_rtc_selftest {
        bail!("paired phone-rtc needs --features phone-rtc-gst,phone-rtc-ws; use --phone-rtc-selftest for the same-host test pattern");
    }
    let lan = a.phone_rtc_lan.as_deref().or(cfg.phone_rtc.lan.as_deref()).context(
        "phone-rtc needs the LAN interface: pass --phone-rtc-lan a.b.c.d/prefix or set phone_rtc.lan",
    )?;
    Ok(phone_rtc::receiver::Options {
        jitter_latency_ms: cfg.phone_rtc.jitter_latency_ms,
        policy: phone_rtc::parse_lan(lan)?,
    })
}

fn open_detector(a: &RunArgs, cfg: &FileConfig, imgsz: u32, num_kp: usize) -> Result<Box<dyn Detector>> {
    let _ = (cfg, imgsz, num_kp);
    match a.detector {
        DetectorKind::Mock => {
            if a.source != SourceKind::Synthetic {
                eprintln!("note: the mock detector only sees subjects from --source synthetic");
            }
            Ok(Box::new(detector::MockDetector::new((a.mock_infer_ms * 1e6) as i64, 1.5)))
        }
        DetectorKind::Onnx => {
            #[cfg(feature = "onnx")]
            {
                use anyhow::Context as _;
                let model = a.model.as_ref().context("--model path/to/model.onnx is required")?;
                Ok(Box::new(detector::OnnxDetector::new(
                    model,
                    a.ort_dylib.as_deref(),
                    imgsz,
                    num_kp,
                    a.conf.unwrap_or(cfg.tracking.confidence_threshold),
                    a.class_id,
                    &cfg.models.engine_dir,
                    &a.provider,
                )?))
            }
            #[cfg(not(feature = "onnx"))]
            bail!("this build has no ONNX Runtime; rebuild with --features onnx")
        }
    }
}

/// How many frames the source captured, and how many of those a newer one replaced. The report is about
/// the mode the source chooses, so what happens while it probes its modes does not count.
#[derive(Default)]
struct CaptureCount {
    seen: (u64, u64),
    probing: (u64, u64),
    /// When the last frame was taken, and how long the source has probed.
    seen_ns: i64,
    probing_ns: i64,
}

impl CaptureCount {
    fn totals(slot: &LatestSlot) -> (u64, u64) {
        (slot.produced.load(Relaxed), slot.dropped.load(Relaxed))
    }

    /// Call for each frame right after it was taken from the slot.
    fn took(&mut self, slot: &LatestSlot, probing: bool, now_ns: i64) {
        let now = Self::totals(slot);
        if probing {
            self.probing.0 += now.0 - self.seen.0;
            self.probing.1 += now.1 - self.seen.1;
            self.probing_ns += now_ns - self.seen_ns;
        }
        self.seen = now;
        self.seen_ns = now_ns;
    }

    /// Captured and replaced, without the probes.
    fn so_far(&self, slot: &LatestSlot) -> (u64, u64) {
        let (produced, dropped) = Self::totals(slot);
        (produced - self.probing.0, dropped - self.probing.1)
    }

    /// `now_ns` on a clock that stands still during the probes.
    fn clock(&self, now_ns: i64) -> i64 {
        now_ns - self.probing_ns
    }
}

/// For a PC on which other programs use every processor. There a decoder started in half a second instead
/// of ten, and a frame waited 0.3 ms instead of 2.2 ms (p99) until it was picked up.
#[cfg(windows)]
fn raise_priority() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn SetPriorityClass(process: *mut std::ffi::c_void, class: u32) -> i32;
    }
    const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x8000;
    // SAFETY: the pseudo handle of this process is always valid.
    if unsafe { SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS) } == 0 {
        eprintln!("the process priority stays as it is: {}", std::io::Error::last_os_error());
    }
}

fn run(a: RunArgs, latency_test: bool) -> Result<()> {
    check_phone_mode(&a)?;
    let mut cfg = load_config(&a.config)?;
    if let Some(t) = a.target {
        cfg.target = match t {
            TargetArg::Human => config::Target::Human,
            TargetArg::Dog => config::Target::Dog,
            TargetArg::Object => config::Target::Object,
        };
    }
    let mut tcfg = cfg.tracker_config();
    if let Some(conf) = a.conf {
        tcfg.assoc.confidence_threshold = conf;
    }
    if !(0.0..=1.0).contains(&tcfg.assoc.confidence_threshold) {
        bail!("detection confidence must be between 0 and 1");
    }
    if a.max_frame_age_ms == Some(0)
        || (a.source == SourceKind::Webcam
            && a.max_frame_age_ms.is_some_and(|ms| ms as f64 <= a.capture_latency_ms))
    {
        bail!("--max-frame-age-ms must leave time for processing after capture");
    }
    let channel = output_channel(&a, &cfg, latency_test);
    let live_output = channel != "none";
    check_output_allowed(a.source, a.phone_rtc_selftest, channel)?;
    let pacer_hz = a.pacer_hz.unwrap_or(if live_output { 100 } else { 0 });
    if pacer_hz > 0 && !(20..=200).contains(&pacer_hz) {
        bail!("--pacer-hz must be 0 (off) or between 20 and 200");
    }
    let use_pacer = live_output && pacer_hz > 0;
    // Wireless UDP + ESP32 200 Hz EMA + MG996R payload inertia has ~170 ms true optical lag
    // (consistently measured at +178..220 ms pacer->optical and +65..69 ms ahead of old 105 ms model
    // across live OPPO takes). Matching GimbalEstimator honestly kills phantom IMM sawtooth velocity.
    // Asymmetric bounds match platformio.ini (-22 deg pan / +41 deg tilt offsets in 0..180 deg servo).
    if channel == "udp" {
        if cfg.gimbal.servo_dead_time_s.is_none() {
            // Matched to empirically measured 60 Hz / 500 Hz zero-copy ESP32-S3 + 6.00 V MG996R
            // (`Td = 35 ms, tau = 25 ms`, 60 ms span); `VideoPlantLagId` auto-adapts upward for
            // sluggish 4.8 V packs or down for STS3215.
            tcfg.servo.dead_time_s = 0.035;
        }
        if cfg.gimbal.servo_tau_s.is_none() {
            tcfg.servo.tau_s = 0.025;
        }
        if a.lead_s.is_none() {
            // Interpolated zero-slope sweet spot between 35 ms (+17 ms lag) and 80 ms (-25 ms over-lead).
            tcfg.output.actuation_lead_s = tcfg.output.actuation_lead_s.max(0.055);
        }
        tcfg.output.lead_max_s = tcfg.output.lead_max_s.max(0.185);
        tcfg.output.pan_min_deg = Some(-tcfg.output.pan_limit_deg.min(105.0));
        tcfg.output.pan_max_deg = Some(tcfg.output.pan_limit_deg.min(60.0));
        tcfg.output.tilt_min_deg = Some(-tcfg.output.tilt_limit_deg.min(49.0));
        tcfg.output.tilt_max_deg = Some(tcfg.output.tilt_limit_deg.min(73.0));
        // Honest open-loop wireless servo lag uncertainty (38 ms vs 6 ms wired default)
        // prevents IMM from hallucinating ±80 dps velocity spikes from backlash/lag phase error
        // whenever real-time gyro is absent; gyro-fused mode still uses 1.5 ms.
        tcfg.gimbal_timing_sigma_s = tcfg.gimbal_timing_sigma_s.max(0.038);
    }
    if a.source == SourceKind::PhoneRtc && live_output {
        // Ride through transient Android/iOS Wi-Fi keyframe bursts (~250-300 ms) smoothly in
        // Projected mode (with attenuated gain) instead of flipping Projected <-> Measured.
        tcfg.output.max_project_age_s = tcfg.output.max_project_age_s.max(0.35);
    }
    if matches!(a.source, SourceKind::PhoneRtc | SourceKind::PhoneYuv)
        && !a.phone_rtc_selftest
        && cfg.camera.rolling_shutter_ms.is_none()
    {
        // Smartphone 720p CMOS rolling-shutter readout (~8 ms top-to-bottom) removes intra-frame
        // phase skew during fast slews purely in math.
        tcfg.rolling_shutter_readout_s = 0.008;
    }
    if use_pacer {
        // The 100 Hz C² pacer owns trajectory smoothing + inverse-play backlash pre-charge and
        // feeds its optical trajectory back into GimbalEstimator. Speed-adaptive OneEuro
        // (3.2 Hz quiet -> 120+ Hz fast) + responsive velocity smoother (alpha=0.55, db=4.5 dps)
        // cut host filter lag during fast sweeps while `hold_scale` keeps standstill statue-still.
        tcfg.output.external_command_feed = true;
        tcfg.output.backlash.enabled = false;
        tcfg.output.one_euro = Some((4.2, 1.80, 1.0));
        tcfg.output.velocity_smoother.alpha = tcfg.output.velocity_smoother.alpha.max(0.55);
        tcfg.output.velocity_smoother.deadband_dps =
            tcfg.output.velocity_smoother.deadband_dps.max(4.5);
    }
    let budget_ns = frame_age_budget_ns(&a, channel);
    if let Some(l) = a.lead_s {
        if !l.is_finite() || l < 0.0 {
            bail!("--lead-s must be a finite, nonnegative number of seconds");
        }
        tcfg.output.actuation_lead_s = l;
    }
    tcfg.output.laser = a.laser.into();
    if let Some(bp) = a.boresight_pan {
        if !bp.is_finite() || bp.abs() > 45.0 {
            bail!("--boresight-pan must be finite and within +-45 degrees");
        }
        tcfg.output.boresight_pan_deg = bp;
        tcfg.output.parallax_pan_deg_per_rad = 0.0;
    }
    if let Some(bt) = a.boresight_tilt {
        if !bt.is_finite() || bt.abs() > 45.0 {
            bail!("--boresight-tilt must be finite and within +-45 degrees");
        }
        tcfg.output.boresight_tilt_deg = bt;
        tcfg.output.parallax_tilt_deg_per_rad = 0.0;
    }
    let imgsz = a.imgsz.unwrap_or(cfg.models.image_size);
    let num_kp = tcfg.schema.num_keypoints;

    #[cfg(windows)]
    raise_priority();
    let mut det = open_detector(&a, &cfg, imgsz, num_kp)?;
    let sink_raw = output::open(channel, &cfg.comms, a.serial.as_deref())?;
    let sink_name = sink_raw.name();
    let link_ready = sink_raw.readiness();
    let (mut direct_sink, pacer) = if use_pacer {
        let pmin = tcfg.output.pan_min_deg.unwrap_or(-tcfg.output.pan_limit_deg);
        let pmax = tcfg.output.pan_max_deg.unwrap_or(tcfg.output.pan_limit_deg);
        let tmin = tcfg.output.tilt_min_deg.unwrap_or(-tcfg.output.tilt_limit_deg);
        let tmax = tcfg.output.tilt_max_deg.unwrap_or(tcfg.output.tilt_limit_deg);
        let mut pcfg = pacer::PacerConfig::for_gimbal(
            pacer_hz,
            tcfg.output.invert_pan,
            tcfg.output.invert_tilt,
            pmin,
            pmax,
            tmin,
            tmax,
        );
        if tcfg.output.steady_follow {
            // The goal already carries its lead; a second one here overshoots every turn.
            pcfg.vel_ff_gain = 0.0;
            // The gear-play push at reversals reaches the camera in full, but the tracker is never
            // told about it, so it reads the push as the person moving.
            pcfg.backlash_half_pan_deg = 0.0;
            pcfg.backlash_half_tilt_deg = 0.0;
            // The live lag here includes the phone's own gyro delay (up to 200 ms on run 22) and
            // slowed the servos for no reason. The goal is already smooth, so arrive quickly.
            pcfg.fixed_lag_s = Some(0.060);
            pcfg.max_acc_pan_dpss *= 1.7;
            pcfg.max_acc_tilt_dpss *= 1.7;
            // The phone rings on its mount at about 8 Hz in every recorded run.
            pcfg.ring_half_period_s = 0.060;
        }
        (None, Some(pacer::ServoPacer::spawn(pcfg, sink_raw)))
    } else {
        (Some(sink_raw), None)
    };
    let mut paced_sent_buf: Vec<(i64, f64, f64, f64, f64)> = Vec::with_capacity(64);

    let (gyro_tx, gyro_rx) = mpsc::channel::<imu::GyroMsg>();
    if let Some(spec) = &a.gyro {
        let map = imu::AxisMap::parse(spec)?;
        if cfg.phone_imu.adb_reverse_enabled {
            adb::reverse(&cfg.phone_imu.adb_path, cfg.phone_imu.sensor_port);
        }
        imu::spawn(cfg.phone_imu.bind_host.clone(), cfg.phone_imu.sensor_port, map, gyro_tx)?;
    } else {
        drop(gyro_tx);
    }

    #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
    let (web_imu_tx, web_imu_rx) = mpsc::sync_channel::<phone_rtc::signalling::WebImuSample>(512);
    #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
    let mut web_imu_clock = clock::OffsetEstimator::with(5_000_000_000, 2_000_000);
    #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
    let mut web_imu_buf: Vec<phone_rtc::signalling::WebImuSample> = Vec::with_capacity(64);
    #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
    let mut web_imu_logged = false;

    let counts = Arc::new(InferenceCounts::default());
    #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
    let mut cap = open_source(&a, &cfg, counts.clone(), a.phone_rtc_web.then_some(web_imu_tx))?;
    #[cfg(not(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws")))]
    let mut cap = open_source(&a, &cfg, counts.clone())?;
    let frames_limit = a.frames.or(if latency_test { Some(1800) } else { None });

    eprintln!("detector: {}", det.name());
    if use_pacer {
        eprintln!("output:   {sink_name} (C2 pacer @ {pacer_hz} Hz)");
    } else {
        eprintln!("output:   {sink_name}");
    }
    if a.max_frame_age_ms.is_none() && a.source == SourceKind::PhoneRtc && live_output {
        eprintln!("phone-rtc: default max frame age {PHONE_RTC_DEFAULT_LIVE_MAX_AGE_MS} ms for live output");
    }
    eprintln!(
        "model input {imgsz}x{imgsz}, target {:?}, lead {:.0} ms",
        cfg.target,
        tcfg.output.actuation_lead_s * 1e3
    );
    if let Some(ac) = &tcfg.auto_ctl {
        let mode = if tcfg.output.actuation_lead_s > 0.0 {
            "bounded IMM prediction, incremental fallback"
        } else {
            "incremental feedback"
        };
        eprintln!(
            "control: {mode} (feedback kp {}/{}, kd {}, deadband {} deg, command slew {} deg/s), conf {}",
            ac.kp_far,
            ac.kp_near,
            ac.kd,
            ac.deadband_deg,
            ac.command_slew_limit_dps,
            a.conf.unwrap_or(cfg.tracking.confidence_threshold)
        );
        eprintln!(
            "smoothing: one_euro={:?}, vel_smooth={} (db {} dps), backlash={}, micro_relock={}fr, aim_sigma={:.1}px, max_proj_age={:.0}ms, servo={:.0}/{:.0}ms, rs={:.1}ms",
            tcfg.output.one_euro,
            tcfg.output.velocity_smoother.enabled,
            tcfg.output.velocity_smoother.deadband_dps,
            tcfg.output.backlash.enabled,
            tcfg.output.micro_relock.ramp_frames,
            tcfg.aim_sigma_px,
            tcfg.output.max_project_age_s * 1e3,
            tcfg.servo.dead_time_s * 1e3,
            tcfg.servo.tau_s * 1e3,
            tcfg.rolling_shutter_readout_s * 1e3,
        );
        eprintln!(
            "boresight: pan={:+.2} deg, tilt={:+.2} deg (parallax={:+.1}/{:+.1} deg/rad @ {:.2} rad) | laser={:?}",
            tcfg.output.boresight_pan_deg,
            tcfg.output.boresight_tilt_deg,
            tcfg.output.parallax_pan_deg_per_rad,
            tcfg.output.parallax_tilt_deg_per_rad,
            tcfg.output.parallax_ref_omega_rad,
            tcfg.output.laser,
        );
    }
    match tcfg.output.laser {
        LaserMode::Off => {
            eprintln!("relay (GPIO 4) and laser (GPIO 14) bits are never set by this host.");
        }
        mode => {
            eprintln!("laser mode {mode:?} active (FLAG_LASER_ON); relay bit is never set by this host.");
        }
    }

    let mut pre = preprocess::Preprocessor::new(imgsz);
    let mut bg_flow = bg_flow::BgFlowEstimator::new();
    let mut startup_cal = (a.self_cal && live_output).then(taff_core::autocal::StartupCalibrator::default);
    let mut cal_prev_target: Option<(i64, f64, f64)> = None;
    let mut dets = Detections::default();
    let mut dummy_dets = Detections::default();
    let mut keepwarm_meta: Option<(Frame, taff_core::yolo::Letterbox, bool)> = None;
    let mut last_real_frame_ns = 0i64;
    let mut tracker: Option<TrackerCore> = None;
    let mut current_stream = None;
    let mut stats = Stats::new(a.csv.as_deref(), latency_test)?;
    let mut diag = match &a.diag_dir {
        Some(dir) => Some(diag::DiagRecorder::open_with_options(dir, a.diag_all_frames)?),
        None => None,
    };
    let mut packet = [0u8; taff_core::protocol::PACKET_V2_SIZE];
    // Of the last frame with a known capture time.
    let mut timing_source = TimingSource::Unmapped;
    let mut last_report = now_ns();
    let mut locked_frames = 0usize;
    let mut send_errors = 0usize;
    let mut expired = 0usize;
    let mut last_count = 0usize;
    let expected_size = a.capture_width.zip(a.capture_height);
    let mut delivered: Option<(u32, u32, PixelFormat)> = None;
    let mut first_frame = (0u64, 0i64);
    let mut count = CaptureCount::default();
    let mut was_probing = false;
    let mut held_unmapped_logged = false;
    let mut frame_clock = taff_core::pipeline::FrameClock::default();
    let mut link_warmed = link_ready.is_none();

    loop {
        if frames_limit.is_some_and(|n| stats.len() + expired >= n) {
            break;
        }
        let wait_timeout = if live_output
            && a.source == SourceKind::PhoneRtc
            && keepwarm_meta.is_some()
            && now_ns().saturating_sub(last_real_frame_ns) < 2_000_000_000
        {
            Duration::from_millis(18)
        } else {
            Duration::from_secs(5)
        };
        let Some(mut frame) = cap.slot.take(wait_timeout)? else {
            #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
            if let Some(core) = &mut tracker {
                if let Some(p) = &pacer {
                    p.drain_sent(&mut paced_sent_buf);
                    for &(t_s, sp, st, vp, vt) in &paced_sent_buf {
                        core.record_actual_command(t_s, sp, st, vp, vt);
                    }
                }
                drain_web_imu(
                    &web_imu_rx,
                    &mut web_imu_buf,
                    &mut web_imu_clock,
                    core,
                    pacer.as_ref(),
                    &mut web_imu_logged,
                );
            }
            if wait_timeout < Duration::from_secs(1) {
                // Keep GTX 1650 SUPER clocks pinned in P0 (~4.6 ms vs 14-60 ms P5/P8 downshift)
                // during 25-30 fps inter-frame idle gaps without touching tracking state.
                if let Some((meta_frame, last_lb, was_on_card)) = &keepwarm_meta {
                    let kw_input = (!*was_on_card).then_some(&pre.input[..]);
                    let _ = det.detect(kw_input, meta_frame, last_lb, &mut dummy_dets);
                }
            } else if a.source != SourceKind::PhoneRtc {
                eprintln!("no frame for 5 s; is the source running?");
            }
            continue;
        };
        let t_pick = now_ns();
        last_real_frame_ns = t_pick;
        count.took(&cap.slot, frame.probing, t_pick);
        if live_output && was_probing && !frame.probing {
            tracker = None;
            current_stream = None;
            bg_flow.reset();
        }
        was_probing = frame.probing;
        if !frame.probing {
            check_frame_size(expected_size, frame.width, frame.height)?;
        }
        if delivered.is_none() && !frame.probing {
            delivered = Some((frame.width, frame.height, frame.format));
            first_frame = (count.so_far(&cap.slot).0, count.clock(t_pick));
        }
        if !frame.probing && !link_warmed {
            if let Some(rdy) = &link_ready {
                let t_wait = std::time::Instant::now();
                let _ = rdy.wait(Duration::from_secs(11));
                link_warmed = true;
                if t_wait.elapsed() > Duration::from_millis(50) {
                    cap.slot.recycle(frame);
                    continue;
                }
            } else {
                link_warmed = true;
            }
        }
        if tcfg.output.steady_follow
            && a.source == SourceKind::PhoneRtc
            && !frame.probing
            && frame.timing_source != TimingSource::Unmapped
        {
            frame.timing.exposure_mid_ns = frame_clock.even(frame.timing.exposure_mid_ns);
        }
        if too_old(frame.timing.exposure_mid_ns, t_pick, budget_ns) {
            expired += usize::from(!frame.probing);
            cap.slot.recycle(frame);
            continue;
        }
        preprocess::check_frame(&frame)?;
        let lb = pre.letterbox(&frame);
        let on_card = det.convert(&pre, &frame);
        if !on_card {
            pre.run(&frame);
        }
        if live_output && a.source == SourceKind::PhoneRtc && !frame.probing {
            if keepwarm_meta
                .as_ref()
                .is_none_or(|(m, _, _)| m.width != frame.width || m.height != frame.height)
            {
                let mut stub = Frame::empty();
                stub.width = frame.width;
                stub.height = frame.height;
                stub.format = frame.format;
                keepwarm_meta = Some((stub, lb, on_card));
            } else if let Some((_, ref mut saved_lb, ref mut saved_card)) = keepwarm_meta {
                *saved_lb = lb;
                *saved_card = on_card;
            }
        }
        let t_pre = now_ns();
        let input = (!on_card).then_some(&pre.input[..]);
        let dt = det.detect(input, &frame, &lb, &mut dets)?;
        if !dets.is_empty() && !frame.data.is_empty() {
            appearance::stamp_appearances(&frame, &mut dets);
        }
        let t_det = now_ns();
        counts.inferred.fetch_add(1, Relaxed);
        if too_old(frame.timing.exposure_mid_ns, t_det, budget_ns) {
            expired += usize::from(!frame.probing);
            cap.slot.recycle(frame);
            continue;
        }

        let (phase, t_track, t_sent) = match frame_output_gate(a.source, live_output, &frame) {
            FrameOutputGate::Hold => {
                while gyro_rx.try_recv().is_ok() {}
                if !held_unmapped_logged {
                    eprintln!("phone-rtc: holding gimbal output while frame capture time is unmapped");
                    held_unmapped_logged = true;
                }
                (Phase::Idle, t_det, t_det)
            }
            gate => {
                if gate == FrameOutputGate::TrackAndSend && held_unmapped_logged {
                    eprintln!("phone-rtc: capture time mapped; resuming gimbal output");
                    held_unmapped_logged = false;
                }
                let core = core_for_frame(&mut tracker, &mut current_stream, &frame, &tcfg, &cfg);
                if let Some(p) = &pacer {
                    p.drain_sent(&mut paced_sent_buf);
                    for &(t_s, sp, st, vp, vt) in &paced_sent_buf {
                        core.record_actual_command(t_s, sp, st, vp, vt);
                    }
                }
                while let Ok((t, p, ti)) = gyro_rx.try_recv() {
                    core.on_gyro(t, p, ti);
                    if let Some(pc) = &pacer {
                        pc.feed_gyro(t, p.to_degrees(), ti.to_degrees(), None);
                    }
                }
                #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
                drain_web_imu(
                    &web_imu_rx,
                    &mut web_imu_buf,
                    &mut web_imu_clock,
                    core,
                    pacer.as_ref(),
                    &mut web_imu_logged,
                );
                // Online universal self-calibration (works on any phone, crooked clamp, even without laser).
                let mut detected_laser: Option<(f64, f64, f64)> = None;
                let mut bg_meas = None;
                if !frame.probing && gate == FrameOutputGate::TrackAndSend {
                    // Always mask any foreground subject — including during `--self-cal` before
                    // `TrackerCore` has acquired lock — using the highest-confidence YOLO box.
                    // The upgraded 10x6 T-silhouette `bg_flow` maintains 80-98% static-wall
                    // coverage on close-ups while preventing a moving person in front of the
                    // lens from ever causing a false self-cal polarity flip (Take 19 fix).
                    let bg_mask = core.subject_box().or_else(|| {
                        dets.as_slice()
                            .iter()
                            .filter(|d| d.score >= 0.45)
                            .max_by(|a, b| a.score.total_cmp(&b.score))
                            .map(|d| d.bbox)
                    });
                    bg_meas = bg_flow.update(&frame, core.camera(), bg_mask);
                    if let Some(bg) = bg_meas {
                        core.observe_background_motion(bg);
                        if let Some(p) = &pacer {
                            let (pmin, pmax, tmin, tmax) = core.active_limits_deg();
                            p.set_limits(pmin, pmax, tmin, tmax);
                            let (vlp, _) = core.video_lag_ms();
                            if vlp > 0.0 {
                                p.set_plant_lag(vlp * 1e-3);
                            }
                        }
                    }
                    // Online 1D epipolar laser-dot closed-loop boresight trim when laser is physically energized.
                    if tcfg.output.laser == LaserMode::Always
                        || (tcfg.output.laser == LaserMode::OnLock && core.subject_box().is_some())
                    {
                        let roi_px = (frame.width as f64 * 0.18).clamp(80.0, 260.0);
                        if let Some(spot) =
                            laser_servo::detect_laser_spot(&frame, core.boresight_pixel(), roi_px)
                        {
                            detected_laser = Some((spot.u_px, spot.v_px, spot.confidence));
                            core.observe_laser_dot(spot.u_px, spot.v_px, spot.confidence);
                        }
                    }
                }
                // Optional 2.35 s safe startup hardware discovery sweep (`--self-cal`):
                // falls back to tracked subject optical motion on featureless blank walls!
                let cal_cmd = if gate == FrameOutputGate::TrackAndSend && !frame.probing {
                    if let Some(sc) = &mut startup_cal {
                        let imu_stationary = core.imu_projected_speed().is_some_and(|s| s < 5.0);
                        if bg_meas.is_none() && !imu_stationary {
                            if let Some(best) = dets
                                .as_slice()
                                .iter()
                                .filter(|d| d.score >= 0.75)
                                .max_by(|a, b| a.score.total_cmp(&b.score))
                            {
                                let (cx, cy) = best.center();
                                let (p1, t1) = core.camera().pixel_to_angle(f64::from(cx), f64::from(cy));
                                let t_curr = frame.timing.exposure_mid_ns;
                                if let Some((t_prev, p0, t0)) = cal_prev_target {
                                    let dt_s = (t_curr - t_prev) as f64 * 1e-9;
                                    if dt_s > 0.008 && dt_s < 0.12 {
                                        core.observe_background_motion(
                                            taff_core::autocal::BackgroundMotion {
                                                t_prev_ns: t_prev,
                                                t_curr_ns: t_curr,
                                                rot_pan_rad: -(p1 - p0),
                                                rot_tilt_rad: -(t1 - t0),
                                                inliers: 6,
                                                quality: 0.75,
                                            },
                                        );
                                    }
                                }
                                cal_prev_target = Some((t_curr, p1, t1));
                            }
                        } else {
                            cal_prev_target = None;
                        }
                        if let Some(cmd) = sc.sample(t_det) {
                            Some(cmd)
                        } else {
                            let mc = core.mount_cal_status();
                            let imu_st = core.phone_imu_status();
                            let (vlag_p, vlag_t) = core.video_lag_ms();
                            let (g_lagged, g_delay_ms) = core.gyro_video_delay_ms();
                            eprintln!(
                                "self-cal: complete | sign=({:+},{:+}) roll={:+.1}d skew={:+.1}d scale=({:.2},{:.2}) updates={} flips={} | vid_lag=({:.0},{:.0})ms imu_lag=({:.0},{:.0})ms imu_sign=({:+},{:+}) vis=({},{}) imu_cont={} imu_fuse={} gyro_vs_vid={:+.0}ms(lagged={})",
                                mc.pan_sign, mc.tilt_sign, mc.roll_deg, mc.skew_deg,
                                mc.scale_pan, mc.scale_tilt, mc.updates, mc.polarity_flips,
                                vlag_p, vlag_t, imu_st.pan_lag_ms, imu_st.tilt_lag_ms,
                                imu_st.pan_sign, imu_st.tilt_sign,
                                imu_st.pan_vis_verified, imu_st.tilt_vis_verified,
                                core.imu_continuous(), core.imu_fusion_allowed(), g_delay_ms, g_lagged,
                            );
                            core.reset_motion_after_self_cal();
                            startup_cal = None;
                            cal_prev_target = None;
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((cp, ct, cvp, cvt)) = cal_cmd {
                    let cal_pkt = core.calibration_packet(t_det, cp, ct, cvp, cvt);
                    let t_track = now_ns();
                    let t_sent = if let Some(p) = &pacer {
                        p.update(pacer::PacerGoal {
                            pan_deg: cp,
                            tilt_deg: ct,
                            pan_vel_dps: cvp,
                            tilt_vel_dps: cvt,
                            confidence: cal_pkt.confidence,
                            state: cal_pkt.state,
                            quality: cal_pkt.quality,
                            latency: cal_pkt.latency,
                            updated_ns: t_track,
                        });
                        send_errors = p.snapshot().send_errors;
                        now_ns()
                    } else if let Some(sink) = &mut direct_sink {
                        cal_pkt.encode_into(&mut packet);
                        if sink.send(&packet).is_err() {
                            send_errors += 1;
                        }
                        now_ns()
                    } else {
                        t_track
                    };
                    (Phase::Idle, t_track, t_sent)
                } else {
                    let out = core.step(dets.as_slice(), frame.timing, t_det);
                    let t_track = now_ns();
                    let t_sent = if gate == FrameOutputGate::TrackAndSend {
                        if let Some(p) = &pacer {
                            p.update(pacer::PacerGoal {
                                pan_deg: out.pan_deg,
                                tilt_deg: out.tilt_deg,
                                pan_vel_dps: out.pan_vel_dps,
                                tilt_vel_dps: out.tilt_vel_dps,
                                confidence: out.packet.confidence,
                                state: out.packet.state,
                                quality: out.packet.quality,
                                latency: out.packet.latency,
                                updated_ns: t_track,
                            });
                            send_errors = p.snapshot().send_errors;
                            now_ns()
                        } else if let Some(sink) = &mut direct_sink {
                            out.packet.encode_into(&mut packet);
                            if let Err(e) = sink.send(&packet) {
                                send_errors += 1;
                                if send_errors <= 3 {
                                    eprintln!("send failed: {e:#}");
                                }
                            }
                            now_ns()
                        } else {
                            t_track
                        }
                    } else {
                        t_track
                    };
                    if let Some(rec) = &mut diag {
                        if !frame.probing {
                            let (bp, bt) = core.active_boresight_deg();
                            let cam_err = out.aim_px.map(|(ax, ay)| {
                                let (pp, pt) = core.pixel_to_gimbal_angle(ax as f64, ay as f64);
                                (pp.to_degrees() + bp, pt.to_degrees() + bt)
                            });
                            let boresight_px = core.boresight_pixel();
                            let gimbal_est = core.gimbal_angle_deg_at(frame.timing.exposure_mid_ns);
                            let mc = core.mount_cal_status();
                            let imu_st = core.phone_imu_status();
                            let laser_trim_deg = core.laser_trim_deg();
                            let mut logged_out = out;
                            let mut eso_bias_pan_deg = 0.0;
                            if let Some(p) = &pacer {
                                let snap = p.snapshot();
                                logged_out.pan_deg = snap.pan_deg;
                                logged_out.tilt_deg = snap.tilt_deg;
                                logged_out.pan_vel_dps = snap.pan_vel_dps;
                                logged_out.tilt_vel_dps = snap.tilt_vel_dps;
                                eso_bias_pan_deg = snap.eso_bias_pan_deg;
                            }
                            let extras = diag::DiagExtras {
                                raw_pan_deg: out.pan_deg,
                                raw_tilt_deg: out.tilt_deg,
                                raw_pan_vel_dps: out.pan_vel_dps,
                                raw_tilt_vel_dps: out.tilt_vel_dps,
                                laser_spot: detected_laser,
                                laser_trim_deg,
                                cal_roll_deg: mc.roll_deg,
                                cal_scale_pan: mc.scale_pan,
                                cal_scale_tilt: mc.scale_tilt,
                                cal_updates: mc.updates,
                                imu_samples: imu_st.samples,
                                gyro_pan_dps: imu_st.pan_rate_dps,
                                gyro_tilt_dps: imu_st.tilt_rate_dps,
                                imu_lag_ms: imu_st.pan_lag_ms,
                                eso_bias_pan_deg,
                            };
                            rec.record(
                                frame.timing.exposure_mid_ns,
                                frame.timing.received_ns,
                                t_det,
                                dt.inference_ns,
                                count.so_far(&cap.slot).1,
                                frame.width,
                                frame.height,
                                imgsz,
                                lb,
                                || {
                                    // Converted on the card: the recorder's copy is made only for a snapshot.
                                    if on_card {
                                        pre.run(&frame);
                                    }
                                    pre.input.clone()
                                },
                                dets.as_slice(),
                                core.subject_box(),
                                cam_err,
                                gimbal_est,
                                (bp, bt),
                                boresight_px,
                                &logged_out,
                                extras,
                            );
                        }
                    }
                    if out.phase == Phase::Tracking {
                        counts.tracked.fetch_add(1, Relaxed);
                        locked_frames += usize::from(!frame.probing);
                    }
                    (out.phase, t_track, t_sent)
                }
            }
        };
        if frame.probing {
            last_report = t_sent;
            cap.slot.recycle(frame);
            continue;
        }
        let capture_known = frame.timing_source != TimingSource::Unmapped;
        if capture_known {
            timing_source = frame.timing_source;
        }

        let tm = frame.timing;
        stats.push(FrameTimes {
            capture_known,
            ns: [
                tm.received_ns - tm.exposure_mid_ns,
                t_pick - tm.received_ns,
                t_pre - t_pick,
                dt.inference_ns,
                dt.decode_ns,
                t_track - t_det,
                t_sent - t_track,
                t_sent - tm.received_ns,
                t_sent - tm.exposure_mid_ns,
            ],
        });
        cap.slot.recycle(frame);

        if t_sent - last_report > 2_000_000_000 {
            let n = stats.len();
            let fps = (n - last_count) as f64 * 1e9 / (t_sent - last_report) as f64;
            last_report = t_sent;
            last_count = n;
            eprintln!(
                "{n:>6} frames | {fps:.1} fps | host p50 {:.2} ms | inference p50 {:.2} ms | {:?} | replaced {} | expired {expired} | send errors {send_errors}",
                stats.median(7) as f64 / 1e6,
                stats.median(3) as f64 / 1e6,
                phase,
                count.so_far(&cap.slot).1,
            );
        }
    }
    let captured_since_first = count.so_far(&cap.slot).0.saturating_sub(first_frame.0);
    let capture_elapsed_ns = count.clock(now_ns()) - first_frame.1;
    drop(pacer);
    cap.stop();
    stats.flush();
    if expired > 0 && stats.len() == 0 {
        bail!("all {expired} frames exceeded the age limit, no commands sent");
    }

    if latency_test || a.csv.is_some() {
        let (produced, dropped) = count.so_far(&cap.slot);
        println!(
            "\nTAFF Tracker (Rust) latency, {} frames after {} warm-up",
            stats.len().saturating_sub(a.warmup),
            a.warmup
        );
        println!("detector {} | output {}", det.name(), sink_name);
        println!("{}", stats.table(a.warmup));
        println!("captured {produced}, replaced {dropped}, expired {expired}, tracked {locked_frames}, send errors {send_errors}");
        if let Some(core) = &tracker {
            let mc = core.mount_cal_status();
            let imu_st = core.phone_imu_status();
            let (ltp, ltt) = core.laser_trim_deg();
            println!(
                "autocal: roll={:+.2} deg, skew={:+.2} deg, sign=({:+},{:+}), scale=({:.3}, {:.3}) ({} updates, {} flips), limits pan=[{:+.0},{:+.0}] tilt=[{:+.0},{:+.0}] | laser_trim=({:+.2},{:+.2}) deg",
                mc.roll_deg, mc.skew_deg, mc.pan_sign, mc.tilt_sign, mc.scale_pan, mc.scale_tilt,
                mc.updates, mc.polarity_flips,
                mc.pan_min_deg, mc.pan_max_deg, mc.tilt_min_deg, mc.tilt_max_deg,
                ltp, ltt,
            );
            println!(
                "phone-imu: {} samples | gravity={} clamp_roll={:+.1} deg | locked(p/t)={}/{} sign=({},{}) | lag=({:.0},{:.0}) ms | scale={:.2}",
                imu_st.samples,
                imu_st.gravity_ready,
                imu_st.clamp_roll_deg,
                imu_st.pan_locked,
                imu_st.tilt_locked,
                imu_st.pan_sign,
                imu_st.tilt_sign,
                imu_st.pan_lag_ms,
                imu_st.tilt_lag_ms,
                imu_st.gyro_scale,
            );
        }
        println!(
            "{}",
            baseline_line(requested_mode(&a, &cfg), delivered, captured_since_first, capture_elapsed_ns)
        );
        if timing_source == TimingSource::Assumed {
            println!("the delivered rate counts frames; a virtual camera can repeat an exposure unnoticed");
        }
        let (known, unknown) = stats.captures(a.warmup);
        println!("{}", timing_report(timing_source, known, unknown));
        println!(
            "Host timing ends at the local output call. Network delivery and servo motion are unmeasured."
        );
    }
    if send_errors > 0 && channel != "none" {
        bail!("{send_errors} packets failed to send");
    }
    Ok(())
}

/// Drain queued browser 6-DOF IMU samples, de-skewing batched HTTP arrival timestamps
/// relative to the newest sample in each batch so oldest samples in a burst never
/// corrupt `OffsetEstimator` by +150..250 ms. Passes raw `arrived_ns` into `TrackerCore`
/// so bursty HTTP transports stay safely gated off real-time gyro fusion.
#[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
fn drain_web_imu(
    rx: &mpsc::Receiver<phone_rtc::signalling::WebImuSample>,
    buf: &mut Vec<phone_rtc::signalling::WebImuSample>,
    clock: &mut clock::OffsetEstimator,
    core: &mut TrackerCore,
    pacer: Option<&pacer::ServoPacer>,
    logged: &mut bool,
) {
    buf.clear();
    while let Ok(s) = rx.try_recv() {
        buf.push(s);
    }
    let mut i = 0usize;
    while i < buf.len() {
        let batch_arrived = buf[i].arrived_ns;
        let mut j = i + 1;
        while j < buf.len() && buf[j].arrived_ns == batch_arrived {
            j += 1;
        }
        let newest_phone_ns = (buf[j - 1].phone_ms * 1e6) as i64;
        for s in &buf[i..j] {
            let phone_ns = (s.phone_ms * 1e6) as i64;
            let eff_arrived = batch_arrived - (newest_phone_ns - phone_ns).max(0);
            let t_host = clock.map_to_host(phone_ns, eff_arrived);
            let raw = taff_core::autocal::RawImuSample {
                t_ns: t_host,
                gyro_dps: s.gyro_dps,
                accel_mps2: s.accel_mps2,
            };
            if let Some((gp_opt, gt_opt)) = core.observe_phone_imu_axes_with_arrival(raw, batch_arrived) {
                let st = core.phone_imu_status();
                if !*logged {
                    *logged = true;
                    eprintln!(
                        "phone-imu: auto-locked (pan_sign={}, tilt_sign={}, vis=({},{}), clamp_roll={:+.1} deg, lag={:.0} ms, scale={:.2}, cont={})",
                        st.pan_sign, st.tilt_sign, st.pan_vis_verified, st.tilt_vis_verified, st.clamp_roll_deg, st.pan_lag_ms, st.gyro_scale, core.imu_continuous()
                    );
                }
                if let Some(p) = pacer {
                    let lag = (st.pan_lag_ms > 0.0).then_some(st.pan_lag_ms * 1e-3);
                    p.feed_gyro_axes(t_host, gp_opt, gt_opt, lag);
                }
            }
        }
        i = j;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn webcam_latency_test_defaults_to_no_output() {
        let cfg = FileConfig::default();
        let Cmd::LatencyTest(mut args) =
            Cli::parse_from(["tracker", "latency-test", "--source", "webcam"]).cmd
        else {
            unreachable!()
        };
        assert_eq!(output_channel(&args, &cfg, true), "none");
        assert_eq!(output_channel(&args, &cfg, false), "auto");
        args.output = Some("udp".into());
        assert_eq!(output_channel(&args, &cfg, false), "udp");
        let mut disabled = cfg;
        disabled.comms.enabled = false;
        assert_eq!(output_channel(&args, &disabled, false), "none");
    }

    fn run_args(extra: &[&str]) -> RunArgs {
        let argv = ["tracker", "run"].iter().chain(extra).copied();
        let Cmd::Run(args) = Cli::parse_from(argv).cmd else { unreachable!() };
        args
    }

    #[test]
    fn phone_rtc_defaults_to_no_output_and_refuses_selftest_output() {
        let cfg = FileConfig::default();
        let args = run_args(&["--source", "phone-rtc"]);
        assert_eq!(output_channel(&args, &cfg, false), "none");
        assert!(check_output_allowed(SourceKind::PhoneRtc, false, "none").is_ok());
        assert!(check_output_allowed(SourceKind::PhoneRtc, true, "none").is_ok());
        for channel in ["auto", "serial", "udp"] {
            assert!(check_output_allowed(SourceKind::PhoneRtc, true, channel).is_err());
            assert!(check_output_allowed(SourceKind::PhoneRtc, false, channel).is_ok());
            assert!(check_output_allowed(SourceKind::Webcam, false, channel).is_ok());
        }
    }

    #[test]
    fn live_phone_rtc_holds_unmapped_and_probing_frames() {
        let mut f = Frame::empty();
        f.timing_source = TimingSource::Unmapped;
        assert_eq!(frame_output_gate(SourceKind::PhoneRtc, true, &f), FrameOutputGate::Hold);
        assert_eq!(frame_output_gate(SourceKind::PhoneRtc, false, &f), FrameOutputGate::TrackAndSend);
        assert_eq!(frame_output_gate(SourceKind::Webcam, true, &f), FrameOutputGate::TrackAndSend);

        f.timing_source = TimingSource::Mapped;
        assert_eq!(frame_output_gate(SourceKind::PhoneRtc, true, &f), FrameOutputGate::TrackAndSend);

        f.probing = true;
        assert_eq!(frame_output_gate(SourceKind::PhoneRtc, true, &f), FrameOutputGate::TrackOnly);
        assert_eq!(frame_output_gate(SourceKind::PhoneRtc, false, &f), FrameOutputGate::TrackAndSend);
    }

    #[test]
    fn live_phone_rtc_defaults_max_frame_age_budget() {
        let rtc = run_args(&["--source", "phone-rtc"]);
        assert_eq!(frame_age_budget_ns(&rtc, "none"), None);
        assert_eq!(
            frame_age_budget_ns(&rtc, "udp"),
            Some(i64::from(PHONE_RTC_DEFAULT_LIVE_MAX_AGE_MS) * 1_000_000)
        );
        let custom = run_args(&["--source", "phone-rtc", "--max-frame-age-ms", "200"]);
        assert_eq!(frame_age_budget_ns(&custom, "udp"), Some(200_000_000));
        let cam = run_args(&["--source", "webcam"]);
        assert_eq!(frame_age_budget_ns(&cam, "udp"), None);
    }

    #[test]
    fn identity_reset_needs_a_store() {
        assert!(!run_args(&["--phone-rtc-store", "phones.json"]).phone_rtc_reset_identity);
        assert!(
            run_args(&["--phone-rtc-store", "phones.json", "--phone-rtc-reset-identity"])
                .phone_rtc_reset_identity
        );
        assert!(Cli::try_parse_from(["tracker", "run", "--phone-rtc-reset-identity"]).is_err());
    }

    #[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
    #[test]
    fn only_a_paired_phone_host_announces_itself() {
        assert!(phone_rtc_announces(&run_args(&["--source", "phone-rtc"])));
        for off in [
            &["--source", "phone-rtc", "--phone-rtc-no-announce"][..],
            &["--source", "phone-rtc", "--phone-rtc-selftest"],
            &["--source", "synthetic"],
            &["--source", "webcam"],
            &["--source", "phone-yuv"],
        ] {
            assert!(!phone_rtc_announces(&run_args(off)), "{off:?}");
        }
    }

    #[test]
    fn a_fixed_phone_mode_needs_the_phone_and_is_the_requested_mode() {
        let mode = "--phone-rtc-mode";
        let args = run_args(&["--source", "phone-rtc", mode, "1280x720@120"]);
        assert_eq!(args.phone_rtc_mode, Some((1280, 720, 120)));
        assert!(check_phone_mode(&args).is_ok());
        assert_eq!(requested_mode(&args, &FileConfig::default()), Some((1280, 720, 120.0)));

        assert!(check_phone_mode(&run_args(&["--source", "webcam"])).is_ok());
        let err = check_phone_mode(&run_args(&["--source", "webcam", mode, "1280x720@30"])).unwrap_err();
        assert!(err.to_string().contains("--source phone-rtc"), "{err}");
        let selftest =
            ["tracker", "run", "--source", "phone-rtc", "--phone-rtc-selftest", mode, "1280x720@30"];
        assert!(Cli::try_parse_from(selftest).is_err());
        for bad in ["1280x720", "1280@30", "x720@30", "1280x720@", "0x720@30", "1280x720@0", "1280x720@29.97"]
        {
            assert!(Cli::try_parse_from(["tracker", "run", mode, bad]).is_err(), "{bad}");
        }
    }

    #[test]
    fn capture_size_override_replaces_config_for_this_run_only() {
        let cfg = FileConfig::default();
        let plain = run_args(&["--source", "webcam"]);
        assert_eq!(capture_size(&plain, &cfg), (cfg.camera.capture_width, cfg.camera.capture_height));
        let hd = run_args(&["--source", "webcam", "--capture-width", "1280", "--capture-height", "720"]);
        assert_eq!(capture_size(&hd, &cfg), (1280, 720));
        assert_eq!(requested_mode(&hd, &cfg), Some((1280, 720, f64::from(cfg.camera.fps))));
        assert!(Cli::try_parse_from(["tracker", "run", "--capture-width", "1280"]).is_err());
        assert_eq!(requested_mode(&run_args(&["--source", "phone-rtc"]), &cfg), None);
    }

    #[test]
    fn baseline_line_keeps_request_and_delivery_apart() {
        let line =
            baseline_line(Some((1280, 720, 60.0)), Some((640, 480, PixelFormat::Rgb8)), 150, 5_000_000_000);
        assert_eq!(line, "requested 1280x720 @ 60 fps | delivered 640x480 Rgb8 at 30.0 frames/s");
        assert_eq!(
            baseline_line(None, None, 0, 0),
            "requested negotiated mode | delivered no frames at unknown rate"
        );
    }

    #[test]
    fn frame_can_expire_during_inference() {
        let exp = 10_000_000;
        let budget = Some(120_000_000);
        assert!(!too_old(exp, 70_000_000, budget));
        assert!(!too_old(exp, 130_000_000, budget));
        assert!(too_old(exp, 130_000_001, budget));
        assert!(!too_old(exp, 300_000_000, None));
    }

    #[test]
    fn capture_size_is_checked_on_every_frame() {
        let mut delivered = None;
        let expected = Some((1280, 720));
        // Frame 1 matches and records `delivered`.
        check_frame_size(expected, 1280, 720).unwrap();
        delivered.get_or_insert((1280, 720));
        // Frame 2 changing resolution must still be rejected even after `delivered` is set.
        assert!(delivered.is_some());
        let err = check_frame_size(expected, 640, 480).unwrap_err();
        assert!(err.to_string().contains("1280x720") && err.to_string().contains("640x480"), "{err:#}");
        // Unconstrained runs allow any size on any frame.
        assert!(check_frame_size(None, 640, 480).is_ok());
    }

    #[test]
    fn tracker_resets_whenever_geometry_id_changes() {
        assert!(!should_reset_tracker(None, None));
        assert!(should_reset_tracker(None, Some(10)));
        assert!(!should_reset_tracker(Some(10), Some(10)));
        assert!(should_reset_tracker(Some(10), Some(20)));
        assert!(should_reset_tracker(Some(10), None));
    }

    #[test]
    fn a_frame_without_its_own_camera_uses_the_config_fov() {
        let cfg = FileConfig::default();
        let tcfg = cfg.tracker_config();
        let (mut tracker, mut id) = (None, None);
        let mut frame = Frame::empty();
        (frame.width, frame.height) = (1280, 720);
        let person = [taff_core::sim::person_at(700.0, 300.0)];
        for sequence in 1..=3 {
            let core = core_for_frame(&mut tracker, &mut id, &frame, &tcfg, &cfg);
            assert_eq!(*core.camera(), cfg.camera_model(1280, 720));
            let out = core.step(&person, frame.timing, 0);
            assert_eq!(out.packet.sequence, sequence, "the same frame size must keep the tracker");
            assert_eq!(out.phase == Phase::Tracking, sequence > 1, "the lock builds up over frames");
        }
        // A new size changes the model in place; only a geometry ID change makes a new tracker.
        (frame.width, frame.height) = (640, 480);
        let core = core_for_frame(&mut tracker, &mut id, &frame, &tcfg, &cfg);
        assert_eq!(*core.camera(), cfg.camera_model(640, 480));
        assert_eq!(core.step(&[], frame.timing, 0).packet.sequence, 4);
    }

    #[test]
    fn a_reconnect_gives_a_fresh_tracker_even_with_equal_geometry() {
        let cfg = FileConfig::default();
        let tcfg = cfg.tracker_config();
        let (mut tracker, mut stream) = (None, None);
        let mut frame = Frame::empty();
        (frame.width, frame.height) = (1280, 720);
        frame.geometry_id = Some(7);
        let person = [taff_core::sim::person_at(700.0, 300.0)];
        // The lock needs two frames of one connection.
        for (connection, tracked) in [(1, false), (1, true), (2, false), (2, true), (3, false)] {
            frame.connection = connection;
            frame.timing.exposure_mid_ns += 30_000_000;
            let core = core_for_frame(&mut tracker, &mut stream, &frame, &tcfg, &cfg);
            let out = core.step(&person, frame.timing, frame.timing.exposure_mid_ns);
            assert_eq!(out.phase == Phase::Tracking, tracked, "connection {connection}");
        }
    }

    #[test]
    fn the_camera_model_of_the_frame_wins_and_a_new_one_replaces_it() {
        let cfg = FileConfig::default();
        let tcfg = cfg.tracker_config();
        let (mut tracker, mut id) = (None, None);
        let mut frame = Frame::empty();
        (frame.width, frame.height) = (1280, 720);
        for hfov in [40.0, 80.0] {
            let camera = taff_core::camera::CameraModel::from_hfov(1280, 720, hfov);
            frame.camera = Some(camera);
            let core = core_for_frame(&mut tracker, &mut id, &frame, &tcfg, &cfg);
            assert_eq!(*core.camera(), camera, "same size, other field of view");
        }
        frame.camera = None;
        let core = core_for_frame(&mut tracker, &mut id, &frame, &tcfg, &cfg);
        assert_eq!(*core.camera(), cfg.camera_model(1280, 720));
    }

    #[test]
    fn only_what_was_captured_while_probing_is_left_out_of_the_report() {
        let slot = LatestSlot::default();
        let mut count = CaptureCount::default();
        let mut first = None;
        for (at, produced, dropped, probing) in [
            (1, 30, 10, true),
            (8, 100, 40, true),
            (9, 103, 41, false),
            (29, 1100, 50, false),
            // The phone reconnected and probes again.
            (35, 1130, 65, true),
            (40, 1160, 70, true),
            (41, 1165, 70, false),
        ] {
            slot.produced.store(produced, Relaxed);
            slot.dropped.store(dropped, Relaxed);
            count.took(&slot, probing, at);
            if !probing {
                first.get_or_insert(count.clock(at));
            }
        }
        slot.produced.store(2000, Relaxed);
        slot.dropped.store(75, Relaxed);
        assert_eq!(count.so_far(&slot), (2000 - 100 - 60, 75 - 40 - 20));
        assert_eq!(count.clock(51) - first.unwrap(), 51 - 9 - (40 - 29));
    }

    #[cfg(windows)]
    #[test]
    fn the_process_runs_above_normal_priority() {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn GetPriorityClass(process: *mut std::ffi::c_void) -> u32;
            fn SetPriorityClass(process: *mut std::ffi::c_void, class: u32) -> i32;
        }
        // SAFETY: the pseudo handle of this process is always valid.
        let (before, raised, restored) = unsafe {
            let before = GetPriorityClass(GetCurrentProcess());
            raise_priority();
            let raised = GetPriorityClass(GetCurrentProcess());
            (before, raised, SetPriorityClass(GetCurrentProcess(), before))
        };
        assert_eq!(raised, 0x8000, "it was {before:#x} before");
        assert_ne!(restored, 0);
    }

    #[test]
    fn the_timing_report_follows_from_the_counts() {
        let line = |source| timing_source_line(source).to_owned();
        let report = |known, unknown| timing_report(TimingSource::Mapped, known, unknown);
        assert_eq!(report(100, 0), line(TimingSource::Mapped));
        assert_eq!(report(0, 100), line(TimingSource::Unmapped), "mapped in the warm-up only");
        let mixed = report(90, 10);
        assert!(mixed.contains("10 of 100 frames"), "{mixed}");
        assert!(mixed.ends_with(&line(TimingSource::Mapped)), "{mixed}");
        // The run was shorter than the warm-up.
        assert_eq!(timing_report(TimingSource::Assumed, 0, 0), line(TimingSource::Assumed));
    }

    #[test]
    fn laser_and_boresight_cli_args_parse_signed_values_and_default_off() {
        let plain = run_args(&[]);
        assert_eq!(plain.laser, LaserArg::Off);
        assert_eq!(plain.boresight_pan, None);
        assert_eq!(plain.boresight_tilt, None);

        let tuned = run_args(&["--laser", "always", "--boresight-pan", "-11.5", "--boresight-tilt", "2.25"]);
        assert_eq!(tuned.laser, LaserArg::Always);
        assert_eq!(tuned.boresight_pan, Some(-11.5));
        assert_eq!(tuned.boresight_tilt, Some(2.25));
    }

    #[test]
    fn timing_source_line_distinguishes_mapped_sensor_and_unmapped() {
        let sensor = timing_source_line(TimingSource::Sensor);
        let mapped = timing_source_line(TimingSource::Mapped);
        let unmapped = timing_source_line(TimingSource::Unmapped);
        assert_ne!(mapped, sensor);
        assert_ne!(mapped, unmapped);
        assert!(mapped.contains("mapped") && mapped.contains("uncertainty"), "{mapped}");
        assert!(mapped.contains("rolling-shutter"), "{mapped}");
        assert!(!mapped.contains("--phone-min-delay-ms"), "{mapped}");
        assert!(!mapped.contains("host-only"), "{mapped}");
        assert!(sensor.contains("--phone-min-delay-ms"), "{sensor}");
        assert!(unmapped.contains("host-only"), "{unmapped}");
    }
}
