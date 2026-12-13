//! TAFF Tracker host in Rust: capture -> letterbox -> YOLO-pose -> tracking
//! core (taff-core) -> 21-byte v2 packet -> ESP32-S3 gimbal.
//!
//! The host never sets the relay (auto-fire) or laser bits; the firmware still
//! lights the lamp on lock from FLAG_TARGET_ACQUIRED.

mod adb;
mod capture;
mod clock;
mod config;
mod detector;
mod imu;
mod output;
mod preprocess;
mod stats;

#[cfg(test)]
mod golden_tests;

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use taff_core::pipeline::{Phase, TrackerCore};
use taff_core::types::Detections;

use capture::{CaptureThread, Source, TimingSource};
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
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum DetectorKind {
    /// Person from the synthetic source; optional simulated GPU time.
    Mock,
    /// ONNX model through ONNX Runtime (needs --features onnx).
    Onnx,
}

#[derive(clap::Args, Debug)]
struct RunArgs {
    /// The same config.yaml the Python host uses.
    #[arg(long, default_value = "config.yaml")]
    config: PathBuf,
    #[arg(long, value_enum, default_value_t = SourceKind::Synthetic)]
    source: SourceKind,
    /// Webcam index (DroidCam is usually 0).
    #[arg(long, default_value_t = 0)]
    camera_index: u32,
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
    /// Detection confidence threshold.
    #[arg(long, default_value_t = 0.25)]
    conf: f32,
    /// Mock only: simulated inference time (ms).
    #[arg(long, default_value_t = 0.0)]
    mock_infer_ms: f64,
    /// Synthetic only: frame rate.
    #[arg(long, default_value_t = 60.0)]
    fps: f64,
    /// Packet output: auto | serial | udp | none. Default: comms.channel, or none for synthetic.
    #[arg(long)]
    output: Option<String>,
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
    /// Use the phone gyro, with the phone-to-gimbal axis map, e.g. "pan=-z,tilt=x".
    #[arg(long)]
    gyro: Option<String>,
    /// Override the prediction lead from packet send to servo arrival (s).
    #[arg(long)]
    lead_s: Option<f64>,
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

fn open_source(a: &RunArgs, cfg: &FileConfig) -> Result<CaptureThread> {
    let src = a.source;
    let pc = cfg.phone_camera.clone();
    let (cw, ch, fps) = (cfg.camera.capture_width, cfg.camera.capture_height, a.fps);
    let cam_fps = cfg.camera.fps;
    let index = a.camera_index;
    let cap_lat = (a.capture_latency_ms * 1e6) as i64;
    let min_delay = (a.phone_min_delay_ms * 1e6) as i64;
    let _ = (index, cap_lat, cam_fps);
    Ok(CaptureThread::spawn(move || -> Result<Box<dyn Source>> {
        Ok(match src {
            SourceKind::Synthetic => Box::new(capture::Synthetic::new(cw, ch, fps, 16_000_000)),
            SourceKind::PhoneYuv => {
                let mut s = capture::PhoneYuv::open(&capture::PhoneYuvOptions {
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
                })?;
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
        })
    }))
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
                    a.conf,
                    &cfg.models.engine_dir,
                    &a.provider,
                )?))
            }
            #[cfg(not(feature = "onnx"))]
            bail!("this build has no ONNX Runtime; rebuild with --features onnx")
        }
    }
}

fn run(a: RunArgs, latency_test: bool) -> Result<()> {
    let cfg = load_config(&a.config)?;
    let mut tcfg = cfg.tracker_config();
    if let Some(l) = a.lead_s {
        tcfg.output.actuation_lead_s = l;
    }
    let imgsz = a.imgsz.unwrap_or(cfg.models.image_size);
    let num_kp = tcfg.schema.num_keypoints;

    let mut det = open_detector(&a, &cfg, imgsz, num_kp)?;
    let channel = a.output.clone().unwrap_or_else(|| {
        if a.source == SourceKind::Synthetic || !cfg.comms.enabled {
            "none".into()
        } else {
            cfg.comms.channel.clone()
        }
    });
    let mut sink = output::open(&channel, &cfg.comms, a.serial.as_deref())?;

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

    let mut cap = open_source(&a, &cfg)?;
    let frames_limit = a.frames.or(if latency_test { Some(1800) } else { None });

    eprintln!("detector: {}", det.name());
    eprintln!("output:   {}", sink.name());
    eprintln!(
        "model input {imgsz}x{imgsz}, target {:?}, lead {:.0} ms",
        cfg.target,
        tcfg.output.actuation_lead_s * 1e3
    );
    eprintln!("relay and laser bits are never set by this host; the lamp follows target lock.");

    let mut pre = preprocess::Preprocessor::new(imgsz);
    let mut dets = Detections::default();
    let mut tracker: Option<TrackerCore> = None;
    let mut stats = Stats::new(a.csv.as_deref())?;
    let mut packet = [0u8; taff_core::protocol::PACKET_V2_SIZE];
    let mut timing_source = TimingSource::Exact;
    let mut last_report = now_ns();
    let mut locked_frames = 0usize;
    let mut send_errors = 0usize;

    loop {
        if frames_limit.is_some_and(|n| stats.len() >= n) {
            break;
        }
        let Some(frame) = cap.slot.take(Duration::from_secs(5))? else {
            eprintln!("no frame for 5 s; is the source running?");
            continue;
        };
        let t_pick = now_ns();
        let lb = pre.run(&frame);
        let t_pre = now_ns();
        let dt = det.detect(&pre.input, &frame, &lb, &mut dets)?;
        let t_det = now_ns();

        let core = tracker.get_or_insert_with(|| {
            eprintln!("source: {}x{} {:?}", frame.width, frame.height, frame.format);
            TrackerCore::new(tcfg.clone(), cfg.camera_model(frame.width, frame.height))
        });
        while let Ok((t, p, ti)) = gyro_rx.try_recv() {
            core.on_gyro(t, p, ti);
        }
        let out = core.step(dets.as_slice(), frame.timing, t_det);
        let t_track = now_ns();
        out.packet.encode_into(&mut packet);
        if let Err(e) = sink.send(&packet) {
            send_errors += 1;
            if send_errors <= 3 {
                eprintln!("send failed: {e:#}");
            }
        }
        let t_sent = now_ns();
        if out.phase == Phase::Tracking {
            locked_frames += 1;
        }
        timing_source = frame.timing_source;

        let tm = frame.timing;
        stats.push(FrameTimes {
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
            last_report = t_sent;
            let n = stats.len();
            eprintln!(
                "{n:>6} frames | host p50 {:.2} ms | inference p50 {:.2} ms | {:?} | dropped {}",
                stats.median(7, 120) as f64 / 1e6,
                stats.median(3, 120) as f64 / 1e6,
                out.phase,
                cap.slot.dropped.load(std::sync::atomic::Ordering::Relaxed),
            );
        }
    }
    cap.stop();
    stats.flush();

    if latency_test || a.csv.is_some() {
        let produced = cap.slot.produced.load(std::sync::atomic::Ordering::Relaxed);
        let dropped = cap.slot.dropped.load(std::sync::atomic::Ordering::Relaxed);
        println!(
            "\nTAFF Tracker (Rust) latency, {} frames after {} warm-up",
            stats.len().saturating_sub(a.warmup),
            a.warmup
        );
        println!("detector {} | output {}", det.name(), sink.name());
        println!("{}", stats.table(a.warmup));
        println!("frames captured {produced}, skipped as stale {dropped}, tracking on {locked_frames} frames, send errors {send_errors}");
        match timing_source {
            TimingSource::Exact => println!("exposure times: exact (synthetic source)"),
            TimingSource::Sensor => println!("exposure times: phone sensor timestamps; the first row and the end-to-end row include --phone-min-delay-ms, an assumption until the LED test"),
            TimingSource::Assumed => println!("exposure times: webcam has none; the first row is --capture-latency-ms, an assumption until the LED test"),
        }
        println!("\"host total\" is what the Rust code controls. End-to-end stops at the USB write; servo motion comes after it.");
    }
    if send_errors > 0 && channel != "none" {
        bail!("{send_errors} packets failed to send");
    }
    Ok(())
}
