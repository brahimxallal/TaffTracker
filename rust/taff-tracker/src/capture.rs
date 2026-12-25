//! Frame sources and the latest-frame hand-off.
//!
//! A capture thread owns the source and always overwrites one shared slot, so
//! the tracker never works on a stale frame and never queues (the same rule as
//! the Python host's `buffer_size: 1`). Used buffers come back through a small
//! pool, so steady-state capture allocates nothing.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
#[cfg(feature = "webcam")]
use nokhwa::utils::{CameraFormat, FrameFormat, Resolution};
use taff_core::camera::CameraModel;
use taff_core::types::FrameTiming;

use crate::clock::{now_ns, OffsetEstimator};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb8,
    I420,
    Nv12,
    Nv21,
}

impl PixelFormat {
    /// Bytes of one `width` x `height` picture. The 4:2:0 formats need a non-zero, even width and height.
    pub fn frame_len(self, width: u32, height: u32) -> Result<usize> {
        let (w, h) = (width as usize, height as usize);
        if self != PixelFormat::Rgb8 && (w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0) {
            bail!(
                "frame size {width}x{height}: 4:2:0 formats (I420, NV12, NV21) need a non-zero, even width and height"
            );
        }
        w.checked_mul(h)
            .and_then(|pixels| match self {
                PixelFormat::Rgb8 => pixels.checked_mul(3),
                _ => pixels.checked_add(pixels / 2),
            })
            .with_context(|| format!("frame size {width}x{height} is too large"))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum YuvMatrix {
    #[default]
    Bt601,
    Bt709,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum YuvRange {
    #[default]
    Limited,
    Full,
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub matrix: YuvMatrix,
    pub range: YuvRange,
    pub data: Vec<u8>,
    pub seq: u64,
    pub timing: FrameTiming,
    /// Where the exposure-time estimate came from, for the report.
    pub timing_source: TimingSource,
    /// Optional stream geometry identifier (set by `phone-rtc` when configured).
    pub geometry_id: Option<u64>,
    /// Camera model resolved by the source. `None`: use `camera.fov` from config.yaml.
    pub camera: Option<CameraModel>,
    /// Which connection of the source it came over (`phone-rtc`). The scene may have changed in between.
    pub connection: u32,
    /// The source is only trying this mode (`phone-rtc`): track the frame, but leave it out of the report.
    pub probing: bool,
    /// Synthetic source only: true nose position (px), read by the mock detector.
    pub truth: Option<(f32, f32)>,
}

/// What the tracking loop made of the frames, for a source that compares its modes.
#[derive(Debug, Default)]
pub struct InferenceCounts {
    pub inferred: AtomicU64,
    /// Frames after which the tracker had a target.
    pub tracked: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimingSource {
    /// Sensor timestamp mapped to the host clock (phone YUV).
    Sensor,
    /// Verified `phone-rtc` sensor-to-host clock mapping (with uncertainty and rolling-shutter caveat).
    #[cfg_attr(not(feature = "phone-rtc-gst"), allow(dead_code))]
    Mapped,
    /// Webcam media timing with an assumed capture latency floor.
    #[cfg_attr(not(feature = "webcam"), allow(dead_code))]
    Assumed,
    /// Exact (synthetic).
    Exact,
    /// No sender-clock mapping yet: exposure time is set to the host receive time (phone-rtc).
    #[cfg_attr(not(feature = "phone-rtc-gst"), allow(dead_code))]
    Unmapped,
}

impl Frame {
    pub fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            format: PixelFormat::Rgb8,
            matrix: YuvMatrix::Bt601,
            range: YuvRange::Limited,
            data: Vec::new(),
            seq: 0,
            timing: FrameTiming::default(),
            timing_source: TimingSource::Exact,
            geometry_id: None,
            camera: None,
            connection: 0,
            probing: false,
            truth: None,
        }
    }
}

/// Something that blocks until the next frame and writes it into `out`.
pub trait Source {
    fn name(&self) -> &'static str;
    fn next_frame(&mut self, out: &mut Frame) -> Result<()>;
}

#[derive(Default)]
struct SlotInner {
    latest: Option<Frame>,
    pool: Vec<Frame>,
    closed: bool,
    error: Option<String>,
}

/// Single-slot mailbox: writers overwrite, the reader always gets the newest.
#[derive(Default)]
pub struct LatestSlot {
    inner: Mutex<SlotInner>,
    cv: Condvar,
    pub produced: AtomicU64,
    pub dropped: AtomicU64,
}

impl LatestSlot {
    fn spare(&self) -> Frame {
        self.inner.lock().unwrap().pool.pop().unwrap_or_else(Frame::empty)
    }

    fn publish(&self, f: Frame) {
        let mut g = self.inner.lock().unwrap();
        if let Some(old) = g.latest.replace(f) {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            g.pool.push(old);
        }
        self.produced.fetch_add(1, Ordering::Relaxed);
        drop(g);
        self.cv.notify_one();
    }

    fn close(&self, error: Option<String>) {
        let mut g = self.inner.lock().unwrap();
        g.closed = true;
        g.error = error;
        drop(g);
        self.cv.notify_all();
    }

    /// Wait up to `timeout` for a frame. `Ok(None)` on timeout.
    pub fn take(&self, timeout: Duration) -> Result<Option<Frame>> {
        let g = self.inner.lock().unwrap();
        let (mut g, _) = self.cv.wait_timeout_while(g, timeout, |s| s.latest.is_none() && !s.closed).unwrap();
        if let Some(f) = g.latest.take() {
            return Ok(Some(f));
        }
        if g.closed {
            match g.error.take() {
                Some(e) => bail!("capture stopped: {e}"),
                None => bail!("capture finished"),
            }
        }
        Ok(None)
    }

    pub fn recycle(&self, f: Frame) {
        let mut g = self.inner.lock().unwrap();
        if g.pool.len() < 4 {
            g.pool.push(f);
        }
    }
}

pub struct CaptureThread {
    pub slot: Arc<LatestSlot>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl CaptureThread {
    /// Runs `make` on the capture thread (some camera APIs are not `Send`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn spawn<F>(make: F) -> Self
    where
        F: FnOnce() -> Result<Box<dyn Source>> + Send + 'static,
    {
        Self::spawn_with_stop(|_stop| make())
    }

    /// Runs `make` on the capture thread with a shared stop flag so blocking
    /// sources can cancel promptly when [`Self::stop`] or `Drop` runs.
    pub fn spawn_with_stop<F>(make: F) -> Self
    where
        F: FnOnce(Arc<AtomicBool>) -> Result<Box<dyn Source>> + Send + 'static,
    {
        let slot = Arc::new(LatestSlot::default());
        let stop = Arc::new(AtomicBool::new(false));
        let (s, st) = (slot.clone(), stop.clone());
        let handle = std::thread::Builder::new()
            .name("capture".into())
            .spawn(move || {
                let mut src = match make(st.clone()) {
                    Ok(s) => s,
                    Err(e) => {
                        if st.load(Ordering::SeqCst) {
                            return s.close(None);
                        }
                        return s.close(Some(format!("{e:#}")));
                    }
                };
                while !st.load(Ordering::SeqCst) {
                    let mut f = s.spare();
                    match src.next_frame(&mut f) {
                        Ok(()) => {
                            if st.load(Ordering::SeqCst) {
                                break;
                            }
                            s.publish(f);
                        }
                        Err(e) => {
                            if st.load(Ordering::SeqCst) {
                                break;
                            }
                            return s.close(Some(format!("{}: {e:#}", src.name())));
                        }
                    }
                }
                s.close(None);
            })
            .expect("spawn capture thread");
        Self { slot, stop, handle: Some(handle) }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for CaptureThread {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// Synthetic source

/// Gray frames at a fixed rate with a known subject path, for latency tests
/// without a camera and for CI. The mock detector reads `Frame::truth`.
pub struct Synthetic {
    width: u32,
    height: u32,
    period: Duration,
    exposure_ns: i64,
    start: Instant,
    next: Instant,
    seq: u64,
}

impl Synthetic {
    pub fn new(width: u32, height: u32, fps: f64, exposure_ns: i64) -> Self {
        let now = Instant::now();
        Self {
            width,
            height,
            period: Duration::from_secs_f64(1.0 / fps.max(1.0)),
            exposure_ns,
            start: now,
            next: now,
            seq: 0,
        }
    }
}

impl Source for Synthetic {
    fn name(&self) -> &'static str {
        "synthetic"
    }

    fn next_frame(&mut self, out: &mut Frame) -> Result<()> {
        let now = Instant::now();
        if self.next > now {
            std::thread::sleep(self.next - now);
        }
        self.next += self.period;
        let t = self.start.elapsed().as_secs_f64();
        let (w, h) = (self.width, self.height);
        let len = PixelFormat::I420.frame_len(w, h)?;
        if out.data.len() != len {
            out.data.resize(len, 0);
            let (y, uv) = out.data.split_at_mut((w * h) as usize);
            y.fill(110);
            uv.fill(128);
        }
        out.width = w;
        out.height = h;
        out.format = PixelFormat::I420;
        out.matrix = YuvMatrix::Bt601;
        out.range = YuvRange::Limited;
        out.seq = self.seq;
        self.seq += 1;
        let received = now_ns();
        // Ideal camera: the frame lands one exposure after its start.
        out.timing = FrameTiming { exposure_mid_ns: received - self.exposure_ns / 2, received_ns: received };
        out.timing_source = TimingSource::Exact;
        out.geometry_id = None;
        out.camera = None;
        let cx = w as f64 * (0.5 + 0.3 * (0.25 * core::f64::consts::TAU * t).sin());
        let cy = h as f64 * 0.3;
        out.truth = Some((cx as f32, cy as f32));
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// TaffCam phone YUV (TAFFYUV1) over ADB-reversed TCP, same wire format as
// src/capture/phone_protocol.py.

pub const YUV_MAGIC: &[u8; 8] = b"TAFFYUV1";
/// `<8sHHQqHHHHqifI` = 8+2+2+8+8+2+2+2+2+8+4+4+4.
pub const YUV_HEADER_SIZE: usize = 56;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YuvHeader {
    pub version: u16,
    pub header_size: u16,
    pub sequence: u64,
    pub timestamp_ns: i64,
    pub width: u16,
    pub height: u16,
    pub pixel_format: u16,
    pub flags: u16,
    pub exposure_ns: i64,
    pub iso: i32,
    pub focus_diopters: f32,
    pub payload_len: u32,
}

pub fn parse_yuv_header(b: &[u8; YUV_HEADER_SIZE]) -> Result<YuvHeader> {
    if &b[0..8] != YUV_MAGIC {
        bail!("invalid phone YUV magic");
    }
    let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let i64_at = |o: usize| i64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let h = YuvHeader {
        version: u16_at(8),
        header_size: u16_at(10),
        sequence: i64_at(12) as u64,
        timestamp_ns: i64_at(20),
        width: u16_at(28),
        height: u16_at(30),
        pixel_format: u16_at(32),
        flags: u16_at(34),
        exposure_ns: i64_at(36),
        iso: u32_at(44) as i32,
        focus_diopters: f32::from_bits(u32_at(48)),
        payload_len: u32_at(52),
    };
    if h.version != 1 {
        bail!("unsupported phone YUV version {}", h.version);
    }
    if (h.header_size as usize) < YUV_HEADER_SIZE {
        bail!("invalid phone YUV header size {}", h.header_size);
    }
    if !(1..=3).contains(&h.pixel_format) {
        bail!("unsupported phone YUV pixel format {}", h.pixel_format);
    }
    // All three wire formats are 4:2:0.
    let need = PixelFormat::I420.frame_len(h.width.into(), h.height.into())?;
    if h.payload_len as usize != need {
        bail!("phone YUV payload {} != {need} for {}x{}", h.payload_len, h.width, h.height);
    }
    Ok(h)
}

const PHONE_YUV_POLL: Duration = Duration::from_millis(25);

fn accept_or_stop(listener: &TcpListener, stop: &AtomicBool, wait_msg: &str) -> Result<TcpStream> {
    loop {
        if stop.load(Ordering::SeqCst) {
            bail!("phone-yuv: stopped while {wait_msg}");
        }
        match listener.accept() {
            Ok((stream, _addr)) => {
                stream.set_nodelay(true).ok();
                stream.set_read_timeout(Some(PHONE_YUV_POLL)).ok();
                return Ok(stream);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(PHONE_YUV_POLL);
            }
            Err(e) => return Err(e).with_context(|| wait_msg.to_string()),
        }
    }
}

fn read_exact_or_stop(stream: &mut TcpStream, mut buf: &mut [u8], stop: &AtomicBool) -> std::io::Result<()> {
    while !buf.is_empty() {
        if stop.load(Ordering::SeqCst) {
            return Err(std::io::Error::new(std::io::ErrorKind::Interrupted, "capture stopped"));
        }
        match stream.read(buf) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "peer closed frame stream",
                ));
            }
            Ok(n) => buf = &mut buf[n..],
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn is_disconnect_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::UnexpectedEof
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::NotConnected
    )
}

enum ReadFrameError {
    Stopped,
    Disconnected(std::io::Error),
    Protocol(anyhow::Error),
}

pub struct PhoneYuv {
    stream: Option<TcpStream>,
    // TaffCam reopens its frame socket when it applies set_mode, so keep
    // listening and accept the new connection instead of failing.
    frames: TcpListener,
    _control: Option<TcpStream>,
    stop: Arc<AtomicBool>,
    clock: OffsetEstimator,
    header: [u8; YUV_HEADER_SIZE],
    skip: Vec<u8>,
}

pub struct PhoneYuvOptions {
    pub bind_host: String,
    pub frame_port: u16,
    pub control_port: u16,
    pub adb_reverse: bool,
    pub adb_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub exposure_ns: Option<i64>,
    pub iso: Option<i64>,
}

impl PhoneYuv {
    /// Listens on the frame and control ports and waits for TaffCam to connect.
    /// Start the TaffCam app (or run the Python host once) so it dials in.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn open(o: &PhoneYuvOptions) -> Result<Self> {
        Self::open_with_stop(o, Arc::new(AtomicBool::new(false)))
    }

    /// Same as [`Self::open`], cancelling accept and reads promptly when `stop` becomes true.
    pub fn open_with_stop(o: &PhoneYuvOptions, stop: Arc<AtomicBool>) -> Result<Self> {
        if o.adb_reverse {
            for p in [o.frame_port, o.control_port] {
                crate::adb::reverse(&o.adb_path, p);
            }
        }
        let frames = TcpListener::bind((o.bind_host.as_str(), o.frame_port))
            .with_context(|| format!("binding frame port {}", o.frame_port))?;
        let control = TcpListener::bind((o.bind_host.as_str(), o.control_port))
            .with_context(|| format!("binding control port {}", o.control_port))?;
        eprintln!(
            "phone-yuv: waiting for TaffCam on frame port {} (control port {})",
            o.frame_port, o.control_port
        );
        frames.set_nonblocking(true)?;
        control.set_nonblocking(true)?;
        let stream = accept_or_stop(&frames, &stop, "waiting for TaffCam frame stream")?;
        eprintln!("phone-yuv: frame stream connected");
        // Give the control channel a moment, then send set_mode like the Python host.
        let mut ctl = None;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if stop.load(Ordering::SeqCst) {
                bail!("phone-yuv: stopped while waiting for control channel");
            }
            match control.accept() {
                Ok((mut s, _)) => {
                    s.set_nonblocking(false).ok();
                    s.set_write_timeout(Some(Duration::from_secs(1))).ok();
                    let mut cmds = format!(
                        "{{\"cmd\":\"set_mode\",\"width\":{},\"height\":{},\"fps\":{},\"stream_format\":\"yuv\"}}\n",
                        o.width, o.height, o.fps
                    );
                    if o.exposure_ns.is_some() || o.iso.is_some() {
                        cmds.push_str("{\"cmd\":\"set_exposure\",\"auto\":false");
                        if let Some(e) = o.exposure_ns {
                            cmds.push_str(&format!(",\"exposure_ns\":{e}"));
                        }
                        if let Some(i) = o.iso {
                            cmds.push_str(&format!(",\"iso\":{i}"));
                        }
                        cmds.push_str("}\n");
                    }
                    s.write_all(cmds.as_bytes()).ok();
                    ctl = Some(s);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(_) => break,
            }
        }
        Ok(Self {
            stream: Some(stream),
            frames,
            _control: ctl,
            stop,
            clock: OffsetEstimator::new(),
            header: [0; YUV_HEADER_SIZE],
            skip: Vec::new(),
        })
    }
}

impl PhoneYuv {
    pub fn set_min_delay_ns(&mut self, ns: i64) {
        self.clock.set_min_delay_ns(ns);
    }
}

impl Source for PhoneYuv {
    fn name(&self) -> &'static str {
        "phone-yuv"
    }

    fn next_frame(&mut self, out: &mut Frame) -> Result<()> {
        loop {
            if self.stop.load(Ordering::SeqCst) {
                bail!("phone-yuv: stopped");
            }
            match self.read_frame(out) {
                Ok(()) => return Ok(()),
                Err(ReadFrameError::Stopped) => bail!("phone-yuv: stopped"),
                Err(ReadFrameError::Protocol(e)) => return Err(e),
                Err(ReadFrameError::Disconnected(e)) => {
                    // Drop the old socket before waiting for TaffCam to reopen it.
                    self.stream = None;
                    // Do not resend set_mode here: that would make TaffCam reopen again.
                    eprintln!("phone-yuv: stream lost ({}); waiting for TaffCam to reconnect", e.kind());
                    let s = accept_or_stop(&self.frames, &self.stop, "waiting for TaffCam reconnect")?;
                    eprintln!("phone-yuv: frame stream reconnected");
                    self.stream = Some(s);
                }
            }
        }
    }
}

impl PhoneYuv {
    fn map_io_error(&self, err: std::io::Error) -> ReadFrameError {
        if self.stop.load(Ordering::SeqCst) || err.kind() == std::io::ErrorKind::Interrupted {
            ReadFrameError::Stopped
        } else if is_disconnect_error(&err) {
            ReadFrameError::Disconnected(err)
        } else {
            ReadFrameError::Protocol(anyhow::Error::new(err))
        }
    }

    fn read_frame(&mut self, out: &mut Frame) -> Result<(), ReadFrameError> {
        let stream = self.stream.as_mut().ok_or_else(|| {
            ReadFrameError::Disconnected(std::io::Error::from(std::io::ErrorKind::NotConnected))
        })?;
        let header_res = read_exact_or_stop(stream, &mut self.header, &self.stop);
        if let Err(e) = header_res {
            return Err(self.map_io_error(e));
        }
        let h = parse_yuv_header(&self.header).map_err(ReadFrameError::Protocol)?;
        let extra = h.header_size as usize - YUV_HEADER_SIZE;
        let stream = self.stream.as_mut().ok_or_else(|| {
            ReadFrameError::Disconnected(std::io::Error::from(std::io::ErrorKind::NotConnected))
        })?;
        if extra > 0 {
            self.skip.resize(extra, 0);
            if let Err(e) = read_exact_or_stop(stream, &mut self.skip, &self.stop) {
                return Err(self.map_io_error(e));
            }
        }
        out.data.resize(h.payload_len as usize, 0);
        if let Err(e) = read_exact_or_stop(stream, &mut out.data, &self.stop) {
            return Err(self.map_io_error(e));
        }
        let received = now_ns();
        // Android timestamps are exposure start on the sensor clock. The
        // estimator maps them onto the host clock (min-delay filter).
        let start_host = self.clock.map_to_host(h.timestamp_ns, received);
        out.width = h.width as u32;
        out.height = h.height as u32;
        out.format = match h.pixel_format {
            1 => PixelFormat::I420,
            2 => PixelFormat::Nv12,
            _ => PixelFormat::Nv21,
        };
        out.matrix = YuvMatrix::Bt601;
        out.range = YuvRange::Limited;
        out.seq = h.sequence;
        out.timing =
            FrameTiming { exposure_mid_ns: start_host + h.exposure_ns.max(0) / 2, received_ns: received };
        out.timing_source = TimingSource::Sensor;
        out.geometry_id = None;
        out.camera = None;
        out.truth = None;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Webcam (DroidCam virtual camera on Windows) through nokhwa.

#[cfg(feature = "webcam")]
const WEBCAM_FORMATS: [FrameFormat; 3] = [FrameFormat::YUYV, FrameFormat::NV12, FrameFormat::MJPEG];

#[cfg(feature = "webcam")]
fn better_webcam_modes(
    mut modes: Vec<CameraFormat>,
    current: CameraFormat,
    resolution: Resolution,
    fps: u32,
) -> Vec<CameraFormat> {
    // Some Media Foundation drivers omit modes from the capability list.
    // Probe the requested rate explicitly before considering advertised fallbacks.
    modes.extend(WEBCAM_FORMATS.map(|fmt| CameraFormat::new(resolution, fmt, fps)));
    let rank = |mode: &CameraFormat| (mode.frame_rate().abs_diff(fps), mode.frame_rate() < fps);
    modes.retain(|mode| {
        mode.resolution() == resolution
            && mode.frame_rate() > 0
            && WEBCAM_FORMATS.contains(&mode.format())
            && (current.resolution() != resolution || rank(mode) < rank(&current))
    });
    modes.sort_unstable_by_key(|mode| {
        (rank(mode), WEBCAM_FORMATS.iter().position(|&fmt| fmt == mode.format()))
    });
    modes.dedup();
    modes
}

#[cfg(feature = "webcam")]
struct WebcamClock {
    offset: OffsetEstimator,
    latency_ns: i64,
    last_sample_ns: Option<i64>,
}

#[cfg(feature = "webcam")]
impl WebcamClock {
    fn new(latency_ns: i64) -> Self {
        let latency_ns = latency_ns.max(0);
        Self { offset: OffsetEstimator::with(5_000_000_000, latency_ns), latency_ns, last_sample_ns: None }
    }

    /// Media timestamps reveal extra buffering but not the sensor exposure.
    /// Their epoch may differ from the host's monotonic clock.
    fn timing(&mut self, sample: Option<Duration>, received_ns: i64) -> FrameTiming {
        let sample_ns = sample.and_then(|d| i64::try_from(d.as_nanos()).ok()).filter(|&ns| ns > 0);
        let exposure_mid_ns = match sample_ns {
            Some(ns) => {
                if self.last_sample_ns.is_some_and(|last| ns < last) {
                    // The media clock restarted. Forget the old epoch.
                    *self = Self::new(self.latency_ns);
                }
                self.last_sample_ns = Some(ns);
                self.offset.map_to_host(ns, received_ns)
            }
            None => received_ns - self.latency_ns,
        };
        FrameTiming { exposure_mid_ns, received_ns }
    }
}

#[cfg(feature = "webcam")]
pub struct Webcam {
    cam: nokhwa::Camera,
    clock: WebcamClock,
    seq: u64,
}

#[cfg(feature = "webcam")]
impl Webcam {
    pub fn open(index: u32, width: u32, height: u32, fps: u32, capture_latency_ns: i64) -> Result<Self> {
        use nokhwa::pixel_format::RgbFormat;
        use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
        // `Closest` only matches the exact pixel format, so try the formats virtual
        // cameras commonly offer before accepting whatever the camera gives.
        let mut last_err = None;
        let mut cam = None;
        let resolution = Resolution::new(width, height);
        let mut reqs: Vec<RequestedFormatType> = WEBCAM_FORMATS
            .into_iter()
            .map(|ff| RequestedFormatType::Closest(CameraFormat::new(resolution, ff, fps)))
            .collect();
        reqs.push(RequestedFormatType::AbsoluteHighestFrameRate);
        for r in reqs {
            match nokhwa::Camera::new(CameraIndex::Index(index), RequestedFormat::new::<RgbFormat>(r)) {
                Ok(c) => {
                    cam = Some(c);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let mut cam = cam.ok_or_else(|| {
            anyhow::anyhow!("opening camera {index}: {}", last_err.map(|e| e.to_string()).unwrap_or_default())
        })?;
        let current = cam.camera_format();
        if current.resolution() != resolution || current.frame_rate() != fps {
            let modes = cam.compatible_camera_formats().unwrap_or_default();
            for mode in better_webcam_modes(modes, current, resolution, fps) {
                let request = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Exact(mode));
                if cam.set_camera_requset(request).is_ok() {
                    break;
                }
            }
        }
        cam.open_stream().map_err(|e| anyhow::anyhow!("starting camera {index}: {e}"))?;
        let f = cam.camera_format();
        eprintln!(
            "webcam {index}: requested {width}x{height} @ {fps} fps, driver reports {}x{} {:?} @ {} fps",
            f.width(),
            f.height(),
            f.format(),
            f.frame_rate()
        );
        Ok(Self { cam, clock: WebcamClock::new(capture_latency_ns), seq: 0 })
    }
}

#[cfg(feature = "webcam")]
impl Source for Webcam {
    fn name(&self) -> &'static str {
        "webcam"
    }

    fn next_frame(&mut self, out: &mut Frame) -> Result<()> {
        use nokhwa::pixel_format::RgbFormat;
        let buf = self.cam.frame().map_err(|e| anyhow::anyhow!("camera frame: {e}"))?;
        let received = now_ns();
        let res = buf.resolution();
        let (w, h) = (res.width(), res.height());
        out.data.resize((w * h * 3) as usize, 0);
        buf.decode_image_to_buffer::<RgbFormat>(&mut out.data)
            .map_err(|e| anyhow::anyhow!("decoding camera frame: {e}"))?;
        out.width = w;
        out.height = h;
        out.format = PixelFormat::Rgb8;
        out.matrix = YuvMatrix::Bt601;
        out.range = YuvRange::Limited;
        out.seq = self.seq;
        self.seq += 1;
        out.timing = self.clock.timing(buf.capture_timestamp(), received);
        out.timing_source = TimingSource::Assumed;
        out.geometry_id = None;
        out.camera = None;
        out.truth = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU16;

    use super::*;

    #[cfg(feature = "webcam")]
    #[test]
    fn webcam_tries_exact_rate_across_formats_before_fallback() {
        let res = Resolution::new(640, 480);
        let mode = |format, fps| CameraFormat::new(res, format, fps);
        let initial = mode(FrameFormat::YUYV, 30);
        let available = vec![
            initial,
            mode(FrameFormat::MJPEG, 24),
            CameraFormat::new(Resolution::new(1280, 720), FrameFormat::NV12, 60),
            mode(FrameFormat::NV12, 50),
            mode(FrameFormat::NV12, 60),
        ];
        let choices = better_webcam_modes(available, initial, res, 60);
        assert_eq!(
            choices,
            [
                mode(FrameFormat::YUYV, 60),
                mode(FrameFormat::NV12, 60),
                mode(FrameFormat::MJPEG, 60),
                mode(FrameFormat::NV12, 50),
            ]
        );
        assert!(better_webcam_modes(vec![initial], choices[1], res, 60).is_empty());
    }

    #[cfg(feature = "webcam")]
    #[test]
    fn webcam_media_clock_keeps_extra_buffering_in_frame_age() {
        const MS: i64 = 1_000_000;
        let mut clock = WebcamClock::new(60 * MS);
        let ts = |ms: u64| Some(Duration::from_millis(1_800_000_000_000 + ms));
        let first = clock.timing(ts(0), 100 * MS);
        assert_eq!(first.exposure_mid_ns, 40 * MS);
        let delayed = clock.timing(ts(16), 150 * MS);
        assert_eq!(delayed.received_ns, 150 * MS);
        assert_eq!(delayed.exposure_mid_ns, 56 * MS);
        let caught_up = clock.timing(ts(64), 164 * MS);
        assert_eq!(caught_up.exposure_mid_ns, 104 * MS);
    }

    #[cfg(feature = "webcam")]
    #[test]
    fn webcam_missing_timestamps_and_clock_restart_use_latency_floor() {
        let mut clock = WebcamClock::new(60);
        clock.timing(Some(Duration::from_secs(10)), 100);
        for timestamp in [None, Some(Duration::ZERO), Some(Duration::MAX), Some(Duration::from_secs(1))] {
            assert_eq!(clock.timing(timestamp, 200).exposure_mid_ns, 140);
        }
    }

    fn header(w: u16, h: u16, fmt: u16) -> [u8; YUV_HEADER_SIZE] {
        let mut b = [0u8; YUV_HEADER_SIZE];
        b[0..8].copy_from_slice(YUV_MAGIC);
        b[8..10].copy_from_slice(&1u16.to_le_bytes());
        b[10..12].copy_from_slice(&(YUV_HEADER_SIZE as u16).to_le_bytes());
        b[12..20].copy_from_slice(&42u64.to_le_bytes());
        b[20..28].copy_from_slice(&123_456_789i64.to_le_bytes());
        b[28..30].copy_from_slice(&w.to_le_bytes());
        b[30..32].copy_from_slice(&h.to_le_bytes());
        b[32..34].copy_from_slice(&fmt.to_le_bytes());
        b[36..44].copy_from_slice(&16_000_000i64.to_le_bytes());
        b[44..48].copy_from_slice(&1600i32.to_le_bytes());
        b[48..52].copy_from_slice(&0.5f32.to_le_bytes());
        let len = w as u32 * h as u32 * 3 / 2;
        b[52..56].copy_from_slice(&len.to_le_bytes());
        b
    }

    #[test]
    fn parses_a_taffyuv1_header() {
        let h = parse_yuv_header(&header(480, 360, 1)).unwrap();
        assert_eq!((h.width, h.height, h.pixel_format), (480, 360, 1));
        assert_eq!(h.sequence, 42);
        assert_eq!(h.timestamp_ns, 123_456_789);
        assert_eq!(h.exposure_ns, 16_000_000);
        assert_eq!(h.iso, 1600);
        assert_eq!(h.focus_diopters, 0.5);
    }

    #[test]
    fn sizes_that_420_cannot_carry_are_refused_where_they_enter() {
        for (w, h) in [(641, 480), (640, 481), (641, 481), (0, 480)] {
            let named = |err: anyhow::Error| {
                let err = err.to_string();
                assert!(err.contains(&format!("{w}x{h}")) && err.contains("even width and height"), "{err}");
            };
            for pixel_format in 1..=3 {
                named(parse_yuv_header(&header(w, h, pixel_format)).unwrap_err());
            }
            let mut synth = Synthetic::new(w.into(), h.into(), 60.0, 0);
            named(synth.next_frame(&mut Frame::empty()).unwrap_err());
        }
    }

    #[test]
    fn rejects_bad_headers() {
        let mut b = header(480, 360, 1);
        b[0] = b'X';
        assert!(parse_yuv_header(&b).is_err());
        assert!(parse_yuv_header(&header(480, 360, 9)).is_err());
        let mut b = header(480, 360, 2);
        b[52..56].copy_from_slice(&5u32.to_le_bytes());
        assert!(parse_yuv_header(&b).is_err());
    }

    #[test]
    fn phone_yuv_reads_frames_and_sends_set_mode() {
        let (fp, cp) = (38_183u16, 38_184u16);
        let opts = PhoneYuvOptions {
            bind_host: "127.0.0.1".into(),
            frame_port: fp,
            control_port: cp,
            adb_reverse: false,
            adb_path: "adb".into(),
            width: 32,
            height: 24,
            fps: 30,
            exposure_ns: Some(16_000_000),
            iso: None,
        };
        let phone = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            let mut ctl = TcpStream::connect(("127.0.0.1", cp)).unwrap();
            let mut frames = TcpStream::connect(("127.0.0.1", fp)).unwrap();
            for _ in 0..2 {
                frames.write_all(&header(32, 24, 1)).unwrap();
                frames.write_all(&vec![7u8; 32 * 24 * 3 / 2]).unwrap();
            }
            let mut got = String::new();
            ctl.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut buf = [0u8; 512];
            let n = ctl.read(&mut buf).unwrap_or(0);
            got.push_str(&String::from_utf8_lossy(&buf[..n]));
            got
        });
        let mut src = PhoneYuv::open(&opts).unwrap();
        let mut f = Frame::empty();
        for _ in 0..2 {
            src.next_frame(&mut f).unwrap();
            assert_eq!((f.width, f.height, f.format), (32, 24, PixelFormat::I420));
            assert_eq!(f.seq, 42);
            assert!(f.timing.exposure_mid_ns < f.timing.received_ns);
        }
        let ctl = phone.join().unwrap();
        assert!(ctl.contains("\"cmd\":\"set_mode\"") && ctl.contains("\"fps\":30"), "{ctl}");
        assert!(ctl.contains("\"exposure_ns\":16000000"), "{ctl}");
    }

    #[test]
    fn slot_keeps_only_the_newest_frame() {
        let slot = LatestSlot::default();
        for i in 0..3 {
            let mut f = slot.spare();
            f.seq = i;
            slot.publish(f);
        }
        let f = slot.take(Duration::from_millis(1)).unwrap().unwrap();
        assert_eq!(f.seq, 2);
        assert_eq!(slot.dropped.load(Ordering::Relaxed), 2);
        assert!(slot.take(Duration::from_millis(1)).unwrap().is_none());
    }

    #[test]
    fn capture_thread_stop_joins_and_drops_source() {
        struct DropGuard {
            dropped: Arc<AtomicBool>,
        }
        impl Drop for DropGuard {
            fn drop(&mut self) {
                std::thread::sleep(Duration::from_millis(80));
                self.dropped.store(true, Ordering::SeqCst);
            }
        }
        impl Source for DropGuard {
            fn name(&self) -> &'static str {
                "drop-guard"
            }
            fn next_frame(&mut self, out: &mut Frame) -> Result<()> {
                std::thread::sleep(Duration::from_millis(10));
                out.seq += 1;
                Ok(())
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let flag = dropped.clone();
        let mut cap = CaptureThread::spawn(move || Ok(Box::new(DropGuard { dropped: flag })));
        let _ = cap.slot.take(Duration::from_secs(1)).unwrap();
        cap.stop();
        assert!(dropped.load(Ordering::SeqCst), "CaptureThread::stop() returned before Source::drop ran");
    }

    /// A port that no other connection of this test run gets before it is used: the system assigns
    /// higher ones.
    fn free_port() -> u16 {
        static NEXT: AtomicU16 = AtomicU16::new(21_000);
        loop {
            let port = NEXT.fetch_add(1, Ordering::SeqCst);
            if TcpListener::bind(("127.0.0.1", port)).is_ok() {
                return port;
            }
        }
    }

    fn test_phone_yuv_opts(frame_port: u16, control_port: u16) -> PhoneYuvOptions {
        PhoneYuvOptions {
            bind_host: "127.0.0.1".into(),
            frame_port,
            control_port,
            adb_reverse: false,
            adb_path: "adb".into(),
            width: 32,
            height: 24,
            fps: 30,
            exposure_ns: None,
            iso: None,
        }
    }

    #[test]
    fn free_ports_differ_and_the_system_does_not_assign_them() {
        let ports: Vec<u16> = (0..20).map(|_| free_port()).collect();
        assert!(ports.windows(2).all(|pair| pair[0] < pair[1]), "{ports:?}");
        // Linux assigns ports from 32768, Windows from 49152.
        assert!(ports.iter().all(|&port| port < 32_768), "{ports:?}");
    }

    #[test]
    fn phone_yuv_surfaces_bad_header_instead_of_reconnecting() {
        let (fp, cp) = (free_port(), free_port());
        let opts = test_phone_yuv_opts(fp, cp);
        let peer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let _ctl = TcpStream::connect(("127.0.0.1", cp)).unwrap();
            let mut frames = TcpStream::connect(("127.0.0.1", fp)).unwrap();
            let mut bad = header(32, 24, 1);
            bad[0] = b'X';
            frames.write_all(&bad).unwrap();
            std::thread::sleep(Duration::from_millis(200));
        });
        let mut src = PhoneYuv::open(&opts).unwrap();
        let mut f = Frame::empty();
        let started = Instant::now();
        let err = src.next_frame(&mut f).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(1), "bad header blocked in reconnect");
        assert!(err.to_string().contains("invalid phone YUV magic"), "{err:#}");
        peer.join().unwrap();
    }

    #[test]
    fn phone_yuv_reconnects_after_eof_and_stops_promptly() {
        // 1. Cancel during initial accept.
        let (fp, cp) = (free_port(), free_port());
        let opts = test_phone_yuv_opts(fp, cp);
        let mut cap =
            CaptureThread::spawn_with_stop(move |stop| Ok(Box::new(PhoneYuv::open_with_stop(&opts, stop)?)));
        std::thread::sleep(Duration::from_millis(60));
        let started = Instant::now();
        cap.stop();
        assert!(started.elapsed() < Duration::from_secs(1), "open did not stop promptly");

        // 2. Reconnect cleanly after EOF, then cancel while waiting on an idle peer.
        let (fp, cp) = (free_port(), free_port());
        let opts = test_phone_yuv_opts(fp, cp);
        let peer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let _ctl = TcpStream::connect(("127.0.0.1", cp)).unwrap();
            {
                let mut s1 = TcpStream::connect(("127.0.0.1", fp)).unwrap();
                s1.write_all(&header(16, 16, 1)).unwrap();
                s1.write_all(&vec![1u8; 16 * 16 * 3 / 2]).unwrap();
                // Drop s1 immediately to trigger EOF disconnect.
            }
            std::thread::sleep(Duration::from_millis(60));
            let mut s2 = TcpStream::connect(("127.0.0.1", fp)).unwrap();
            let mut h2 = header(16, 16, 1);
            h2[12..20].copy_from_slice(&99u64.to_le_bytes());
            s2.write_all(&h2).unwrap();
            s2.write_all(&vec![2u8; 16 * 16 * 3 / 2]).unwrap();
            // Keep s2 open and idle until cancelled.
            std::thread::sleep(Duration::from_millis(500));
        });
        let stop = Arc::new(AtomicBool::new(false));
        let mut src = PhoneYuv::open_with_stop(&opts, stop.clone()).unwrap();
        let mut f = Frame::empty();
        src.next_frame(&mut f).unwrap();
        assert_eq!(f.seq, 42);
        src.next_frame(&mut f).unwrap();
        assert_eq!(f.seq, 99);
        let stopper = stop.clone();
        let cancel = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            stopper.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        assert!(src.next_frame(&mut f).is_err());
        assert!(started.elapsed() < Duration::from_secs(1), "idle read did not stop promptly");
        cancel.join().unwrap();
        peer.join().unwrap();
    }

    #[test]
    fn mapped_timing_source_is_distinct_and_non_rtc_sources_clear_geometry_id() {
        assert_ne!(TimingSource::Mapped, TimingSource::Sensor);
        assert_ne!(TimingSource::Mapped, TimingSource::Unmapped);

        let mut f = Frame::empty();
        assert_eq!(f.geometry_id, None);

        f.geometry_id = Some(42);
        f.camera = Some(CameraModel::from_hfov(16, 16, 50.0));
        let mut synth = Synthetic::new(16, 16, 60.0, 8_000_000);
        synth.next_frame(&mut f).unwrap();
        assert_eq!(f.geometry_id, None);
        assert_eq!(f.camera, None);

        let (fp, cp) = (free_port(), free_port());
        let opts = test_phone_yuv_opts(fp, cp);
        let peer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let _ctl = TcpStream::connect(("127.0.0.1", cp)).unwrap();
            let mut s = TcpStream::connect(("127.0.0.1", fp)).unwrap();
            s.write_all(&header(16, 16, 1)).unwrap();
            s.write_all(&vec![3u8; 16 * 16 * 3 / 2]).unwrap();
        });
        let mut src = PhoneYuv::open(&opts).unwrap();
        f.geometry_id = Some(99);
        f.camera = Some(CameraModel::from_hfov(16, 16, 50.0));
        src.next_frame(&mut f).unwrap();
        assert_eq!(f.geometry_id, None);
        assert_eq!(f.camera, None);
        assert_eq!(f.timing_source, TimingSource::Sensor);
        peer.join().unwrap();
    }
}
