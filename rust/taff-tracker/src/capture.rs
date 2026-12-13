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
use taff_core::types::FrameTiming;

use crate::clock::{now_ns, OffsetEstimator};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb8,
    I420,
    Nv12,
    Nv21,
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub data: Vec<u8>,
    pub seq: u64,
    pub timing: FrameTiming,
    /// Where the exposure-time estimate came from, for the report.
    pub timing_source: TimingSource,
    /// Synthetic source only: true nose position (px), read by the mock detector.
    pub truth: Option<(f32, f32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimingSource {
    /// Sensor timestamp mapped to the host clock (phone YUV).
    Sensor,
    /// Host receive time minus a configured capture latency (webcam).
    #[cfg_attr(not(feature = "webcam"), allow(dead_code))]
    Assumed,
    /// Exact (synthetic).
    Exact,
}

impl Frame {
    pub fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            format: PixelFormat::Rgb8,
            data: Vec::new(),
            seq: 0,
            timing: FrameTiming::default(),
            timing_source: TimingSource::Exact,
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
    pub fn spawn<F>(make: F) -> Self
    where
        F: FnOnce() -> Result<Box<dyn Source>> + Send + 'static,
    {
        let slot = Arc::new(LatestSlot::default());
        let stop = Arc::new(AtomicBool::new(false));
        let (s, st) = (slot.clone(), stop.clone());
        let handle = std::thread::Builder::new()
            .name("capture".into())
            .spawn(move || {
                let mut src = match make() {
                    Ok(s) => s,
                    Err(e) => return s.close(Some(format!("{e:#}"))),
                };
                while !st.load(Ordering::Relaxed) {
                    let mut f = s.spare();
                    match src.next_frame(&mut f) {
                        Ok(()) => s.publish(f),
                        Err(e) => return s.close(Some(format!("{}: {e:#}", src.name()))),
                    }
                }
                s.close(None);
            })
            .expect("spawn capture thread");
        Self { slot, stop, handle: Some(handle) }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // The thread may be blocked in a read; it is detached on exit.
        self.handle.take();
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
        let len = (w * h * 3 / 2) as usize;
        if out.data.len() != len {
            out.data.resize(len, 0);
            let (y, uv) = out.data.split_at_mut((w * h) as usize);
            y.fill(110);
            uv.fill(128);
        }
        out.width = w;
        out.height = h;
        out.format = PixelFormat::I420;
        out.seq = self.seq;
        self.seq += 1;
        let received = now_ns();
        // Ideal camera: the frame lands one exposure after its start.
        out.timing = FrameTiming { exposure_mid_ns: received - self.exposure_ns / 2, received_ns: received };
        out.timing_source = TimingSource::Exact;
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
    let need = h.width as usize * h.height as usize * 3 / 2;
    if h.payload_len as usize != need {
        bail!("phone YUV payload {} != {need} for {}x{}", h.payload_len, h.width, h.height);
    }
    Ok(h)
}

pub struct PhoneYuv {
    stream: TcpStream,
    _control: Option<TcpStream>,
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
    pub fn open(o: &PhoneYuvOptions) -> Result<Self> {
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
            "phone-yuv: waiting for TaffCam on {}:{} (control {})",
            o.bind_host, o.frame_port, o.control_port
        );
        control.set_nonblocking(true)?;
        let (stream, addr) = frames.accept()?;
        eprintln!("phone-yuv: frame stream from {addr}");
        stream.set_nodelay(true).ok();
        // Give the control channel a moment, then send set_mode like the Python host.
        let mut ctl = None;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            match control.accept() {
                Ok((mut s, _)) => {
                    s.set_nonblocking(false).ok();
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
                Err(_) => std::thread::sleep(Duration::from_millis(20)),
            }
        }
        Ok(Self {
            stream,
            _control: ctl,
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
        self.stream.read_exact(&mut self.header).context("reading frame header")?;
        let h = parse_yuv_header(&self.header)?;
        let extra = h.header_size as usize - YUV_HEADER_SIZE;
        if extra > 0 {
            self.skip.resize(extra, 0);
            self.stream.read_exact(&mut self.skip)?;
        }
        out.data.resize(h.payload_len as usize, 0);
        self.stream.read_exact(&mut out.data).context("reading frame payload")?;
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
        out.seq = h.sequence;
        out.timing =
            FrameTiming { exposure_mid_ns: start_host + h.exposure_ns.max(0) / 2, received_ns: received };
        out.timing_source = TimingSource::Sensor;
        out.truth = None;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Webcam (DroidCam virtual camera on Windows) through nokhwa.

#[cfg(feature = "webcam")]
pub struct Webcam {
    cam: nokhwa::Camera,
    capture_latency_ns: i64,
    seq: u64,
}

#[cfg(feature = "webcam")]
impl Webcam {
    pub fn open(index: u32, width: u32, height: u32, fps: u32, capture_latency_ns: i64) -> Result<Self> {
        use nokhwa::pixel_format::RgbFormat;
        use nokhwa::utils::{
            CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType, Resolution,
        };
        let want = CameraFormat::new(Resolution::new(width, height), FrameFormat::NV12, fps);
        let req = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Closest(want));
        let mut cam = nokhwa::Camera::new(CameraIndex::Index(index), req)
            .map_err(|e| anyhow::anyhow!("opening camera {index}: {e}"))?;
        cam.open_stream().map_err(|e| anyhow::anyhow!("starting camera {index}: {e}"))?;
        let f = cam.camera_format();
        eprintln!("webcam {index}: {}x{} {:?} @ {} fps", f.width(), f.height(), f.format(), f.frame_rate());
        Ok(Self { cam, capture_latency_ns, seq: 0 })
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
        out.seq = self.seq;
        self.seq += 1;
        // A virtual camera gives no exposure time; use the configured estimate.
        out.timing =
            FrameTiming { exposure_mid_ns: received - self.capture_latency_ns, received_ns: received };
        out.timing_source = TimingSource::Assumed;
        out.truth = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
