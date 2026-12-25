//! Opt-in local flight recorder (`--diag-dir <dir>`): writes per-frame control
//! telemetry (`trace.csv`) and either sampled 640x640 RGB + metadata snapshots
//! or (`--diag-all-frames`) a 100% continuous every-frame active-region RGB24
//! raw stream (`frames_rgb24.raw`) + `frames_meta.jsonl` + `video_info.json`
//! on a nonblocking background writer thread so the real-time loop never stalls.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result};
use taff_core::pipeline::{Phase, StepOutput};
use taff_core::types::Detection;
use taff_core::yolo::Letterbox;

const MAX_SNAPS: usize = 48;

#[derive(Clone, Copy, Debug)]
pub struct DiagExtras {
    pub raw_pan_deg: f64,
    pub raw_tilt_deg: f64,
    pub raw_pan_vel_dps: f64,
    pub raw_tilt_vel_dps: f64,
    pub laser_spot: Option<(f64, f64, f64)>,
    pub laser_trim_deg: (f64, f64),
    pub cal_roll_deg: f64,
    pub cal_scale_pan: f64,
    pub cal_scale_tilt: f64,
    pub cal_updates: u32,
    pub imu_samples: u64,
    pub gyro_pan_dps: f64,
    pub gyro_tilt_dps: f64,
    pub imu_lag_ms: f64,
    pub eso_bias_pan_deg: f64,
}

impl Default for DiagExtras {
    fn default() -> Self {
        Self {
            raw_pan_deg: 0.0,
            raw_tilt_deg: 0.0,
            raw_pan_vel_dps: 0.0,
            raw_tilt_vel_dps: 0.0,
            laser_spot: None,
            laser_trim_deg: (0.0, 0.0),
            cal_roll_deg: 0.0,
            cal_scale_pan: 1.0,
            cal_scale_tilt: 1.0,
            cal_updates: 0,
            imu_samples: 0,
            gyro_pan_dps: 0.0,
            gyro_tilt_dps: 0.0,
            imu_lag_ms: 0.0,
            eso_bias_pan_deg: 0.0,
        }
    }
}

struct SnapJob {
    frame_idx: usize,
    t_exp_ms: f64,
    t_det_ms: f64,
    imgsz: u32,
    src_w: u32,
    src_h: u32,
    lb: Letterbox,
    chw: Vec<f32>,
    dets: Vec<Detection>,
    subject_box: Option<[f32; 4]>,
    out: StepOutput,
    cam_err: Option<(f64, f64)>,
    gimbal_est: (f64, f64),
    boresight_deg: (f64, f64),
    boresight_px: (f64, f64),
    age_ms: f64,
    infer_ms: f64,
    mode: &'static str,
    reason: &'static str,
    extras: DiagExtras,
}

#[derive(Clone, Copy, Debug)]
struct VideoCrop {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

struct VideoWriter {
    dir: PathBuf,
    crop: Option<VideoCrop>,
    raw: Option<BufWriter<File>>,
    meta: Option<BufWriter<File>>,
    rgb_buf: Vec<u8>,
    written: usize,
}

impl VideoWriter {
    fn new(dir: PathBuf) -> Self {
        Self { dir, crop: None, raw: None, meta: None, rgb_buf: Vec::new(), written: 0 }
    }

    fn write_frame(&mut self, job: &SnapJob) -> Result<()> {
        let s = job.imgsz as usize;
        if s == 0 || job.chw.len() < 3 * s * s {
            return Ok(());
        }
        let crop = match self.crop {
            Some(c) => c,
            None => {
                let x0 = (job.lb.pad_x.floor().max(0.0) as usize).min(s / 2);
                let y0 = (job.lb.pad_y.floor().max(0.0) as usize).min(s / 2);
                let mut w = s.saturating_sub(2 * x0).max(2);
                let mut h = s.saturating_sub(2 * y0).max(2);
                // Keep even dimensions so standard H.264 / YUV420p encoders accept the stream directly.
                w &= !1;
                h &= !1;
                let c = VideoCrop { x0, y0, w, h };
                self.crop = Some(c);
                self.rgb_buf.resize(w * h * 3, 0);

                let raw_file =
                    File::create(self.dir.join("frames_rgb24.raw")).context("creating frames_rgb24.raw")?;
                self.raw = Some(BufWriter::with_capacity(4 * 1024 * 1024, raw_file));

                let meta_file =
                    File::create(self.dir.join("frames_meta.jsonl")).context("creating frames_meta.jsonl")?;
                self.meta = Some(BufWriter::with_capacity(256 * 1024, meta_file));

                let mut info =
                    File::create(self.dir.join("video_info.json")).context("creating video_info.json")?;
                writeln!(
                    info,
                    "{{\"crop_x0\":{},\"crop_y0\":{},\"crop_w\":{},\"crop_h\":{},\"imgsz\":{},\"src_w\":{},\"src_h\":{},\"scale\":{:.8},\"pad_x\":{:.4},\"pad_y\":{:.4}}}",
                    c.x0, c.y0, c.w, c.h, job.imgsz, job.src_w, job.src_h, job.lb.scale, job.lb.pad_x, job.lb.pad_y
                )?;
                c
            }
        };

        let plane = s * s;
        let r_plane = &job.chw[0..plane];
        let g_plane = &job.chw[plane..2 * plane];
        let b_plane = &job.chw[2 * plane..3 * plane];
        let mut dst = 0usize;
        for row in 0..crop.h {
            let y = (crop.y0 + row).min(s - 1);
            let row_off = y * s;
            for col in 0..crop.w {
                let x = (crop.x0 + col).min(s - 1);
                let idx = row_off + x;
                self.rgb_buf[dst] = (r_plane[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                self.rgb_buf[dst + 1] = (g_plane[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                self.rgb_buf[dst + 2] = (b_plane[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
                dst += 3;
            }
        }

        if let Some(raw) = &mut self.raw {
            raw.write_all(&self.rgb_buf)?;
        }
        if let Some(meta) = &mut self.meta {
            write_meta_jsonl(meta, job, self.written)?;
        }
        self.written += 1;
        Ok(())
    }

    fn finish(&mut self) {
        if let Some(raw) = &mut self.raw {
            let _ = raw.flush();
        }
        if let Some(meta) = &mut self.meta {
            let _ = meta.flush();
        }
    }
}

pub struct DiagRecorder {
    csv: BufWriter<File>,
    tx: Option<SyncSender<SnapJob>>,
    worker: Option<JoinHandle<()>>,
    record_all_frames: bool,
    video_dropped: Arc<AtomicUsize>,
    t0_ns: Option<i64>,
    last_exp_ns: Option<i64>,
    last_mode: &'static str,
    snaps: usize,
    last_snap_frame: usize,
    frame_idx: usize,
}

impl DiagRecorder {
    pub fn open_with_options(dir: &Path, record_all_frames: bool) -> Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let csv_path = dir.join("trace.csv");
        let mut csv = BufWriter::new(File::create(&csv_path).context("creating trace.csv")?);
        writeln!(
            csv,
            "frame,t_exp_ms,t_recv_ms,t_det_ms,age_ms,dt_exp_ms,infer_ms,replaced,n_dets,top_score,aim_x,aim_y,cam_err_pan_deg,cam_err_tilt_deg,gimbal_pan_deg,gimbal_tilt_deg,mode,horizon_ms,agility,phase,event,imm,pan_deg,tilt_deg,pan_vel_dps,tilt_vel_dps,pkt_pan_cd,pkt_tilt_cd,pkt_vel_pan_cdps,pkt_vel_tilt_cdps,pkt_state,pkt_latency_ms,raw_pan_deg,raw_tilt_deg,raw_pan_vel_dps,raw_tilt_vel_dps,laser_spot_x,laser_spot_y,laser_conf,laser_trim_pan_deg,laser_trim_tilt_deg,cal_roll_deg,cal_scale_pan,cal_scale_tilt,cal_updates,imu_samples,gyro_pan_dps,gyro_tilt_dps,imu_lag_ms,eso_bias_pan_deg"
        )?;

        let out_dir = dir.to_path_buf();
        let cap = if record_all_frames { 32 } else { 6 };
        let (tx, rx) = mpsc::sync_channel::<SnapJob>(cap);
        let video_dropped = Arc::new(AtomicUsize::new(0));
        let worker = thread::Builder::new()
            .name("diag-writer".into())
            .spawn(move || {
                if record_all_frames {
                    let mut vw = VideoWriter::new(out_dir);
                    while let Ok(job) = rx.recv() {
                        let _ = vw.write_frame(&job);
                    }
                    vw.finish();
                } else {
                    while let Ok(job) = rx.recv() {
                        let _ = write_snap(&out_dir, &job);
                    }
                }
            })
            .context("spawning diag writer")?;

        Ok(Self {
            csv,
            tx: Some(tx),
            worker: Some(worker),
            record_all_frames,
            video_dropped,
            t0_ns: None,
            last_exp_ns: None,
            last_mode: "init",
            snaps: 0,
            last_snap_frame: 0,
            frame_idx: 0,
        })
    }

    pub fn video_dropped(&self) -> usize {
        self.video_dropped.load(Ordering::Relaxed)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        t_exp_ns: i64,
        t_recv_ns: i64,
        t_det_ns: i64,
        infer_ns: i64,
        replaced: u64,
        src_w: u32,
        src_h: u32,
        imgsz: u32,
        lb: Letterbox,
        pre_input: impl FnOnce() -> Vec<f32>, // called only for a snapshot
        dets: &[Detection],
        subject_box: Option<[f32; 4]>,
        cam_err: Option<(f64, f64)>,
        gimbal_est: (f64, f64),
        boresight_deg: (f64, f64),
        boresight_px: (f64, f64),
        out: &StepOutput,
        extras: DiagExtras,
    ) {
        self.frame_idx += 1;
        let t0 = *self.t0_ns.get_or_insert(t_det_ns);
        let t_exp_ms = (t_exp_ns - t0) as f64 * 1e-6;
        let t_recv_ms = (t_recv_ns - t0) as f64 * 1e-6;
        let t_det_ms = (t_det_ns - t0) as f64 * 1e-6;
        let dt_exp_ms = match self.last_exp_ns {
            Some(prev) => (t_exp_ns - prev) as f64 * 1e-6,
            None => 0.0,
        };
        self.last_exp_ns = Some(t_exp_ns);

        let age_ms = (t_det_ns - t_exp_ns) as f64 * 1e-6;
        let infer_ms = infer_ns as f64 * 1e-6;
        let top_score = dets.iter().map(|d| d.score).fold(0.0f32, f32::max);
        let (ax, ay) = out.aim_px.unwrap_or((-1.0, -1.0));
        let (ep, et) = cam_err.unwrap_or((f64::NAN, f64::NAN));
        let (lsx, lsy, lsc) = extras.laser_spot.unwrap_or((f64::NAN, f64::NAN, 0.0));
        let mode = match out.phase {
            Phase::Tracking if out.horizon_s > 0.0 => "projected",
            Phase::Tracking => "measured",
            Phase::Coasting => "hold",
            Phase::Searching => "search",
            Phase::Home => "home",
            Phase::Idle => "idle",
        };
        let imm_str = match out.imm {
            Some(o) => format!("{o:?}"),
            None => "None".into(),
        };

        let _ = writeln!(
            self.csv,
            "{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{:.4},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{},{:.3},{:.4},{:?},{:?},{},{:.4},{:.4},{:.3},{:.3},{},{},{},{},{:#04x},{},{:.4},{:.4},{:.3},{:.3},{:.2},{:.2},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{:.2},{:.2},{:.1},{:.3}",
            self.frame_idx,
            t_exp_ms,
            t_recv_ms,
            t_det_ms,
            age_ms,
            dt_exp_ms,
            infer_ms,
            replaced,
            dets.len(),
            top_score,
            ax,
            ay,
            ep,
            et,
            gimbal_est.0,
            gimbal_est.1,
            mode,
            out.horizon_s * 1e3,
            out.agility,
            out.phase,
            out.event,
            imm_str,
            out.pan_deg,
            out.tilt_deg,
            out.pan_vel_dps,
            out.tilt_vel_dps,
            out.packet.pan,
            out.packet.tilt,
            out.packet.pan_vel,
            out.packet.tilt_vel,
            out.packet.state,
            out.packet.latency,
            extras.raw_pan_deg,
            extras.raw_tilt_deg,
            extras.raw_pan_vel_dps,
            extras.raw_tilt_vel_dps,
            lsx,
            lsy,
            lsc,
            extras.laser_trim_deg.0,
            extras.laser_trim_deg.1,
            extras.cal_roll_deg,
            extras.cal_scale_pan,
            extras.cal_scale_tilt,
            extras.cal_updates,
            extras.imu_samples,
            extras.gyro_pan_dps,
            extras.gyro_tilt_dps,
            extras.imu_lag_ms,
            extras.eso_bias_pan_deg,
        );

        let mode_flip = self.last_mode != "init"
            && ((self.last_mode == "projected" && mode == "measured")
                || (self.last_mode == "measured" && mode == "projected"));
        let track_lock = (self.last_mode == "idle" || self.last_mode == "search" || self.last_mode == "init")
            && out.phase == Phase::Tracking;
        self.last_mode = mode;

        if self.record_all_frames {
            if let Some(tx) = &self.tx {
                let job = SnapJob {
                    frame_idx: self.frame_idx,
                    t_exp_ms,
                    t_det_ms,
                    imgsz,
                    src_w,
                    src_h,
                    lb,
                    chw: pre_input(),
                    dets: dets.to_vec(),
                    subject_box,
                    out: *out,
                    cam_err,
                    gimbal_est,
                    boresight_deg,
                    boresight_px,
                    age_ms,
                    infer_ms,
                    mode,
                    reason: "video",
                    extras,
                };
                if tx.try_send(job).is_err() {
                    self.video_dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
            return;
        }

        if self.snaps < MAX_SNAPS {
            let gap = self.frame_idx.saturating_sub(self.last_snap_frame);
            let periodic_gap = if out.phase == Phase::Tracking { 15 } else { 60 };
            let reason = if track_lock {
                Some("track_lock")
            } else if self.frame_idx == 15 || (self.frame_idx > 15 && gap >= periodic_gap) {
                Some("periodic")
            } else if gap >= 5 && mode_flip {
                Some("mode_flip")
            } else if gap >= 5 && out.pan_vel_dps.abs() > 55.0 {
                Some("high_vel")
            } else if gap >= 5 && age_ms > 145.0 {
                Some("high_age")
            } else if gap >= 5 && !dets.is_empty() && top_score < 0.45 {
                Some("low_conf")
            } else {
                None
            };
            if let Some(reason) = reason {
                if let Some(tx) = &self.tx {
                    let job = SnapJob {
                        frame_idx: self.frame_idx,
                        t_exp_ms,
                        t_det_ms,
                        imgsz,
                        src_w,
                        src_h,
                        lb,
                        chw: pre_input(),
                        dets: dets.to_vec(),
                        subject_box,
                        out: *out,
                        cam_err,
                        gimbal_est,
                        boresight_deg,
                        boresight_px,
                        age_ms,
                        infer_ms,
                        mode,
                        reason,
                        extras,
                    };
                    if tx.try_send(job).is_ok() {
                        self.snaps += 1;
                        self.last_snap_frame = self.frame_idx;
                    }
                }
            }
        }
    }
}

impl Drop for DiagRecorder {
    fn drop(&mut self) {
        let _ = self.csv.flush();
        self.tx.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        let dropped = self.video_dropped();
        if self.record_all_frames {
            eprintln!(
                "diag-video: recorded {} frames ({dropped} writer drops)",
                self.frame_idx.saturating_sub(dropped)
            );
        }
    }
}

fn json_f64(v: f64, prec: usize) -> String {
    if v.is_finite() {
        format!("{v:.prec$}")
    } else {
        "null".into()
    }
}

fn write_meta_jsonl(w: &mut BufWriter<File>, job: &SnapJob, video_idx: usize) -> Result<()> {
    write!(
        w,
        "{{\"video_idx\":{},\"frame\":{},\"t_exp_ms\":{},\"t_det_ms\":{},\"age_ms\":{},\"infer_ms\":{},\"mode\":\"{}\",\"phase\":\"{:?}\",\"horizon_ms\":{},\"pan\":{},\"tilt\":{},\"vp\":{},\"vt\":{},\"raw_pan\":{},\"raw_tilt\":{},\"raw_vp\":{},\"raw_vt\":{},\"gimbal_est\":[{},{}],\"boresight\":[{},{}],\"boresight_px\":[{},{}],\"pkt_state\":{},\"laser_trim\":[{},{}],\"cal\":[{},{},{},{}],\"imu\":[{},{},{},{},{}]",
        video_idx,
        job.frame_idx,
        json_f64(job.t_exp_ms, 2),
        json_f64(job.t_det_ms, 2),
        json_f64(job.age_ms, 2),
        json_f64(job.infer_ms, 2),
        job.mode,
        job.out.phase,
        json_f64(job.out.horizon_s * 1e3, 2),
        json_f64(job.out.pan_deg, 3),
        json_f64(job.out.tilt_deg, 3),
        json_f64(job.out.pan_vel_dps, 2),
        json_f64(job.out.tilt_vel_dps, 2),
        json_f64(job.extras.raw_pan_deg, 3),
        json_f64(job.extras.raw_tilt_deg, 3),
        json_f64(job.extras.raw_pan_vel_dps, 2),
        json_f64(job.extras.raw_tilt_vel_dps, 2),
        json_f64(job.gimbal_est.0, 3),
        json_f64(job.gimbal_est.1, 3),
        json_f64(job.boresight_deg.0, 3),
        json_f64(job.boresight_deg.1, 3),
        json_f64(job.boresight_px.0, 2),
        json_f64(job.boresight_px.1, 2),
        job.out.packet.state,
        json_f64(job.extras.laser_trim_deg.0, 3),
        json_f64(job.extras.laser_trim_deg.1, 3),
        json_f64(job.extras.cal_roll_deg, 3),
        json_f64(job.extras.cal_scale_pan, 4),
        json_f64(job.extras.cal_scale_tilt, 4),
        job.extras.cal_updates,
        job.extras.imu_samples,
        json_f64(job.extras.gyro_pan_dps, 2),
        json_f64(job.extras.gyro_tilt_dps, 2),
        json_f64(job.extras.imu_lag_ms, 1),
        json_f64(job.extras.eso_bias_pan_deg, 3),
    )?;
    if let Some((ax, ay)) = job.out.aim_px {
        write!(w, ",\"aim\":[{},{}]", json_f64(ax as f64, 2), json_f64(ay as f64, 2))?;
    } else {
        write!(w, ",\"aim\":null")?;
    }
    if let Some((ep, et)) = job.cam_err {
        write!(w, ",\"cam_err\":[{},{}]", json_f64(ep, 3), json_f64(et, 3))?;
    } else {
        write!(w, ",\"cam_err\":null")?;
    }
    if let Some(sb) = job.subject_box {
        write!(
            w,
            ",\"subject_box\":[{},{},{},{}]",
            json_f64(sb[0] as f64, 1),
            json_f64(sb[1] as f64, 1),
            json_f64(sb[2] as f64, 1),
            json_f64(sb[3] as f64, 1)
        )?;
    } else {
        write!(w, ",\"subject_box\":null")?;
    }
    if let Some((u, v, c)) = job.extras.laser_spot {
        write!(w, ",\"laser_spot\":[{},{},{}]", json_f64(u, 2), json_f64(v, 2), json_f64(c, 3))?;
    } else {
        write!(w, ",\"laser_spot\":null")?;
    }
    write!(w, ",\"dets\":[")?;
    for (idx, d) in job.dets.iter().take(4).enumerate() {
        if idx > 0 {
            write!(w, ",")?;
        }
        write!(
            w,
            "{{\"score\":{:.3},\"bbox\":[{:.1},{:.1},{:.1},{:.1}],\"kps\":[",
            d.score, d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]
        )?;
        for (k, &[kx, ky, kv]) in d.keypoints.iter().take(d.num_keypoints).enumerate() {
            if k > 0 {
                write!(w, ",")?;
            }
            write!(w, "[{kx:.1},{ky:.1},{kv:.2}]")?;
        }
        write!(w, "]}}")?;
    }
    writeln!(w, "]}}")?;
    Ok(())
}

fn write_snap(dir: &Path, job: &SnapJob) -> Result<()> {
    let s = job.imgsz as usize;
    let plane = s * s;
    let ppm_path = dir.join(format!("snap_{:04}_{}.ppm", job.frame_idx, job.reason));
    let mut f = BufWriter::new(File::create(&ppm_path)?);
    write!(f, "P6\n{s} {s}\n255\n")?;
    let mut rgb = vec![0u8; plane * 3];
    let r = &job.chw[0..plane];
    let g = &job.chw[plane..2 * plane];
    let b = &job.chw[2 * plane..3 * plane];
    for i in 0..plane {
        rgb[i * 3] = (r[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgb[i * 3 + 1] = (g[i].clamp(0.0, 1.0) * 255.0).round() as u8;
        rgb[i * 3 + 2] = (b[i].clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    f.write_all(&rgb)?;
    f.flush()?;

    let meta_path = dir.join(format!("snap_{:04}_{}.meta.txt", job.frame_idx, job.reason));
    let mut m = BufWriter::new(File::create(&meta_path)?);
    writeln!(
        m,
        "frame={} reason={} mode={} phase={:?} event={:?} imm={:?} src={}x{} imgsz={} scale={:.6} pad_x={:.2} pad_y={:.2} age_ms={:.2} infer_ms={:.2} horizon_ms={:.2} agility={:.3} pan={:.3} tilt={:.3} vp={:.2} vt={:.2} pkt_state={:#04x}",
        job.frame_idx,
        job.reason,
        job.mode,
        job.out.phase,
        job.out.event,
        job.out.imm,
        job.src_w,
        job.src_h,
        job.imgsz,
        job.lb.scale,
        job.lb.pad_x,
        job.lb.pad_y,
        job.age_ms,
        job.infer_ms,
        job.out.horizon_s * 1e3,
        job.out.agility,
        job.out.pan_deg,
        job.out.tilt_deg,
        job.out.pan_vel_dps,
        job.out.tilt_vel_dps,
        job.out.packet.state,
    )?;
    if let Some((ax, ay)) = job.out.aim_px {
        writeln!(m, "aim={ax:.2},{ay:.2}")?;
    }
    if let Some((ep, et)) = job.cam_err {
        writeln!(m, "cam_err={ep:.3},{et:.3}")?;
    }
    writeln!(m, "gimbal_est={:.3},{:.3}", job.gimbal_est.0, job.gimbal_est.1)?;
    writeln!(m, "boresight={:.3},{:.3}", job.boresight_deg.0, job.boresight_deg.1)?;
    writeln!(m, "boresight_px={:.2},{:.2}", job.boresight_px.0, job.boresight_px.1)?;
    if let Some(sb) = job.subject_box {
        writeln!(m, "subject_box={:.2},{:.2},{:.2},{:.2}", sb[0], sb[1], sb[2], sb[3])?;
    }
    for (idx, d) in job.dets.iter().enumerate() {
        write!(
            m,
            "det={idx} score={:.4} bbox={:.2},{:.2},{:.2},{:.2} kps=",
            d.score, d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]
        )?;
        for (k, &[kx, ky, kv]) in d.keypoints.iter().take(d.num_keypoints).enumerate() {
            if k > 0 {
                write!(m, ";")?;
            }
            write!(m, "{kx:.1},{ky:.1},{kv:.2}")?;
        }
        writeln!(m)?;
    }
    m.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use taff_core::assoc::AssocEvent;
    use taff_core::pipeline::StepOutput;
    use taff_core::protocol::TrackingPacketV2;

    #[test]
    fn record_all_frames_writes_contiguous_active_rgb24_and_jsonl() {
        let dir = std::env::temp_dir().join(format!("taff_diag_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let imgsz = 64u32;
        let lb = Letterbox { scale: 0.05, pad_x: 0.0, pad_y: 14.0 };
        let chw = vec![0.5f32; 3 * (imgsz as usize) * (imgsz as usize)];
        let out = StepOutput {
            pan_deg: 1.5,
            tilt_deg: -0.5,
            pan_vel_dps: 12.0,
            tilt_vel_dps: -3.0,
            phase: Phase::Tracking,
            event: AssocEvent::Matched,
            aim_px: Some((640.0, 360.0)),
            horizon_s: 0.12,
            agility: 0.3,
            imm: None,
            packet: TrackingPacketV2::default(),
        };
        {
            let mut rec = DiagRecorder::open_with_options(&dir, true).unwrap();
            for i in 0..3 {
                let t = (i + 1) * 40_000_000;
                rec.record(
                    t,
                    t + 10_000_000,
                    t + 15_000_000,
                    5_000_000,
                    0,
                    1280,
                    720,
                    imgsz,
                    lb,
                    || chw.clone(),
                    &[],
                    Some([500.0, 200.0, 780.0, 600.0]),
                    Some((0.8, -0.3)),
                    (1.2, -0.4),
                    (-1.0, 0.2),
                    (630.0, 355.0),
                    &out,
                    DiagExtras {
                        raw_pan_deg: 2.0,
                        raw_tilt_deg: -0.6,
                        laser_spot: Some((632.0, 354.0, 0.92)),
                        laser_trim_deg: (-0.5, 0.1),
                        cal_roll_deg: 1.25,
                        cal_scale_pan: 1.02,
                        cal_scale_tilt: 0.98,
                        cal_updates: 4,
                        ..DiagExtras::default()
                    },
                );
            }
            assert_eq!(rec.video_dropped(), 0);
        }

        // Crop for 64x64 with pad_y=14 -> w=64, h=36 => 64*36*3 = 6912 bytes/frame.
        let raw_len = fs::metadata(dir.join("frames_rgb24.raw")).unwrap().len();
        assert_eq!(raw_len, 3 * 64 * 36 * 3);
        let meta = fs::read_to_string(dir.join("frames_meta.jsonl")).unwrap();
        assert_eq!(meta.lines().count(), 3);
        assert!(meta.contains("\"laser_spot\":[632.00,354.00,0.920]"));
        let info = fs::read_to_string(dir.join("video_info.json")).unwrap();
        assert!(info.contains("\"crop_w\":64,\"crop_h\":36"));
        let csv = fs::read_to_string(dir.join("trace.csv")).unwrap();
        assert_eq!(csv.lines().count(), 4);
        assert!(csv.lines().next().unwrap().contains("raw_pan_deg,raw_tilt_deg"));
        let _ = fs::remove_dir_all(&dir);
    }
}
