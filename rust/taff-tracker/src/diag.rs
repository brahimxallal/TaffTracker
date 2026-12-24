//! Opt-in local flight recorder (`--diag-dir <dir>`): writes per-frame control
//! telemetry (`trace.csv`) and sampled 640x640 RGB + metadata snapshots on a
//! nonblocking background writer thread so the real-time loop is never stalled.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result};
use taff_core::pipeline::{Phase, StepOutput};
use taff_core::types::Detection;
use taff_core::yolo::Letterbox;

const MAX_SNAPS: usize = 48;

struct SnapJob {
    frame_idx: usize,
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
}

pub struct DiagRecorder {
    csv: BufWriter<File>,
    tx: Option<SyncSender<SnapJob>>,
    worker: Option<JoinHandle<()>>,
    t0_ns: Option<i64>,
    last_exp_ns: Option<i64>,
    last_mode: &'static str,
    snaps: usize,
    last_snap_frame: usize,
    frame_idx: usize,
}

impl DiagRecorder {
    pub fn open(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let csv_path = dir.join("trace.csv");
        let mut csv = BufWriter::new(File::create(&csv_path).context("creating trace.csv")?);
        writeln!(
            csv,
            "frame,t_exp_ms,t_recv_ms,t_det_ms,age_ms,dt_exp_ms,infer_ms,replaced,n_dets,top_score,aim_x,aim_y,cam_err_pan_deg,cam_err_tilt_deg,gimbal_pan_deg,gimbal_tilt_deg,mode,horizon_ms,agility,phase,event,imm,pan_deg,tilt_deg,pan_vel_dps,tilt_vel_dps,pkt_pan_cd,pkt_tilt_cd,pkt_vel_pan_cdps,pkt_vel_tilt_cdps,pkt_state,pkt_latency_ms"
        )?;

        let out_dir = dir.to_path_buf();
        let (tx, rx) = mpsc::sync_channel::<SnapJob>(6);
        let worker = thread::Builder::new()
            .name("diag-writer".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let _ = write_snap(&out_dir, &job);
                }
            })
            .context("spawning diag writer")?;

        Ok(Self {
            csv,
            tx: Some(tx),
            worker: Some(worker),
            t0_ns: None,
            last_exp_ns: None,
            last_mode: "init",
            snaps: 0,
            last_snap_frame: 0,
            frame_idx: 0,
        })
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
    ) {
        self.frame_idx += 1;
        let t0 = *self.t0_ns.get_or_insert(t_det_ns);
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
            "{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{:.4},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{},{:.3},{:.4},{:?},{:?},{},{:.4},{:.4},{:.3},{:.3},{},{},{},{},{:#04x},{}",
            self.frame_idx,
            (t_exp_ns - t0) as f64 * 1e-6,
            (t_recv_ns - t0) as f64 * 1e-6,
            (t_det_ns - t0) as f64 * 1e-6,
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
        );

        let mode_flip = self.last_mode != "init"
            && ((self.last_mode == "projected" && mode == "measured")
                || (self.last_mode == "measured" && mode == "projected"));
        let track_lock = (self.last_mode == "idle" || self.last_mode == "search" || self.last_mode == "init")
            && out.phase == Phase::Tracking;
        self.last_mode = mode;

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
    }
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
