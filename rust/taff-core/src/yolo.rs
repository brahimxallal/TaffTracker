//! Decode YOLO pose model output into `Detections`, mapped back to source pixels.
//!
//! Two layouts are supported, matching `parse_yolo_output` in the Python host:
//! * `Raw`: `[1, 4 + 1 + K*3, N]` (YOLOv8/11-pose export, centre xywh, needs NMS);
//! * `EndToEnd`: `[1, N, 6 + K*3]` (YOLO26 NMS-free / TensorRT NMS:
//!   x1 y1 x2 y2 score class kpts...).
//!
//! The decoder owns its scratch buffer, so decoding allocates nothing per frame.

use crate::types::{iou, Detection, Detections, MAX_DETECTIONS, MAX_KEYPOINTS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Raw { anchors: usize },
    EndToEnd { rows: usize },
}

/// Letterbox mapping from model input pixels back to source pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Letterbox {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

impl Letterbox {
    pub fn fit(src_w: u32, src_h: u32, dst: u32) -> Self {
        let scale = (dst as f32 / src_w as f32).min(dst as f32 / src_h as f32);
        let pad_x = (dst as f32 - src_w as f32 * scale) * 0.5;
        let pad_y = (dst as f32 - src_h as f32 * scale) * 0.5;
        Self { scale, pad_x, pad_y }
    }

    #[inline]
    pub fn unmap(&self, x: f32, y: f32) -> (f32, f32) {
        ((x - self.pad_x) / self.scale, (y - self.pad_y) / self.scale)
    }
}

#[derive(Clone, Debug)]
pub struct Decoder {
    pub layout: Layout,
    pub num_keypoints: usize,
    pub conf_threshold: f32,
    pub nms_iou: f32,
    scratch: Vec<(f32, u32)>,
}

impl Decoder {
    pub fn new(layout: Layout, num_keypoints: usize, conf_threshold: f32, nms_iou: f32) -> Self {
        assert!(num_keypoints <= MAX_KEYPOINTS);
        let cap = match layout {
            Layout::Raw { anchors } => anchors,
            Layout::EndToEnd { rows } => rows,
        };
        Self { layout, num_keypoints, conf_threshold, nms_iou, scratch: Vec::with_capacity(cap) }
    }

    pub fn expected_len(&self) -> usize {
        let k = self.num_keypoints * 3;
        match self.layout {
            Layout::Raw { anchors } => (5 + k) * anchors,
            Layout::EndToEnd { rows } => (6 + k) * rows,
        }
    }

    /// Decode `out` (model output, flat f32) into `dets`.
    pub fn decode(&mut self, out: &[f32], lb: &Letterbox, dets: &mut Detections) {
        dets.clear();
        assert_eq!(out.len(), self.expected_len(), "model output size mismatch");
        let k = self.num_keypoints;
        match self.layout {
            Layout::EndToEnd { rows } => {
                let stride = 6 + 3 * k;
                for r in 0..rows {
                    let row = &out[r * stride..(r + 1) * stride];
                    if row[4] < self.conf_threshold {
                        continue;
                    }
                    let (x1, y1) = lb.unmap(row[0], row[1]);
                    let (x2, y2) = lb.unmap(row[2], row[3]);
                    let mut d = Detection::new([x1, y1, x2, y2], row[4]);
                    d.num_keypoints = k;
                    for j in 0..k {
                        let (x, y) = lb.unmap(row[6 + 3 * j], row[7 + 3 * j]);
                        d.keypoints[j] = [x, y, row[8 + 3 * j]];
                    }
                    if !dets.push(d) {
                        break;
                    }
                }
                // End-to-end rows are already sorted by score in practice; keep as is.
            }
            Layout::Raw { anchors: n } => {
                // channel-major: value(c, a) = out[c * n + a]
                let score = &out[4 * n..5 * n];
                self.scratch.clear();
                for (a, &s) in score.iter().enumerate() {
                    if s >= self.conf_threshold {
                        self.scratch.push((s, a as u32));
                    }
                }
                self.scratch.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
                let mut kept: [[f32; 4]; MAX_DETECTIONS] = [[0.0; 4]; MAX_DETECTIONS];
                let mut n_kept = 0;
                for &(s, a) in &self.scratch {
                    let a = a as usize;
                    let (cx, cy, w, h) = (out[a], out[n + a], out[2 * n + a], out[3 * n + a]);
                    let mbox = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h];
                    if kept[..n_kept].iter().any(|b| iou(b, &mbox) > self.nms_iou) {
                        continue;
                    }
                    kept[n_kept] = mbox;
                    n_kept += 1;
                    let (x1, y1) = lb.unmap(mbox[0], mbox[1]);
                    let (x2, y2) = lb.unmap(mbox[2], mbox[3]);
                    let mut d = Detection::new([x1, y1, x2, y2], s);
                    d.num_keypoints = k;
                    for j in 0..k {
                        let base = (5 + 3 * j) * n + a;
                        let (x, y) = lb.unmap(out[base], out[base + n]);
                        d.keypoints[j] = [x, y, out[base + 2 * n]];
                    }
                    dets.push(d);
                    if n_kept == MAX_DETECTIONS {
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_roundtrip() {
        let lb = Letterbox::fit(1280, 720, 640);
        assert!((lb.scale - 0.5).abs() < 1e-6 && (lb.pad_y - 140.0).abs() < 1e-4 && lb.pad_x == 0.0);
        let (x, y) = lb.unmap(320.0, 320.0);
        assert!((x - 640.0).abs() < 1e-3 && (y - 360.0).abs() < 1e-3);
    }

    #[test]
    fn raw_layout_with_nms() {
        let n = 4;
        let k = 17;
        let c = 5 + 3 * k;
        let mut out = vec![0f32; c * n];
        let mut put = |a: usize, b: [f32; 4], s: f32| {
            for (ch, v) in b.iter().enumerate() {
                out[ch * n + a] = *v;
            }
            out[4 * n + a] = s;
            out[5 * n + a] = b[0]; // nose x
            out[6 * n + a] = b[1]; // nose y
            out[7 * n + a] = 0.9;
        };
        put(0, [100.0, 100.0, 50.0, 100.0], 0.9);
        put(1, [102.0, 101.0, 50.0, 100.0], 0.8); // duplicate
        put(2, [400.0, 300.0, 60.0, 120.0], 0.7);
        put(3, [10.0, 10.0, 5.0, 5.0], 0.1); // below threshold
        let mut dec = Decoder::new(Layout::Raw { anchors: n }, k, 0.5, 0.45);
        let mut dets = Detections::default();
        dec.decode(&out, &Letterbox { scale: 1.0, pad_x: 0.0, pad_y: 0.0 }, &mut dets);
        assert_eq!(dets.len(), 2);
        assert_eq!(dets.as_slice()[0].score, 0.9);
        assert_eq!(dets.as_slice()[0].keypoints[0], [100.0, 100.0, 0.9]);
        assert_eq!(dets.as_slice()[1].bbox, [370.0, 240.0, 430.0, 360.0]);
    }

    #[test]
    fn end_to_end_layout() {
        let k = 17;
        let stride = 6 + 3 * k;
        let mut out = vec![0f32; stride * 3];
        out[..6].copy_from_slice(&[10.0, 20.0, 110.0, 220.0, 0.8, 0.0]);
        out[6..9].copy_from_slice(&[60.0, 40.0, 0.95]);
        out[stride + 4] = 0.2;
        let mut dec = Decoder::new(Layout::EndToEnd { rows: 3 }, k, 0.5, 0.45);
        let mut dets = Detections::default();
        let lb = Letterbox { scale: 0.5, pad_x: 0.0, pad_y: 10.0 };
        dec.decode(&out, &lb, &mut dets);
        assert_eq!(dets.len(), 1);
        assert_eq!(dets.as_slice()[0].bbox, [20.0, 20.0, 220.0, 420.0]);
        assert_eq!(dets.as_slice()[0].keypoints[0], [120.0, 60.0, 0.95]);
    }
}
