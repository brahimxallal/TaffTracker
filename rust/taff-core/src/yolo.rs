//! Decode real-time detector outputs into `Detections`, mapped back to source pixels.
//!
//! Supported layouts (allocation-free per frame):
//! * `Raw`: `[1, 4 + 1 + K*3, N]` (YOLOv8/11-pose export, centre xywh, needs NMS);
//! * `RawMultiClass`: `[1, 4 + C, N]` (YOLOv8/11/26/YOLOE box detection, centre xywh, needs NMS);
//! * `EndToEnd`: `[1, N, 6 + K*3]` (YOLO26/YOLOE NMS-free or TensorRT NMS:
//!   `x1 y1 x2 y2 score class [kpts...]`);
//! * `RfDetr`: two tensors `dets [1, Q, 4]` (normalized `cx cy w h`) + `labels [1, Q, C]`
//!   (raw logits, sigmoid-activated, NMS-free — Apache-2.0 RF-DETR).

use crate::types::{iou, Detection, Detections, MAX_DETECTIONS, MAX_KEYPOINTS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Raw { anchors: usize },
    RawMultiClass { classes: usize, anchors: usize },
    EndToEnd { rows: usize },
    RfDetr { queries: usize, classes: usize },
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
    /// Optional class filter (`None` accepts all classes; `Some(id)` keeps only `class_id == id`).
    pub class_filter: Option<u16>,
    /// Reusable scratch `(score, index, class_id)` to stay zero-alloc per frame.
    scratch: Vec<(f32, u32, u16)>,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Decoder {
    pub fn new(layout: Layout, num_keypoints: usize, conf_threshold: f32, nms_iou: f32) -> Self {
        assert!(num_keypoints <= MAX_KEYPOINTS);
        let cap = match layout {
            Layout::Raw { anchors } | Layout::RawMultiClass { anchors, .. } => anchors,
            Layout::EndToEnd { rows } => rows,
            Layout::RfDetr { queries, .. } => queries,
        };
        Self {
            layout,
            num_keypoints,
            conf_threshold,
            nms_iou,
            class_filter: None,
            scratch: Vec::with_capacity(cap),
        }
    }

    pub fn with_class_filter(mut self, class_id: Option<u16>) -> Self {
        self.class_filter = class_id;
        self
    }

    pub fn expected_len(&self) -> usize {
        let k = self.num_keypoints * 3;
        match self.layout {
            Layout::Raw { anchors } => (5 + k) * anchors,
            Layout::RawMultiClass { classes, anchors } => (4 + classes) * anchors,
            Layout::EndToEnd { rows } => (6 + k) * rows,
            Layout::RfDetr { queries, .. } => 4 * queries,
        }
    }

    /// Decode single-tensor YOLO/YOLOE output (`Raw`, `RawMultiClass`, or `EndToEnd`) into `dets`.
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
                    let cid = row[5].round().clamp(0.0, f32::from(u16::MAX)) as u16;
                    if self.class_filter.is_some_and(|want| cid != want) {
                        continue;
                    }
                    let (x1, y1) = lb.unmap(row[0], row[1]);
                    let (x2, y2) = lb.unmap(row[2], row[3]);
                    let mut d = Detection::new([x1, y1, x2, y2], row[4]).with_class(cid);
                    d.num_keypoints = k;
                    for j in 0..k {
                        let (x, y) = lb.unmap(row[6 + 3 * j], row[7 + 3 * j]);
                        d.keypoints[j] = [x, y, row[8 + 3 * j]];
                    }
                    if !dets.push(d) {
                        break;
                    }
                }
            }
            Layout::Raw { anchors: n } => {
                // channel-major: value(c, a) = out[c * n + a]
                let score = &out[4 * n..5 * n];
                self.scratch.clear();
                for (a, &s) in score.iter().enumerate() {
                    if s >= self.conf_threshold {
                        self.scratch.push((s, a as u32, 0));
                    }
                }
                self.scratch.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
                let mut kept: [[f32; 4]; MAX_DETECTIONS] = [[0.0; 4]; MAX_DETECTIONS];
                let mut n_kept = 0;
                for &(s, a, cid) in &self.scratch {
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
                    let mut d = Detection::new([x1, y1, x2, y2], s).with_class(cid);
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
            Layout::RawMultiClass { classes, anchors: n } => {
                self.scratch.clear();
                if let Some(want) = self.class_filter {
                    let c = usize::from(want);
                    if c < classes {
                        let row = &out[(4 + c) * n..(5 + c) * n];
                        for (a, &s) in row.iter().enumerate() {
                            if s >= self.conf_threshold {
                                self.scratch.push((s, a as u32, want));
                            }
                        }
                    }
                } else {
                    for a in 0..n {
                        let mut best_s = self.conf_threshold;
                        let mut best_c = u16::MAX;
                        for c in 0..classes {
                            let s = out[(4 + c) * n + a];
                            if s >= best_s {
                                best_s = s;
                                best_c = c as u16;
                            }
                        }
                        if best_c != u16::MAX {
                            self.scratch.push((best_s, a as u32, best_c));
                        }
                    }
                }
                self.scratch.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
                let mut kept: [([f32; 4], u16); MAX_DETECTIONS] = [([0.0; 4], 0); MAX_DETECTIONS];
                let mut n_kept = 0;
                for &(s, a, cid) in &self.scratch {
                    let a = a as usize;
                    let (cx, cy, w, h) = (out[a], out[n + a], out[2 * n + a], out[3 * n + a]);
                    let mbox = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h];
                    if kept[..n_kept].iter().any(|(b, c)| *c == cid && iou(b, &mbox) > self.nms_iou) {
                        continue;
                    }
                    kept[n_kept] = (mbox, cid);
                    n_kept += 1;
                    let (x1, y1) = lb.unmap(mbox[0], mbox[1]);
                    let (x2, y2) = lb.unmap(mbox[2], mbox[3]);
                    dets.push(Detection::new([x1, y1, x2, y2], s).with_class(cid));
                    if n_kept == MAX_DETECTIONS {
                        break;
                    }
                }
            }
            Layout::RfDetr { .. } => {
                panic!("RF-DETR layout requires two tensors; call decode_rfdetr");
            }
        }
    }

    /// Decode two-tensor Apache-2.0 RF-DETR output:
    /// * `boxes`: `[1, Q, 4]` normalized `(cx, cy, w, h) in [0, 1]` on the `model_size x model_size` canvas;
    /// * `logits`: `[1, Q, C]` raw class logits (sigmoid-activated, NMS-free).
    pub fn decode_rfdetr(
        &mut self,
        boxes: &[f32],
        logits: &[f32],
        model_size: f32,
        lb: &Letterbox,
        dets: &mut Detections,
    ) {
        dets.clear();
        let Layout::RfDetr { queries, classes } = self.layout else {
            panic!("decode_rfdetr called on non-RF-DETR layout {:?}", self.layout);
        };
        assert_eq!(boxes.len(), 4 * queries, "RF-DETR boxes size mismatch");
        assert_eq!(logits.len(), classes * queries, "RF-DETR logits size mismatch");

        self.scratch.clear();
        for q in 0..queries {
            let row = &logits[q * classes..(q + 1) * classes];
            if let Some(want) = self.class_filter {
                let c = usize::from(want);
                if c < classes {
                    let s = sigmoid(row[c]);
                    if s >= self.conf_threshold {
                        self.scratch.push((s, q as u32, want));
                    }
                }
            } else {
                let mut best_l = f32::NEG_INFINITY;
                let mut best_c = 0u16;
                for (c, &l) in row.iter().enumerate() {
                    if l > best_l {
                        best_l = l;
                        best_c = c as u16;
                    }
                }
                let s = sigmoid(best_l);
                if s >= self.conf_threshold {
                    self.scratch.push((s, q as u32, best_c));
                }
            }
        }
        self.scratch.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
        for &(s, q, cid) in &self.scratch {
            let b = &boxes[q as usize * 4..q as usize * 4 + 4];
            let cx = b[0] * model_size;
            let cy = b[1] * model_size;
            let w = b[2] * model_size;
            let h = b[3] * model_size;
            let (x1, y1) = lb.unmap(cx - 0.5 * w, cy - 0.5 * h);
            let (x2, y2) = lb.unmap(cx + 0.5 * w, cy + 0.5 * h);
            if !dets.push(Detection::new([x1, y1, x2, y2], s).with_class(cid)) {
                break;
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

    #[test]
    fn raw_multiclass_decodes_and_filters_classes_with_class_aware_nms() {
        let classes = 4;
        let n = 4;
        let mut out = vec![0f32; (4 + classes) * n];
        let mut put = |a: usize, b: [f32; 4], cid: usize, s: f32| {
            for (ch, v) in b.iter().enumerate() {
                out[ch * n + a] = *v;
            }
            out[(4 + cid) * n + a] = s;
        };
        put(0, [200.0, 200.0, 80.0, 80.0], 2, 0.91);
        put(1, [202.0, 201.0, 80.0, 80.0], 2, 0.72); // duplicate of class 2 -> suppressed
        put(2, [202.0, 201.0, 80.0, 80.0], 1, 0.85); // overlapping class 1 -> kept!
        put(3, [400.0, 300.0, 40.0, 40.0], 3, 0.65);

        let lb = Letterbox { scale: 1.0, pad_x: 0.0, pad_y: 0.0 };
        let mut dec = Decoder::new(Layout::RawMultiClass { classes, anchors: n }, 0, 0.5, 0.45);
        let mut dets = Detections::default();
        dec.decode(&out, &lb, &mut dets);
        assert_eq!(dets.len(), 3);
        assert_eq!(dets.as_slice()[0].class_id, 2);
        assert_eq!(dets.as_slice()[1].class_id, 1);
        assert_eq!(dets.as_slice()[2].class_id, 3);

        // With class_filter = Some(1), only class 1 survives.
        dec.class_filter = Some(1);
        dec.decode(&out, &lb, &mut dets);
        assert_eq!(dets.len(), 1);
        assert_eq!(dets.as_slice()[0].class_id, 1);
        assert!((dets.as_slice()[0].score - 0.85).abs() < 1e-6);
    }

    #[test]
    fn rfdetr_decodes_normalized_cxcywh_and_sigmoid_logits() {
        let queries = 3;
        let classes = 5;
        // Query 0: class 3 high logit (+2.2 -> ~0.90), centered at (0.5, 0.5), size (0.2, 0.25)
        // Query 1: all negative logits (below conf)
        // Query 2: class 1 logit (+1.5 -> ~0.818)
        let boxes = [
            0.50, 0.50, 0.20, 0.25, // q0
            0.10, 0.10, 0.10, 0.10, // q1
            0.25, 0.50, 0.10, 0.10, // q2
        ];
        let mut logits = vec![-6.0f32; queries * classes];
        logits[3] = 2.2;
        logits[2 * classes + 1] = 1.5;

        let lb = Letterbox::fit(1280, 720, 560); // RF-DETR-Nano uses 560x560!
        let mut dec = Decoder::new(Layout::RfDetr { queries, classes }, 0, 0.5, 0.45);
        let mut dets = Detections::default();
        dec.decode_rfdetr(&boxes, &logits, 560.0, &lb, &mut dets);
        assert_eq!(dets.len(), 2);
        assert_eq!(dets.as_slice()[0].class_id, 3);
        assert!(dets.as_slice()[0].score > 0.89);
        let (cx, cy) = dets.as_slice()[0].center();
        assert!((cx - 640.0).abs() < 1.0 && (cy - 360.0).abs() < 1.0, "center ({cx},{cy})");
        assert_eq!(dets.as_slice()[1].class_id, 1);

        // Class filter selects class 1 only.
        dec.class_filter = Some(1);
        dec.decode_rfdetr(&boxes, &logits, 560.0, &lb, &mut dets);
        assert_eq!(dets.len(), 1);
        assert_eq!(dets.as_slice()[0].class_id, 1);
    }
}
