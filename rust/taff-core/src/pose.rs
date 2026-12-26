//! Pose schema and aim-point (centroid) computation.
//!
//! Port of `compute_stabilized_centroid` in `src/inference/postprocess.py`.
//! The aim point keeps the same cascade and the same config keys
//! (`tracking.postprocess.*`), so tuning from `config.yaml` carries over:
//! 1. weighted head keypoints (visibility gate, temporal confidence EMA,
//!    MAD outlier rejection, optional nose-priority blend), blended with the box;
//! 2. weighted body-fallback keypoints (dog schema);
//! 3. box point at `bbox_fallback_y_ratio` from the top.

use crate::types::{Detection, MAX_KEYPOINTS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetKind {
    Human,
    Dog,
    /// Arbitrary open-vocabulary / generic object (box-center aimpoint, zero keypoints).
    Object,
}

/// Index + weight pairs kept in fixed arrays (no heap).
#[derive(Clone, Debug, PartialEq)]
pub struct PoseSchema {
    pub kind: TargetKind,
    pub num_keypoints: usize,
    pub head: [(usize, f32); 8],
    pub head_len: usize,
    pub body: [(usize, f32); 4],
    pub body_len: usize,
    pub head_blend_alpha: f32,
    pub min_keypoint_visibility: f32,
    pub bbox_fallback_y_ratio: f32,
    pub nose: Option<usize>,
}

impl PoseSchema {
    /// COCO-17 human schema, same weights as `HUMAN_HEAD_WEIGHTS`.
    pub fn human() -> Self {
        // nose, left_eye, right_eye, left_ear, right_ear
        let mut head = [(0usize, 0f32); 8];
        let w = [(0, 1.25), (1, 1.0), (2, 1.0), (3, 0.8), (4, 0.8)];
        head[..5].copy_from_slice(&w);
        Self {
            kind: TargetKind::Human,
            num_keypoints: 17,
            head,
            head_len: 5,
            body: [(0, 0.0); 4],
            body_len: 0,
            head_blend_alpha: 1.0,
            min_keypoint_visibility: 0.3,
            bbox_fallback_y_ratio: 0.15,
            nose: Some(0),
        }
    }

    /// Built-in 24-keypoint dog schema, same weights as `DOG_HEAD_WEIGHTS`.
    pub fn dog() -> Self {
        // index order follows DOG_KEYPOINT_NAMES
        let mut head = [(0usize, 0f32); 8];
        let w = [
            (14, 0.7), // left_ear_base
            (15, 0.7), // right_ear_base
            (16, 1.5), // nose
            (17, 0.9), // chin
            (18, 0.3), // left_ear_tip
            (19, 0.3), // right_ear_tip
            (20, 1.2), // left_eye
            (21, 1.2), // right_eye
        ];
        head.copy_from_slice(&w);
        let mut body = [(0usize, 0f32); 4];
        body[..2].copy_from_slice(&[(22, 1.0), (23, 0.8)]); // withers, throat
        Self {
            kind: TargetKind::Dog,
            num_keypoints: 24,
            head,
            head_len: 8,
            body,
            body_len: 2,
            head_blend_alpha: 0.55,
            min_keypoint_visibility: 0.4,
            bbox_fallback_y_ratio: 0.35,
            nose: Some(16),
        }
    }

    /// Arbitrary box-only object schema (YOLO26/YOLOE/RF-DETR): aims dead-center of the box.
    pub fn object() -> Self {
        Self {
            kind: TargetKind::Object,
            num_keypoints: 0,
            head: [(0, 0.0); 8],
            head_len: 0,
            body: [(0, 0.0); 4],
            body_len: 0,
            head_blend_alpha: 0.0,
            min_keypoint_visibility: 0.0,
            bbox_fallback_y_ratio: 0.50,
            nose: None,
        }
    }
}

/// `tracking.postprocess` section of `config.yaml`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostprocessConfig {
    pub mad_scale: f32,
    pub conf_ema_alpha: f32,
    pub mad_min_points: usize,
    pub high_quality_min_keypoints: usize,
    pub high_quality_min_conf: f32,
    pub medium_quality_alpha_reduction: f32,
    pub nose_priority_threshold: f32,
    pub nose_priority_blend: f32,
    pub body_fallback_head_weight: f32,
}

impl Default for PostprocessConfig {
    /// Values from the shipped `config.yaml`.
    fn default() -> Self {
        Self {
            mad_scale: 3.0,
            conf_ema_alpha: 0.2,
            mad_min_points: 3,
            high_quality_min_keypoints: 2,
            high_quality_min_conf: 0.25,
            medium_quality_alpha_reduction: 0.10,
            nose_priority_threshold: 0.15,
            nose_priority_blend: 0.60,
            body_fallback_head_weight: 0.6,
        }
    }
}

/// Per-keypoint confidence EMA (`KeypointStabilizer`).
#[derive(Clone, Debug)]
pub struct KeypointStabilizer {
    alpha: f32,
    smoothed: [f32; MAX_KEYPOINTS],
    len: usize,
    init: bool,
}

impl KeypointStabilizer {
    pub fn new(alpha: f32) -> Self {
        Self { alpha, smoothed: [0.0; MAX_KEYPOINTS], len: 0, init: false }
    }

    pub fn reset(&mut self) {
        self.init = false;
    }

    fn smooth(&mut self, confs: &[f32]) -> &[f32] {
        let n = confs.len();
        if !self.init || self.len != n {
            self.smoothed[..n].copy_from_slice(confs);
            self.len = n;
            self.init = true;
        } else {
            let a = self.alpha;
            for (s, &c) in self.smoothed[..n].iter_mut().zip(confs) {
                *s = a * c + (1.0 - a) * *s;
            }
        }
        &self.smoothed[..n]
    }
}

/// Which branch of the cascade produced the aim point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AimSource {
    Head { high_quality: bool },
    Body,
    BoxFallback,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AimPoint {
    pub x: f32,
    pub y: f32,
    pub source: AimSource,
    /// Number of keypoints that survived gating and MAD (0 for box fallback).
    pub n_points: usize,
    pub mean_conf: f32,
}

fn median_in_place(v: &mut [f32]) -> f32 {
    let n = v.len();
    v.sort_unstable_by(|a, b| a.total_cmp(b));
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

struct Weighted {
    x: f32,
    y: f32,
    n: usize,
    mean_conf: f32,
    inliers: [bool; MAX_KEYPOINTS],
}

fn weighted_centroid(
    det: &Detection,
    set: &[(usize, f32)],
    min_vis: f32,
    stabilizer: Option<&mut KeypointStabilizer>,
    cfg: &PostprocessConfig,
) -> Option<Weighted> {
    let mut idx = [0usize; MAX_KEYPOINTS];
    let mut xs = [0f32; MAX_KEYPOINTS];
    let mut ys = [0f32; MAX_KEYPOINTS];
    let mut cs = [0f32; MAX_KEYPOINTS];
    let mut n = 0;
    for &(k, w) in set {
        if k >= det.num_keypoints {
            continue;
        }
        let [x, y, vis] = det.keypoints[k];
        if vis > min_vis && vis.is_finite() && x.is_finite() && y.is_finite() {
            idx[n] = k;
            xs[n] = x;
            ys[n] = y;
            cs[n] = vis * w;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }

    if let Some(stab) = stabilizer {
        let mut full = [0f32; MAX_KEYPOINTS];
        for i in 0..n {
            full[idx[i]] = cs[i];
        }
        let sm = stab.smooth(&full[..det.num_keypoints]);
        for i in 0..n {
            cs[i] = sm[idx[i]];
        }
    }

    // MAD outlier rejection on Euclidean distance to the per-axis median.
    let mut keep = [true; MAX_KEYPOINTS];
    if n >= cfg.mad_min_points {
        let mut tx = xs;
        let mut ty = ys;
        let mx = median_in_place(&mut tx[..n]);
        let my = median_in_place(&mut ty[..n]);
        let mut d = [0f32; MAX_KEYPOINTS];
        for i in 0..n {
            d[i] = ((xs[i] - mx).powi(2) + (ys[i] - my).powi(2)).sqrt();
        }
        let mut dd = d;
        let mad = median_in_place(&mut dd[..n]);
        // A majority of coincident landmarks still rejects a distant outlier.
        let thr = (cfg.mad_scale * mad).max(1e-6);
        for i in 0..n {
            keep[i] = d[i] <= thr;
        }
        if !keep[..n].contains(&true) {
            keep = [true; MAX_KEYPOINTS];
        }
    }

    let (mut sx, mut sy, mut sw, mut m) = (0f32, 0f32, 0f32, 0usize);
    let mut inliers = [false; MAX_KEYPOINTS];
    for i in 0..n {
        if keep[i] {
            inliers[idx[i]] = true;
            sx += xs[i] * cs[i];
            sy += ys[i] * cs[i];
            sw += cs[i];
            m += 1;
        }
    }
    if m == 0 || sw < 1e-9 {
        return None;
    }
    Some(Weighted { x: sx / sw, y: sy / sw, n: m, mean_conf: sw / m as f32, inliers })
}

/// Aim point for one detection.
pub fn aim_point(
    det: &Detection,
    schema: &PoseSchema,
    stabilizer: Option<&mut KeypointStabilizer>,
    cfg: &PostprocessConfig,
) -> AimPoint {
    let [x1, y1, x2, y2] = det.bbox;
    let bcx = 0.5 * (x1 + x2);
    let bry = y1 + (y2 - y1) * schema.bbox_fallback_y_ratio;
    let fallback = AimPoint { x: bcx, y: bry, source: AimSource::BoxFallback, n_points: 0, mean_conf: 0.0 };
    if det.num_keypoints == 0 {
        return fallback;
    }

    if let Some(h) = weighted_centroid(
        det,
        &schema.head[..schema.head_len],
        schema.min_keypoint_visibility,
        stabilizer,
        cfg,
    ) {
        let (mut hx, mut hy) = (h.x, h.y);
        if let Some(ni) = schema.nose {
            if ni < det.num_keypoints && h.inliers[ni] {
                let [nx, ny, nv] = det.keypoints[ni];
                if nv > cfg.nose_priority_threshold {
                    let nb = cfg.nose_priority_blend;
                    hx = (1.0 - nb) * hx + nb * nx;
                    hy = (1.0 - nb) * hy + nb * ny;
                }
            }
        }
        let hq = h.n >= cfg.high_quality_min_keypoints && h.mean_conf > cfg.high_quality_min_conf;
        let alpha = if hq {
            schema.head_blend_alpha
        } else {
            (schema.head_blend_alpha - cfg.medium_quality_alpha_reduction).max(0.0)
        };
        return AimPoint {
            x: alpha * hx + (1.0 - alpha) * bcx,
            y: alpha * hy + (1.0 - alpha) * bry,
            source: AimSource::Head { high_quality: hq },
            n_points: h.n,
            mean_conf: h.mean_conf,
        };
    }

    if schema.body_len > 0 {
        if let Some(b) =
            weighted_centroid(det, &schema.body[..schema.body_len], schema.min_keypoint_visibility, None, cfg)
        {
            let w = cfg.body_fallback_head_weight;
            return AimPoint {
                x: w * b.x + (1.0 - w) * bcx,
                y: w * b.y + (1.0 - w) * bry,
                source: AimSource::Body,
                n_points: b.n,
                mean_conf: b.mean_conf,
            };
        }
    }
    fallback
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_with(kps: &[(usize, [f32; 3])]) -> Detection {
        let mut d = Detection::new([100.0, 100.0, 200.0, 400.0], 0.9);
        d.num_keypoints = 17;
        for &(i, k) in kps {
            d.keypoints[i] = k;
        }
        d
    }

    #[test]
    fn box_fallback_when_no_head() {
        let d = det_with(&[]);
        let a = aim_point(&d, &PoseSchema::human(), None, &PostprocessConfig::default());
        assert_eq!(a.source, AimSource::BoxFallback);
        assert!((a.x - 150.0).abs() < 1e-5 && (a.y - 145.0).abs() < 1e-5);
    }

    #[test]
    fn rejected_nose_cannot_pull_centroid_or_poison_next_frame() {
        let cfg = PostprocessConfig::default();
        for (nose, spread) in [
            ([400.0, 400.0, 0.2], 5.0),
            ([400.0, 400.0, 0.95], 5.0),
            ([400.0, 400.0, 0.95], 0.0),
            ([f32::NAN, 125.0, 0.95], 5.0),
            ([400.0, 400.0, f32::INFINITY], 5.0),
        ] {
            let mut stab = KeypointStabilizer::new(cfg.conf_ema_alpha);
            for kp in [nose, [150.0, 125.0, 0.95]] {
                let d = det_with(&[
                    (0, kp),
                    (1, [150.0 - spread, 125.0, 0.9]),
                    (2, [150.0 + spread, 125.0, 0.9]),
                ]);
                let a = aim_point(&d, &PoseSchema::human(), Some(&mut stab), &cfg);
                assert!((a.x - 150.0).abs() < 1e-4 && (a.y - 125.0).abs() < 1e-4, "{a:?}");
            }
        }
    }

    #[test]
    fn inlier_nose_keeps_configured_priority() {
        let d = det_with(&[(0, [150., 130., 0.9]), (1, [145., 125., 0.9]), (2, [155., 125., 0.9])]);
        let cfg = PostprocessConfig::default();
        let plain = PostprocessConfig { nose_priority_blend: 0.0, ..cfg };
        let schema = PoseSchema::human();
        let raw = aim_point(&d, &schema, None, &plain);
        let a = aim_point(&d, &schema, None, &cfg);
        assert!(a.y > raw.y && (a.y - (0.4 * raw.y + 0.6 * 130.)).abs() < 1e-4);
    }

    #[test]
    fn outlier_keypoint_rejected() {
        let d = det_with(&[
            (0, [150.0, 130.0, 0.9]),
            (1, [145.0, 125.0, 0.9]),
            (2, [155.0, 125.0, 0.9]),
            (3, [140.0, 128.0, 0.9]),
            (4, [400.0, 400.0, 0.9]), // wild ear
        ]);
        // nose blend disabled for this check
        let cfg = PostprocessConfig { nose_priority_threshold: 2.0, ..PostprocessConfig::default() };
        let a = aim_point(&d, &PoseSchema::human(), None, &cfg);
        assert_eq!(a.n_points, 4);
        assert!(a.x < 160.0 && a.y < 135.0);
    }

    #[test]
    fn dog_body_fallback() {
        let mut d = Detection::new([0.0, 0.0, 100.0, 100.0], 0.8);
        d.num_keypoints = 24;
        d.keypoints[22] = [50.0, 20.0, 0.9];
        let a = aim_point(&d, &PoseSchema::dog(), None, &PostprocessConfig::default());
        assert_eq!(a.source, AimSource::Body);
        assert!((a.x - 50.0).abs() < 1e-4);
        assert!((a.y - (0.6 * 20.0 + 0.4 * 35.0)).abs() < 1e-4);
    }
}
