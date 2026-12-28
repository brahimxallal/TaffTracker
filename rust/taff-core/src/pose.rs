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

/// Per-keypoint confidence EMA + visibility hysteresis + learned head-in-box anchor
/// (`KeypointStabilizer`). Prevents single-frame motion-blur confidence wiggles (`0.31 <-> 0.28`)
/// from snapping the aim point 100+ px between `Head` and `BoxFallback`.
#[derive(Clone, Debug)]
pub struct KeypointStabilizer {
    alpha: f32,
    smoothed: [f32; MAX_KEYPOINTS],
    active: [bool; MAX_KEYPOINTS],
    len: usize,
    init: bool,
    /// EMA of `(head_x - x1)/bw, (head_y - y1)/bh` learned while Head is visible, so brief
    /// full-head occlusion stays anchored at the true head location inside the bounding box.
    head_rel_box: Option<(f32, f32)>,
    /// Consecutive `BoxFallback` frames since last Head detection (holds exact anchor for
    /// 1-2 frame blur dips, then gently decays back toward neutral box center on long drops).
    fb_streak: u16,
}

impl KeypointStabilizer {
    pub fn new(alpha: f32) -> Self {
        Self {
            alpha,
            smoothed: [0.0; MAX_KEYPOINTS],
            active: [false; MAX_KEYPOINTS],
            len: 0,
            init: false,
            head_rel_box: None,
            fb_streak: 0,
        }
    }

    pub fn reset(&mut self) {
        self.init = false;
        self.active = [false; MAX_KEYPOINTS];
        self.head_rel_box = None;
        self.fb_streak = 0;
    }

    fn update_head_anchor(&mut self, bbox: [f32; 4], hx: f32, hy: f32, high_quality: bool) {
        let bw = (bbox[2] - bbox[0]).max(1.0);
        let bh = (bbox[3] - bbox[1]).max(1.0);
        let rx = ((hx - bbox[0]) / bw).clamp(0.05, 0.95);
        let ry = ((hy - bbox[1]) / bh).clamp(0.02, 0.65);
        let a = if high_quality { 0.50 } else { 0.35 };
        self.fb_streak = 0;
        self.head_rel_box = Some(match self.head_rel_box {
            Some((px, py)) => ((1.0 - a) * px + a * rx, (1.0 - a) * py + a * ry),
            None => (rx, ry),
        });
    }

    fn note_fallback(&mut self, default_ry: f32) {
        self.fb_streak = self.fb_streak.saturating_add(1);
        if self.fb_streak >= 3 {
            if let Some((px, py)) = self.head_rel_box {
                self.head_rel_box = Some((0.80 * px + 0.20 * 0.50, 0.80 * py + 0.20 * default_ry));
            }
        }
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
    mut stabilizer: Option<&mut KeypointStabilizer>,
    cfg: &PostprocessConfig,
    hysteresis: bool,
) -> Option<Weighted> {
    let mut idx = [0usize; MAX_KEYPOINTS];
    let mut xs = [0f32; MAX_KEYPOINTS];
    let mut ys = [0f32; MAX_KEYPOINTS];
    let mut cs = [0f32; MAX_KEYPOINTS];
    let mut n = 0;
    let keep_vis = 0.50 * min_vis;
    for &(k, w) in set {
        if k >= det.num_keypoints {
            continue;
        }
        let [x, y, vis] = det.keypoints[k];
        let was_active = hysteresis && stabilizer.as_ref().is_some_and(|s| s.init && s.active[k]);
        let thr = if was_active { keep_vis } else { min_vis };
        if vis > thr && vis.is_finite() && x.is_finite() && y.is_finite() {
            idx[n] = k;
            xs[n] = x;
            ys[n] = y;
            cs[n] = vis * w;
            n += 1;
        }
    }
    if n == 0 {
        if hysteresis {
            if let Some(stab) = stabilizer {
                for &(k, _) in set {
                    if k < MAX_KEYPOINTS {
                        stab.active[k] = false;
                    }
                }
            }
        }
        return None;
    }

    if let Some(stab) = stabilizer.as_deref_mut() {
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
    if hysteresis {
        if let Some(stab) = stabilizer {
            for &(k, _) in set {
                if k < MAX_KEYPOINTS {
                    stab.active[k] = inliers[k];
                }
            }
        }
    }
    if m == 0 || sw < 1e-9 {
        return None;
    }
    Some(Weighted { x: sx / sw, y: sy / sw, n: m, mean_conf: sw / m as f32, inliers })
}

fn aim_point_inner(
    det: &Detection,
    schema: &PoseSchema,
    mut stabilizer: Option<&mut KeypointStabilizer>,
    cfg: &PostprocessConfig,
    hysteresis: bool,
) -> AimPoint {
    let [x1, y1, x2, y2] = det.bbox;
    let bh = (y2 - y1).max(1.0);
    let box_cx = 0.5 * (x1 + x2);
    let box_ry = y1 + bh * schema.bbox_fallback_y_ratio;
    let (fb_x, mut fb_y) = if hysteresis {
        match stabilizer.as_ref().and_then(|s| s.head_rel_box) {
            Some((rx, ry)) => (x1 + (x2 - x1) * rx, y1 + bh * ry),
            None => (box_cx, box_ry),
        }
    } else {
        (box_cx, box_ry)
    };
    let mut fallback = AimPoint { x: fb_x, y: fb_y, source: AimSource::BoxFallback, n_points: 0, mean_conf: 0.0 };
    if det.num_keypoints == 0 {
        return fallback;
    }

    if let Some(h) = weighted_centroid(
        det,
        &schema.head[..schema.head_len],
        schema.min_keypoint_visibility,
        stabilizer.as_deref_mut(),
        cfg,
        hysteresis,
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
        let out_x = alpha * hx + (1.0 - alpha) * fb_x;
        let out_y = alpha * hy + (1.0 - alpha) * fb_y;
        if hysteresis {
            if let Some(stab) = stabilizer {
                stab.update_head_anchor(det.bbox, hx, hy, hq);
            }
        }
        return AimPoint {
            x: out_x,
            y: out_y,
            source: AimSource::Head { high_quality: hq },
            n_points: h.n,
            mean_conf: h.mean_conf,
        };
    }

    if schema.body_len > 0 {
        if let Some(b) = weighted_centroid(
            det,
            &schema.body[..schema.body_len],
            schema.min_keypoint_visibility,
            None,
            cfg,
            false,
        ) {
            let w = cfg.body_fallback_head_weight;
            return AimPoint {
                x: w * b.x + (1.0 - w) * box_cx,
                y: w * b.y + (1.0 - w) * box_ry,
                source: AimSource::Body,
                n_points: b.n,
                mean_conf: b.mean_conf,
            };
        }
    }
    if hysteresis {
        if let Some(stab) = stabilizer {
            stab.note_fallback(schema.bbox_fallback_y_ratio);
        }
        // When a human detection's top edge is clipped off the top of the frame (`y1 <= 12 px`)
        // and all 5 head keypoints disappeared, the head is ABOVE the top border — never drop
        // the aim point down onto the chest (`y ~ 145 px`), which tricks tilt into reversing
        // downward and trapping the head out of frame (Take 20 f=404..409 fix).
        if schema.kind == TargetKind::Human && y1 <= 12.0 && bh > 180.0 {
            fb_y = fb_y.min((y1.max(0.0) + 0.04 * bh).clamp(4.0, 36.0));
            fallback.y = fb_y;
        }
    }
    fallback
}

/// Aim point for one detection (exact golden-compatible parity with Python reference).
pub fn aim_point(
    det: &Detection,
    schema: &PoseSchema,
    stabilizer: Option<&mut KeypointStabilizer>,
    cfg: &PostprocessConfig,
) -> AimPoint {
    aim_point_inner(det, schema, stabilizer, cfg, false)
}

/// Temporally stabilized aim point for live tracking: adds visibility hysteresis
/// (`0.5 * min_vis` keep threshold) and a learned head-in-box fallback anchor so
/// 1-frame motion-blur confidence dips (`0.31 <-> 0.28`) never teleport the aim point.
pub fn aim_point_tracked(
    det: &Detection,
    schema: &PoseSchema,
    stabilizer: Option<&mut KeypointStabilizer>,
    cfg: &PostprocessConfig,
) -> AimPoint {
    aim_point_inner(det, schema, stabilizer, cfg, true)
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

    #[test]
    fn aim_point_tracked_holds_anchor_across_blur_dip() {
        // Reproduces Take 17 f=574..577: off-center subject inside wide torso box whose nose
        // confidence briefly dips to 0.27 (below min_vis=0.30) and then completely disappears
        // for 1 motion-blurred frame. `aim_point_tracked` must hold within <5 px instead of
        // teleporting +-123 px to generic bbox center!
        let schema = PoseSchema::human();
        let cfg = PostprocessConfig::default();
        let mut stab = KeypointStabilizer::new(cfg.conf_ema_alpha);

        // Wide box [100..500] (center=300), while actual head sits at x=180, y=155.
        let mut clean = Detection::new([100.0, 100.0, 500.0, 600.0], 0.92);
        clean.num_keypoints = 17;
        clean.keypoints[0] = [180.0, 155.0, 0.85];
        clean.keypoints[1] = [174.0, 148.0, 0.80];
        clean.keypoints[2] = [186.0, 148.0, 0.80];
        let base = aim_point_tracked(&clean, &schema, Some(&mut stab), &cfg);
        assert!(matches!(base.source, AimSource::Head { .. }));

        // Frame 2: motion blur drops nose to 0.27 (just below 0.30) and eyes to 0.08.
        let mut blur = clean;
        blur.keypoints[0] = [182.0, 156.0, 0.27];
        blur.keypoints[1][2] = 0.08;
        blur.keypoints[2][2] = 0.08;
        let held = aim_point_tracked(&blur, &schema, Some(&mut stab), &cfg);
        assert!(matches!(held.source, AimSource::Head { .. }), "hysteresis must keep Head at 0.27");
        assert!((held.x - 182.0).abs() < 3.0, "must not teleport on 0.27 dip: got x={}", held.x);

        // Frame 3: total 1-frame head blur (all head kps = 0.05) -> learned head_rel_box anchor!
        let mut full_blur = clean;
        for k in 0..5 {
            full_blur.keypoints[k][2] = 0.05;
        }
        let anchored = aim_point_tracked(&full_blur, &schema, Some(&mut stab), &cfg);
        assert_eq!(anchored.source, AimSource::BoxFallback);
        assert!(
            (anchored.x - base.x).abs() < 5.0 && (anchored.y - base.y).abs() < 5.0,
            "learned head_rel_box must prevent 120 px teleport: anchored=({:.1},{:.1}) vs base=({:.1},{:.1})",
            anchored.x,
            anchored.y,
            base.x,
            base.y
        );

        // Frame 4..10: extended occlusion decays anchor back toward neutral box center (300.0)
        // so stale anchors from seconds ago cannot amplify re-entry jumps.
        let mut last_fb = anchored;
        for _ in 0..12 {
            last_fb = aim_point_tracked(&full_blur, &schema, Some(&mut stab), &cfg);
        }
        assert!(
            (last_fb.x - 300.0).abs() < 25.0,
            "extended BoxFallback should decay toward neutral box center 300, got {:.1}",
            last_fb.x
        );
    }

    #[test]
    fn top_clipped_box_fallback_aims_near_top_edge_not_chest() {
        // Reproduces Take 20 f=404..409: head goes above top edge of 720p frame (`y1 = -6`),
        // all 5 head keypoints disappear, torso fills `[-6, 730]`. `aim_point_tracked` must
        // keep `aim_y` near the top edge (<= 36 px) so tilt smoothly climbs back onto the head
        // instead of snapping down to chest level (`y ~ 145 px`).
        let schema = PoseSchema::human();
        let cfg = PostprocessConfig::default();
        let mut stab = KeypointStabilizer::new(cfg.conf_ema_alpha);
        let mut normal = Detection::new([400.0, 60.0, 900.0, 710.0], 0.90);
        normal.num_keypoints = 17;
        normal.keypoints[0] = [650.0, 190.0, 0.95];
        normal.keypoints[1] = [635.0, 175.0, 0.92];
        normal.keypoints[2] = [665.0, 175.0, 0.92];
        let _ = aim_point_tracked(&normal, &schema, Some(&mut stab), &cfg);

        let mut clipped = Detection::new([400.0, -6.0, 900.0, 730.0], 0.88);
        clipped.num_keypoints = 17;
        let a = aim_point_tracked(&clipped, &schema, Some(&mut stab), &cfg);
        assert_eq!(a.source, AimSource::BoxFallback);
        assert!(a.y <= 36.0, "top-clipped fallback must stay near top border, got y={:.1}", a.y);
    }
}
