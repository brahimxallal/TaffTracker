//! Single-subject association with lock hysteresis.
//!
//! The tracker only ever steers toward one subject, so instead of a full
//! multi-object tracker this keeps one primary track and matches it per frame:
//! * ByteTrack two-stage matching: confident detections first, then weak ones
//!   (`>= confidence_threshold`) so a subject that blurs during a fast pan is
//!   not dropped;
//! * OC-SORT observation-centric recovery (OCR): if nothing overlaps the
//!   predicted box, try the last *observed* box before calling it lost;
//! * the predicted box is shifted by the gimbal's own rotation between frames
//!   (from `GimbalEstimator`), which replaces BoT-SORT's optical-flow camera
//!   motion compensation at zero image cost;
//! * lock hysteresis from `config.yaml`: a new lock needs
//!   `lock_acquire_confidence` and `tracker_birth_min_hits` consecutive hits,
//!   an existing lock survives down to `lock_keep_confidence` with
//!   `low_confidence_grace_frames` weak frames allowed.

use crate::types::{appearance_similarity, iou, Detection, APPEARANCE_BINS};

const MAX_DISTRACTORS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssocConfig {
    pub confidence_threshold: f32,
    pub lock_acquire_confidence: f32,
    pub lock_keep_confidence: f32,
    pub low_confidence_grace_frames: u32,
    pub match_iou: f32,
    pub track_threshold: f32,
    pub birth_min_hits: u32,
    pub max_lost_frames: u32,
    /// Weight of closeness to the image centre when choosing a new subject.
    pub centre_weight: f32,
    /// Re-acquire gate around the predictor's expected position, in box widths.
    pub reacquire_gate_widths: f32,
}

impl Default for AssocConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.50,
            lock_acquire_confidence: 0.65,
            lock_keep_confidence: 0.45,
            low_confidence_grace_frames: 4,
            match_iou: 0.30,
            track_threshold: 0.30,
            birth_min_hits: 2,
            max_lost_frames: 90,
            centre_weight: 0.35,
            reacquire_gate_widths: 0.75,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BoxTrack {
    /// cx, cy, w, h
    s: [f32; 4],
    /// velocity of cx, cy, w, h in px/frame (alpha-beta)
    v: [f32; 4],
    last_obs: [f32; 4],
    /// Image shift accumulated from gimbal motion since `last_obs`.
    obs_shift: (f32, f32),
    hits: u32,
    lost: u32,
    weak: u32,
    locked: bool,
    /// DAM4SAM-inspired clean target appearance memory (updated only when unoccluded).
    target_app: [f32; APPEARANCE_BINS],
    has_target_app: bool,
    /// Ring buffer of recent non-target distractor signatures seen in the scene.
    distractors: [[f32; APPEARANCE_BINS]; MAX_DISTRACTORS],
    distractor_len: usize,
    distractor_head: usize,
}

impl BoxTrack {
    #[inline]
    fn max_distractor_sim(&self, app: &[f32; APPEARANCE_BINS]) -> f32 {
        let mut best = 0.0f32;
        for d in &self.distractors[..self.distractor_len] {
            best = best.max(appearance_similarity(d, app));
        }
        best
    }

    fn push_distractor(&mut self, app: &[f32; APPEARANCE_BINS]) {
        // Avoid filling all slots with near-duplicates of the same distractor.
        for d in &mut self.distractors[..self.distractor_len] {
            if appearance_similarity(d, app) > 0.92 {
                for i in 0..APPEARANCE_BINS {
                    d[i] = 0.8 * d[i] + 0.2 * app[i];
                }
                return;
            }
        }
        self.distractors[self.distractor_head] = *app;
        self.distractor_head = (self.distractor_head + 1) % MAX_DISTRACTORS;
        if self.distractor_len < MAX_DISTRACTORS {
            self.distractor_len += 1;
        }
    }

    fn update_target_app(&mut self, app: &[f32; APPEARANCE_BINS]) {
        if !self.has_target_app {
            self.target_app = *app;
            self.has_target_app = true;
            return;
        }
        for i in 0..APPEARANCE_BINS {
            self.target_app[i] = 0.90 * self.target_app[i] + 0.10 * app[i];
        }
    }

    /// DAM4SAM distractor veto: reject a candidate that looks much closer to a known
    /// distractor than to our locked target, or looks alien after an occlusion gap.
    fn passes_appearance_gate(&self, d: &Detection, after_gap: bool) -> bool {
        if !self.has_target_app || !d.has_appearance {
            return true;
        }
        let sim_t = appearance_similarity(&self.target_app, &d.appearance);
        let sim_d = self.max_distractor_sim(&d.appearance);
        if sim_d > 0.85 && sim_d > sim_t + 0.15 {
            return false;
        }
        if after_gap && sim_t < 0.45 {
            return false;
        }
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssocEvent {
    /// No subject at all.
    Idle,
    /// Candidate seen, not locked yet.
    Tentative,
    /// Lock acquired on this frame.
    Acquired,
    /// Locked subject matched this frame.
    Matched,
    /// Locked subject matched via last observation after missing frames (OCR).
    Recovered,
    /// Locked subject not seen this frame; still held.
    Missing,
    /// Lock dropped on this frame.
    Dropped,
}

#[derive(Clone, Debug)]
pub struct PrimaryTracker {
    cfg: AssocConfig,
    track: Option<BoxTrack>,
    frame_w: f32,
    frame_h: f32,
}

#[inline]
fn to_cxcywh(b: &[f32; 4]) -> [f32; 4] {
    [0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]), b[2] - b[0], b[3] - b[1]]
}

#[inline]
fn to_xyxy(s: &[f32; 4]) -> [f32; 4] {
    [s[0] - 0.5 * s[2], s[1] - 0.5 * s[3], s[0] + 0.5 * s[2], s[1] + 0.5 * s[3]]
}

impl PrimaryTracker {
    pub fn new(cfg: AssocConfig, frame_w: f32, frame_h: f32) -> Self {
        Self { cfg, track: None, frame_w, frame_h }
    }

    pub fn reset(&mut self) {
        self.track = None;
    }

    pub fn is_locked(&self) -> bool {
        self.track.is_some_and(|t| t.locked)
    }

    pub fn lost_frames(&self) -> u32 {
        self.track.map_or(0, |t| t.lost)
    }

    pub fn predicted_box(&self) -> Option<[f32; 4]> {
        self.track.map(|t| to_xyxy(&t.s))
    }

    fn pick_new(&self, dets: &[Detection]) -> Option<usize> {
        let (cx0, cy0) = (0.5 * self.frame_w, 0.5 * self.frame_h);
        let diag = (self.frame_w.powi(2) + self.frame_h.powi(2)).sqrt().max(1.0);
        let mut best = None;
        let mut best_score = f32::MIN;
        for (i, d) in dets.iter().enumerate() {
            if d.score < self.cfg.lock_acquire_confidence {
                continue;
            }
            let (cx, cy) = d.center();
            let dist = ((cx - cx0).powi(2) + (cy - cy0).powi(2)).sqrt() / diag;
            let size = (d.area() / (self.frame_w * self.frame_h)).sqrt();
            let s = d.score + 0.25 * size - self.cfg.centre_weight * dist;
            if s > best_score {
                best_score = s;
                best = Some(i);
            }
        }
        best
    }

    fn best_match(
        &self,
        dets: &[Detection],
        reference: &[f32; 4],
        min_score: f32,
        max_score: f32,
        track: &BoxTrack,
        after_gap: bool,
    ) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, d) in dets.iter().enumerate() {
            if d.score < min_score || d.score >= max_score {
                continue;
            }
            let o = iou(&d.bbox, reference);
            if o < self.cfg.match_iou {
                continue;
            }
            if !track.passes_appearance_gate(d, after_gap) {
                continue;
            }
            let rank = if track.has_target_app && d.has_appearance {
                let sim_t = appearance_similarity(&track.target_app, &d.appearance);
                let sim_d = track.max_distractor_sim(&d.appearance);
                0.55 * o + 0.45 * sim_t - 0.35 * (sim_d - sim_t).max(0.0)
            } else {
                o
            };
            if best.is_none_or(|(_, b)| rank > b) {
                best = Some((i, rank));
            }
        }
        best
    }

    /// Process one frame. `ego_shift_px` is the image shift the gimbal's own
    /// rotation caused since the previous frame (subject appears to move by it).
    /// Returns the event and the index of the detection that drives the aim.
    pub fn step(&mut self, dets: &[Detection], ego_shift_px: (f32, f32)) -> (AssocEvent, Option<usize>) {
        self.step_expected(dets, ego_shift_px, None)
    }

    /// As `step`, with the motion predictor's expected *box* centre (px) for
    /// this frame. While the subject is unseen, the box is re-anchored there
    /// and a detection near it can re-acquire the lock even with no overlap
    /// (after an occlusion the image box has nothing left to overlap with).
    pub fn step_expected(
        &mut self,
        dets: &[Detection],
        ego_shift_px: (f32, f32),
        expected_center: Option<(f32, f32)>,
    ) -> (AssocEvent, Option<usize>) {
        let Some(mut t) = self.track else {
            if let Some(i) = self.pick_new(dets) {
                let s = to_cxcywh(&dets[i].bbox);
                let mut t = BoxTrack {
                    s,
                    v: [0.0; 4],
                    last_obs: s,
                    obs_shift: (0.0, 0.0),
                    hits: 1,
                    lost: 0,
                    weak: 0,
                    locked: false,
                    target_app: dets[i].appearance,
                    has_target_app: dets[i].has_appearance,
                    distractors: [[0.0; APPEARANCE_BINS]; MAX_DISTRACTORS],
                    distractor_len: 0,
                    distractor_head: 0,
                };
                // Record other visible objects in the scene as initial distractors.
                for (j, other) in dets.iter().enumerate() {
                    if j != i && other.has_appearance && other.score >= self.cfg.confidence_threshold {
                        t.push_distractor(&other.appearance);
                    }
                }
                let mut ev = AssocEvent::Tentative;
                if self.cfg.birth_min_hits <= 1 {
                    t.locked = true;
                    ev = AssocEvent::Acquired;
                }
                self.track = Some(t);
                return (ev, if t.locked { Some(i) } else { None });
            }
            return (AssocEvent::Idle, None);
        };

        // Predict box: constant velocity in image + ego-motion shift.
        for k in 0..4 {
            t.s[k] += t.v[k];
        }
        t.s[0] += ego_shift_px.0;
        t.s[1] += ego_shift_px.1;
        t.s[2] = t.s[2].max(4.0);
        t.s[3] = t.s[3].max(4.0);
        t.obs_shift.0 += ego_shift_px.0;
        t.obs_shift.1 += ego_shift_px.1;
        if t.lost > 0 {
            if let Some((ex, ey)) = expected_center {
                t.s[0] = ex;
                t.s[1] = ey;
            }
        }
        let pred = to_xyxy(&t.s);

        let keep = if t.locked { self.cfg.lock_keep_confidence } else { self.cfg.lock_acquire_confidence };
        let high = keep.max(self.cfg.track_threshold);
        let after_gap = t.lost > 0;
        // Stage 1: confident detections vs predicted box.
        let mut m = self.best_match(dets, &pred, high, f32::INFINITY, &t, after_gap);
        let mut reset_velocity = false;
        // Stage 2 (ByteTrack): weak detections, only for an existing lock.
        if m.is_none() && t.locked {
            m = self.best_match(dets, &pred, self.cfg.confidence_threshold.min(high), high, &t, after_gap);
            if m.is_some() {
                t.weak += 1;
            }
        }
        // Box velocity can lag a sudden start or reversal. With just one
        // confident candidate, check the motion filter and last observation
        // before declaring a gap. Keep the same overlap threshold.
        if m.is_none() && t.locked && (t.lost > 0 || dets.len() == 1) {
            let mut lo = t.last_obs;
            lo[0] += t.obs_shift.0;
            lo[1] += t.obs_shift.1;
            let score =
                if t.lost == 0 { self.cfg.lock_acquire_confidence } else { self.cfg.confidence_threshold };
            m = self.best_match(dets, &to_xyxy(&lo), score, f32::INFINITY, &t, after_gap);
            if let (None, 0, [candidate], Some((x, y))) = (m, t.lost, dets, expected_center) {
                let (cx, cy) = candidate.center();
                if (cx - lo[0]).hypot(cy - lo[1]) <= self.cfg.reacquire_gate_widths * lo[2] {
                    let expected = to_xyxy(&[x, y, t.s[2], t.s[3]]);
                    m = self.best_match(dets, &expected, score, f32::INFINITY, &t, after_gap);
                }
            }
            reset_velocity = m.is_some();
        }
        // Re-acquire by distance (locked tracks only): to the predictor's
        // expected position and to the last observation shifted by the
        // gimbal's motion since. The gate widens with every unseen frame.
        if m.is_none() && t.locked && t.lost > 0 {
            let ocr = (t.last_obs[0] + t.obs_shift.0, t.last_obs[1] + t.obs_shift.1);
            let growth = (1.0 + 0.5 * t.lost as f32).min(3.0);
            let gate = (self.cfg.reacquire_gate_widths * t.s[2] * growth).max(24.0);
            let mut best: Option<(usize, f32)> = None;
            for (i, d) in dets.iter().enumerate() {
                if d.score < self.cfg.lock_acquire_confidence || !t.passes_appearance_gate(d, true) {
                    continue;
                }
                let (cx, cy) = d.center();
                let mut dist = (cx - ocr.0).hypot(cy - ocr.1);
                if let Some((ex, ey)) = expected_center {
                    dist = dist.min((cx - ex).hypot(cy - ey));
                }
                if dist <= gate {
                    // Prefer appearance-consistent candidates inside the re-acquire gate.
                    let app_pen = if t.has_target_app && d.has_appearance {
                        (1.0 - appearance_similarity(&t.target_app, &d.appearance)) * gate * 0.5
                    } else {
                        0.0
                    };
                    let cost = dist + app_pen;
                    if best.is_none_or(|(_, b)| cost < b) {
                        best = Some((i, cost));
                    }
                }
            }
            m = best.map(|(i, _)| (i, 0.0));
        }
        let Some((i, _)) = m else {
            t.lost += 1;
            t.hits = 0;
            // damp velocity while unseen
            for v in t.v.iter_mut() {
                *v *= 0.8;
            }
            if !t.locked || t.lost > self.cfg.max_lost_frames {
                let was = t.locked;
                self.track = None;
                return (if was { AssocEvent::Dropped } else { AssocEvent::Idle }, None);
            }
            self.track = Some(t);
            return (AssocEvent::Missing, None);
        };

        let d = &dets[i];
        if d.score >= high {
            t.weak = 0;
        }
        if t.locked && t.weak > self.cfg.low_confidence_grace_frames {
            self.track = None;
            return (AssocEvent::Dropped, None);
        }
        // DAM4SAM clean memory update: update target appearance only when no competing
        // detection overlaps our box (prevents occluder appearance from poisoning memory),
        // and archive non-overlapping peers into the distractor memory ring.
        let crowded = dets.iter().enumerate().any(|(j, other)| {
            j != i && other.score >= self.cfg.confidence_threshold && iou(&other.bbox, &d.bbox) > 0.15
        });
        if d.has_appearance && d.score >= high && !crowded {
            t.update_target_app(&d.appearance);
        }
        for (j, other) in dets.iter().enumerate() {
            if j != i
                && other.has_appearance
                && other.score >= self.cfg.confidence_threshold
                && iou(&other.bbox, &d.bbox) < 0.20
            {
                t.push_distractor(&other.appearance);
            }
        }
        // alpha-beta correction of the box state
        let z = to_cxcywh(&d.bbox);
        let gap = (t.lost + 1) as f32;
        const A: f32 = 0.6;
        const B: f32 = 0.2;
        for k in 0..4 {
            let r = z[k] - t.s[k];
            t.s[k] += A * r;
            t.v[k] += B * r / gap;
        }
        t.last_obs = z;
        t.obs_shift = (0.0, 0.0);
        if t.lost > 0 || reset_velocity {
            // A gap or reversal makes the old image velocity stale.
            t.s = z;
            t.v = [0.0; 4];
        }
        t.hits += 1;
        let was_lost = t.lost > 0;
        t.lost = 0;
        let mut ev = if was_lost { AssocEvent::Recovered } else { AssocEvent::Matched };
        if !t.locked {
            if t.hits >= self.cfg.birth_min_hits && d.score >= self.cfg.lock_acquire_confidence {
                t.locked = true;
                ev = AssocEvent::Acquired;
            } else {
                ev = AssocEvent::Tentative;
            }
        }
        self.track = Some(t);
        (ev, if t.locked { Some(i) } else { None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x: f32, score: f32) -> Detection {
        Detection::new([x, 100.0, x + 80.0, 300.0], score)
    }

    #[test]
    fn needs_two_hits_and_acquire_confidence() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 640.0, 640.0);
        assert_eq!(tr.step(&[det(100.0, 0.6)], (0.0, 0.0)).0, AssocEvent::Idle);
        assert_eq!(tr.step(&[det(100.0, 0.9)], (0.0, 0.0)).0, AssocEvent::Tentative);
        assert_eq!(tr.step(&[det(102.0, 0.9)], (0.0, 0.0)), (AssocEvent::Acquired, Some(0)));
    }

    #[test]
    fn keeps_lock_through_weak_frames_and_short_gaps() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 640.0, 640.0);
        tr.step(&[det(100.0, 0.9)], (0.0, 0.0));
        tr.step(&[det(100.0, 0.9)], (0.0, 0.0));
        // weak but above confidence_threshold keeps the lock (stage 2)
        assert_eq!(tr.step(&[det(101.0, 0.47)], (0.0, 0.0)).0, AssocEvent::Matched);
        assert_eq!(tr.step(&[], (0.0, 0.0)).0, AssocEvent::Missing);
        assert_eq!(tr.step(&[det(103.0, 0.9)], (0.0, 0.0)).0, AssocEvent::Recovered);
        assert!(tr.is_locked());
    }

    #[test]
    fn prefers_locked_subject_over_new_one() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 640.0, 640.0);
        tr.step(&[det(100.0, 0.9)], (0.0, 0.0));
        tr.step(&[det(100.0, 0.9)], (0.0, 0.0));
        let (_, i) = tr.step(&[det(400.0, 0.99), det(104.0, 0.8)], (0.0, 0.0));
        assert_eq!(i, Some(1));
    }

    #[test]
    fn reversal_can_match_the_last_box_without_skipping_a_frame() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 640., 480.);
        for x in [100., 125., 150., 175., 200.] {
            tr.step(&[det(x, 0.9)], (0., 0.));
        }
        // After a reversal the motion forecast misses, but the last box
        // still overlaps. A weak or ambiguous detection must not take over.
        let reverse = det(165., 0.9);
        assert_eq!(tr.clone().step(&[det(165., 0.5)], (0., 0.)).0, AssocEvent::Missing);
        assert_eq!(tr.clone().step(&[reverse, det(160., 0.9)], (0., 0.)).0, AssocEvent::Missing);
        assert_eq!(tr.step(&[reverse], (0., 0.)), (AssocEvent::Matched, Some(0)));
        assert_eq!(tr.predicted_box(), Some(reverse.bbox));
    }

    #[test]
    fn fast_motion_needs_a_nearby_prediction_and_a_strong_match() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 640., 480.);
        for _ in 0..2 {
            tr.step(&[det(100., 0.9)], (0., 0.));
        }
        let candidate = det(155., 0.9);
        let hint = Some(candidate.center());
        assert_eq!(tr.clone().step(&[candidate], (0., 0.)).0, AssocEvent::Missing);
        assert_eq!(tr.clone().step_expected(&[det(155., 0.5)], (0., 0.), hint).0, AssocEvent::Missing);
        let far = det(400., 0.95);
        assert_eq!(tr.clone().step_expected(&[far], (0., 0.), Some(far.center())).0, AssocEvent::Missing);
        assert_eq!(tr.step_expected(&[candidate], (0., 0.), hint), (AssocEvent::Matched, Some(0)));
    }

    #[test]
    fn ego_shift_keeps_match_during_fast_pan() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 640.0, 640.0);
        tr.step(&[det(300.0, 0.9)], (0.0, 0.0));
        tr.step(&[det(300.0, 0.9)], (0.0, 0.0));
        // the gimbal swings: subject jumps 70 px left in the image, no overlap without compensation
        let (ev, i) = tr.step(&[det(230.0, 0.9)], (-70.0, 0.0));
        assert_eq!((ev, i), (AssocEvent::Matched, Some(0)));
    }

    #[test]
    fn drops_after_max_lost() {
        let cfg = AssocConfig { max_lost_frames: 3, ..AssocConfig::default() };
        let mut tr = PrimaryTracker::new(cfg, 640.0, 640.0);
        tr.step(&[det(100.0, 0.9)], (0.0, 0.0));
        tr.step(&[det(100.0, 0.9)], (0.0, 0.0));
        for _ in 0..3 {
            assert_eq!(tr.step(&[], (0.0, 0.0)).0, AssocEvent::Missing);
        }
        assert_eq!(tr.step(&[], (0.0, 0.0)).0, AssocEvent::Dropped);
    }

    #[test]
    fn reacquires_near_predicted_position_after_occlusion() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 1280.0, 720.0);
        tr.step(&[det(300.0, 0.9)], (0.0, 0.0));
        tr.step(&[det(300.0, 0.9)], (0.0, 0.0));
        for _ in 0..15 {
            tr.step(&[], (0.0, 0.0));
        }
        // the subject walked 260 px while hidden: too far from where it was last seen
        let reappear = det(560.0, 0.8);
        let mut no_hint = tr.clone();
        assert_eq!(no_hint.step(&[reappear], (0.0, 0.0)).0, AssocEvent::Missing);
        // the motion predictor expected it there, so it is picked up again
        let (ev, i) = tr.clone().step_expected(&[reappear], (0.0, 0.0), Some((590.0, 200.0)));
        assert_eq!((ev, i), (AssocEvent::Recovered, Some(0)));
        // a stranger far from both is not
        assert_eq!(
            tr.step_expected(&[det(1100.0, 0.95)], (0.0, 0.0), Some((590.0, 200.0))).0,
            AssocEvent::Missing
        );
    }

    #[test]
    fn distance_reacquire_rejects_weak_background_ghosts() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 1280.0, 720.0);
        tr.step(&[det(300.0, 0.9)], (0.0, 0.0));
        tr.step(&[det(300.0, 0.9)], (0.0, 0.0));
        for _ in 0..15 {
            tr.step(&[], (0.0, 0.0));
        }
        // A weak non-overlapping background/barrel ghost (0.57 < lock_acquire_confidence 0.65)
        // inside the wide distance re-acquire gate must not hijack the lock.
        let ghost = det(660.0, 0.57);
        assert_eq!(tr.step_expected(&[ghost], (0.0, 0.0), Some((590.0, 200.0))).0, AssocEvent::Missing);
        // A confident reappearance at the exact same offset still recovers cleanly.
        let real = det(660.0, 0.80);
        assert_eq!(
            tr.step_expected(&[real], (0.0, 0.0), Some((590.0, 200.0))),
            (AssocEvent::Recovered, Some(0))
        );
    }

    fn hist(y_bin: usize, u_bin: usize, v_bin: usize) -> [f32; APPEARANCE_BINS] {
        let mut h = [0.0f32; APPEARANCE_BINS];
        h[y_bin] = 1.0 / 3.0;
        h[8 + u_bin] = 1.0 / 3.0;
        h[16 + v_bin] = 1.0 / 3.0;
        h
    }

    #[test]
    fn distractor_aware_reid_holds_target_through_crossover_and_occlusion() {
        let mut tr = PrimaryTracker::new(AssocConfig::default(), 1280.0, 720.0);
        let target_app = hist(2, 1, 6); // distinct red/dark shirt
        let distractor_app = hist(6, 6, 1); // distinct bright blue shirt

        // Lock onto centered target (x=600) while distractor stands off to the left (x=120).
        for _ in 0..3 {
            let t = det(600.0, 0.92).with_appearance(target_app);
            let d = det(120.0, 0.90).with_appearance(distractor_app);
            let (_, idx) = tr.step(&[t, d], (0.0, 0.0));
            if tr.is_locked() {
                assert_eq!(idx, Some(0));
            }
        }
        assert!(tr.is_locked());

        // Crossover: distractor steps straight into the target's exact predicted box (x=600) while
        // the real target is slightly offset by 22 px (lower raw IoU!). Appearance + distractor
        // veto must refuse the distractor and keep lock on the true target (index 1).
        let distractor_at_pred = det(600.0, 0.95).with_appearance(distractor_app);
        let real_target_offset = det(622.0, 0.88).with_appearance(target_app);
        let (ev, idx) = tr.step(&[distractor_at_pred, real_target_offset], (0.0, 0.0));
        assert_eq!((ev, idx), (AssocEvent::Matched, Some(1)));

        // Full occlusion: target disappears for 10 frames; only the known distractor stands
        // right at the expected re-acquire spot. Distractor memory must NOT hijack the lock.
        for _ in 0..10 {
            tr.step(&[], (0.0, 0.0));
        }
        let distractor_bait = det(640.0, 0.96).with_appearance(distractor_app);
        assert_eq!(
            tr.step_expected(&[distractor_bait], (0.0, 0.0), Some((680.0, 200.0))).0,
            AssocEvent::Missing
        );
        // Real target reappears -> recovers cleanly!
        let target_returns = det(665.0, 0.89).with_appearance(target_app);
        assert_eq!(
            tr.step_expected(&[distractor_bait, target_returns], (0.0, 0.0), Some((680.0, 200.0))),
            (AssocEvent::Recovered, Some(1))
        );
    }
}
