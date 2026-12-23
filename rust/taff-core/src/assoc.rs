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

use crate::types::{iou, Detection};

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
    ) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (i, d) in dets.iter().enumerate() {
            if d.score < min_score || d.score >= max_score {
                continue;
            }
            let o = iou(&d.bbox, reference);
            if o >= self.cfg.match_iou && best.is_none_or(|(_, b)| o > b) {
                best = Some((i, o));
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
                };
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
        // Stage 1: confident detections vs predicted box.
        let mut m = self.best_match(dets, &pred, high, f32::INFINITY);
        let mut reset_velocity = false;
        // Stage 2 (ByteTrack): weak detections, only for an existing lock.
        if m.is_none() && t.locked {
            m = self.best_match(dets, &pred, self.cfg.confidence_threshold.min(high), high);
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
            m = self.best_match(dets, &to_xyxy(&lo), score, f32::INFINITY);
            if let (None, 0, [candidate], Some((x, y))) = (m, t.lost, dets, expected_center) {
                let (cx, cy) = candidate.center();
                if (cx - lo[0]).hypot(cy - lo[1]) <= self.cfg.reacquire_gate_widths * lo[2] {
                    let expected = to_xyxy(&[x, y, t.s[2], t.s[3]]);
                    m = self.best_match(dets, &expected, score, f32::INFINITY);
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
                if d.score < self.cfg.lock_acquire_confidence {
                    continue;
                }
                let (cx, cy) = d.center();
                let mut dist = (cx - ocr.0).hypot(cy - ocr.1);
                if let Some((ex, ey)) = expected_center {
                    dist = dist.min((cx - ex).hypot(cy - ey));
                }
                if dist <= gate && best.is_none_or(|(_, b)| dist < b) {
                    best = Some((i, dist));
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
}
