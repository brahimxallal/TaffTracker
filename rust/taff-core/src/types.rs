//! Plain-data types passed between pipeline stages. All fixed-size.

pub const MAX_KEYPOINTS: usize = 32;
pub const MAX_DETECTIONS: usize = 32;
/// Fixed-size L1-normalized appearance histogram (8 Y + 8 U + 8 V bins, zero heap alloc).
pub const APPEARANCE_BINS: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// x1, y1, x2, y2 in source-frame pixels.
    pub bbox: [f32; 4],
    pub score: f32,
    pub class_id: u16,
    pub keypoints: [[f32; 3]; MAX_KEYPOINTS],
    pub num_keypoints: usize,
    /// Optional L1-normalized 24-bin YUV color histogram of the interior target box.
    pub appearance: [f32; APPEARANCE_BINS],
    pub has_appearance: bool,
}

impl Detection {
    pub fn new(bbox: [f32; 4], score: f32) -> Self {
        Self {
            bbox,
            score,
            class_id: 0,
            keypoints: [[0.0; 3]; MAX_KEYPOINTS],
            num_keypoints: 0,
            appearance: [0.0; APPEARANCE_BINS],
            has_appearance: false,
        }
    }

    pub fn with_class(mut self, class_id: u16) -> Self {
        self.class_id = class_id;
        self
    }

    pub fn with_appearance(mut self, appearance: [f32; APPEARANCE_BINS]) -> Self {
        self.appearance = appearance;
        self.has_appearance = true;
        self
    }

    #[inline]
    pub fn area(&self) -> f32 {
        let [x1, y1, x2, y2] = self.bbox;
        (x2 - x1).max(0.0) * (y2 - y1).max(0.0)
    }

    #[inline]
    pub fn center(&self) -> (f32, f32) {
        let [x1, y1, x2, y2] = self.bbox;
        (0.5 * (x1 + x2), 0.5 * (y1 + y2))
    }
}

/// Fixed-capacity detection list (no heap in the hot path).
#[derive(Clone, Debug)]
pub struct Detections {
    items: [Detection; MAX_DETECTIONS],
    len: usize,
}

impl Default for Detections {
    fn default() -> Self {
        Self { items: [Detection::new([0.0; 4], 0.0); MAX_DETECTIONS], len: 0 }
    }
}

impl Detections {
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Returns false (and drops the detection) when full.
    pub fn push(&mut self, d: Detection) -> bool {
        if self.len == MAX_DETECTIONS {
            return false;
        }
        self.items[self.len] = d;
        self.len += 1;
        true
    }

    pub fn as_slice(&self) -> &[Detection] {
        &self.items[..self.len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [Detection] {
        &mut self.items[..self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn truncate(&mut self, n: usize) {
        self.len = self.len.min(n);
    }

    pub fn retain(&mut self, mut keep: impl FnMut(&Detection) -> bool) {
        let mut w = 0;
        for r in 0..self.len {
            if keep(&self.items[r]) {
                self.items[w] = self.items[r];
                w += 1;
            }
        }
        self.len = w;
    }
}

/// Timing for one frame, in host monotonic nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct FrameTiming {
    /// Middle of the exposure, mapped onto the host clock. This is the time the
    /// measurement describes and the anchor for every prediction.
    pub exposure_mid_ns: i64,
    /// When the host finished receiving the frame.
    pub received_ns: i64,
}

#[inline]
pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let aa = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ab = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let u = aa + ab - inter;
    if u <= 0.0 {
        0.0
    } else {
        inter / u
    }
}

/// Bhattacharyya similarity in `[0, 1]` between two L1-normalized `APPEARANCE_BINS` histograms.
/// Works cleanly across 3 equal-weight channels (sum = 1.0 total across all 24 bins).
#[inline]
pub fn appearance_similarity(a: &[f32; APPEARANCE_BINS], b: &[f32; APPEARANCE_BINS]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..APPEARANCE_BINS {
        let p = a[i];
        let q = b[i];
        if p > 0.0 && q > 0.0 {
            sum += (p * q).sqrt();
        }
    }
    sum.clamp(0.0, 1.0)
}
