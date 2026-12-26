//! Zero-allocation, zero-VRAM 24-bin YUV color appearance signature extractor for
//! DAM4SAM-inspired distractor-aware Re-ID (`taff_core::assoc::PrimaryTracker`).
//!
//! Samples an 8x8 interior grid inside the center 55% of each detection box (avoiding
//! background bleed at box corners) directly from native NV12 / I420 / NV21 / RGB8
//! planes in ~8 us per detection.

use taff_core::types::{Detections, APPEARANCE_BINS};

use crate::capture::{Frame, PixelFormat};

/// Populate `d.appearance` (L1-normalized 8-Y + 8-U + 8-V histogram, total sum = 1.0)
/// for every detection in `dets` using `frame`. Skips gracefully if `frame.data` is empty.
pub fn stamp_appearances(frame: &Frame, dets: &mut Detections) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 8 || h < 8 || frame.data.is_empty() || dets.is_empty() {
        return;
    }
    let need = match frame.format {
        PixelFormat::Rgb8 => w.saturating_mul(h).saturating_mul(3),
        _ => {
            if w % 2 != 0 || h % 2 != 0 {
                return;
            }
            w.saturating_mul(h).saturating_mul(3) / 2
        }
    };
    if frame.data.len() < need {
        return;
    }

    for d in dets.as_mut_slice() {
        let [x1, y1, x2, y2] = d.bbox;
        let bw = x2 - x1;
        let bh = y2 - y1;
        if bw < 6.0 || bh < 6.0 || !bw.is_finite() || !bh.is_finite() {
            continue;
        }
        // Sample center 55% interior box so background margins never dilute object color.
        let ix1 = (x1 + 0.225 * bw).clamp(0.0, (w - 1) as f32);
        let ix2 = (x2 - 0.225 * bw).clamp(ix1, (w - 1) as f32);
        let iy1 = (y1 + 0.225 * bh).clamp(0.0, (h - 1) as f32);
        let iy2 = (y2 - 0.225 * bh).clamp(iy1, (h - 1) as f32);

        let mut counts = [0u32; APPEARANCE_BINS];
        let mut total = 0u32;
        const GRID: usize = 8;
        let dx = (ix2 - ix1) / GRID as f32;
        let dy = (iy2 - iy1) / GRID as f32;

        for gy in 0..GRID {
            let py = ((iy1 + (gy as f32 + 0.5) * dy) as usize).min(h - 1);
            for gx in 0..GRID {
                let px = ((ix1 + (gx as f32 + 0.5) * dx) as usize).min(w - 1);
                let (y, u, v) = sample_yuv(frame, w, h, px, py);
                counts[(y >> 5) as usize] += 1;
                counts[8 + (u >> 5) as usize] += 1;
                counts[16 + (v >> 5) as usize] += 1;
                total += 1;
            }
        }
        if total > 0 {
            let inv = 1.0 / (3.0 * total as f32);
            for (dst, &cnt) in d.appearance.iter_mut().zip(counts.iter()) {
                *dst = cnt as f32 * inv;
            }
            d.has_appearance = true;
        }
    }
}

#[inline(always)]
fn sample_yuv(frame: &Frame, w: usize, h: usize, x: usize, y: usize) -> (u8, u8, u8) {
    match frame.format {
        PixelFormat::Rgb8 => {
            let i = (y * w + x) * 3;
            let (r, g, b) =
                (i32::from(frame.data[i]), i32::from(frame.data[i + 1]), i32::from(frame.data[i + 2]));
            let luma = ((77 * r + 150 * g + 29 * b) >> 8).clamp(0, 255) as u8;
            let u = (((-43 * r - 85 * g + 128 * b) >> 8) + 128).clamp(0, 255) as u8;
            let v = (((128 * r - 107 * g - 21 * b) >> 8) + 128).clamp(0, 255) as u8;
            (luma, u, v)
        }
        PixelFormat::I420 => {
            let y_val = frame.data[y * w + x];
            let cw = w / 2;
            let c_off = (y / 2) * cw + (x / 2);
            let u_base = w * h;
            let v_base = u_base + cw * (h / 2);
            (y_val, frame.data[u_base + c_off], frame.data[v_base + c_off])
        }
        PixelFormat::Nv12 => {
            let y_val = frame.data[y * w + x];
            let uv = w * h + (y / 2) * w + (x & !1);
            (y_val, frame.data[uv], frame.data[uv + 1])
        }
        PixelFormat::Nv21 => {
            let y_val = frame.data[y * w + x];
            let vu = w * h + (y / 2) * w + (x & !1);
            (y_val, frame.data[vu + 1], frame.data[vu])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use taff_core::types::{appearance_similarity, Detection};

    fn solid_rgb(w: u32, h: u32, left: [u8; 3], right: [u8; 3]) -> Frame {
        let mut f = Frame::empty();
        (f.width, f.height, f.format) = (w, h, PixelFormat::Rgb8);
        f.data = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..h {
            for x in 0..w {
                let c = if x < w / 2 { left } else { right };
                f.data.extend_from_slice(&c);
            }
        }
        f
    }

    #[test]
    fn stamps_distinct_normalized_histograms_for_different_colored_objects() {
        let f = solid_rgb(160, 120, [220, 30, 30], [30, 90, 230]);
        let mut dets = Detections::default();
        dets.push(Detection::new([10.0, 20.0, 70.0, 100.0], 0.9));
        dets.push(Detection::new([90.0, 20.0, 150.0, 100.0], 0.9));
        stamp_appearances(&f, &mut dets);

        let a = &dets.as_slice()[0];
        let b = &dets.as_slice()[1];
        assert!(a.has_appearance && b.has_appearance);
        let sum_a: f32 = a.appearance.iter().sum();
        assert!((sum_a - 1.0).abs() < 1e-4, "L1 sum={sum_a}");
        let sim_self = appearance_similarity(&a.appearance, &a.appearance);
        let sim_diff = appearance_similarity(&a.appearance, &b.appearance);
        assert!(sim_self > 0.99);
        assert!(sim_diff < 0.35, "red vs blue similarity should be low, got {sim_diff}");
    }
}
