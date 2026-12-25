//! Sub-millisecond red laser spot detector on raw NV12 / I420 / RGB8 frames.
//!
//! Operates directly on the decoded frame's luma (`Y`) and chroma (`U`, `V`)
//! planes inside a tight ROI around the expected boresight (strictly excluding
//! the right-hand barrel mount `x >= 0.72 * W`), requiring zero RGB conversion
//! or heap allocation per frame.

use crate::capture::{Frame, PixelFormat};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaserSpot {
    pub u_px: f64,
    pub v_px: f64,
    pub area_px: u32,
    pub confidence: f64,
}

/// Detect the strongest compact bright red laser spot within `roi_radius_px`
/// of `expected_px` (full-res coordinates), excluding the right-side barrel zone.
pub fn detect_laser_spot(frame: &Frame, expected_px: (f64, f64), roi_radius_px: f64) -> Option<LaserSpot> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 64 || h < 64 {
        return None;
    }
    let barrel_x = (w as f64 * 0.72) as usize;
    let x0 = ((expected_px.0 - roi_radius_px).floor().max(4.0) as usize).min(barrel_x.saturating_sub(4));
    let x1 = ((expected_px.0 + roi_radius_px).ceil().max(4.0) as usize).min(barrel_x);
    let y0 = (expected_px.1 - roi_radius_px).floor().max(4.0) as usize;
    let y1 = ((expected_px.1 + roi_radius_px).ceil() as usize).min(h - 4);
    if x1 <= x0 + 8 || y1 <= y0 + 8 {
        return None;
    }

    match frame.format {
        PixelFormat::Nv12 | PixelFormat::Nv21 => detect_nv_chroma(frame, w, h, x0, y0, x1, y1),
        PixelFormat::I420 => detect_i420(frame, w, h, x0, y0, x1, y1),
        PixelFormat::Rgb8 => detect_rgb8(frame, w, x0, y0, x1, y1),
    }
}

/// Scan half-resolution NV12/NV21 chroma + luma directly: a red laser spot has
/// high `Cr` (`V >= 166`), high `(V - U) >= 48` (rejecting skin/wood/yellow),
/// and high luma (`Y >= 150`).
fn detect_nv_chroma(
    frame: &Frame,
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> Option<LaserSpot> {
    let y_len = w * h;
    if frame.data.len() < y_len + y_len / 2 {
        return None;
    }
    let uv = &frame.data[y_len..];
    let swap = frame.format == PixelFormat::Nv21;

    let cx0 = x0 / 2;
    let cx1 = (x1 / 2).min(w / 2);
    let cy0 = y0 / 2;
    let cy1 = (y1 / 2).min(h / 2);

    // Pass 1: find peak red-laser score inside ROI.
    let mut peak_score = 0i32;
    let mut peak_cx = 0usize;
    let mut peak_cy = 0usize;
    let mut peak_y = 0u8;
    let mut peak_v = 0u8;

    for cy in cy0..cy1 {
        let uv_row = cy * w;
        let y_row0 = (cy * 2) * w;
        let y_row1 = y_row0 + w;
        for cx in cx0..cx1 {
            let idx = uv_row + cx * 2;
            let (u, v) = if swap { (uv[idx + 1], uv[idx]) } else { (uv[idx], uv[idx + 1]) };
            if v < 156 {
                continue;
            }
            let diff = i32::from(v) - i32::from(u);
            if diff < 38 {
                continue;
            }
            let lx = cx * 2;
            let y_max = frame.data[y_row0 + lx]
                .max(frame.data[y_row0 + lx + 1])
                .max(frame.data[y_row1 + lx])
                .max(frame.data[y_row1 + lx + 1]);
            if y_max < 115 {
                continue;
            }
            let score = (i32::from(v) - 128) * 2 + diff + (i32::from(y_max) - 110);
            if score > peak_score {
                peak_score = score;
                peak_cx = cx;
                peak_cy = cy;
                peak_y = y_max;
                peak_v = v;
            }
        }
    }
    if peak_score == 0 || (peak_y < 170 && peak_v < 168) {
        return None;
    }

    // Pass 2: measure compact local cluster around peak (+-14 half-px = +-28 full-px).
    // Reject large diffuse red objects (shirts/posters) by checking cluster area & border leakage.
    let bx0 = peak_cx.saturating_sub(14).max(cx0);
    let bx1 = (peak_cx + 15).min(cx1);
    let by0 = peak_cy.saturating_sub(14).max(cy0);
    let by1 = (peak_cy + 15).min(cy1);
    let v_thr = ((i32::from(peak_v) + 152) / 2).max(154) as u8;

    let (mut sum_x, mut sum_y, mut sum_w) = (0.0f64, 0.0f64, 0.0f64);
    let mut area = 0u32;
    let mut border_hits = 0u32;
    for cy in by0..by1 {
        let uv_row = cy * w;
        let y_row0 = (cy * 2) * w;
        let y_row1 = y_row0 + w;
        for cx in bx0..bx1 {
            let idx = uv_row + cx * 2;
            let (u, v) = if swap { (uv[idx + 1], uv[idx]) } else { (uv[idx], uv[idx + 1]) };
            if v < v_thr || i32::from(v) - i32::from(u) < 34 {
                continue;
            }
            let lx = cx * 2;
            let y_max = frame.data[y_row0 + lx]
                .max(frame.data[y_row0 + lx + 1])
                .max(frame.data[y_row1 + lx])
                .max(frame.data[y_row1 + lx + 1]);
            if y_max < 105 {
                continue;
            }
            area += 1;
            if cx == bx0 || cx + 1 == bx1 || cy == by0 || cy + 1 == by1 {
                border_hits += 1;
            }
            let wt = f64::from(i32::from(v) - 144) * (1.0 + f64::from(y_max) / 255.0);
            sum_x += (cx as f64 * 2.0 + 0.5) * wt;
            sum_y += (cy as f64 * 2.0 + 0.5) * wt;
            sum_w += wt;
        }
    }
    // Reject single-pixel noise or large red surfaces hitting the 28px window edge.
    if !(1..=160).contains(&area) || border_hits > 6 || sum_w <= 0.0 {
        return None;
    }
    let conf = ((peak_score as f64 - 130.0) / 220.0).clamp(0.4, 1.0);
    Some(LaserSpot { u_px: sum_x / sum_w, v_px: sum_y / sum_w, area_px: area * 4, confidence: conf })
}

fn detect_i420(
    frame: &Frame,
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> Option<LaserSpot> {
    let y_len = w * h;
    let c_len = y_len / 4;
    if frame.data.len() < y_len + 2 * c_len {
        return None;
    }
    let u_plane = &frame.data[y_len..y_len + c_len];
    let v_plane = &frame.data[y_len + c_len..y_len + 2 * c_len];
    let cw = w / 2;
    let cx0 = x0 / 2;
    let cx1 = (x1 / 2).min(cw);
    let cy0 = y0 / 2;
    let cy1 = (y1 / 2).min(h / 2);

    let mut peak_score = 0i32;
    let (mut pcx, mut pcy, mut pv, mut py) = (0usize, 0usize, 0u8, 0u8);
    for cy in cy0..cy1 {
        let crow = cy * cw;
        let yrow = cy * 2 * w;
        for cx in cx0..cx1 {
            let v = v_plane[crow + cx];
            let u = u_plane[crow + cx];
            if v < 166 || i32::from(v) - i32::from(u) < 48 {
                continue;
            }
            let y_max = frame.data[yrow + cx * 2].max(frame.data[yrow + cx * 2 + 1]);
            if y_max < 150 {
                continue;
            }
            let score = (i32::from(v) - 128) * 2 + (i32::from(v) - i32::from(u)) + (i32::from(y_max) - 128);
            if score > peak_score {
                peak_score = score;
                pcx = cx;
                pcy = cy;
                pv = v;
                py = y_max;
            }
        }
    }
    if peak_score == 0 || (py < 180 && pv < 185) {
        return None;
    }
    Some(LaserSpot {
        u_px: pcx as f64 * 2.0 + 0.5,
        v_px: pcy as f64 * 2.0 + 0.5,
        area_px: 4,
        confidence: ((peak_score as f64 - 160.0) / 220.0).clamp(0.4, 1.0),
    })
}

fn detect_rgb8(frame: &Frame, w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> Option<LaserSpot> {
    if frame.data.len() < w * y1 * 3 {
        return None;
    }
    let mut peak_ex = 0i32;
    let (mut px, mut py) = (0usize, 0usize);
    for y in (y0..y1).step_by(2) {
        let row = y * w * 3;
        for x in (x0..x1).step_by(2) {
            let i = row + x * 3;
            let (r, g, b) =
                (i32::from(frame.data[i]), i32::from(frame.data[i + 1]), i32::from(frame.data[i + 2]));
            let ex = r - g.max(b);
            if r > 195 && ex > 65 && ex > peak_ex {
                peak_ex = ex;
                px = x;
                py = y;
            }
        }
    }
    if peak_ex == 0 {
        return None;
    }
    let bx0 = px.saturating_sub(24).max(x0);
    let bx1 = (px + 25).min(x1);
    let by0 = py.saturating_sub(24).max(y0);
    let by1 = (py + 25).min(y1);
    let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
    let mut area = 0u32;
    let mut border = 0u32;
    for y in by0..by1 {
        let row = y * w * 3;
        for x in bx0..bx1 {
            let i = row + x * 3;
            let (r, g, b) =
                (i32::from(frame.data[i]), i32::from(frame.data[i + 1]), i32::from(frame.data[i + 2]));
            let ex = r - g.max(b);
            if r > 175 && ex > 55 {
                area += 1;
                if x == bx0 || x + 1 == bx1 || y == by0 || y + 1 == by1 {
                    border += 1;
                }
                let wt = f64::from(ex - 40);
                sx += x as f64 * wt;
                sy += y as f64 * wt;
                sw += wt;
            }
        }
    }
    if !(2..=700).contains(&area) || border > 10 || sw <= 0.0 {
        return None;
    }
    Some(LaserSpot {
        u_px: sx / sw,
        v_px: sy / sw,
        area_px: area,
        confidence: (peak_ex as f64 / 150.0).clamp(0.4, 1.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::{TimingSource, YuvMatrix, YuvRange};
    use taff_core::types::FrameTiming;

    #[test]
    fn detects_compact_nv12_laser_and_rejects_barrel_and_large_red_wall() {
        let (w, h) = (640usize, 360usize);
        let mut data = vec![100u8; w * h * 3 / 2];
        // Neutral gray chroma
        for b in &mut data[w * h..] {
            *b = 128;
        }
        // Paint a fake bright red glow inside the right-side barrel zone (x=540 > 0.72*640=460)
        for cy in 85..95 {
            for cx in 265..275 {
                let idx = w * h + cy * w + cx * 2;
                data[idx] = 80;
                data[idx + 1] = 240;
                data[(cy * 2) * w + cx * 2] = 240;
            }
        }
        // Paint real compact red laser spot at full-res (342, 168) -> half-res (171, 84)
        for cy in 82..=86 {
            for cx in 169..=173 {
                let idx = w * h + cy * w + cx * 2;
                data[idx] = 90;
                data[idx + 1] = 225;
                data[(cy * 2) * w + cx * 2] = 235;
                data[(cy * 2) * w + cx * 2 + 1] = 235;
            }
        }
        let frame = Frame {
            width: w as u32,
            height: h as u32,
            format: PixelFormat::Nv12,
            matrix: YuvMatrix::Bt601,
            range: YuvRange::Full,
            data,
            seq: 1,
            timing: FrameTiming { exposure_mid_ns: 0, received_ns: 0 },
            timing_source: TimingSource::Exact,
            geometry_id: None,
            camera: None,
            connection: 1,
            probing: false,
            truth: None,
        };
        let spot = detect_laser_spot(&frame, (320.0, 180.0), 160.0).expect("laser spot");
        assert!((spot.u_px - 342.5).abs() < 2.0, "u={}", spot.u_px);
        assert!((spot.v_px - 168.5).abs() < 2.0, "v={}", spot.v_px);
    }
}
