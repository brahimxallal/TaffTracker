//! Fast, zero-dependency static-background optical flow on raw decoded frames.
//!
//! Downsamples the luma plane by 4x (e.g. 1280x720 -> 320x180) into reusable
//! buffers (~0.08 ms), tracks up to 12 high-texture static-background patches
//! (strictly masking the tracked subject box and the right-hand barrel mount),
//! and returns consensus camera rotation `BackgroundMotion` in nominal pinhole
//! radians so `OnlineMountCal` can learn any phone's roll, HFOV/VFOV, and
//! physical end-stops online without a laser or checkerboard.

use taff_core::autocal::BackgroundMotion;
use taff_core::camera::CameraModel;

use crate::capture::{Frame, PixelFormat};

const DS: usize = 4; // 4x downsample (1280x720 -> 320x180)
const HALF_PATCH: isize = 5; // 11x11 patch in downsampled pixels (44x44 full px)
const SEARCH_R: isize = 10; // +-10 downsampled px = +-40 full px per frame

pub struct BgFlowEstimator {
    sw: usize,
    sh: usize,
    prev_y: Vec<u8>,
    curr_y: Vec<u8>,
    prev_t_ns: Option<i64>,
    prev_conn: u32,
}

impl Default for BgFlowEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl BgFlowEstimator {
    pub fn new() -> Self {
        Self { sw: 0, sh: 0, prev_y: Vec::new(), curr_y: Vec::new(), prev_t_ns: None, prev_conn: 0 }
    }

    pub fn reset(&mut self) {
        self.prev_t_ns = None;
    }

    /// Extract 4x-downsampled luma into `self.curr_y` and estimate static background
    /// rotation against the previous frame, masking out `subject_box` (full-res `[x1,y1,x2,y2]`).
    pub fn update(
        &mut self,
        frame: &Frame,
        cam: &CameraModel,
        subject_box: Option<[f32; 4]>,
    ) -> Option<BackgroundMotion> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let sw = w / DS;
        let sh = h / DS;
        if sw < 40 || sh < 30 {
            return None;
        }
        if sw != self.sw || sh != self.sh || frame.connection != self.prev_conn {
            self.sw = sw;
            self.sh = sh;
            self.prev_y.resize(sw * sh, 0);
            self.curr_y.resize(sw * sh, 0);
            self.prev_t_ns = None;
            self.prev_conn = frame.connection;
        }
        if !downsample_luma(frame, sw, sh, &mut self.curr_y) {
            return None;
        }
        let t_curr = frame.timing.exposure_mid_ns;
        let result = if let Some(t_prev) = self.prev_t_ns {
            let dt_s = (t_curr - t_prev) as f64 * 1e-9;
            if dt_s > 0.004 && dt_s < 0.15 {
                self.estimate_shift(t_prev, t_curr, cam, subject_box)
            } else {
                None
            }
        } else {
            None
        };
        std::mem::swap(&mut self.prev_y, &mut self.curr_y);
        self.prev_t_ns = Some(t_curr);
        result
    }

    fn estimate_shift(
        &self,
        t_prev_ns: i64,
        t_curr_ns: i64,
        cam: &CameraModel,
        subject_box: Option<[f32; 4]>,
    ) -> Option<BackgroundMotion> {
        let sw = self.sw as isize;
        let sh = self.sh as isize;
        let margin = HALF_PATCH + SEARCH_R + 2;
        if sw <= 2 * margin + 4 || sh <= 2 * margin + 4 {
            return None;
        }
        // Exclude right-hand barrel/mount zone (x >= 0.70 W).
        let max_valid_x = ((self.sw as f32 * 0.70) as isize).min(sw - margin);

        // Expand subject box by 25% margin in downsampled coords.
        let excl = subject_box.map(|[x1, y1, x2, y2]| {
            let bw = (x2 - x1).max(20.0);
            let bh = (y2 - y1).max(20.0);
            (
                ((x1 - 0.25 * bw) / DS as f32) as isize,
                ((y1 - 0.25 * bh) / DS as f32) as isize,
                ((x2 + 0.25 * bw) / DS as f32) as isize,
                ((y2 + 0.25 * bh) / DS as f32) as isize,
            )
        });

        // 6x4 candidate static background grid (keeps >=6 unmasked patches even with close subject)
        let mut dxs = [0.0f64; 24];
        let mut dys = [0.0f64; 24];
        let mut n = 0usize;

        let cols = 6isize;
        let rows = 4isize;
        let x_span = (max_valid_x - margin).max(1);
        let y_span = (sh - 2 * margin).max(1);

        for r in 0..rows {
            for c in 0..cols {
                if n >= dxs.len() {
                    break;
                }
                let cx = margin + (x_span * (2 * c + 1)) / (2 * cols);
                let cy = margin + (y_span * (2 * r + 1)) / (2 * rows);
                if cx + HALF_PATCH + SEARCH_R >= sw || cy + HALF_PATCH + SEARCH_R >= sh {
                    continue;
                }
                if let Some((ex1, ey1, ex2, ey2)) = excl {
                    if cx >= ex1 && cx <= ex2 && cy >= ey1 && cy <= ey2 {
                        continue;
                    }
                }
                // Pick the strongest corner/edge pixel inside a small 9x9 local search around (cx, cy).
                let (px, py, grad) = best_textured_center(&self.prev_y, self.sw, cx, cy, 4);
                if grad < 8 {
                    continue;
                }
                if px < margin || px >= max_valid_x || py < margin || py >= sh - margin {
                    continue;
                }
                if let Some((dx, dy)) = match_patch(&self.prev_y, &self.curr_y, self.sw, px, py) {
                    dxs[n] = dx;
                    dys[n] = dy;
                    n += 1;
                }
            }
        }
        if n < 4 {
            return None;
        }

        let med_x = median(&mut dxs[..n]);
        let med_y = median(&mut dys[..n]);
        // Recompute mean of tight inliers (within 1.0 downsampled px = 4 full px).
        let (mut sx, mut sy, mut inl) = (0.0, 0.0, 0u32);
        for i in 0..n {
            if (dxs[i] - med_x).abs() <= 1.0 && (dys[i] - med_y).abs() <= 1.0 {
                sx += dxs[i];
                sy += dys[i];
                inl += 1;
            }
        }
        if inl < 4 {
            return None;
        }
        let du_full = (sx / f64::from(inl)) * DS as f64;
        let dv_full = (sy / f64::from(inl)) * DS as f64;
        // Convert pixel shift of static background into nominal camera rotation:
        // pixel_to_angle(cx + du, cy + dv) - pixel_to_angle(cx, cy) = d_cam;
        // camera rotated opposite to background shift -> rot = -d_cam.
        let cx = cam.width * 0.5;
        let cy = cam.height * 0.5;
        let (p0, t0) = cam.pixel_to_angle(cx, cy);
        let (p1, t1) = cam.pixel_to_angle(cx + du_full, cy + dv_full);
        let rot_pan_rad = -(p1 - p0);
        let rot_tilt_rad = -(t1 - t0);
        let quality = (f64::from(inl) / (n as f64).max(1.0)).clamp(0.0, 1.0);
        Some(BackgroundMotion { t_prev_ns, t_curr_ns, rot_pan_rad, rot_tilt_rad, inliers: inl, quality })
    }
}

fn downsample_luma(frame: &Frame, sw: usize, sh: usize, out: &mut [u8]) -> bool {
    let w = frame.width as usize;
    let h = frame.height as usize;
    match frame.format {
        PixelFormat::Nv12 | PixelFormat::Nv21 | PixelFormat::I420 => {
            if frame.data.len() < w * h {
                return false;
            }
            for sy in 0..sh {
                let r0 = sy * DS * w;
                let r1 = (sy * DS + 2) * w;
                let dst_row = sy * sw;
                for sx in 0..sw {
                    let x0 = sx * DS;
                    let x1 = x0 + 2;
                    let sum = u16::from(frame.data[r0 + x0])
                        + u16::from(frame.data[r0 + x1])
                        + u16::from(frame.data[r1 + x0])
                        + u16::from(frame.data[r1 + x1]);
                    out[dst_row + sx] = (sum >> 2) as u8;
                }
            }
            true
        }
        PixelFormat::Rgb8 => {
            if frame.data.len() < w * h * 3 {
                return false;
            }
            for sy in 0..sh {
                let row = sy * DS * w * 3;
                let dst_row = sy * sw;
                for sx in 0..sw {
                    let i = row + sx * DS * 3;
                    let y = (u16::from(frame.data[i]) * 77
                        + u16::from(frame.data[i + 1]) * 150
                        + u16::from(frame.data[i + 2]) * 29)
                        >> 8;
                    out[dst_row + sx] = y as u8;
                }
            }
            true
        }
    }
}

fn best_textured_center(img: &[u8], sw: usize, cx: isize, cy: isize, rad: isize) -> (isize, isize, i32) {
    let mut best = (cx, cy, 0i32);
    for dy in (-rad..=rad).step_by(2) {
        let y = (cy + dy) as usize;
        for dx in (-rad..=rad).step_by(2) {
            let x = (cx + dx) as usize;
            let gx = (i32::from(img[y * sw + x + 1]) - i32::from(img[y * sw + x - 1])).abs();
            let gy = (i32::from(img[(y + 1) * sw + x]) - i32::from(img[(y - 1) * sw + x])).abs();
            let g = gx.max(gy) + gx.min(gy) / 2; // tracks door frames/wall edges as well as 2D corners
            if g > best.2 {
                best = (cx + dx, cy + dy, g);
            }
        }
    }
    best
}

fn patch_sad(prev: &[u8], curr: &[u8], sw: usize, px: isize, py: isize, dx: isize, dy: isize) -> u32 {
    let mut sad = 0u32;
    for oy in (-HALF_PATCH..=HALF_PATCH).step_by(2) {
        let r_prev = ((py + oy) as usize) * sw;
        let r_curr = ((py + oy + dy) as usize) * sw;
        for ox in (-HALF_PATCH..=HALF_PATCH).step_by(2) {
            let a = prev[r_prev + (px + ox) as usize];
            let b = curr[r_curr + (px + ox + dx) as usize];
            sad += u32::from(a.abs_diff(b));
        }
    }
    sad
}

/// Coarse-to-fine SAD match with parabolic sub-pixel refinement and uniqueness check.
fn match_patch(prev: &[u8], curr: &[u8], sw: usize, px: isize, py: isize) -> Option<(f64, f64)> {
    // 1. Coarse step-2 search across [-SEARCH_R, +SEARCH_R]
    let mut best_c = (0isize, 0isize, u32::MAX);
    for dy in (-SEARCH_R..=SEARCH_R).step_by(2) {
        for dx in (-SEARCH_R..=SEARCH_R).step_by(2) {
            let s = patch_sad(prev, curr, sw, px, py, dx, dy);
            if s < best_c.2 {
                best_c = (dx, dy, s);
            }
        }
    }
    // Check uniqueness only against distant candidates (>2 downsampled px away) so
    // smooth room edges adjacent to the true minimum are not falsely rejected.
    let mut far_second = u32::MAX;
    for dy in (-SEARCH_R..=SEARCH_R).step_by(2) {
        for dx in (-SEARCH_R..=SEARCH_R).step_by(2) {
            if (dx - best_c.0).abs() <= 2 && (dy - best_c.1).abs() <= 2 {
                continue;
            }
            let s = patch_sad(prev, curr, sw, px, py, dx, dy);
            if s < far_second {
                far_second = s;
            }
        }
    }
    // 2. Fine 1-pixel refinement around coarse minimum
    let (mut bx, mut by, mut bs) = (best_c.0, best_c.1, u32::MAX);
    for dy in (best_c.1 - 1).max(-SEARCH_R)..=(best_c.1 + 1).min(SEARCH_R) {
        for dx in (best_c.0 - 1).max(-SEARCH_R)..=(best_c.0 + 1).min(SEARCH_R) {
            let s = patch_sad(prev, curr, sw, px, py, dx, dy);
            if s < bs {
                bs = s;
                bx = dx;
                by = dy;
            }
        }
    }
    // Reject flat / periodic / occluded patches.
    if bs > 36 * 22 || (far_second < u32::MAX && bs * 10 > far_second * 8 && far_second > 120) {
        return None;
    }
    // 3. Parabolic sub-pixel interpolation
    let sub = |s_m: u32, s_0: u32, s_p: u32| -> f64 {
        let denom = (s_m as f64 - 2.0 * s_0 as f64 + s_p as f64).abs();
        if denom < 1.0 {
            0.0
        } else {
            (0.5 * (s_m as f64 - s_p as f64) / denom).clamp(-0.5, 0.5)
        }
    };
    let fx = if bx > -SEARCH_R && bx < SEARCH_R {
        sub(patch_sad(prev, curr, sw, px, py, bx - 1, by), bs, patch_sad(prev, curr, sw, px, py, bx + 1, by))
    } else {
        0.0
    };
    let fy = if by > -SEARCH_R && by < SEARCH_R {
        sub(patch_sad(prev, curr, sw, px, py, bx, by - 1), bs, patch_sad(prev, curr, sw, px, py, bx, by + 1))
    } else {
        0.0
    };
    Some((bx as f64 + fx, by as f64 + fy))
}

fn median(slice: &mut [f64]) -> f64 {
    slice.sort_by(|a, b| a.total_cmp(b));
    let m = slice.len() / 2;
    if slice.len() % 2 == 1 {
        slice[m]
    } else {
        0.5 * (slice[m - 1] + slice[m])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::{TimingSource, YuvMatrix, YuvRange};
    use taff_core::types::FrameTiming;

    fn synthetic_nv12(w: u32, h: u32, shift_x: i32, shift_y: i32, t_ns: i64) -> Frame {
        let mut data = vec![128u8; (w * h * 3 / 2) as usize];
        // Non-repeating multi-scale room-like background texture (hash + smooth gradients)
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let sx = (x - shift_x).div_euclid(12) as u32;
                let sy = (y - shift_y).div_euclid(12) as u32;
                let hval = sx.wrapping_mul(374_761_393).wrapping_add(sy.wrapping_mul(668_265_263))
                    ^ (sx.wrapping_mul(1_274_126_177));
                let v = ((hval >> 16) & 0x7F) as i32 + (((x - shift_x) + (y - shift_y)) & 0x3F) + 25;
                data[(y as u32 * w + x as u32) as usize] = v.clamp(0, 255) as u8;
            }
        }
        Frame {
            width: w,
            height: h,
            format: PixelFormat::Nv12,
            matrix: YuvMatrix::Bt709,
            range: YuvRange::Limited,
            data,
            seq: 1,
            timing: FrameTiming { exposure_mid_ns: t_ns, received_ns: t_ns },
            timing_source: TimingSource::Exact,
            geometry_id: None,
            camera: None,
            connection: 1,
            probing: false,
            truth: None,
        }
    }

    #[test]
    fn bg_flow_measures_subpixel_shift_and_ignores_masked_person() {
        let cam = CameraModel::from_hfov(1280, 720, 68.2);
        let mut est = BgFlowEstimator::new();
        let f0 = synthetic_nv12(1280, 720, 0, 0, 1_000_000_000);
        let f1 = synthetic_nv12(1280, 720, -24, 12, 1_033_000_000);
        assert!(est.update(&f0, &cam, Some([500.0, 200.0, 760.0, 680.0])).is_none());
        let bg = est.update(&f1, &cam, Some([500.0, 200.0, 760.0, 680.0])).expect("flow");
        // Background shifted -24 px right -> camera panned +24 px right (~+1.45 deg)
        let (p0, t0) = cam.pixel_to_angle(640.0, 360.0);
        let (p1, t1) = cam.pixel_to_angle(640.0 - 24.0, 360.0 + 12.0);
        let exp_p = -(p1 - p0).to_degrees();
        let exp_t = -(t1 - t0).to_degrees();
        assert!(
            (bg.rot_pan_rad.to_degrees() - exp_p).abs() < 0.25,
            "pan: {:.2} vs {:.2}",
            bg.rot_pan_rad.to_degrees(),
            exp_p
        );
        assert!(
            (bg.rot_tilt_rad.to_degrees() - exp_t).abs() < 0.25,
            "tilt: {:.2} vs {:.2}",
            bg.rot_tilt_rad.to_degrees(),
            exp_t
        );
        assert!(bg.inliers >= 6);
    }
}
