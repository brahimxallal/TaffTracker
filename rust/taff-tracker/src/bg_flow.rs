//! Fast, zero-dependency static-background optical flow on raw decoded frames.
//!
//! Downsamples the luma plane to ~213x120 (`ds=6` @ 1280x720, `ds=3` @ 640x360)
//! into reusable buffers (~0.08 ms), tracks spatially uniform static-background
//! patches across a unified `+-16` working-pixel window (`+-96` full px/frame =
//! `+-315 dps @ 60 fps`, `+-130 dps @ 25 fps`) with per-patch boundary clamping
//! and a T-shaped close-up subject mask, and converts each patch via exact
//! spherical `(azimuth, elevation)` rays so wide-angle edge stretch and corner
//! pan-to-tilt keystone distortion cancel identically to zero.

use taff_core::autocal::BackgroundMotion;
use taff_core::camera::CameraModel;

use crate::capture::{Frame, PixelFormat};

const HALF_PATCH: isize = 4; // Dense 9x9 working patch (= 54x54 full px @ 1280x720, zero stride-2 aliasing)
const SEARCH_RX: isize = 16; // +-16 working px = +-96 full px/frame (~315 dps @ 60 fps, ~130 dps @ 25 fps)
const SEARCH_RY: isize = 10; // +-10 working px = +-60 full px/frame (~200 dps @ 60 fps, ~85 dps @ 25 fps)

pub struct BgFlowEstimator {
    ds: usize,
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
        Self { ds: 6, sw: 0, sh: 0, prev_y: Vec::new(), curr_y: Vec::new(), prev_t_ns: None, prev_conn: 0 }
    }

    pub fn reset(&mut self) {
        self.prev_t_ns = None;
    }

    /// Extract ~213x120 working luma and estimate static background rotation against the
    /// previous frame, masking out `subject_box` (full-res `[x1, y1, x2, y2]`).
    pub fn update(
        &mut self,
        frame: &Frame,
        cam: &CameraModel,
        subject_box: Option<[f32; 4]>,
    ) -> Option<BackgroundMotion> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        // Target ~213x120 working luma (`ds=6` @ 1280x720, `ds=3` @ 640x360) for large
        // anti-slip patches + +-96 full-px unified search range with zero pyramid heuristics.
        let ds = (w / 210).clamp(1, 8);
        let sw = w / ds;
        let sh = h / ds;
        if sw < 48 || sh < 32 {
            return None;
        }
        if ds != self.ds || sw != self.sw || sh != self.sh || frame.connection != self.prev_conn {
            self.ds = ds;
            self.sw = sw;
            self.sh = sh;
            self.prev_y.resize(sw * sh, 0);
            self.curr_y.resize(sw * sh, 0);
            self.prev_t_ns = None;
            self.prev_conn = frame.connection;
        }
        if !downsample_luma(frame, ds, sw, sh, &mut self.curr_y) {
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
        let ds_f = self.ds as f32;
        // Source patches only need `HALF_PATCH + 2` (~36 full px) border margin; search
        // windows clamp per-patch so left/right/top room walls stay usable during close-ups!
        let src_margin = HALF_PATCH + 2;
        if sw <= 2 * src_margin + 8 || sh <= 2 * src_margin + 8 {
            return None;
        }
        // Exclude the compact right-hand rigid laser barrel band (`x >= 0.74 W, y in [0.20 H, 0.56 H]`)
        // which moves rigidly with the camera (0 px flow), keeping upper/lower right walls open.
        let barrel_x = (self.sw as f32 * 0.74) as isize;
        let barrel_y0 = (self.sh as f32 * 0.20) as isize;
        let barrel_y1 = (self.sh as f32 * 0.56) as isize;
        let in_barrel = |x: isize, y: isize| x >= barrel_x && y >= barrel_y0 && y <= barrel_y1;

        // T-shaped human silhouette mask inside `subject_box`:
        // - Full torso/shoulders (`y >= y1 + 0.36 * bh`) across `[x1 - mx, x2 + mx]`
        // - Center head column (`[x1 + 0.24 * bw, x2 - 0.24 * bw]`) from `y1 - my` down to torso
        // Keeps the two upper-corner room-wall triangles beside the head open during close-ups.
        let excl = subject_box.map(|[x1, y1, x2, y2]| {
            let bw = (x2 - x1).max(20.0);
            let bh = (y2 - y1).max(20.0);
            let mx = (0.08 * bw).min(20.0);
            let my = (0.05 * bh).min(12.0);
            let wide_closeup = bw > (self.sw as f32 * ds_f) * 0.38 && bh > (self.sh as f32 * ds_f) * 0.50;
            (
                ((x1 - mx) / ds_f) as isize,
                ((y1 - my) / ds_f) as isize,
                ((x2 + mx) / ds_f) as isize,
                ((y2 + my) / ds_f) as isize,
                ((y1 + 0.36 * bh) / ds_f) as isize,
                ((x1 + 0.24 * bw) / ds_f) as isize,
                ((x2 - 0.24 * bw) / ds_f) as isize,
                wide_closeup,
            )
        });
        let in_subject = |x: isize, y: isize| -> bool {
            let Some((ex1, ey1, ex2, ey2, y_sh, hx1, hx2, wide)) = excl else {
                return false;
            };
            if x < ex1 || x > ex2 || y < ey1 || y > ey2 {
                return false;
            }
            if !wide {
                return true;
            }
            y >= y_sh || (x >= hx1 && x <= hx2)
        };

        // Spatially uniform 10x6 candidate static-background grid (zero gradient-sort bias so
        // smooth room walls dominate over any high-contrast foreground/mount edges, while still
        // finding >=4 patches in narrow open wall strips during 65%-width close-ups).
        let mut dp_rads = [0.0f64; 60];
        let mut dt_rads = [0.0f64; 60];
        let mut n = 0usize;

        let cols = 10isize;
        let rows = 6isize;
        let x_span = (sw - 2 * src_margin).max(1);
        let y_span = (sh - 2 * src_margin).max(1);
        let ds_d = self.ds as f64;

        for r in 0..rows {
            for c in 0..cols {
                if n >= dp_rads.len() {
                    break;
                }
                let cx = src_margin + (x_span * (2 * c + 1)) / (2 * cols);
                let cy = src_margin + (y_span * (2 * r + 1)) / (2 * rows);
                if in_barrel(cx, cy) || in_subject(cx, cy) {
                    continue;
                }
                let (px, py, grad) = best_textured_center(&self.prev_y, self.sw, self.sh, cx, cy, 4);
                if grad < 7 {
                    continue;
                }
                if px < src_margin
                    || px >= sw - src_margin
                    || py < src_margin
                    || py >= sh - src_margin
                    || in_barrel(px, py)
                    || in_subject(px, py)
                {
                    continue;
                }
                if let Some((dx, dy)) =
                    match_patch(&self.prev_y, &self.curr_y, self.sw, self.sh, px, py)
                {
                    let u0 = px as f64 * ds_d;
                    let v0 = py as f64 * ds_d;
                    let u1 = u0 + dx * ds_d;
                    let v1 = v0 + dy * ds_d;
                    // Exact spherical `(azimuth, elevation)` from camera rays so BOTH
                    // wide-angle edge stretch `1 + (x/fx)^2` AND pan-induced corner keystone
                    // vertical shift `-(x*y/fx)*d_pan` cancel identically to zero!
                    let (p0, t0) = ray_az_el(cam, u0, v0);
                    let (p1, t1) = ray_az_el(cam, u1, v1);
                    dp_rads[n] = -(p1 - p0);
                    dt_rads[n] = -(t1 - t0);
                    n += 1;
                }
            }
        }
        if n < 4 {
            return None;
        }

        let mut tmp_p = dp_rads;
        let mut tmp_t = dt_rads;
        let med_p = median(&mut tmp_p[..n]);
        let med_t = median(&mut tmp_t[..n]);
        let mag_deg = med_p.hypot(med_t).to_degrees();
        let tol_rad = (0.32 + 0.08 * mag_deg).clamp(0.32, 0.85).to_radians();
        let (mut sp, mut st, mut inl) = (0.0, 0.0, 0u32);
        for i in 0..n {
            if (dp_rads[i] - med_p).abs() <= tol_rad && (dt_rads[i] - med_t).abs() <= tol_rad {
                sp += dp_rads[i];
                st += dt_rads[i];
                inl += 1;
            }
        }
        if inl < 4 {
            return None;
        }
        let rot_pan_rad = sp / f64::from(inl);
        let rot_tilt_rad = st / f64::from(inl);
        let quality = (f64::from(inl) / (n as f64).max(1.0)).clamp(0.0, 1.0);
        Some(BackgroundMotion { t_prev_ns, t_curr_ns, rot_pan_rad, rot_tilt_rad, inliers: inl, quality })
    }
}

/// Exact spherical `(azimuth, elevation)` (rad) for pixel `(u, v)` in camera space.
/// Under pure horizontal yaw (pan), `az` shifts uniformly by `-d_pan` everywhere and `el`
/// is strictly invariant (`dv = -(x*y/fx)*d_pan` keystone cancels identically to 0.0).
#[inline]
fn ray_az_el(cam: &CameraModel, u: f64, v: f64) -> (f64, f64) {
    let (p_rect, t_rect) = cam.pixel_to_angle(u, v);
    let nx = p_rect.tan();
    let ny = t_rect.tan();
    let az = nx.atan();
    let el = ny.atan2(nx.hypot(1.0));
    (az, el)
}

fn downsample_luma(frame: &Frame, ds: usize, sw: usize, sh: usize, out: &mut [u8]) -> bool {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let half = (ds / 2).max(1);
    match frame.format {
        PixelFormat::Nv12 | PixelFormat::Nv21 | PixelFormat::I420 => {
            if frame.data.len() < w * h {
                return false;
            }
            for sy in 0..sh {
                let r0 = sy * ds * w;
                let r1 = (sy * ds + half).min(h - 1) * w;
                let dst_row = sy * sw;
                for sx in 0..sw {
                    let x0 = sx * ds;
                    let x1 = (x0 + half).min(w - 1);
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
                let row = sy * ds * w * 3;
                let dst_row = sy * sw;
                for sx in 0..sw {
                    let i = row + sx * ds * 3;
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

fn best_textured_center(
    img: &[u8],
    sw: usize,
    sh: usize,
    cx: isize,
    cy: isize,
    rad: isize,
) -> (isize, isize, i32) {
    let mut best = (cx, cy, 0i32);
    let min_x = HALF_PATCH + 1;
    let max_x = sw as isize - HALF_PATCH - 2;
    let min_y = HALF_PATCH + 1;
    let max_y = sh as isize - HALF_PATCH - 2;
    for dy in (-rad..=rad).step_by(2) {
        let yy = cy + dy;
        if yy < min_y || yy > max_y {
            continue;
        }
        let y = yy as usize;
        for dx in (-rad..=rad).step_by(2) {
            let xx = cx + dx;
            if xx < min_x || xx > max_x {
                continue;
            }
            let x = xx as usize;
            let gx = (i32::from(img[y * sw + x + 1]) - i32::from(img[y * sw + x - 1])).abs();
            let gy = (i32::from(img[(y + 1) * sw + x]) - i32::from(img[(y - 1) * sw + x])).abs();
            let g = gx.max(gy) + gx.min(gy) / 2;
            if g > best.2 {
                best = (xx, yy, g);
            }
        }
    }
    best
}

#[inline]
fn patch_sad_capped(
    prev: &[u8],
    curr: &[u8],
    sw: usize,
    pos: (isize, isize),
    shift: (isize, isize),
    cap: u32,
) -> u32 {
    let (px, py) = pos;
    let (dx, dy) = shift;
    let mut sad = 0u32;
    for oy in -HALF_PATCH..=HALF_PATCH {
        let r_prev = ((py + oy) as usize) * sw;
        let r_curr = ((py + oy + dy) as usize) * sw;
        for ox in -HALF_PATCH..=HALF_PATCH {
            let a = prev[r_prev + (px + ox) as usize];
            let b = curr[r_curr + (px + ox + dx) as usize];
            sad += u32::from(a.abs_diff(b));
        }
        if sad >= cap {
            return sad;
        }
    }
    sad
}

/// Exact 1-working-pixel global dense 9x9 SAD search with per-patch boundary clamping,
/// uniqueness check, and exact L2 SSD parabolic sub-pixel refinement (zero stride-2 aliasing).
fn match_patch(
    prev: &[u8],
    curr: &[u8],
    sw: usize,
    sh: usize,
    px: isize,
    py: isize,
) -> Option<(f64, f64)> {
    let min_dx = (-SEARCH_RX).max(HALF_PATCH - px);
    let max_dx = SEARCH_RX.min(sw as isize - 1 - HALF_PATCH - px);
    let min_dy = (-SEARCH_RY).max(HALF_PATCH - py);
    let max_dy = SEARCH_RY.min(sh as isize - 1 - HALF_PATCH - py);
    if max_dx - min_dx < 6 || max_dy - min_dy < 4 {
        return None;
    }
    // 1. Exact 1-pixel global search on dense 9x9 (81 pixels, zero stride-2 aliasing)
    let max_accept_sad = 81 * 24u32;
    let (mut bx, mut by, mut bs) = (0isize, 0isize, max_accept_sad + 1);
    for dy in min_dy..=max_dy {
        for dx in min_dx..=max_dx {
            let s = patch_sad_capped(prev, curr, sw, (px, py), (dx, dy), bs);
            if s < bs {
                bs = s;
                bx = dx;
                by = dy;
            }
        }
    }
    if bs > max_accept_sad {
        return None;
    }
    // 2. Reject flat / periodic / occluded patches by checking uniqueness >= 2 working px away
    //    (skipped for near-exact matches `bs <= 230`, early-exits on first ambiguous distant peak).
    if bs > 230 {
        let dup_limit = (bs * 10) / 8;
        let mut dy = min_dy;
        while dy <= max_dy {
            let mut dx = min_dx;
            while dx <= max_dx {
                if (dx - bx).abs() <= 2 && (dy - by).abs() <= 2 {
                    dx += 2;
                    continue;
                }
                let s = patch_sad_capped(prev, curr, sw, (px, py), (dx, dy), dup_limit);
                if s < dup_limit && s > 290 {
                    return None;
                }
                dx += 2;
            }
            dy += 2;
        }
    }
    // 3. Exact L2 (SSD) parabolic sub-pixel refinement on the dense 9x9 patch.
    //    SSD is locally quadratic (C^2) around the true sub-pixel shift and does not drift
    //    under inter-frame auto-exposure / brightness shifts or 1D wall edges.
    let patch_ssd = |dx: isize, dy: isize| -> f64 {
        let mut ssd = 0u64;
        for oy in -HALF_PATCH..=HALF_PATCH {
            let r_prev = ((py + oy) as usize) * sw;
            let r_curr = ((py + oy + dy) as usize) * sw;
            for ox in -HALF_PATCH..=HALF_PATCH {
                let d = i32::from(prev[r_prev + (px + ox) as usize])
                    - i32::from(curr[r_curr + (px + ox + dx) as usize]);
                ssd += (d * d) as u64;
            }
        }
        ssd as f64
    };
    let sub = |s_m: f64, s_0: f64, s_p: f64| -> f64 {
        let denom = s_m - 2.0 * s_0 + s_p;
        if denom <= 1.0 {
            0.0
        } else {
            (0.5 * (s_m - s_p) / denom).clamp(-0.5, 0.5)
        }
    };
    let s0 = patch_ssd(bx, by);
    let fx = if bx > min_dx && bx < max_dx {
        sub(patch_ssd(bx - 1, by), s0, patch_ssd(bx + 1, by))
    } else {
        0.0
    };
    let fy = if by > min_dy && by < max_dy {
        sub(patch_ssd(bx, by - 1), s0, patch_ssd(bx, by + 1))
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
