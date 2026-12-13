//! Letterbox + colour conversion into the model's NCHW f32 input, one pass.
//!
//! Matches Ultralytics `LetterBox` (keep aspect, centre, pad 114) with
//! bilinear luma and nearest chroma. The column/row tables are rebuilt only
//! when the source size changes, so a frame costs one read of the source and
//! one write of the 3xSxS tensor, with no allocation.

use taff_core::yolo::Letterbox;

use crate::capture::{Frame, PixelFormat};

const PAD: f32 = 114.0 / 255.0;

#[derive(Clone, Copy)]
struct Tap {
    i0: u32,
    i1: u32,
    w1: u16, // weight of i1 in 1/256
    /// Nearest chroma sample (4:2:0 half resolution).
    chroma: u32,
}

pub struct Preprocessor {
    size: u32,
    src: (u32, u32),
    lb: Letterbox,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    cols: Vec<Tap>,
    rows: Vec<Tap>,
    /// Source already fits (scale 1): no resampling, straight conversion.
    identity: bool,
    pub input: Vec<f32>,
}

impl Preprocessor {
    pub fn new(size: u32) -> Self {
        Self {
            size,
            src: (0, 0),
            lb: Letterbox { scale: 1.0, pad_x: 0.0, pad_y: 0.0 },
            x0: 0,
            x1: 0,
            y0: 0,
            y1: 0,
            cols: Vec::new(),
            rows: Vec::new(),
            identity: false,
            input: vec![PAD; (3 * size * size) as usize],
        }
    }

    fn taps(n_dst: u32, n_src: u32, scale: f32) -> Vec<Tap> {
        (0..n_dst)
            .map(|d| {
                let s = ((d as f32 + 0.5) / scale - 0.5).clamp(0.0, (n_src - 1) as f32);
                let i0 = s.floor() as u32;
                let i1 = (i0 + 1).min(n_src - 1);
                let w1 = ((s - i0 as f32) * 256.0).round() as u16;
                let chroma = (if w1 >= 128 { i1 } else { i0 }) / 2;
                Tap { i0, i1, w1, chroma }
            })
            .collect()
    }

    fn configure(&mut self, w: u32, h: u32) {
        let lb = Letterbox::fit(w, h, self.size);
        let nw = ((w as f32 * lb.scale).round() as u32).min(self.size);
        let nh = ((h as f32 * lb.scale).round() as u32).min(self.size);
        self.x0 = ((self.size - nw) / 2).min(self.size);
        self.y0 = ((self.size - nh) / 2).min(self.size);
        self.x1 = self.x0 + nw;
        self.y1 = self.y0 + nh;
        self.lb = Letterbox { scale: lb.scale, pad_x: self.x0 as f32, pad_y: self.y0 as f32 };
        self.cols = Self::taps(nw, w, lb.scale);
        self.rows = Self::taps(nh, h, lb.scale);
        self.identity = nw == w && nh == h;
        self.input.fill(PAD);
        self.src = (w, h);
    }

    /// Fill `self.input` from `f`. Returns the letterbox for decoding.
    pub fn run(&mut self, f: &Frame) -> Letterbox {
        if self.src != (f.width, f.height) {
            self.configure(f.width, f.height);
        }
        let s = self.size as usize;
        let plane = s * s;
        let w = f.width as usize;
        let h = f.height as usize;
        let (r_plane, rest) = self.input.split_at_mut(plane);
        let (g_plane, b_plane) = rest.split_at_mut(plane);
        let x0 = self.x0 as usize;
        let n = self.cols.len();
        let tabs = &*TABLES;
        if self.identity && f.format == PixelFormat::I420 && w % 2 == 0 {
            let (yp, chroma) = f.data.split_at(w * h);
            let cw = w / 2;
            let (up, vp) = chroma.split_at(cw * (h / 2));
            for ry in 0..h {
                let base = (self.y0 as usize + ry) * s + x0;
                let y_row = &yp[ry * w..][..w];
                let u_row = &up[(ry / 2) * cw..][..cw];
                let v_row = &vp[(ry / 2) * cw..][..cw];
                let outs = r_plane[base..base + w]
                    .chunks_exact_mut(2)
                    .zip(g_plane[base..base + w].chunks_exact_mut(2))
                    .zip(b_plane[base..base + w].chunks_exact_mut(2));
                for ((ys, (&u, &v)), ((r, g), b)) in
                    y_row.chunks_exact(2).zip(u_row.iter().zip(v_row)).zip(outs)
                {
                    let (u, v) = (u as usize, v as usize);
                    let (rv, guv, bu) = (tabs.rv[v], tabs.gu[u] + tabs.gv[v], tabs.bu[u]);
                    for k in 0..2 {
                        let yl = tabs.y[ys[k] as usize];
                        r[k] = tabs.unit[clamp8(yl + rv)];
                        g[k] = tabs.unit[clamp8(yl - guv)];
                        b[k] = tabs.unit[clamp8(yl + bu)];
                    }
                }
            }
            return self.lb;
        }
        if self.identity && f.format == PixelFormat::Rgb8 {
            for ry in 0..h {
                let base = (self.y0 as usize + ry) * s + x0;
                let src = &f.data[ry * w * 3..][..w * 3];
                let outs = r_plane[base..base + w]
                    .iter_mut()
                    .zip(g_plane[base..base + w].iter_mut())
                    .zip(b_plane[base..base + w].iter_mut());
                for (px, ((r, g), b)) in src.chunks_exact(3).zip(outs) {
                    *r = tabs.unit[px[0] as usize];
                    *g = tabs.unit[px[1] as usize];
                    *b = tabs.unit[px[2] as usize];
                }
            }
            return self.lb;
        }
        for (ry, row) in self.rows.iter().enumerate() {
            let base = (self.y0 as usize + ry) * s + x0;
            let r_out = &mut r_plane[base..base + n];
            let g_out = &mut g_plane[base..base + n];
            let b_out = &mut b_plane[base..base + n];
            let wy1 = row.w1 as u32;
            let wy0 = 256 - wy1;
            match f.format {
                PixelFormat::Rgb8 => {
                    let r0 = &f.data[row.i0 as usize * w * 3..][..w * 3];
                    let r1 = &f.data[row.i1 as usize * w * 3..][..w * 3];
                    for (cx, col) in self.cols.iter().enumerate() {
                        let (a, b) = (col.i0 as usize * 3, col.i1 as usize * 3);
                        let wx1 = col.w1 as u32;
                        let wx0 = 256 - wx1;
                        let px = |c: usize| -> usize {
                            let top = r0[a + c] as u32 * wx0 + r0[b + c] as u32 * wx1;
                            let bot = r1[a + c] as u32 * wx0 + r1[b + c] as u32 * wx1;
                            ((top * wy0 + bot * wy1 + 32768) >> 16) as usize
                        };
                        r_out[cx] = tabs.unit[px(0)];
                        g_out[cx] = tabs.unit[px(1)];
                        b_out[cx] = tabs.unit[px(2)];
                    }
                }
                fmt => {
                    let y0 = &f.data[row.i0 as usize * w..][..w];
                    let y1 = &f.data[row.i1 as usize * w..][..w];
                    let crow = (if wy1 >= 128 { row.i1 } else { row.i0 }) as usize / 2;
                    let chroma = &f.data[w * h..];
                    let cw = w / 2;
                    let (u_row, v_row, step, u_off, v_off): (&[u8], &[u8], usize, usize, usize) = match fmt {
                        PixelFormat::I420 => {
                            (&chroma[crow * cw..][..cw], &chroma[cw * (h / 2) + crow * cw..][..cw], 1, 0, 0)
                        }
                        PixelFormat::Nv12 => (&chroma[crow * w..][..w], &chroma[crow * w..][..w], 2, 0, 1),
                        _ => (&chroma[crow * w..][..w], &chroma[crow * w..][..w], 2, 1, 0),
                    };
                    for (cx, col) in self.cols.iter().enumerate() {
                        let wx1 = col.w1 as u32;
                        let wx0 = 256 - wx1;
                        let (a, b) = (col.i0 as usize, col.i1 as usize);
                        let top = y0[a] as u32 * wx0 + y0[b] as u32 * wx1;
                        let bot = y1[a] as u32 * wx0 + y1[b] as u32 * wx1;
                        let yv = ((top * wy0 + bot * wy1 + 32768) >> 16) as usize;
                        let ci = col.chroma as usize * step;
                        let u = u_row[ci + u_off] as usize;
                        let v = v_row[ci + v_off] as usize;
                        let yl = tabs.y[yv];
                        r_out[cx] = tabs.unit[clamp8(yl + tabs.rv[v])];
                        g_out[cx] = tabs.unit[clamp8(yl - tabs.gu[u] - tabs.gv[v])];
                        b_out[cx] = tabs.unit[clamp8(yl + tabs.bu[u])];
                    }
                }
            }
        }
        self.lb
    }
}

#[inline(always)]
fn clamp8(v: i32) -> usize {
    ((v + 512) >> 10).clamp(0, 255) as usize
}

/// BT.601 limited-range YUV -> RGB in 10-bit fixed point, and u8 -> [0, 1].
struct Tables {
    y: [i32; 256],
    rv: [i32; 256],
    gu: [i32; 256],
    gv: [i32; 256],
    bu: [i32; 256],
    unit: [f32; 256],
}

static TABLES: std::sync::LazyLock<Tables> = std::sync::LazyLock::new(|| {
    let mut t =
        Tables { y: [0; 256], rv: [0; 256], gu: [0; 256], gv: [0; 256], bu: [0; 256], unit: [0.0; 256] };
    let k = 1024.0;
    for i in 0..256 {
        let c = i as f64 - 128.0;
        t.y[i] = (1.164 * (i as f64 - 16.0) * k).round() as i32;
        t.rv[i] = (1.596 * c * k).round() as i32;
        t.gu[i] = (0.392 * c * k).round() as i32;
        t.gv[i] = (0.813 * c * k).round() as i32;
        t.bu[i] = (2.017 * c * k).round() as i32;
        t.unit[i] = i as f32 / 255.0;
    }
    t
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::Frame;

    fn rgb(w: u32, h: u32, px: [u8; 3]) -> Frame {
        let mut f = Frame::empty();
        f.width = w;
        f.height = h;
        f.format = PixelFormat::Rgb8;
        f.data = px.iter().copied().cycle().take((w * h * 3) as usize).collect();
        f
    }

    #[test]
    fn letterbox_pads_and_keeps_colour() {
        let mut p = Preprocessor::new(64);
        let lb = p.run(&rgb(64, 48, [255, 0, 128]));
        assert_eq!(lb.scale, 1.0);
        assert_eq!(lb.pad_y, 8.0);
        let s = 64usize;
        // padding row
        assert!((p.input[0] - PAD).abs() < 1e-6);
        // inside: R=1, G=0, B~0.502
        let i = 20 * s + 10;
        assert!((p.input[i] - 1.0).abs() < 1e-3);
        assert!(p.input[s * s + i].abs() < 1e-3);
        assert!((p.input[2 * s * s + i] - 128.0 / 255.0).abs() < 1e-3);
    }

    #[test]
    fn i420_gray_maps_to_gray() {
        let (w, h) = (32u32, 24u32);
        let mut f = Frame::empty();
        f.width = w;
        f.height = h;
        f.format = PixelFormat::I420;
        f.data = vec![128; (w * h * 3 / 2) as usize];
        f.data[..(w * h) as usize].fill(126); // Y=126 -> ~128 full range
        let mut p = Preprocessor::new(64);
        let lb = p.run(&f);
        assert_eq!(lb.scale, 2.0);
        let s = 64usize;
        let i = 30 * s + 30;
        for c in 0..3 {
            assert!((p.input[c * s * s + i] - 128.0 / 255.0).abs() < 0.01);
        }
    }

    #[test]
    fn identity_fast_path_matches_general_path() {
        let (w, h) = (64u32, 48u32);
        let mut f = Frame::empty();
        f.width = w;
        f.height = h;
        f.format = PixelFormat::I420;
        f.data = (0..(w * h * 3 / 2)).map(|i| (i * 37 % 251) as u8).collect();
        let mut fast = Preprocessor::new(64);
        fast.run(&f);
        assert!(fast.identity);
        let mut slow = Preprocessor::new(64);
        slow.configure(w, h);
        slow.identity = false;
        // force the general path by a size that is not the identity, then compare a resampled copy is not needed:
        let mut nv = f.clone();
        nv.format = PixelFormat::Nv12;
        // build NV12 from I420
        let (yp, ch) = f.data.split_at((w * h) as usize);
        let (u, v) = ch.split_at(ch.len() / 2);
        nv.data = yp.to_vec();
        for (a, b) in u.iter().zip(v) {
            nv.data.push(*a);
            nv.data.push(*b);
        }
        slow.run(&nv);
        let max = fast.input.iter().zip(&slow.input).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max < 1e-6, "max diff {max}");
    }

    #[test]
    fn unmap_round_trips_through_letterbox() {
        let mut p = Preprocessor::new(640);
        let lb = p.run(&rgb(480, 360, [0, 0, 0]));
        let (x, y) = lb.unmap(320.0, 320.0);
        assert!((x - 240.0).abs() < 0.5 && (y - 180.0).abs() < 0.5, "{x} {y}");
    }
}
