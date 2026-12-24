//! Letterbox + colour conversion into the model's NCHW f32 input, one pass.
//!
//! Matches Ultralytics `LetterBox` (keep aspect, centre, pad 114) with
//! bilinear luma and nearest chroma. The column/row tables are rebuilt only
//! when the source size changes, so a frame costs one read of the source and
//! one write of the 3xSxS tensor, with no allocation.
//!
//! `letterbox.cu` does the same on the card from these tables; `run` is its
//! fallback and the reference it must match bit for bit.

use anyhow::{ensure, Result};
use taff_core::yolo::Letterbox;

use crate::capture::{Frame, PixelFormat, YuvMatrix, YuvRange};

const PAD: f32 = 114.0 / 255.0;

/// Where one output column or row reads from. The card gets it as it is.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tap {
    i0: u32,
    i1: u32,
    w1: u32, // weight of i1 in 1/256
    /// Nearest chroma sample (4:2:0 half resolution).
    chroma: u32,
}

/// What the card needs to convert one frame.
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
pub struct CardJob<'a> {
    pub size: u32,
    pub x0: u32,
    pub y0: u32,
    pub cols: &'a [Tap],
    pub rows: &'a [Tap],
    pub yuv: &'a YuvTable,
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
                let w1 = ((s - i0 as f32) * 256.0).round() as u32;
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

    /// The letterbox of `f`, without converting it. Rebuilds the tables when the size changes.
    pub fn letterbox(&mut self, f: &Frame) -> Letterbox {
        if self.src != (f.width, f.height) {
            self.configure(f.width, f.height);
        }
        self.lb
    }

    /// `None`: the card cannot convert `f`, or the tables are not those of its size (see `letterbox`).
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    pub fn card_job(&self, f: &Frame) -> Option<CardJob<'_>> {
        (self.src == (f.width, f.height) && fits_card(f)).then(|| CardJob {
            size: self.size,
            x0: self.x0,
            y0: self.y0,
            cols: &self.cols,
            rows: &self.rows,
            yuv: &TABLES.yuv[table_index(f.matrix, f.range)],
        })
    }

    /// Fill `self.input` from `f`. Returns the letterbox for decoding.
    /// A frame that `check_frame` refuses leaves only padding.
    pub fn run(&mut self, f: &Frame) -> Letterbox {
        self.letterbox(f);
        if check_frame(f).is_err() {
            self.input.fill(PAD);
            return self.lb;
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
        let yuv = &tabs.yuv[table_index(f.matrix, f.range)];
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
                    let (rv, guv, bu) = (yuv.rv[v], yuv.gu[u] + yuv.gv[v], yuv.bu[u]);
                    for k in 0..2 {
                        let yl = yuv.y[ys[k] as usize];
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
            let wy1 = row.w1;
            let wy0 = 256 - wy1;
            match f.format {
                PixelFormat::Rgb8 => {
                    let r0 = &f.data[row.i0 as usize * w * 3..][..w * 3];
                    let r1 = &f.data[row.i1 as usize * w * 3..][..w * 3];
                    for (cx, col) in self.cols.iter().enumerate() {
                        let (a, b) = (col.i0 as usize * 3, col.i1 as usize * 3);
                        let wx1 = col.w1;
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
                        let wx1 = col.w1;
                        let wx0 = 256 - wx1;
                        let (a, b) = (col.i0 as usize, col.i1 as usize);
                        let top = y0[a] as u32 * wx0 + y0[b] as u32 * wx1;
                        let bot = y1[a] as u32 * wx0 + y1[b] as u32 * wx1;
                        let yv = ((top * wy0 + bot * wy1 + 32768) >> 16) as usize;
                        let ci = col.chroma as usize * step;
                        let u = u_row[ci + u_off] as usize;
                        let v = v_row[ci + v_off] as usize;
                        let yl = yuv.y[yv];
                        r_out[cx] = tabs.unit[clamp8(yl + yuv.rv[v])];
                        g_out[cx] = tabs.unit[clamp8(yl - yuv.gu[u] - yuv.gv[v])];
                        b_out[cx] = tabs.unit[clamp8(yl + yuv.bu[u])];
                    }
                }
            }
        }
        self.lb
    }
}

/// Refuses a frame that `Preprocessor::run` cannot convert: a size its format cannot carry, or too few bytes.
pub fn check_frame(f: &Frame) -> Result<()> {
    let need = f.format.frame_len(f.width, f.height)?;
    ensure!(
        f.data.len() >= need,
        "frame {}x{} {:?} needs {need} bytes but has {}",
        f.width,
        f.height,
        f.format,
        f.data.len()
    );
    Ok(())
}

/// Whether the card can convert `f`: the data is exactly one frame, so the kernel cannot read past it, and a 4:2:0
/// frame has whole chroma planes.
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
fn fits_card(f: &Frame) -> bool {
    let (w, h) = (f.width as usize, f.height as usize);
    let bytes = w.checked_mul(h).and_then(|pixels| match f.format {
        PixelFormat::Rgb8 => pixels.checked_mul(3),
        _ => (w % 2 == 0 && h % 2 == 0).then_some(pixels + pixels / 2),
    });
    w > 0 && h > 0 && bytes == Some(f.data.len())
}

#[inline(always)]
fn clamp8(v: i32) -> usize {
    ((v + 512) >> 10).clamp(0, 255) as usize
}

/// YUV -> RGB lookup tables in 10-bit fixed point for all 4 (matrix, range) pairs.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct YuvTable {
    y: [i32; 256],
    rv: [i32; 256],
    gu: [i32; 256],
    gv: [i32; 256],
    bu: [i32; 256],
}

struct Tables {
    yuv: [YuvTable; 4],
    unit: [f32; 256],
}

#[inline(always)]
fn table_index(matrix: YuvMatrix, range: YuvRange) -> usize {
    match (matrix, range) {
        (YuvMatrix::Bt601, YuvRange::Limited) => 0,
        (YuvMatrix::Bt601, YuvRange::Full) => 1,
        (YuvMatrix::Bt709, YuvRange::Limited) => 2,
        (YuvMatrix::Bt709, YuvRange::Full) => 3,
    }
}

fn build_table(matrix: YuvMatrix, range: YuvRange) -> YuvTable {
    let (kr, kb) = match matrix {
        YuvMatrix::Bt601 => (0.299_f64, 0.114_f64),
        YuvMatrix::Bt709 => (0.2126_f64, 0.0722_f64),
    };
    let kg = 1.0 - kr - kb;
    let (y_offset, y_scale, c_scale) = match range {
        YuvRange::Limited => (16.0, 255.0 / 219.0, 255.0 / 224.0),
        YuvRange::Full => (0.0, 1.0, 1.0),
    };
    let k = 1024.0;
    let rv_c = 2.0 * (1.0 - kr) * c_scale;
    let gu_c = 2.0 * kb * (1.0 - kb) / kg * c_scale;
    let gv_c = 2.0 * kr * (1.0 - kr) / kg * c_scale;
    let bu_c = 2.0 * (1.0 - kb) * c_scale;
    let mut t = YuvTable { y: [0; 256], rv: [0; 256], gu: [0; 256], gv: [0; 256], bu: [0; 256] };
    for i in 0..256 {
        let c = i as f64 - 128.0;
        t.y[i] = (y_scale * (i as f64 - y_offset) * k).round() as i32;
        t.rv[i] = (rv_c * c * k).round() as i32;
        t.gu[i] = (gu_c * c * k).round() as i32;
        t.gv[i] = (gv_c * c * k).round() as i32;
        t.bu[i] = (bu_c * c * k).round() as i32;
    }
    t
}

static TABLES: std::sync::LazyLock<Tables> = std::sync::LazyLock::new(|| {
    let mut unit = [0.0; 256];
    for (i, slot) in unit.iter_mut().enumerate() {
        *slot = i as f32 / 255.0;
    }
    Tables {
        yuv: [
            build_table(YuvMatrix::Bt601, YuvRange::Limited),
            build_table(YuvMatrix::Bt601, YuvRange::Full),
            build_table(YuvMatrix::Bt709, YuvRange::Limited),
            build_table(YuvMatrix::Bt709, YuvRange::Full),
        ],
        unit,
    }
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::{Frame, YuvMatrix, YuvRange};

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

    #[test]
    fn letterbox_alone_gives_what_run_gives() {
        let mut geometry = Preprocessor::new(640);
        let mut full = Preprocessor::new(640);
        // Small, big, small again, portrait: the tables follow the size of each frame.
        for (w, h) in [(480, 360), (1920, 1080), (480, 360), (720, 1280)] {
            let f = rgb(w, h, [200, 100, 50]);
            let (alone, run) = (geometry.letterbox(&f), full.run(&f));
            assert_eq!((alone.scale, alone.pad_x, alone.pad_y), (run.scale, run.pad_x, run.pad_y), "{w}x{h}");
            assert_eq!((geometry.cols.len(), geometry.rows.len()), (full.cols.len(), full.rows.len()));
        }
        // The recorder converts on the CPU after the geometry: the same tensor, padding included.
        let f = rgb(720, 1280, [200, 100, 50]);
        geometry.run(&f);
        assert!(geometry.input == full.input);
    }

    fn frame(w: u32, h: u32, format: PixelFormat, len: u32) -> Frame {
        let mut f = Frame::empty();
        (f.width, f.height, f.format) = (w, h, format);
        f.data = vec![200; len as usize];
        f
    }

    #[test]
    fn a_frame_run_cannot_convert_leaves_only_padding() {
        let yuv = [PixelFormat::I420, PixelFormat::Nv12, PixelFormat::Nv21];
        let mut bad = Vec::new();
        for format in yuv {
            // Odd sides, with as many bytes as the sources build.
            bad.extend([(63, 48), (64, 47), (63, 47)].map(|(w, h)| frame(w, h, format, w * h * 3 / 2)));
            bad.extend([0, 64 * 48, 64 * 48 * 3 / 2 - 1].map(|len| frame(64, 48, format, len)));
        }
        bad.extend([0, 64 * 48 * 3 - 1].map(|len| frame(64, 48, PixelFormat::Rgb8, len)));
        for f in bad {
            let (w, h) = (f.width, f.height);
            // At the longer side the frame takes the same-size fast path, at 32 it is scaled.
            for size in [w.max(h), 32] {
                let mut p = Preprocessor::new(size);
                // A good picture of this size first: none of it may be left.
                p.run(&frame(w, h, PixelFormat::Rgb8, w * h * 3));
                p.run(&f);
                let case = format!("{:?} {w}x{h}, {} bytes, into {size}", f.format, f.data.len());
                assert!(p.input.iter().all(|&v| v == PAD), "{case}");
            }
        }
    }

    #[test]
    fn check_frame_says_what_is_wrong() {
        let refusal = |f: Frame| check_frame(&f).unwrap_err().to_string();
        let odd = refusal(frame(641, 480, PixelFormat::Nv12, 641 * 480 * 2));
        assert!(odd.contains("641x480") && odd.contains("even width and height"), "{odd}");
        let short = refusal(frame(64, 48, PixelFormat::I420, 100));
        assert!(short.contains("64x48") && short.contains("4608") && short.contains("100"), "{short}");
        // RGB has no chroma planes, so odd sides are fine. Spare bytes are fine too.
        check_frame(&frame(641, 481, PixelFormat::Rgb8, 641 * 481 * 3)).unwrap();
        check_frame(&frame(64, 48, PixelFormat::I420, 4608 + 5)).unwrap();
    }

    #[test]
    fn only_a_whole_frame_of_a_usable_size_goes_to_the_card() {
        let frame = |w: u32, h: u32, format, len: u32| {
            let mut f = Frame::empty();
            (f.width, f.height, f.format) = (w, h, format);
            f.data = vec![0; len as usize];
            f
        };
        assert!(fits_card(&frame(1280, 720, PixelFormat::Rgb8, 1280 * 720 * 3)));
        assert!(fits_card(&frame(641, 481, PixelFormat::Rgb8, 641 * 481 * 3)));
        assert!(!fits_card(&frame(0, 0, PixelFormat::Rgb8, 0)));
        for format in [PixelFormat::I420, PixelFormat::Nv12, PixelFormat::Nv21] {
            assert!(fits_card(&frame(1280, 720, format, 1280 * 720 * 3 / 2)), "{format:?}");
            for (w, h) in [(641, 480), (640, 481), (641, 481)] {
                for len in [w * h * 3 / 2, w * h + w / 2 * (h / 2) * 2] {
                    assert!(!fits_card(&frame(w, h, format, len)), "{format:?} {w}x{h}");
                }
            }
        }
        for (format, whole) in [(PixelFormat::Rgb8, 64 * 48 * 3), (PixelFormat::Nv12, 64 * 48 * 3 / 2)] {
            for len in [0, whole - 1, whole + 1] {
                assert!(!fits_card(&frame(64, 48, format, len)), "{format:?} {len} bytes");
            }
        }
    }

    fn i420_solid(w: u32, h: u32, y: u8, u: u8, v: u8, matrix: YuvMatrix, range: YuvRange) -> Frame {
        let mut f = Frame::empty();
        f.width = w;
        f.height = h;
        f.format = PixelFormat::I420;
        f.matrix = matrix;
        f.range = range;
        let y_len = (w * h) as usize;
        let uv_len = y_len / 4;
        f.data = Vec::with_capacity(y_len + 2 * uv_len);
        f.data.resize(y_len, y);
        f.data.resize(y_len + uv_len, u);
        f.data.resize(y_len + 2 * uv_len, v);
        f
    }

    fn sample_center_rgb(p: &Preprocessor, size: usize) -> [u8; 3] {
        let plane = size * size;
        let i = (size / 2) * size + (size / 2);
        [
            (p.input[i] * 255.0).round() as u8,
            (p.input[plane + i] * 255.0).round() as u8,
            (p.input[2 * plane + i] * 255.0).round() as u8,
        ]
    }

    fn assert_rgb_near(got: [u8; 3], expected: [u8; 3], tol: u8, label: &str) {
        for c in 0..3 {
            assert!(
                got[c].abs_diff(expected[c]) <= tol,
                "{label}: got {got:?}, expected {expected:?} (tol {tol})"
            );
        }
    }

    #[test]
    fn yuv_matrix_and_range_match_reference_primaries() {
        // Test all 4 (matrix, range) combinations on identity and scaled paths,
        // including saturated primaries where BT.601 and BT.709 clearly diverge.
        // Reference encodings (rounded integers):
        //   Full-range white = (255, 128, 128), black = (0, 128, 128).
        //   Limited-range white = (235, 128, 128), black = (16, 128, 128).
        //   Pure green (0, 255, 0):
        //     BT.601 limited: Y=145, U=54, V=34
        //     BT.709 limited: Y=173, U=42, V=26
        //     BT.601 full:    Y=150, U=44, V=21
        //     BT.709 full:    Y=182, U=30, V=12
        //   Pure red (255, 0, 0):
        //     BT.601 limited: Y=81,  U=90, V=240
        //     BT.709 limited: Y=63,  U=102, V=240
        //     BT.601 full:    Y=76,  U=85, V=255
        //     BT.709 full:    Y=54,  U=99, V=255
        //   Pure blue (0, 0, 255):
        //     BT.601 limited: Y=41,  U=240, V=110
        //     BT.709 limited: Y=32,  U=240, V=118
        //     BT.601 full:    Y=29,  U=255, V=107
        //     BT.709 full:    Y=18,  U=255, V=116
        let cases = [
            ("bt601-lim black", YuvMatrix::Bt601, YuvRange::Limited, 16, 128, 128, [0, 0, 0]),
            ("bt601-lim white", YuvMatrix::Bt601, YuvRange::Limited, 235, 128, 128, [255, 255, 255]),
            ("bt601-lim green", YuvMatrix::Bt601, YuvRange::Limited, 145, 54, 34, [0, 255, 0]),
            ("bt601-lim red", YuvMatrix::Bt601, YuvRange::Limited, 81, 90, 240, [255, 0, 0]),
            ("bt601-lim blue", YuvMatrix::Bt601, YuvRange::Limited, 41, 240, 110, [0, 0, 255]),
            ("bt709-lim black", YuvMatrix::Bt709, YuvRange::Limited, 16, 128, 128, [0, 0, 0]),
            ("bt709-lim white", YuvMatrix::Bt709, YuvRange::Limited, 235, 128, 128, [255, 255, 255]),
            ("bt709-lim green", YuvMatrix::Bt709, YuvRange::Limited, 173, 42, 26, [0, 255, 0]),
            ("bt709-lim red", YuvMatrix::Bt709, YuvRange::Limited, 63, 102, 240, [255, 0, 0]),
            ("bt709-lim blue", YuvMatrix::Bt709, YuvRange::Limited, 32, 240, 118, [0, 0, 255]),
            ("bt601-full black", YuvMatrix::Bt601, YuvRange::Full, 0, 128, 128, [0, 0, 0]),
            ("bt601-full white", YuvMatrix::Bt601, YuvRange::Full, 255, 128, 128, [255, 255, 255]),
            ("bt601-full green", YuvMatrix::Bt601, YuvRange::Full, 150, 44, 21, [0, 255, 0]),
            ("bt601-full red", YuvMatrix::Bt601, YuvRange::Full, 76, 85, 255, [255, 0, 0]),
            ("bt601-full blue", YuvMatrix::Bt601, YuvRange::Full, 29, 255, 107, [0, 0, 255]),
            ("bt709-full black", YuvMatrix::Bt709, YuvRange::Full, 0, 128, 128, [0, 0, 0]),
            ("bt709-full white", YuvMatrix::Bt709, YuvRange::Full, 255, 128, 128, [255, 255, 255]),
            ("bt709-full green", YuvMatrix::Bt709, YuvRange::Full, 182, 30, 12, [0, 255, 0]),
            ("bt709-full red", YuvMatrix::Bt709, YuvRange::Full, 54, 99, 255, [255, 0, 0]),
            ("bt709-full blue", YuvMatrix::Bt709, YuvRange::Full, 18, 255, 116, [0, 0, 255]),
        ];
        for (label, matrix, range, y, u, v, expected) in cases {
            // Identity fast path (16x16 into 16x16).
            let mut p_id = Preprocessor::new(16);
            p_id.run(&i420_solid(16, 16, y, u, v, matrix, range));
            assert_rgb_near(sample_center_rgb(&p_id, 16), expected, 2, &format!("{label} (identity)"));

            // General resampled path (16x16 into 32x32).
            let mut p_sc = Preprocessor::new(32);
            p_sc.run(&i420_solid(16, 16, y, u, v, matrix, range));
            assert_rgb_near(sample_center_rgb(&p_sc, 32), expected, 2, &format!("{label} (scaled)"));
        }

        // Confirm BT.601 and BT.709 genuinely diverge on the same chroma sample.
        let mut p601 = Preprocessor::new(16);
        p601.run(&i420_solid(16, 16, 173, 42, 26, YuvMatrix::Bt601, YuvRange::Limited));
        let mut p709 = Preprocessor::new(16);
        p709.run(&i420_solid(16, 16, 173, 42, 26, YuvMatrix::Bt709, YuvRange::Limited));
        let c601 = sample_center_rgb(&p601, 16);
        let c709 = sample_center_rgb(&p709, 16);
        assert!(
            c601[0].abs_diff(c709[0]) >= 18,
            "expected BT.601 vs BT.709 R divergence: {c601:?} vs {c709:?}"
        );
        assert!(
            c601[2].abs_diff(c709[2]) >= 6,
            "expected BT.601 vs BT.709 B divergence: {c601:?} vs {c709:?}"
        );
        // On a non-clamping mid-tone sample, G also diverges sharply (~33 LSB).
        p601.run(&i420_solid(16, 16, 128, 200, 200, YuvMatrix::Bt601, YuvRange::Limited));
        p709.run(&i420_solid(16, 16, 128, 200, 200, YuvMatrix::Bt709, YuvRange::Limited));
        let m601 = sample_center_rgb(&p601, 16);
        let m709 = sample_center_rgb(&p709, 16);
        assert!(
            m601[1].abs_diff(m709[1]) >= 25,
            "expected BT.601 vs BT.709 G divergence: {m601:?} vs {m709:?}"
        );
    }
}
