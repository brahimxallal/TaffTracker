//! One Euro filter (Casiez, Roussel, Vogel, CHI 2012), 2D, same maths as
//! `src/tracking/one_euro.py`: cutoff = mincutoff + beta * |smoothed speed|.

use core::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneEuro2 {
    pub mincutoff: f64,
    pub beta: f64,
    pub dcutoff: f64,
    state: Option<(f64, f64, f64, f64, i64)>, // x, y, dx, dy, t_ns
}

#[inline]
fn alpha(dt: f64, cutoff: f64) -> f64 {
    let tau = 1.0 / (2.0 * PI * cutoff);
    1.0 / (1.0 + tau / dt)
}

impl OneEuro2 {
    pub fn new(mincutoff: f64, beta: f64, dcutoff: f64) -> Self {
        Self { mincutoff, beta, dcutoff, state: None }
    }

    pub fn reset(&mut self) {
        self.state = None;
    }

    pub fn filter(&mut self, x: f64, y: f64, t_ns: i64) -> (f64, f64) {
        let Some((px, py, pdx, pdy, pt)) = self.state else {
            self.state = Some((x, y, 0.0, 0.0, t_ns));
            return (x, y);
        };
        let dt = (t_ns - pt) as f64 * 1e-9;
        if dt <= 0.0 {
            return (x, y);
        }
        let ad = alpha(dt, self.dcutoff);
        let dx = ad * ((x - px) / dt) + (1.0 - ad) * pdx;
        let dy = ad * ((y - py) / dt) + (1.0 - ad) * pdy;
        let a = alpha(dt, self.mincutoff + self.beta * dx.hypot(dy));
        let fx = a * x + (1.0 - a) * px;
        let fy = a * y + (1.0 - a) * py;
        self.state = Some((fx, fy, dx, dy, t_ns));
        (fx, fy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_reference() {
        // Hand-derived check; tests/golden.rs compares against the Python filter itself.
        let mut f = OneEuro2::new(1.0, 0.5, 1.0);
        let dt = 16_666_667i64;
        let inputs = [(0.0, 0.0), (10.0, 5.0), (20.0, 10.0), (30.0, 15.0)];
        let mut out = (0.0, 0.0);
        for (k, &(x, y)) in inputs.iter().enumerate() {
            out = f.filter(x, y, k as i64 * dt);
        }
        // Re-derive the reference here so the test documents the maths.
        let mut r = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let d = dt as f64 * 1e-9;
        for &(x, y) in &inputs[1..] {
            let ad = alpha(d, 1.0);
            let ndx = ad * (x - r.0) / d + (1.0 - ad) * r.2;
            let ndy = ad * (y - r.1) / d + (1.0 - ad) * r.3;
            let a = alpha(d, 1.0 + 0.5 * ndx.hypot(ndy));
            r = (a * x + (1.0 - a) * r.0, a * y + (1.0 - a) * r.1, ndx, ndy);
        }
        assert!((out.0 - r.0).abs() < 1e-12 && (out.1 - r.1).abs() < 1e-12);
        assert!(out.0 < 30.0 && out.0 > 10.0);
    }
}
