//! Pinhole camera model with `atan2` pixel-to-angle mapping (same as
//! `src/calibration/camera_model.py`). The camera is assumed on-axis with the
//! gimbal pivot, so a pixel offset maps straight to a pan/tilt offset.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraModel {
    pub width: f64,
    pub height: f64,
    pub cx: f64,
    pub cy: f64,
    /// Inverse of the 2x2 intrinsic block (row-major a b / c d).
    pub inv: [f64; 4],
}

impl CameraModel {
    /// Square pixels, principal point at the image centre, horizontal FOV in degrees.
    pub fn from_hfov(width: u32, height: u32, hfov_deg: f64) -> Self {
        let w = width as f64;
        let h = height as f64;
        let fx = (w * 0.5) / (hfov_deg.to_radians() * 0.5).tan();
        Self::from_intrinsics(w, h, fx, fx, w * 0.5, h * 0.5)
    }

    pub fn from_intrinsics(width: f64, height: f64, fx: f64, fy: f64, cx: f64, cy: f64) -> Self {
        Self { width, height, cx, cy, inv: [1.0 / fx, 0.0, 0.0, 1.0 / fy] }
    }

    /// Rotate the image axes by a multiple of 90 degrees (portrait phones).
    pub fn rotated_quarter_turns(mut self, turns: i32) -> Self {
        let [a, b, c, d] = self.inv;
        self.inv = match turns.rem_euclid(4) {
            0 => [a, b, c, d],
            1 => [-c, -d, a, b],
            2 => [-a, -b, -c, -d],
            _ => [c, d, -a, -b],
        };
        self
    }

    /// Pixel to (pan, tilt) offset in radians from the optical axis.
    #[inline]
    pub fn pixel_to_angle(&self, px: f64, py: f64) -> (f64, f64) {
        let [a, b, c, d] = self.inv;
        let x = px - self.cx;
        let y = py - self.cy;
        ((a * x + b * y).atan(), (c * x + d * y).atan())
    }

    /// Inverse of `pixel_to_angle` for the unrotated case (tests, overlays).
    #[inline]
    pub fn angle_to_pixel(&self, pan: f64, tilt: f64) -> (f64, f64) {
        let [a, b, c, d] = self.inv;
        let det = a * d - b * c;
        let (u, v) = (pan.tan(), tilt.tan());
        let x = (d * u - b * v) / det;
        let y = (-c * u + a * v) / det;
        (x + self.cx, y + self.cy)
    }

    /// Small-angle Jacobian: pixel velocity to angular velocity (rad/s).
    #[inline]
    pub fn pixel_velocity_to_angular(&self, vx: f64, vy: f64) -> (f64, f64) {
        let [a, b, c, d] = self.inv;
        (a * vx + b * vy, c * vx + d * vy)
    }

    /// Angular measurement noise (rad) for a pixel noise (px) at the centre.
    #[inline]
    pub fn pixel_sigma_to_rad(&self, sigma_px: f64) -> f64 {
        sigma_px * self.inv[0].abs().max(self.inv[1].abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centre_is_zero_and_edge_is_half_fov() {
        let cam = CameraModel::from_hfov(640, 640, 66.2);
        let (p, t) = cam.pixel_to_angle(320.0, 320.0);
        assert!(p.abs() < 1e-12 && t.abs() < 1e-12);
        let (p, _) = cam.pixel_to_angle(640.0, 320.0);
        assert!((p.to_degrees() - 33.1).abs() < 1e-9);
    }

    #[test]
    fn inverse_roundtrip() {
        let cam = CameraModel::from_hfov(1280, 720, 70.0);
        for &(x, y) in &[(10.0, 20.0), (1200.0, 700.0), (640.0, 1.0)] {
            let (p, t) = cam.pixel_to_angle(x, y);
            let (x2, y2) = cam.angle_to_pixel(p, t);
            assert!((x - x2).abs() < 1e-6 && (y - y2).abs() < 1e-6);
        }
    }

    #[test]
    fn quarter_turn_swaps_axes() {
        let cam = CameraModel::from_hfov(640, 640, 60.0).rotated_quarter_turns(1);
        let (p, t) = cam.pixel_to_angle(320.0, 420.0);
        assert!(p < 0.0 && t.abs() < 1e-12);
    }
}
