//! Per-lens, per-stream camera geometry for the `phone-rtc` source.
//!
//! Sensor rotation, mirroring, aspect crop and zoom are each applied exactly
//! once. The field of view comes from lens metadata or a measured calibration,
//! never from the stream dimensions (docs/ANDROID-CAMERA-DESIGN.md,
//! "Geometry is part of precision").

use serde::{Deserialize, Serialize};
use taff_core::camera::CameraModel;

use super::types::{ConfiguredStream, LensCaps, Rect, Rotation, Size, StreamOrientation};

/// Largest relative difference allowed between crop aspect and stream aspect.
const ASPECT_TOLERANCE: f64 = 0.01;

/// A measured focal length in active-array pixels. It overrides the lens
/// metadata and belongs to one (paired identity, lens) pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LensCalibration {
    pub fx_px: f64,
    pub fy_px: f64,
}

/// Calibrations keyed by (paired identity, lens id). Both are opaque strings.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Calibrations {
    entries: Vec<(String, String, LensCalibration)>,
}

impl Calibrations {
    /// Store or replace the calibration for one identity and lens.
    pub fn insert(&mut self, identity: &str, lens_id: &str, cal: LensCalibration) {
        self.entries.retain(|(i, l, _)| !(i == identity && l == lens_id));
        self.entries.push((identity.to_owned(), lens_id.to_owned(), cal));
    }

    /// The calibration for exactly this identity and lens, if any.
    pub fn get(&self, identity: &str, lens_id: &str) -> Option<&LensCalibration> {
        self.entries.iter().find(|(i, l, _)| i == identity && l == lens_id).map(|(_, _, c)| c)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GeometryError {
    LensMismatch { lens: String, stream: String },
    ZeroSize(&'static str),
    CropOutsideActiveArray { crop: Rect, active: Size },
    AspectMismatch { crop_aspect: f64, stream_aspect: f64 },
    InvalidCalibration(LensCalibration),
    LensNotInCaps,
    FovUnknown(&'static str),
}

impl GeometryError {
    /// True for errors the probe reports as broken geometry (FOV unknown is not one).
    pub fn is_broken_geometry(&self) -> bool {
        !matches!(self, GeometryError::FovUnknown(_))
    }
}

impl std::fmt::Display for GeometryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GeometryError::LensMismatch { lens, stream } => {
                write!(f, "broken geometry: stream is for lens {stream:?} but caps are for lens {lens:?}")
            }
            GeometryError::LensNotInCaps => {
                f.write_str("broken geometry: the phone's caps do not list the lens of this stream")
            }
            GeometryError::ZeroSize(what) => write!(f, "broken geometry: {what} has a zero dimension"),
            GeometryError::CropOutsideActiveArray { crop, active } => write!(
                f,
                "broken geometry: crop {}x{}+{}+{} lies outside the {}x{} active array",
                crop.width, crop.height, crop.x, crop.y, active.width, active.height
            ),
            GeometryError::AspectMismatch { crop_aspect, stream_aspect } => write!(
                f,
                "broken geometry: crop aspect {crop_aspect:.4} does not match stream aspect {stream_aspect:.4}"
            ),
            GeometryError::InvalidCalibration(c) => {
                write!(f, "calibration focal lengths must be positive, got fx={} fy={}", c.fx_px, c.fy_px)
            }
            GeometryError::FovUnknown(why) => write!(f, "FOV unknown: {why}; calibrate this lens"),
        }
    }
}

impl std::error::Error for GeometryError {}

/// The resolved geometry of one delivered stream.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamGeometry {
    lens_id: String,
    size: Size,
    crop: Rect,
    rotation: Rotation,
    mirrored: bool,
    stream_orientation: StreamOrientation,
    calibrated: bool,
    hfov_deg: f64,
    vfov_deg: f64,
    camera: CameraModel,
}

impl StreamGeometry {
    /// Resolve the camera model for `cfg`, delivered by `lens`.
    pub fn resolve(
        lens: &LensCaps,
        cfg: &ConfiguredStream,
        calibration: Option<&LensCalibration>,
    ) -> Result<StreamGeometry, GeometryError> {
        if lens.id != cfg.lens_id {
            return Err(GeometryError::LensMismatch { lens: lens.id.clone(), stream: cfg.lens_id.clone() });
        }
        let active = lens.active_array;
        let crop = cfg.crop;
        if active.width == 0 || active.height == 0 {
            return Err(GeometryError::ZeroSize("active array"));
        }
        if cfg.size.width == 0 || cfg.size.height == 0 {
            return Err(GeometryError::ZeroSize("stream size"));
        }
        if crop.width == 0 || crop.height == 0 {
            return Err(GeometryError::ZeroSize("crop"));
        }
        if u64::from(crop.x) + u64::from(crop.width) > u64::from(active.width)
            || u64::from(crop.y) + u64::from(crop.height) > u64::from(active.height)
        {
            return Err(GeometryError::CropOutsideActiveArray { crop, active });
        }

        // Frame 1, sensor orientation: swap delivered dimensions only when the
        // phone already rotated the stream upright by an odd number of quarter turns.
        let quarter = cfg.rotation.quarter_turns();
        let odd_turn = quarter % 2 == 1;
        let (sw, sh) = match cfg.stream_orientation {
            StreamOrientation::Upright if odd_turn => (f64::from(cfg.size.height), f64::from(cfg.size.width)),
            StreamOrientation::Upright | StreamOrientation::Sensor => {
                (f64::from(cfg.size.width), f64::from(cfg.size.height))
            }
        };
        let crop_aspect = f64::from(crop.width) / f64::from(crop.height);
        let stream_aspect = sw / sh;
        if ((crop_aspect - stream_aspect) / stream_aspect).abs() > ASPECT_TOLERANCE {
            return Err(GeometryError::AspectMismatch { crop_aspect, stream_aspect });
        }

        // Frame 0, active array pixels: focal lengths and the optical centre.
        let (fx_aa, fy_aa) = match calibration {
            Some(c) => {
                if !(c.fx_px.is_finite() && c.fx_px > 0.0 && c.fy_px.is_finite() && c.fy_px > 0.0) {
                    return Err(GeometryError::InvalidCalibration(*c));
                }
                (c.fx_px, c.fy_px)
            }
            None => metadata_focal_px(lens)?,
        };
        let (ox, oy) = (f64::from(active.width) * 0.5, f64::from(active.height) * 0.5);

        // Frame 1, sensor-oriented stream pixels: the crop (zoom and aspect crop)
        // scaled to the stream, applied once here.
        let (kx, ky) = (sw / f64::from(crop.width), sh / f64::from(crop.height));
        let (fx_s, fy_s) = (fx_aa * kx, fy_aa * ky);
        let (u, v) = ((ox - f64::from(crop.x)) * kx, (oy - f64::from(crop.y)) * ky);

        let fov_deg = |c: f64, f: f64, span: f64| ((c / f).atan() + ((span - c) / f).atan()).to_degrees();
        let (camera, hfov, vfov) = match cfg.stream_orientation {
            StreamOrientation::Upright => {
                // Frame 2, delivered upright pixels: the phone already rotated the pixels
                // clockwise, so only the focal axes swap and the centre moves. The
                // intrinsics are built in this frame, so `rotated_quarter_turns` is NOT
                // applied (that would rotate a second time).
                let (fx, fy, cx, cy) = match cfg.rotation {
                    Rotation::R0 => (fx_s, fy_s, u, v),
                    Rotation::R90 => (fy_s, fx_s, sh - v, u),
                    Rotation::R180 => (fx_s, fy_s, sw - u, sh - v),
                    Rotation::R270 => (fy_s, fx_s, v, sw - u),
                };
                let (w, h) = (f64::from(cfg.size.width), f64::from(cfg.size.height));
                let mut camera = CameraModel::from_intrinsics(w, h, fx, fy, cx, cy);
                // Frame 3, delivered pixels as transmitted: a mirrored stream is flipped
                // horizontally after rotation. Negating the pan row of `inv` (and moving the
                // centre) applies the mirror once; tilt is unchanged.
                if cfg.mirrored {
                    camera.inv[0] = -camera.inv[0];
                    camera.inv[1] = -camera.inv[1];
                    camera.cx = w - cx;
                }
                (camera, fov_deg(cx, fx, w), fov_deg(cy, fy, h))
            }
            StreamOrientation::Sensor => {
                // Delivered pixels stay in sensor orientation (Frame 1): rotate the
                // inverse intrinsic block clockwise so outputs are upright pan/tilt.
                let mut camera =
                    CameraModel::from_intrinsics(sw, sh, fx_s, fy_s, u, v).rotated_quarter_turns(quarter);
                // Mirror along the upright horizontal axis (sensor X for even turns,
                // sensor Y for odd turns) so Sensor matches Upright pixel-for-pixel.
                if cfg.mirrored {
                    camera.inv[0] = -camera.inv[0];
                    camera.inv[1] = -camera.inv[1];
                    if odd_turn {
                        camera.cy = sh - v;
                    } else {
                        camera.cx = sw - u;
                    }
                }
                let (hfov, vfov) = if odd_turn {
                    (fov_deg(v, fy_s, sh), fov_deg(u, fx_s, sw))
                } else {
                    (fov_deg(u, fx_s, sw), fov_deg(v, fy_s, sh))
                };
                (camera, hfov, vfov)
            }
        };
        Ok(StreamGeometry {
            lens_id: cfg.lens_id.clone(),
            size: cfg.size,
            crop,
            rotation: cfg.rotation,
            mirrored: cfg.mirrored,
            stream_orientation: cfg.stream_orientation,
            calibrated: calibration.is_some(),
            hfov_deg: hfov,
            vfov_deg: vfov,
            camera,
        })
    }

    pub fn camera(&self) -> CameraModel {
        self.camera
    }

    /// Effective horizontal FOV of the delivered stream, degrees.
    pub fn hfov_deg(&self) -> f64 {
        self.hfov_deg
    }

    /// Effective vertical FOV of the delivered stream, degrees.
    pub fn vfov_deg(&self) -> f64 {
        self.vfov_deg
    }

    /// True when a measured calibration, not lens metadata, set the focal length.
    pub fn calibrated(&self) -> bool {
        self.calibrated
    }

    pub fn stream_orientation(&self) -> StreamOrientation {
        self.stream_orientation
    }

    /// FNV-1a 64 over lens id, crop, stream size, rotation, mirror and orientation mode.
    pub fn geometry_id(&self) -> u64 {
        let mut h = Fnv(0xcbf2_9ce4_8422_2325);
        h.write(self.lens_id.as_bytes());
        h.write(&[0xff]);
        for n in
            [self.crop.x, self.crop.y, self.crop.width, self.crop.height, self.size.width, self.size.height]
        {
            h.write(&n.to_le_bytes());
        }
        h.write(&u16::from(self.rotation).to_le_bytes());
        h.write(&[u8::from(self.mirrored)]);
        h.write(&[match self.stream_orientation {
            StreamOrientation::Upright => 0,
            StreamOrientation::Sensor => 1,
        }]);
        h.0
    }

    /// True when tracking must reset: a different geometry id or camera model.
    pub fn differs_from(&self, other: &StreamGeometry) -> bool {
        self.geometry_id() != other.geometry_id() || self.camera != other.camera
    }
}

struct Fnv(u64);

impl Fnv {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// Focal lengths in active-array pixels from lens metadata. The physical size
/// spans the full pixel array, which has the same pixel pitch as the active array.
fn metadata_focal_px(lens: &LensCaps) -> Result<(f64, f64), GeometryError> {
    let f_mm = match lens.focal_lengths_mm.as_slice() {
        [] => return Err(GeometryError::FovUnknown("lens reports no focal length")),
        [f] => f64::from(*f),
        _ => {
            return Err(GeometryError::FovUnknown(
                "lens reports several focal lengths and none is known active",
            ))
        }
    };
    if !(f_mm.is_finite() && f_mm > 0.0) {
        return Err(GeometryError::FovUnknown("lens focal length is not positive"));
    }
    let Some([w_mm, h_mm]) = lens.physical_size_mm else {
        return Err(GeometryError::FovUnknown("lens reports no physical sensor size"));
    };
    let (w_mm, h_mm) = (f64::from(w_mm), f64::from(h_mm));
    if !(w_mm.is_finite() && w_mm > 0.0 && h_mm.is_finite() && h_mm > 0.0) {
        return Err(GeometryError::FovUnknown("physical sensor size is not positive"));
    }
    let pixels = match lens.pixel_array {
        Some(p) if p.width > 0 && p.height > 0 => p,
        _ => return Err(GeometryError::FovUnknown("lens reports no pixel array size")),
    };
    Ok((f_mm * f64::from(pixels.width) / w_mm, f_mm * f64::from(pixels.height) / h_mm))
}

#[cfg(test)]
mod tests {
    use super::super::types::{ColorMatrix, ColorRange, Facing, FpsRange, SensorTimebase};
    use super::*;

    const EPS: f64 = 1e-9;

    /// 4:3 sensor, 4000x3000 pixel and active array, 8x6 mm, 6 mm lens (exact in f32).
    fn lens(id: &str, facing: Facing) -> LensCaps {
        LensCaps {
            id: id.to_owned(),
            facing,
            active_array: Size { width: 4000, height: 3000 },
            sensor_orientation: Rotation::R90,
            physical_size_mm: Some([8.0, 6.0]),
            pixel_array: Some(Size { width: 4000, height: 3000 }),
            focal_lengths_mm: vec![6.0],
            max_digital_zoom: Some(8.0),
            ae_fps_ranges: vec![],
            modes: vec![],
            high_speed: vec![],
            stabilization_off_supported: true,
            timebase: SensorTimebase::Realtime,
        }
    }

    fn stream(
        lens_id: &str,
        crop: Rect,
        w: u32,
        h: u32,
        rotation: Rotation,
        mirrored: bool,
    ) -> ConfiguredStream {
        ConfiguredStream {
            lens_id: lens_id.to_owned(),
            size: Size { width: w, height: h },
            fps: FpsRange { min: 30, max: 30 },
            crop,
            rotation,
            mirrored,
            color_range: ColorRange::Limited,
            color_matrix: ColorMatrix::Bt709,
            encoder: "enc".to_owned(),
            geometry_id: 0,
            stream_orientation: StreamOrientation::Upright,
        }
    }

    fn full() -> Rect {
        Rect { x: 0, y: 0, width: 4000, height: 3000 }
    }

    /// Focal length in active-array pixels for the fixture lens: 6 mm * 4000 / 8 mm.
    const F_AA: f64 = 3000.0;

    fn resolve(cfg: &ConfiguredStream) -> StreamGeometry {
        StreamGeometry::resolve(&lens("cam-a", Facing::Back), cfg, None).unwrap()
    }

    #[test]
    fn centre_is_zero_and_right_edge_is_half_hfov() {
        let g = resolve(&stream("cam-a", full(), 1280, 960, Rotation::R0, false));
        let expected_hfov = 2.0 * (2000.0 / F_AA).atan().to_degrees();
        assert!((g.hfov_deg() - expected_hfov).abs() < EPS);
        let cam = g.camera();
        let (p, t) = cam.pixel_to_angle(640.0, 480.0);
        assert!(p.abs() < EPS && t.abs() < EPS);
        let (p, t) = cam.pixel_to_angle(1280.0, 480.0);
        assert!((p.to_degrees() - g.hfov_deg() / 2.0).abs() < EPS && t.abs() < EPS);
    }

    #[test]
    fn pixel_angle_pixel_round_trip() {
        let cam = resolve(&stream("cam-a", full(), 1280, 960, Rotation::R0, false)).camera();
        for &(x, y) in &[(0.0, 0.0), (100.0, 900.0), (1279.0, 3.0), (640.0, 480.0)] {
            let (p, t) = cam.pixel_to_angle(x, y);
            let (x2, y2) = cam.angle_to_pixel(p, t);
            assert!((x - x2).abs() < 1e-6 && (y - y2).abs() < 1e-6);
        }
    }

    #[test]
    fn wide_crop_of_4x3_sensor_keeps_hfov_and_narrows_vfov() {
        let g43 = resolve(&stream("cam-a", full(), 1280, 960, Rotation::R0, false));
        let crop = Rect { x: 0, y: 375, width: 4000, height: 2250 };
        let g169 = resolve(&stream("cam-a", crop, 1280, 720, Rotation::R0, false));
        assert!((g169.hfov_deg() - g43.hfov_deg()).abs() < EPS);
        assert!((g169.vfov_deg() - 2.0 * (1125.0 / F_AA).atan().to_degrees()).abs() < EPS);
        assert!(g169.vfov_deg() < g43.vfov_deg());
    }

    #[test]
    fn two_x_zoom_uses_atan_not_a_linear_guess() {
        let wide = resolve(&stream("cam-a", full(), 1280, 960, Rotation::R0, false));
        let crop = Rect { x: 1000, y: 750, width: 2000, height: 1500 };
        let zoom = resolve(&stream("cam-a", crop, 1280, 960, Rotation::R0, false));
        let half_tan = (wide.hfov_deg().to_radians() / 2.0).tan() / 2.0;
        let expected = 2.0 * half_tan.atan().to_degrees();
        assert!((zoom.hfov_deg() - expected).abs() < EPS);
        assert!((zoom.hfov_deg() - wide.hfov_deg() / 2.0).abs() > 1.0, "not linear");
        let (p, t) = zoom.camera().pixel_to_angle(640.0, 480.0);
        assert!(p.abs() < EPS && t.abs() < EPS);
    }

    #[test]
    fn mirrored_front_camera_flips_pan_sign_only() {
        let front = lens("selfie", Facing::Front);
        let plain = StreamGeometry::resolve(
            &front,
            &stream("selfie", full(), 960, 1280, Rotation::R270, false),
            None,
        )
        .unwrap();
        let mirror =
            StreamGeometry::resolve(&front, &stream("selfie", full(), 960, 1280, Rotation::R270, true), None)
                .unwrap();
        for &(x, y) in &[(100.0, 200.0), (900.0, 1100.0), (480.0, 50.0)] {
            let (p0, t0) = plain.camera().pixel_to_angle(x, y);
            let (p1, t1) = mirror.camera().pixel_to_angle(x, y);
            assert!((p0 + p1).abs() < EPS, "pan flips: {p0} vs {p1}");
            assert!((t0 - t1).abs() < EPS, "tilt unchanged");
        }
        assert!((plain.hfov_deg() - mirror.hfov_deg()).abs() < EPS);
    }

    #[test]
    fn quarter_turn_stream_swaps_the_sensor_axis_that_drives_pan() {
        let landscape = resolve(&stream("cam-a", full(), 1280, 960, Rotation::R0, false));
        let portrait = resolve(&stream("cam-a", full(), 960, 1280, Rotation::R90, false));
        assert!((portrait.hfov_deg() - landscape.vfov_deg()).abs() < EPS);
        assert!((portrait.vfov_deg() - landscape.hfov_deg()).abs() < EPS);
        let (p, t) = portrait.camera().pixel_to_angle(960.0, 640.0);
        assert!((p.to_degrees() - landscape.vfov_deg() / 2.0).abs() < EPS && t.abs() < EPS);

        // Anisotropic calibration: after a quarter turn the sensor's fy drives pan.
        let cal = LensCalibration { fx_px: 3000.0, fy_px: 4000.0 };
        let l = lens("cam-a", Facing::Back);
        let cfg = stream("cam-a", full(), 960, 1280, Rotation::R90, false);
        let g = StreamGeometry::resolve(&l, &cfg, Some(&cal)).unwrap();
        let fy_stream: f64 = 4000.0 * 960.0 / 3000.0;
        let (p, _) = g.camera().pixel_to_angle(960.0 / 2.0 + 100.0, 640.0);
        assert!((p - (100.0 / fy_stream).atan()).abs() < EPS);
    }

    #[test]
    fn missing_focal_length_or_sensor_size_is_fov_unknown() {
        let cfg = stream("cam-a", full(), 1280, 960, Rotation::R0, false);
        let mut no_focal = lens("cam-a", Facing::Back);
        no_focal.focal_lengths_mm.clear();
        let mut no_size = lens("cam-a", Facing::Back);
        no_size.physical_size_mm = None;
        let mut several = lens("cam-a", Facing::Back);
        several.focal_lengths_mm = vec![6.0, 12.0];
        let mut no_pixel_array = lens("cam-a", Facing::Back);
        no_pixel_array.pixel_array = None;
        for l in [&no_focal, &no_size, &several, &no_pixel_array] {
            let err = StreamGeometry::resolve(l, &cfg, None).unwrap_err();
            assert!(matches!(err, GeometryError::FovUnknown(_)), "{err}");
            assert!(!err.is_broken_geometry());
            assert!(err.to_string().starts_with("FOV unknown"));
        }
    }

    #[test]
    fn focal_length_uses_pixel_array_pitch_not_active_array() {
        // 8 mm over 4096 px is 1/512 mm per pixel, so 6 mm is 3072 px. The 4000 px
        // active array is a subset of that pixel array with the same pitch.
        let mut l = lens("cam-a", Facing::Back);
        l.pixel_array = Some(Size { width: 4096, height: 3072 });
        let g = StreamGeometry::resolve(&l, &stream("cam-a", full(), 1280, 960, Rotation::R0, false), None)
            .unwrap();
        // Full active crop: half width 2000 px, half height 1500 px at f = 3072 px.
        assert!((g.hfov_deg() - 2.0 * (2000.0f64 / 3072.0).atan().to_degrees()).abs() < EPS);
        assert!((g.vfov_deg() - 2.0 * (1500.0f64 / 3072.0).atan().to_degrees()).abs() < EPS);
        assert!((g.hfov_deg() - 66.13).abs() < 0.01, "{}", g.hfov_deg());
    }

    #[test]
    fn off_centre_crop_keeps_the_optical_axis_at_zero_angle() {
        // Top-right quadrant crop: the optical axis sits at the crop's bottom-left
        // corner, (0, 960) in sensor-oriented 1280x960 stream pixels.
        let l = lens("cam-a", Facing::Front);
        let crop = Rect { x: 2000, y: 0, width: 2000, height: 1500 };
        let (u, v, sw, sh) = (0.0, 960.0, 1280.0, 960.0);
        for (rot, mirrored) in [(Rotation::R90, true), (Rotation::R270, true), (Rotation::R180, false)] {
            let (w, h) = if rot.quarter_turns() % 2 == 1 { (960, 1280) } else { (1280, 960) };
            let g = StreamGeometry::resolve(&l, &stream("cam-a", crop, w, h, rot, mirrored), None).unwrap();
            let (x, y) = match rot {
                Rotation::R0 => (u, v),
                Rotation::R90 => (sh - v, u),
                Rotation::R180 => (sw - u, sh - v),
                Rotation::R270 => (v, sw - u),
            };
            let x = if mirrored { f64::from(w) - x } else { x };
            let (p, t) = g.camera().pixel_to_angle(x, y);
            assert!(p.abs() < EPS && t.abs() < EPS, "{rot:?} mirrored={mirrored}: {p} {t}");
        }
    }

    #[test]
    fn calibration_overrides_metadata() {
        let cfg = stream("cam-a", full(), 1280, 960, Rotation::R0, false);
        let cal = LensCalibration { fx_px: 2000.0, fy_px: 2000.0 };
        let mut no_meta = lens("cam-a", Facing::Back);
        no_meta.focal_lengths_mm.clear();
        no_meta.physical_size_mm = None;
        no_meta.pixel_array = None;
        for l in [lens("cam-a", Facing::Back), no_meta] {
            let g = StreamGeometry::resolve(&l, &cfg, Some(&cal)).unwrap();
            assert!(g.calibrated());
            assert!((g.hfov_deg() - 90.0).abs() < EPS, "2000 px half width at 2000 px focal is 45 deg");
        }
        let bad = LensCalibration { fx_px: 0.0, fy_px: 2000.0 };
        assert!(StreamGeometry::resolve(&lens("cam-a", Facing::Back), &cfg, Some(&bad)).is_err());
    }

    #[test]
    fn crop_outside_active_array_and_aspect_mismatch_are_rejected() {
        let l = lens("cam-a", Facing::Back);
        let outside = Rect { x: 1, y: 0, width: 4000, height: 3000 };
        let err =
            StreamGeometry::resolve(&l, &stream("cam-a", outside, 1280, 960, Rotation::R0, false), None)
                .unwrap_err();
        assert!(matches!(err, GeometryError::CropOutsideActiveArray { .. }) && err.is_broken_geometry());

        let err = StreamGeometry::resolve(&l, &stream("cam-a", full(), 1280, 720, Rotation::R0, false), None)
            .unwrap_err();
        assert!(matches!(err, GeometryError::AspectMismatch { .. }), "{err}");
        assert!(err.to_string().contains("aspect"));

        // A quarter-turned stream with landscape dimensions does not match the crop.
        let err =
            StreamGeometry::resolve(&l, &stream("cam-a", full(), 1280, 960, Rotation::R90, false), None)
                .unwrap_err();
        assert!(matches!(err, GeometryError::AspectMismatch { .. }));

        let err = StreamGeometry::resolve(&l, &stream("cam-a", full(), 0, 960, Rotation::R0, false), None)
            .unwrap_err();
        assert!(matches!(err, GeometryError::ZeroSize(_)));
        let err = StreamGeometry::resolve(&l, &stream("other", full(), 1280, 960, Rotation::R0, false), None)
            .unwrap_err();
        assert!(matches!(err, GeometryError::LensMismatch { .. }));
    }

    #[test]
    fn geometry_id_tracks_every_geometry_input() {
        let base_cfg = stream("cam-a", full(), 1280, 960, Rotation::R0, false);
        let base = resolve(&base_cfg);
        assert_eq!(base.geometry_id(), resolve(&base_cfg.clone()).geometry_id());
        assert!(!base.differs_from(&resolve(&base_cfg)));

        let zoom = resolve(&stream(
            "cam-a",
            Rect { x: 1000, y: 750, width: 2000, height: 1500 },
            1280,
            960,
            Rotation::R0,
            false,
        ));
        let rotated = resolve(&stream("cam-a", full(), 1280, 960, Rotation::R180, false));
        let mirrored = resolve(&stream("cam-a", full(), 1280, 960, Rotation::R0, true));
        let other_lens = StreamGeometry::resolve(
            &lens("cam-b", Facing::Back),
            &stream("cam-b", full(), 1280, 960, Rotation::R0, false),
            None,
        )
        .unwrap();
        for g in [&zoom, &rotated, &mirrored, &other_lens] {
            assert_ne!(g.geometry_id(), base.geometry_id());
            assert!(g.differs_from(&base));
        }

        let mut sensor_cfg = base_cfg.clone();
        sensor_cfg.stream_orientation = StreamOrientation::Sensor;
        let sensor = resolve(&sensor_cfg);
        assert_ne!(sensor.geometry_id(), base.geometry_id());
        assert!(sensor.differs_from(&base));
    }

    #[test]
    fn sensor_orientation_matches_upright_for_all_rotations_mirrors_and_crops() {
        let l = lens("cam-a", Facing::Front);
        let cal = LensCalibration { fx_px: 3000.0, fy_px: 4000.0 };
        let crop = Rect { x: 1200, y: 300, width: 2000, height: 1500 };
        let (sw, sh) = (1280u32, 960u32);
        let samples = [(0.0, 0.0), (120.0, 80.0), (640.0, 480.0), (1200.0, 900.0)];

        for rot in [Rotation::R0, Rotation::R90, Rotation::R180, Rotation::R270] {
            for mirrored in [false, true] {
                let (uw, uh) = if rot.quarter_turns() % 2 == 1 { (sh, sw) } else { (sw, sh) };
                let upright_cfg = stream("cam-a", crop, uw, uh, rot, mirrored);
                let mut sensor_cfg = stream("cam-a", crop, sw, sh, rot, mirrored);
                sensor_cfg.stream_orientation = StreamOrientation::Sensor;

                let upright = StreamGeometry::resolve(&l, &upright_cfg, Some(&cal)).unwrap();
                let sensor = StreamGeometry::resolve(&l, &sensor_cfg, Some(&cal)).unwrap();
                assert!((sensor.hfov_deg() - upright.hfov_deg()).abs() < EPS, "{rot:?} mirrored={mirrored}");
                assert!((sensor.vfov_deg() - upright.vfov_deg()).abs() < EPS, "{rot:?} mirrored={mirrored}");

                // Sensor-oriented pixels map to the exact same angles as their upright counterparts.
                for &(sx, sy) in &samples {
                    let (ux, uy) = match rot {
                        Rotation::R0 => (sx, sy),
                        Rotation::R90 => (f64::from(sh) - sy, sx),
                        Rotation::R180 => (f64::from(sw) - sx, f64::from(sh) - sy),
                        Rotation::R270 => (sy, f64::from(sw) - sx),
                    };
                    let (sx_eff, sy_eff) = if mirrored {
                        if rot.quarter_turns() % 2 == 0 {
                            (f64::from(sw) - sx, sy)
                        } else {
                            (sx, f64::from(sh) - sy)
                        }
                    } else {
                        (sx, sy)
                    };
                    let ux_eff = if mirrored { f64::from(uw) - ux } else { ux };
                    let (pu, tu) = upright.camera().pixel_to_angle(ux_eff, uy);
                    let (ps, ts) = sensor.camera().pixel_to_angle(sx_eff, sy_eff);
                    assert!(
                        (ps - pu).abs() < EPS && (ts - tu).abs() < EPS,
                        "{rot:?} mirrored={mirrored} ({sx},{sy}): ({ps},{ts}) vs ({pu},{tu})"
                    );
                }

                // Optical axis sits at (0, 0) in sensor coordinates (accounting for mirror axis).
                let ox_s = (f64::from(l.active_array.width) * 0.5 - f64::from(crop.x))
                    * (f64::from(sw) / f64::from(crop.width));
                let oy_s = (f64::from(l.active_array.height) * 0.5 - f64::from(crop.y))
                    * (f64::from(sh) / f64::from(crop.height));
                let (ox_eff, oy_eff) = if mirrored {
                    if rot.quarter_turns() % 2 == 0 {
                        (f64::from(sw) - ox_s, oy_s)
                    } else {
                        (ox_s, f64::from(sh) - oy_s)
                    }
                } else {
                    (ox_s, oy_s)
                };
                let (p0, t0) = sensor.camera().pixel_to_angle(ox_eff, oy_eff);
                assert!(p0.abs() < EPS && t0.abs() < EPS, "{rot:?} mirrored={mirrored}: {p0} {t0}");
            }
        }

        // Sensor-oriented R90 stream keeps landscape dimensions matching the crop; swapped is rejected.
        let mut portrait_sensor = stream("cam-a", full(), 960, 1280, Rotation::R90, false);
        portrait_sensor.stream_orientation = StreamOrientation::Sensor;
        let err = StreamGeometry::resolve(&l, &portrait_sensor, None).unwrap_err();
        assert!(matches!(err, GeometryError::AspectMismatch { .. }), "{err}");
    }

    #[test]
    fn calibration_lookup_is_per_identity_and_lens() {
        let mut cals = Calibrations::default();
        let cal = LensCalibration { fx_px: 2900.0, fy_px: 2900.0 };
        cals.insert("phone-1", "cam-a", cal);
        assert_eq!(cals.get("phone-1", "cam-a"), Some(&cal));
        assert_eq!(cals.get("phone-2", "cam-a"), None);
        assert_eq!(cals.get("phone-1", "cam-b"), None);
        let newer = LensCalibration { fx_px: 2950.0, fy_px: 2950.0 };
        cals.insert("phone-1", "cam-a", newer);
        assert_eq!(cals.get("phone-1", "cam-a"), Some(&newer));
    }
}
