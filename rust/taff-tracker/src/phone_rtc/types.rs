//! Shared vocabulary for the `phone-rtc` source (docs/ANDROID-CAMERA-DESIGN.md).
//!
//! Plain data with serde derives. No I/O, no clocks, and no branch on a
//! manufacturer, model, camera ID, SSID or IP: IDs are opaque strings.

use serde::{Deserialize, Serialize};

/// Bumped on every mode change. Callbacks, timing records and frames that
/// carry an older value are stale and must be dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Generation(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Facing {
    Back,
    Front,
    External,
    #[serde(other)]
    Unknown,
}

/// Clockwise rotation in degrees. On the wire it is the integer 0, 90, 180 or 270.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "u16", into = "u16")]
pub enum Rotation {
    R0,
    R90,
    R180,
    R270,
}

impl Rotation {
    pub fn quarter_turns(self) -> i32 {
        match self {
            Rotation::R0 => 0,
            Rotation::R90 => 1,
            Rotation::R180 => 2,
            Rotation::R270 => 3,
        }
    }
}

impl TryFrom<u16> for Rotation {
    type Error = String;

    fn try_from(deg: u16) -> Result<Self, String> {
        match deg {
            0 => Ok(Rotation::R0),
            90 => Ok(Rotation::R90),
            180 => Ok(Rotation::R180),
            270 => Ok(Rotation::R270),
            other => Err(format!("rotation must be 0, 90, 180 or 270, got {other}")),
        }
    }
}

impl From<Rotation> for u16 {
    fn from(r: Rotation) -> u16 {
        r.quarter_turns() as u16 * 90
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

/// A rectangle in active-array pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FpsRange {
    pub min: u32,
    pub max: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorRange {
    Limited,
    Full,
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorMatrix {
    Bt601,
    Bt709,
    #[serde(other)]
    Unknown,
}

/// Camera2 `SENSOR_INFO_TIMESTAMP_SOURCE`. Only `Realtime` sensor times can be
/// mapped to the host clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SensorTimebase {
    Realtime,
    #[serde(other)]
    Unknown,
}

/// Whether a frame's capture time was mapped to the host clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingLabel {
    Mapped,
    Unknown,
}

/// One encoder-surface size a lens offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModeCaps {
    pub size: Size,
    /// Camera2 minimum frame duration. `None` (or a value <= 0 on the wire)
    /// means unknown: the rate must be measured, never assumed.
    #[serde(default, with = "ns_opt")]
    pub min_frame_duration_ns: Option<i64>,
}

/// A size/rate pair advertised for constrained high-speed capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HighSpeedMode {
    pub size: Size,
    pub fps: FpsRange,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LensCaps {
    /// Opaque Camera2 ID. Never parsed, never compared against a known value.
    pub id: String,
    pub facing: Facing,
    pub active_array: Size,
    pub sensor_orientation: Rotation,
    /// `SENSOR_INFO_PHYSICAL_SIZE` (width, height) in millimetres. It spans
    /// `pixel_array`, not `active_array`.
    #[serde(default)]
    pub physical_size_mm: Option<[f32; 2]>,
    /// `SENSOR_INFO_PIXEL_ARRAY_SIZE`: the full array `physical_size_mm` spans.
    #[serde(default)]
    pub pixel_array: Option<Size>,
    #[serde(default)]
    pub focal_lengths_mm: Vec<f32>,
    #[serde(default)]
    pub max_digital_zoom: Option<f32>,
    #[serde(default)]
    pub ae_fps_ranges: Vec<FpsRange>,
    #[serde(default)]
    pub modes: Vec<ModeCaps>,
    #[serde(default)]
    pub high_speed: Vec<HighSpeedMode>,
    /// True when video stabilization can be switched off (or is absent).
    #[serde(default)]
    pub stabilization_off_supported: bool,
    pub timebase: SensorTimebase,
}

/// What an AVC encoder reports for one size.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncoderSizeCaps {
    pub size: Size,
    /// Highest supported rate at this size. `None` means the size is rejected.
    #[serde(default)]
    pub max_fps: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncoderCaps {
    pub name: String,
    pub hardware: bool,
    #[serde(default)]
    pub low_latency: bool,
    pub bitrate_min_bps: u32,
    pub bitrate_max_bps: u32,
    #[serde(default)]
    pub sizes: Vec<EncoderSizeCaps>,
}

/// The `caps` message payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhoneCaps {
    #[serde(default)]
    pub lenses: Vec<LensCaps>,
    #[serde(default)]
    pub encoders: Vec<EncoderCaps>,
    /// Opaque app/OS capability revision. A change invalidates cached settings.
    pub capability_revision: String,
}

/// The `select` message payload: what the PC asks for. A request is never a
/// measurement; the phone answers with `ConfiguredStream`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModeRequest {
    pub lens_id: String,
    pub size: Size,
    pub fps: u32,
    #[serde(default)]
    pub high_speed: bool,
    pub bitrate_bps: u32,
}

/// Whether delivered stream pixels are already rotated upright by the phone
/// or remain in the camera sensor's native orientation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamOrientation {
    /// Delivered pixels have already been rotated clockwise by `rotation`.
    #[default]
    Upright,
    /// Delivered pixels remain in the camera sensor's native orientation
    /// (for example, Camera2 feeding a MediaCodec input Surface directly).
    Sensor,
}

impl StreamOrientation {
    pub fn is_upright(&self) -> bool {
        matches!(self, StreamOrientation::Upright)
    }
}

/// The `configured` message payload: what the phone actually applied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfiguredStream {
    pub lens_id: String,
    pub size: Size,
    pub fps: FpsRange,
    /// Stream crop in active-array pixels (zoom and aspect crop included).
    pub crop: Rect,
    /// Clockwise rotation already applied (`Upright`) or still needed (`Sensor`).
    pub rotation: Rotation,
    pub mirrored: bool,
    pub color_range: ColorRange,
    pub color_matrix: ColorMatrix,
    pub encoder: String,
    pub geometry_id: u64,
    /// Omitted on the wire when `Upright` to preserve v1 golden vectors.
    #[serde(default, skip_serializing_if = "StreamOrientation::is_upright")]
    pub stream_orientation: StreamOrientation,
}

/// serde adapter: an `i64` nanosecond value as a decimal string on the wire.
pub mod ns {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &i64, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(v)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<i64, D::Error> {
        let text = String::deserialize(d)?;
        text.parse().map_err(|_| serde::de::Error::custom("expected a decimal nanosecond string"))
    }
}

/// serde adapter: `Option<i64>` nanoseconds as a decimal string or null.
/// Values <= 0 read as `None`.
pub mod ns_opt {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Option<i64>, s: S) -> Result<S::Ok, S::Error> {
        match v {
            Some(n) => s.collect_str(n),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<i64>, D::Error> {
        let Some(text) = Option::<String>::deserialize(d)? else { return Ok(None) };
        let n: i64 =
            text.parse().map_err(|_| serde::de::Error::custom("expected a decimal nanosecond string"))?;
        Ok((n > 0).then_some(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_is_degrees_on_the_wire() {
        assert_eq!(serde_json::to_string(&Rotation::R270).unwrap(), "270");
        assert_eq!(serde_json::from_str::<Rotation>("90").unwrap(), Rotation::R90);
        assert!(serde_json::from_str::<Rotation>("45").is_err());
    }

    #[test]
    fn unknown_or_zero_frame_duration_reads_as_unknown() {
        let size = r#"{"width":1280,"height":720}"#;
        let missing: ModeCaps = serde_json::from_str(&format!(r#"{{"size":{size}}}"#)).unwrap();
        let zero: ModeCaps =
            serde_json::from_str(&format!(r#"{{"size":{size},"min_frame_duration_ns":"0"}}"#)).unwrap();
        let known: ModeCaps =
            serde_json::from_str(&format!(r#"{{"size":{size},"min_frame_duration_ns":"16666666"}}"#))
                .unwrap();
        assert_eq!(missing.min_frame_duration_ns, None);
        assert_eq!(zero.min_frame_duration_ns, None);
        assert_eq!(known.min_frame_duration_ns, Some(16_666_666));
    }

    #[test]
    fn unknown_enum_text_does_not_fail_the_message() {
        assert_eq!(serde_json::from_str::<Facing>(r#""periscope""#).unwrap(), Facing::Unknown);
        assert_eq!(serde_json::from_str::<SensorTimebase>(r#""boottime""#).unwrap(), SensorTimebase::Unknown);
    }

    #[test]
    fn stream_orientation_omits_default_and_round_trips_sensor() {
        let base = ConfiguredStream {
            lens_id: "0".into(),
            size: Size { width: 1280, height: 720 },
            fps: FpsRange { min: 30, max: 30 },
            crop: Rect { x: 0, y: 0, width: 1280, height: 720 },
            rotation: Rotation::R90,
            mirrored: false,
            color_range: ColorRange::Limited,
            color_matrix: ColorMatrix::Bt709,
            encoder: "enc".into(),
            geometry_id: 1,
            stream_orientation: StreamOrientation::Upright,
        };
        let json = serde_json::to_string(&base).unwrap();
        assert!(!json.contains("stream_orientation"), "{json}");
        assert_eq!(serde_json::from_str::<ConfiguredStream>(&json).unwrap(), base);

        let sensor = ConfiguredStream { stream_orientation: StreamOrientation::Sensor, ..base };
        let json_s = serde_json::to_string(&sensor).unwrap();
        assert!(json_s.contains(r#""stream_orientation":"sensor""#), "{json_s}");
        assert_eq!(serde_json::from_str::<ConfiguredStream>(&json_s).unwrap(), sensor);
    }
}
