//! The subset of the Python host's `config.yaml` that the Rust host uses.
//!
//! The same file drives both hosts. Unknown keys are ignored, every key has
//! the Python default, so an older or newer config.yaml still loads.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;
use taff_core::camera::CameraModel;
use taff_core::pipeline::TrackerConfig;
use taff_core::pose::PoseSchema;

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct FileConfig {
    pub target: Target,
    pub source: String,
    pub camera: CameraCfg,
    pub phone_camera: PhoneCameraCfg,
    pub phone_imu: PhoneImuCfg,
    pub comms: CommsCfg,
    pub gimbal: GimbalCfg,
    pub models: ModelsCfg,
}

#[derive(Debug, Clone, Copy, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Target {
    #[default]
    Human,
    Dog,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct CameraCfg {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Horizontal field of view (deg), measured.
    pub fov: f64,
    pub capture_width: u32,
    pub capture_height: u32,
}

impl Default for CameraCfg {
    fn default() -> Self {
        Self { width: 640, height: 640, fps: 60, fov: 66.2, capture_width: 640, capture_height: 480 }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct PhoneCameraCfg {
    pub bind_host: String,
    pub frame_port: u16,
    pub control_port: u16,
    pub adb_reverse_enabled: bool,
    pub adb_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub exposure_ns: Option<i64>,
    pub iso: Option<i64>,
}

impl Default for PhoneCameraCfg {
    fn default() -> Self {
        Self {
            bind_host: "127.0.0.1".into(),
            frame_port: 27183,
            control_port: 27184,
            adb_reverse_enabled: true,
            adb_path: "adb".into(),
            width: 480,
            height: 360,
            fps: 30,
            exposure_ns: None,
            iso: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct PhoneImuCfg {
    pub enabled: bool,
    pub bind_host: String,
    pub sensor_port: u16,
    pub adb_reverse_enabled: bool,
    pub adb_path: String,
}

impl Default for PhoneImuCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            bind_host: "127.0.0.1".into(),
            sensor_port: 27185,
            adb_reverse_enabled: true,
            adb_path: "adb".into(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct CommsCfg {
    pub channel: String,
    pub serial_port: String,
    pub baud_rate: u32,
    pub udp_host: String,
    pub udp_port: u16,
    pub udp_redundancy: u32,
    pub enabled: bool,
}

impl Default for CommsCfg {
    fn default() -> Self {
        Self {
            channel: "auto".into(),
            serial_port: "COM4".into(),
            baud_rate: 921_600,
            udp_host: "192.168.4.1".into(),
            udp_port: 6000,
            udp_redundancy: 1,
            enabled: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct GimbalCfg {
    pub invert_pan: bool,
    pub invert_tilt: bool,
    pub pan_limit_deg: f64,
    pub tilt_limit_deg: f64,
}

impl Default for GimbalCfg {
    fn default() -> Self {
        Self { invert_pan: false, invert_tilt: true, pan_limit_deg: 110.0, tilt_limit_deg: 73.0 }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ModelsCfg {
    pub image_size: u32,
    pub engine_dir: String,
}

impl Default for ModelsCfg {
    fn default() -> Self {
        Self { image_size: 640, engine_dir: "engines".into() }
    }
}

impl FileConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        serde_yaml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Tracker settings: Rust defaults (tuned in simulation) plus the
    /// hardware facts from config.yaml (directions, limits, target kind).
    pub fn tracker_config(&self) -> TrackerConfig {
        let schema = match self.target {
            Target::Human => PoseSchema::human(),
            Target::Dog => PoseSchema::dog(),
        };
        let mut c = TrackerConfig { schema, ..TrackerConfig::default() };
        c.output.invert_pan = self.gimbal.invert_pan;
        c.output.invert_tilt = self.gimbal.invert_tilt;
        c.output.pan_limit_deg = self.gimbal.pan_limit_deg;
        c.output.tilt_limit_deg = self.gimbal.tilt_limit_deg;
        c
    }

    /// Pinhole model for a source frame of `w` x `h` pixels.
    pub fn camera_model(&self, w: u32, h: u32) -> CameraModel {
        CameraModel::from_hfov(w, h, self.camera.fov)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_the_repo_config_yaml() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.yaml");
        if !path.exists() {
            return; // crate used outside the repo
        }
        let c = FileConfig::load(&path).expect("config.yaml parses");
        assert!(c.camera.fov > 10.0 && c.camera.fov < 170.0);
        assert!(c.comms.baud_rate > 0);
        assert!(c.gimbal.pan_limit_deg > 0.0);
        let t = c.tracker_config();
        assert_eq!(t.output.invert_tilt, c.gimbal.invert_tilt);
    }

    #[test]
    fn empty_yaml_gives_defaults() {
        let c: FileConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(c.camera.fov, 66.2);
        assert_eq!(c.phone_camera.frame_port, 27183);
        assert_eq!(c.target, Target::Human);
    }
}
