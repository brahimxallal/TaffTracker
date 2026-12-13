//! TaffCam motion sensors (TAFFIMU1, src/sensors/phone_imu_protocol.py):
//! gyroscope samples mapped onto gimbal pan/tilt rates.
//!
//! Off by default. The simulator shows the gyro helps on fast direction
//! changes and costs some steadiness on slow walking, and the phone-axis to
//! gimbal-axis mapping depends on how the phone is mounted, so it is opt-in
//! (`--gyro pan=-z,tilt=x`) until checked on the real rig.

use std::io::Read;
use std::net::TcpListener;
use std::sync::mpsc::Sender;

use anyhow::{bail, Context, Result};

use crate::clock::{now_ns, OffsetEstimator};

pub const IMU_MAGIC: &[u8; 8] = b"TAFFIMU1";
/// `<8sHHQqHhHH` + 16 f32 = 36 + 64.
pub const IMU_PACKET_SIZE: usize = 100;
pub const SENSOR_GYROSCOPE: u16 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuSample {
    pub timestamp_ns: i64,
    pub sensor_type: u16,
    pub values: [f32; 3],
}

pub fn parse_imu(b: &[u8; IMU_PACKET_SIZE]) -> Result<ImuSample> {
    if &b[0..8] != IMU_MAGIC {
        bail!("invalid phone IMU magic");
    }
    let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    if u16_at(8) != 1 {
        bail!("unsupported phone IMU version {}", u16_at(8));
    }
    if (u16_at(10) as usize) < IMU_PACKET_SIZE {
        bail!("invalid phone IMU header size");
    }
    let count = u16_at(32);
    if !(1..=16).contains(&count) {
        bail!("invalid phone IMU values_count {count}");
    }
    let f = |i: usize| f32::from_le_bytes(b[36 + 4 * i..40 + 4 * i].try_into().unwrap());
    Ok(ImuSample {
        timestamp_ns: i64::from_le_bytes(b[20..28].try_into().unwrap()),
        sensor_type: u16_at(28),
        values: [f(0), if count > 1 { f(1) } else { 0.0 }, if count > 2 { f(2) } else { 0.0 }],
    })
}

/// Which phone axis (x=0, y=1, z=2) and sign feeds pan and tilt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisMap {
    pub pan: (usize, f64),
    pub tilt: (usize, f64),
}

impl AxisMap {
    /// Parse `pan=-z,tilt=x`.
    pub fn parse(s: &str) -> Result<Self> {
        let mut pan = None;
        let mut tilt = None;
        for part in s.split(',') {
            let (k, v) = part.split_once('=').context("expected key=axis")?;
            let (sign, axis) = match v.trim().strip_prefix('-') {
                Some(a) => (-1.0, a),
                None => (1.0, v.trim().trim_start_matches('+')),
            };
            let idx = match axis {
                "x" => 0,
                "y" => 1,
                "z" => 2,
                _ => bail!("axis must be x, y or z, got {axis}"),
            };
            match k.trim() {
                "pan" => pan = Some((idx, sign)),
                "tilt" => tilt = Some((idx, sign)),
                _ => bail!("key must be pan or tilt, got {k}"),
            }
        }
        Ok(Self { pan: pan.context("pan axis missing")?, tilt: tilt.context("tilt axis missing")? })
    }
}

/// (host_ns, pan_rate rad/s, tilt_rate rad/s)
pub type GyroMsg = (i64, f64, f64);

/// Accept TaffCam's sensor connection and forward gyro samples.
pub fn spawn(bind: String, port: u16, map: AxisMap, tx: Sender<GyroMsg>) -> Result<()> {
    let listener =
        TcpListener::bind((bind.as_str(), port)).with_context(|| format!("binding IMU port {port}"))?;
    std::thread::Builder::new().name("imu".into()).spawn(move || {
        let Ok((mut s, addr)) = listener.accept() else { return };
        eprintln!("imu: sensor stream from {addr}");
        s.set_nodelay(true).ok();
        let mut clock = OffsetEstimator::with(5_000_000_000, 2_000_000);
        let mut b = [0u8; IMU_PACKET_SIZE];
        while s.read_exact(&mut b).is_ok() {
            let Ok(m) = parse_imu(&b) else { continue };
            if m.sensor_type != SENSOR_GYROSCOPE {
                continue;
            }
            let t = clock.map_to_host(m.timestamp_ns, now_ns());
            let v = |(i, sgn): (usize, f64)| m.values[i] as f64 * sgn;
            if tx.send((t, v(map.pan), v(map.tilt))).is_err() {
                return;
            }
        }
        eprintln!("imu: sensor stream closed");
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gyro_packet() {
        let mut b = [0u8; IMU_PACKET_SIZE];
        b[0..8].copy_from_slice(IMU_MAGIC);
        b[8..10].copy_from_slice(&1u16.to_le_bytes());
        b[10..12].copy_from_slice(&(IMU_PACKET_SIZE as u16).to_le_bytes());
        b[20..28].copy_from_slice(&5_000i64.to_le_bytes());
        b[28..30].copy_from_slice(&SENSOR_GYROSCOPE.to_le_bytes());
        b[32..34].copy_from_slice(&3u16.to_le_bytes());
        for (i, v) in [0.1f32, -0.2, 0.3].iter().enumerate() {
            b[36 + 4 * i..40 + 4 * i].copy_from_slice(&v.to_le_bytes());
        }
        let m = parse_imu(&b).unwrap();
        assert_eq!(m.timestamp_ns, 5_000);
        assert_eq!(m.values, [0.1, -0.2, 0.3]);
    }

    #[test]
    fn axis_map_parses() {
        let m = AxisMap::parse("pan=-z,tilt=x").unwrap();
        assert_eq!(m.pan, (2, -1.0));
        assert_eq!(m.tilt, (0, 1.0));
        assert!(AxisMap::parse("pan=q,tilt=x").is_err());
    }
}
