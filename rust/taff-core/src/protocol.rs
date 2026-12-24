//! Wire protocol shared with the ESP32-S3 firmware (`firmware/esp32s3_gimbal/src/protocol.c`).
//!
//! Byte-for-byte compatible with `src/shared/protocol.py`:
//! * v2 tracking packet, 21 bytes, header `0xBB`, little-endian,
//!   CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over bytes 1..=18.
//! * calibration packet, 10 bytes, header `0xCC` (USB only).
//!
//! Encoding is allocation-free and writes into a caller-owned `[u8; 21]`.

pub const HEADER_V2: u8 = 0xBB;
pub const PACKET_V2_SIZE: usize = 21;
pub const HEADER_CAL: u8 = 0xCC;
pub const CAL_PACKET_SIZE: usize = 10;

pub const CAL_CMD_SET_OFFSETS: u8 = 0x01;
pub const CAL_CMD_GET_OFFSETS: u8 = 0x02;
pub const CAL_CMD_RESET_DEFAULTS: u8 = 0x03;

/// Low two bits of the state byte.
pub const STATE_LOST: u8 = 0b00;
pub const STATE_PREDICTION: u8 = 0b01;
pub const STATE_MEASUREMENT: u8 = 0b10;
pub const STATE_CENTER: u8 = 0b11;
pub const FLAG_TARGET_ACQUIRED: u8 = 1 << 2;
pub const FLAG_HIGH_CONFIDENCE: u8 = 1 << 3;
pub const FLAG_FAST_MOTION: u8 = 1 << 4;
pub const FLAG_OCCLUSION_RECOVERY: u8 = 1 << 5;
/// Defined by the firmware. The Rust host never sets it (see DESIGN-RUST.md).
pub const FLAG_LASER_ON: u8 = 1 << 6;
/// Defined by the firmware. The Rust host never sets it (see DESIGN-RUST.md).
pub const FLAG_RELAY_ON: u8 = 1 << 7;
/// Bits the Rust host is allowed to emit in the state byte.
pub const HOST_STATE_MASK: u8 = 0b0011_1111;

pub const QUALITY_FLAG_MANUAL: u8 = 1 << 7;
pub const QUALITY_VALUE_MASK: u8 = QUALITY_FLAG_MANUAL - 1;

/// Table-driven CRC-16/CCITT-FALSE. Check value for b"123456789" is 0x29B1.
pub fn crc16_ccitt_false(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in data {
        crc = (crc << 8) ^ CRC_TABLE[(((crc >> 8) as u8) ^ b) as usize];
    }
    crc
}

const CRC_TABLE: [u16; 256] = build_crc_table();

const fn build_crc_table() -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// One v2 tracking command. Angles are an offset from servo centre.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TrackingPacketV2 {
    pub sequence: u16,
    pub timestamp_ms: u32,
    /// centidegrees
    pub pan: i16,
    /// centidegrees
    pub tilt: i16,
    /// centidegrees per second
    pub pan_vel: i16,
    /// centidegrees per second
    pub tilt_vel: i16,
    pub confidence: u8,
    pub state: u8,
    /// bits 0..6 quality (0-127), bit 7 manual mode
    pub quality: u8,
    /// host pipeline latency in ms, saturating at 255
    pub latency: u8,
}

#[inline]
pub fn clamp_i16(v: f64) -> i16 {
    if v.is_nan() {
        0
    } else {
        v.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16
    }
}

#[inline]
pub fn clamp_u8(v: f64) -> u8 {
    if v.is_nan() {
        0
    } else {
        v.round().clamp(0.0, 255.0) as u8
    }
}

impl TrackingPacketV2 {
    /// Serialise into `out`. Never allocates.
    #[inline]
    pub fn encode_into(&self, out: &mut [u8; PACKET_V2_SIZE]) {
        out[0] = HEADER_V2;
        out[1..3].copy_from_slice(&self.sequence.to_le_bytes());
        out[3..7].copy_from_slice(&self.timestamp_ms.to_le_bytes());
        out[7..9].copy_from_slice(&self.pan.to_le_bytes());
        out[9..11].copy_from_slice(&self.tilt.to_le_bytes());
        out[11..13].copy_from_slice(&self.pan_vel.to_le_bytes());
        out[13..15].copy_from_slice(&self.tilt_vel.to_le_bytes());
        out[15] = self.confidence;
        out[16] = self.state;
        out[17] = self.quality;
        out[18] = self.latency;
        let crc = crc16_ccitt_false(&out[1..19]);
        out[19..21].copy_from_slice(&crc.to_le_bytes());
    }

    pub fn encode(&self) -> [u8; PACKET_V2_SIZE] {
        let mut out = [0u8; PACKET_V2_SIZE];
        self.encode_into(&mut out);
        out
    }

    /// Returns `None` on wrong length, header or checksum.
    pub fn decode(data: &[u8]) -> Option<Self> {
        if data.len() != PACKET_V2_SIZE || data[0] != HEADER_V2 {
            return None;
        }
        let crc = u16::from_le_bytes([data[19], data[20]]);
        if crc != crc16_ccitt_false(&data[1..19]) {
            return None;
        }
        Some(Self {
            sequence: u16::from_le_bytes([data[1], data[2]]),
            timestamp_ms: u32::from_le_bytes([data[3], data[4], data[5], data[6]]),
            pan: i16::from_le_bytes([data[7], data[8]]),
            tilt: i16::from_le_bytes([data[9], data[10]]),
            pan_vel: i16::from_le_bytes([data[11], data[12]]),
            tilt_vel: i16::from_le_bytes([data[13], data[14]]),
            confidence: data[15],
            state: data[16],
            quality: data[17],
            latency: data[18],
        })
    }
}

/// Where the commanded angle came from on this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateSource {
    Lost,
    Prediction,
    Measurement,
    Center,
}

/// Same thresholds as `build_state_flags` in the Python host.
pub fn build_state_flags(
    source: StateSource,
    target_acquired: bool,
    confidence: f64,
    velocity_magnitude_dps: f64,
    occlusion_recovery: bool,
) -> u8 {
    let mut flags = match source {
        StateSource::Lost => STATE_LOST,
        StateSource::Prediction => STATE_PREDICTION,
        StateSource::Measurement => STATE_MEASUREMENT,
        StateSource::Center => STATE_CENTER,
    };
    if target_acquired {
        flags |= FLAG_TARGET_ACQUIRED;
    }
    if confidence > 0.7 {
        flags |= FLAG_HIGH_CONFIDENCE;
    }
    if velocity_magnitude_dps > 60.0 {
        flags |= FLAG_FAST_MOTION;
    }
    if occlusion_recovery {
        flags |= FLAG_OCCLUSION_RECOVERY;
    }
    flags & HOST_STATE_MASK
}

fn encode_cal(cmd: u8, pan_cd: i16, tilt_cd: i16) -> [u8; CAL_PACKET_SIZE] {
    let mut out = [0u8; CAL_PACKET_SIZE];
    out[0] = HEADER_CAL;
    out[1] = cmd;
    out[2..4].copy_from_slice(&pan_cd.to_le_bytes());
    out[4..6].copy_from_slice(&tilt_cd.to_le_bytes());
    // bytes 6..8 reserved = 0
    let crc = crc16_ccitt_false(&out[1..8]);
    out[8..10].copy_from_slice(&crc.to_le_bytes());
    out
}

pub fn encode_cal_set_offsets(pan_offset_deg: f64, tilt_offset_deg: f64) -> [u8; CAL_PACKET_SIZE] {
    encode_cal(CAL_CMD_SET_OFFSETS, clamp_i16(pan_offset_deg * 100.0), clamp_i16(tilt_offset_deg * 100.0))
}

pub fn encode_cal_get_offsets() -> [u8; CAL_PACKET_SIZE] {
    encode_cal(CAL_CMD_GET_OFFSETS, 0, 0)
}

pub fn encode_cal_reset_defaults() -> [u8; CAL_PACKET_SIZE] {
    encode_cal(CAL_CMD_RESET_DEFAULTS, 0, 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibrationResponse {
    pub command: u8,
    pub pan_offset_cd: i16,
    pub tilt_offset_cd: i16,
}

pub fn decode_cal_response(data: &[u8]) -> Option<CalibrationResponse> {
    if data.len() != CAL_PACKET_SIZE || data[0] != HEADER_CAL {
        return None;
    }
    let crc = u16::from_le_bytes([data[8], data[9]]);
    if crc != crc16_ccitt_false(&data[1..8]) {
        return None;
    }
    Some(CalibrationResponse {
        command: data[1],
        pan_offset_cd: i16::from_le_bytes([data[2], data[3]]),
        tilt_offset_cd: i16::from_le_bytes([data[4], data[5]]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_check_value() {
        assert_eq!(crc16_ccitt_false(b"123456789"), 0x29B1);
    }

    #[test]
    fn roundtrip_and_corruption() {
        let p = TrackingPacketV2 {
            sequence: 513,
            timestamp_ms: 123_456,
            pan: -1234,
            tilt: 567,
            pan_vel: 3000,
            tilt_vel: -42,
            confidence: 200,
            state: STATE_MEASUREMENT | FLAG_TARGET_ACQUIRED,
            quality: 99,
            latency: 4,
        };
        let bytes = p.encode();
        assert_eq!(TrackingPacketV2::decode(&bytes), Some(p));
        for i in 1..PACKET_V2_SIZE {
            let mut bad = bytes;
            bad[i] ^= 0x01;
            assert_eq!(TrackingPacketV2::decode(&bad), None, "flip at byte {i} not caught");
        }
        assert_eq!(TrackingPacketV2::decode(&bytes[..20]), None);
    }

    #[test]
    fn host_never_sets_aux_bits() {
        let f = build_state_flags(StateSource::Measurement, true, 0.99, 500.0, true);
        assert_eq!(f & (FLAG_LASER_ON | FLAG_RELAY_ON), 0);
        assert_eq!(f, 0b0011_1110);
    }

    #[test]
    fn cal_roundtrip() {
        let b = encode_cal_set_offsets(1.25, -0.5);
        let r = decode_cal_response(&b).unwrap();
        assert_eq!(r, CalibrationResponse { command: 1, pan_offset_cd: 125, tilt_offset_cd: -50 });
    }

    #[test]
    fn clamps() {
        assert_eq!(clamp_i16(1e9), i16::MAX);
        assert_eq!(clamp_i16(f64::NAN), 0);
        assert_eq!(clamp_u8(-3.0), 0);
        assert_eq!(clamp_u8(300.0), 255);
    }
}
