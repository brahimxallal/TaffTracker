//! Phone wire formats checked against bytes packed by the Python host
//! (rust/tools/gen_golden.py -> taff-core/tests/golden.json).

use crate::capture::{parse_yuv_header, YUV_HEADER_SIZE};
use crate::imu::{parse_imu, IMU_PACKET_SIZE};

fn golden() -> serde_json::Value {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../taff-core/tests/golden.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn bytes(v: &serde_json::Value) -> Vec<u8> {
    v.as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8).collect()
}

#[test]
fn yuv_headers_match_python() {
    let g = golden();
    let cases = g["yuv_headers"].as_array().unwrap();
    assert!(!cases.is_empty());
    for c in cases {
        let b: [u8; YUV_HEADER_SIZE] = bytes(&c["bytes"]).try_into().unwrap();
        let h = parse_yuv_header(&b).unwrap();
        assert_eq!(h.width as u64, c["w"].as_u64().unwrap());
        assert_eq!(h.height as u64, c["h"].as_u64().unwrap());
        assert_eq!(h.pixel_format as u64, c["fmt"].as_u64().unwrap());
        assert_eq!(h.sequence, c["seq"].as_u64().unwrap());
        assert_eq!(h.timestamp_ns, c["ts"].as_i64().unwrap());
        assert_eq!(h.exposure_ns, c["exp"].as_i64().unwrap());
        assert_eq!(h.iso as i64, c["iso"].as_i64().unwrap());
        assert_eq!(h.focus_diopters as f64, c["focus"].as_f64().unwrap());
    }
}

#[test]
fn imu_packets_match_python() {
    let g = golden();
    for c in g["imu_packets"].as_array().unwrap() {
        let b: [u8; IMU_PACKET_SIZE] = bytes(&c["bytes"]).try_into().unwrap();
        let m = parse_imu(&b).unwrap();
        assert_eq!(m.timestamp_ns, c["ts"].as_i64().unwrap());
        assert_eq!(m.sensor_type, crate::imu::SENSOR_GYROSCOPE);
        for (i, v) in c["values"].as_array().unwrap().iter().enumerate() {
            assert_eq!(m.values[i], v.as_f64().unwrap() as f32);
        }
    }
}
