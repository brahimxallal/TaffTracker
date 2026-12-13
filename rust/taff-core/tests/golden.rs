//! Golden vectors from the Python host (`rust/tools/gen_golden.py`).
//! Regenerate with: `python rust/tools/gen_golden.py > rust/taff-core/tests/golden.json`

use serde_json::Value;
use taff_core::one_euro::OneEuro2;
use taff_core::pose::{aim_point, KeypointStabilizer, PoseSchema, PostprocessConfig};
use taff_core::protocol::{build_state_flags, StateSource, TrackingPacketV2};
use taff_core::types::Detection;

fn golden() -> Value {
    serde_json::from_str(include_str!("golden.json")).expect("golden.json parses")
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

#[test]
fn packets_are_byte_identical_to_python() {
    let g = golden();
    for case in g["packets"].as_array().unwrap() {
        let a = &case["args"];
        let p = TrackingPacketV2 {
            sequence: a["sequence"].as_u64().unwrap() as u16,
            timestamp_ms: a["timestamp_ms"].as_u64().unwrap() as u32,
            pan: a["pan"].as_i64().unwrap() as i16,
            tilt: a["tilt"].as_i64().unwrap() as i16,
            pan_vel: a["pan_vel"].as_i64().unwrap() as i16,
            tilt_vel: a["tilt_vel"].as_i64().unwrap() as i16,
            confidence: a["confidence"].as_u64().unwrap() as u8,
            state: a["state"].as_u64().unwrap() as u8,
            quality: a["quality"].as_u64().unwrap() as u8,
            latency: a["latency"].as_u64().unwrap() as u8,
        };
        let want: Vec<u8> =
            case["bytes"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8).collect();
        assert_eq!(p.encode().as_slice(), want.as_slice(), "args {a}");
        assert_eq!(TrackingPacketV2::decode(&want), Some(p));
    }
}

#[test]
fn state_flags_match_python() {
    let g = golden();
    for case in g["flags"].as_array().unwrap() {
        let src = match case["src"].as_str().unwrap() {
            "measurement" => StateSource::Measurement,
            "prediction" => StateSource::Prediction,
            "center" => StateSource::Center,
            _ => StateSource::Lost,
        };
        let got = build_state_flags(
            src,
            case["acq"].as_bool().unwrap(),
            f(&case["conf"]),
            f(&case["vel"]),
            case["occ"].as_bool().unwrap(),
        );
        assert_eq!(got as u64, case["flags"].as_u64().unwrap(), "{case}");
    }
}

#[test]
fn aim_point_matches_python_postprocess() {
    let g = golden();
    let cfg = PostprocessConfig::default();
    let human = PoseSchema::human();
    let dog = PoseSchema::dog();
    let mut stab_h = KeypointStabilizer::new(cfg.conf_ema_alpha);
    let mut stab_d = KeypointStabilizer::new(cfg.conf_ema_alpha);
    let mut worst = 0.0f64;
    for case in g["centroids"].as_array().unwrap() {
        let b = case["bbox"].as_array().unwrap();
        let mut det =
            Detection::new([f(&b[0]) as f32, f(&b[1]) as f32, f(&b[2]) as f32, f(&b[3]) as f32], 0.9);
        let kps = case["kps"].as_array().unwrap();
        for (i, kp) in kps.iter().enumerate() {
            let kp = kp.as_array().unwrap();
            det.keypoints[i] = [f(&kp[0]) as f32, f(&kp[1]) as f32, f(&kp[2]) as f32];
        }
        det.num_keypoints = kps.len();
        let (schema, stab) = match case["kind"].as_str().unwrap() {
            "human" => (&human, &mut stab_h),
            _ => (&dog, &mut stab_d),
        };
        let use_stab = case["stab"].as_bool().unwrap();
        let ap = aim_point(&det, schema, if use_stab { Some(stab) } else { None }, &cfg);
        let err = (ap.x as f64 - f(&case["x"])).abs().max((ap.y as f64 - f(&case["y"])).abs());
        worst = worst.max(err);
        assert!(
            err < 1e-2,
            "kind {} stab {use_stab}: rust ({}, {}) python ({}, {})",
            case["kind"],
            ap.x,
            ap.y,
            case["x"],
            case["y"]
        );
    }
    eprintln!("aim point worst abs error vs python: {worst:.2e} px");
}

#[test]
fn one_euro_matches_python() {
    let g = golden();
    // Same parameters as gen_golden.py.
    let mut flt = OneEuro2::new(10.0, 0.2, 1.0);
    let mut worst = 0.0f64;
    for case in g["one_euro"].as_array().unwrap() {
        let t_ns = (f(&case["t"]) * 1e9).round() as i64;
        let x = case["x"].as_array().unwrap();
        let y = case["y"].as_array().unwrap();
        let (gx, gy) = flt.filter(f(&x[0]), f(&x[1]), t_ns);
        let err = (gx - f(&y[0])).abs().max((gy - f(&y[1])).abs());
        worst = worst.max(err);
        // Timestamps are rounded to whole nanoseconds on the Rust side.
        let tol = 1e-6 * (1.0 + f(&y[0]).abs().max(f(&y[1]).abs()));
        assert!(err < tol, "rust ({gx}, {gy}) python {y:?}");
    }
    eprintln!("one euro worst abs error vs python: {worst:.2e}");
}
