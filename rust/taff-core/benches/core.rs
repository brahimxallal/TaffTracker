//! Criterion benchmarks for every host stage that runs without hardware.
//! Run: `cargo bench -p taff-core` (numbers are for the machine that runs them).

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use taff_core::assoc::{AssocConfig, PrimaryTracker};
use taff_core::camera::CameraModel;
use taff_core::gimbal::{GimbalEstimator, GyroFusionConfig, ServoModelConfig};
use taff_core::imm::{Imm, ImmConfig};
use taff_core::pose::{aim_point, KeypointStabilizer, PoseSchema, PostprocessConfig};
use taff_core::protocol::{crc16_ccitt_false, TrackingPacketV2, PACKET_V2_SIZE};
use taff_core::types::{Detection, Detections, FrameTiming};
use taff_core::yolo::{Decoder, Layout, Letterbox};
use taff_core::TrackerCore;

const W: f32 = 1280.0;
const H: f32 = 720.0;

/// A person at (cx, cy) with a plausible COCO-17 pose.
fn person(cx: f32, cy: f32, score: f32) -> Detection {
    let mut d = Detection::new([cx - 60.0, cy - 40.0, cx + 60.0, cy + 260.0], score);
    let offs: [(f32, f32); 17] = [
        (0.0, 0.0),
        (-8.0, -6.0),
        (8.0, -6.0),
        (-16.0, -2.0),
        (16.0, -2.0),
        (-30.0, 40.0),
        (30.0, 40.0),
        (-40.0, 90.0),
        (40.0, 90.0),
        (-42.0, 140.0),
        (42.0, 140.0),
        (-20.0, 150.0),
        (20.0, 150.0),
        (-22.0, 200.0),
        (22.0, 200.0),
        (-22.0, 250.0),
        (22.0, 250.0),
    ];
    for (i, (dx, dy)) in offs.iter().enumerate() {
        d.keypoints[i] = [cx + dx, cy + dy, 0.85];
    }
    d.num_keypoints = 17;
    d
}

/// Raw YOLO-pose output [1, 56, 8400] with `hits` confident anchors.
fn raw_output(anchors: usize, hits: usize) -> Vec<f32> {
    let ch = 5 + 17 * 3;
    let mut out = vec![0.0f32; ch * anchors];
    let mut seed = 0x2545_f491u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32) / (u32::MAX as f32)
    };
    for a in 0..anchors {
        out[a] = rnd() * 640.0;
        out[anchors + a] = rnd() * 640.0;
        out[2 * anchors + a] = 20.0 + rnd() * 100.0;
        out[3 * anchors + a] = 40.0 + rnd() * 200.0;
        out[4 * anchors + a] = rnd() * 0.2; // below threshold
        for c in 5..ch {
            out[c * anchors + a] = rnd() * 640.0;
        }
    }
    // a cluster of overlapping hits (exercises NMS) around two people
    for h in 0..hits {
        let a = (h * 97) % anchors;
        let (x, y) = if h % 2 == 0 { (200.0, 300.0) } else { (420.0, 280.0) };
        out[a] = x + h as f32 * 0.5;
        out[anchors + a] = y;
        out[2 * anchors + a] = 80.0;
        out[3 * anchors + a] = 220.0;
        out[4 * anchors + a] = 0.5 + 0.4 * rnd();
    }
    out
}

fn bench_protocol(c: &mut Criterion) {
    let buf = [0x5Au8; PACKET_V2_SIZE];
    c.bench_function("protocol/crc16_18B", |b| b.iter(|| crc16_ccitt_false(black_box(&buf[1..19]))));

    // 256 different packets per iteration, reported per packet.
    let pkts: Vec<TrackingPacketV2> = (0..256u32)
        .map(|i| TrackingPacketV2 {
            sequence: i as u16,
            timestamp_ms: i * 17,
            pan: (i * 37) as i16,
            tilt: -(i as i16),
            pan_vel: 300,
            tilt_vel: -20,
            confidence: 200,
            state: 0x11,
            quality: 100,
            latency: 4,
        })
        .collect();
    let mut g = c.benchmark_group("protocol");
    g.throughput(Throughput::Elements(pkts.len() as u64));
    g.bench_function("encode_packet_v2", |b| {
        let mut out = [0u8; PACKET_V2_SIZE];
        b.iter(|| {
            let mut acc = 0u16;
            for p in black_box(&pkts) {
                p.encode_into(&mut out);
                acc ^= u16::from_le_bytes([out[19], out[20]]);
            }
            black_box(acc)
        })
    });
    g.finish();
}

fn bench_aim(c: &mut Criterion) {
    let det = person(640.0, 200.0, 0.9);
    let schema = PoseSchema::human();
    let cfg = PostprocessConfig::default();
    let mut stab = KeypointStabilizer::new(cfg.conf_ema_alpha);
    c.bench_function("pose/aim_point_human_stabilized", |b| {
        b.iter(|| aim_point(black_box(&det), &schema, Some(&mut stab), &cfg))
    });
}

fn bench_imm(c: &mut Criterion) {
    let mut imm = Imm::new(ImmConfig::default());
    let mut t = 0i64;
    for k in 0..10 {
        t = k * 16_666_667;
        imm.update(t, 0.01 * k as f64, 0.0);
    }
    c.bench_function("imm/update_2model_2axis", |b| {
        b.iter(|| {
            t += 16_666_667;
            imm.update(t, black_box(0.2), black_box(0.01))
        })
    });
    let t0 = t;
    c.bench_function("imm/predict_at", |b| b.iter(|| imm.predict_at(black_box(t0 + 40_000_000))));
}

fn bench_assoc(c: &mut Criterion) {
    let mut dets = Detections::default();
    for i in 0..6 {
        dets.push(person(150.0 + 180.0 * i as f32, 250.0, 0.5 + 0.07 * i as f32));
    }
    let mut trk = PrimaryTracker::new(AssocConfig::default(), W, H);
    for _ in 0..5 {
        trk.step(dets.as_slice(), (0.0, 0.0));
    }
    c.bench_function("assoc/step_6_people_locked", |b| {
        b.iter(|| trk.step(black_box(dets.as_slice()), (1.0, 0.0)))
    });
}

fn bench_yolo(c: &mut Criterion) {
    let lb = Letterbox::fit(W as u32, H as u32, 640);
    let out = raw_output(8400, 40);
    let mut dec = Decoder::new(Layout::Raw { anchors: 8400 }, 17, 0.25, 0.7);
    let mut dets = Detections::default();
    c.bench_function("yolo/decode_raw_8400x56_nms", |b| {
        b.iter(|| dec.decode(black_box(&out), &lb, &mut dets))
    });

    let rows = 300;
    let mut e2e = vec![0.0f32; rows * (6 + 51)];
    for r in 0..5 {
        let o = r * 57;
        e2e[o..o + 6].copy_from_slice(&[
            100.0 + 80.0 * r as f32,
            100.0,
            160.0 + 80.0 * r as f32,
            400.0,
            0.8,
            0.0,
        ]);
    }
    let mut dec2 = Decoder::new(Layout::EndToEnd { rows }, 17, 0.25, 0.7);
    c.bench_function("yolo/decode_end2end_300", |b| b.iter(|| dec2.decode(black_box(&e2e), &lb, &mut dets)));
}

fn bench_gimbal(c: &mut Criterion) {
    let mut g = GimbalEstimator::new(ServoModelConfig::default(), GyroFusionConfig::default());
    g.reset(0);
    let mut t = 0i64;
    c.bench_function("gimbal/advance_16ms_and_query", |b| {
        b.iter(|| {
            t += 16_666_667;
            g.record_command(t, 0.1, 0.05, 0.5, 0.0);
            g.advance_to(t);
            g.angle_at(t - 30_000_000)
        })
    });
}

fn bench_pipeline(c: &mut Criterion) {
    let cam = CameraModel::from_hfov(W as u32, H as u32, 70.0);
    let mut dets = Detections::default();
    for i in 0..4 {
        dets.push(person(300.0 + 200.0 * i as f32, 220.0, 0.6 + 0.1 * i as f32));
    }
    let mut core = TrackerCore::new(Default::default(), cam);
    let mut t = 0i64;
    for _ in 0..30 {
        t += 16_666_667;
        core.step(dets.as_slice(), FrameTiming { exposure_mid_ns: t - 8_000_000, received_ns: t }, t);
    }
    // One frame of the whole tracking core: aim point, association, gimbal
    // model, IMM update, lead prediction and packet encode.
    c.bench_function("pipeline/tracker_step_4_people", |b| {
        b.iter(|| {
            t += 16_666_667;
            black_box(core.step(
                black_box(dets.as_slice()),
                FrameTiming { exposure_mid_ns: t - 8_000_000, received_ns: t },
                t,
            ))
        })
    });
}

criterion_group!(
    benches,
    bench_protocol,
    bench_aim,
    bench_imm,
    bench_assoc,
    bench_yolo,
    bench_gimbal,
    bench_pipeline
);
criterion_main!(benches);
