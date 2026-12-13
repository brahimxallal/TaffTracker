//! `cargo run --release -p taff-core --example sim_tune`
//! Grid search of the main predictor settings on the simulator (all
//! scenarios, several seeds, 30 ms exposure-to-send, with and without gyro).
use taff_core::pipeline::TrackerConfig;
use taff_core::sim::{run, GyroSim, PlantConfig, Scenario};

fn score(cfg: &TrackerConfig, gyro: bool) -> (f64, [f64; 3]) {
    let mut per = [0.0; 3];
    for (k, sc) in Scenario::ALL.iter().enumerate() {
        for seed in 1..=3 {
            let p = PlantConfig {
                pipeline_latency_s: 0.030,
                seed,
                gyro: gyro.then(GyroSim::default),
                ..Default::default()
            };
            per[k] += run(*sc, p, cfg.clone()).rms_deg / 3.0;
        }
    }
    (per.iter().sum::<f64>() / 3.0, per)
}

fn main() {
    let mut rows = Vec::new();
    for lead in [0.035, 0.048, 0.061] {
        for sw in [0.5, 1.0, 3.0] {
            for qc in [0.05, 0.25, 1.0] {
                for qa in [16.0, 64.0, 256.0] {
                    for ts in [0.006, 0.012, 0.020] {
                        let mut c = TrackerConfig::default();
                        c.output.actuation_lead_s = lead;
                        c.imm.switch_rate_hz = sw;
                        c.imm.q_calm = qc;
                        c.imm.q_agile = qa;
                        c.gimbal_timing_sigma_s = ts;
                        c.gimbal_timing_sigma_gyro_s = ts / 4.0;
                        let (a, pa) = score(&c, false);
                        let (b, pb) = score(&c, true);
                        rows.push((a + b, a, b, pa, pb, lead, sw, qc, qa, ts));
                    }
                }
            }
        }
    }
    rows.sort_by(|x, y| x.0.total_cmp(&y.0));
    println!("total  no-gyro(walk zig dash)        gyro(walk zig dash)          lead  sw  q_calm q_agile timing_sigma");
    for r in rows.iter().take(12) {
        println!(
            "{:.3}  {:.3} ({:.2} {:.2} {:.2})  {:.3} ({:.2} {:.2} {:.2})  {:.3} {:.1} {:.2} {:.0} {:.3}",
            r.0, r.1, r.3[0], r.3[1], r.3[2], r.2, r.4[0], r.4[1], r.4[2], r.5, r.6, r.7, r.8, r.9
        );
    }
    let d = TrackerConfig::default();
    let (a, pa) = score(&d, false);
    let (b, pb) = score(&d, true);
    println!(
        "default: {:.3}  {:.3} ({:.2} {:.2} {:.2})  {:.3} ({:.2} {:.2} {:.2})",
        a + b,
        a,
        pa[0],
        pa[1],
        pa[2],
        b,
        pb[0],
        pb[1],
        pb[2]
    );
}
