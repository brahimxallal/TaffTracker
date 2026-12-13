//! `TAFF_SIM_TRACE=1 cargo run --release -p taff-core --example sim_trace -- zigzag 30 [clean]`
//! Prints every frame of one simulated run (for tuning). DEAD / TAU env vars set the servo plant.
use taff_core::pipeline::TrackerConfig;
use taff_core::sim::{run, PlantConfig, Scenario};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let sc = match a.get(1).map(|s| s.as_str()) {
        Some("zigzag") => Scenario::Zigzag,
        Some("dash") => Scenario::Dash,
        _ => Scenario::Walk,
    };
    let lat: f64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(5.0);
    let s = run(
        sc,
        {
            let mut p = PlantConfig { pipeline_latency_s: lat * 1e-3, ..Default::default() };
            if a.get(3).is_some_and(|x| x == "clean") {
                p.miss_prob = 0.0;
                p.occlusion = None;
            }
            if let Ok(g) = std::env::var("GYRO") {
                let v: Vec<f64> = g.split(',').map(|x| x.parse().unwrap()).collect();
                p.gyro = Some(taff_core::sim::GyroSim {
                    rate_hz: v[0],
                    noise_dps: v[1],
                    bias_dps: v[2],
                    latency_s: v[3],
                });
            }
            if let Ok(sd) = std::env::var("SEED") {
                p.seed = sd.parse().unwrap();
            }
            if let Ok(d) = std::env::var("DEAD") {
                p.servo_dead_s = d.parse().unwrap();
            }
            if let Ok(d) = std::env::var("TAU") {
                p.servo_tau_s = d.parse().unwrap();
            }
            p
        },
        {
            let mut c = TrackerConfig::default();
            if let Ok(l) = std::env::var("LEAD") {
                c.output.actuation_lead_s = l.parse().unwrap();
            }
            c
        },
    );
    println!("{s:?}");
}
