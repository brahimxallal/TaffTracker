//! `cargo run --release -p taff-core --example sim`
//! Closed-loop aim error from the simulator (see `taff_core::sim`): no lead vs
//! IMM lead vs IMM lead with the phone gyro, across exposure-to-send latencies.
use taff_core::pipeline::TrackerConfig;
use taff_core::sim::{no_lead, run, GyroSim, PlantConfig, Scenario};

fn main() {
    println!("| scenario | exposure-to-send | tracker | RMS deg | p95 deg | max deg | within 1 deg | within 3 deg |");
    println!("|---|---|---|---|---|---|---|---|");
    for lat_ms in [5.0, 30.0, 60.0] {
        for sc in Scenario::ALL {
            let plant = PlantConfig { pipeline_latency_s: lat_ms * 1e-3, ..Default::default() };
            let rows = [
                ("no lead", plant, no_lead(TrackerConfig::default())),
                ("IMM lead", plant, TrackerConfig::default()),
                (
                    "IMM lead + gyro",
                    PlantConfig { gyro: Some(GyroSim::default()), ..plant },
                    TrackerConfig::default(),
                ),
            ];
            for (name, p, cfg) in rows {
                let s = run(sc, p, cfg);
                println!(
                    "| {} | {lat_ms:.0} ms | {name} | {:.2} | {:.2} | {:.1} | {:.0}% | {:.0}% |",
                    sc.name(),
                    s.rms_deg,
                    s.p95_deg,
                    s.max_deg,
                    s.within_1deg * 100.0,
                    s.within_3deg * 100.0
                );
            }
        }
    }
}
