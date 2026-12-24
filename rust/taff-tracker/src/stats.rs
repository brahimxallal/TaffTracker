//! Per-stage latency collection and the end-of-run table.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Write;

pub const LIVE_WINDOW: usize = 120;

pub const STAGES: [&str; 9] = [
    "exposure->received (est.)",
    "received->picked up",
    "preprocess",
    "inference",
    "decode",
    "tracking",
    "packet+send",
    "host total (received->sent)",
    "end-to-end (exposure->sent, est.)",
];

/// The stages that start at the exposure.
const FROM_EXPOSURE: [usize; 2] = [0, 8];

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTimes {
    pub ns: [i64; 9],
    /// Without a capture time the `FROM_EXPOSURE` stages start at the receipt instead.
    pub capture_known: bool,
}

pub struct Stats {
    rows: VecDeque<FrameTimes>,
    count: usize,
    full_report: bool,
    csv: Option<std::io::BufWriter<std::fs::File>>,
}

fn pct(sorted: &[i64], p: f64) -> i64 {
    if sorted.is_empty() {
        return 0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i]
}

impl Stats {
    pub fn new(csv_path: Option<&std::path::Path>, latency_test: bool) -> anyhow::Result<Self> {
        let csv = match csv_path {
            Some(p) => {
                let mut w = std::io::BufWriter::new(std::fs::File::create(p)?);
                let header: Vec<String> = STAGES.iter().map(|s| format!("\"{s} us\"")).collect();
                writeln!(w, "frame,{}", header.join(","))?;
                Some(w)
            }
            None => None,
        };
        let full_report = latency_test || csv.is_some();
        Ok(Self { rows: VecDeque::with_capacity(LIVE_WINDOW), count: 0, full_report, csv })
    }

    pub fn push(&mut self, t: FrameTimes) {
        if let Some(w) = self.csv.as_mut() {
            let cell = |(i, v): (usize, &i64)| {
                if t.capture_known || !FROM_EXPOSURE.contains(&i) {
                    format!("{:.1}", *v as f64 / 1e3)
                } else {
                    String::new()
                }
            };
            let cols: Vec<String> = t.ns.iter().enumerate().map(cell).collect();
            let _ = writeln!(w, "{},{}", self.count, cols.join(","));
        }
        if !self.full_report && self.rows.len() == LIVE_WINDOW {
            self.rows.pop_front();
        }
        self.rows.push_back(t);
        self.count += 1;
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn median(&self, stage: usize) -> i64 {
        let mut v: Vec<i64> = self.rows.iter().rev().take(LIVE_WINDOW).map(|r| r.ns[stage]).collect();
        v.sort_unstable();
        pct(&v, 0.5)
    }

    /// How many of the frames in the table have a known capture time, and how many do not.
    pub fn captures(&self, warmup: usize) -> (usize, usize) {
        let known = self.rows.iter().skip(warmup).filter(|r| r.capture_known).count();
        (known, self.rows.len().saturating_sub(warmup) - known)
    }

    /// Table in milliseconds, skipping the first `warmup` frames. If only some frames have a known
    /// capture time, the `FROM_EXPOSURE` rows come from those.
    pub fn table(&self, warmup: usize) -> String {
        let any_known = self.captures(warmup).0 > 0;
        let mut s = String::new();
        let _ = writeln!(s, "| stage | p50 ms | p95 ms | p99 ms | max ms |");
        let _ = writeln!(s, "|---|---|---|---|---|");
        for (i, name) in STAGES.iter().enumerate() {
            let known_only = any_known && FROM_EXPOSURE.contains(&i);
            let rows = self.rows.iter().skip(warmup).filter(|r| r.capture_known || !known_only);
            let mut v: Vec<i64> = rows.map(|r| r.ns[i]).collect();
            v.sort_unstable();
            let ms = |x: i64| x as f64 / 1e6;
            let _ = writeln!(
                s,
                "| {name} | {:.3} | {:.3} | {:.3} | {:.3} |",
                ms(pct(&v, 0.5)),
                ms(pct(&v, 0.95)),
                ms(pct(&v, 0.99)),
                ms(*v.last().unwrap_or(&0))
            );
        }
        s
    }

    pub fn flush(&mut self) {
        if let Some(w) = self.csv.as_mut() {
            let _ = w.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_stats_keep_a_bounded_window_and_lifetime_count() {
        let mut live = Stats::new(None, false).unwrap();
        let mut report = Stats::new(None, true).unwrap();
        for i in 0..1000 {
            let row = FrameTimes { ns: [i; 9], capture_known: true };
            live.push(row);
            report.push(row);
        }
        assert_eq!(live.len(), 1000);
        assert_eq!(live.rows.len(), LIVE_WINDOW);
        assert_eq!(report.rows.len(), 1000);
        assert_eq!(live.median(7), 940);
        assert_eq!(live.median(7), report.median(7));
    }

    #[test]
    fn percentiles() {
        let v: Vec<i64> = (1..=100).collect();
        assert_eq!(pct(&v, 0.5), 51);
        assert_eq!(pct(&v, 0.99), 99);
        let mut s = Stats::new(None, true).unwrap();
        for i in 0..10 {
            s.push(FrameTimes { ns: [i * 1_000_000; 9], capture_known: true });
        }
        assert!(s.table(0).contains("| preprocess | 5.000 |"));
    }

    /// A picture that took 9 ms on the PC, 30 ms after its capture if that is known.
    fn picture(capture_known: bool) -> FrameTimes {
        const MS: i64 = 1_000_000;
        let age = if capture_known { 30 * MS } else { 0 };
        FrameTimes { ns: [age, MS, MS, MS, MS, MS, MS, 9 * MS, age + 9 * MS], capture_known }
    }

    #[test]
    fn exposure_rows_leave_out_pictures_without_a_capture_time() {
        let table = |warmup: usize, known: &[bool]| {
            let mut s = Stats::new(None, true).unwrap();
            known.iter().for_each(|&known| s.push(picture(known)));
            (s.table(warmup), s.captures(warmup))
        };
        let (mixed, captures) = table(1, &[true, false, false, true, false]);
        assert_eq!(captures, (1, 3), "the warm-up does not count");
        for line in [
            "| exposure->received (est.) | 30.000 | 30.000 | 30.000 | 30.000 |",
            "| received->picked up | 1.000 | 1.000 | 1.000 | 1.000 |",
            "| host total (received->sent) | 9.000 | 9.000 | 9.000 | 9.000 |",
            "| end-to-end (exposure->sent, est.) | 39.000 | 39.000 | 39.000 | 39.000 |",
        ] {
            assert!(mixed.contains(line), "{line}\n{mixed}");
        }
        let (unknown, captures) = table(1, &[true, false, false]);
        assert_eq!(captures, (0, 2));
        assert!(
            unknown.contains("| exposure->received (est.) | 0.000 | 0.000 | 0.000 | 0.000 |"),
            "{unknown}"
        );
        assert!(unknown.contains("| end-to-end (exposure->sent, est.) | 9.000 |"), "{unknown}");
        assert_eq!(table(5, &[true, false]).1, (0, 0));
    }

    #[test]
    fn the_csv_leaves_the_cells_of_an_unknown_capture_time_empty() {
        let path = std::env::temp_dir().join(format!("taff-stats-{}.csv", std::process::id()));
        let mut s = Stats::new(Some(&path), false).unwrap();
        s.push(picture(true));
        s.push(picture(false));
        s.flush();
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let rows: Vec<&str> = text.lines().skip(1).collect();
        assert_eq!(
            rows,
            [
                "0,30000.0,1000.0,1000.0,1000.0,1000.0,1000.0,1000.0,9000.0,39000.0",
                "1,,1000.0,1000.0,1000.0,1000.0,1000.0,1000.0,9000.0,",
            ]
        );
    }
}
