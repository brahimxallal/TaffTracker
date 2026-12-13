//! Per-stage latency collection and the end-of-run table.

use std::fmt::Write as _;
use std::io::Write;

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

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameTimes {
    pub ns: [i64; 9],
}

pub struct Stats {
    rows: Vec<FrameTimes>,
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
    pub fn new(csv_path: Option<&std::path::Path>) -> anyhow::Result<Self> {
        let csv = match csv_path {
            Some(p) => {
                let mut w = std::io::BufWriter::new(std::fs::File::create(p)?);
                let header: Vec<String> = STAGES.iter().map(|s| format!("\"{s} us\"")).collect();
                writeln!(w, "frame,{}", header.join(","))?;
                Some(w)
            }
            None => None,
        };
        Ok(Self { rows: Vec::with_capacity(8192), csv })
    }

    pub fn push(&mut self, t: FrameTimes) {
        if let Some(w) = self.csv.as_mut() {
            let cols: Vec<String> = t.ns.iter().map(|v| format!("{:.1}", *v as f64 / 1e3)).collect();
            let _ = writeln!(w, "{},{}", self.rows.len(), cols.join(","));
        }
        self.rows.push(t);
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn median(&self, stage: usize, last: usize) -> i64 {
        let n = self.rows.len();
        let mut v: Vec<i64> = self.rows[n.saturating_sub(last)..].iter().map(|r| r.ns[stage]).collect();
        v.sort_unstable();
        pct(&v, 0.5)
    }

    /// Table in milliseconds, skipping the first `warmup` frames.
    pub fn table(&self, warmup: usize) -> String {
        let rows = &self.rows[warmup.min(self.rows.len())..];
        let mut s = String::new();
        let _ = writeln!(s, "| stage | p50 ms | p95 ms | p99 ms | max ms |");
        let _ = writeln!(s, "|---|---|---|---|---|");
        for (i, name) in STAGES.iter().enumerate() {
            let mut v: Vec<i64> = rows.iter().map(|r| r.ns[i]).collect();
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
    fn percentiles() {
        let v: Vec<i64> = (1..=100).collect();
        assert_eq!(pct(&v, 0.5), 51);
        assert_eq!(pct(&v, 0.99), 99);
        let mut s = Stats::new(None).unwrap();
        for i in 0..10 {
            s.push(FrameTimes { ns: [i * 1_000_000; 9] });
        }
        assert!(s.table(0).contains("| preprocess | 5.000 |"));
    }
}
