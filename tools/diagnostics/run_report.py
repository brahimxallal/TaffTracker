"""Regenerate local JSON/CSV summaries: python -m tools.diagnostics.run_report RUN_DIR."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


def percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {f"p{p}": ordered[max(0, math.ceil(len(ordered) * p / 100) - 1)] for p in (50, 95, 99)}


def write_report(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    if str(run_dir).startswith(("//", "\\\\")):
        raise ValueError("run reports require a local directory")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("unsupported manifest schema version")
    counts: Counter = Counter()
    ages: list[float] = []
    maxima: dict[str, int] = {}
    transport_counters_final = None
    with (run_dir / "events.jsonl").open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if i >= manifest["limits"]["max_events"]:
                raise ValueError("event budget exceeded")
            event = json.loads(line)
            if "transport_counters_final" in event:
                transport_counters_final = bool(event["transport_counters_final"])
            counts[event["kind"]] += 1
            if event.get("capture_age_ms") is not None:
                ages.append(float(event["capture_age_ms"]))
            for name in (
                "detector_runs",
                "processed_frames",
                "producer_drops",
                "consumer_skips",
                "reconnects",
                "clipping_count",
                "safe_stops",
            ):
                if event.get(name) is not None:
                    maxima[name] = max(maxima.get(name, 0), int(event[name]))
    processed = maxima.get("processed_frames", 0)
    report = {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "status": manifest["status"],
        "config_hash": manifest["config_hash"],
        "clocks": manifest["clocks"],
        "source_clock_domains": manifest.get("source_clock_domains", []),
        "clipping_scope": manifest.get("clipping_scope"),
        "safe_stop_scope": manifest.get("safe_stop_scope"),
        "reconnect_scope": manifest.get("reconnect_scope"),
        "transport_counters_final": transport_counters_final,
        "event_counts": dict(sorted(counts.items())),
        "events_dropped": manifest["events_dropped"],
        "capture_age_ms": percentiles(ages),
        "sample_scope": "bounded recorded telemetry; omitted events are not reconstructed",
        "detector_duty": maxima.get("detector_runs", 0) / processed if processed else None,
        "producer_drops": maxima.get("producer_drops"),
        "consumer_skips": maxima.get("consumer_skips"),
        "reconnects": maxima.get("reconnects"),
        "clipping_count": maxima.get("clipping_count"),
        "safe_stops": maxima.get("safe_stops") if transport_counters_final is True else None,
        "safe_stop_attempts": maxima.get("safe_stops")
        if transport_counters_final is True
        else None,
        "observed_safe_stop_attempts": maxima.get("safe_stops"),
        "watchdog_observations": counts.get("watchdog"),
    }
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    with (run_dir / "report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("metric", "value"))
        for key, value in sorted(report.items()):
            writer.writerow((key, json.dumps(value, sort_keys=True)))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    report = write_report(args.run_dir)
    print(f"Local run {report['status']}: report.json and report.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
