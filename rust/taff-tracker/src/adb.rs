//! `adb reverse` so the phone app can dial the host over USB.

use std::process::Command;

pub fn reverse(adb: &str, port: u16) {
    let spec = format!("tcp:{port}");
    match Command::new(adb).args(["reverse", &spec, &spec]).output() {
        Ok(o) if o.status.success() => eprintln!("adb reverse {spec} ok"),
        Ok(o) => eprintln!("adb reverse {spec} failed: {}", String::from_utf8_lossy(&o.stderr).trim()),
        Err(e) => eprintln!("adb reverse {spec} not run ({adb}: {e})"),
    }
}
