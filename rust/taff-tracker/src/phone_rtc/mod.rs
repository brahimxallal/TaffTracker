//! Optional `phone-rtc` source: TaffCam H.264 over local WebRTC (docs/ANDROID-CAMERA-DESIGN.md).
//!
//! Camera-only: this source never drives the gimbal. The modules here are pure
//! logic with offline tests, except `receiver` (feature `phone-rtc-gst`), which
//! runs the GStreamer media path.
#![allow(dead_code)]

#[cfg(feature = "phone-rtc-ws")]
pub mod announce;
pub mod caps;
pub mod frames;
pub mod geometry;
#[cfg(all(feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
pub mod host;
#[cfg(feature = "phone-rtc-ws")]
pub mod private_file;
pub mod probe;
pub mod proto;
#[cfg(feature = "phone-rtc-gst")]
pub mod receiver;
#[cfg(all(test, feature = "phone-rtc-gst", feature = "phone-rtc-ws"))]
mod reconnect_tests;
pub mod session;
#[cfg(feature = "phone-rtc-ws")]
pub mod signalling;
#[cfg(feature = "phone-rtc-gst")]
pub mod sps;
pub mod timing;
pub mod types;

use std::net::Ipv4Addr;

use serde::Deserialize;

/// `phone_rtc:` block of config.yaml.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct PhoneRtcCfg {
    /// Receiver jitter buffer latency (webrtcbin `latency`): how long to wait for a missing packet.
    /// Packets in order never wait. 20 ms are enough to ask the phone for a lost one again.
    pub jitter_latency_ms: u32,
    /// The chosen LAN interface as `a.b.c.d/prefix`.
    pub lan: Option<String>,
    pub select: caps::SelectPolicy,
}

impl Default for PhoneRtcCfg {
    fn default() -> Self {
        Self { jitter_latency_ms: 20, lan: None, select: caps::SelectPolicy::default() }
    }
}

/// Parses `a.b.c.d/prefix` into a LAN policy (loopback refused).
pub fn parse_lan(text: &str) -> anyhow::Result<session::LanPolicy> {
    let (addr, prefix) = text
        .trim()
        .split_once('/')
        .ok_or_else(|| anyhow::anyhow!("LAN must be written as a.b.c.d/prefix, e.g. 192.168.1.20/24"))?;
    let addr: Ipv4Addr = addr.parse().map_err(|_| anyhow::anyhow!("LAN address is not an IPv4 address"))?;
    let prefix: u8 = prefix.parse().map_err(|_| anyhow::anyhow!("LAN prefix is not a number"))?;
    session::LanPolicy::new(addr, prefix, false).map_err(|e| anyhow::anyhow!("LAN refused: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FileConfig;

    #[test]
    fn empty_yaml_gives_phone_rtc_defaults() {
        let c: FileConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(c.phone_rtc, PhoneRtcCfg::default());
        assert_eq!(c.phone_rtc.jitter_latency_ms, 20);
        assert!(c.phone_rtc.lan.is_none());
    }

    #[test]
    fn phone_rtc_block_overrides_defaults() {
        let c: FileConfig = serde_yaml::from_str(
            "phone_rtc:\n  jitter_latency_ms: 25\n  lan: 10.1.2.3/24\n  select:\n    max_candidates: 1\n",
        )
        .unwrap();
        assert_eq!(c.phone_rtc.jitter_latency_ms, 25);
        assert_eq!(c.phone_rtc.lan.as_deref(), Some("10.1.2.3/24"));
        assert_eq!(c.phone_rtc.select.max_candidates, 1);
        let p = parse_lan(c.phone_rtc.lan.as_deref().unwrap()).unwrap();
        assert!(p.contains(Ipv4Addr::new(10, 1, 2, 200)) && !p.contains(Ipv4Addr::new(10, 1, 3, 1)));
    }

    #[test]
    fn bad_lan_strings_are_rejected() {
        for bad in ["10.1.2.3", "10.1.2/24", "10.1.2.3/x", "10.1.2.3/4", "10.1.2.0/24", "::1/64"] {
            assert!(parse_lan(bad).is_err(), "{bad}");
        }
        assert!(parse_lan("10.1.2.3/24").is_ok());
    }
}
