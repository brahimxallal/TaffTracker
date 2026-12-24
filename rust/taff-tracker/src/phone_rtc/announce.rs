//! Announces the signalling port over DNS-SD, so that the app finds the PC again after the PC's address
//! changed. The announcement grants nothing: the phone still checks the pinned certificate and the
//! pairing challenge.

use std::collections::HashMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr};
use std::time::Duration;

use mdns_sd::{DaemonStatus, IfKind, ServiceDaemon, ServiceInfo};

/// The type the app browses for (`RtcNsdHint.kt`).
const SERVICE_TYPE: &str = "_taffrtc._tcp.local.";
const STATUS_TIMEOUT: Duration = Duration::from_secs(2);
const GOODBYE_TIMEOUT: Duration = Duration::from_millis(500);

/// The names are a fixed prefix and a random number, so that they say nothing about this PC or its user.
fn service(address: Ipv4Addr, port: u16, id: u32) -> mdns_sd::Result<ServiceInfo> {
    let name = format!("taff-{id:08x}");
    let host = format!("{name}.local.");
    let no_txt = None::<HashMap<String, String>>;
    ServiceInfo::new(SERVICE_TYPE, &name, &host, IpAddr::V4(address), port, no_txt)
}

/// Why there is no announcement. What mdns-sd reports can name an address, so only the failed step is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnounceError {
    Start,
    Interface,
    Register,
}

impl fmt::Display for AnnounceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Start => "cannot announce this PC over DNS-SD (is UDP port 5353 in use?)",
            Self::Interface => "cannot announce this PC over DNS-SD (no multicast on the LAN interface)",
            Self::Register => "cannot announce this PC over DNS-SD (the service was refused)",
        })
    }
}

/// The service stays announced for as long as this lives.
pub struct Announcer {
    daemon: ServiceDaemon,
}

impl fmt::Debug for Announcer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Announcer")
    }
}

impl Announcer {
    /// Announces `port` at `address`, on the interface that has this address and on no other.
    pub fn start(address: Ipv4Addr, port: u16) -> Result<Self, AnnounceError> {
        let mut id = [0; 4];
        getrandom::getrandom(&mut id).map_err(|_| AnnounceError::Start)?;
        let service = service(address, port, u32::from_ne_bytes(id)).map_err(|_| AnnounceError::Register)?;
        let daemon = ServiceDaemon::new().map_err(|_| AnnounceError::Start)?;
        // From here on an early return stops the daemon again.
        let announcer = Self { daemon };
        announcer.use_only(address)?;
        announcer.daemon.register(service).map_err(|_| AnnounceError::Register)?;
        Ok(announcer)
    }

    fn use_only(&self, address: Ipv4Addr) -> Result<(), AnnounceError> {
        let address = IpAddr::V4(address);
        let daemon = &self.daemon;
        daemon
            .disable_interface(IfKind::All)
            .and_then(|()| daemon.enable_interface(IfKind::Addr(address)))
            .map_err(|_| AnnounceError::Start)?;
        let status = daemon.status().ok().and_then(|reply| reply.recv_timeout(STATUS_TIMEOUT).ok());
        let Some(DaemonStatus::Running(state)) = status else { return Err(AnnounceError::Start) };
        if !state.ipv4_socket().is_bound() {
            return Err(AnnounceError::Start);
        }
        let joined = state
            .enabled_intfs()
            .iter()
            .filter_map(|interface| interface.ipv4())
            .any(|membership| membership.is_joined() && membership.addrs().contains(&address));
        if joined {
            Ok(())
        } else {
            Err(AnnounceError::Interface)
        }
    }
}

/// A normal end withdraws the service: the daemon says goodbye for it before it answers. Ctrl+C and a crash
/// do not, so that stopping the program stays immediate. Phones then keep the record until it expires.
impl Drop for Announcer {
    fn drop(&mut self) {
        if let Ok(done) = self.daemon.shutdown() {
            let _ = done.recv_timeout(GOODBYE_TIMEOUT);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use mdns_sd::ServiceEvent;

    use super::*;

    #[test]
    fn the_service_names_the_port_and_one_address_and_nothing_of_this_pc() {
        // A documentation address.
        let address = Ipv4Addr::new(198, 51, 100, 7);
        let info = service(address, 50123, 0x00ab_cdef).unwrap();
        assert_eq!(info.get_type(), "_taffrtc._tcp.local.");
        assert_eq!(info.get_port(), 50123);
        assert_eq!(info.get_addresses().iter().collect::<Vec<_>>(), [&IpAddr::V4(address)]);
        assert!(!info.is_addr_auto(), "no other address of this PC may join");
        assert_eq!(info.get_properties().len(), 0);
        assert_eq!(info.get_fullname(), "taff-00abcdef._taffrtc._tcp.local.");
        assert_eq!(info.get_hostname(), "taff-00abcdef.local.");
        let names = format!("{} {}", info.get_fullname(), info.get_hostname()).to_lowercase();
        for variable in ["COMPUTERNAME", "USERNAME", "HOSTNAME", "USER"] {
            if let Ok(value) = std::env::var(variable) {
                let value = value.to_lowercase();
                assert!(value.is_empty() || !names.contains(&value), "a name contains {variable}");
            }
        }
    }

    #[test]
    fn debug_and_display_hold_no_address() {
        // Port 0, not 5353: nothing is registered or sent.
        let announcer = Announcer { daemon: ServiceDaemon::new_with_port(0).unwrap() };
        assert_eq!(format!("{announcer:?}"), "Announcer");
        for error in [AnnounceError::Start, AnnounceError::Interface, AnnounceError::Register] {
            let text = format!("{error} | {error:?}");
            let has_address = text
                .split(|c: char| !(c.is_ascii_digit() || c == '.'))
                .any(|word| word.parse::<Ipv4Addr>().is_ok());
            assert!(!has_address, "{text}");
            assert!(!error.to_string().contains('\n'), "one line");
        }
    }

    /// Run with TAFF_TEST_LAN=a.b.c.d/prefix, the LAN interface. No assertion prints it.
    #[test]
    #[ignore = "opens UDP port 5353 and needs TAFF_TEST_LAN"]
    fn a_browser_finds_the_service_and_sees_it_withdrawn() {
        let lan = std::env::var("TAFF_TEST_LAN").expect("set TAFF_TEST_LAN to a.b.c.d/prefix");
        let address = crate::phone_rtc::parse_lan(&lan).expect("TAFF_TEST_LAN").address();
        // A documentation address, which no interface has.
        let elsewhere = Announcer::start(Ipv4Addr::new(192, 0, 2, 1), 1).map(|_| ());
        assert_eq!(elsewhere, Err(AnnounceError::Interface));

        let browser = ServiceDaemon::new().unwrap();
        let events = browser.browse(SERVICE_TYPE).unwrap();
        let next =
            |deadline: Instant| events.recv_timeout(deadline.saturating_duration_since(Instant::now())).ok();
        let announcer = Announcer::start(address, 50123).unwrap();

        let deadline = Instant::now() + Duration::from_secs(10);
        let found = loop {
            match next(deadline).expect("the service was not found within 10 s") {
                ServiceEvent::ServiceResolved(info) if info.port == 50123 => break info,
                _ => {}
            }
        };
        assert!(found.fullname.starts_with("taff-"));
        assert_eq!(found.addresses.len(), 1, "number of addresses");
        assert!(found.get_addresses_v4().contains(&address), "not the LAN address");
        assert_eq!(found.txt_properties.len(), 0);

        drop(announcer);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match next(deadline).expect("the service was not withdrawn within 10 s") {
                ServiceEvent::ServiceRemoved(_, name) if name == found.fullname => break,
                _ => {}
            }
        }
        let _ = browser.shutdown();
    }
}
