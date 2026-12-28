//! Packet sinks: USB CDC serial (preferred), WiFi UDP, or nothing.

use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use taff_core::protocol::PACKET_V2_SIZE;

/// ESP32 HTTP `/status` port used for silent L2/ARP bridge warmup and idle keepalive.
const ESP32_KEEPALIVE_PORT: u16 = 8080;
/// Refresh interval while idle (45 s << 300 s IEEE 802.1D bridge MAC aging timeout).
const KEEPALIVE_INTERVAL_MS: u64 = 45_000;
/// Only send idle keepalives once UDP tracking has been quiet for at least 5 s.
const KEEPALIVE_IDLE_QUIET_MS: u64 = 5_000;
/// Per-attempt TCP connect timeout when waking an aged-out L2 bridge entry.
const PROBE_CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);

/// Shared readiness signal exposed by `UdpSink` so `main.rs` can ensure the LAN/Wi-Fi
/// bridge has learned the ESP32's MAC *before* Frame 1 of `--self-cal` starts.
pub struct LinkReadiness {
    state: Mutex<(bool, bool)>, // (done, ok)
    cv: Condvar,
}

impl LinkReadiness {
    fn new() -> Self {
        Self { state: Mutex::new((false, false)), cv: Condvar::new() }
    }

    fn mark(&self, ok: bool) {
        let mut g = self.state.lock().unwrap();
        g.0 = true;
        g.1 = ok;
        self.cv.notify_all();
    }

    /// Wait up to `timeout` for the initial target link warmup to finish.
    /// Returns immediately if already warm; returns `true` if the target replied.
    pub fn wait(&self, timeout: Duration) -> bool {
        let mut g = self.state.lock().unwrap();
        let deadline = Instant::now() + timeout;
        while !g.0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (ng, res) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = ng;
            if res.timed_out() {
                break;
            }
        }
        g.1
    }
}

/// Probe `(ip, ESP32_KEEPALIVE_PORT)` over TCP to refresh both the router's L2 MAC
/// bridge table and the host OS ARP cache. Both HTTP 200 and TCP RST prove the target
/// transmitted a frame back over Wi-Fi, instantly refreshing L2/ARP.
fn probe_target_l2(ip: IpAddr) -> bool {
    let addr = SocketAddr::new(ip, ESP32_KEEPALIVE_PORT);
    match TcpStream::connect_timeout(&addr, PROBE_CONNECT_TIMEOUT) {
        Ok(mut stream) => {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(600)));
            let _ = stream.set_write_timeout(Some(Duration::from_millis(600)));
            let _ = stream.write_all(
                b"GET /status HTTP/1.0\r\nHost: taff\r\nConnection: close\r\n\r\n",
            );
            let mut buf = [0u8; 128];
            let _ = stream.read(&mut buf);
            true
        }
        Err(e) if e.kind() == ErrorKind::ConnectionRefused => true,
        Err(_) => false,
    }
}

struct KeepaliveGuard {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for KeepaliveGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub trait Sink {
    fn name(&self) -> String;
    fn send(&mut self, packet: &[u8; PACKET_V2_SIZE]) -> Result<()>;
    /// Optional readiness handle that resolves once the target LAN/Wi-Fi L2 path is warm.
    fn readiness(&self) -> Option<Arc<LinkReadiness>> {
        None
    }
}

pub struct NullSink;

impl Sink for NullSink {
    fn name(&self) -> String {
        "none (packets built, not sent)".into()
    }
    fn send(&mut self, _p: &[u8; PACKET_V2_SIZE]) -> Result<()> {
        Ok(())
    }
}

pub struct SerialSink {
    port: Box<dyn serialport::SerialPort>,
    label: String,
}

impl SerialSink {
    pub fn open(path: &str, baud: u32) -> Result<Self> {
        let port = serialport::new(path, baud)
            .timeout(Duration::from_millis(20))
            .open()
            .with_context(|| format!("opening serial {path}"))?;
        Ok(Self { port, label: format!("serial {path} @ {baud}") })
    }
}

impl Sink for SerialSink {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn send(&mut self, p: &[u8; PACKET_V2_SIZE]) -> Result<()> {
        self.port.write_all(p).context("serial write")?;
        self.port.flush().context("serial flush")?;
        Ok(())
    }
}

pub struct UdpSink {
    sock: UdpSocket,
    redundancy: u32,
    label: String,
    opened_at: Instant,
    last_send_ms: Arc<AtomicU64>,
    readiness: Option<Arc<LinkReadiness>>,
    _keepalive: Option<KeepaliveGuard>,
}

impl UdpSink {
    pub fn open(host: &str, port: u16, redundancy: u32) -> Result<Self> {
        let sock = UdpSocket::bind("0.0.0.0:0")?;
        sock.connect((host, port)).with_context(|| format!("udp {host}:{port}"))?;
        // A congested Wi-Fi link must never stall capture or queue retries.
        sock.set_nonblocking(true).context("nonblocking UDP")?;
        let opened_at = Instant::now();
        let last_send_ms = Arc::new(AtomicU64::new(0));
        let peer_ip = (host, port)
            .to_socket_addrs()
            .ok()
            .and_then(|mut it| it.next())
            .map(|a| a.ip());

        let (readiness, keepalive) = match peer_ip {
            Some(ip) if !ip.is_loopback() => {
                let rdy = Arc::new(LinkReadiness::new());
                let stop = Arc::new(AtomicBool::new(false));
                let rdy_bg = rdy.clone();
                let stop_bg = stop.clone();
                let last_bg = last_send_ms.clone();
                let handle = thread::Builder::new()
                    .name("udp-l2-keepalive".into())
                    .spawn(move || {
                        let t0 = Instant::now();
                        let mut ok = false;
                        // Initial wakeup clears any >300 s router L2 MAC bridge aging & stale
                        // Windows ARP (5 s Delay + 3x1 s Probe = 8 s NUD) BEFORE Frame 1.
                        while !stop_bg.load(Ordering::Relaxed) && t0.elapsed() < Duration::from_secs(12) {
                            if probe_target_l2(ip) {
                                ok = true;
                                break;
                            }
                            thread::sleep(Duration::from_millis(200));
                        }
                        if ok {
                            eprintln!(
                                "udp: target L2/ARP link warm (replied in {:.0} ms; 45 s idle keepalive active)",
                                t0.elapsed().as_secs_f64() * 1e3
                            );
                        } else if !stop_bg.load(Ordering::Relaxed) {
                            eprintln!("udp: warning — target did not reply on port {ESP32_KEEPALIVE_PORT} during initial L2 warmup");
                        }
                        rdy_bg.mark(ok);

                        // Keep the router bridge table (< 300 s) & host ARP fresh while waiting
                        // for the phone to start, pausing completely whenever UDP packets flow.
                        let mut last_probe = Instant::now();
                        while !stop_bg.load(Ordering::Relaxed) {
                            thread::sleep(Duration::from_millis(250));
                            if stop_bg.load(Ordering::Relaxed) {
                                break;
                            }
                            if last_probe.elapsed().as_millis() < u128::from(KEEPALIVE_INTERVAL_MS) {
                                continue;
                            }
                            let now_ms = opened_at.elapsed().as_millis() as u64;
                            let prev_send = last_bg.load(Ordering::Relaxed);
                            if prev_send == 0 || now_ms.saturating_sub(prev_send) >= KEEPALIVE_IDLE_QUIET_MS {
                                let _ = probe_target_l2(ip);
                                last_probe = Instant::now();
                            }
                        }
                    })
                    .ok();
                (Some(rdy), handle.map(|h| KeepaliveGuard { stop, handle: Some(h) }))
            }
            _ => (None, None),
        };

        Ok(Self {
            sock,
            redundancy: redundancy.max(1),
            label: format!("udp {host}:{port} x{}", redundancy.max(1)),
            opened_at,
            last_send_ms,
            readiness,
            _keepalive: keepalive,
        })
    }
}

impl Sink for UdpSink {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn send(&mut self, p: &[u8; PACKET_V2_SIZE]) -> Result<()> {
        let now_ms = (self.opened_at.elapsed().as_millis() as u64).max(1);
        self.last_send_ms.store(now_ms, Ordering::Relaxed);
        for _ in 0..self.redundancy {
            self.sock.send(p).context("udp send")?;
        }
        Ok(())
    }
    fn readiness(&self) -> Option<Arc<LinkReadiness>> {
        self.readiness.clone()
    }
}

/// `channel`: serial | udp | auto (serial first, then UDP) | none.
pub fn open(
    channel: &str,
    c: &crate::config::CommsCfg,
    serial_override: Option<&str>,
) -> Result<Box<dyn Sink + Send>> {
    let port = serial_override.unwrap_or(&c.serial_port);
    match channel {
        "none" => Ok(Box::new(NullSink)),
        "serial" => Ok(Box::new(SerialSink::open(port, c.baud_rate)?)),
        "udp" => Ok(Box::new(UdpSink::open(&c.udp_host, c.udp_port, c.udp_redundancy)?)),
        "auto" => match SerialSink::open(port, c.baud_rate) {
            Ok(s) => Ok(Box::new(s)),
            Err(e) => {
                eprintln!("{e:#}; falling back to UDP");
                Ok(Box::new(UdpSink::open(&c.udp_host, c.udp_port, c.udp_redundancy)?))
            }
        },
        _ => anyhow::bail!("unknown output {channel:?}, expected none, serial, udp or auto"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_channel_never_falls_through_to_hardware() {
        assert!(open("udpp", &Default::default(), None).is_err());
    }

    #[test]
    fn udp_sink_delivers_redundant_copies() {
        let rx = UdpSocket::bind("127.0.0.1:0").unwrap();
        rx.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        let port = rx.local_addr().unwrap().port();
        let mut s = UdpSink::open("127.0.0.1", port, 2).unwrap();
        // The peer has sent nothing. A nonblocking socket returns immediately.
        s.sock.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
        assert_eq!(s.sock.recv(&mut [0]).unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
        let pkt = [0xBBu8; PACKET_V2_SIZE];
        s.send(&pkt).unwrap();
        let mut buf = [0u8; 64];
        for _ in 0..2 {
            let n = rx.recv(&mut buf).unwrap();
            assert_eq!(&buf[..n], &pkt);
        }
        // Loopback targets stay zero-overhead with no LAN keepalive thread.
        assert!(s.readiness().is_none());
    }

    #[test]
    fn link_readiness_wakes_immediately_when_marked() {
        let rdy = Arc::new(LinkReadiness::new());
        let bg = rdy.clone();
        let t = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            bg.mark(true);
        });
        assert!(rdy.wait(Duration::from_secs(1)));
        assert!(rdy.wait(Duration::from_millis(1)));
        t.join().unwrap();
    }
}
