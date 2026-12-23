//! Packet sinks: USB CDC serial (preferred), WiFi UDP, or nothing.

use std::io::Write;
use std::net::UdpSocket;
use std::time::Duration;

use anyhow::{Context, Result};
use taff_core::protocol::PACKET_V2_SIZE;

pub trait Sink {
    fn name(&self) -> String;
    fn send(&mut self, packet: &[u8; PACKET_V2_SIZE]) -> Result<()>;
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
}

impl UdpSink {
    pub fn open(host: &str, port: u16, redundancy: u32) -> Result<Self> {
        let sock = UdpSocket::bind("0.0.0.0:0")?;
        sock.connect((host, port)).with_context(|| format!("udp {host}:{port}"))?;
        // A congested Wi-Fi link must never stall capture or queue retries.
        sock.set_nonblocking(true).context("nonblocking UDP")?;
        Ok(Self {
            sock,
            redundancy: redundancy.max(1),
            label: format!("udp {host}:{port} x{}", redundancy.max(1)),
        })
    }
}

impl Sink for UdpSink {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn send(&mut self, p: &[u8; PACKET_V2_SIZE]) -> Result<()> {
        for _ in 0..self.redundancy {
            self.sock.send(p).context("udp send")?;
        }
        Ok(())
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
    }
}
