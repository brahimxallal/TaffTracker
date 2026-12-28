"""Interactive/step-by-step hardware approval check for the ESP32-S3-N16R8 perfboard.

Sends clean Protocol v2 packets over Wi-Fi UDP (port 6000) and queries GET /status
(port 8080) so the operator can visually verify and approve:
  - GPIO 5: Pan servo (MG996R, MCPWM 50 Hz 1 us)
  - GPIO 6: Tilt servo (MG996R, MCPWM 50 Hz 1 us)
  - GPIO 14: 3V Laser module (Active-HIGH)
  - GPIO 4: 3V Relay IN (Active-HIGH; ONLY pulsed when --test-relay is explicitly passed)
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

PROTO_HEADER_V2 = 0xBB
FLAG_TARGET_ACQUIRED = 1 << 2
FLAG_HIGH_CONFIDENCE = 1 << 3
FLAG_FAST_MOTION = 1 << 4
FLAG_LASER_ON = 1 << 6
FLAG_RELAY_ON = 1 << 7
STATE_MEASUREMENT = 0x02

SECRETS_FILE = Path(__file__).resolve().parents[1] / "firmware" / "esp32s3_gimbal" / "wifi_secrets.env"


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def encode_v2(
    seq: int,
    ts_ms: int,
    pan_deg: float,
    tilt_deg: float,
    *,
    laser: bool = False,
    relay: bool = False,
    fast: bool = True,
) -> bytes:
    state = STATE_MEASUREMENT | FLAG_TARGET_ACQUIRED | FLAG_HIGH_CONFIDENCE
    if fast:
        state |= FLAG_FAST_MOTION
    if laser:
        state |= FLAG_LASER_ON
    if relay:
        state |= FLAG_RELAY_ON
    pan_cd = max(-32768, min(32767, round(pan_deg * 100.0)))
    tilt_cd = max(-32768, min(32767, round(tilt_deg * 100.0)))
    body = struct.pack(
        "<HIhhhhBBBB",
        seq & 0xFFFF,
        ts_ms & 0xFFFFFFFF,
        pan_cd,
        tilt_cd,
        0,
        0,
        240,
        state,
        100,
        5,
    )
    crc = crc16_ccitt(body)
    return bytes([PROTO_HEADER_V2]) + body + struct.pack("<H", crc)


def _load_default_host(http_port: int = 8080) -> str:
    val = os.environ.get("TAFFF_WIFI_STATIC_IP", "").strip()
    if not val and SECRETS_FILE.exists():
        for line in SECRETS_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, _, v = line.partition("=")
            if k.strip() == "TAFFF_WIFI_STATIC_IP" and v.strip():
                val = v.strip()
                break
    if val:
        st = get_status(val, http_port, timeout=1.5)
        if st and st.get("project") == "esp32s3_gimbal":
            return val
    # Fallback 1: check config.yaml udp host
    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    candidates: list[str] = []
    if cfg_path.exists():
        import re
        txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"^\s*(?:udp_host|host|ip)\s*:\s*['\"]?(\d+\.\d+\.\d+\.\d+)['\"]?", txt, re.M):
            if m.group(1) not in candidates:
                candidates.append(m.group(1))
    # Fallback 2: probe ARP cache + local /24 subnet concurrently on port 8080 for GET /status
    import concurrent.futures, re, subprocess
    try:
        arp = subprocess.check_output(["arp", "-a"], text=True, timeout=3)
        for m in re.finditer(r"(\d+\.\d+\.\d+\.\d+)\s+([0-9a-fA-F-]{17})", arp):
            ip = m.group(1)
            if not ip.endswith(".255") and not ip.startswith(("224.", "239.", "255.")) and ip not in candidates:
                candidates.append(ip)
    except Exception:
        pass
    local_ips: set[str] = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            local_ips.add(info[4][0])
    except Exception:
        pass
    scanned_prefixes: set[str] = set()
    for local_ip in sorted(local_ips):
        parts = local_ip.split(".")
        if len(parts) != 4:
            continue
        first, second = int(parts[0]), int(parts[1])
        is_private = (
            first == 10
            or (first == 192 and second == 168)
            or (first == 172 and 16 <= second <= 31)
        )
        if not is_private:
            continue
        prefix = ".".join(parts[:3]) + "."
        if prefix in scanned_prefixes:
            continue
        scanned_prefixes.add(prefix)
        for last in range(1, 255):
            ip = f"{prefix}{last}"
            if ip not in local_ips and ip not in candidates:
                candidates.append(ip)

    def _check(ip: str) -> str | None:
        st = get_status(ip, http_port, timeout=1.2)
        return ip if (st and st.get("project") == "esp32s3_gimbal") else None

    ex = concurrent.futures.ThreadPoolExecutor(max_workers=128)
    try:
        futs = [ex.submit(_check, ip) for ip in candidates]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res:
                return res
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return ""


def get_status(host: str, http_port: int, timeout: float = 3.0) -> dict | None:
    conn = http.client.HTTPConnection(host, http_port, timeout=timeout)
    try:
        conn.request("GET", "/status", headers={"Connection": "close"})
        resp = conn.getresponse()
        if resp.status == 200:
            return json.loads(resp.read(2048).decode("utf-8", "replace"))
    except Exception:
        return None
    finally:
        conn.close()
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="", help="ESP32-S3 IP (defaults to TAFFF_WIFI_STATIC_IP)")
    p.add_argument("--udp-port", type=int, default=6000)
    p.add_argument("--http-port", type=int, default=8080)
    p.add_argument("--span", type=float, default=18.0, help="Test sweep half-amplitude in degrees (default 18)")
    p.add_argument("--test-relay", action="store_true", help="Also fire one short Relay (GPIO 4) pulse")
    p.add_argument("--relay-ms", type=int, default=150, help="Relay test pulse duration in ms (capped at 500 ms)")
    args = p.parse_args(argv)

    host = args.host.strip() or _load_default_host(args.http_port)
    if not host:
        print("Pass --host <esp32-ip>.")
        return 1

    st = None
    for _ in range(8):
        st = get_status(host, args.http_port)
        if st:
            break
        time.sleep(1.0)
    if st:
        print(
            f"[BEFORE] slot={st.get('running_slot')} rollback_verified={st.get('rollback_verified')} "
            f"pins={st.get('pins')} pulse_us={st.get('pulse_us')} attached={st.get('attached')} "
            f"uptime_ms={st.get('uptime_ms')}"
        )
    else:
        print("[BEFORE] HTTP /status unreachable — check board power/Wi-Fi and retry.")
        return 1

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t0 = time.monotonic()
    seq = 1

    def hold(label: str, pan: float, tilt: float, dur_s: float, *, laser: bool = False, relay: bool = False):
        nonlocal seq
        print(f"  -> {label:<44s} (pan={pan:+5.1f}d, tilt={tilt:+5.1f}d, laser={'ON ' if laser else 'OFF'}, relay={'ON ' if relay else 'OFF'})")
        end = time.monotonic() + dur_s
        while time.monotonic() < end:
            ts_ms = int((time.monotonic() - t0) * 1000) + 1
            pkt = encode_v2(seq, ts_ms, pan, tilt, laser=laser, relay=relay)
            sock.sendto(pkt, (host, args.udp_port))
            seq = (seq + 1) & 0xFFFF
            time.sleep(0.020)  # 50 Hz clean feed
        st_now = get_status(host, args.http_port)
        if st_now:
            print(
                f"     telemetry pulse_us={st_now.get('pulse_us')} attached={st_now.get('attached')} "
                f"uptime_ms={st_now.get('uptime_ms')}",
                flush=True,
            )

    s = args.span
    relay_ms = max(50, min(500, args.relay_ms))
    try:
        print("\n=== TAFF ESP32-S3-N16R8 HARDWARE PIN & AXIS CHECK ===", flush=True)
        hold("1. Center / Neutral Hold (settle)", 0.0, 0.0, 1.2)
        hold("2a. LASER GPIO 14 -> ON (Active-HIGH)", 0.0, 0.0, 2.0, laser=True)
        hold("2b. LASER GPIO 14 -> OFF", 0.0, 0.0, 0.8, laser=False)
        hold("3a. PAN GPIO 5 -> LEFT (-span)", -s, 0.0, 1.4)
        hold("3b. PAN GPIO 5 -> RIGHT (+span)", +s, 0.0, 1.6)
        hold("3c. PAN GPIO 5 -> CENTER (check zero buzz)", 0.0, 0.0, 1.2)
        hold("4a. TILT GPIO 6 -> UP/NEG (-span)", 0.0, -s, 1.4)
        hold("4b. TILT GPIO 6 -> DOWN/POS (+span)", 0.0, +s, 1.6)
        hold("4c. TILT GPIO 6 -> CENTER (check zero buzz)", 0.0, 0.0, 1.2)
        if args.test_relay:
            hold(f"5a. RELAY GPIO 4 -> {relay_ms}ms PULSE (Active-HIGH)", 0.0, 0.0, relay_ms / 1000.0, relay=True)
            hold("5b. RELAY GPIO 4 -> OFF (rearm)", 0.0, 0.0, 1.0, relay=False)
        else:
            print("  -> 5. RELAY GPIO 4 skipped by default (re-run with --test-relay for a safe pulse)")
        print("=== CHECK COMPLETE ===\n", flush=True)
    finally:
        # Always leave laser & relay explicitly OFF
        for _ in range(5):
            ts_ms = int((time.monotonic() - t0) * 1000) + 1
            sock.sendto(encode_v2(seq, ts_ms, 0.0, 0.0, laser=False, relay=False), (host, args.udp_port))
            seq = (seq + 1) & 0xFFFF
            time.sleep(0.020)
        sock.close()
    st_after = get_status(host, args.http_port)
    if st_after:
        rebooted = st_after.get("uptime_ms", 0) < st.get("uptime_ms", 0)
        print(
            f"[AFTER]  slot={st_after.get('running_slot')} pulse_us={st_after.get('pulse_us')} "
            f"attached={st_after.get('attached')} uptime_ms={st_after.get('uptime_ms')} "
            f"brownout_reboot={rebooted}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
