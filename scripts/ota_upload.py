"""Operator tool: upload a TAFF ESP32-S3-N16R8 firmware image over LAN HTTP OTA.

Modeled on the verified dual-slot rollback-safe ESP-IDF OTA pattern:
  1. Checks GET /status before flashing (pins, running slot, rollback state).
  2. Validates ESP32-S3 image magic (0xE9) and partition size (<= 0x640000).
  3. Streams 4 KB paced chunks to POST /ota with X-TAFF-Update + X-TAFF-SHA256
     (+ optional Bearer token loaded locally from env / wifi_secrets.env, never printed).
  4. Device forces Relay/Laser LOW, stops Core-1 control, detaches servos, verifies
     SHA-256 + project name, stages the inactive ota_0/ota_1 slot, and reboots.
  5. Polls GET /status to confirm the new slot booted with rollback_verified=true.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
from pathlib import Path

CHUNK = 4096
PACE_SECONDS = 0.010
MAX_SLOT_BYTES = 0x640000
DEFAULT_BIN = (
    Path(__file__).resolve().parents[1]
    / "firmware"
    / "esp32s3_gimbal"
    / ".pio"
    / "build"
    / "esp32s3"
    / "firmware.bin"
)
SECRETS_FILE = Path(__file__).resolve().parents[1] / "firmware" / "esp32s3_gimbal" / "wifi_secrets.env"


def _load_local_secret(key: str) -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    if SECRETS_FILE.exists():
        for line in SECRETS_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, _, v = line.partition("=")
            if k.strip() == key and v.strip():
                return v.strip()
    return ""


def _get_status(host: str, port: int, timeout: float = 4.0) -> dict:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", "/status", headers={"Connection": "close"})
        resp = conn.getresponse()
        raw = resp.read(2048)
        if resp.status != 200:
            raise RuntimeError(f"GET /status returned HTTP {resp.status}")
        return json.loads(raw.decode("utf-8", "replace"))
    finally:
        conn.close()


def upload(
    host: str,
    port: int,
    image_path: Path,
    *,
    yes: bool,
    wait_s: int,
    allow_unconfigured_wifi: bool = False,
) -> int:
    image = image_path.read_bytes()
    if not (256 <= len(image) <= MAX_SLOT_BYTES) or image[0] != 0xE9:
        print(f"Refused: {image_path} is not a valid ESP32 application image (len={len(image)}).")
        return 1
    sha256 = hashlib.sha256(image).hexdigest()
    print(f"Image:  {image_path} ({len(image)} bytes, sha256={sha256[:16]}...)")

    meta_path = image_path.parent / "ota_build_meta.json"
    if not allow_unconfigured_wifi:
        if not meta_path.exists():
            print(
                "Refused: missing ota_build_meta.json next to firmware.bin — "
                "build with `pio run -d firmware/esp32s3_gimbal -e esp32s3` "
                "(not scripts/build_firmware.py) so Wi-Fi credentials are included."
            )
            return 1
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Refused: unreadable {meta_path}: {exc}")
            return 1
        if meta.get("firmware_sha256") != sha256 or not meta.get("wifi_configured"):
            print(
                "Refused: firmware.bin was built without Wi-Fi credentials or does not match "
                "ota_build_meta.json. Rebuild with `pio run -d firmware/esp32s3_gimbal -e esp32s3`."
            )
            return 1

    before = _get_status(host, port)
    print(f"Before: slot={before.get('running_slot')} -> next={before.get('next_slot')} "
          f"pins={before.get('pins')} uptime={before.get('uptime_ms')}ms")

    if not yes:
        print("Dry run complete. Re-run with --yes to flash over Wi-Fi OTA.")
        return 0

    token = _load_local_secret("TAFFF_OTA_TOKEN")
    if before.get("auth_required") and not token:
        print("Refused: board requires TAFFF_OTA_TOKEN (set in env or wifi_secrets.env).")
        return 1

    conn = http.client.HTTPConnection(host, port, timeout=90)
    try:
        conn.putrequest("POST", "/ota")
        conn.putheader("X-TAFF-Update", "esp32s3_gimbal")
        conn.putheader("X-TAFF-SHA256", sha256)
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Content-Length", str(len(image)))
        conn.putheader("Connection", "close")
        if token:
            conn.putheader("Authorization", f"Bearer {token}")
        conn.endheaders()

        sent = 0
        for offset in range(0, len(image), CHUNK):
            chunk = image[offset : offset + CHUNK]
            conn.send(chunk)
            sent += len(chunk)
            if sent % (CHUNK * 32) == 0 or sent == len(image):
                pct = 100.0 * sent / len(image)
                print(f"\rUploading: {sent}/{len(image)} bytes ({pct:5.1f}%)", end="", flush=True)
            time.sleep(PACE_SECONDS)
        print()

        resp = conn.getresponse()
        body = resp.read(512).decode("utf-8", "replace").strip()
        print(f"Board answered HTTP {resp.status}: {body}")
        if resp.status != 200:
            return 1
    finally:
        conn.close()

    print(f"Waiting up to {wait_s}s for reboot & rollback confirmation...")
    start_wait = time.monotonic()
    deadline = start_wait + wait_s
    probe_host = host
    rediscovered = False
    while time.monotonic() < deadline:
        time.sleep(2.0)
        try:
            after = _get_status(probe_host, port, timeout=3.0)
        except Exception:
            if not rediscovered and (time.monotonic() - start_wait) >= 10.0:
                rediscovered = True
                found = _discover_taff_host(port)
                if found:
                    probe_host = found
            continue
        if after.get("running_slot") != before.get("running_slot") or (
            after.get("uptime_ms", 0) < before.get("uptime_ms", 0)
        ):
            print(f"After:  slot={after.get('running_slot')} state={after.get('ota_state')} "
                  f"rollback_verified={after.get('rollback_verified')} "
                  f"compile={after.get('compile_date')} {after.get('compile_time')} "
                  f"pulse_us={after.get('pulse_us')} uptime={after.get('uptime_ms')}ms")
            if after.get("running_slot") != before.get("next_slot"):
                print(
                    f"ERROR: OTA rolled back! Expected slot={before.get('next_slot')}, "
                    f"still running slot={after.get('running_slot')}."
                )
                return 3
            return 0 if after.get("rollback_verified") else 2

    print("Timed out waiting for board to return after OTA reboot; check board power/serial.")
    return 2


def _discover_taff_host(port: int) -> str:
    import concurrent.futures, re, socket, subprocess
    candidates: list[str] = []
    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    if cfg_path.exists():
        txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"^\s*(?:udp_host|host|ip)\s*:\s*['\"]?(\d+\.\d+\.\d+\.\d+)['\"]?", txt, re.M):
            if m.group(1) not in candidates:
                candidates.append(m.group(1))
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
        for _ in range(2):
            try:
                st = _get_status(ip, port, timeout=2.0)
                if st.get("project") == "esp32s3_gimbal":
                    return ip
            except Exception:
                pass
        return None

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


def _resolve_taff_host(explicit_host: str, port: int) -> str:
    if explicit_host:
        return explicit_host
    static_ip = _load_local_secret("TAFFF_WIFI_STATIC_IP")
    if static_ip:
        try:
            st = _get_status(static_ip, port, timeout=1.5)
            if st.get("project") == "esp32s3_gimbal":
                return static_ip
        except Exception:
            pass
    return _discover_taff_host(port)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="", help="ESP32-S3 IP address (auto-discovers on LAN if omitted)")
    p.add_argument("--port", type=int, default=8080, help="OTA HTTP port (default 8080)")
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Path to firmware.bin")
    p.add_argument("--yes", action="store_true", help="Confirm upload and reboot")
    p.add_argument("--wait", type=int, default=45, help="Post-reboot wait timeout (seconds)")
    p.add_argument(
        "--allow-unconfigured-wifi",
        action="store_true",
        help="Override the Wi-Fi build metadata safety guard (testing only)",
    )
    args = p.parse_args(argv)

    host = _resolve_taff_host(args.host.strip(), args.port)
    if not host:
        print("Pass --host <esp32-ip> (or configure TAFFF_WIFI_STATIC_IP in wifi_secrets.env).")
        return 1
    return upload(
        host,
        args.port,
        args.bin,
        yes=args.yes,
        wait_s=args.wait,
        allow_unconfigured_wifi=args.allow_unconfigured_wifi,
    )


if __name__ == "__main__":
    raise SystemExit(main())
