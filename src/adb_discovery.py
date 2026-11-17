"""Bounded local ADB discovery, shared by camera preview and tracking."""

from __future__ import annotations

import ipaddress
import logging
import math
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

LOGGER = logging.getLogger(__name__)
_COMMAND_ERRORS = (OSError, subprocess.SubprocessError, RuntimeError, ValueError)


class AdbDiscoveryError(RuntimeError):
    """No authorized matching device could be connected within the scan budget."""


class AdbDiscoveryCancelled(AdbDiscoveryError):
    """The owning runtime explicitly stopped discovery."""


class AdbCommand(Protocol):
    def __call__(self, args: Sequence[str], *, timeout_s: float) -> str: ...


class StopEvent(Protocol):
    def is_set(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class AdbDevice:
    serial: str
    state: str
    is_tcpip: bool
    details: str = ""


@dataclass(frozen=True, slots=True)
class AdbService:
    instance: str
    kind: str
    endpoint: str


@dataclass(frozen=True, slots=True)
class ConnectedDevice:
    serial: str
    identity: str | None
    service: str | None
    is_tcpip: bool


@dataclass
class AdbDiscoveryState:
    # Keep this at CaptureProcess lifetime, including replacement capture objects.
    selected: ConnectedDevice | None = None


def parse_devices(output: str) -> list[AdbDevice]:
    devices = []
    for line in output.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 2 or parts[1] not in (
            "device",
            "offline",
            "unauthorized",
            "recovery",
            "sideload",
        ):
            continue
        serial, state = parts[:2]
        wireless = (":" in serial or "_adb-tls-connect._tcp" in serial) and not serial.startswith(
            "emulator-"
        )
        devices.append(AdbDevice(serial, state, wireless, parts[2] if len(parts) > 2 else ""))
    return devices


def parse_services(output: str) -> list[AdbService]:
    records = []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        name, kind, endpoint = parts[:3]
        kind = kind.rstrip(".").lower()
        if kind not in ("_adb-tls-connect._tcp", "_adb._tcp"):
            continue
        host, _, port = endpoint.rpartition(":")
        try:
            address = ipaddress.ip_address(host.strip("[]"))
            if (
                not 0 < int(port) <= 65535
                or address.is_unspecified
                or address.is_multicast
                or address.is_global
            ):
                continue
        except ValueError:
            continue
        endpoint = f"[{address}]:{int(port)}" if address.version == 6 else f"{address}:{int(port)}"
        records.append(AdbService(name, kind, endpoint))
    records.sort(key=lambda r: (r.kind != "_adb-tls-connect._tcp", r.instance, r.endpoint))
    seen = set()
    unique = []
    for record in records:
        if record.endpoint not in seen:
            unique.append(record)
            seen.add(record.endpoint)
    return unique


def discover_device(
    run: AdbCommand,
    *,
    connection_mode: str = "auto",
    adb_serial: str | None = None,
    tcpip_target: str | None = None,
    timeout_s: float = 15.0,
    require_camera: bool = True,
    pinned: ConnectedDevice | None = None,
    stop: StopEvent | None = None,
    now: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> ConnectedDevice:
    """Discover advertised ADB services and select an authenticated phone.

    ADB performs authorization itself. We neither pair nor inspect its key files.
    A previous physical serial pins a session across DHCP/port changes; absent
    identity metadata permits only the previously selected transport.
    """
    if connection_mode not in ("auto", "tcpip", "usb"):
        raise ValueError("Unknown ADB connection_mode")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("ADB discovery timeout must be finite and positive")
    deadline = now() + timeout_s
    services: dict[str, AdbService] = {}
    attempts: dict[str, tuple[int, float]] = {}
    incompatible: set[str] = set()

    def command(args: Sequence[str], limit: float = 3.0) -> str:
        if stop is not None and stop.is_set():
            raise AdbDiscoveryCancelled("ADB discovery stopped")
        remaining = deadline - now()
        if remaining <= 0:
            raise AdbDiscoveryError("ADB discovery deadline reached")
        return run(args, timeout_s=min(limit, remaining))

    def associated(serial: str) -> AdbService | None:
        return next(
            (
                s
                for s in services.values()
                if serial
                in (s.endpoint, s.instance, f"{s.instance}.{s.kind}", f"{s.instance}.{s.kind}.")
            ),
            None,
        )

    def select(online: list[AdbDevice]) -> ConnectedDevice | None:
        identities: dict[str, str | None] = {}
        if pinned is None and adb_serial:
            explicit = next((d for d in online if d.serial == adb_serial), None)
            if explicit and (
                (connection_mode == "tcpip" and not explicit.is_tcpip)
                or (connection_mode == "usb" and explicit.is_tcpip)
            ):
                raise AdbDiscoveryError("Requested device conflicts with connection_mode")
        candidates = []
        for device in online:
            if (
                connection_mode == "usb"
                and device.is_tcpip
                or connection_mode == "tcpip"
                and not device.is_tcpip
            ):
                continue
            if not adb_serial and pinned is None and device.serial.startswith("emulator-"):
                continue
            service = associated(device.serial)
            if (
                pinned is None
                and adb_serial
                and adb_serial != device.serial
                and (service is None or adb_serial not in (service.endpoint, service.instance))
            ):
                continue
            if device.serial not in identities:
                try:
                    value = command(
                        ["-s", device.serial, "shell", "getprop", "ro.serialno"], 2
                    ).strip()
                except _COMMAND_ERRORS:
                    value = ""
                identities[device.serial] = (
                    value
                    if re.fullmatch(r"[\w.-]{1,128}", value)
                    and value.lower() not in ("unknown", "null")
                    else None
                )
            identity = identities[device.serial]
            if pinned is not None:
                if pinned.identity is not None and identity != pinned.identity:
                    continue
                if pinned.identity is None and device.serial != pinned.serial:
                    continue
            if require_camera:
                try:
                    sdk = command(
                        ["-s", device.serial, "shell", "getprop", "ro.build.version.sdk"], 2
                    ).strip()
                    if not sdk.isdigit() or int(sdk) < 31:
                        incompatible.add(device.serial)
                        continue
                    features = command(["-s", device.serial, "shell", "pm", "list", "features"], 2)
                except _COMMAND_ERRORS:
                    continue
                camera_features = {
                    "feature:android.hardware.camera",
                    "feature:android.hardware.camera.any",
                    "feature:android.hardware.camera.front",
                    "feature:android.hardware.camera.external",
                }
                if not any(
                    line.strip().split("=", 1)[0] in camera_features
                    for line in features.splitlines()
                ):
                    incompatible.add(device.serial)
                    continue
                incompatible.discard(device.serial)
            candidates.append(
                ConnectedDevice(
                    device.serial, identity, service.instance if service else None, device.is_tcpip
                )
            )
        if not candidates:
            return None

        def rank(d: ConnectedDevice) -> tuple[bool, str, bool, str]:
            service = associated(d.serial)
            tls = (
                service is not None and service.kind == "_adb-tls-connect._tcp"
            ) or "_adb-tls-connect._tcp" in d.serial
            return (
                d.is_tcpip if connection_mode == "auto" else False,
                d.identity or d.service or d.serial,
                not tls,
                d.serial,
            )

        candidates.sort(key=rank)
        # USB wins in auto mode; aliases for a physical phone consequently resolve
        # to the same stable choice, independently of connection completion order.
        return candidates[0]

    def online_devices() -> list[AdbDevice]:
        return [d for d in parse_devices(command(["devices", "-l"], 5)) if d.state == "device"]

    selected = select(online_devices())
    if stop is not None and stop.is_set():
        raise AdbDiscoveryCancelled("ADB discovery stopped")
    if selected is not None:
        return selected
    if connection_mode == "usb":
        raise AdbDiscoveryError("No matching authorized USB ADB camera device found")
    LOGGER.info("Scanning local wireless ADB services for up to %.0f seconds", timeout_s)

    def connect(endpoint: str) -> None:
        try:
            # Keep time to verify authorized device state and identity after the
            # batch; one slow service must not consume the successful phone's check.
            remaining = deadline - now() - min(2.0, timeout_s / 4)
            if remaining > 0:
                command(["connect", endpoint], min(2.0, remaining))
        except _COMMAND_ERRORS:
            # A failed/unpaired service must not hide another available phone.
            pass

    while now() < deadline:
        if stop is not None and stop.is_set():
            raise AdbDiscoveryCancelled("ADB discovery stopped")
        try:
            listing = command(["mdns", "services"])
        except _COMMAND_ERRORS:
            listing = ""
        current = parse_services(listing)
        services = {s.endpoint: s for s in current}
        targets = [s.endpoint for s in current]
        for explicit_target in (
            tcpip_target,
            adb_serial if adb_serial and ":" in adb_serial else None,
        ):
            if explicit_target and explicit_target not in targets:
                targets.append(explicit_target)
        eligible = []
        for endpoint in sorted(targets, key=lambda endpoint: attempts.get(endpoint, (0, 0))[0]):
            count, last = attempts.get(endpoint, (0, -math.inf))
            if count < 3 and now() - last >= 1.0:
                eligible.append(endpoint)
                attempts[endpoint] = (count + 1, now())
            if len(eligible) == 16:
                break
        if eligible and now() < deadline:
            # Every subprocess also observes the shared deadline, including tasks
            # that start after waiting for one of these four worker slots.
            with ThreadPoolExecutor(max_workers=4, thread_name_prefix="AdbConnect") as pool:
                list(pool.map(connect, eligible))
        if stop is not None and stop.is_set():
            raise AdbDiscoveryCancelled("ADB discovery stopped")
        if now() >= deadline:
            break
        try:
            selected = select(online_devices())
        except (OSError, subprocess.SubprocessError):
            selected = None
        if selected is not None:
            if stop is not None and stop.is_set():
                raise AdbDiscoveryCancelled("ADB discovery stopped")
            return selected
        sleep(min(0.5, max(0, deadline - now())))
    wanted = (
        "selected phone"
        if pinned is not None
        else "requested device"
        if adb_serial
        else "Android phone"
    )
    if incompatible and require_camera:
        raise AdbDiscoveryError(
            "ADB devices were found, but no matching Android 12+ camera device is available. "
            "Devices without a camera (including TV boxes) are skipped. "
            "Enable Wireless debugging on the phone and pair this PC once."
        )
    raise AdbDiscoveryError(
        f"No authorized {wanted} became available during the {timeout_s:g}-second network scan. "
        "Enable Wireless debugging on the same network and pair this PC once. "
        "After pairing, connection is automatic; no fixed IP or port is required."
    )
