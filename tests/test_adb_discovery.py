from __future__ import annotations

import subprocess
import threading
import time

import pytest

from src.adb_discovery import AdbDiscoveryError, discover_device, parse_services


class Network:
    def __init__(self):
        self.time = 0.0
        self.online = {}
        self.identities = {}
        self.advertisements = ""
        self.connects = []
        self.commands = []
        self.reachable = {}
        self.sdk = {}
        self.features = {}
        self.lock = threading.Lock()

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.time += seconds

    def run(self, args, *, timeout_s):
        assert 0 < timeout_s <= 5
        with self.lock:
            self.commands.append(tuple(args))
            if args == ["devices", "-l"]:
                return "\n".join(f"{serial} {state}" for serial, state in self.online.items())
            if args == ["mdns", "services"]:
                return (
                    self.advertisements(self.time)
                    if callable(self.advertisements)
                    else self.advertisements
                )
            if args[0] == "connect":
                self.connects.append(args[1])
                if args[1] in self.reachable:
                    serial, state = self.reachable[args[1]]
                    self.online[serial] = state
                return "connected"  # Does not imply authorized/online.
            if args[-3:] == ["shell", "getprop", "ro.serialno"]:
                return self.identities.get(args[1], "")
            if args[-3:] == ["shell", "getprop", "ro.build.version.sdk"]:
                return self.sdk.get(args[1], "34")
            if args[-4:] == ["shell", "pm", "list", "features"]:
                return self.features.get(args[1], "feature:android.hardware.camera.any")
        pytest.fail(f"unexpected command: {args}")

    def discover(self, **kwargs):
        return discover_device(self.run, now=self.now, sleep=self.sleep, timeout_s=3, **kwargs)


def test_parse_only_adb_connection_services_retains_identity():
    records = parse_services(
        "phone-a _adb-tls-connect._tcp. 192.0.2.1:40000\n"
        "pair-a _adb-tls-pairing._tcp 192.0.2.1:40001\n"
        "old-a _adb._tcp 192.0.2.1:5555\n"
        "bad _adb-tls-connect._tcp --version\n"
        "bad _adb-tls-connect._tcp 0.0.0.0:0\n"
        "other _http._tcp 192.0.2.1:80\n"
    )
    assert [(r.instance, r.endpoint) for r in records] == [
        ("phone-a", "192.0.2.1:40000"),
        ("old-a", "192.0.2.1:5555"),
    ]


def test_delayed_advertisement_connects_without_an_ip_setting():
    net = Network()
    endpoint = "192.0.2.1:40123"
    net.advertisements = lambda t: f"phone-a _adb-tls-connect._tcp {endpoint}" if t >= 1 else ""
    net.reachable[endpoint] = (endpoint, "device")
    net.identities[endpoint] = "PHONE_A"
    result = net.discover(connection_mode="tcpip")
    assert result.serial == endpoint and result.identity == "PHONE_A"
    assert net.time >= 1 and endpoint in net.connects


def test_connects_multiple_services_and_uses_authorized_device_only():
    net = Network()
    net.advertisements = (
        "a _adb-tls-connect._tcp 192.0.2.1:40000\n"
        "b _adb-tls-connect._tcp 192.0.2.2:41000\n"
        "pair _adb-tls-pairing._tcp 192.0.2.3:42000"
    )
    net.reachable = {
        "192.0.2.1:40000": ("192.0.2.1:40000", "unauthorized"),
        "192.0.2.2:41000": ("adb-phone-b._adb-tls-connect._tcp", "device"),
    }
    net.identities["adb-phone-b._adb-tls-connect._tcp"] = "PHONE_B"
    result = net.discover(connection_mode="tcpip")
    assert result.identity == "PHONE_B"
    assert set(net.connects) == set(net.reachable)


def test_selection_is_stable_and_usb_has_precedence():
    net = Network()
    net.online = {"192.0.2.9:40000": "device", "USB_B": "device", "USB_A": "device"}
    net.identities = {serial: serial for serial in net.online}
    assert net.discover().serial == "USB_A"
    assert not net.connects and ("mdns", "services") not in net.commands


def test_stale_configured_endpoint_does_not_hide_discovered_new_port():
    net = Network()
    net.advertisements = "a _adb-tls-connect._tcp 192.0.2.1:49000"
    net.reachable["192.0.2.1:49000"] = ("192.0.2.1:49000", "device")
    net.identities["192.0.2.1:49000"] = "PHONE_A"
    assert net.discover(tcpip_target="192.0.2.1:30000").serial == "192.0.2.1:49000"


def test_reconnect_follows_physical_phone_when_ip_port_and_instance_change():
    net = Network()
    net.online = {"192.0.2.1:40000": "device"}
    net.identities["192.0.2.1:40000"] = "PHONE_A"
    pinned = net.discover(connection_mode="tcpip")
    net.online = {"192.0.2.2:41000": "device"}
    net.identities["192.0.2.2:41000"] = "PHONE_B"
    net.advertisements = "new-random-name _adb-tls-connect._tcp 192.0.2.8:49123"
    net.reachable["192.0.2.8:49123"] = ("192.0.2.8:49123", "device")
    net.identities["192.0.2.8:49123"] = "PHONE_A"
    assert net.discover(connection_mode="tcpip", pinned=pinned).serial == "192.0.2.8:49123"


def test_missing_pinned_or_explicit_phone_never_selects_another():
    net = Network()
    net.online = {"old-phone": "device"}
    net.identities["old-phone"] = "PHONE_A"
    pinned = net.discover()
    net.online = {"192.0.2.2:41000": "device"}
    net.identities["192.0.2.2:41000"] = "PHONE_B"
    with pytest.raises(AdbDiscoveryError, match="selected phone"):
        net.discover(pinned=pinned)
    net.time = 0
    with pytest.raises(AdbDiscoveryError, match="requested device"):
        net.discover(adb_serial="missing-phone")


def test_empty_network_has_a_bounded_scan_and_pairing_guidance():
    net = Network()
    net.advertisements = "pair _adb-tls-pairing._tcp 192.0.2.1:40001"
    with pytest.raises(AdbDiscoveryError, match="pair"):
        net.discover(connection_mode="tcpip")
    assert net.time == 3 and not net.connects


def test_usb_mode_does_not_scan_network_or_try_stale_target():
    net = Network()
    with pytest.raises(AdbDiscoveryError, match="USB"):
        net.discover(connection_mode="usb", tcpip_target="192.0.2.1:5555")
    assert net.commands == [("devices", "-l")]


def test_explicit_transport_conflict_is_rejected():
    net = Network()
    net.online = {"USB123": "device"}
    with pytest.raises(AdbDiscoveryError, match="connection_mode"):
        net.discover(connection_mode="tcpip", adb_serial="USB123")


def test_timeout_budget_includes_slow_connect_attempts():
    net = Network()
    net.advertisements = "a _adb-tls-connect._tcp 192.0.2.1:40000"
    base = net.run
    timeouts = []

    def run(args, *, timeout_s):
        timeouts.append((net.time, timeout_s))
        assert timeout_s <= 3 - net.time
        if args[0] == "connect":
            net.sleep(timeout_s)
            raise subprocess.TimeoutExpired("adb", timeout_s)
        return base(args, timeout_s=timeout_s)

    net.run = run
    with pytest.raises(AdbDiscoveryError, match="network scan"):
        net.discover()
    assert net.time == 3
    assert all(start + timeout <= 3 for start, timeout in timeouts)


def test_cancellation_during_identity_query_cannot_return_a_device():
    net = Network()
    net.online = {"USB123": "device"}
    net.identities["USB123"] = "PHONE_A"
    stop = threading.Event()
    base = net.run

    def run(args, *, timeout_s):
        if args[-3:] == ["shell", "getprop", "ro.serialno"]:
            stop.set()
        return base(args, timeout_s=timeout_s)

    net.run = run
    with pytest.raises(AdbDiscoveryError, match="stopped"):
        net.discover(stop=stop)


def test_connections_are_parallel_but_bounded_and_selection_is_stable():
    net = Network()
    endpoints = [f"192.0.2.{i}:40000" for i in range(1, 9)]
    net.advertisements = "\n".join(
        f"phone-{i} _adb-tls-connect._tcp {endpoint}"
        for i, endpoint in enumerate(reversed(endpoints))
    )
    for i, endpoint in enumerate(endpoints):
        net.reachable[endpoint] = (endpoint, "device")
        net.identities[endpoint] = f"PHONE_{i}"
    base = net.run
    barrier = threading.Barrier(4, timeout=5)
    lock = threading.Lock()
    active = peak = 0

    def run(args, *, timeout_s):
        nonlocal active, peak
        if args[0] != "connect":
            return base(args, timeout_s=timeout_s)
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait()
            return base(args, timeout_s=timeout_s)
        finally:
            with lock:
                active -= 1

    net.run = run
    selected = net.discover(connection_mode="tcpip")
    assert selected.identity == "PHONE_0"
    assert peak == 4 and len(net.connects) == 8


def test_tls_and_legacy_aliases_of_one_phone_prefer_tls():
    net = Network()
    net.advertisements = (
        "phone-legacy _adb._tcp 192.0.2.1:5555\nphone-tls _adb-tls-connect._tcp 192.0.2.1:44000"
    )
    for endpoint in ("192.0.2.1:5555", "192.0.2.1:44000"):
        net.reachable[endpoint] = (endpoint, "device")
        net.identities[endpoint] = "PHONE_A"
    assert net.discover().serial == "192.0.2.1:44000"


def test_a_reused_endpoint_cannot_impersonate_the_pinned_phone():
    net = Network()
    endpoint = "192.0.2.1:40000"
    net.online[endpoint] = "device"
    net.identities[endpoint] = "PHONE_A"
    pinned = net.discover()
    net.identities[endpoint] = "PHONE_B"
    with pytest.raises(AdbDiscoveryError, match="selected phone"):
        net.discover(pinned=pinned)


def test_identity_query_can_recover_during_discovery_polling():
    net = Network()
    endpoint = "192.0.2.1:40000"
    net.online[endpoint] = "device"
    net.identities[endpoint] = "PHONE_A"
    pinned = net.discover()
    base = net.run

    def run(args, *, timeout_s):
        if args[-3:] == ["shell", "getprop", "ro.serialno"] and net.time < 1:
            return ""
        return base(args, timeout_s=timeout_s)

    net.run = run
    assert net.discover(pinned=pinned).identity == "PHONE_A"


def test_explicit_endpoint_matches_mdns_transport_alias_after_discovery():
    net = Network()
    net.advertisements = "phone-a _adb-tls-connect._tcp 192.0.2.1:40000"
    alias = "phone-a._adb-tls-connect._tcp"
    net.reachable["192.0.2.1:40000"] = (alias, "device")
    net.identities[alias] = "PHONE_A"
    assert net.discover(adb_serial="192.0.2.1:40000").serial == alias


def test_tv_box_does_not_prevent_discovering_a_phone():
    net = Network()
    tv = "192.0.2.1:5555"
    phone = "192.0.2.2:44000"
    net.online[tv] = "device"
    net.identities[tv] = "TV_BOX"
    net.features[tv] = "feature:android.software.leanback"
    net.advertisements = f"phone _adb-tls-connect._tcp {phone}"
    net.reachable[phone] = (phone, "device")
    net.identities[phone] = "PHONE_A"
    assert net.discover().serial == phone


def test_display_capture_can_use_devices_without_a_camera():
    net = Network()
    net.online["TV"] = "device"
    net.sdk["TV"] = "29"
    net.features["TV"] = ""
    assert net.discover(require_camera=False).serial == "TV"


def test_old_android_is_not_selected_for_camera_capture():
    net = Network()
    net.online["192.0.2.1:5555"] = "device"
    net.sdk["192.0.2.1:5555"] = "30"
    with pytest.raises(AdbDiscoveryError, match=r"Android 12\+ camera"):
        net.discover()


def test_slow_services_leave_time_to_verify_a_successful_connection():
    net = Network()
    endpoints = [f"192.0.2.{i}:40000" for i in range(1, 5)]
    net.advertisements = "\n".join(
        f"phone-{i} _adb-tls-connect._tcp {endpoint}" for i, endpoint in enumerate(endpoints)
    )
    net.reachable[endpoints[0]] = (endpoints[0], "device")
    net.identities[endpoints[0]] = "PHONE_A"
    base = net.run

    def run(args, *, timeout_s):
        if args[0] == "connect" and args[1] != endpoints[0]:
            time.sleep(timeout_s)
            raise subprocess.TimeoutExpired("adb", timeout_s)
        return base(args, timeout_s=timeout_s)

    selected = discover_device(run, connection_mode="tcpip", timeout_s=0.8)
    assert selected.identity == "PHONE_A"


def test_untried_services_are_not_starved_by_retrying_first_sixteen():
    net = Network()
    endpoints = [f"192.0.2.{i}:40000" for i in range(1, 18)]
    net.advertisements = "\n".join(
        f"phone-{i:02} _adb-tls-connect._tcp {endpoint}" for i, endpoint in enumerate(endpoints)
    )
    net.reachable[endpoints[-1]] = (endpoints[-1], "device")
    net.identities[endpoints[-1]] = "PHONE_A"
    base = net.run

    def run(args, *, timeout_s):
        result = base(args, timeout_s=timeout_s)
        if args[0] == "connect" and args[1] != endpoints[-1]:
            with net.lock:
                net.sleep(min(0.1, timeout_s))
            raise subprocess.TimeoutExpired("adb", timeout_s)
        return result

    net.run = run
    assert net.discover().identity == "PHONE_A"
    assert net.connects[16] == endpoints[-1]
