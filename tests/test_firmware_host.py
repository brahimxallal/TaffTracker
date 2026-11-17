"""Compile production firmware policies and callbacks with a local mock clock/GPIO.

These tests establish logical behavior, not physical ESP32 timing or pin states.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

FIRMWARE = Path(__file__).resolve().parents[1] / "firmware" / "esp32s3_gimbal"


@pytest.fixture(scope="module")
def safety_binary(tmp_path_factory):
    compiler = shutil.which("gcc") or shutil.which("clang")
    assert compiler, "A local C compiler is required for firmware host tests"
    binary = tmp_path_factory.mktemp("firmware_host") / "safety_test.exe"
    sources = [FIRMWARE / "host_tests" / "safety_test.c"]
    sources += [FIRMWARE / "src" / name for name in ("main.c", "control_task.c", "safety_policy.c")]
    result = subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-I",
            str(FIRMWARE / "host_tests" / "include"),
            "-I",
            str(FIRMWARE / "include"),
            *map(str, sources),
            "-lm",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return binary


@pytest.mark.parametrize(
    "scenario",
    [
        "boot",
        "no_command",
        "fresh_and_99ms",
        "stale_101ms",
        "watchdog_stages",
        "stale_target_timer",
        "relay_max_pulse",
        "stale_off_cannot_rearm",
        "quality_manual_bit",
        "future_clock",
    ],
)
def test_firmware_safety_callback(safety_binary, scenario):
    result = subprocess.run([str(safety_binary), scenario], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module")
def protocol_binary(tmp_path_factory):
    compiler = shutil.which("gcc") or shutil.which("clang")
    assert compiler, "A local C compiler is required for firmware host tests"
    directory = tmp_path_factory.mktemp("firmware_protocol")
    binary = directory / "protocol_test.exe"
    sources = [FIRMWARE / "host_tests" / "protocol_test.c", FIRMWARE / "src" / "protocol.c"]
    result = subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(FIRMWARE / "include"),
            *map(str, sources),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return binary


@pytest.mark.parametrize(
    "scenario",
    [
        "trailing_bytes",
        "duplicates",
        "reorder",
        "rollover",
        "timestamp_regression",
        "half_range",
        "timestamp_half_range",
        "independent_rollovers",
        "channel_failover",
        "wifi_bootstrap",
        "restart",
        "old_stream",
        "restart_expired",
        "repeated_candidates",
        "restart_timestamp_wrap",
        "restart_requires_two_clocks",
        "quiet_duplicate_never_restarts",
        "candidate_crossing",
    ],
)
def test_firmware_receiver(protocol_binary, scenario):
    result = subprocess.run([str(protocol_binary), scenario], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


VECTORS = json.loads(
    (Path(__file__).parent / "fixtures" / "protocol_v2_vectors.json").read_text(encoding="utf-8")
)["packets"]


@pytest.mark.parametrize("vector", VECTORS, ids=lambda vector: vector["name"])
def test_firmware_fixed_wire_vectors(protocol_binary, vector):
    result = subprocess.run(
        [str(protocol_binary), "vector", vector["hex"]],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    fields = (
        "sequence",
        "timestamp_ms",
        "pan_cd",
        "tilt_cd",
        "pan_vel_cdps",
        "tilt_vel_cdps",
        "confidence",
        "state",
        "quality",
        "latency_ms",
    )
    assert [int(value) for value in result.stdout.split()] == [
        vector["fields"][field] for field in fields
    ]


@pytest.fixture(scope="module")
def stream_binary(tmp_path_factory):
    compiler = shutil.which("gcc") or shutil.which("clang")
    assert compiler, "A local C compiler is required for firmware host tests"
    directory = tmp_path_factory.mktemp("firmware_stream")
    binary = directory / "stream_test.exe"
    options = []
    if "protocol_stream_feed" not in (FIRMWARE / "include" / "protocol.h").read_text(
        encoding="utf-8"
    ):
        # Red-run adapter: preserve the current production byte loop unchanged,
        # apart from replacing its outer loop's continue with a per-byte return.
        comm = (FIRMWARE / "src" / "comm_task.c").read_text(encoding="utf-8")
        task = comm[comm.index("static void usb_rx_task") : comm.index("esp_err_t comm_usb_start")]
        body = task[
            task.index("            /* Start of new frame") : task.rindex("        }\n    }\n}")
        ]
        body = body.replace("buf[i]", "byte").replace("continue;", "return;")
        calibration = comm[
            comm.index("static bool cal_packet_parse") : comm.index("static void cal_send_response")
        ]
        (directory / "legacy_usb.inc").write_text(
            "static struct { uint8_t before[16]; uint8_t frame[PROTO_PACKET_SIZE]; "
            "uint8_t after[16]; } guarded;\n"
            "static int frame_pos, frame_expected;\nstatic uint8_t frame_header;\n"
            "#define frame guarded.frame\n"
            + calibration
            + "static void feed(uint8_t byte) {\n"
            + body
            + "\n}\n#undef frame\n",
            encoding="utf-8",
        )
        options += ["-DLEGACY_USB_STREAM", "-I", str(directory)]
    result = subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            *options,
            "-I",
            str(FIRMWARE / "include"),
            str(FIRMWARE / "host_tests" / "stream_test.c"),
            str(FIRMWARE / "src" / "protocol.c"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return binary


@pytest.mark.parametrize(
    "scenario",
    [
        "reported_overflow",
        "nested_calibration",
        "header_payloads",
        "truncated_recovery",
        "overlong_recovery",
        "bad_calibration_crc",
        "repeated_headers",
        "log_noise",
        "all_chunk_boundaries",
    ],
)
def test_firmware_usb_stream(stream_binary, scenario):
    result = subprocess.run([str(stream_binary), scenario], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
