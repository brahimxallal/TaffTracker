"""Compile the production calibration functions without the ESP networking stack."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def calibration_binary(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    source = (root / "firmware/esp32s3_gimbal/src/comm_task.c").read_text(encoding="utf-8")
    functions = []
    for name in ("nvs_save_offsets", "nvs_erase_offsets", "handle_cal_packet"):
        match = re.search(rf"^static [^\n]+ {name}\([^\n]*\)\n\{{.*?^\}}", source, re.M | re.S)
        assert match, name
        functions.append(match.group())
    directory = tmp_path_factory.mktemp("firmware_calibration")
    harness = directory / "calibration.c"
    harness.write_text(
        r"""
#include <assert.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
typedef int esp_err_t;
typedef int nvs_handle_t;
#define ESP_OK 0
#define ESP_FAIL -1
#define ESP_ERR_NVS_NOT_FOUND -2
#define NVS_READWRITE 1
#define NVS_NAMESPACE "cal"
#define NVS_KEY_PAN_OFFSET "pan"
#define NVS_KEY_TILT_OFFSET "tilt"
#define PAN_OFFSET_DEG 0.0f
#define TILT_OFFSET_DEG 0.0f
#define ESP_LOGI(...) ((void)0)
#define ESP_LOGW(...) ((void)0)
#define ESP_LOGE(...) ((void)0)
#define CAL_CMD_SET_OFFSETS 1
#define CAL_CMD_GET_OFFSETS 2
#define CAL_CMD_RESET_DEFAULTS 3
typedef struct { int command; int16_t pan_cd, tilt_cd; } cal_packet_t;
static float s_pan_offset_deg = 4.0f, s_tilt_offset_deg = 5.0f;
static int fail_step, step, closed, ack;
static int16_t stored_pan, stored_tilt, ack_pan, ack_tilt;
static int operation(void) { return ++step == fail_step ? ESP_FAIL : ESP_OK; }
static int nvs_open(const char *name, int mode, nvs_handle_t *h) {
    (void)name; (void)mode; *h = 1; return operation();
}
static int nvs_set_i16(nvs_handle_t h, const char *key, int16_t value) {
    (void)h;
    int result = operation();
    if (!result) { if (key[0] == 'p') stored_pan = value; else stored_tilt = value; }
    return result;
}
static int nvs_erase_key(nvs_handle_t h, const char *key) {
    (void)h; (void)key; return operation();
}
static int nvs_commit(nvs_handle_t h) { (void)h; return operation(); }
static void nvs_close(nvs_handle_t h) { (void)h; ++closed; }
static void cal_send_response(int command, int16_t pan, int16_t tilt) {
    (void)command; ++ack; ack_pan = pan; ack_tilt = tilt;
}
"""
        + "\n".join(functions)
        + r"""
int main(int argc, char **argv) {
    assert(argc == 3);
    int command = atoi(argv[1]); fail_step = atoi(argv[2]);
    cal_packet_t packet = {command, -123, 257};
    handle_cal_packet(&packet);
    if (fail_step) {
        assert(ack == 0);
        assert(s_pan_offset_deg == 4.0f && s_tilt_offset_deg == 5.0f);
        assert(closed == (fail_step > 1));
    } else {
        assert(ack == 1 && closed == 1);
        if (command == CAL_CMD_SET_OFFSETS) {
            assert(stored_pan == -123 && stored_tilt == 257);
            assert(ack_pan == -123 && ack_tilt == 257);
            assert(fabsf(s_pan_offset_deg + 1.23f) < 0.0001f);
        } else assert(s_pan_offset_deg == 0.0f && s_tilt_offset_deg == 0.0f);
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    compiler = shutil.which("gcc") or shutil.which("clang")
    assert compiler, "A C compiler is required for firmware host tests"
    binary = directory / "calibration.exe"
    result = subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(harness),
            "-lm",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return binary


@pytest.mark.parametrize("command", [1, 3])
@pytest.mark.parametrize("fail_step", [0, 1, 2, 3, 4])
def test_persisted_calibration_ack_requires_every_nvs_operation(
    calibration_binary, command, fail_step
):
    result = subprocess.run(
        [str(calibration_binary), str(command), str(fail_step)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
