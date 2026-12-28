#pragma once

#include <stdbool.h>
#include "esp_err.h"

/**
 * Start the Core-0 HTTP OTA & telemetry server on TAFFF_OTA_PORT (default 8080).
 *
 * Endpoints:
 *   GET  /status  — read-only board/pin/MCPWM/OTA slot health JSON (no secrets)
 *   POST /ota     — hardware-safe streaming OTA upload (forces Relay/Laser LOW,
 *                   stops Core-1 control loop & detaches servos before flash erase,
 *                   verifies X-TAFF-Update project header, optional Bearer token,
 *                   optional X-TAFF-SHA256 digest, and ESP-IDF app descriptor).
 */
esp_err_t ota_server_start(void);

/**
 * Returns true if the currently running partition is a freshly OTA-flashed image
 * still in ESP_OTA_IMG_PENDING_VERIFY state awaiting Wi-Fi/health confirmation.
 */
bool ota_is_pending_verify(void);

/**
 * Confirm the running OTA image after safe GPIO, MCPWM, Wi-Fi/OTA, and control-loop
 * startup succeed, cancelling automatic bootloader rollback.
 */
void ota_confirm_running_app(void);

/**
 * If the running image is still in ESP_OTA_IMG_PENDING_VERIFY state, force safe
 * hardware idle, mark the image invalid, and reboot into the previous working slot.
 */
void ota_rollback_if_pending(const char *reason);
