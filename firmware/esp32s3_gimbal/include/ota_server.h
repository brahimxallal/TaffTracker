#pragma once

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
 * Confirm the running OTA image after safe GPIO, MCPWM, comms, and control-loop
 * startup succeed, cancelling automatic bootloader rollback.
 */
void ota_confirm_running_app(void);
