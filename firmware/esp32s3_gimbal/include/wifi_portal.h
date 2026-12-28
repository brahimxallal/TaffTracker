#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "esp_err.h"
#include "esp_http_server.h"

typedef struct {
    char ssid[33];
    char password[65];
    char static_ip[16];
    char gateway[16];
    char netmask[16];
} wifi_creds_t;

/**
 * Load active Wi-Fi STA credentials: checks NVS ("tafff_wifi") first, then
 * falls back to compile-time WIFI_SSID / WIFI_PASS / static-IP defaults.
 * Returns true if a non-empty SSID was loaded.
 */
bool wifi_portal_load_creds(wifi_creds_t *out);

/**
 * Persist Wi-Fi STA credentials in NVS ("tafff_wifi"). Never logs password.
 */
esp_err_t wifi_portal_save_creds(const wifi_creds_t *creds);

/**
 * Erase saved NVS Wi-Fi credentials ("tafff_wifi").
 */
esp_err_t wifi_portal_clear_creds(void);

/**
 * Build deterministic setup AP name "TAFF-Setup-XXXX" from ESP32-S3 MAC.
 */
void wifi_portal_build_ap_ssid(char *out, size_t len);

/**
 * Open the local SoftAP ("TAFF-Setup-XXXX" at 192.168.4.1 in WIFI_MODE_APSTA),
 * start the Core-0 captive DNS responder (UDP :53), and start the Core-0
 * captive portal HTTP server (TCP :80). Idempotent.
 */
esp_err_t wifi_portal_start_ap(void);

/**
 * Cleanly stop the captive DNS responder and port-80 portal server and return
 * Wi-Fi to pure low-latency WIFI_MODE_STA (WIFI_PS_NONE). Idempotent.
 */
void wifi_portal_stop_ap(void);

/**
 * Returns true while the local setup AP + captive portal is active.
 */
bool wifi_portal_is_ap_active(void);

/**
 * Schedule automatic AP shutdown after delay_ms (Core 0 task), allowing the
 * HTTP client to receive its JSON confirmation before AP tears down.
 */
void wifi_portal_schedule_ap_stop(uint32_t delay_ms);

/**
 * Register /setup and /api/... provisioning routes on an existing httpd server
 * (used on port 8080 so Wi-Fi can also be reconfigured anytime over LAN).
 */
void wifi_portal_register_routes(httpd_handle_t server);
