#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "config.h"
#include "protocol.h"
#include "wifi_portal.h"
#include "esp_err.h"

/**
 * Start the USB CDC receive task (pinned to Core 0).
 */
esp_err_t comm_usb_start(void);

/**
 * Start WiFi STA (using NVS credentials first, else compile-time defaults) with
 * automatic fallback to Setup AP ("TAFF-Setup-XXXX" @ 192.168.4.1) if no SSID is
 * saved or STA fails to connect within 12 s. Also starts UDP :6000 receiver.
 */
esp_err_t comm_wifi_start(void);

/**
 * Block up to timeout_ms waiting for WiFi STA to acquire an IPv4 address.
 * Returns true if connected with IP, false on timeout or if WiFi was not started.
 */
bool comm_wifi_wait_connected(uint32_t timeout_ms);

/**
 * Thread-safe Wi-Fi STA state helpers used by wifi_portal.c.
 */
bool comm_wifi_is_connected(void);
void comm_wifi_pause_reconnect(bool paused);
void comm_wifi_get_info(bool *connected, char *ssid, size_t ssid_len, char *ip, size_t ip_len);

/**
 * Live-test new Wi-Fi credentials in APSTA mode without kicking the user off
 * Setup AP. Saves to NVS on success and fills ip_out; fills err_out on failure.
 */
bool comm_wifi_test_and_connect(const wifi_creds_t *creds,
                                uint32_t timeout_ms,
                                char *ip_out, size_t ip_len,
                                char *err_out, size_t err_len);

/**
 * Read the latest tracking command (thread-safe, lock-free for reader).
 * Returns false if no command has been received yet.
 */
bool comm_get_latest_command(tracking_command_t *out);

/**
 * Initialize NVS and load calibration offsets. Called early in startup.
 * Returns ESP_OK on success.
 */
esp_err_t comm_nvs_init(void);

/**
 * Get the current calibration offsets (degrees). Thread-safe.
 */
void comm_get_offsets(float *pan_deg, float *tilt_deg);

/**
 * Get NVS-backed control parameters. Thread-safe.
 */
void comm_get_control_params(float *dz_deg, float *dzp_deg, float *max_vel, float *max_acc);

typedef struct {
    uint32_t udp_rx_ok;
    uint32_t udp_rx_bad;
    uint32_t usb_rx_ok;
    int8_t   wifi_rssi;
} comm_perf_stats_t;

/**
 * Snapshot UDP/USB packet counters and live Wi-Fi RSSI for GET /health.
 */
void comm_get_perf_stats(comm_perf_stats_t *out);
