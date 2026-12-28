#include "ota_server.h"
#include "comm_task.h"
#include "config.h"
#include "control_task.h"
#include "servo_driver.h"
#include "wifi_portal.h"

#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "esp_app_desc.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_ota_ops.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "mbedtls/sha256.h"

static const char *TAG = "ota";

#define OTA_PROJECT_NAME    "esp32s3_gimbal"
#define OTA_CHUNK_BYTES     4096
#define OTA_DEADLINE_US     120000000LL   /* 120 s overall upload timeout */
#define OTA_STALL_US        15000000LL    /* 15 s receive stall timeout   */

static httpd_handle_t s_httpd = NULL;
static volatile bool  s_ota_busy = false;
static bool           s_rollback_confirmed = false;
static uint8_t        s_chunk_buf[OTA_CHUNK_BYTES];

static bool ct_str_equal(const char *a, const char *b)
{
    size_t la = strlen(a);
    size_t lb = strlen(b);
    size_t n  = (la < lb) ? la : lb;
    unsigned char diff = (unsigned char)(la ^ lb);
    for (size_t i = 0; i < n; i++) {
        diff |= (unsigned char)(a[i] ^ b[i]);
    }
    return diff == 0 && la == lb;
}

static bool ota_check_auth(httpd_req_t *req)
{
    if (OTA_TOKEN[0] == '\0') {
        return true;
    }
    char hdr[160] = {0};
    if (httpd_req_get_hdr_value_str(req, "Authorization", hdr, sizeof(hdr)) == ESP_OK) {
        const char *prefix = "Bearer ";
        size_t plen = strlen(prefix);
        if (strncmp(hdr, prefix, plen) == 0 && ct_str_equal(hdr + plen, OTA_TOKEN)) {
            return true;
        }
    }
    memset(hdr, 0, sizeof(hdr));
    if (httpd_req_get_hdr_value_str(req, "X-OTA-Token", hdr, sizeof(hdr)) == ESP_OK) {
        if (ct_str_equal(hdr, OTA_TOKEN)) {
            return true;
        }
    }
    return false;
}

static esp_err_t send_json(httpd_req_t *req, const char *status, const char *json)
{
    httpd_resp_set_status(req, status);
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Connection", "close");
    return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

static const char *ota_state_str(esp_ota_img_states_t st)
{
    switch (st) {
    case ESP_OTA_IMG_NEW:            return "new";
    case ESP_OTA_IMG_PENDING_VERIFY: return "pending_verify";
    case ESP_OTA_IMG_VALID:          return "valid";
    case ESP_OTA_IMG_INVALID:        return "invalid";
    case ESP_OTA_IMG_ABORTED:        return "aborted";
    default:                         return "undefined";
    }
}

static void reboot_task(void *arg)
{
    (void)arg;
    vTaskDelay(pdMS_TO_TICKS(600));
    ESP_LOGI(TAG, "Disconnecting WiFi cleanly and rebooting into new OTA image...");
    (void)esp_wifi_disconnect();
    vTaskDelay(pdMS_TO_TICKS(150));
    (void)esp_wifi_stop();
    esp_restart();
}

static esp_err_t status_handler(httpd_req_t *req)
{
    const esp_partition_t *running = esp_ota_get_running_partition();
    const esp_partition_t *next    = esp_ota_get_next_update_partition(NULL);
    const esp_app_desc_t  *app     = esp_app_get_description();
    esp_ota_img_states_t   img_st  = ESP_OTA_IMG_UNDEFINED;
    if (running) {
        (void)esp_ota_get_state_partition(running, &img_st);
    }

    char ap_ssid[32] = {0};
    wifi_portal_build_ap_ssid(ap_ssid, sizeof(ap_ssid));

    control_perf_stats_t cperf = {0};
    comm_perf_stats_t    nperf = {0};
    control_get_perf_stats(&cperf);
    comm_get_perf_stats(&nperf);

    char body[960];
    snprintf(body, sizeof(body),
             "{\"ok\":true,\"project\":\"%s\",\"version\":\"%s\","
             "\"compile_date\":\"%s\",\"compile_time\":\"%s\","
             "\"running_slot\":\"%s\",\"next_slot\":\"%s\","
             "\"ota_state\":\"%s\",\"rollback_verified\":%s,"
             "\"wifi_configured\":%s,\"ap_active\":%s,\"ap_ssid\":\"%s\","
             "\"auth_required\":%s,\"ota_busy\":%s,"
             "\"pins\":{\"relay\":%d,\"pan\":%d,\"tilt\":%d,\"laser\":%d},"
             "\"pwm_hz\":%lu,\"pwm_res_ns\":%lu,\"phase_interleaved\":%s,\"ctrl_hz\":%d,"
             "\"perf\":{\"udp_rx_ok\":%lu,\"udp_rx_bad\":%lu,\"usb_rx_ok\":%lu,"
             "\"rx_to_pwm_ema_us\":%lu,\"rx_to_pwm_max_us\":%lu,\"ctrl_exec_max_us\":%lu,"
             "\"wifi_rssi\":%d},"
             "\"pulse_us\":[%lu,%lu],\"attached\":[%s,%s],\"uptime_ms\":%lld}",
             app ? app->project_name : OTA_PROJECT_NAME,
             app ? app->version : "unknown",
             app ? app->date : "",
             app ? app->time : "",
             running ? running->label : "none",
             next ? next->label : "none",
             ota_state_str(img_st),
             s_rollback_confirmed ? "true" : "false",
             (WIFI_SSID[0] != '\0') ? "true" : "false",
             wifi_portal_is_ap_active() ? "true" : "false",
             ap_ssid,
             (OTA_TOKEN[0] != '\0') ? "true" : "false",
             s_ota_busy ? "true" : "false",
             PIN_RELAY, PIN_SERVO_PAN, PIN_SERVO_TILT, PIN_LASER,
             (unsigned long)SERVO_FREQ_HZ,
             (unsigned long)(1000UL / MCPWM_TICKS_PER_US),
             servo_is_phase_interleaved() ? "true" : "false",
             TAFFF_CONTROL_HZ,
             (unsigned long)nperf.udp_rx_ok,
             (unsigned long)nperf.udp_rx_bad,
             (unsigned long)nperf.usb_rx_ok,
             (unsigned long)cperf.rx_to_pwm_ema_us,
             (unsigned long)cperf.rx_to_pwm_max_us,
             (unsigned long)cperf.ctrl_exec_max_us,
             (int)nperf.wifi_rssi,
             (unsigned long)servo_get_pulse_us(SERVO_CH_PAN),
             (unsigned long)servo_get_pulse_us(SERVO_CH_TILT),
             servo_is_attached(SERVO_CH_PAN) ? "true" : "false",
             servo_is_attached(SERVO_CH_TILT) ? "true" : "false",
             (long long)(esp_timer_get_time() / 1000LL));

    return send_json(req, "200 OK", body);
}

static void resume_safe_control_after_abort(void)
{
    gpio_set_level(PIN_RELAY, RELAY_IDLE_LEVEL);
    gpio_set_level(PIN_LASER, LASER_IDLE_LEVEL);
    servo_set_pulse_us(SERVO_CH_PAN,  SERVO_NEUTRAL_US);
    servo_set_pulse_us(SERVO_CH_TILT, SERVO_NEUTRAL_US);
    (void)control_start();
    s_ota_busy = false;
}

static esp_err_t ota_handler(httpd_req_t *req)
{
    if (!ota_check_auth(req)) {
        return send_json(req, "401 Unauthorized", "{\"ok\":false,\"error\":\"unauthorized\"}");
    }

    char intent[32] = {0};
    if (httpd_req_get_hdr_value_str(req, "X-TAFF-Update", intent, sizeof(intent)) != ESP_OK ||
        strcmp(intent, OTA_PROJECT_NAME) != 0) {
        return send_json(req, "400 Bad Request",
                         "{\"ok\":false,\"error\":\"X-TAFF-Update: esp32s3_gimbal header required\"}");
    }

    char expected_sha[65] = {0};
    bool verify_sha = false;
    if (httpd_req_get_hdr_value_str(req, "X-TAFF-SHA256", expected_sha, sizeof(expected_sha)) == ESP_OK) {
        if (strlen(expected_sha) != 64) {
            return send_json(req, "400 Bad Request",
                             "{\"ok\":false,\"error\":\"X-TAFF-SHA256 must be 64 hex chars\"}");
        }
        for (int i = 0; i < 64; i++) {
            expected_sha[i] = (char)tolower((unsigned char)expected_sha[i]);
            if (!isxdigit((unsigned char)expected_sha[i])) {
                return send_json(req, "400 Bad Request",
                                 "{\"ok\":false,\"error\":\"invalid hex in X-TAFF-SHA256\"}");
            }
        }
        verify_sha = true;
    }

    const esp_partition_t *partition = esp_ota_get_next_update_partition(NULL);
    if (!partition) {
        return send_json(req, "500 Internal Server Error",
                         "{\"ok\":false,\"error\":\"no dual-OTA partition table installed\"}");
    }
    if (req->content_len < 256 || (size_t)req->content_len > partition->size) {
        return send_json(req, "400 Bad Request",
                         "{\"ok\":false,\"error\":\"invalid firmware size\"}");
    }

    if (s_ota_busy) {
        return send_json(req, "409 Conflict", "{\"ok\":false,\"error\":\"OTA already in progress\"}");
    }
    s_ota_busy = true;

    /* ── Hardware-safe OTA entry: cut Relay/Laser, stop Core 1 loop, detach servos ── */
    gpio_set_level(PIN_RELAY, RELAY_IDLE_LEVEL);
    gpio_set_level(PIN_LASER, LASER_IDLE_LEVEL);
    control_stop();
    servo_detach(SERVO_CH_PAN);
    servo_detach(SERVO_CH_TILT);

    ESP_LOGI(TAG, "Starting OTA write to slot '%s' (%d bytes, sha256=%s)",
             partition->label, req->content_len, verify_sha ? "verified" : "none");

    esp_ota_handle_t handle = 0;
    /* Erase 4 KB sectors on demand as chunks arrive (content_len already verified <= partition->size)
     * so upfront full-slot flash erase never stalls the HTTP/TCP receive window. */
    esp_err_t err = esp_ota_begin(partition, OTA_WITH_SEQUENTIAL_WRITES, &handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_ota_begin failed: %s", esp_err_to_name(err));
        resume_safe_control_after_abort();
        return send_json(req, "500 Internal Server Error", "{\"ok\":false,\"error\":\"esp_ota_begin failed\"}");
    }

    mbedtls_sha256_context sha_ctx;
    if (verify_sha) {
        mbedtls_sha256_init(&sha_ctx);
        mbedtls_sha256_starts(&sha_ctx, 0);
    }

    size_t remaining   = (size_t)req->content_len;
    size_t received    = 0;
    int64_t deadline   = esp_timer_get_time() + OTA_DEADLINE_US;
    int64_t progress   = esp_timer_get_time();

    while (remaining > 0) {
        size_t to_read = (remaining < sizeof(s_chunk_buf)) ? remaining : sizeof(s_chunk_buf);
        int n = httpd_req_recv(req, (char *)s_chunk_buf, to_read);
        int64_t now = esp_timer_get_time();

        if (n == HTTPD_SOCK_ERR_TIMEOUT) {
            if ((now - progress) < OTA_STALL_US && now < deadline) {
                vTaskDelay(1);
                continue;
            }
        }
        if (n <= 0 || now >= deadline) {
            ESP_LOGE(TAG, "OTA receive aborted (n=%d) after %u bytes", n, (unsigned)received);
            if (verify_sha) mbedtls_sha256_free(&sha_ctx);
            esp_ota_abort(handle);
            resume_safe_control_after_abort();
            return send_json(req, "500 Internal Server Error",
                             "{\"ok\":false,\"error\":\"OTA stream interrupted; active image retained\"}");
        }

        if (received == 0 && s_chunk_buf[0] != 0xE9) {
            ESP_LOGE(TAG, "Invalid ESP image magic byte 0x%02x", s_chunk_buf[0]);
            if (verify_sha) mbedtls_sha256_free(&sha_ctx);
            esp_ota_abort(handle);
            resume_safe_control_after_abort();
            return send_json(req, "400 Bad Request",
                             "{\"ok\":false,\"error\":\"invalid ESP32 image magic; active image retained\"}");
        }

        err = esp_ota_write(handle, s_chunk_buf, (size_t)n);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "esp_ota_write failed: %s", esp_err_to_name(err));
            if (verify_sha) mbedtls_sha256_free(&sha_ctx);
            esp_ota_abort(handle);
            resume_safe_control_after_abort();
            return send_json(req, "500 Internal Server Error",
                             "{\"ok\":false,\"error\":\"flash write failed; active image retained\"}");
        }

        if (verify_sha) {
            mbedtls_sha256_update(&sha_ctx, s_chunk_buf, (size_t)n);
        }
        received  += (size_t)n;
        remaining -= (size_t)n;
        progress   = now;
    }

    if (verify_sha) {
        uint8_t digest[32];
        mbedtls_sha256_finish(&sha_ctx, digest);
        mbedtls_sha256_free(&sha_ctx);
        char actual_hex[65];
        for (int i = 0; i < 32; i++) {
            snprintf(actual_hex + i * 2, 3, "%02x", digest[i]);
        }
        actual_hex[64] = '\0';
        if (!ct_str_equal(actual_hex, expected_sha)) {
            ESP_LOGE(TAG, "OTA SHA-256 mismatch! Active image retained.");
            esp_ota_abort(handle);
            resume_safe_control_after_abort();
            return send_json(req, "400 Bad Request",
                             "{\"ok\":false,\"error\":\"SHA-256 mismatch; active image retained\"}");
        }
    }

    err = esp_ota_end(handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_ota_end validation failed: %s", esp_err_to_name(err));
        resume_safe_control_after_abort();
        return send_json(req, "400 Bad Request",
                         "{\"ok\":false,\"error\":\"image checksum validation failed\"}");
    }

    esp_app_desc_t new_desc = {0};
    if (esp_ota_get_partition_description(partition, &new_desc) != ESP_OK ||
        strcmp(new_desc.project_name, OTA_PROJECT_NAME) != 0) {
        ESP_LOGE(TAG, "Wrong firmware project '%s'; active image retained", new_desc.project_name);
        resume_safe_control_after_abort();
        return send_json(req, "400 Bad Request",
                         "{\"ok\":false,\"error\":\"wrong firmware project; active image retained\"}");
    }

    err = esp_ota_set_boot_partition(partition);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_ota_set_boot_partition failed: %s", esp_err_to_name(err));
        resume_safe_control_after_abort();
        return send_json(req, "500 Internal Server Error",
                         "{\"ok\":false,\"error\":\"failed to activate boot slot\"}");
    }

    char reply[192];
    snprintf(reply, sizeof(reply),
             "{\"ok\":true,\"updated\":true,\"slot\":\"%s\",\"bytes\":%u,\"rebooting\":true}",
             partition->label, (unsigned)received);
    ESP_LOGI(TAG, "OTA verified & staged to '%s' (%u bytes). Scheduling reboot...",
             partition->label, (unsigned)received);

    esp_err_t res = send_json(req, "200 OK", reply);
    if (xTaskCreatePinnedToCore(reboot_task, "ota_reboot", 2048, NULL, 3, NULL, 0) != pdPASS) {
        vTaskDelay(pdMS_TO_TICKS(600));
        esp_restart();
    }
    return res;
}

esp_err_t ota_server_start(void)
{
    if (s_httpd != NULL) {
        return ESP_OK;
    }
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.server_port       = TAFFF_OTA_PORT;
    cfg.core_id           = 0;      /* Core 0 isolation — never preempt Core 1 servo loop */
    cfg.stack_size        = 8192;
    cfg.max_uri_handlers  = 12;
    cfg.recv_wait_timeout = 10;
    cfg.send_wait_timeout = 10;
    cfg.lru_purge_enable  = true;

    esp_err_t err = httpd_start(&s_httpd, &cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "HTTP OTA server start failed: %s", esp_err_to_name(err));
        return err;
    }

    static const httpd_uri_t uri_status = {
        .uri     = "/status",
        .method  = HTTP_GET,
        .handler = status_handler,
    };
    static const httpd_uri_t uri_ota = {
        .uri     = "/ota",
        .method  = HTTP_POST,
        .handler = ota_handler,
    };
    ESP_ERROR_CHECK(httpd_register_uri_handler(s_httpd, &uri_status));
    ESP_ERROR_CHECK(httpd_register_uri_handler(s_httpd, &uri_ota));
    wifi_portal_register_routes(s_httpd);

    ESP_LOGI(TAG, "OTA & Setup HTTP server ready on port %d (Core 0, /status, /ota, /setup, auth=%s)",
             TAFFF_OTA_PORT, (OTA_TOKEN[0] != '\0') ? "token" : "header+sha256");
    return ESP_OK;
}

bool ota_is_pending_verify(void)
{
    const esp_partition_t *running = esp_ota_get_running_partition();
    if (!running) {
        return false;
    }
    esp_ota_img_states_t state = ESP_OTA_IMG_UNDEFINED;
    return (esp_ota_get_state_partition(running, &state) == ESP_OK &&
            state == ESP_OTA_IMG_PENDING_VERIFY);
}

void ota_confirm_running_app(void)
{
    const esp_partition_t *running = esp_ota_get_running_partition();
    if (!running) return;

    esp_ota_img_states_t state = ESP_OTA_IMG_UNDEFINED;
    if (esp_ota_get_state_partition(running, &state) == ESP_OK &&
        state == ESP_OTA_IMG_PENDING_VERIFY) {
        esp_err_t err = esp_ota_mark_app_valid_cancel_rollback();
        if (err == ESP_OK) {
            s_rollback_confirmed = true;
            ESP_LOGI(TAG, "OTA image in slot '%s' verified — rollback cancelled", running->label);
        } else {
            ESP_LOGE(TAG, "Failed to confirm OTA image: %s", esp_err_to_name(err));
        }
    } else {
        s_rollback_confirmed = true;
        ESP_LOGI(TAG, "Running from partition '%s' (state=%s)",
                 running->label, ota_state_str(state));
    }
}

void ota_rollback_if_pending(const char *reason)
{
    if (!ota_is_pending_verify()) {
        return;
    }
    ESP_LOGE(TAG, "OTA verification failed (%s) — rolling back to previous slot!",
             reason ? reason : "unhealthy");
    gpio_set_level(PIN_RELAY, RELAY_IDLE_LEVEL);
    gpio_set_level(PIN_LASER, LASER_IDLE_LEVEL);
    control_stop();
    servo_detach(SERVO_CH_PAN);
    servo_detach(SERVO_CH_TILT);
    vTaskDelay(pdMS_TO_TICKS(200));
    esp_ota_mark_app_invalid_rollback_and_reboot();
}
