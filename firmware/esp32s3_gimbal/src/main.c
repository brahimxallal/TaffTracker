#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"

#include "driver/gpio.h"

#include "config.h"
#include "servo_driver.h"
#include "comm_task.h"
#include "control_task.h"
#include "ota_server.h"

static const char *TAG = "tafff";

void app_main(void)
{
    ESP_LOGI(TAG, "╔══════════════════════════════════════════════════╗");
    ESP_LOGI(TAG, "║  TAFFF Gimbal Tracker — ESP32-S3-N16R8 Perfboard ║");
    ESP_LOGI(TAG, "║  Pan=GPIO%d Tilt=GPIO%d Relay=GPIO%d Laser=GPIO%d  ║",
             PIN_SERVO_PAN, PIN_SERVO_TILT, PIN_RELAY, PIN_LASER);
    ESP_LOGI(TAG, "║  MCPWM=%luHz(0.33us,180d) Ctrl=%dHz+Wake OTA=:%d ║",
             (unsigned long)SERVO_FREQ_HZ, TAFFF_CONTROL_HZ, TAFFF_OTA_PORT);
    ESP_LOGI(TAG, "╚══════════════════════════════════════════════════╝");

    /* 0. Safe boot step 1: force Relay (GPIO 4, Active-HIGH) and Laser (GPIO 14,
     *    Active-HIGH) LOW before enabling output drivers so the DC motor and laser
     *    can NEVER glitch ON during boot/reset. Internal pull-downs reinforce the
     *    onboard 10 kOhm hardware pull-down resistors. */
    gpio_set_level(PIN_RELAY, RELAY_IDLE_LEVEL);
    gpio_set_level(PIN_LASER, LASER_IDLE_LEVEL);
    gpio_config_t safe_out_cfg = {
        .pin_bit_mask = (1ULL << PIN_RELAY) | (1ULL << PIN_LASER),
        .mode         = GPIO_MODE_OUTPUT,
        .pull_up_en   = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_ENABLE,
        .intr_type    = GPIO_INTR_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&safe_out_cfg));
    gpio_set_level(PIN_RELAY, RELAY_IDLE_LEVEL);
    gpio_set_level(PIN_LASER, LASER_IDLE_LEVEL);
    ESP_LOGI(TAG, "Safe outputs LOW: Relay=GPIO%d (Active-HIGH), Laser=GPIO%d (Active-HIGH)",
             PIN_RELAY, PIN_LASER);

    /* 1. Safe boot step 2: initialize NVS calibration offsets before control starts */
    ESP_ERROR_CHECK(comm_nvs_init());

    /* 2. Safe boot step 3: initialize hardware MCPWM (pre-loads 1500 us neutral on
     *    GPIO 5 & GPIO 6 comparators BEFORE enabling PWM output — zero boot snap) */
    ESP_ERROR_CHECK(servo_init());

    /* 3. Start USB CDC communication task (pinned to Core 0) */
    ESP_ERROR_CHECK(comm_usb_start());

    bool wifi_ota_started = false;
#if defined(CONFIG_ESP_WIFI_ENABLED) && (!defined(TAFFF_UART_INGEST) || TAFFF_UART_INGEST == 0)
    /* 4. Start WiFi (NVS creds -> compile-time fallback -> automatic Setup AP)
     *    plus Core-0 HTTP OTA & /setup provisioning server. */
    esp_err_t wifi_err = comm_wifi_start();
    if (wifi_err != ESP_OK) {
        ESP_LOGW(TAG, "WiFi start failed (%s), USB-only mode", esp_err_to_name(wifi_err));
    } else {
        esp_err_t ota_err = ota_server_start();
        if (ota_err != ESP_OK) {
            ESP_LOGW(TAG, "OTA server start failed (%s)", esp_err_to_name(ota_err));
        } else {
            wifi_ota_started = true;
        }
    }
#endif

    /* 5. Start deterministic 200 Hz control loop (esp_timer pinned to Core 1) */
    ESP_ERROR_CHECK(control_start());

    /* 6. OTA rollback gate: if this boot is a fresh OTA candidate (PENDING_VERIFY),
     *    require Wi-Fi STA IP + HTTP OTA server reachability within 30 s before
     *    cancelling rollback. Otherwise automatically roll back to the previous
     *    working slot so a bad or unconfigured Wi-Fi image can never strand the board. */
    if (ota_is_pending_verify()) {
        if (!wifi_ota_started || !comm_wifi_wait_connected(30000)) {
            ota_rollback_if_pending("WiFi STA IP + OTA server not ready within 30s");
        }
    }
    ota_confirm_running_app();

    ESP_LOGI(TAG, "All systems go. Waiting for tracking packets...");

    /* app_main returns — FreeRTOS deletes this task, freeing stack memory.
     * All work continues in comm/OTA tasks (Core 0) and control timer (Core 1). */
}
