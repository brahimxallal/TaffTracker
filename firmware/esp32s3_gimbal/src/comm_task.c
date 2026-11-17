#include "comm_task.h"
#include "config.h"

#include <string.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "driver/usb_serial_jtag.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "lwip/sockets.h"

static const char *TAG = "comm";

/* ── NVS-backed calibration offsets ──────────────────────────────────── */

static float s_pan_offset_deg  = PAN_OFFSET_DEG;   /* compile-time default */
static float s_tilt_offset_deg = TILT_OFFSET_DEG;

/* ── NVS-backed control parameters (runtime-tunable) ─────────────────── */
static float s_dead_zone_deg     = DEAD_ZONE_DEG;
static float s_dead_zone_pred_deg = DEAD_ZONE_PRED_DEG;
static float s_max_vel_dps       = MAX_VEL_DPS;
static float s_max_accel_dpss    = MAX_ACCEL_DPSS;

void comm_get_offsets(float *pan_deg, float *tilt_deg)
{
    *pan_deg  = s_pan_offset_deg;
    *tilt_deg = s_tilt_offset_deg;
}

void comm_get_control_params(float *dz_deg, float *dzp_deg, float *max_vel, float *max_acc)
{
    *dz_deg   = s_dead_zone_deg;
    *dzp_deg  = s_dead_zone_pred_deg;
    *max_vel  = s_max_vel_dps;
    *max_acc  = s_max_accel_dpss;
}

static void nvs_load_offsets(void)
{
    nvs_handle_t h;
    if (nvs_open(NVS_NAMESPACE, NVS_READONLY, &h) == ESP_OK) {
        int16_t pan_cd, tilt_cd;
        if (nvs_get_i16(h, NVS_KEY_PAN_OFFSET, &pan_cd) == ESP_OK &&
            nvs_get_i16(h, NVS_KEY_TILT_OFFSET, &tilt_cd) == ESP_OK) {
            s_pan_offset_deg  = pan_cd / 100.0f;
            s_tilt_offset_deg = tilt_cd / 100.0f;
            ESP_LOGI(TAG, "NVS offsets loaded: pan=%.2f° tilt=%.2f°",
                     s_pan_offset_deg, s_tilt_offset_deg);
        } else {
            ESP_LOGI(TAG, "No NVS offsets found, using defaults: pan=%.1f° tilt=%.1f°",
                     s_pan_offset_deg, s_tilt_offset_deg);
        }
        /* Load runtime-tunable control parameters */
        int16_t val;
        if (nvs_get_i16(h, NVS_KEY_DEAD_ZONE, &val) == ESP_OK)
            s_dead_zone_deg = val / 100.0f;
        if (nvs_get_i16(h, NVS_KEY_DEAD_ZONE_P, &val) == ESP_OK)
            s_dead_zone_pred_deg = val / 100.0f;
        if (nvs_get_i16(h, NVS_KEY_MAX_VEL, &val) == ESP_OK)
            s_max_vel_dps = (float)val;
        if (nvs_get_i16(h, NVS_KEY_MAX_ACCEL, &val) == ESP_OK)
            s_max_accel_dpss = (float)val;
        ESP_LOGI(TAG, "Control params: dz=%.2f° dzp=%.2f° vel=%.0f acc=%.0f",
                 s_dead_zone_deg, s_dead_zone_pred_deg, s_max_vel_dps, s_max_accel_dpss);
        nvs_close(h);
    }
}

static esp_err_t nvs_save_offsets(float pan_deg, float tilt_deg)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NAMESPACE, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    int16_t pan_cd  = (int16_t)lroundf(pan_deg * 100.0f);
    int16_t tilt_cd = (int16_t)lroundf(tilt_deg * 100.0f);
    err = nvs_set_i16(h, NVS_KEY_PAN_OFFSET, pan_cd);
    if (err == ESP_OK) err = nvs_set_i16(h, NVS_KEY_TILT_OFFSET, tilt_cd);
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    if (err == ESP_OK) {
        s_pan_offset_deg  = pan_cd / 100.0f;
        s_tilt_offset_deg = tilt_cd / 100.0f;
        ESP_LOGI(TAG, "NVS offsets saved: pan=%.2f° tilt=%.2f°", pan_deg, tilt_deg);
    }
    return err;
}

static esp_err_t nvs_erase_offsets(void)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NAMESPACE, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = nvs_erase_key(h, NVS_KEY_PAN_OFFSET);
    if (err == ESP_ERR_NVS_NOT_FOUND) err = ESP_OK;
    if (err == ESP_OK) {
        err = nvs_erase_key(h, NVS_KEY_TILT_OFFSET);
        if (err == ESP_ERR_NVS_NOT_FOUND) err = ESP_OK;
    }
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    if (err != ESP_OK) return err;
    s_pan_offset_deg  = PAN_OFFSET_DEG;
    s_tilt_offset_deg = TILT_OFFSET_DEG;
    ESP_LOGI(TAG, "NVS offsets erased, defaults restored: pan=%.1f° tilt=%.1f°",
             s_pan_offset_deg, s_tilt_offset_deg);
    return err;
}

esp_err_t comm_nvs_init(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        err = nvs_flash_init();
    }
    if (err == ESP_OK) {
        nvs_load_offsets();
    }
    return err;
}

/* ── Shared command buffer (written by comm tasks, read by control) ──── */

static portMUX_TYPE s_cmd_lock = portMUX_INITIALIZER_UNLOCKED;
static tracking_command_t s_latest_cmd;
static volatile bool s_cmd_valid = false;

/* One freshness history spans USB and UDP, including redundant packets. */
static protocol_receiver_t s_receiver;

static void publish_command(const tracking_packet_v2_t *packet, int channel)
{
    int64_t now_us = esp_timer_get_time();
    portENTER_CRITICAL(&s_cmd_lock);
    if (protocol_receiver_accept(&s_receiver, packet, channel, now_us)) {
        packet_to_command(packet, &s_latest_cmd, now_us);
        s_cmd_valid = true;
    }
    portEXIT_CRITICAL(&s_cmd_lock);
}

bool comm_get_latest_command(tracking_command_t *out)
{
    portENTER_CRITICAL(&s_cmd_lock);
    bool valid = s_cmd_valid;
    if (valid) {
        *out = s_latest_cmd;
    }
    portEXIT_CRITICAL(&s_cmd_lock);
    return valid;
}

/* ── Calibration packet parsing (USB only) ───────────────────────────── */

static void cal_send_response(uint8_t cmd, int16_t pan_cd, int16_t tilt_cd)
{
    uint8_t pkt[CAL_PACKET_SIZE];
    pkt[0] = CAL_HEADER;
    pkt[1] = cmd;
    memcpy(&pkt[2], &pan_cd, 2);
    memcpy(&pkt[4], &tilt_cd, 2);
    uint16_t reserved = 0;
    memcpy(&pkt[6], &reserved, 2);
    uint16_t crc = crc16_ccitt(&pkt[1], CAL_PACKET_SIZE - 3);
    memcpy(&pkt[8], &crc, 2);
    usb_serial_jtag_write_bytes(pkt, CAL_PACKET_SIZE, pdMS_TO_TICKS(100));
}

static void handle_cal_packet(const cal_packet_t *cal)
{
    int16_t pan_cd  = (int16_t)lroundf(s_pan_offset_deg * 100.0f);
    int16_t tilt_cd = (int16_t)lroundf(s_tilt_offset_deg * 100.0f);

    switch (cal->command) {
    case CAL_CMD_SET_OFFSETS:
        if (nvs_save_offsets(cal->pan_cd / 100.0f, cal->tilt_cd / 100.0f) != ESP_OK) {
            ESP_LOGE(TAG, "Calibration persistence failed; no success response");
            return;
        }
        pan_cd  = cal->pan_cd;
        tilt_cd = cal->tilt_cd;
        break;
    case CAL_CMD_GET_OFFSETS:
        /* Just respond with current offsets */
        break;
    case CAL_CMD_RESET_DEFAULTS:
        if (nvs_erase_offsets() != ESP_OK) {
            ESP_LOGE(TAG, "Calibration reset failed; no success response");
            return;
        }
        pan_cd  = (int16_t)lroundf(PAN_OFFSET_DEG * 100.0f);
        tilt_cd = (int16_t)lroundf(TILT_OFFSET_DEG * 100.0f);
        break;
    default:
        ESP_LOGW(TAG, "Unknown calibration command: 0x%02x", cal->command);
        return;
    }
    cal_send_response(cal->command, pan_cd, tilt_cd);
}

/* ── USB CDC receive task ────────────────────────────────────────────── */

static void handle_usb_frame(const protocol_frame_t *frame, void *context)
{
    (void)context;
    if (frame->tracking.header == PROTO_HEADER_V2)
        publish_command(&frame->tracking, CHANNEL_USB);
    else
        handle_cal_packet(&frame->calibration);
}

static void usb_rx_task(void *arg)
{
    uint8_t buf[128];
    protocol_stream_t stream = {0};

    ESP_LOGI(TAG, "USB CDC RX task started");

    while (1) {
        int n = usb_serial_jtag_read_bytes(buf, sizeof(buf), pdMS_TO_TICKS(1));
        if (n <= 0) continue;
        for (int i = 0; i < n; ++i)
            protocol_stream_feed(&stream, buf[i], handle_usb_frame, NULL);
    }
}

esp_err_t comm_usb_start(void)
{
    usb_serial_jtag_driver_config_t cfg = {
        .rx_buffer_size = TAFFF_USB_RX_BUFFER,
        .tx_buffer_size = TAFFF_USB_TX_BUFFER,
    };
    esp_err_t err = usb_serial_jtag_driver_install(&cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "USB SJ driver install failed: %s", esp_err_to_name(err));
        return err;
    }

    BaseType_t ret = xTaskCreatePinnedToCore(
        usb_rx_task, "usb_rx", 4096, NULL, 5, NULL, 0 /* Core 0 */
    );
    if (ret != pdPASS) {
        ESP_LOGE(TAG, "Failed to create USB RX task");
        return ESP_FAIL;
    }
    return ESP_OK;
}

/* ── WiFi event handling ─────────────────────────────────────────────── */

static EventGroupHandle_t s_wifi_event_group;
#define WIFI_CONNECTED_BIT BIT0

static void wifi_event_handler(void *arg, esp_event_base_t base,
                               int32_t event_id, void *event_data)
{
    if (base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        ESP_LOGW(TAG, "WiFi disconnected, reconnecting in 1s...");
        xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        vTaskDelay(pdMS_TO_TICKS(1000));
        esp_wifi_connect();
    } else if (base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        ESP_LOGI(TAG, "Got IP: " IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

static esp_err_t apply_static_wifi_ip(esp_netif_t *netif)
{
    if (WIFI_STATIC_IP[0] == '\0') {
        return ESP_OK;
    }

    if (WIFI_GATEWAY[0] == '\0' || WIFI_NETMASK[0] == '\0') {
        ESP_LOGW(TAG, "Static WiFi IP requested but gateway/netmask missing; using DHCP");
        return ESP_OK;
    }

    esp_netif_ip_info_t ip_info = {0};
    if (esp_netif_str_to_ip4(WIFI_STATIC_IP, &ip_info.ip) != ESP_OK ||
        esp_netif_str_to_ip4(WIFI_GATEWAY, &ip_info.gw) != ESP_OK ||
        esp_netif_str_to_ip4(WIFI_NETMASK, &ip_info.netmask) != ESP_OK) {
        ESP_LOGW(TAG, "Invalid static WiFi IP settings; using DHCP");
        return ESP_OK;
    }

    esp_err_t err = esp_netif_dhcpc_stop(netif);
    if (err != ESP_OK && err != ESP_ERR_ESP_NETIF_DHCP_ALREADY_STOPPED) {
        ESP_LOGW(TAG, "Failed to stop WiFi DHCP client: %s", esp_err_to_name(err));
        return err;
    }

    err = esp_netif_set_ip_info(netif, &ip_info);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "Failed to set static WiFi IP: %s", esp_err_to_name(err));
        return err;
    }

    if (WIFI_DNS[0] != '\0') {
        esp_netif_dns_info_t dns_info = {0};
        if (esp_netif_str_to_ip4(WIFI_DNS, &dns_info.ip.u_addr.ip4) == ESP_OK) {
            dns_info.ip.type = ESP_IPADDR_TYPE_V4;
            esp_netif_set_dns_info(netif, ESP_NETIF_DNS_MAIN, &dns_info);
        } else {
            ESP_LOGW(TAG, "Invalid static WiFi DNS '%s'; continuing without DNS override", WIFI_DNS);
        }
    }

    ESP_LOGI(TAG, "Using static WiFi IP %s gateway %s netmask %s",
             WIFI_STATIC_IP, WIFI_GATEWAY, WIFI_NETMASK);
    return ESP_OK;
}

/* ── WiFi UDP receive task ───────────────────────────────────────────── */

static void udp_rx_task(void *arg)
{
    /* Cold WiFi association can exceed 10s; keep UDP alive until STA has an IP. */
    while (1) {
        EventBits_t bits = xEventGroupWaitBits(s_wifi_event_group, WIFI_CONNECTED_BIT,
                            pdFALSE, pdTRUE, pdMS_TO_TICKS(10000));
        if (bits & WIFI_CONNECTED_BIT) {
            break;
        }
        ESP_LOGW(TAG, "WiFi not connected yet; UDP RX still waiting");
    }

    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock < 0) {
        ESP_LOGE(TAG, "Socket creation failed");
        vTaskDelete(NULL);
        return;
    }

    struct sockaddr_in addr = {
        .sin_family = AF_INET,
        .sin_port = htons(UDP_PORT),
        .sin_addr.s_addr = htonl(INADDR_ANY),
    };
    if (bind(sock, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        ESP_LOGE(TAG, "Socket bind failed");
        close(sock);
        vTaskDelete(NULL);
        return;
    }

    /* 1ms receive timeout — keep tight for low-latency control */
    struct timeval tv = { .tv_sec = 0, .tv_usec = 1000 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    uint8_t buf[64];
    ESP_LOGI(TAG, "UDP RX listening on port %d", UDP_PORT);

    while (1) {
        int n = recvfrom(sock, buf, sizeof(buf), 0, NULL, NULL);
        if (n == PROTO_PACKET_SIZE) {
            tracking_packet_v2_t pkt;
            if (packet_parse(buf, n, &pkt)) {
                publish_command(&pkt, CHANNEL_WIFI);
            }
        }
    }
}

esp_err_t comm_wifi_start(void)
{
    s_wifi_event_group = xEventGroupCreate();

    /* NVS is already initialized by comm_nvs_init() in app_main */

    esp_err_t err;

    err = esp_netif_init();
    if (err != ESP_OK) return err;
    err = esp_event_loop_create_default();
    if (err != ESP_OK) return err;
    esp_netif_t *sta_netif = esp_netif_create_default_wifi_sta();
    if (sta_netif == NULL) return ESP_FAIL;
    err = apply_static_wifi_ip(sta_netif);
    if (err != ESP_OK) return err;

    wifi_init_config_t wifi_cfg = WIFI_INIT_CONFIG_DEFAULT();
    err = esp_wifi_init(&wifi_cfg);
    if (err != ESP_OK) return err;

    err = esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID,
                                     &wifi_event_handler, NULL);
    if (err != ESP_OK) return err;
    err = esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP,
                                     &wifi_event_handler, NULL);
    if (err != ESP_OK) return err;

    wifi_config_t sta_cfg = {
        .sta = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASS,
        },
    };
    err = esp_wifi_set_mode(WIFI_MODE_STA);
    if (err != ESP_OK) return err;
    err = esp_wifi_set_config(WIFI_IF_STA, &sta_cfg);
    if (err != ESP_OK) return err;
    err = esp_wifi_start();
    if (err != ESP_OK) return err;
    esp_wifi_set_ps(WIFI_PS_NONE);  /* Best-effort: disable power save */
    err = esp_wifi_connect();
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "WiFi connect failed: %s — continuing USB-only", esp_err_to_name(err));
        return err;
    }

    ESP_LOGI(TAG, "WiFi STA connecting to %s (PS=NONE)...", WIFI_SSID);

    BaseType_t ret = xTaskCreatePinnedToCore(
        udp_rx_task, "udp_rx", 4096, NULL, 5, NULL, 0 /* Core 0 */
    );
    return (ret == pdPASS) ? ESP_OK : ESP_FAIL;
}
