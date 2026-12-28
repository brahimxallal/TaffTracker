#include "comm_task.h"
#include "config.h"
#include "control_task.h"
#include "ota_server.h"

#include <stdio.h>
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
#include "esp_netif_net_stack.h"
#include "nvs_flash.h"
#include "lwip/etharp.h"
#include "lwip/ip_addr.h"
#include "lwip/netif.h"
#include "lwip/pbuf.h"
#include "lwip/tcpip.h"
#include "lwip/udp.h"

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
static volatile uint32_t s_udp_rx_ok  = 0;
static volatile uint32_t s_udp_rx_bad = 0;
static volatile uint32_t s_usb_rx_ok  = 0;

/* One freshness history spans USB and UDP, including redundant packets. */
static protocol_receiver_t s_receiver;

static void publish_command(const tracking_packet_v2_t *packet, int channel)
{
    int64_t now_us = esp_timer_get_time();
    bool accepted = false;
    portENTER_CRITICAL(&s_cmd_lock);
    if (protocol_receiver_accept(&s_receiver, packet, channel, now_us)) {
        packet_to_command(packet, &s_latest_cmd, now_us);
        s_cmd_valid = true;
        accepted = true;
    }
    portEXIT_CRITICAL(&s_cmd_lock);
    if (accepted) {
        if (channel == CHANNEL_WIFI) s_udp_rx_ok++;
        else if (channel == CHANNEL_USB) s_usb_rx_ok++;
        /* Instant Core 0 -> Core 1 wake-up: MCPWM shadow register latches in < 150 us */
        control_notify_new_command();
    }
}

void comm_get_perf_stats(comm_perf_stats_t *out)
{
    if (!out) return;
    out->udp_rx_ok  = s_udp_rx_ok;
    out->udp_rx_bad = s_udp_rx_bad;
    out->usb_rx_ok  = s_usb_rx_ok;
    out->wifi_rssi  = 0;
    wifi_ap_record_t ap_info;
    if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
        out->wifi_rssi = ap_info.rssi;
    }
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

/* ── WiFi event handling, Auto-AP fallback & live provisioning test ──── */

static EventGroupHandle_t s_wifi_event_group = NULL;
static esp_netif_t       *s_sta_netif        = NULL;
static esp_netif_t       *s_ap_netif         = NULL;
static esp_timer_handle_t s_reconn_timer     = NULL;
static esp_timer_handle_t s_arp_timer        = NULL;
static portMUX_TYPE       s_wifi_lock        = portMUX_INITIALIZER_UNLOCKED;

static volatile bool      s_reconnect_paused = false;
static volatile bool      s_testing_creds    = false;
static volatile uint8_t   s_last_disc_reason = 0;
static char               s_active_ssid[33]  = {0};
static char               s_sta_ip_str[16]   = {0};

#define WIFI_CONNECTED_BIT BIT0
#define WIFI_TEST_FAIL_BIT BIT1
#define WIFI_FALLBACK_MS   12000
#define ARP_KEEPALIVE_US   45000000ULL /* 45 s: prevents 300 s router L2 FDB / Windows NUD aging */

static void arp_keepalive_tcpip_cb(void *arg)
{
    (void)arg;
    if (!s_sta_netif) return;
    struct netif *lwip_netif = (struct netif *)esp_netif_get_netif_impl(s_sta_netif);
    if (lwip_netif && netif_is_up(lwip_netif) && !ip4_addr_isany_val(*netif_ip4_addr(lwip_netif))) {
        (void)etharp_gratuitous(lwip_netif);
    }
}

static void arp_keepalive_timer_cb(void *arg)
{
    (void)arg;
    if (s_wifi_event_group && (xEventGroupGetBits(s_wifi_event_group) & WIFI_CONNECTED_BIT)) {
        (void)tcpip_callback_with_block(arp_keepalive_tcpip_cb, NULL, 0);
    }
}

static void reconn_timer_cb(void *arg)
{
    (void)arg;
    if (!s_reconnect_paused && !s_testing_creds && s_active_ssid[0] != '\0') {
        (void)esp_wifi_connect();
    }
}

static bool is_auth_failure_reason(uint8_t reason)
{
    switch (reason) {
    case WIFI_REASON_AUTH_FAIL:
    case WIFI_REASON_4WAY_HANDSHAKE_TIMEOUT:
    case WIFI_REASON_HANDSHAKE_TIMEOUT:
    case WIFI_REASON_MIC_FAILURE:
    case WIFI_REASON_AKMP_INVALID:
    case WIFI_REASON_PAIRWISE_CIPHER_INVALID:
    case WIFI_REASON_GROUP_CIPHER_INVALID:
    case WIFI_REASON_ASSOC_FAIL:
        return true;
    default:
        return false;
    }
}

static void wifi_event_handler(void *arg, esp_event_base_t base,
                               int32_t event_id, void *event_data)
{
    (void)arg;
    if (base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        wifi_event_sta_disconnected_t *ev = (wifi_event_sta_disconnected_t *)event_data;
        uint8_t reason = ev ? ev->reason : 0;
        s_last_disc_reason = reason;

        xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        if (s_arp_timer) (void)esp_timer_stop(s_arp_timer);
        portENTER_CRITICAL(&s_wifi_lock);
        s_sta_ip_str[0] = '\0';
        portEXIT_CRITICAL(&s_wifi_lock);

        if (s_testing_creds) {
            if (reason == WIFI_REASON_NO_AP_FOUND || is_auth_failure_reason(reason)) {
                xEventGroupSetBits(s_wifi_event_group, WIFI_TEST_FAIL_BIT);
            } else if (s_reconn_timer) {
                (void)esp_timer_stop(s_reconn_timer);
                (void)esp_timer_start_once(s_reconn_timer, 1500000ULL);
            }
            return;
        }

        if (!s_reconnect_paused && s_active_ssid[0] != '\0' && s_reconn_timer) {
            uint64_t backoff_us = wifi_portal_is_ap_active() ? 15000000ULL : 2000000ULL;
            ESP_LOGW(TAG, "WiFi disconnected (reason=%u), retry in %ums...",
                     (unsigned)reason, (unsigned)(backoff_us / 1000ULL));
            (void)esp_timer_stop(s_reconn_timer);
            (void)esp_timer_start_once(s_reconn_timer, backoff_us);
        }
    } else if (base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        char ip_buf[16] = {0};
        snprintf(ip_buf, sizeof(ip_buf), IPSTR, IP2STR(&event->ip_info.ip));
        portENTER_CRITICAL(&s_wifi_lock);
        snprintf(s_sta_ip_str, sizeof(s_sta_ip_str), "%s", ip_buf);
        portEXIT_CRITICAL(&s_wifi_lock);

        /* Re-assert zero power-save on every STA IP acquisition / reconnect / AP-stop */
        (void)esp_wifi_set_ps(WIFI_PS_NONE);
        ESP_LOGI(TAG, "Got IP: %s (WIFI_PS_NONE active, 45s gratuitous ARP keepalive)", ip_buf);
        xEventGroupClearBits(s_wifi_event_group, WIFI_TEST_FAIL_BIT);
        xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        (void)tcpip_callback_with_block(arp_keepalive_tcpip_cb, NULL, 0);
        if (s_arp_timer) {
            (void)esp_timer_stop(s_arp_timer);
            (void)esp_timer_start_periodic(s_arp_timer, ARP_KEEPALIVE_US);
        }
    }
}

static esp_err_t apply_sta_ip_config(esp_netif_t *netif,
                                     const char *static_ip,
                                     const char *gateway,
                                     const char *netmask)
{
    if (!static_ip || static_ip[0] == '\0') {
        esp_err_t derr = esp_netif_dhcpc_start(netif);
        if (derr != ESP_OK && derr != ESP_ERR_ESP_NETIF_DHCP_ALREADY_STARTED) {
            ESP_LOGW(TAG, "DHCP client start note: %s", esp_err_to_name(derr));
        }
        return ESP_OK;
    }

    if (!gateway || gateway[0] == '\0' || !netmask || netmask[0] == '\0') {
        ESP_LOGW(TAG, "Static WiFi IP requested but gateway/netmask missing; using DHCP");
        (void)esp_netif_dhcpc_start(netif);
        return ESP_OK;
    }

    esp_netif_ip_info_t ip_info = {0};
    if (esp_netif_str_to_ip4(static_ip, &ip_info.ip) != ESP_OK ||
        esp_netif_str_to_ip4(gateway, &ip_info.gw) != ESP_OK ||
        esp_netif_str_to_ip4(netmask, &ip_info.netmask) != ESP_OK) {
        ESP_LOGW(TAG, "Invalid static WiFi IP settings; using DHCP");
        (void)esp_netif_dhcpc_start(netif);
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
        }
    }

    ESP_LOGI(TAG, "Using static WiFi IP %s gateway %s netmask %s",
             static_ip, gateway, netmask);
    return ESP_OK;
}

/* ── Auto-Fallback Setup AP Monitor (Core 0) ─────────────────────────── */

static void wifi_fallback_task(void *arg)
{
    (void)arg;
    /* Give configured STA 12 s to join home Wi-Fi cleanly before opening Setup AP.
     * During a fresh PENDING_VERIFY OTA boot, keep pure STA mode for the full 30 s
     * rollback gate so APSTA channel-hopping + 15 s AP backoff never starves STA join. */
    uint32_t wait_ms = ota_is_pending_verify() ? 32000U : WIFI_FALLBACK_MS;
    EventBits_t bits = xEventGroupWaitBits(
        s_wifi_event_group, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, pdMS_TO_TICKS(wait_ms)
    );
    if (bits & WIFI_CONNECTED_BIT) {
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGW(TAG, "WiFi STA not connected after %ds — opening local Setup AP automatically",
             WIFI_FALLBACK_MS / 1000);
    (void)wifi_portal_start_ap();

    /* Stay alert until STA acquires an IP (either auto-healed or via Setup Portal),
     * then close Setup AP cleanly after a short grace window for UI confirmation. */
    while (wifi_portal_is_ap_active()) {
        bits = xEventGroupWaitBits(
            s_wifi_event_group, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, pdMS_TO_TICKS(2000)
        );
        if (bits & WIFI_CONNECTED_BIT) {
            wifi_portal_schedule_ap_stop(4500);
            break;
        }
    }
    vTaskDelete(NULL);
}

/* ── Zero-Copy lwIP Raw UDP Receive Callback (runs in Core 0 tiT IRAM) ─ */

static struct udp_pcb *s_udp_pcb = NULL;

static void udp_raw_recv_cb(void *arg, struct udp_pcb *pcb, struct pbuf *p,
                            const ip_addr_t *addr, u16_t port)
{
    (void)arg;
    (void)pcb;
    (void)addr;
    (void)port;
    if (!p) return;

    if (p->tot_len == PROTO_PACKET_SIZE) {
        uint8_t buf[PROTO_PACKET_SIZE];
        if (pbuf_copy_partial(p, buf, PROTO_PACKET_SIZE, 0) == PROTO_PACKET_SIZE) {
            tracking_packet_v2_t pkt;
            if (packet_parse(buf, PROTO_PACKET_SIZE, &pkt)) {
                publish_command(&pkt, CHANNEL_WIFI);
            } else {
                s_udp_rx_bad++;
            }
        } else {
            s_udp_rx_bad++;
        }
    } else {
        s_udp_rx_bad++;
    }
    pbuf_free(p);
}

static void udp_raw_init_cb(void *arg)
{
    esp_err_t *res = (esp_err_t *)arg;
    struct udp_pcb *pcb = udp_new_ip_type(IPADDR_TYPE_ANY);
    if (!pcb) {
        *res = ESP_ERR_NO_MEM;
        return;
    }
    err_t lerr = udp_bind(pcb, IP_ANY_TYPE, UDP_PORT);
    if (lerr != ERR_OK) {
        udp_remove(pcb);
        *res = ESP_FAIL;
        return;
    }
    udp_recv(pcb, udp_raw_recv_cb, NULL);
    s_udp_pcb = pcb;
    *res = ESP_OK;
}

esp_err_t comm_wifi_start(void)
{
    s_wifi_event_group = xEventGroupCreate();
    if (!s_wifi_event_group) return ESP_ERR_NO_MEM;

    esp_err_t err;
    err = esp_netif_init();
    if (err != ESP_OK) return err;
    err = esp_event_loop_create_default();
    if (err != ESP_OK) return err;

    s_sta_netif = esp_netif_create_default_wifi_sta();
    s_ap_netif  = esp_netif_create_default_wifi_ap();
    if (s_sta_netif == NULL || s_ap_netif == NULL) return ESP_FAIL;

    const esp_timer_create_args_t rt_args = {
        .callback = reconn_timer_cb,
        .name = "wifi_reconn",
    };
    err = esp_timer_create(&rt_args, &s_reconn_timer);
    if (err != ESP_OK) return err;

    const esp_timer_create_args_t arp_args = {
        .callback = arp_keepalive_timer_cb,
        .name = "arp_keepalive",
    };
    err = esp_timer_create(&arp_args, &s_arp_timer);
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

    wifi_creds_t creds;
    bool has_creds = wifi_portal_load_creds(&creds);

    if (has_creds) {
        portENTER_CRITICAL(&s_wifi_lock);
        snprintf(s_active_ssid, sizeof(s_active_ssid), "%s", creds.ssid);
        portEXIT_CRITICAL(&s_wifi_lock);

        (void)apply_sta_ip_config(s_sta_netif, creds.static_ip, creds.gateway, creds.netmask);

        wifi_config_t sta_cfg = { 0 };
        size_t slen = strlen(creds.ssid);
        if (slen > sizeof(sta_cfg.sta.ssid)) slen = sizeof(sta_cfg.sta.ssid);
        memcpy(sta_cfg.sta.ssid, creds.ssid, slen);
        size_t plen = strlen(creds.password);
        if (plen > sizeof(sta_cfg.sta.password)) plen = sizeof(sta_cfg.sta.password);
        memcpy(sta_cfg.sta.password, creds.password, plen);
        memset(&creds.password, 0, sizeof(creds.password));

        err = esp_wifi_set_mode(WIFI_MODE_STA);
        if (err != ESP_OK) return err;
        err = esp_wifi_set_config(WIFI_IF_STA, &sta_cfg);
        if (err != ESP_OK) return err;
        /* Drop legacy 1 Mbps 802.11b fallback & lock clean HT20 for minimal air jitter */
        (void)esp_wifi_set_protocol(WIFI_IF_STA, WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N);
        (void)esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);
        err = esp_wifi_start();
        if (err != ESP_OK) return err;
        esp_wifi_set_ps(WIFI_PS_NONE);
        (void)esp_wifi_connect();
        ESP_LOGI(TAG, "WiFi STA connecting to '%s' (11g/n HT20, PS=NONE, auto-AP fallback=%ds)...",
                 s_active_ssid, WIFI_FALLBACK_MS / 1000);

        (void)xTaskCreatePinnedToCore(wifi_fallback_task, "wifi_fb", 3072, NULL, 2, NULL, 0);
    } else {
        ESP_LOGW(TAG, "No WiFi credentials in NVS or firmware — opening Setup AP immediately");
        err = wifi_portal_start_ap();
        if (err != ESP_OK) return err;
    }

    esp_err_t udp_res = ESP_FAIL;
    if (tcpip_callback_with_block(udp_raw_init_cb, &udp_res, 1) != ERR_OK || udp_res != ESP_OK) {
        ESP_LOGE(TAG, "Zero-copy lwIP raw UDP bind on port %d failed", UDP_PORT);
        return ESP_FAIL;
    }
    ESP_LOGI(TAG, "Zero-copy lwIP raw UDP listening on port %d (Core 0 IRAM, STA + AP)", UDP_PORT);
    return ESP_OK;
}

bool comm_wifi_wait_connected(uint32_t timeout_ms)
{
    if (!s_wifi_event_group) {
        return false;
    }
    EventBits_t bits = xEventGroupWaitBits(
        s_wifi_event_group,
        WIFI_CONNECTED_BIT,
        pdFALSE,
        pdTRUE,
        pdMS_TO_TICKS(timeout_ms)
    );
    return (bits & WIFI_CONNECTED_BIT) != 0;
}

bool comm_wifi_is_connected(void)
{
    if (!s_wifi_event_group) return false;
    return (xEventGroupGetBits(s_wifi_event_group) & WIFI_CONNECTED_BIT) != 0;
}

void comm_wifi_pause_reconnect(bool paused)
{
    s_reconnect_paused = paused;
    if (paused && s_reconn_timer) {
        (void)esp_timer_stop(s_reconn_timer);
    }
}

void comm_wifi_get_info(bool *connected, char *ssid, size_t ssid_len, char *ip, size_t ip_len)
{
    if (connected) *connected = comm_wifi_is_connected();
    portENTER_CRITICAL(&s_wifi_lock);
    if (ssid && ssid_len > 0) snprintf(ssid, ssid_len, "%s", s_active_ssid);
    if (ip && ip_len > 0) snprintf(ip, ip_len, "%s", s_sta_ip_str);
    portEXIT_CRITICAL(&s_wifi_lock);
}

bool comm_wifi_test_and_connect(const wifi_creds_t *creds,
                                uint32_t timeout_ms,
                                char *ip_out, size_t ip_len,
                                char *err_out, size_t err_len)
{
    if (!creds || creds->ssid[0] == '\0' || !s_sta_netif || !s_wifi_event_group) {
        if (err_out && err_len) snprintf(err_out, err_len, "Wi-Fi subsystem not ready");
        return false;
    }

    s_reconnect_paused = true;
    s_testing_creds    = true;
    s_last_disc_reason = 0;
    if (s_reconn_timer) (void)esp_timer_stop(s_reconn_timer);

    xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT | WIFI_TEST_FAIL_BIT);
    (void)esp_wifi_disconnect();
    vTaskDelay(pdMS_TO_TICKS(120));

    (void)apply_sta_ip_config(s_sta_netif, creds->static_ip, creds->gateway, creds->netmask);

    wifi_config_t sta_cfg = { 0 };
    size_t slen = strlen(creds->ssid);
    if (slen > sizeof(sta_cfg.sta.ssid)) slen = sizeof(sta_cfg.sta.ssid);
    memcpy(sta_cfg.sta.ssid, creds->ssid, slen);
    size_t plen = strlen(creds->password);
    if (plen > sizeof(sta_cfg.sta.password)) plen = sizeof(sta_cfg.sta.password);
    memcpy(sta_cfg.sta.password, creds->password, plen);

    esp_err_t err = esp_wifi_set_config(WIFI_IF_STA, &sta_cfg);
    if (err != ESP_OK) {
        s_testing_creds = false;
        s_reconnect_paused = false;
        if (err_out && err_len) snprintf(err_out, err_len, "Wi-Fi config rejected (%s)", esp_err_to_name(err));
        return false;
    }

    err = esp_wifi_connect();
    if (err != ESP_OK) {
        s_testing_creds = false;
        s_reconnect_paused = false;
        if (err_out && err_len) snprintf(err_out, err_len, "Wi-Fi connect start failed");
        return false;
    }

    EventBits_t bits = xEventGroupWaitBits(
        s_wifi_event_group,
        WIFI_CONNECTED_BIT | WIFI_TEST_FAIL_BIT,
        pdFALSE,
        pdFALSE,
        pdMS_TO_TICKS(timeout_ms)
    );

    s_testing_creds = false;
    if (bits & WIFI_CONNECTED_BIT) {
        portENTER_CRITICAL(&s_wifi_lock);
        snprintf(s_active_ssid, sizeof(s_active_ssid), "%s", creds->ssid);
        if (ip_out && ip_len) snprintf(ip_out, ip_len, "%s", s_sta_ip_str);
        portEXIT_CRITICAL(&s_wifi_lock);

        (void)wifi_portal_save_creds(creds);
        s_reconnect_paused = false;
        return true;
    }

    /* Failed: keep Setup AP open and report exact failure reason */
    (void)esp_wifi_disconnect();
    s_reconnect_paused = false;
    if (err_out && err_len) {
        if (s_last_disc_reason == WIFI_REASON_NO_AP_FOUND) {
            snprintf(err_out, err_len, "Network '%s' not found (ESP32-S3 requires 2.4 GHz)", creds->ssid);
        } else if (is_auth_failure_reason(s_last_disc_reason)) {
            snprintf(err_out, err_len, "Authentication failed — check your Wi-Fi password");
        } else {
            snprintf(err_out, err_len, "Timed out waiting for router IP (check password / 2.4 GHz)");
        }
    }
    return false;
}
