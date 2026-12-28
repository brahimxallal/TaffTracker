#include "wifi_portal.h"
#include "wifi_portal_html.h"
#include "comm_task.h"
#include "config.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

#include "esp_log.h"
#include "esp_mac.h"
#include "esp_ota_ops.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "nvs.h"

static const char *TAG = "wifi_portal";

#define NVS_WIFI_NS         "tafff_wifi"
#define PORTAL_AP_IP_0      192
#define PORTAL_AP_IP_1      168
#define PORTAL_AP_IP_2      4
#define PORTAL_AP_IP_3      1
#define PORTAL_MAX_SCAN_AP  20

static httpd_handle_t s_portal_httpd = NULL;
static TaskHandle_t   s_dns_task     = NULL;
static volatile bool  s_dns_running  = false;
static volatile bool  s_ap_active    = false;
static volatile bool  s_ap_stop_pend = false;

/* ── NVS Wi-Fi Credential Persistence ────────────────────────────────── */

static void nvs_read_str_opt(nvs_handle_t h, const char *key, char *dst, size_t cap)
{
    size_t len = cap;
    if (nvs_get_str(h, key, dst, &len) != ESP_OK) {
        dst[0] = '\0';
    } else if (cap > 0) {
        dst[cap - 1] = '\0';
    }
}

bool wifi_portal_load_creds(wifi_creds_t *out)
{
    memset(out, 0, sizeof(*out));

    nvs_handle_t h;
    if (nvs_open(NVS_WIFI_NS, NVS_READONLY, &h) == ESP_OK) {
        nvs_read_str_opt(h, "ssid", out->ssid, sizeof(out->ssid));
        if (out->ssid[0] != '\0') {
            nvs_read_str_opt(h, "pass", out->password, sizeof(out->password));
            nvs_read_str_opt(h, "ip",   out->static_ip, sizeof(out->static_ip));
            nvs_read_str_opt(h, "gw",   out->gateway,   sizeof(out->gateway));
            nvs_read_str_opt(h, "nm",   out->netmask,   sizeof(out->netmask));
            nvs_close(h);
            return true;
        }
        nvs_close(h);
    }

    if (WIFI_SSID[0] != '\0') {
        snprintf(out->ssid, sizeof(out->ssid), "%s", WIFI_SSID);
        snprintf(out->password, sizeof(out->password), "%s", WIFI_PASS);
        snprintf(out->static_ip, sizeof(out->static_ip), "%s", WIFI_STATIC_IP);
        snprintf(out->gateway, sizeof(out->gateway), "%s", WIFI_GATEWAY);
        snprintf(out->netmask, sizeof(out->netmask), "%s", WIFI_NETMASK);
        return true;
    }
    return false;
}

esp_err_t wifi_portal_save_creds(const wifi_creds_t *creds)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_WIFI_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) {
        return err;
    }
    err = nvs_set_str(h, "ssid", creds->ssid);
    if (err == ESP_OK) err = nvs_set_str(h, "pass", creds->password);
    if (err == ESP_OK) err = nvs_set_str(h, "ip",   creds->static_ip);
    if (err == ESP_OK) err = nvs_set_str(h, "gw",   creds->gateway);
    if (err == ESP_OK) err = nvs_set_str(h, "nm",   creds->netmask);
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    if (err == ESP_OK) {
        ESP_LOGI(TAG, "Saved Wi-Fi credentials to NVS for SSID '%s'", creds->ssid);
    }
    return err;
}

esp_err_t wifi_portal_clear_creds(void)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_WIFI_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) {
        return err;
    }
    err = nvs_erase_all(h);
    if (err == ESP_OK) {
        err = nvs_commit(h);
    }
    nvs_close(h);
    ESP_LOGI(TAG, "Cleared NVS Wi-Fi credentials");
    return err;
}

void wifi_portal_build_ap_ssid(char *out, size_t len)
{
    uint8_t mac[6] = {0};
    esp_read_mac(mac, ESP_MAC_WIFI_SOFTAP);
    snprintf(out, len, "TAFF-Setup-%02X%02X", mac[4], mac[5]);
}

bool wifi_portal_is_ap_active(void)
{
    return s_ap_active;
}

/* ── Minimal Zero-Alloc JSON Helpers ─────────────────────────────────── */

static size_t json_append(char *dst, size_t cap, size_t pos, const char *s)
{
    while (*s && pos + 1 < cap) {
        dst[pos++] = *s++;
    }
    if (pos < cap) dst[pos] = '\0';
    return pos;
}

static size_t json_append_escaped(char *dst, size_t cap, size_t pos, const char *s)
{
    for (; *s && pos + 2 < cap; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            dst[pos++] = '\\';
            dst[pos++] = (char)c;
        } else if (c >= 0x20 && c < 0x7f) {
            dst[pos++] = (char)c;
        } else if (c >= 0x80) {
            dst[pos++] = (char)c;
        }
    }
    if (pos < cap) dst[pos] = '\0';
    return pos;
}

/* Extract a JSON string value for key (e.g. "ssid") into out[]. Returns true if found. */
static bool json_extract_string(const char *json, const char *key, char *out, size_t cap)
{
    if (!json || !key || !out || cap == 0) return false;
    out[0] = '\0';

    char pat[48];
    int plen = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (plen <= 0 || (size_t)plen >= sizeof(pat)) return false;

    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += plen;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p != ':') continue;
        p++;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p != '"') return false;
        p++;

        size_t w = 0;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1] != '\0') {
                p++;
                char ch = *p;
                if (ch == 'n') ch = '\n';
                else if (ch == 'r') ch = '\r';
                else if (ch == 't') ch = '\t';
                if (w + 1 < cap) out[w++] = ch;
                p++;
            } else {
                if (w + 1 < cap) out[w++] = *p;
                p++;
            }
        }
        out[w] = '\0';
        return true;
    }
    return false;
}

static esp_err_t send_json_resp(httpd_req_t *req, const char *status, const char *json)
{
    httpd_resp_set_status(req, status);
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Connection", "close");
    return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

/* ── Captive Portal DNS Responder (Core 0, UDP :53 -> 192.168.4.1) ───── */

static void dns_captive_task(void *arg)
{
    (void)arg;
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock < 0) {
        ESP_LOGW(TAG, "Captive DNS socket create failed");
        s_dns_running = false;
        s_dns_task = NULL;
        vTaskDelete(NULL);
        return;
    }

    int opt = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct timeval tv = { .tv_sec = 0, .tv_usec = 150000 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    struct sockaddr_in bind_addr = {
        .sin_family = AF_INET,
        .sin_port = htons(53),
        .sin_addr.s_addr = htonl(INADDR_ANY),
    };
    if (bind(sock, (struct sockaddr *)&bind_addr, sizeof(bind_addr)) < 0) {
        ESP_LOGW(TAG, "Captive DNS bind :53 failed");
        close(sock);
        s_dns_running = false;
        s_dns_task = NULL;
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGI(TAG, "Captive DNS responder listening on UDP :53 -> %d.%d.%d.%d",
             PORTAL_AP_IP_0, PORTAL_AP_IP_1, PORTAL_AP_IP_2, PORTAL_AP_IP_3);

    uint8_t rx[256];
    uint8_t tx[288];

    while (s_dns_running) {
        struct sockaddr_in client;
        socklen_t clen = sizeof(client);
        int n = recvfrom(sock, rx, sizeof(rx), 0, (struct sockaddr *)&client, &clen);
        if (n < 12 || n > 240) {
            continue;
        }
        /* Ignore DNS responses (QR bit == 1) */
        if (rx[2] & 0x80) {
            continue;
        }
        /* Walk QNAME safely to find end of question section */
        int pos = 12;
        while (pos < n && rx[pos] != 0) {
            int label_len = rx[pos];
            if (label_len > 63 || pos + 1 + label_len >= n) {
                pos = -1;
                break;
            }
            pos += 1 + label_len;
        }
        if (pos < 0 || pos + 5 > n) {
            continue;
        }
        int q_end = pos + 5; /* null terminator + QTYPE(2) + QCLASS(2) */
        if ((size_t)q_end + 16 > sizeof(tx)) {
            continue;
        }

        memcpy(tx, rx, (size_t)q_end);
        tx[2] = 0x81; /* QR=1, Opcode=0, RD=1 */
        tx[3] = 0x80; /* RA=1, RCODE=0 (NoError) */
        tx[4] = 0x00; tx[5] = 0x01; /* QDCOUNT = 1 */
        tx[6] = 0x00; tx[7] = 0x01; /* ANCOUNT = 1 */
        tx[8] = 0x00; tx[9] = 0x00; /* NSCOUNT = 0 */
        tx[10] = 0x00; tx[11] = 0x00; /* ARCOUNT = 0 */

        static const uint8_t ans[16] = {
            0xC0, 0x0C,             /* Name pointer -> offset 12 */
            0x00, 0x01,             /* Type A */
            0x00, 0x01,             /* Class IN */
            0x00, 0x00, 0x00, 0x1E, /* TTL = 30s */
            0x00, 0x04,             /* RDLENGTH = 4 */
            PORTAL_AP_IP_0, PORTAL_AP_IP_1, PORTAL_AP_IP_2, PORTAL_AP_IP_3
        };
        memcpy(tx + q_end, ans, sizeof(ans));
        (void)sendto(sock, tx, (size_t)q_end + sizeof(ans), 0,
                     (struct sockaddr *)&client, clen);
    }

    close(sock);
    s_dns_task = NULL;
    ESP_LOGI(TAG, "Captive DNS responder stopped");
    vTaskDelete(NULL);
}

/* ── HTTP Portal Handlers (Mounted on :80 and :8080) ─────────────────── */

static esp_err_t portal_page_handler(httpd_req_t *req)
{
    httpd_resp_set_status(req, "200 OK");
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    httpd_resp_set_hdr(req, "Content-Encoding", "gzip");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Connection", "close");
    return httpd_resp_send(req, (const char *)WIFI_PORTAL_HTML_GZ, WIFI_PORTAL_HTML_GZ_LEN);
}

static esp_err_t portal_jsqr_handler(httpd_req_t *req)
{
    httpd_resp_set_status(req, "200 OK");
    httpd_resp_set_type(req, "application/javascript; charset=utf-8");
    httpd_resp_set_hdr(req, "Content-Encoding", "gzip");
    httpd_resp_set_hdr(req, "Cache-Control", "public, max-age=86400");
    httpd_resp_set_hdr(req, "Connection", "close");
    return httpd_resp_send(req, (const char *)WIFI_PORTAL_JSQR_GZ, WIFI_PORTAL_JSQR_GZ_LEN);
}

static esp_err_t captive_redirect_handler(httpd_req_t *req)
{
    httpd_resp_set_status(req, "302 Found");
    httpd_resp_set_hdr(req, "Location", "http://192.168.4.1/");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Connection", "close");
    return httpd_resp_send(req, "", 0);
}

static esp_err_t api_wifi_status_handler(httpd_req_t *req)
{
    bool sta_conn = false;
    char sta_ssid[33] = {0};
    char sta_ip[16] = {0};
    char ap_ssid[32] = {0};
    comm_wifi_get_info(&sta_conn, sta_ssid, sizeof(sta_ssid), sta_ip, sizeof(sta_ip));
    wifi_portal_build_ap_ssid(ap_ssid, sizeof(ap_ssid));

    const esp_partition_t *running = esp_ota_get_running_partition();
    const char *slot = running ? running->label : "none";

    char out[384];
    size_t pos = 0;
    pos = json_append(out, sizeof(out), pos, "{\"ok\":true,\"ap_active\":");
    pos = json_append(out, sizeof(out), pos, s_ap_active ? "true" : "false");
    pos = json_append(out, sizeof(out), pos, ",\"ap_ssid\":\"");
    pos = json_append_escaped(out, sizeof(out), pos, ap_ssid);
    pos = json_append(out, sizeof(out), pos, "\",\"sta_connected\":");
    pos = json_append(out, sizeof(out), pos, sta_conn ? "true" : "false");
    pos = json_append(out, sizeof(out), pos, ",\"sta_ssid\":\"");
    pos = json_append_escaped(out, sizeof(out), pos, sta_ssid);
    pos = json_append(out, sizeof(out), pos, "\",\"sta_ip\":\"");
    pos = json_append_escaped(out, sizeof(out), pos, sta_ip);
    pos = json_append(out, sizeof(out), pos, "\",\"slot\":\"");
    pos = json_append_escaped(out, sizeof(out), pos, slot);
    char tail[64];
    snprintf(tail, sizeof(tail), "\",\"uptime_ms\":%lld}", (long long)(esp_timer_get_time() / 1000LL));
    json_append(out, sizeof(out), pos, tail);
    return send_json_resp(req, "200 OK", out);
}

static esp_err_t api_scan_handler(httpd_req_t *req)
{
    /* Pause background STA reconnect retries during active scan so ESP-IDF
     * never returns ESP_ERR_WIFI_STATE while STA is mid-connect. */
    comm_wifi_pause_reconnect(true);
    if (!comm_wifi_is_connected()) {
        (void)esp_wifi_disconnect();
        vTaskDelay(pdMS_TO_TICKS(80));
    }

    wifi_scan_config_t sc = {
        .show_hidden = false,
        .scan_type = WIFI_SCAN_TYPE_ACTIVE,
    };
    esp_err_t err = esp_wifi_scan_start(&sc, true);
    if (err != ESP_OK) {
        comm_wifi_pause_reconnect(false);
        return send_json_resp(req, "200 OK", "{\"ok\":false,\"networks\":[]}");
    }

    uint16_t count = PORTAL_MAX_SCAN_AP;
    wifi_ap_record_t recs[PORTAL_MAX_SCAN_AP];
    if (esp_wifi_scan_get_ap_records(&count, recs) != ESP_OK) {
        count = 0;
    }
    comm_wifi_pause_reconnect(false);

    /* Deduplicate SSIDs (keeping strongest RSSI — ESP-IDF already returns sorted by RSSI) */
    char out[2048];
    size_t pos = 0;
    pos = json_append(out, sizeof(out), pos, "{\"ok\":true,\"networks\":[");
    bool first = true;
    for (uint16_t i = 0; i < count; i++) {
        const char *ssid = (const char *)recs[i].ssid;
        if (ssid[0] == '\0') continue;
        bool dup = false;
        for (uint16_t j = 0; j < i; j++) {
            if (strcmp((const char *)recs[j].ssid, ssid) == 0) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (pos + 128 >= sizeof(out)) break;

        if (!first) pos = json_append(out, sizeof(out), pos, ",");
        first = false;
        pos = json_append(out, sizeof(out), pos, "{\"ssid\":\"");
        pos = json_append_escaped(out, sizeof(out), pos, ssid);
        char meta[80];
        snprintf(meta, sizeof(meta), "\",\"rssi\":%d,\"ch\":%u,\"open\":%s}",
                 (int)recs[i].rssi,
                 (unsigned)recs[i].primary,
                 (recs[i].authmode == WIFI_AUTH_OPEN) ? "true" : "false");
        pos = json_append(out, sizeof(out), pos, meta);
    }
    json_append(out, sizeof(out), pos, "]}");
    return send_json_resp(req, "200 OK", out);
}

static esp_err_t api_wifi_save_handler(httpd_req_t *req)
{
    if (req->content_len <= 0 || req->content_len >= 512) {
        return send_json_resp(req, "400 Bad Request",
                              "{\"ok\":false,\"error\":\"Invalid payload size\"}");
    }
    char body[512];
    int received = 0;
    while (received < req->content_len) {
        int n = httpd_req_recv(req, body + received, (size_t)(req->content_len - received));
        if (n <= 0) {
            return send_json_resp(req, "400 Bad Request",
                                  "{\"ok\":false,\"error\":\"Incomplete request body\"}");
        }
        received += n;
    }
    body[received] = '\0';

    wifi_creds_t creds;
    memset(&creds, 0, sizeof(creds));
    if (!json_extract_string(body, "ssid", creds.ssid, sizeof(creds.ssid)) || creds.ssid[0] == '\0') {
        return send_json_resp(req, "400 Bad Request",
                              "{\"ok\":false,\"error\":\"SSID is required\"}");
    }
    (void)json_extract_string(body, "password", creds.password, sizeof(creds.password));
    (void)json_extract_string(body, "static_ip", creds.static_ip, sizeof(creds.static_ip));
    (void)json_extract_string(body, "gateway", creds.gateway, sizeof(creds.gateway));
    (void)json_extract_string(body, "netmask", creds.netmask, sizeof(creds.netmask));
    /* Scrub raw body buffer containing password immediately after parsing */
    memset(body, 0, sizeof(body));

    char ip_out[16] = {0};
    char err_out[96] = {0};
    bool ok = comm_wifi_test_and_connect(&creds, 12000, ip_out, sizeof(ip_out), err_out, sizeof(err_out));
    memset(&creds.password, 0, sizeof(creds.password));

    char resp[256];
    size_t pos = 0;
    if (ok) {
        pos = json_append(resp, sizeof(resp), pos, "{\"ok\":true,\"ip\":\"");
        pos = json_append_escaped(resp, sizeof(resp), pos, ip_out);
        pos = json_append(resp, sizeof(resp), pos, "\",\"ssid\":\"");
        pos = json_append_escaped(resp, sizeof(resp), pos, creds.ssid);
        json_append(resp, sizeof(resp), pos, "\",\"ap_closing_ms\":4500}");
        esp_err_t res = send_json_resp(req, "200 OK", resp);
        if (s_ap_active) {
            wifi_portal_schedule_ap_stop(4500);
        }
        return res;
    }

    pos = json_append(resp, sizeof(resp), pos, "{\"ok\":false,\"error\":\"");
    pos = json_append_escaped(resp, sizeof(resp), pos, err_out[0] ? err_out : "Connection failed");
    json_append(resp, sizeof(resp), pos, "\"}");
    return send_json_resp(req, "200 OK", resp);
}

static esp_err_t api_wifi_reset_handler(httpd_req_t *req)
{
    (void)wifi_portal_clear_creds();
    return send_json_resp(req, "200 OK", "{\"ok\":true}");
}

static esp_err_t api_portal_open_handler(httpd_req_t *req)
{
    esp_err_t err = wifi_portal_start_ap();
    if (err != ESP_OK) {
        return send_json_resp(req, "500 Internal Server Error", "{\"ok\":false}");
    }
    char ap_ssid[32] = {0};
    wifi_portal_build_ap_ssid(ap_ssid, sizeof(ap_ssid));
    char resp[128];
    snprintf(resp, sizeof(resp), "{\"ok\":true,\"ap_ssid\":\"%s\",\"ap_ip\":\"192.168.4.1\"}", ap_ssid);
    return send_json_resp(req, "200 OK", resp);
}

void wifi_portal_register_routes(httpd_handle_t server)
{
    if (!server) return;
    static const httpd_uri_t uris[] = {
        { .uri = "/setup",           .method = HTTP_GET,  .handler = portal_page_handler },
        { .uri = "/jsqr.js",         .method = HTTP_GET,  .handler = portal_jsqr_handler },
        { .uri = "/api/scan",        .method = HTTP_GET,  .handler = api_scan_handler },
        { .uri = "/api/wifi/status", .method = HTTP_GET,  .handler = api_wifi_status_handler },
        { .uri = "/api/wifi",        .method = HTTP_POST, .handler = api_wifi_save_handler },
        { .uri = "/api/wifi/reset",  .method = HTTP_POST, .handler = api_wifi_reset_handler },
        { .uri = "/api/portal/open", .method = HTTP_POST, .handler = api_portal_open_handler },
    };
    for (size_t i = 0; i < sizeof(uris) / sizeof(uris[0]); i++) {
        (void)httpd_register_uri_handler(server, &uris[i]);
    }
}

/* ── SoftAP + Captive Portal Lifecycle (Core 0 Only) ─────────────────── */

static void delayed_ap_stop_task(void *arg)
{
    uint32_t delay_ms = (uint32_t)(uintptr_t)arg;
    vTaskDelay(pdMS_TO_TICKS(delay_ms));
    s_ap_stop_pend = false;
    if (comm_wifi_is_connected()) {
        wifi_portal_stop_ap();
    }
    vTaskDelete(NULL);
}

void wifi_portal_schedule_ap_stop(uint32_t delay_ms)
{
    if (!s_ap_active || s_ap_stop_pend) return;
    s_ap_stop_pend = true;
    if (xTaskCreatePinnedToCore(delayed_ap_stop_task, "ap_stop", 2560,
                                (void *)(uintptr_t)delay_ms, 2, NULL, 0) != pdPASS) {
        s_ap_stop_pend = false;
    }
}

esp_err_t wifi_portal_start_ap(void)
{
    if (s_ap_active) {
        return ESP_OK;
    }

    char ap_ssid[32] = {0};
    wifi_portal_build_ap_ssid(ap_ssid, sizeof(ap_ssid));

    wifi_config_t ap_cfg = { 0 };
    size_t ap_len = strlen(ap_ssid);
    if (ap_len > sizeof(ap_cfg.ap.ssid)) ap_len = sizeof(ap_cfg.ap.ssid);
    memcpy(ap_cfg.ap.ssid, ap_ssid, ap_len);
    ap_cfg.ap.ssid_len       = (uint8_t)ap_len;
    ap_cfg.ap.channel        = 1;
    ap_cfg.ap.authmode       = WIFI_AUTH_OPEN;
    ap_cfg.ap.max_connection = 4;

    esp_err_t err = esp_wifi_set_mode(WIFI_MODE_APSTA);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_set_mode(APSTA) failed: %s", esp_err_to_name(err));
        return err;
    }
    err = esp_wifi_set_config(WIFI_IF_AP, &ap_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_set_config(AP) failed: %s", esp_err_to_name(err));
        return err;
    }
    /* Ensure Wi-Fi is started in case STA was never started (empty SSID boot) */
    (void)esp_wifi_start();

    /* Start Core-0 HTTP captive portal server on port 80 */
    if (!s_portal_httpd) {
        httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
        cfg.server_port       = 80;
        cfg.ctrl_port         = 32769; /* Distinct from port-8080 OTA httpd default 32768 */
        cfg.core_id           = 0;
        cfg.stack_size        = 6144;
        cfg.max_uri_handlers  = 12;
        cfg.max_open_sockets  = 5;
        cfg.recv_wait_timeout = 8;
        cfg.send_wait_timeout = 8;
        cfg.lru_purge_enable  = true;
        cfg.uri_match_fn      = httpd_uri_match_wildcard;

        err = httpd_start(&s_portal_httpd, &cfg);
        if (err == ESP_OK) {
            static const httpd_uri_t u_root = { .uri = "/", .method = HTTP_GET, .handler = portal_page_handler };
            static const httpd_uri_t u_wild = { .uri = "/*", .method = HTTP_GET, .handler = captive_redirect_handler };
            (void)httpd_register_uri_handler(s_portal_httpd, &u_root);
            wifi_portal_register_routes(s_portal_httpd);
            /* Register wildcard LAST so exact / and /api/... routes match first */
            (void)httpd_register_uri_handler(s_portal_httpd, &u_wild);
        } else {
            ESP_LOGW(TAG, "Portal HTTP :80 start failed: %s", esp_err_to_name(err));
        }
    }

    /* Start Core-0 captive DNS responder on UDP :53 */
    if (!s_dns_running) {
        s_dns_running = true;
        if (xTaskCreatePinnedToCore(dns_captive_task, "dns_cap", 3072, NULL, 2, &s_dns_task, 0) != pdPASS) {
            s_dns_running = false;
            ESP_LOGW(TAG, "Failed to start captive DNS task");
        }
    }

    s_ap_active = true;
    ESP_LOGI(TAG, "Setup Wi-Fi AP OPEN: SSID='%s' IP=192.168.4.1 (captive portal :80 + OTA :%d)",
             ap_ssid, TAFFF_OTA_PORT);
    return ESP_OK;
}

void wifi_portal_stop_ap(void)
{
    if (!s_ap_active) {
        return;
    }
    s_ap_active = false;
    s_dns_running = false;

    if (s_portal_httpd) {
        (void)httpd_stop(s_portal_httpd);
        s_portal_httpd = NULL;
    }

    /* Return to pure low-latency STA mode with Wi-Fi power-save OFF */
    (void)esp_wifi_set_mode(WIFI_MODE_STA);
    (void)esp_wifi_set_ps(WIFI_PS_NONE);
    ESP_LOGI(TAG, "Setup Wi-Fi AP closed — running pure low-latency STA mode");
}
