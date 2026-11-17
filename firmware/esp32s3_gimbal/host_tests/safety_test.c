#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "comm_task.h"
#include "control_task.h"
#include "driver/gpio.h"
#include "esp_timer.h"

static int64_t mock_now = 10000000;
static tracking_command_t mock_command;
static bool mock_valid;
static int levels[64];
static float angles[2] = {SERVO_CENTER_DEG, SERVO_CENTER_DEG};
static unsigned servo_writes;
static void (*timer_callback)(void *);
static bool unsafe_boot_latch;

int64_t esp_timer_get_time(void) { return mock_now; }
esp_err_t gpio_config(const gpio_config_t *cfg)
{
    if ((cfg->pin_bit_mask & (1ULL << PIN_LASER)) && levels[PIN_LASER] != 0)
        unsafe_boot_latch = true;
    if ((cfg->pin_bit_mask & (1ULL << PIN_RELAY)) && levels[PIN_RELAY] != 1)
        unsafe_boot_latch = true;
    return ESP_OK;
}
esp_err_t gpio_set_level(int pin, int level) { levels[pin] = level; return ESP_OK; }
esp_err_t servo_init(void) { return ESP_OK; }
void servo_set_angle(int axis, float angle) { angles[axis] = angle; ++servo_writes; }
esp_err_t comm_nvs_init(void) { return ESP_OK; }
esp_err_t comm_usb_start(void) { return ESP_OK; }
esp_err_t comm_wifi_start(void) { return ESP_OK; }
bool comm_get_latest_command(tracking_command_t *out)
{
    *out = mock_command;
    return mock_valid;
}
void comm_get_offsets(float *pan, float *tilt) { *pan = 0; *tilt = 0; }
void comm_get_control_params(float *dz, float *dzp, float *vel, float *acc)
{
    *dz = DEAD_ZONE_DEG; *dzp = DEAD_ZONE_PRED_DEG;
    *vel = MAX_VEL_DPS; *acc = MAX_ACCEL_DPSS;
}
esp_err_t esp_timer_create(const esp_timer_create_args_t *args, esp_timer_handle_t *timer)
{
    timer_callback = args->callback; *timer = (void *)1; return ESP_OK;
}
esp_err_t esp_timer_start_periodic(esp_timer_handle_t timer, uint64_t period)
{
    (void)timer; return period == 5000 ? ESP_OK : 1;
}
esp_err_t esp_timer_stop(esp_timer_handle_t timer) { (void)timer; return ESP_OK; }
esp_err_t esp_timer_delete(esp_timer_handle_t timer) { (void)timer; return ESP_OK; }
void app_main(void);

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

static void fresh(uint8_t flags)
{
    mock_valid = true;
    mock_command.state = STATE_MEASUREMENT | flags;
    mock_command.received_at_us = mock_now;
    ++mock_command.sequence;
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    memset(levels, -1, sizeof(levels));
    app_main();
    CHECK(timer_callback != NULL);
    if (!strcmp(argv[1], "boot")) {
        CHECK(!unsafe_boot_latch);
        CHECK(levels[PIN_LASER] == 0);
        CHECK(levels[PIN_RELAY] == 1);
        CHECK(levels[PIN_LAMP] == 1);
    } else if (!strcmp(argv[1], "no_command")) {
        timer_callback(NULL);
        CHECK(levels[PIN_LASER] == 0 && levels[PIN_RELAY] == 1);
        CHECK(servo_writes == 0);
    } else if (!strcmp(argv[1], "fresh_and_99ms")) {
        fresh(FLAG_LASER_ON | FLAG_RELAY_ON | FLAG_TARGET_ACQUIRED);
        timer_callback(NULL);
        CHECK(levels[PIN_LASER] == 1 && levels[PIN_RELAY] == 0);
        CHECK(levels[PIN_LAMP] == 0);
        mock_now += 99000;
        timer_callback(NULL);
        CHECK(levels[PIN_LASER] == 1 && levels[PIN_RELAY] == 0);
        mock_now += 1000;
        timer_callback(NULL);
        CHECK(levels[PIN_LASER] == 1 && levels[PIN_RELAY] == 0);
        ++mock_now;
        timer_callback(NULL);
        CHECK(levels[PIN_LASER] == 0 && levels[PIN_RELAY] == 1);
    } else if (!strcmp(argv[1], "stale_101ms")) {
        fresh(FLAG_LASER_ON | FLAG_RELAY_ON);
        timer_callback(NULL);
        mock_now += 101000;
        timer_callback(NULL);
        CHECK(levels[PIN_LASER] == 0 && levels[PIN_RELAY] == 1);
    } else if (!strcmp(argv[1], "watchdog_stages")) {
        fresh(FLAG_LASER_ON | FLAG_RELAY_ON);
        mock_command.pan_deg = 40;
        timer_callback(NULL);
        mock_now += 499000;
        unsigned before = servo_writes;
        timer_callback(NULL);
        CHECK(servo_writes == before + 2);
        CHECK(levels[PIN_LASER] == 0 && levels[PIN_RELAY] == 1);
        mock_now += 2000;
        before = servo_writes;
        timer_callback(NULL);
        CHECK(servo_writes == before);
        mock_now = mock_command.received_at_us + 2000001;
        float before_angle = angles[0];
        timer_callback(NULL);
        CHECK(servo_writes == before + 2);
        CHECK(fabsf(angles[0] - SERVO_CENTER_DEG) < fabsf(before_angle - SERVO_CENTER_DEG));
    } else if (!strcmp(argv[1], "stale_target_timer")) {
        fresh(FLAG_TARGET_ACQUIRED);
        timer_callback(NULL);
        for (int i = 0; i < 31; ++i) {
            mock_now += 100000;
            timer_callback(NULL);
        }
        CHECK(levels[PIN_LAMP] == 1);
    } else if (!strcmp(argv[1], "relay_max_pulse")) {
        for (int i = 0; i <= 10; ++i) {
            fresh(FLAG_RELAY_ON);
            timer_callback(NULL);
            mock_now += 50000;
        }
        CHECK(levels[PIN_RELAY] == 1);
        fresh(FLAG_RELAY_ON);
        timer_callback(NULL);
        CHECK(levels[PIN_RELAY] == 1);
        fresh(0);
        timer_callback(NULL);
        fresh(FLAG_RELAY_ON);
        timer_callback(NULL);
        CHECK(levels[PIN_RELAY] == 0);
    } else if (!strcmp(argv[1], "stale_off_cannot_rearm")) {
        fresh(FLAG_RELAY_ON);
        timer_callback(NULL);
        mock_now += 101000;
        timer_callback(NULL);
        CHECK(levels[PIN_RELAY] == 1);
        /* An expired command may not rearm the pulse latch. */
        mock_command.state = 0;
        timer_callback(NULL);
        fresh(FLAG_RELAY_ON);
        timer_callback(NULL);
        CHECK(levels[PIN_RELAY] == 1);
        fresh(0);
        timer_callback(NULL);
        fresh(FLAG_RELAY_ON);
        timer_callback(NULL);
        CHECK(levels[PIN_RELAY] == 0);
    } else if (!strcmp(argv[1], "quality_manual_bit")) {
        fresh(0);
        mock_command.pan_deg = 0.1f;
        mock_command.quality = 127;  /* maximum automatic quality */
        timer_callback(NULL);
        CHECK(angles[0] == SERVO_CENTER_DEG);
        fresh(0);
        mock_command.quality = QUALITY_FLAG_MANUAL;
        timer_callback(NULL);
        CHECK(angles[0] > SERVO_CENTER_DEG);
    } else if (!strcmp(argv[1], "future_clock")) {
        fresh(FLAG_LASER_ON | FLAG_RELAY_ON);
        mock_command.received_at_us = mock_now + 1;
        timer_callback(NULL);
        CHECK(levels[PIN_LASER] == 0 && levels[PIN_RELAY] == 1);
        CHECK(servo_writes == 0);
    } else {
        CHECK(!"unknown scenario");
    }
    puts("PASS");
    return 0;
}
