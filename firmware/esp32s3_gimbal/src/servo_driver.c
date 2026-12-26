#include "servo_driver.h"
#include "config.h"

#include <math.h>
#include "driver/mcpwm_prelude.h"
#include "esp_log.h"

static const char *TAG = "servo_mcpwm";

static const int s_gpio_map[2]     = { PIN_SERVO_PAN, PIN_SERVO_TILT };
static const uint32_t s_min_us[2]  = { SERVO_PAN_MIN_US, SERVO_TILT_MIN_US };
static const uint32_t s_max_us[2]  = { SERVO_PAN_MAX_US, SERVO_TILT_MAX_US };

static mcpwm_timer_handle_t s_timer       = NULL;
static mcpwm_oper_handle_t  s_oper[2]     = { NULL, NULL };
static mcpwm_cmpr_handle_t  s_cmpr[2]     = { NULL, NULL };
static mcpwm_gen_handle_t   s_gen[2]      = { NULL, NULL };
static uint32_t             s_pulse_us[2] = { SERVO_NEUTRAL_US, SERVO_NEUTRAL_US };
static bool                 s_attached[2] = { false, false };

float servo_deg_to_us(float degrees)
{
    if (degrees < 0.0f) degrees = 0.0f;
    if (degrees > SERVO_RANGE_DEG) degrees = SERVO_RANGE_DEG;
    return (float)SERVO_MIN_US + degrees * SERVO_US_PER_DEG;
}

float servo_us_to_deg(float pulse_us)
{
    if (pulse_us < (float)SERVO_MIN_US) pulse_us = (float)SERVO_MIN_US;
    if (pulse_us > (float)SERVO_MAX_US) pulse_us = (float)SERVO_MAX_US;
    return (pulse_us - (float)SERVO_MIN_US) / SERVO_US_PER_DEG;
}

float servo_clamp_us(int channel, float pulse_us)
{
    if (channel < 0 || channel > 1) return (float)SERVO_NEUTRAL_US;
    float lo = (float)s_min_us[channel];
    float hi = (float)s_max_us[channel];
    if (pulse_us < lo) return lo;
    if (pulse_us > hi) return hi;
    return pulse_us;
}

static inline uint32_t clamp_u32_us(int channel, uint32_t pulse_us)
{
    if (pulse_us < s_min_us[channel]) return s_min_us[channel];
    if (pulse_us > s_max_us[channel]) return s_max_us[channel];
    return pulse_us;
}

esp_err_t servo_init(void)
{
    /* 1. Single shared 1 MHz MCPWM timer (exact 1.000 us/tick, 20,000 us = 50.000 Hz) */
    mcpwm_timer_config_t timer_cfg = {
        .group_id      = 0,
        .clk_src       = MCPWM_TIMER_CLK_SRC_DEFAULT,
        .resolution_hz = MCPWM_TIMEBASE_RES_HZ,
        .count_mode    = MCPWM_TIMER_COUNT_MODE_UP,
        .period_ticks  = SERVO_PERIOD_US,
    };
    esp_err_t err = mcpwm_new_timer(&timer_cfg, &s_timer);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "MCPWM timer create failed: %s", esp_err_to_name(err));
        return err;
    }

    /* 2. Create independent operator, TEZ-buffered comparator, and generator per axis.
     *    Hold generators LOW while pre-loading safe neutral pulse width (1500 us) so
     *    no truncated or garbage pulse can ever appear on GPIO 5/6 during boot. */
    for (int ch = 0; ch < 2; ch++) {
        mcpwm_operator_config_t oper_cfg = {
            .group_id = 0,
            .flags = {
                .update_gen_action_on_tez = 1,
            },
        };
        err = mcpwm_new_operator(&oper_cfg, &s_oper[ch]);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "MCPWM operator %d failed: %s", ch, esp_err_to_name(err));
            return err;
        }
        err = mcpwm_operator_connect_timer(s_oper[ch], s_timer);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "MCPWM connect timer %d failed: %s", ch, esp_err_to_name(err));
            return err;
        }

        mcpwm_comparator_config_t cmpr_cfg = {
            .flags = {
                .update_cmp_on_tez = 1, /* Shadow-latch on timer zero: zero pulse glitches */
            },
        };
        err = mcpwm_new_comparator(s_oper[ch], &cmpr_cfg, &s_cmpr[ch]);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "MCPWM comparator %d failed: %s", ch, esp_err_to_name(err));
            return err;
        }

        uint32_t boot_us = clamp_u32_us(ch, SERVO_NEUTRAL_US);
        s_pulse_us[ch] = boot_us;
        err = mcpwm_comparator_set_compare_value(s_cmpr[ch], boot_us);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "MCPWM preload compare %d failed: %s", ch, esp_err_to_name(err));
            return err;
        }

        mcpwm_generator_config_t gen_cfg = {
            .gen_gpio_num = s_gpio_map[ch],
            .flags = {
                .pull_down = 1, /* Reinforces external 10k hardware pull-down */
            },
        };
        err = mcpwm_new_generator(s_oper[ch], &gen_cfg, &s_gen[ch]);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "MCPWM generator %d (GPIO%d) failed: %s",
                     ch, s_gpio_map[ch], esp_err_to_name(err));
            return err;
        }

        /* Keep output cleanly LOW while wiring timer/compare actions */
        ESP_ERROR_CHECK(mcpwm_generator_set_force_level(s_gen[ch], 0, true));

        err = mcpwm_generator_set_action_on_timer_event(
            s_gen[ch],
            MCPWM_GEN_TIMER_EVENT_ACTION(MCPWM_TIMER_DIRECTION_UP,
                                         MCPWM_TIMER_EVENT_EMPTY,
                                         MCPWM_GEN_ACTION_HIGH));
        if (err != ESP_OK) return err;

        err = mcpwm_generator_set_action_on_compare_event(
            s_gen[ch],
            MCPWM_GEN_COMPARE_EVENT_ACTION(MCPWM_TIMER_DIRECTION_UP,
                                           s_cmpr[ch],
                                           MCPWM_GEN_ACTION_LOW));
        if (err != ESP_OK) return err;
    }

    /* 3. Release force-LOW and start timer: very first pulse is an exact 1500 us frame */
    for (int ch = 0; ch < 2; ch++) {
        ESP_ERROR_CHECK(mcpwm_generator_set_force_level(s_gen[ch], -1, true));
        s_attached[ch] = true;
    }

    err = mcpwm_timer_enable(s_timer);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "MCPWM timer enable failed: %s", esp_err_to_name(err));
        return err;
    }
    err = mcpwm_timer_start_stop(s_timer, MCPWM_TIMER_START_NO_STOP);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "MCPWM timer start failed: %s", esp_err_to_name(err));
        return err;
    }

    ESP_LOGI(TAG,
             "MCPWM ready @ %luHz (1us res) — Pan=GPIO%d (%luus [%lu..%lu]), Tilt=GPIO%d (%luus [%lu..%lu])",
             (unsigned long)SERVO_FREQ_HZ,
             PIN_SERVO_PAN,  (unsigned long)s_pulse_us[0], (unsigned long)s_min_us[0], (unsigned long)s_max_us[0],
             PIN_SERVO_TILT, (unsigned long)s_pulse_us[1], (unsigned long)s_min_us[1], (unsigned long)s_max_us[1]);
    return ESP_OK;
}

uint32_t servo_set_pulse_us(int channel, uint32_t pulse_us)
{
    if (channel < 0 || channel > 1 || s_cmpr[channel] == NULL || s_gen[channel] == NULL) {
        return SERVO_NEUTRAL_US;
    }
    uint32_t clamped = clamp_u32_us(channel, pulse_us);

    if (!s_attached[channel]) {
        s_pulse_us[channel] = clamped;
        (void)mcpwm_comparator_set_compare_value(s_cmpr[channel], clamped);
        /* Release held LOW; output stays LOW until next TEZ starts a clean full pulse */
        (void)mcpwm_generator_set_force_level(s_gen[channel], -1, true);
        s_attached[channel] = true;
        return clamped;
    }

    if (clamped != s_pulse_us[channel]) {
        s_pulse_us[channel] = clamped;
        (void)mcpwm_comparator_set_compare_value(s_cmpr[channel], clamped);
    }
    return clamped;
}

uint32_t servo_set_angle(int channel, float degrees)
{
    uint32_t us = (uint32_t)lroundf(servo_deg_to_us(degrees));
    return servo_set_pulse_us(channel, us);
}

void servo_detach(int channel)
{
    if (channel < 0 || channel > 1 || s_gen[channel] == NULL) return;
    if (s_attached[channel]) {
        /* Force PWM pin cleanly LOW (0 us pulse) — stops MG996R buzz & saves battery */
        (void)mcpwm_generator_set_force_level(s_gen[channel], 0, true);
        s_attached[channel] = false;
    }
}

bool servo_is_attached(int channel)
{
    if (channel < 0 || channel > 1) return false;
    return s_attached[channel];
}

uint32_t servo_get_pulse_us(int channel)
{
    if (channel < 0 || channel > 1) return SERVO_NEUTRAL_US;
    return s_pulse_us[channel];
}
