#include "servo_driver.h"
#include "config.h"

#include <math.h>
#include "driver/mcpwm_prelude.h"
#include "esp_log.h"
#include "esp_rom_sys.h"

static const char *TAG = "servo_mcpwm";

static const int s_gpio_map[2]     = { PIN_SERVO_PAN, PIN_SERVO_TILT };
static const uint32_t s_min_us[2]  = { SERVO_PAN_MIN_US, SERVO_TILT_MIN_US };
static const uint32_t s_max_us[2]  = { SERVO_PAN_MAX_US, SERVO_TILT_MAX_US };

static mcpwm_timer_handle_t s_timer[2]       = { NULL, NULL };
static mcpwm_sync_handle_t  s_sync_src       = NULL;
static mcpwm_oper_handle_t  s_oper[2]        = { NULL, NULL };
static mcpwm_cmpr_handle_t  s_cmpr[2]        = { NULL, NULL };
static mcpwm_gen_handle_t   s_gen[2]         = { NULL, NULL };
static uint32_t             s_pulse_ticks[2] = {
    SERVO_NEUTRAL_US * MCPWM_TICKS_PER_US,
    SERVO_NEUTRAL_US * MCPWM_TICKS_PER_US
};
static uint32_t             s_pulse_us[2]    = { SERVO_NEUTRAL_US, SERVO_NEUTRAL_US };
static bool                 s_attached[2]    = { false, false };
static bool                 s_interleaved    = false;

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
    /* 1. Two independent 3.0 MHz MCPWM timers in Group 0 (0.333 us / 0.030 deg res,
     *    50,000 ticks == 60.000 Hz exact). Timer 0 drives Pan (0 deg phase) and acts
     *    as hardware sync master; Timer 1 drives Tilt phase-shifted exactly 180 deg
     *    (25,000 ticks == 8.333 ms) so both MG996R 2.5 A motor H-bridges never draw
     *    simultaneous inrush spikes from the 6.00 V XL4015 rail. */
    for (int ch = 0; ch < 2; ch++) {
        mcpwm_timer_config_t timer_cfg = {
            .group_id      = 0,
            .clk_src       = MCPWM_TIMER_CLK_SRC_DEFAULT,
            .resolution_hz = MCPWM_TIMEBASE_RES_HZ,
            .count_mode    = MCPWM_TIMER_COUNT_MODE_UP,
            .period_ticks  = SERVO_PERIOD_TICKS,
        };
        esp_err_t err = mcpwm_new_timer(&timer_cfg, &s_timer[ch]);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "MCPWM timer %d create failed: %s", ch, esp_err_to_name(err));
            return err;
        }
    }

    /* 2. Hardware 180-degree phase sync: Timer 0 TEZ -> Timer 1 jumps to period/2 */
    mcpwm_timer_sync_src_config_t sync_cfg = {
        .timer_event = MCPWM_TIMER_EVENT_EMPTY,
    };
    esp_err_t err = mcpwm_new_timer_sync_src(s_timer[0], &sync_cfg, &s_sync_src);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "MCPWM sync src failed: %s", esp_err_to_name(err));
        return err;
    }
    mcpwm_timer_sync_phase_config_t phase_cfg = {
        .sync_src    = s_sync_src,
        .count_value = SERVO_PERIOD_TICKS / 2,
        .direction   = MCPWM_TIMER_DIRECTION_UP,
    };
    err = mcpwm_timer_set_phase_on_sync(s_timer[1], &phase_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "MCPWM phase sync failed: %s", esp_err_to_name(err));
        return err;
    }
    s_interleaved = true;

    /* 3. Create independent operator, TEZ-buffered comparator, and generator per axis.
     *    Hold generators LOW while pre-loading exact neutral pulse width (1500.0 us)
     *    so zero truncated or boot-snap pulses can ever appear on GPIO 5/6. */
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
        err = mcpwm_operator_connect_timer(s_oper[ch], s_timer[ch]);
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

        uint32_t boot_us    = clamp_u32_us(ch, SERVO_NEUTRAL_US);
        uint32_t boot_ticks = boot_us * MCPWM_TICKS_PER_US;
        s_pulse_us[ch]      = boot_us;
        s_pulse_ticks[ch]   = boot_ticks;
        err = mcpwm_comparator_set_compare_value(s_cmpr[ch], boot_ticks);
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

    /* 4. Enable & start both timers while keeping Tilt forced LOW for one full frame
     *    so Timer 0's first EMPTY sync locks Timer 1 cleanly to 180 deg before GPIO 6
     *    ever emits its first pulse (zero cycle-0 sync glitch). */
    for (int ch = 0; ch < 2; ch++) {
        err = mcpwm_timer_enable(s_timer[ch]);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "MCPWM timer %d enable failed: %s", ch, esp_err_to_name(err));
            return err;
        }
    }

    ESP_ERROR_CHECK(mcpwm_generator_set_force_level(s_gen[0], -1, true));
    s_attached[0] = true;

    err = mcpwm_timer_start_stop(s_timer[0], MCPWM_TIMER_START_NO_STOP);
    if (err != ESP_OK) return err;
    err = mcpwm_timer_start_stop(s_timer[1], MCPWM_TIMER_START_NO_STOP);
    if (err != ESP_OK) return err;

    /* Wait 1 full period + 2 ms so Timer 0 sync has locked Timer 1 in its LOW window */
    esp_rom_delay_us(SERVO_PERIOD_US + 2000U);
    ESP_ERROR_CHECK(mcpwm_generator_set_force_level(s_gen[1], -1, true));
    s_attached[1] = true;

    ESP_LOGI(TAG,
             "MCPWM ready @ %luHz (0.333us res, 180-deg interleaved) — Pan=GPIO%d (%luus [%lu..%lu]), Tilt=GPIO%d (%luus [%lu..%lu])",
             (unsigned long)SERVO_FREQ_HZ,
             PIN_SERVO_PAN,  (unsigned long)s_pulse_us[0], (unsigned long)s_min_us[0], (unsigned long)s_max_us[0],
             PIN_SERVO_TILT, (unsigned long)s_pulse_us[1], (unsigned long)s_min_us[1], (unsigned long)s_max_us[1]);
    return ESP_OK;
}

float servo_set_pulse_us_f(int channel, float pulse_us)
{
    if (channel < 0 || channel > 1 || s_cmpr[channel] == NULL || s_gen[channel] == NULL) {
        return (float)SERVO_NEUTRAL_US;
    }
    float clamped = servo_clamp_us(channel, pulse_us);
    uint32_t ticks = (uint32_t)lroundf(clamped * (float)MCPWM_TICKS_PER_US);
    uint32_t min_t = s_min_us[channel] * MCPWM_TICKS_PER_US;
    uint32_t max_t = s_max_us[channel] * MCPWM_TICKS_PER_US;
    if (ticks < min_t) ticks = min_t;
    if (ticks > max_t) ticks = max_t;
    uint32_t rounded_us = (uint32_t)lroundf(clamped);

    if (!s_attached[channel]) {
        s_pulse_ticks[channel] = ticks;
        s_pulse_us[channel]    = rounded_us;
        (void)mcpwm_comparator_set_compare_value(s_cmpr[channel], ticks);
        /* Release held LOW; output stays LOW until next TEZ starts a clean full pulse */
        (void)mcpwm_generator_set_force_level(s_gen[channel], -1, true);
        s_attached[channel] = true;
        return clamped;
    }

    if (ticks != s_pulse_ticks[channel]) {
        s_pulse_ticks[channel] = ticks;
        s_pulse_us[channel]    = rounded_us;
        (void)mcpwm_comparator_set_compare_value(s_cmpr[channel], ticks);
    }
    return clamped;
}

uint32_t servo_set_pulse_us(int channel, uint32_t pulse_us)
{
    float latched = servo_set_pulse_us_f(channel, (float)pulse_us);
    return (uint32_t)lroundf(latched);
}

uint32_t servo_set_angle(int channel, float degrees)
{
    return (uint32_t)lroundf(servo_set_pulse_us_f(channel, servo_deg_to_us(degrees)));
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

bool servo_is_phase_interleaved(void)
{
    return s_interleaved;
}
