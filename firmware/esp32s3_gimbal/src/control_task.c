#include "control_task.h"
#include "config.h"
#include "comm_task.h"
#include "servo_driver.h"
#include "safety_policy.h"

#include <math.h>
#include <stdbool.h>
#include "driver/gpio.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "sdkconfig.h"

/* ESP-DSP for ESP32-S3 SIMD/Vector acceleration */
#include "dsps_math.h"
#include "dsps_mulc.h"
#include "dsps_add.h"
#include "dsps_sub.h"

#if !defined(CONFIG_ESP_TIMER_TASK_AFFINITY_CPU1)
#error "esp_timer must be pinned to Core 1 (CONFIG_ESP_TIMER_TASK_AFFINITY_CPU1=y)"
#endif

static const char *TAG = "ctrl";

#define TWO_PI_F 6.28318530718f

/* ── Lightweight One-Euro filter state (microsecond domain, 200 Hz) ───── */

typedef struct {
    float x_hat;
    float dx_hat;
    bool  initialized;
} one_euro_us_t;

static inline float clampf(float v, float lo, float hi)
{
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline float smoothing_alpha(float cutoff_hz, float dt_s)
{
    if (cutoff_hz <= 0.0f) return 1.0f;
    float tau = 1.0f / (TWO_PI_F * cutoff_hz);
    return 1.0f / (1.0f + tau / dt_s);
}

static void one_euro_reset(one_euro_us_t *f, float x_us)
{
    f->x_hat       = x_us;
    f->dx_hat      = 0.0f;
    f->initialized = true;
}

static float one_euro_filter(one_euro_us_t *f, float raw_us, float min_cutoff_hz, float beta)
{
    if (!f->initialized) {
        one_euro_reset(f, raw_us);
        return raw_us;
    }
    /* Filtered derivative in us/s, converted to deg/s so beta stays intuitive */
    float dx_raw = (raw_us - f->x_hat) * (float)TAFFF_CONTROL_HZ;
    float a_d    = smoothing_alpha(TAFFF_SERVO_1EURO_DCUTOFF_HZ, DT_CTRL);
    f->dx_hat    = a_d * dx_raw + (1.0f - a_d) * f->dx_hat;

    float speed_dps = fabsf(f->dx_hat) / SERVO_US_PER_DEG;
    float cutoff_hz = min_cutoff_hz + beta * speed_dps;
    float a_x       = smoothing_alpha(cutoff_hz, DT_CTRL);
    f->x_hat        = a_x * raw_us + (1.0f - a_x) * f->x_hat;
    return f->x_hat;
}

/* ── Persistent Core 1 control state (all microsecond domain) ─────────── */

static float         s_current_us[2]  = { (float)SERVO_NEUTRAL_US, (float)SERVO_NEUTRAL_US };
static float         s_vel_us_s[2]    = { 0.0f, 0.0f };
static uint32_t      s_output_us[2]   = { SERVO_NEUTRAL_US, SERVO_NEUTRAL_US };
static bool          s_hyst_locked[2] = { true, true };
static one_euro_us_t s_filter[2];
static int64_t       s_last_move_us   = 0;
static safety_policy_t s_safety       = { .relay_armed = true };

#if LEAD_COMP_ENABLED
static float s_prev_vel[2]       = { 0.0f, 0.0f };
static float s_filtered_accel[2] = { 0.0f, 0.0f };
#endif

static esp_timer_handle_t s_timer = NULL;

/* ── Output stage: hysteresis deadband + optional idle detach ─────────── */

static void apply_servo_outputs(int64_t now_us, bool bypass_deadband)
{
    bool moved = false;

    for (int ch = 0; ch < 2; ch++) {
        float clamped_f    = servo_clamp_us(ch, s_current_us[ch]);
        s_current_us[ch]   = clamped_f;
        uint32_t desired   = (uint32_t)lroundf(clamped_f);
        float delta_us     = fabsf(clamped_f - (float)s_output_us[ch]);

        if (bypass_deadband || SERVO_DEADBAND_US <= 0.0f) {
            s_hyst_locked[ch] = false;
            if (desired != s_output_us[ch] || !servo_is_attached(ch)) {
                s_output_us[ch] = servo_set_pulse_us(ch, desired);
                moved = true;
            }
            continue;
        }

        if (s_hyst_locked[ch]) {
            /* Stay locked while within +/-SERVO_DEADBAND_US to stop MG996R hunting */
            if (delta_us >= SERVO_DEADBAND_US) {
                s_hyst_locked[ch] = false;
                s_output_us[ch]   = servo_set_pulse_us(ch, desired);
                moved = true;
            }
        } else {
            /* Track continuously at 1 us resolution while moving */
            if (desired != s_output_us[ch]) {
                s_output_us[ch] = servo_set_pulse_us(ch, desired);
                moved = true;
            }
            /* Re-engage anti-hunting hold once axis settles to low speed */
            if (fabsf(s_vel_us_s[ch]) < SERVO_HYST_VEL_US_S && delta_us < 1.5f) {
                s_hyst_locked[ch] = true;
            }
        }
    }

    if (moved) {
        s_last_move_us = now_us;
    } else if (SERVO_IDLE_DETACH_US > 0 &&
               s_last_move_us > 0 &&
               (now_us - s_last_move_us) >= SERVO_IDLE_DETACH_US) {
        servo_detach(SERVO_CH_PAN);
        servo_detach(SERVO_CH_TILT);
    }
}

/* ── Braking-distance trapezoidal slew + soft acceleration ramp ───────── */

static void step_axis_ramp(int ch, float target_us, float max_vel_us_s, float max_acc_us_s2)
{
    float err = target_us - s_current_us[ch];
    float abs_err = fabsf(err);
    if (abs_err < 0.25f && fabsf(s_vel_us_s[ch]) < 5.0f) {
        s_current_us[ch] = target_us;
        s_vel_us_s[ch]   = 0.0f;
        return;
    }

    /* Exact braking speed prevents overshoot and MG996R gear bounce on large steps */
    float v_linear = abs_err * (float)TAFFF_CONTROL_HZ;
    float v_brake  = sqrtf(2.0f * 0.85f * max_acc_us_s2 * abs_err);
    float v_mag    = fminf(fminf(v_linear, v_brake), max_vel_us_s);
    float v_des    = (err >= 0.0f) ? v_mag : -v_mag;

    /* Soft acceleration / deceleration cap (us/s per tick) */
    float max_dv = max_acc_us_s2 * DT_CTRL;
    float dv     = clampf(v_des - s_vel_us_s[ch], -max_dv, max_dv);
    s_vel_us_s[ch]   = clampf(s_vel_us_s[ch] + dv, -max_vel_us_s, max_vel_us_s);
    s_current_us[ch] = servo_clamp_us(ch, s_current_us[ch] + s_vel_us_s[ch] * DT_CTRL);
}

/* ── Watchdog helpers (microsecond domain, ESP-DSP accelerated) ───────── */

static void coast_decelerate(float dt_since, int64_t now_us)
{
    float decay = fmaxf(0.0f, 1.0f - (dt_since - WDT_COAST_S) / (WDT_HOLD_S - WDT_COAST_S));

    /* Vector deceleration: s_vel_us_s *= decay; s_current_us += s_vel_us_s * DT_CTRL */
    float step_us[2];
    dsps_mulc_f32(s_vel_us_s, s_vel_us_s, 2, decay, 1, 1);
    dsps_mulc_f32(s_vel_us_s, step_us, 2, DT_CTRL, 1, 1);
    dsps_add_f32(s_current_us, step_us, s_current_us, 2, 1, 1, 1);

    for (int ch = 0; ch < 2; ch++) {
        s_current_us[ch] = servo_clamp_us(ch, s_current_us[ch]);
        one_euro_reset(&s_filter[ch], s_current_us[ch]);
    }
    apply_servo_outputs(now_us, false);
}

static void return_to_center(int64_t now_us)
{
    float pan_off, tilt_off;
    comm_get_offsets(&pan_off, &tilt_off);

    float home_us[2] = {
        servo_clamp_us(SERVO_CH_PAN,  servo_deg_to_us(SERVO_CENTER_DEG + pan_off)),
        servo_clamp_us(SERVO_CH_TILT, servo_deg_to_us(SERVO_CENTER_DEG + tilt_off)),
    };
    float step_us = HOME_SPEED_DPS * SERVO_US_PER_DEG * DT_CTRL;

    for (int ch = 0; ch < 2; ch++) {
        float diff = home_us[ch] - s_current_us[ch];
        if (fabsf(diff) > step_us) {
            s_current_us[ch] += (diff > 0.0f) ? step_us : -step_us;
            s_vel_us_s[ch] = (diff > 0.0f) ? (HOME_SPEED_DPS * SERVO_US_PER_DEG)
                                           : -(HOME_SPEED_DPS * SERVO_US_PER_DEG);
        } else {
            s_current_us[ch] = home_us[ch];
            s_vel_us_s[ch]   = 0.0f;
        }
        one_euro_reset(&s_filter[ch], s_current_us[ch]);
    }
    apply_servo_outputs(now_us, false);
}

/* ── Main 200 Hz deterministic control callback (Core 1) ──────────────── */

static void control_loop_cb(void *arg)
{
    (void)arg;
    tracking_command_t cmd;
    bool valid = comm_get_latest_command(&cmd);
    int64_t now_us = esp_timer_get_time();

    safety_outputs_t outputs = safety_policy_step(&s_safety, valid ? &cmd : NULL, now_us);
    gpio_set_level(PIN_LASER, outputs.laser_on ? LASER_ACTIVE_LEVEL : LASER_IDLE_LEVEL);
    gpio_set_level(PIN_RELAY, outputs.relay_on ? RELAY_ACTIVE_LEVEL : RELAY_IDLE_LEVEL);

    if (outputs.motion == SAFETY_NO_COMMAND) {
        apply_servo_outputs(now_us, false);
        return;
    }

    float dt_since = (now_us - cmd.received_at_us) / 1e6f;

    /* ── Watchdog states ── */
    if (outputs.motion == SAFETY_HOME) {
        return_to_center(now_us);
        return;
    }
    if (outputs.motion == SAFETY_HOLD) {
        s_vel_us_s[0] = 0.0f;
        s_vel_us_s[1] = 0.0f;
        apply_servo_outputs(now_us, false);
        return;
    }
    if (outputs.motion == SAFETY_COAST) {
        coast_decelerate(dt_since, now_us);
        return;
    }

    /* ── Normal active tracking (microsecond domain) ── */
    float pan_off, tilt_off;
    comm_get_offsets(&pan_off, &tilt_off);

    float target_deg[2] = {
        SERVO_CENTER_DEG + cmd.pan_deg  + cmd.pan_vel_dps  * dt_since + pan_off,
        SERVO_CENTER_DEG + cmd.tilt_deg + cmd.tilt_vel_dps * dt_since + tilt_off,
    };

#if LEAD_COMP_ENABLED
    {
        float vel[2] = { cmd.pan_vel_dps, cmd.tilt_vel_dps };
        float raw_accel[2];
        dsps_sub_f32(vel, s_prev_vel, raw_accel, 2, 1, 1, 1);
        float filt_new[2], filt_old[2], lead[2];
        dsps_mulc_f32(raw_accel, filt_new, 2, LEAD_COMP_ALPHA, 1, 1);
        dsps_mulc_f32(s_filtered_accel, filt_old, 2, 1.0f - LEAD_COMP_ALPHA, 1, 1);
        dsps_add_f32(filt_new, filt_old, s_filtered_accel, 2, 1, 1, 1);
        dsps_mulc_f32(s_filtered_accel, lead, 2, LEAD_COMP_GAIN, 1, 1);
        dsps_add_f32(target_deg, lead, target_deg, 2, 1, 1, 1);
        s_prev_vel[0] = vel[0];
        s_prev_vel[1] = vel[1];
    }
#endif

    float target_us[2] = {
        servo_clamp_us(SERVO_CH_PAN,  servo_deg_to_us(target_deg[0])),
        servo_clamp_us(SERVO_CH_TILT, servo_deg_to_us(target_deg[1])),
    };

    /* Fetch NVS-backed control parameters once per tick */
    float dz_base, dz_pred, ctrl_max_vel, ctrl_max_acc;
    comm_get_control_params(&dz_base, &dz_pred, &ctrl_max_vel, &ctrl_max_acc);

    bool is_manual = (cmd.quality & QUALITY_FLAG_MANUAL) != 0;
    bool is_fast   = (cmd.state & FLAG_FAST_MOTION) != 0;

    /* 1. Pre-filter input dead-zone (for unpaced raw vision packets) */
    if (!is_manual && !is_fast) {
        float dz_deg = ((cmd.state & STATE_MASK) == STATE_PREDICTION) ? dz_pred : dz_base;
        float dz_us  = dz_deg * SERVO_US_PER_DEG;
        if (dz_us > 0.0f) {
            if (fabsf(target_us[0] - s_current_us[0]) < dz_us) target_us[0] = s_current_us[0];
            if (fabsf(target_us[1] - s_current_us[1]) < dz_us) target_us[1] = s_current_us[1];
        }
    }

    /* 2. Lightweight One-Euro input filter (crushes pixel noise, opens on motion) */
    float filtered_us[2];
    if (is_manual) {
        filtered_us[0] = target_us[0];
        filtered_us[1] = target_us[1];
        one_euro_reset(&s_filter[0], target_us[0]);
        one_euro_reset(&s_filter[1], target_us[1]);
    } else {
        float min_fc = is_fast ? TAFFF_SERVO_1EURO_FAST_CUTOFF_HZ
                               : TAFFF_SERVO_1EURO_MIN_CUTOFF_HZ;
        if ((cmd.state & STATE_MASK) == STATE_PREDICTION) min_fc *= 0.7f;
        if (cmd.state & FLAG_OCCLUSION_RECOVERY)          min_fc *= 0.5f;
        filtered_us[0] = one_euro_filter(&s_filter[0], target_us[0], min_fc, TAFFF_SERVO_1EURO_BETA);
        filtered_us[1] = one_euro_filter(&s_filter[1], target_us[1], min_fc, TAFFF_SERVO_1EURO_BETA);
    }

    /* 3. Braking-distance trapezoidal slew-rate & soft acceleration ramp (us/tick) */
    float vel_mult = is_fast ? 1.5f : 1.0f;
    float acc_mult = is_fast ? 2.0f : 1.0f;
    float max_vel_us_s  = ctrl_max_vel * vel_mult * SERVO_US_PER_DEG;
    float max_acc_us_s2 = ctrl_max_acc * acc_mult * SERVO_US_PER_DEG;

    step_axis_ramp(SERVO_CH_PAN,  filtered_us[0], max_vel_us_s, max_acc_us_s2);
    step_axis_ramp(SERVO_CH_TILT, filtered_us[1], max_vel_us_s, max_acc_us_s2);

    /* 4. Velocity-aware microsecond hysteresis deadband + hardware MCPWM latch */
    apply_servo_outputs(now_us, is_manual);
}

/* ── Public API ───────────────────────────────────────────────────────── */

esp_err_t control_start(void)
{
    /* Start bumplessly at the exact 1500 us neutral already pre-loaded by servo_init() */
    int64_t now_us = esp_timer_get_time();
    s_last_move_us = now_us;
    for (int ch = 0; ch < 2; ch++) {
        uint32_t init_us  = servo_get_pulse_us(ch);
        s_current_us[ch]  = (float)init_us;
        s_output_us[ch]   = init_us;
        s_vel_us_s[ch]    = 0.0f;
        s_hyst_locked[ch] = true;
        one_euro_reset(&s_filter[ch], (float)init_us);
    }

    esp_timer_create_args_t timer_args = {
        .callback              = control_loop_cb,
        .arg                   = NULL,
        .dispatch_method       = ESP_TIMER_TASK,
        .name                  = "ctrl_200hz",
        .skip_unhandled_events = true,
    };

    esp_err_t err = esp_timer_create(&timer_args, &s_timer);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Failed to create control timer: %s", esp_err_to_name(err));
        return err;
    }

    err = esp_timer_start_periodic(s_timer, CONTROL_PERIOD_US);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Failed to start control timer: %s", esp_err_to_name(err));
        return err;
    }

    ESP_LOGI(TAG,
             "Control loop @ %dHz (Core 1, ESP-DSP) | 1-Euro+Trapezoid | deadband=+/-%.1fus | idle_detach=%dms",
             TAFFF_CONTROL_HZ, (double)SERVO_DEADBAND_US, (int)TAFFF_SERVO_IDLE_DETACH_MS);
    return ESP_OK;
}

void control_stop(void)
{
    if (s_timer) {
        esp_timer_stop(s_timer);
        esp_timer_delete(s_timer);
        s_timer = NULL;
    }
}
