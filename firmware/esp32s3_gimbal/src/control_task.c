#include "control_task.h"
#include "config.h"
#include "comm_task.h"
#include "servo_driver.h"
#include "safety_policy.h"

#include <math.h>
#include <stdbool.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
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

/* ── Lightweight One-Euro filter state (variable-dt microsecond domain) ── */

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

static float one_euro_filter(one_euro_us_t *f, float raw_us, float min_cutoff_hz, float beta, float dt_s)
{
    if (!f->initialized) {
        one_euro_reset(f, raw_us);
        return raw_us;
    }
    /* Filtered derivative in us/s, converted to deg/s so beta stays intuitive */
    float dx_raw = (raw_us - f->x_hat) / dt_s;
    float a_d    = smoothing_alpha(TAFFF_SERVO_1EURO_DCUTOFF_HZ, dt_s);
    f->dx_hat    = a_d * dx_raw + (1.0f - a_d) * f->dx_hat;

    float speed_dps = fabsf(f->dx_hat) / SERVO_US_PER_DEG;
    float cutoff_hz = min_cutoff_hz + beta * speed_dps;
    float a_x       = smoothing_alpha(cutoff_hz, dt_s);
    f->x_hat        = a_x * raw_us + (1.0f - a_x) * f->x_hat;
    return f->x_hat;
}

/* ── Persistent Core 1 control state (all microsecond domain) ─────────── */

static float           s_current_us[2]  = { (float)SERVO_NEUTRAL_US, (float)SERVO_NEUTRAL_US };
static float           s_vel_us_s[2]    = { 0.0f, 0.0f };
static float           s_output_us_f[2] = { (float)SERVO_NEUTRAL_US, (float)SERVO_NEUTRAL_US };
static bool            s_hyst_locked[2] = { true, true };
static one_euro_us_t   s_filter[2];
static int64_t         s_last_move_us   = 0;
static int64_t         s_prev_tick_us   = 0;
static uint16_t        s_last_seq       = 0;
static bool            s_has_last_seq   = false;
static safety_policy_t s_safety         = { .relay_armed = true };

static esp_timer_handle_t    s_timer        = NULL;
static volatile TaskHandle_t s_ctrl_task    = NULL;
static volatile bool         s_ctrl_running = false;
static portMUX_TYPE          s_perf_lock    = portMUX_INITIALIZER_UNLOCKED;
static control_perf_stats_t  s_perf         = {0};
static float                 s_rx_ema_us    = 0.0f;

/* ── Output stage: sub-us hysteresis deadband + optional idle detach ──── */

static void apply_servo_outputs(int64_t now_us, bool bypass_deadband)
{
    bool moved = false;

    for (int ch = 0; ch < 2; ch++) {
        float clamped_f = servo_clamp_us(ch, s_current_us[ch]);
        s_current_us[ch] = clamped_f;
        float delta_us  = fabsf(clamped_f - s_output_us_f[ch]);

        if (bypass_deadband || SERVO_DEADBAND_US <= 0.0f) {
            s_hyst_locked[ch] = false;
            if (delta_us >= 0.16f || !servo_is_attached(ch)) {
                s_output_us_f[ch] = servo_set_pulse_us_f(ch, clamped_f);
                moved = true;
            }
            continue;
        }

        if (s_hyst_locked[ch]) {
            /* Stay locked while within +/-SERVO_DEADBAND_US to stop MG996R pot buzz */
            if (delta_us >= SERVO_DEADBAND_US) {
                s_hyst_locked[ch] = false;
                s_output_us_f[ch] = servo_set_pulse_us_f(ch, clamped_f);
                moved = true;
            }
        } else {
            /* Track continuously at 0.333 us (3 MHz MCPWM) resolution while moving */
            if (delta_us >= 0.16f || !servo_is_attached(ch)) {
                s_output_us_f[ch] = servo_set_pulse_us_f(ch, clamped_f);
                moved = true;
            }
            /* Re-engage anti-hunting hold once axis settles to low speed */
            if (fabsf(s_vel_us_s[ch]) < SERVO_HYST_VEL_US_S && delta_us < 1.2f) {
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

static void step_axis_ramp(int ch, float target_us, float max_vel_us_s, float max_acc_us_s2, float dt_s)
{
    float err = target_us - s_current_us[ch];
    float abs_err = fabsf(err);
    if (abs_err < 0.20f && fabsf(s_vel_us_s[ch]) < 5.0f) {
        s_current_us[ch] = target_us;
        s_vel_us_s[ch]   = 0.0f;
        return;
    }

    /* Exact braking speed prevents overshoot and MG996R gear bounce on large steps */
    float v_linear = abs_err / dt_s;
    float v_brake  = sqrtf(2.0f * 0.85f * max_acc_us_s2 * abs_err);
    float v_mag    = fminf(fminf(v_linear, v_brake), max_vel_us_s);
    float v_des    = (err >= 0.0f) ? v_mag : -v_mag;

    /* Soft acceleration / deceleration cap (us/s per tick) */
    float max_dv = max_acc_us_s2 * dt_s;
    float dv     = clampf(v_des - s_vel_us_s[ch], -max_dv, max_dv);
    s_vel_us_s[ch]   = clampf(s_vel_us_s[ch] + dv, -max_vel_us_s, max_vel_us_s);
    s_current_us[ch] = servo_clamp_us(ch, s_current_us[ch] + s_vel_us_s[ch] * dt_s);
}

/* ── Watchdog helpers (microsecond domain, ESP-DSP accelerated) ───────── */

static void coast_decelerate(float dt_since, float dt_s, int64_t now_us)
{
    float decay = fmaxf(0.0f, 1.0f - (dt_since - WDT_COAST_S) / (WDT_HOLD_S - WDT_COAST_S));

    /* Vector deceleration: s_vel_us_s *= decay; s_current_us += s_vel_us_s * dt_s */
    float step_us[2];
    dsps_mulc_f32(s_vel_us_s, s_vel_us_s, 2, decay, 1, 1);
    dsps_mulc_f32(s_vel_us_s, step_us, 2, dt_s, 1, 1);
    dsps_add_f32(s_current_us, step_us, s_current_us, 2, 1, 1, 1);

    for (int ch = 0; ch < 2; ch++) {
        s_current_us[ch] = servo_clamp_us(ch, s_current_us[ch]);
        one_euro_reset(&s_filter[ch], s_current_us[ch]);
    }
    apply_servo_outputs(now_us, false);
}

static void return_to_center(float dt_s, int64_t now_us)
{
    float pan_off, tilt_off;
    comm_get_offsets(&pan_off, &tilt_off);

    float home_us[2] = {
        servo_clamp_us(SERVO_CH_PAN,  servo_deg_to_us(SERVO_CENTER_DEG + pan_off)),
        servo_clamp_us(SERVO_CH_TILT, servo_deg_to_us(SERVO_CENTER_DEG + tilt_off)),
    };
    float step_us = HOME_SPEED_DPS * SERVO_US_PER_DEG * dt_s;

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

/* ── Single deterministic control step (Core 1, event + 500 Hz) ───────── */

static void control_step_once(void)
{
    int64_t t_enter_us = esp_timer_get_time();
    float dt_s = (s_prev_tick_us > 0)
                     ? clampf((float)(t_enter_us - s_prev_tick_us) * 1e-6f, 0.0002f, 0.020f)
                     : DT_CTRL;
    s_prev_tick_us = t_enter_us;

    tracking_command_t cmd;
    bool valid = comm_get_latest_command(&cmd);
    int64_t now_us = t_enter_us;

    safety_outputs_t outputs = safety_policy_step(&s_safety, valid ? &cmd : NULL, now_us);
    gpio_set_level(PIN_LASER, outputs.laser_on ? LASER_ACTIVE_LEVEL : LASER_IDLE_LEVEL);
    gpio_set_level(PIN_RELAY, outputs.relay_on ? RELAY_ACTIVE_LEVEL : RELAY_IDLE_LEVEL);

    bool used_direct = false;
    bool new_cmd = valid && (!s_has_last_seq || cmd.sequence != s_last_seq);
    if (new_cmd) {
        s_last_seq = cmd.sequence;
        s_has_last_seq = true;
    }

    if (outputs.motion == SAFETY_NO_COMMAND) {
        apply_servo_outputs(now_us, false);
        goto record_perf;
    }

    float dt_since = (now_us - cmd.received_at_us) / 1e6f;

    /* ── Watchdog states ── */
    if (outputs.motion == SAFETY_HOME) {
        return_to_center(dt_s, now_us);
        goto record_perf;
    }
    if (outputs.motion == SAFETY_HOLD) {
        s_vel_us_s[0] = 0.0f;
        s_vel_us_s[1] = 0.0f;
        apply_servo_outputs(now_us, false);
        goto record_perf;
    }
    if (outputs.motion == SAFETY_COAST) {
        coast_decelerate(dt_since, dt_s, now_us);
        goto record_perf;
    }

    /* ── Normal active tracking (sub-microsecond domain) ── */
    float pan_off, tilt_off;
    comm_get_offsets(&pan_off, &tilt_off);

    float target_deg[2] = {
        SERVO_CENTER_DEG + cmd.pan_deg  + cmd.pan_vel_dps  * dt_since + pan_off,
        SERVO_CENTER_DEG + cmd.tilt_deg + cmd.tilt_vel_dps * dt_since + tilt_off,
    };

    float target_us[2] = {
        servo_clamp_us(SERVO_CH_PAN,  servo_deg_to_us(target_deg[0])),
        servo_clamp_us(SERVO_CH_TILT, servo_deg_to_us(target_deg[1])),
    };

    float dz_base, dz_pred, ctrl_max_vel, ctrl_max_acc;
    comm_get_control_params(&dz_base, &dz_pred, &ctrl_max_vel, &ctrl_max_acc);

    bool is_manual = (cmd.quality & QUALITY_FLAG_MANUAL) != 0;
    bool is_fast   = (cmd.state & FLAG_FAST_MOTION) != 0;

    float vel_mult = is_fast ? 1.05f : 1.0f;
    float acc_mult = is_fast ? 1.80f : 1.0f;
    float max_vel_us_s  = ctrl_max_vel * vel_mult * SERVO_US_PER_DEG;
    float max_acc_us_s2 = ctrl_max_acc * acc_mult * SERVO_US_PER_DEG;

    /* 1. Host-paced C2 trajectory fast-path (FLAG_FAST_MOTION):
     *    Our PC host already paces smooth 100 Hz trajectories with C2 acceleration limits.
     *    For smooth steps (<= 65 us ~= 5.85 deg), bypass redundant ESP32 One-Euro and
     *    stop-braking (~20 ms pure lag eliminated!) while keeping hard MG996R physical
     *    slew protection (420 deg/s). Large jumps (> 5.85 deg) automatically drop back
     *    into the braking-distance trapezoidal ramp so the 6.00 V rail never droops. */
    for (int ch = 0; ch < 2; ch++) {
        float err_us = target_us[ch] - s_current_us[ch];
        if (!is_manual && is_fast && fabsf(err_us) <= SERVO_FAST_DIRECT_STEP_US) {
            float prev_us  = s_current_us[ch];
            float max_step = max_vel_us_s * dt_s;
            float next_us  = servo_clamp_us(ch, prev_us + clampf(err_us, -max_step, max_step));
            s_current_us[ch] = next_us;
            /* Exponentially smoothed actual velocity for hysteresis deadband re-lock */
            float inst_vel   = (next_us - prev_us) / dt_s;
            s_vel_us_s[ch]   = 0.70f * s_vel_us_s[ch] + 0.30f * inst_vel;
            one_euro_reset(&s_filter[ch], next_us);
            used_direct = true;
            continue;
        }

        /* Unpaced stream, manual jog, or large step jump (> 5.85 deg) */
        float tgt_us = target_us[ch];
        if (!is_manual && !is_fast) {
            float dz_deg = ((cmd.state & STATE_MASK) == STATE_PREDICTION) ? dz_pred : dz_base;
            float dz_us  = dz_deg * SERVO_US_PER_DEG;
            if (dz_us > 0.0f && fabsf(tgt_us - s_current_us[ch]) < dz_us) {
                tgt_us = s_current_us[ch];
            }
        }

        float filtered_us;
        if (is_manual) {
            filtered_us = tgt_us;
            one_euro_reset(&s_filter[ch], tgt_us);
        } else {
            float min_fc = is_fast ? TAFFF_SERVO_1EURO_FAST_CUTOFF_HZ
                                   : TAFFF_SERVO_1EURO_MIN_CUTOFF_HZ;
            if ((cmd.state & STATE_MASK) == STATE_PREDICTION) min_fc *= 0.7f;
            if (cmd.state & FLAG_OCCLUSION_RECOVERY)          min_fc *= 0.5f;
            filtered_us = one_euro_filter(&s_filter[ch], tgt_us, min_fc, TAFFF_SERVO_1EURO_BETA, dt_s);
        }
        step_axis_ramp(ch, filtered_us, max_vel_us_s, max_acc_us_s2, dt_s);
    }

    /* 2. Velocity-aware sub-us hysteresis deadband + 3 MHz hardware MCPWM latch */
    apply_servo_outputs(now_us, is_manual);

record_perf:;
    int64_t t_done_us = esp_timer_get_time();
    uint32_t exec_us = (uint32_t)((t_done_us > t_enter_us) ? (t_done_us - t_enter_us) : 0);
    uint32_t rx_lat_us = 0;
    if (new_cmd && t_done_us >= cmd.received_at_us) {
        rx_lat_us = (uint32_t)(t_done_us - cmd.received_at_us);
        s_rx_ema_us = (s_rx_ema_us <= 0.0f) ? (float)rx_lat_us
                                            : (0.90f * s_rx_ema_us + 0.10f * (float)rx_lat_us);
    }
    portENTER_CRITICAL(&s_perf_lock);
    s_perf.ticks++;
    if (outputs.motion == SAFETY_TRACK && new_cmd) {
        if (rx_lat_us > s_perf.rx_to_pwm_max_us) s_perf.rx_to_pwm_max_us = rx_lat_us;
        s_perf.rx_to_pwm_ema_us = (uint32_t)lroundf(s_rx_ema_us);
    }
    if (exec_us > s_perf.ctrl_exec_max_us) s_perf.ctrl_exec_max_us = exec_us;
    if (used_direct) {
        s_perf.fast_direct_steps++;
    }
    portEXIT_CRITICAL(&s_perf_lock);
}

static void ctrl_timer_cb(void *arg)
{
    (void)arg;
    control_notify_new_command();
}

static void ctrl_task_fn(void *arg)
{
    (void)arg;
    while (s_ctrl_running) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(10));
        if (!s_ctrl_running) break;
        control_step_once();
    }
    s_ctrl_task = NULL;
    vTaskDelete(NULL);
}

/* ── Public API ───────────────────────────────────────────────────────── */

void control_notify_new_command(void)
{
    TaskHandle_t h = s_ctrl_task;
    if (h != NULL) {
        xTaskNotifyGive(h);
    }
}

void control_get_perf_stats(control_perf_stats_t *out)
{
    if (!out) return;
    portENTER_CRITICAL(&s_perf_lock);
    *out = s_perf;
    portEXIT_CRITICAL(&s_perf_lock);
}

esp_err_t control_start(void)
{
    if (s_ctrl_running) {
        return ESP_OK;
    }

    /* Start bumplessly at the exact 1500.0 us neutral already pre-loaded by servo_init() */
    int64_t now_us = esp_timer_get_time();
    s_last_move_us = now_us;
    s_prev_tick_us = now_us;
    s_has_last_seq = false;
    for (int ch = 0; ch < 2; ch++) {
        uint32_t init_us   = servo_get_pulse_us(ch);
        s_current_us[ch]   = (float)init_us;
        s_output_us_f[ch]  = (float)init_us;
        s_vel_us_s[ch]     = 0.0f;
        s_hyst_locked[ch]  = true;
        one_euro_reset(&s_filter[ch], (float)init_us);
    }

    s_ctrl_running = true;
    TaskHandle_t task_handle = NULL;
    BaseType_t ret = xTaskCreatePinnedToCore(
        ctrl_task_fn, "ctrl_core1", 4096, NULL, 22, &task_handle, 1 /* Core 1 */
    );
    if (ret != pdPASS || task_handle == NULL) {
        s_ctrl_running = false;
        ESP_LOGE(TAG, "Failed to create Core 1 control task");
        return ESP_FAIL;
    }
    s_ctrl_task = task_handle;

    esp_timer_create_args_t timer_args = {
        .callback              = ctrl_timer_cb,
        .arg                   = NULL,
        .dispatch_method       = ESP_TIMER_TASK,
        .name                  = "ctrl_500hz",
        .skip_unhandled_events = true,
    };

    esp_err_t err = esp_timer_create(&timer_args, &s_timer);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Failed to create control timer: %s", esp_err_to_name(err));
        control_stop();
        return err;
    }

    err = esp_timer_start_periodic(s_timer, CONTROL_PERIOD_US);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Failed to start control timer: %s", esp_err_to_name(err));
        control_stop();
        return err;
    }

    ESP_LOGI(TAG,
             "Control loop @ %dHz + instant UDP wake (Core 1 prio 22) | fast-direct <=%.0fus | deadband=+/-%.1fus",
             TAFFF_CONTROL_HZ, (double)SERVO_FAST_DIRECT_STEP_US, (double)SERVO_DEADBAND_US);
    return ESP_OK;
}

void control_stop(void)
{
    if (s_timer) {
        esp_timer_stop(s_timer);
        esp_timer_delete(s_timer);
        s_timer = NULL;
    }
    s_ctrl_running = false;
    TaskHandle_t h = s_ctrl_task;
    if (h != NULL) {
        xTaskNotifyGive(h);
        for (int i = 0; i < 50 && s_ctrl_task != NULL; i++) {
            vTaskDelay(pdMS_TO_TICKS(1));
        }
    }
}
