#pragma once

#include <stdint.h>
#include "esp_err.h"

typedef struct {
    uint32_t ticks;
    uint32_t fast_direct_steps;
    uint32_t rx_to_pwm_ema_us;
    uint32_t rx_to_pwm_max_us;
    uint32_t ctrl_exec_max_us;
} control_perf_stats_t;

/**
 * Start the event-driven + 500 Hz Core 1 real-time control task.
 * Wakes immediately (< 150 us) on every fresh UDP/USB packet and ticks
 * deterministically at TAFFF_CONTROL_HZ for watchdogs and smooth ramps.
 */
esp_err_t control_start(void);

/**
 * Stop the control loop cleanly (safe for OTA flash writes).
 */
void control_stop(void);

/**
 * Non-blocking Core 0 -> Core 1 wake-up called immediately after publishing
 * a fresh valid tracking command so MCPWM shadow registers latch in < 150 us.
 */
void control_notify_new_command(void);

/**
 * Snapshot real-time control latency telemetry for GET /health.
 */
void control_get_perf_stats(control_perf_stats_t *out);
