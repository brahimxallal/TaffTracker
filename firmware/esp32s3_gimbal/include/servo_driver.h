#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#define SERVO_CH_PAN   0
#define SERVO_CH_TILT  1

/**
 * Initialise ESP32-S3 hardware MCPWM timer (1 MHz = exact 1 us resolution,
 * 50 Hz / 20,000 us frame) and phase-locked channels for Pan (GPIO 5) and
 * Tilt (GPIO 6). Pre-loads safe neutral pulse width (SERVO_NEUTRAL_US = 1500 us)
 * into hardware shadow comparators before enabling output so servos never snap
 * on boot.
 */
esp_err_t servo_init(void);

/**
 * Convert continuous angle in degrees [0, SERVO_RANGE_DEG] to pulse width (us).
 */
float servo_deg_to_us(float degrees);

/**
 * Convert pulse width (us) back to continuous degrees [0, SERVO_RANGE_DEG].
 */
float servo_us_to_deg(float pulse_us);

/**
 * Clamp a continuous pulse width (us) to the mechanical limits of `channel`.
 */
float servo_clamp_us(int channel, float pulse_us);

/**
 * Drive servo directly in microseconds (clamped to per-axis mechanical limits
 * within 500..2500 us). Re-attaches PWM cleanly if previously detached.
 * Hardware TEZ shadow latching guarantees glitch-free pulse updates.
 * @param channel SERVO_CH_PAN (0) or SERVO_CH_TILT (1)
 * @return Clamped pulse width actually latched in microseconds.
 */
uint32_t servo_set_pulse_us(int channel, uint32_t pulse_us);

/**
 * Drive servo at full 3.0 MHz (0.333 us / 0.030 deg) sub-microsecond hardware
 * MCPWM precision with TEZ shadow latching.
 * @return Clamped continuous pulse width latched in microseconds.
 */
float servo_set_pulse_us_f(int channel, float pulse_us);

/**
 * Returns true when Pan (Timer 0) and Tilt (Timer 1) are hardware phase-interleaved
 * 180 degrees apart to halve simultaneous 6 V servo current spikes.
 */
bool servo_is_phase_interleaved(void);

/**
 * Convenience wrapper: convert continuous degrees directly to rounded
 * microseconds and drive `channel` via `servo_set_pulse_us`.
 */
uint32_t servo_set_angle(int channel, float degrees);

/**
 * Stop PWM pulses (force output LOW = 0 us) on `channel` for optional idle
 * buzz suppression and battery conservation. Calling `servo_set_pulse_us` or
 * `servo_set_angle` later re-attaches seamlessly on the next 50 Hz frame.
 */
void servo_detach(int channel);

/**
 * Returns true if `channel` is currently actively emitting 50 Hz PWM pulses.
 */
bool servo_is_attached(int channel);

/**
 * Returns the last latched pulse width (us) for `channel`.
 */
uint32_t servo_get_pulse_us(int channel);
