#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "config.h"

typedef enum {
    SAFETY_NO_COMMAND, SAFETY_TRACK, SAFETY_COAST, SAFETY_HOLD, SAFETY_HOME
} safety_motion_t;

typedef struct {
    bool relay_on;
    bool relay_armed;
    int64_t relay_started_us;
} safety_policy_t;

typedef struct {
    bool laser_on;
    bool relay_on;
    safety_motion_t motion;
} safety_outputs_t;

/* Zero GPIO activity or clock access: the caller applies this decision. */
safety_outputs_t safety_policy_step(safety_policy_t *policy,
                                    const tracking_command_t *command,
                                    int64_t now_us);
