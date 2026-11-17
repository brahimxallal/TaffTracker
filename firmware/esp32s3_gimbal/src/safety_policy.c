#include "safety_policy.h"

safety_outputs_t safety_policy_step(safety_policy_t *policy,
                                   const tracking_command_t *command,
                                   int64_t now_us)
{
    safety_outputs_t out = {0};
    out.motion = SAFETY_NO_COMMAND;
    if (command && command->received_at_us <= now_us) {
        int64_t age_us = now_us - command->received_at_us;
        if (age_us > WDT_HOME_US) out.motion = SAFETY_HOME;
        else if (age_us > WDT_HOLD_US) out.motion = SAFETY_HOLD;
        else if (age_us > WDT_COAST_US) out.motion = SAFETY_COAST;
        else out.motion = SAFETY_TRACK;
    }

    /* Only a fresh command may energize an output or renew the target timer. */
    if (out.motion == SAFETY_TRACK) {
        out.laser_on = (command->state & FLAG_LASER_ON) != 0;
        if (command->state & FLAG_TARGET_ACQUIRED) {
            policy->lamp_on = true;
            policy->lamp_last_target_us = command->received_at_us;
        }
        if (!(command->state & FLAG_RELAY_ON)) {
            policy->relay_on = false;
            policy->relay_armed = true;
        } else if (policy->relay_armed) {
            policy->relay_started_us = now_us;
            policy->relay_on = true;
            policy->relay_armed = false;
        }
    } else {
        policy->relay_on = false;
    }
    /* Expiry latches OFF until an explicit fresh relay-OFF command rearms it. */
    if (policy->relay_on && now_us - policy->relay_started_us >= RELAY_MAX_PULSE_US)
        policy->relay_on = false;
    if (policy->lamp_on && now_us - policy->lamp_last_target_us > LAMP_OFF_DELAY_US)
        policy->lamp_on = false;
    out.relay_on = policy->relay_on;
    out.lamp_on = policy->lamp_on;
    return out;
}
