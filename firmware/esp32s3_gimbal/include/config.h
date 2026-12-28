#pragma once

#include <stdint.h>

/* ── Finalized ESP32-S3-N16R8 Perfboard GPIO Map (Hardware-Verified) ──── */
#define PIN_RELAY        4          /* 3V Relay IN — Active-HIGH (jumper H), 10k HW pull-down   */
#define PIN_SERVO_PAN    5          /* Servo 1: Pan  (MG996R) — MCPWM Ch0, 320R + 10k pull-down */
#define PIN_SERVO_TILT   6          /* Servo 2: Tilt (MG996R) — MCPWM Ch1, 320R-1k + pull-down  */
#define PIN_LASER       14          /* 3V Laser (+) — Active-HIGH direct GPIO, Star GND         */

#define RELAY_ACTIVE_LEVEL  1       /* Active-HIGH: 1 = ON, 0 = OFF                             */
#define RELAY_IDLE_LEVEL    0
#define LASER_ACTIVE_LEVEL  1       /* Active-HIGH: 1 = ON, 0 = OFF                             */
#define LASER_IDLE_LEVEL    0

_Static_assert(PIN_RELAY != PIN_SERVO_PAN && PIN_RELAY != PIN_SERVO_TILT &&
               PIN_RELAY != PIN_LASER && PIN_SERVO_PAN != PIN_SERVO_TILT &&
               PIN_SERVO_PAN != PIN_LASER && PIN_SERVO_TILT != PIN_LASER,
               "All hardware GPIO assignments must be distinct");

#ifndef TAFFF_RELAY_MAX_PULSE_US
#define TAFFF_RELAY_MAX_PULSE_US 500000  /* local 500 ms cap; fresh OFF rearms */
#endif
#define RELAY_MAX_PULSE_US TAFFF_RELAY_MAX_PULSE_US
_Static_assert(RELAY_MAX_PULSE_US > 0, "relay maximum pulse must be positive");

/* ── Hardware MCPWM Servo Timing (3.0 MHz = 0.333 us res @ 60 Hz) ─────── */
/* ESP32-S3 16-bit MCPWM timer (max 65,535 ticks):
 *   3,000,000 Hz / 60 Hz = 50,000 ticks exact -> 333.3 ns (0.030 deg) resolution!
 *   60 Hz (16.667 ms) locks 1:1 with 60 FPS WebRTC camera (zero 10 Hz beat jitter)
 *   while staying well inside MG996R thermal limits (digital + AA5188/KC5188 10-30 ms).
 *   Pan (Timer 0, 0 deg) & Tilt (Timer 1, 180 deg) are hardware phase-interleaved
 *   to cut peak simultaneous 6.00 V servo inrush current in half (5 A -> 2.5 A). */
#ifndef TAFFF_SERVO_FREQ_HZ
#define TAFFF_SERVO_FREQ_HZ     60UL
#endif
#define MCPWM_TIMEBASE_RES_HZ   3000000UL   /* 3 MHz -> 3 ticks/us == 0.333 us exact */
#define MCPWM_TICKS_PER_US      3UL
#define SERVO_FREQ_HZ           TAFFF_SERVO_FREQ_HZ
#define SERVO_PERIOD_TICKS      (MCPWM_TIMEBASE_RES_HZ / SERVO_FREQ_HZ)
#define SERVO_PERIOD_US         (1000000UL / SERVO_FREQ_HZ)

_Static_assert(SERVO_FREQ_HZ >= 50UL && SERVO_FREQ_HZ <= 66UL,
               "MG996R PWM frequency must stay within thermally safe 50..66 Hz");
_Static_assert(SERVO_PERIOD_TICKS <= 65535UL,
               "MCPWM period ticks must fit inside ESP32-S3 16-bit timer");

/* Servo pulse & mechanical limits — override via platformio.ini build_flags.
 * MG996R standard: 500–2500 µs = 180° travel, 1500 µs neutral. */
#ifndef TAFFF_SERVO_MIN_US
#define TAFFF_SERVO_MIN_US      500
#endif
#ifndef TAFFF_SERVO_MAX_US
#define TAFFF_SERVO_MAX_US      2500
#endif
#ifndef TAFFF_SERVO_NEUTRAL_US
#define TAFFF_SERVO_NEUTRAL_US  1500
#endif
#ifndef TAFFF_SERVO_PAN_MIN_US
#define TAFFF_SERVO_PAN_MIN_US  TAFFF_SERVO_MIN_US
#endif
#ifndef TAFFF_SERVO_PAN_MAX_US
#define TAFFF_SERVO_PAN_MAX_US  TAFFF_SERVO_MAX_US
#endif
#ifndef TAFFF_SERVO_TILT_MIN_US
#define TAFFF_SERVO_TILT_MIN_US TAFFF_SERVO_MIN_US
#endif
#ifndef TAFFF_SERVO_TILT_MAX_US
#define TAFFF_SERVO_TILT_MAX_US TAFFF_SERVO_MAX_US
#endif
#ifndef TAFFF_SERVO_RANGE_DEG
#define TAFFF_SERVO_RANGE_DEG   180.0f
#endif

#define SERVO_MIN_US            TAFFF_SERVO_MIN_US
#define SERVO_MAX_US            TAFFF_SERVO_MAX_US
#define SERVO_NEUTRAL_US        TAFFF_SERVO_NEUTRAL_US
#define SERVO_PAN_MIN_US        TAFFF_SERVO_PAN_MIN_US
#define SERVO_PAN_MAX_US        TAFFF_SERVO_PAN_MAX_US
#define SERVO_TILT_MIN_US       TAFFF_SERVO_TILT_MIN_US
#define SERVO_TILT_MAX_US       TAFFF_SERVO_TILT_MAX_US
#define SERVO_RANGE_DEG         TAFFF_SERVO_RANGE_DEG
#define SERVO_CENTER_DEG        (SERVO_RANGE_DEG / 2.0f)
#define SERVO_US_PER_DEG        ((float)(SERVO_MAX_US - SERVO_MIN_US) / SERVO_RANGE_DEG)

_Static_assert(SERVO_MIN_US >= 500 && SERVO_MAX_US <= 2500 && SERVO_MIN_US < SERVO_MAX_US,
               "Servo pulse range must stay within 500..2500 us");
_Static_assert(SERVO_NEUTRAL_US >= SERVO_MIN_US && SERVO_NEUTRAL_US <= SERVO_MAX_US,
               "Servo neutral pulse must lie within [SERVO_MIN_US, SERVO_MAX_US]");
_Static_assert(SERVO_PAN_MIN_US >= SERVO_MIN_US && SERVO_PAN_MAX_US <= SERVO_MAX_US &&
               SERVO_PAN_MIN_US < SERVO_PAN_MAX_US,
               "Pan pulse limits must stay within global servo pulse bounds");
_Static_assert(SERVO_TILT_MIN_US >= SERVO_MIN_US && SERVO_TILT_MAX_US <= SERVO_MAX_US &&
               SERVO_TILT_MIN_US < SERVO_TILT_MAX_US,
               "Tilt pulse limits must stay within global servo pulse bounds");

/* ── Servo calibration offsets (degrees, set during first-time alignment) */
#ifndef TAFFF_PAN_OFFSET_DEG
#define TAFFF_PAN_OFFSET_DEG    -65.0f
#endif
#ifndef TAFFF_TILT_OFFSET_DEG
#define TAFFF_TILT_OFFSET_DEG   7.0f
#endif
#define PAN_OFFSET_DEG          TAFFF_PAN_OFFSET_DEG
#define TILT_OFFSET_DEG         TAFFF_TILT_OFFSET_DEG

/* ── Core 1 Event-Driven + 500 Hz Deterministic Control Loop ──────────── */
#ifndef TAFFF_CONTROL_HZ
#define TAFFF_CONTROL_HZ        500
#endif
#define CONTROL_PERIOD_US       (1000000 / TAFFF_CONTROL_HZ)  /* 2000 us  */
#define DT_CTRL                 (1.0f / TAFFF_CONTROL_HZ)     /* 0.002 s  */

/* Smooth continuity threshold (us) for host-paced FLAG_FAST_MOTION fast-path:
 * <= 65 us (~5.85 deg) tracks directly with slew safety guard and zero redundant
 * One-Euro / stop-braking lag (~20 ms saved); jumps > 65 us engage soft ramp. */
#define SERVO_FAST_DIRECT_STEP_US   65.0f

/* ── Anti-Jitter Microsecond Pipeline (MG996R Hunting & Backlash Guard) ─ */
/* Tunable microsecond hysteresis deadband (+/-2.0 us ~= 0.18 deg) stops
 * MG996R analog potentiometer buzz at standstill while eliminating visible
 * 0.5 deg staircase snaps during slow smooth motion. */
#ifndef TAFFF_SERVO_DEADBAND_US
#define TAFFF_SERVO_DEADBAND_US     2.0f
#endif
#define SERVO_DEADBAND_US           TAFFF_SERVO_DEADBAND_US
/* Engage output deadband hold only when smoothed speed is below ~1.8 deg/s. */
#define SERVO_HYST_VEL_US_S         20.0f

/* Lightweight One-Euro input filter in microsecond domain (200 Hz).
 * Cutoffs stay responsive (14/28 Hz) so the ESP32 suppresses raw noise without
 * double-filtering the PC host's 100 Hz C2 trajectory pacer (~35-45 ms less lag). */
#ifndef TAFFF_SERVO_1EURO_MIN_CUTOFF_HZ
#define TAFFF_SERVO_1EURO_MIN_CUTOFF_HZ  14.0f
#endif
#ifndef TAFFF_SERVO_1EURO_FAST_CUTOFF_HZ
#define TAFFF_SERVO_1EURO_FAST_CUTOFF_HZ 28.0f
#endif
#ifndef TAFFF_SERVO_1EURO_BETA
#define TAFFF_SERVO_1EURO_BETA           0.80f
#endif
#ifndef TAFFF_SERVO_1EURO_DCUTOFF_HZ
#define TAFFF_SERVO_1EURO_DCUTOFF_HZ     1.0f
#endif

/* Optional idle detach timeout (ms). 0 = disabled (active gimbal hold);
 * set e.g. 10000 to stop PWM pulses (0 us) when stationary to stop MG996R
 * buzz and save 3S battery. */
#ifndef TAFFF_SERVO_IDLE_DETACH_MS
#define TAFFF_SERVO_IDLE_DETACH_MS  0
#endif
#define SERVO_IDLE_DETACH_US        ((int64_t)TAFFF_SERVO_IDLE_DETACH_MS * 1000LL)

/* NVS-backed control defaults (also tunable at runtime via NVS).
 * MG996R official datasheet @ 6.00 V: 0.14 s / 60 deg == 428 deg/s no-load. */
#define DEAD_ZONE_DEG               0.05f     /* tiny pre-filter guard; 2us output hyst handles hold */
#define DEAD_ZONE_PRED_DEG          0.15f     /* slightly wider during coasting prediction           */
#define MAX_VEL_DPS                 400.0f    /* MG996R @ 6.00V sustained cap (datasheet 428 deg/s)  */
#define MAX_ACCEL_DPSS              1800.0f   /* protects 6V rail on large steps without pacing drag */

/* ── Lead compensation (disabled for camera-on-gimbal mount) ──────────── */
#define LEAD_COMP_ENABLED           0
#define LEAD_COMP_ALPHA             0.3f
#define LEAD_COMP_GAIN              0.005f

/* ── Manual mode flag (quality byte MSB from PC) ──────────────────────── */
#define QUALITY_FLAG_MANUAL         0x80      /* bypass filter + deadband for manual jogging */
#define QUALITY_VALUE_MASK          0x7F      /* lower 7 bits hold quality 0..127            */

/* ── Watchdog timeouts (microseconds / seconds) ───────────────────────── */
#define WDT_COAST_US                100000
#define WDT_HOLD_US                 500000
#define WDT_HOME_US                 2000000
#define WDT_COAST_S                 (WDT_COAST_US / 1e6f)
#define WDT_HOLD_S                  (WDT_HOLD_US / 1e6f)
#define WDT_HOME_S                  (WDT_HOME_US / 1e6f)
#define HOME_SPEED_DPS              10.0f

/* ── Communication ────────────────────────────────────────────────────── */
#ifndef TAFFF_USB_RX_BUFFER
#define TAFFF_USB_RX_BUFFER         2048
#endif
#ifndef TAFFF_USB_TX_BUFFER
#define TAFFF_USB_TX_BUFFER         512
#endif

/* WiFi credentials: set via sdkconfig menuconfig or build flags, NOT here. */
/* Empty defaults keep USB-only builds compiling when wifi_secrets.env is absent. */
#ifndef CONFIG_TAFFF_WIFI_SSID
#define CONFIG_TAFFF_WIFI_SSID      ""
#endif
#ifndef CONFIG_TAFFF_WIFI_PASS
#define CONFIG_TAFFF_WIFI_PASS      ""
#endif
#ifndef CONFIG_TAFFF_WIFI_STATIC_IP
#define CONFIG_TAFFF_WIFI_STATIC_IP ""
#endif
#ifndef CONFIG_TAFFF_WIFI_GATEWAY
#define CONFIG_TAFFF_WIFI_GATEWAY   ""
#endif
#ifndef CONFIG_TAFFF_WIFI_NETMASK
#define CONFIG_TAFFF_WIFI_NETMASK   ""
#endif
#ifndef CONFIG_TAFFF_WIFI_DNS
#define CONFIG_TAFFF_WIFI_DNS       ""
#endif
#ifndef WIFI_SSID
#define WIFI_SSID                   CONFIG_TAFFF_WIFI_SSID
#endif
#ifndef WIFI_PASS
#define WIFI_PASS                   CONFIG_TAFFF_WIFI_PASS
#endif
#define WIFI_STATIC_IP              CONFIG_TAFFF_WIFI_STATIC_IP
#define WIFI_GATEWAY                CONFIG_TAFFF_WIFI_GATEWAY
#define WIFI_NETMASK                CONFIG_TAFFF_WIFI_NETMASK
#define WIFI_DNS                    CONFIG_TAFFF_WIFI_DNS
#define UDP_PORT                    6000

/* ── HTTP OTA server (Core 0, dual-slot rollback-safe updates) ────────── */
#ifndef TAFFF_OTA_PORT
#define TAFFF_OTA_PORT              8080
#endif
#ifndef CONFIG_TAFFF_OTA_TOKEN
#define CONFIG_TAFFF_OTA_TOKEN      ""
#endif
#define OTA_TOKEN                   CONFIG_TAFFF_OTA_TOKEN

/* ── Protocol v2 (21 bytes, header 0xBB) ──────────────────────────────── */
#define PROTO_HEADER_V2             0xBB
#define PROTO_PACKET_SIZE           21

/* ── Calibration protocol (10 bytes, header 0xCC, USB only) ──────────── */
#define CAL_HEADER                  0xCC
#define CAL_PACKET_SIZE             10
#define CAL_CMD_SET_OFFSETS         0x01
#define CAL_CMD_GET_OFFSETS         0x02
#define CAL_CMD_RESET_DEFAULTS      0x03

/* NVS namespace and keys for calibration data */
#define NVS_NAMESPACE               "tafff_cal"
#define NVS_KEY_PAN_OFFSET          "pan_off_cd"
#define NVS_KEY_TILT_OFFSET         "tilt_off_cd"
#define NVS_KEY_DEAD_ZONE           "dz_cd"
#define NVS_KEY_DEAD_ZONE_P         "dzp_cd"
#define NVS_KEY_MAX_VEL             "maxvel_cd"
#define NVS_KEY_MAX_ACCEL           "maxacc_cd"

/* State flag bits (byte 16) */
#define STATE_MASK                  0x03
#define STATE_LOST                  0x00
#define STATE_PREDICTION            0x01
#define STATE_MEASUREMENT           0x02
#define STATE_CENTER                0x03
#define FLAG_TARGET_ACQUIRED        (1 << 2)
#define FLAG_HIGH_CONFIDENCE        (1 << 3)
#define FLAG_FAST_MOTION            (1 << 4)
#define FLAG_OCCLUSION_RECOVERY     (1 << 5)
#define FLAG_LASER_ON               (1 << 6)
#define FLAG_RELAY_ON               (1 << 7)

/* ── Packed protocol v2 structure ─────────────────────────────────────── */
typedef struct __attribute__((packed)) {
    uint8_t  header;        /* 0xBB                       */
    uint16_t sequence;
    uint32_t timestamp_ms;
    int16_t  pan;           /* centidegrees               */
    int16_t  tilt;          /* centidegrees               */
    int16_t  pan_vel;       /* centidegrees / sec         */
    int16_t  tilt_vel;      /* centidegrees / sec         */
    uint8_t  confidence;    /* 0-255                      */
    uint8_t  state;         /* bit flags                  */
    uint8_t  quality;       /* lower 7 bits quality, MSB manual flag */
    uint8_t  latency;       /* PC pipeline ms, capped 255 */
    uint16_t checksum;      /* CRC16 of bytes 1-18        */
} __attribute__((packed)) tracking_packet_v2_t;

_Static_assert(sizeof(tracking_packet_v2_t) == PROTO_PACKET_SIZE,
               "tracking_packet_v2_t must be exactly 21 bytes");

/* ── Packed calibration packet (10 bytes, USB only) ───────────────────── */
typedef struct __attribute__((packed)) {
    uint8_t  header;        /* 0xCC                       */
    uint8_t  command;       /* CAL_CMD_*                  */
    int16_t  pan_cd;        /* pan offset centidegrees    */
    int16_t  tilt_cd;       /* tilt offset centidegrees   */
    uint16_t reserved;
    uint16_t checksum;      /* CRC16 of bytes 1..7        */
} __attribute__((packed)) cal_packet_t;

_Static_assert(sizeof(cal_packet_t) == CAL_PACKET_SIZE,
               "cal_packet_t must be exactly 10 bytes");

/* ── Runtime command shared between comm and control tasks ────────────── */
typedef struct {
    float    pan_deg;       /* target pan in degrees       */
    float    tilt_deg;      /* target tilt in degrees      */
    float    pan_vel_dps;   /* pan velocity deg/s          */
    float    tilt_vel_dps;  /* tilt velocity deg/s         */
    uint16_t sequence;      /* packet sequence for new-cmd detection */
    uint8_t  state;         /* state flags byte            */
    uint8_t  confidence;    /* 0-255                       */
    uint8_t  quality;       /* quality byte (MSB = QUALITY_FLAG_MANUAL) */
    uint8_t  latency_ms;    /* PC pipeline latency ms      */
    int64_t  received_at_us;/* esp_timer_get_time() stamp  */
} tracking_command_t;
