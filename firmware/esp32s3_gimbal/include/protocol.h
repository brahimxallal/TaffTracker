#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "config.h"

enum { CHANNEL_USB = 0, CHANNEL_WIFI = 1 };

typedef struct {
    bool valid, usb_seen, seen, restart_pending;
    uint16_t sequence, restart_sequence;
    uint32_t timestamp_ms, restart_timestamp_ms;
    int64_t received_at_us, usb_accepted_at_us, last_seen_us, restart_started_us;
} protocol_receiver_t;

uint16_t crc16_ccitt(const uint8_t *data, size_t len);
bool packet_parse(const uint8_t *data, size_t len, tracking_packet_v2_t *out);
bool cal_packet_parse(const uint8_t *data, size_t len, cal_packet_t *out);
void packet_to_command(const tracking_packet_v2_t *packet, tracking_command_t *command,
                       int64_t received_at_us);

typedef struct {
    uint8_t data[PROTO_PACKET_SIZE];
    size_t used;
} protocol_stream_t;

typedef union {
    tracking_packet_v2_t tracking;
    cal_packet_t calibration;
} protocol_frame_t;

typedef void (*protocol_frame_handler_t)(const protocol_frame_t *frame, void *context);

/* Feed one USB byte. CRC-valid frames are delivered synchronously; the frame
 * pointer is valid only during the handler. Partial frames persist across reads.
 * On CRC failure, scan retained bytes, including complete shorter frames,
 * before accepting more input. The fixed buffer never exceeds 21 bytes. */
void protocol_stream_feed(protocol_stream_t *stream, uint8_t byte,
                          protocol_frame_handler_t handler, void *context);

/* One shared receiver for USB and UDP; callers must serialize access.
 * Sequence deltas 1..32767 are forward; timestamp deltas 0..2^31-1 are
 * forward, including same-ms packets. Exact half ranges are ambiguous/rejected.
 * Restart requires >2s with no valid tracking receptions and two forward
 * candidate packets within 100ms. Rejected packets never renew received_at_us.
 * CRC/freshness are not authentication: a stream replay following true silence
 * is indistinguishable from sender restart with the existing v2 wire format. */
bool protocol_receiver_accept(protocol_receiver_t *receiver,
                              const tracking_packet_v2_t *packet,
                              int channel, int64_t now_us);
