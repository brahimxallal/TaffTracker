#include "protocol.h"
#include <string.h>

#define USB_PRIORITY_WINDOW_US 50000
#define RESTART_QUIET_US 2000000
#define RESTART_CONFIRM_US 1000000

uint16_t crc16_ccitt(const uint8_t *data, size_t len)
{
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (int j = 0; j < 8; ++j)
            crc = (uint16_t)((crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1);
    }
    return crc;
}

static uint16_t read_u16(const uint8_t *data)
{
    return (uint16_t)data[0] | (uint16_t)data[1] << 8;
}

bool packet_parse(const uint8_t *data, size_t len, tracking_packet_v2_t *out)
{
    if (!data || !out || len != PROTO_PACKET_SIZE || data[0] != PROTO_HEADER_V2)
        return false;
    uint16_t crc = crc16_ccitt(data + 1, PROTO_PACKET_SIZE - 3);
    if (crc != read_u16(data + PROTO_PACKET_SIZE - 2)) return false;
    out->header = data[0];
    out->sequence = read_u16(data + 1);
    out->timestamp_ms = (uint32_t)read_u16(data + 3) |
                        (uint32_t)read_u16(data + 5) << 16;
    out->pan = (int16_t)read_u16(data + 7);
    out->tilt = (int16_t)read_u16(data + 9);
    out->pan_vel = (int16_t)read_u16(data + 11);
    out->tilt_vel = (int16_t)read_u16(data + 13);
    out->confidence = data[15];
    out->state = data[16];
    out->quality = data[17];
    out->latency = data[18];
    out->checksum = crc;
    return true;
}

bool cal_packet_parse(const uint8_t *data, size_t len, cal_packet_t *out)
{
    if (!data || !out || len != CAL_PACKET_SIZE || data[0] != CAL_HEADER) return false;
    uint16_t crc = crc16_ccitt(data + 1, CAL_PACKET_SIZE - 3);
    if (crc != read_u16(data + CAL_PACKET_SIZE - 2)) return false;
    out->header = data[0];
    out->command = data[1];
    out->pan_cd = (int16_t)read_u16(data + 2);
    out->tilt_cd = (int16_t)read_u16(data + 4);
    out->reserved = read_u16(data + 6);
    out->checksum = crc;
    return true;
}

static void stream_consume(protocol_stream_t *stream, size_t count)
{
    stream->used -= count;
    memmove(stream->data, stream->data + count, stream->used);
}

void protocol_stream_feed(protocol_stream_t *stream, uint8_t byte,
                          protocol_frame_handler_t handler, void *context)
{
    _Static_assert(CAL_PACKET_SIZE <= PROTO_PACKET_SIZE, "USB buffer must fit both frames");
    /* Normally the previous call drained every complete frame. Bound the append
     * even if a caller provides an invalid/full state. */
    if (stream->used >= sizeof(stream->data)) stream->used = 0;
    stream->data[stream->used++] = byte;
    while (stream->used) {
        uint8_t header = stream->data[0];
        if (header != PROTO_HEADER_V2 && header != CAL_HEADER) {
            stream_consume(stream, 1);
            continue;
        }
        size_t expected = header == CAL_HEADER ? CAL_PACKET_SIZE : PROTO_PACKET_SIZE;
        if (stream->used < expected) return;
        protocol_frame_t frame;
        bool valid = header == CAL_HEADER ?
            cal_packet_parse(stream->data, expected, &frame.calibration) :
            packet_parse(stream->data, expected, &frame.tracking);
        if (valid) {
            if (handler) handler(&frame, context);
            stream_consume(stream, expected);
        } else {
            stream_consume(stream, 1);
        }
    }
}

static float clamp_cd(int16_t value, int16_t lo, int16_t hi)
{
    if (value < lo) value = lo;
    if (value > hi) value = hi;
    return value / 100.0f;
}

void packet_to_command(const tracking_packet_v2_t *pkt, tracking_command_t *cmd,
                       int64_t received_at_us)
{
    cmd->pan_deg = clamp_cd(pkt->pan, -11000, 11000);
    cmd->tilt_deg = clamp_cd(pkt->tilt, -11000, 11000);
    cmd->pan_vel_dps = clamp_cd(pkt->pan_vel, -30000, 30000);
    cmd->tilt_vel_dps = clamp_cd(pkt->tilt_vel, -30000, 30000);
    cmd->sequence = pkt->sequence;
    cmd->state = pkt->state;
    cmd->confidence = pkt->confidence;
    cmd->quality = pkt->quality;
    cmd->latency_ms = pkt->latency;
    cmd->received_at_us = received_at_us;
}

static bool sequence_forward(uint16_t next, uint16_t previous)
{
    uint16_t delta = (uint16_t)(next - previous);
    return delta != 0 && delta < 0x8000;
}

static bool timestamp_forward(uint32_t next, uint32_t previous, bool allow_equal)
{
    uint32_t delta = next - previous;
    return delta < UINT32_C(0x80000000) && (allow_equal || delta != 0);
}

bool protocol_receiver_accept(protocol_receiver_t *receiver,
                              const tracking_packet_v2_t *pkt,
                              int channel, int64_t now_us)
{
    if ((channel != CHANNEL_USB && channel != CHANNEL_WIFI) || now_us < 0 ||
        (receiver->seen && now_us < receiver->last_seen_us)) return false;
    bool quiet = receiver->seen && now_us - receiver->last_seen_us > RESTART_QUIET_US;
    if (channel == CHANNEL_WIFI && receiver->usb_seen &&
        now_us - receiver->usb_accepted_at_us < USB_PRIORITY_WINDOW_US) return false;

    bool forward = !receiver->valid ||
        (sequence_forward(pkt->sequence, receiver->sequence) &&
         timestamp_forward(pkt->timestamp_ms, receiver->timestamp_ms, true));
    if (!forward) {
        /* An exact retransmission of the last accepted packet is never a restart. */
        if (pkt->sequence == receiver->sequence && pkt->timestamp_ms == receiver->timestamp_ms)
            return false;
        if (receiver->restart_pending &&
            now_us - receiver->restart_started_us <= RESTART_CONFIRM_US &&
            sequence_forward(pkt->sequence, receiver->restart_sequence) &&
            timestamp_forward(pkt->timestamp_ms, receiver->restart_timestamp_ms, true)) {
            forward = true;
        } else if (quiet) {
            receiver->restart_pending = true;
            receiver->restart_sequence = pkt->sequence;
            receiver->restart_timestamp_ms = pkt->timestamp_ms;
            receiver->restart_started_us = now_us;
            receiver->seen = true;
            receiver->last_seen_us = now_us;
        }
    }
    if (!forward) return false;
    receiver->seen = true;
    receiver->last_seen_us = now_us;
    receiver->valid = true;
    receiver->restart_pending = false;
    receiver->sequence = pkt->sequence;
    receiver->timestamp_ms = pkt->timestamp_ms;
    receiver->received_at_us = now_us;
    if (channel == CHANNEL_USB) {
        receiver->usb_seen = true;
        receiver->usb_accepted_at_us = now_us;
    }
    return true;
}
