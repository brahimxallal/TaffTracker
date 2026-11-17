#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "protocol.h"

static unsigned tracking_frames, calibration_frames;
static uint16_t last_sequence;

static void publish_command(const tracking_packet_v2_t *packet, int channel)
{
    (void)channel;
    ++tracking_frames;
    last_sequence = packet->sequence;
}
static void handle_cal_packet(const cal_packet_t *packet)
{
    (void)packet;
    ++calibration_frames;
}

#ifdef LEGACY_USB_STREAM
#include "legacy_usb.inc"
#else
static struct {
    uint8_t before[16];
    protocol_stream_t parser;
    uint8_t after[16];
} guarded;
static void handle_frame(const protocol_frame_t *frame, void *context)
{
    (void)context;
    if (frame->tracking.header == PROTO_HEADER_V2)
        publish_command(&frame->tracking, CHANNEL_USB);
    else
        handle_cal_packet(&frame->calibration);
}
static void feed(uint8_t byte)
{
    protocol_stream_feed(&guarded.parser, byte, handle_frame, NULL);
}
#endif

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

static void reset(void)
{
    memset(&guarded, 0, sizeof(guarded));
    memset(guarded.before, 0xA5, sizeof(guarded.before));
    memset(guarded.after, 0xA5, sizeof(guarded.after));
#ifdef LEGACY_USB_STREAM
    frame_pos = 0;
    frame_header = 0;
    frame_expected = 0;
#endif
    tracking_frames = 0;
    calibration_frames = 0;
}

static bool drive(const uint8_t *data, size_t size)
{
    for (size_t i = 0; i < size; ++i) {
        feed(data[i]);
        for (size_t j = 0; j < sizeof(guarded.after); ++j) {
            if (guarded.before[j] != 0xA5 || guarded.after[j] != 0xA5) {
                fprintf(stderr, "USB stream overwrote guard at input byte %zu\n", i);
                return false;
            }
        }
#ifndef LEGACY_USB_STREAM
        if (guarded.parser.used >= PROTO_PACKET_SIZE) return false;
#endif
    }
    return true;
}

static void make_frame(uint8_t *data, bool calibration, uint16_t sequence)
{
    size_t size = calibration ? CAL_PACKET_SIZE : PROTO_PACKET_SIZE;
    memset(data, 0, size);
    data[0] = calibration ? CAL_HEADER : PROTO_HEADER_V2;
    data[1] = calibration ? CAL_CMD_SET_OFFSETS : (uint8_t)sequence;
    data[2] = calibration ? 0x34 : (uint8_t)(sequence >> 8);
    /* Header-valued payload bytes must not split CRC-valid frames. */
    data[4] = CAL_HEADER;
    data[5] = PROTO_HEADER_V2;
    uint16_t crc = crc16_ccitt(data + 1, size - 3);
    data[size - 2] = crc & 0xff;
    data[size - 1] = crc >> 8;
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    reset();
    uint8_t tracking[PROTO_PACKET_SIZE], calibration[CAL_PACKET_SIZE];
    make_frame(tracking, false, 1234);
    make_frame(calibration, true, 0);
    if (!strcmp(argv[1], "reported_overflow")) {
        uint8_t malformed[23] = {PROTO_HEADER_V2, CAL_HEADER};
        CHECK(drive(malformed, sizeof(malformed)));
        CHECK(tracking_frames == 0 && calibration_frames == 0);
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(tracking_frames == 1 && last_sequence == 1234);
        CHECK(drive(calibration, sizeof(calibration)));
        CHECK(calibration_frames == 1);
    } else if (!strcmp(argv[1], "nested_calibration")) {
        uint8_t malformed[PROTO_PACKET_SIZE] = {PROTO_HEADER_V2};
        memcpy(malformed + 1, calibration, sizeof(calibration));
        CHECK(drive(malformed, sizeof(malformed)));
        CHECK(calibration_frames == 1 && tracking_frames == 0);
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(tracking_frames == 1);
    } else if (!strcmp(argv[1], "header_payloads")) {
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(drive(calibration, sizeof(calibration)));
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(tracking_frames == 2 && calibration_frames == 1);
    } else if (!strcmp(argv[1], "truncated_recovery")) {
        CHECK(drive(tracking, 7));
        CHECK(tracking_frames == 0 && calibration_frames == 0);
        CHECK(drive(calibration, sizeof(calibration)));
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(calibration_frames == 1 && tracking_frames == 1);
    } else if (!strcmp(argv[1], "overlong_recovery")) {
        uint8_t malformed[1000] = {PROTO_HEADER_V2};
        CHECK(drive(malformed, sizeof(malformed)));
        CHECK(tracking_frames == 0 && calibration_frames == 0);
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(tracking_frames == 1);
    } else if (!strcmp(argv[1], "bad_calibration_crc")) {
        uint8_t malformed[CAL_PACKET_SIZE];
        memcpy(malformed, calibration, sizeof(malformed));
        malformed[2] ^= 1;
        CHECK(drive(malformed, sizeof(malformed)));
        CHECK(calibration_frames == 0);
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(drive(calibration, sizeof(calibration)));
        CHECK(tracking_frames == 1 && calibration_frames == 1);
    } else if (!strcmp(argv[1], "repeated_headers")) {
        uint8_t noise[4000];
        for (size_t i = 0; i < sizeof(noise); ++i)
            noise[i] = (i & 1) ? CAL_HEADER : PROTO_HEADER_V2;
        CHECK(drive(noise, sizeof(noise)));
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(drive(calibration, sizeof(calibration)));
        CHECK(tracking_frames == 1 && calibration_frames == 1);
    } else if (!strcmp(argv[1], "log_noise")) {
        const uint8_t noise[] = "ESP32 boot: waiting for USB tracking\r\n";
        CHECK(drive(noise, sizeof(noise)));
        CHECK(drive(tracking, sizeof(tracking)));
        CHECK(drive(noise, sizeof(noise)));
        CHECK(drive(calibration, sizeof(calibration)));
        CHECK(tracking_frames == 1 && calibration_frames == 1);
    } else if (!strcmp(argv[1], "all_chunk_boundaries")) {
        for (size_t split = 1; split < sizeof(tracking); ++split) {
            reset();
            CHECK(drive(tracking, split));
            CHECK(tracking_frames == 0);
            CHECK(drive(tracking + split, sizeof(tracking) - split));
            CHECK(tracking_frames == 1 && calibration_frames == 0);
        }
        for (size_t split = 1; split < sizeof(calibration); ++split) {
            reset();
            CHECK(drive(calibration, split));
            CHECK(calibration_frames == 0);
            CHECK(drive(calibration + split, sizeof(calibration) - split));
            CHECK(calibration_frames == 1 && tracking_frames == 0);
        }
    } else {
        CHECK(!"unknown scenario");
    }
    puts("PASS");
    return 0;
}
