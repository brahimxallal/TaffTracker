#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "config.h"

static int64_t mock_now = 10000000;
#include "protocol.h"
static protocol_receiver_t receiver;
static bool accept_packet(const tracking_packet_v2_t *pkt, int channel)
{
    int64_t previous_received_us = receiver.received_at_us;
    bool accepted = protocol_receiver_accept(&receiver, pkt, channel, mock_now);
    if (!accepted && receiver.received_at_us != previous_received_us) abort();
    if (accepted && receiver.received_at_us != mock_now) abort();
    return accepted;
}

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

int main(int argc, char **argv)
{
    CHECK(argc >= 2);
    tracking_packet_v2_t pkt = {.sequence = 100, .timestamp_ms = 10000};
    if (!strcmp(argv[1], "vector")) {
        CHECK(argc == 3 && strlen(argv[2]) == PROTO_PACKET_SIZE * 2);
        uint8_t wire[PROTO_PACKET_SIZE + 1];
        for (size_t i = 0; i < PROTO_PACKET_SIZE; ++i) {
            unsigned byte;
            CHECK(sscanf(argv[2] + i * 2, "%2x", &byte) == 1);
            wire[i] = (uint8_t)byte;
        }
        CHECK(packet_parse(wire, PROTO_PACKET_SIZE, &pkt));
        printf("%u %lu %d %d %d %d %u %u %u %u\n", pkt.sequence,
               (unsigned long)pkt.timestamp_ms, pkt.pan, pkt.tilt, pkt.pan_vel,
               pkt.tilt_vel, pkt.confidence, pkt.state, pkt.quality, pkt.latency);
        CHECK(!packet_parse(wire, PROTO_PACKET_SIZE - 1, &pkt));
        wire[7] ^= 1;
        CHECK(!packet_parse(wire, PROTO_PACKET_SIZE, &pkt));
        wire[7] ^= 1;
        wire[0] = 0xBA;
        CHECK(!packet_parse(wire, PROTO_PACKET_SIZE, &pkt));
    } else if (!strcmp(argv[1], "trailing_bytes")) {
        uint8_t wire[PROTO_PACKET_SIZE + 1] = {PROTO_HEADER_V2};
        uint16_t crc = crc16_ccitt(wire + 1, PROTO_PACKET_SIZE - 3);
        wire[19] = crc & 0xff; wire[20] = crc >> 8;
        CHECK(!packet_parse(wire, sizeof(wire), &pkt));
    } else if (!strcmp(argv[1], "duplicates")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        CHECK(!accept_packet(&pkt, 0));
        mock_now += 60000;
        CHECK(!accept_packet(&pkt, 1));
    } else if (!strcmp(argv[1], "reorder")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 10000;
        --pkt.sequence; --pkt.timestamp_ms;
        CHECK(!accept_packet(&pkt, 0));
        pkt.sequence += 2; pkt.timestamp_ms += 2;
        CHECK(accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "rollover")) {
        pkt.sequence = UINT16_MAX; pkt.timestamp_ms = UINT32_MAX;
        CHECK(accept_packet(&pkt, 0));
        mock_now += 10000;
        pkt.sequence = 0; pkt.timestamp_ms = 0;
        CHECK(accept_packet(&pkt, 0));
        mock_now += 10000;
        pkt.sequence = UINT16_MAX; pkt.timestamp_ms = UINT32_MAX;
        CHECK(!accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "timestamp_regression")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        ++pkt.sequence; --pkt.timestamp_ms;
        CHECK(!accept_packet(&pkt, 0));
        pkt.timestamp_ms = 10000;
        CHECK(accept_packet(&pkt, 0));  /* same millisecond is permitted */
    } else if (!strcmp(argv[1], "half_range")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        pkt.sequence += 32768;
        CHECK(!accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "timestamp_half_range")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        ++pkt.sequence;
        pkt.timestamp_ms += UINT32_C(0x80000000);
        CHECK(!accept_packet(&pkt, 0));
        --pkt.timestamp_ms;
        CHECK(accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "independent_rollovers")) {
        pkt.sequence = UINT16_MAX; pkt.timestamp_ms = 10;
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        pkt.sequence = 0; pkt.timestamp_ms = 11;
        CHECK(accept_packet(&pkt, 0));
        /* A large forward timestamp jump below the half range, then wrap. */
        mock_now += 1000;
        pkt.sequence = 1; pkt.timestamp_ms = UINT32_C(0x8000000A);
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        pkt.sequence = 2; pkt.timestamp_ms = UINT32_MAX;
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        pkt.sequence = 3; pkt.timestamp_ms = 0;
        CHECK(accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "channel_failover")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        ++pkt.sequence; ++pkt.timestamp_ms;
        CHECK(!accept_packet(&pkt, 1));
        mock_now += 50000;
        CHECK(accept_packet(&pkt, 1));
        mock_now += 1000;
        CHECK(!accept_packet(&pkt, 1));
        ++pkt.sequence; ++pkt.timestamp_ms;
        CHECK(accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "wifi_bootstrap")) {
        mock_now = 0;
        CHECK(accept_packet(&pkt, 1));
        mock_now += 1000;
        CHECK(!accept_packet(&pkt, 0));
        mock_now += 1000;
        ++pkt.sequence; ++pkt.timestamp_ms;
        CHECK(accept_packet(&pkt, 1));  /* rejected USB duplicates cannot starve UDP */
    } else if (!strcmp(argv[1], "restart")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 2000001;
        pkt.sequence = 50000; pkt.timestamp_ms = 100;
        CHECK(!accept_packet(&pkt, 0));  /* candidate cannot energize outputs */
        mock_now += 5000;
        CHECK(!accept_packet(&pkt, 1));  /* redundant candidate */
        mock_now += 5000;
        ++pkt.sequence; ++pkt.timestamp_ms;
        CHECK(accept_packet(&pkt, 0));
        mock_now += 1000;
        CHECK(!accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "old_stream")) {
        CHECK(accept_packet(&pkt, 0));
        pkt.sequence = 5; pkt.timestamp_ms = 5;
        for (int i = 0; i < 80; ++i) {
            mock_now += 50000;
            CHECK(!accept_packet(&pkt, i % 2));
        }
    } else if (!strcmp(argv[1], "restart_expired")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 2000001;
        pkt.sequence = 5; pkt.timestamp_ms = 5;
        CHECK(!accept_packet(&pkt, 0));
        mock_now += 100001;
        ++pkt.sequence; ++pkt.timestamp_ms;
        CHECK(!accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "repeated_candidates")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 2000001;
        pkt.sequence = 5; pkt.timestamp_ms = 5;
        CHECK(!accept_packet(&pkt, 0));
        for (int i = 0; i < 20; ++i) {
            mock_now += 5000;
            CHECK(!accept_packet(&pkt, i % 2));
        }
        ++mock_now;
        ++pkt.sequence; ++pkt.timestamp_ms;
        CHECK(!accept_packet(&pkt, 0));  /* repeats did not extend confirmation */
    } else if (!strcmp(argv[1], "restart_timestamp_wrap")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 2000001;
        pkt.sequence = 50000; pkt.timestamp_ms = UINT32_MAX;
        CHECK(!accept_packet(&pkt, 0));
        mock_now += 5000;
        ++pkt.sequence; pkt.timestamp_ms = 0;
        CHECK(accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "restart_requires_two_clocks")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 2000001;
        pkt.sequence = 5; pkt.timestamp_ms = 5;
        CHECK(!accept_packet(&pkt, 0));
        mock_now += 1000;
        ++pkt.sequence;
        CHECK(!accept_packet(&pkt, 0));
        mock_now += 1000;
        --pkt.sequence; ++pkt.timestamp_ms;
        CHECK(!accept_packet(&pkt, 0));
        mock_now += 1000;
        ++pkt.sequence;
        CHECK(accept_packet(&pkt, 0));
    } else if (!strcmp(argv[1], "quiet_duplicate_never_restarts")) {
        CHECK(accept_packet(&pkt, 0));
        for (int i = 0; i < 4; ++i) {
            mock_now += 2000001;
            CHECK(!accept_packet(&pkt, i % 2));
        }
    } else if (!strcmp(argv[1], "candidate_crossing")) {
        CHECK(accept_packet(&pkt, 0));
        mock_now += 2000001;
        pkt.sequence = 5; pkt.timestamp_ms = 5;
        CHECK(!accept_packet(&pkt, 0));
        mock_now += 5000;
        pkt.sequence = 101; pkt.timestamp_ms = 10001;
        CHECK(accept_packet(&pkt, 0));  /* resumed original stream wins */
        mock_now += 5000;
        pkt.sequence = 6; pkt.timestamp_ms = 6;
        CHECK(!accept_packet(&pkt, 0));
    } else {
        CHECK(!"unknown scenario");
    }
    return 0;
}
