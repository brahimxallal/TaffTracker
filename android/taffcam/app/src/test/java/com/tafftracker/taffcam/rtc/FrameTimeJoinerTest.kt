package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FrameTimeJoinerTest {
    private val reports = mutableListOf<String>()

    /** Picture [n] of a 60 fps stream. [uptimeNs] is the base in which the camera service stamps encoder input. */
    private fun uptimeNs(n: Int) = 5_000_000_000_123L + n * PERIOD_NS

    private inner class Stream(
        val sleptNs: Long,
        timebase: SensorTimebase = SensorTimebase.REALTIME,
        measuredSleptNs: Long = sleptNs,
        val converts: Boolean = true
    ) {
        val joiner = FrameTimeJoiner(timebase, measuredSleptNs) { reports += it }

        fun sensorNs(n: Int) = uptimeNs(n) + sleptNs
        fun capture(n: Int) = joiner.onCapture(n.toULong(), sensorNs(n), 8_000_000L)
        fun encoded(n: Int) =
            joiner.onEncoded(n * PERIOD_NS, (if (converts) uptimeNs(n) else sensorNs(n)) / 1_000L, encoderOutputNs(n))
        fun rtp(n: Int) = joiner.onRtpMapped(n * PERIOD_NS, SSRC, rtpTimestamp(n))
        fun encoderOutputNs(n: Int) = sensorNs(n) + 20_000_000L
        fun rtpTimestamp(n: Int) = n * 1_500L

        /** What is sent to the PC: the camera's own time, never the converted one. */
        fun expected(n: Int, timebase: SensorTimebase = SensorTimebase.REALTIME) = FrameTime(
            ssrc = SSRC,
            rtpTimestamp = rtpTimestamp(n),
            captureSeq = n.toULong(),
            sensorNs = sensorNs(n),
            exposureNs = 8_000_000L,
            encoderOutputNs = encoderOutputNs(n),
            timebase = timebase
        )
    }

    @Test
    fun clocksHoursApartAreJoinedAfterConversion() {
        val stream = Stream(sleptNs = SEVEN_HOURS_NS, measuredSleptNs = SEVEN_HOURS_NS + 40_000L)
        for (n in 0 until 5) {
            assertNull(stream.capture(n))
            assertNull(stream.encoded(n))
            assertEquals(stream.expected(n), stream.rtp(n))
        }
        assertEquals(listOf("capture times: matched after clock conversion"), reports)
    }

    @Test
    fun equalClocksNeedNoConversion() {
        val stream = Stream(sleptNs = 0L, measuredSleptNs = 700L)
        stream.capture(0)
        stream.encoded(0)
        assertEquals(stream.expected(0), stream.rtp(0))
        assertEquals(listOf("capture times: matched"), reports)
    }

    @Test
    fun vendorThatDoesNotConvertIsMatchedByTheRawTime() {
        val stream = Stream(sleptNs = SEVEN_HOURS_NS, converts = false)
        stream.capture(0)
        stream.encoded(0)
        assertEquals(stream.expected(0), stream.rtp(0))
        assertEquals(listOf("capture times: matched"), reports)
    }

    @Test
    fun unknownTimebaseIsNeverConverted() {
        val raw = Stream(sleptNs = SEVEN_HOURS_NS, timebase = SensorTimebase.UNKNOWN, converts = false)
        raw.capture(0)
        raw.encoded(0)
        assertEquals(raw.expected(0, SensorTimebase.UNKNOWN), raw.rtp(0))

        val shifted = Stream(sleptNs = SEVEN_HOURS_NS, timebase = SensorTimebase.UNKNOWN)
        shifted.capture(0)
        shifted.encoded(0)
        assertNull(shifted.rtp(0))
    }

    @Test
    fun everyOrderOfTheThreeInputsGivesOneFrameTimeWithTheLastOne() {
        val inputs = listOf<Stream.(Int) -> FrameTime?>({ capture(it) }, { encoded(it) }, { rtp(it) })
        val orders = inputs.flatMap { a -> (inputs - a).flatMap { b -> (inputs - a - b).map { c -> listOf(a, b, c) } } }
        assertEquals(6, orders.size)
        for (order in orders) {
            val stream = Stream(sleptNs = SEVEN_HOURS_NS)
            assertNull(order[0](stream, 0))
            assertNull(order[1](stream, 0))
            assertEquals(stream.expected(0), order[2](stream, 0))
        }
    }

    @Test
    fun lateResultsJoinTheirOwnPictureAt240Fps() {
        val joiner = FrameTimeJoiner(SensorTimebase.REALTIME, SEVEN_HOURS_NS) { reports += it }
        val periodNs = 1_000_000_000L / 240
        val joined = mutableListOf<FrameTime>()
        for (n in 0 until 200) {
            val uptime = 9_000_000_000L + n * periodNs
            joiner.onEncoded(n * periodNs, uptime / 1_000L, SEVEN_HOURS_NS + uptime)?.let { joined += it }
            joiner.onRtpMapped(n * periodNs, SSRC, n.toLong())?.let { joined += it }
            // Three pictures late.
            if (n >= 3) {
                val sensorNs = uptime - 3 * periodNs + SEVEN_HOURS_NS
                joiner.onCapture((n - 3).toULong(), sensorNs, 1_000_000L)?.let { joined += it }
            }
        }
        assertEquals((0L until 197L).toList(), joined.map { it.rtpTimestamp })
        assertTrue(joined.all { it.captureSeq == it.rtpTimestamp.toULong() })
    }

    @Test
    fun missingResultsStayUnknownAndAreForgotten() {
        val stream = Stream(sleptNs = SEVEN_HOURS_NS)
        for (n in 0 until 500) {
            assertNull(stream.encoded(n))
            assertNull(stream.rtp(n))
        }
        assertNull("a result that is far too late", stream.capture(3))
        assertEquals("a recent one still counts", stream.expected(498), stream.capture(498))
        assertNull(stream.capture(500))
        assertNull(stream.encoded(500))
        assertEquals(stream.expected(500), stream.rtp(500))
    }

    @Test
    fun duplicatesNeverGiveASecondFrameTime() {
        val stream = Stream(sleptNs = SEVEN_HOURS_NS)
        val waiting = Stream(sleptNs = SEVEN_HOURS_NS)
        repeat(2) {
            assertNull(stream.capture(it))
            assertNull(waiting.encoded(0))
            assertNull(waiting.rtp(0))
        }
        assertNull(stream.encoded(0))
        assertNull(stream.encoded(0))
        assertEquals(stream.expected(0), stream.rtp(0))
        assertNull(stream.rtp(0))
        assertNull(stream.encoded(0))
        assertNull(stream.capture(0))

        assertEquals(waiting.expected(0), waiting.capture(0))
        assertNull(waiting.capture(0))
        // The next picture is not disturbed.
        assertNull(stream.encoded(1))
        assertEquals(stream.expected(1), stream.rtp(1))
    }

    @Test
    fun nothingOfTheOldModeIsJoinedWithTheNewOne() {
        val old = Stream(sleptNs = SEVEN_HOURS_NS)
        old.capture(0)
        old.encoded(0)
        old.capture(1)
        val new = Stream(sleptNs = SEVEN_HOURS_NS)
        // RTP packets of the old pictures and a new picture whose capture belongs to the old mode.
        assertNull(new.rtp(0))
        assertNull(new.encoded(1))
        assertNull(new.rtp(1))
        new.capture(2)
        new.encoded(2)
        assertEquals(new.expected(2), new.rtp(2))
    }

    @Test
    fun missingCaptureTimesAreReportedOnceAfterTwoSeconds() {
        val stream = Stream(sleptNs = SEVEN_HOURS_NS)
        for (n in 0 until 120) stream.encoded(n)
        assertEquals(emptyList<String>(), reports)
        for (n in 120 until 600) stream.encoded(n)
        assertEquals(listOf("capture times: not found, frame ages stay unknown"), reports)
        stream.capture(599)
        assertEquals(1, reports.size)
    }

    @Test
    fun clockOffsetUsesTheTightestPairOfReads() {
        // The second round is the only one without a pause between the reads.
        val from = ArrayDeque(listOf(0L, 9_000_000L, 10_000_000L, 10_000_200L, 11_000_000L, 19_000_000L, 20L, 30_000_000L, 40L, 40_000_000L))
        var now = 0L
        val offset = clockOffsetNs(from = { from.removeFirst().also { now = it } }, to = { now + 100L + SEVEN_HOURS_NS })
        assertEquals(SEVEN_HOURS_NS, offset)
    }

    private companion object {
        const val PERIOD_NS = 16_666_667L
        const val SEVEN_HOURS_NS = 7L * 3_600L * 1_000_000_000L
        const val SSRC = 3_000_000_000L
    }
}
