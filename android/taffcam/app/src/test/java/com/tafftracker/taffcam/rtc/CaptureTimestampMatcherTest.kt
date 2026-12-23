package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptureTimestampMatcherTest {

    private fun sample(
        seq: ULong,
        sensorNs: Long,
        exposureNs: Long? = 8_000_000L,
        iso: Int? = 200,
        timebase: SensorTimebase = SensorTimebase.REALTIME
    ) = CaptureTimingSample(
        captureSeq = seq,
        sensorTimestampNs = sensorNs,
        exposureNs = exposureNs,
        iso = iso,
        focusDiopters = 1.5f,
        timebase = timebase
    )

    @Test
    fun matchesWithinToleranceAndComputesFirstRowMidpointWithRollingShutterFlag() {
        val matcher = CaptureTimestampMatcher(capacity = 8, toleranceNs = 1_000L)
        matcher.recordCapture(sample(10uL, 100_000_000_400L, exposureNs = 8_000_000L))
        matcher.recordCapture(sample(11uL, 100_016_666_700L, exposureNs = 4_000_000L))

        // MediaCodec presentationTimeUs * 1000 truncates sub-microsecond digits.
        val match1 = matcher.matchEncoderPts(100_000_000_000L) as TimestampMatch.Matched
        assertEquals(10uL, match1.sample.captureSeq)
        assertEquals(400L, match1.deltaNs)
        assertEquals(100_004_000_400L, match1.midpointNs)
        assertTrue(match1.rollingShutterUncertain)
        assertTrue(match1.isHostMappable)

        val match2 = matcher.matchEncoderPtsUs(100_016_666L) as TimestampMatch.Matched
        assertEquals(11uL, match2.sample.captureSeq)
        assertEquals(100_018_666_700L, match2.midpointNs)
    }

    @Test
    fun missingMatchNeverFallsBackToLatestExposure() {
        val matcher = CaptureTimestampMatcher(capacity = 8, toleranceNs = 1_000L)
        matcher.recordCapture(sample(1uL, 50_000_000_000L, exposureNs = 10_000_000L))
        matcher.recordCapture(sample(2uL, 50_016_666_000L, exposureNs = 2_000_000L))

        val miss = matcher.matchEncoderPts(50_033_333_000L) as TimestampMatch.Unknown
        assertEquals(MatchFailureReason.NOT_FOUND, miss.reason)

        val beyondTolerance = matcher.matchEncoderPts(50_000_001_001L) as TimestampMatch.Unknown
        assertEquals(MatchFailureReason.NOT_FOUND, beyondTolerance.reason)
    }

    @Test
    fun ambiguousCapturesWithinToleranceAreMarkedUnknown() {
        val matcher = CaptureTimestampMatcher(capacity = 8, toleranceNs = 1_000L)
        matcher.recordCapture(sample(1uL, 10_000_000_100L, exposureNs = 5_000_000L))
        matcher.recordCapture(sample(2uL, 10_000_000_600L, exposureNs = 9_000_000L))

        val amb = matcher.matchEncoderPts(10_000_000_000L) as TimestampMatch.Unknown
        assertEquals(MatchFailureReason.AMBIGUOUS, amb.reason)
    }

    @Test
    fun duplicateEncoderPtsCannotReuseAlreadyMatchedCapture() {
        val matcher = CaptureTimestampMatcher(capacity = 8, toleranceNs = 1_000L)
        matcher.recordCapture(sample(1uL, 20_000_000_000L, exposureNs = 4_000_000L))

        assertTrue(matcher.matchEncoderPts(20_000_000_000L) is TimestampMatch.Matched)
        val reuse = matcher.matchEncoderPts(20_000_000_000L) as TimestampMatch.Unknown
        assertEquals(MatchFailureReason.AMBIGUOUS, reuse.reason)
    }

    @Test
    fun boundedCapacityEvictsOldestEntriesAndResetClearsState() {
        val matcher = CaptureTimestampMatcher(capacity = 2, toleranceNs = 500L)
        matcher.recordCapture(sample(1uL, 1_000_000L))
        matcher.recordCapture(sample(2uL, 2_000_000L))
        matcher.recordCapture(sample(3uL, 3_000_000L))

        assertEquals(
            MatchFailureReason.NOT_FOUND,
            (matcher.matchEncoderPts(1_000_000L) as TimestampMatch.Unknown).reason
        )
        assertTrue(matcher.matchEncoderPts(2_000_000L) is TimestampMatch.Matched)
        assertTrue(matcher.matchEncoderPts(3_000_000L) is TimestampMatch.Matched)

        matcher.reset()
        assertEquals(
            MatchFailureReason.NOT_FOUND,
            (matcher.matchEncoderPts(3_000_000L) as TimestampMatch.Unknown).reason
        )
    }

    @Test
    fun unknownExposureYieldsNullMidpointAndUnknownTimebaseIsNotHostMappable() {
        val matcher = CaptureTimestampMatcher(capacity = 4, toleranceNs = 1_000L)
        matcher.recordCapture(sample(5uL, 40_000_000L, exposureNs = 0L, timebase = SensorTimebase.UNKNOWN))
        val matched = matcher.matchEncoderPts(40_000_000L) as TimestampMatch.Matched
        assertNull(matched.sample.exposureNs)
        assertNull(matched.midpointNs)
        assertFalse(matched.isHostMappable)
        assertTrue(matched.rollingShutterUncertain)
    }

    @Test
    fun negativeOrOverflowPtsReturnsInvalidPts() {
        val matcher = CaptureTimestampMatcher()
        assertEquals(
            MatchFailureReason.INVALID_PTS,
            (matcher.matchEncoderPts(-1L) as TimestampMatch.Unknown).reason
        )
        assertEquals(
            MatchFailureReason.INVALID_PTS,
            (matcher.matchEncoderPtsUs(Long.MAX_VALUE) as TimestampMatch.Unknown).reason
        )
    }
}
