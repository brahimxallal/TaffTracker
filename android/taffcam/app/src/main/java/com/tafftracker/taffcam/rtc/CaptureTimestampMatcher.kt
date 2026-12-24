package com.tafftracker.taffcam.rtc

import kotlin.math.abs

data class CaptureTimingSample(
    val captureSeq: ULong,
    val sensorTimestampNs: Long,
    val exposureNs: Long?,
    val iso: Int?,
    val focusDiopters: Float?,
    val timebase: SensorTimebase
)

enum class MatchFailureReason {
    INVALID_PTS,
    NOT_FOUND,
    AMBIGUOUS
}

sealed class TimestampMatch {
    data class Matched(
        val sample: CaptureTimingSample,
        val deltaNs: Long,
        /** First-row exposure midpoint (`sensor_ns + exposure_ns / 2`), or null if exposure unknown. */
        val midpointNs: Long?,
        /** True for rolling-shutter sensors whose bottom row exposes later than `midpointNs`. */
        val rollingShutterUncertain: Boolean
    ) : TimestampMatch() {
        val isHostMappable: Boolean
            get() = sample.timebase == SensorTimebase.REALTIME
    }

    data class Unknown(val reason: MatchFailureReason) : TimestampMatch()
}

/**
 * Bounded buffer matching MediaCodec encoder PTS values to their own Camera2
 * capture results by timestamp with configurable rounding tolerance.
 * Missing or ambiguous matches return [TimestampMatch.Unknown] instead of
 * falling back to the latest reported exposure.
 */
class CaptureTimestampMatcher(
    private val capacity: Int = DEFAULT_CAPACITY,
    private val toleranceNs: Long = DEFAULT_TOLERANCE_NS,
    private val globalShutter: Boolean = false
) {
    private class Entry(
        val sample: CaptureTimingSample,
        var matched: Boolean = false
    )

    private val entries = ArrayDeque<Entry>(capacity)

    init {
        require(capacity >= 1) { "capacity must be >= 1" }
        require(toleranceNs >= 0L) { "toleranceNs must be >= 0" }
    }

    @Synchronized
    fun recordCapture(sample: CaptureTimingSample): Boolean {
        if (sample.sensorTimestampNs < 0L) return false
        val normalized = sample.copy(
            exposureNs = sample.exposureNs?.takeIf { it > 0L },
            iso = sample.iso?.takeIf { it > 0 },
            focusDiopters = sample.focusDiopters?.takeIf { it.isFinite() && it >= 0f }
        )
        if (entries.size >= capacity) {
            entries.removeFirst()
        }
        entries.addLast(Entry(normalized))
        return true
    }

    @Synchronized
    fun matchEncoderPtsUs(presentationTimeUs: Long): TimestampMatch {
        if (presentationTimeUs < 0L || presentationTimeUs > Long.MAX_VALUE / 1_000L) {
            return TimestampMatch.Unknown(MatchFailureReason.INVALID_PTS)
        }
        return matchEncoderPts(presentationTimeUs * 1_000L)
    }

    @Synchronized
    fun matchEncoderPts(encoderPtsNs: Long, toleranceNs: Long = this.toleranceNs): TimestampMatch {
        if (encoderPtsNs < 0L) {
            return TimestampMatch.Unknown(MatchFailureReason.INVALID_PTS)
        }
        var candidate: Entry? = null
        var candidateDelta = 0L
        for (entry in entries) {
            val delta = absDiffWithin(entry.sample.sensorTimestampNs, encoderPtsNs, toleranceNs) ?: continue
            if (candidate != null) {
                return TimestampMatch.Unknown(MatchFailureReason.AMBIGUOUS)
            }
            candidate = entry
            candidateDelta = delta
        }
        val winner = candidate ?: return TimestampMatch.Unknown(MatchFailureReason.NOT_FOUND)
        if (winner.matched) {
            // Do not let a duplicate encoder PTS silently reuse an already-claimed capture.
            return TimestampMatch.Unknown(MatchFailureReason.AMBIGUOUS)
        }
        winner.matched = true
        val midpoint = winner.sample.exposureNs?.let { safeMidpoint(winner.sample.sensorTimestampNs, it) }
        return TimestampMatch.Matched(
            sample = winner.sample,
            deltaNs = candidateDelta,
            midpointNs = midpoint,
            rollingShutterUncertain = !globalShutter
        )
    }

    @Synchronized
    fun reset() {
        entries.clear()
    }

    @Synchronized
    fun size(): Int = entries.size

    private fun absDiffWithin(a: Long, b: Long, limit: Long): Long? {
        val diff = if (a >= b) a - b else b - a
        return if (diff in 0L..limit) diff else null
    }

    private fun safeMidpoint(sensorStartNs: Long, exposureNs: Long): Long? {
        val half = exposureNs / 2L
        return if (sensorStartNs <= Long.MAX_VALUE - half) sensorStartNs + half else null
    }

    companion object {
        const val DEFAULT_CAPACITY: Int = 64
        const val DEFAULT_TOLERANCE_NS: Long = 1_000L
    }
}
