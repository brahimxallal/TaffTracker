package com.tafftracker.taffcam.rtc

import kotlin.math.abs

/**
 * Joins the three parts of a picture's `frame_time`: capture result, encoder output and RTP timestamp.
 * They arrive in any order and on several threads; the last one returns the [FrameTime]. One instance
 * serves one stream, so nothing of an old mode can be joined with the next one.
 *
 * With a REALTIME [timebase] a capture result counts the time the phone has slept ([sleptNs]), while the
 * camera service normally stamps the encoder's input without it.
 */
class FrameTimeJoiner(
    private val timebase: SensorTimebase,
    private val sleptNs: Long,
    private val report: (String) -> Unit
) {
    private class Encoded(val ptsUs: Long, val outputNs: Long)
    private class Rtp(val ssrc: Long, val timestamp: Long)
    private class Picture {
        var encoded: Encoded? = null
        var capture: CaptureTimingSample? = null
        var rtp: Rtp? = null
    }

    private val captures = CaptureTimestampMatcher()

    /** By PTS in the media pipeline. Finished pictures stay until they are evicted, which stops duplicates. */
    private val pictures = object : LinkedHashMap<Long, Picture>() {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Long, Picture>?): Boolean = size > MAX_PICTURES
    }
    private var firstOutputNs: Long? = null
    private var reported = false

    @Synchronized
    fun onCapture(captureSeq: ULong, sensorNs: Long, exposureNs: Long): FrameTime? {
        captures.recordCapture(CaptureTimingSample(captureSeq, sensorNs, exposureNs, null, null, timebase))
        val picture = pictures.values.firstOrNull { it.capture == null && findCapture(it) } ?: return null
        return frameTime(picture)
    }

    @Synchronized
    fun onEncoded(mediaPtsNs: Long, encoderPtsUs: Long, outputNs: Long): FrameTime? {
        val picture = pictures.getOrPut(mediaPtsNs, ::Picture)
        if (picture.encoded != null) return null
        picture.encoded = Encoded(encoderPtsUs, outputNs)
        val firstNs = firstOutputNs ?: outputNs.also { firstOutputNs = it }
        if (!findCapture(picture) && outputNs - firstNs >= REPORT_MISSING_AFTER_NS) {
            reportOnce("capture times: not found, frame ages stay unknown")
        }
        return frameTime(picture)
    }

    @Synchronized
    fun onRtpMapped(mediaPtsNs: Long, ssrc: Long, rtpTimestamp: Long): FrameTime? {
        val picture = pictures.getOrPut(mediaPtsNs, ::Picture)
        if (picture.rtp != null) return null
        picture.rtp = Rtp(ssrc, rtpTimestamp)
        return frameTime(picture)
    }

    private fun findCapture(picture: Picture): Boolean {
        val ptsUs = picture.encoded?.ptsUs ?: return false
        var match: TimestampMatch = TimestampMatch.Unknown(MatchFailureReason.NOT_FOUND)
        if (timebase == SensorTimebase.REALTIME) {
            match = captures.matchEncoderPts(ptsUs * 1_000L + sleptNs, CONVERTED_TOLERANCE_NS)
        }
        // Some vendors leave the encoder's timestamps in the sensor's clock.
        if (match == TimestampMatch.Unknown(MatchFailureReason.NOT_FOUND)) match = captures.matchEncoderPtsUs(ptsUs)
        val sample = (match as? TimestampMatch.Matched)?.sample ?: return false
        picture.capture = sample
        val converted = abs(sample.sensorTimestampNs - ptsUs * 1_000L) > CaptureTimestampMatcher.DEFAULT_TOLERANCE_NS
        reportOnce("capture times: matched" + if (converted) " after clock conversion" else "")
        return true
    }

    private fun frameTime(picture: Picture): FrameTime? {
        val encoded = picture.encoded ?: return null
        val capture = picture.capture ?: return null
        val rtp = picture.rtp ?: return null
        return FrameTime(
            ssrc = rtp.ssrc,
            rtpTimestamp = rtp.timestamp,
            captureSeq = capture.captureSeq,
            sensorNs = capture.sensorTimestampNs,
            exposureNs = capture.exposureNs,
            encoderOutputNs = encoded.outputNs,
            timebase = capture.timebase
        )
    }

    private fun reportOnce(text: String) {
        if (reported) return
        reported = true
        report(text)
    }

    private companion object {
        const val MAX_PICTURES = 64
        /** Covers the error of both offset measurements, here and in the camera service. */
        const val CONVERTED_TOLERANCE_NS = 1_000_000L
        const val REPORT_MISSING_AFTER_NS = 2_000_000_000L
    }
}

/**
 * What to add to a time of clock [from] to get the same moment on clock [to]. Of a few tries the one
 * with the least time between the reads counts, because a preempted thread adds its pause.
 */
fun clockOffsetNs(from: () -> Long, to: () -> Long): Long {
    var offsetNs = 0L
    var tightestNs = Long.MAX_VALUE
    repeat(5) {
        val before = from()
        val other = to()
        val spanNs = from() - before
        if (spanNs < tightestNs) {
            tightestNs = spanNs
            offsetNs = other - before - spanNs / 2
        }
    }
    return offsetNs
}
