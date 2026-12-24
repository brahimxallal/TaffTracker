package com.tafftracker.taffcam.rtc

enum class H264Framing {
    ANNEX_B,
    LENGTH_PREFIXED,
    UNKNOWN
}

data class H264Inspection(
    val valid: Boolean,
    val framing: H264Framing,
    val hasSps: Boolean,
    val hasPps: Boolean,
    val hasIdr: Boolean,
    val hasNonIdrSlice: Boolean,
    val sps: ByteArray?,
    val pps: ByteArray?
)

/**
 * Inspects H.264 access units in either Annex B (3/4-byte start codes) or
 * big-endian length-prefixed (AVCC) framing without throwing on malformed input.
 */
object H264NalInspector {
    private const val NAL_NON_IDR_MIN = 1
    private const val NAL_NON_IDR_MAX = 4
    private const val NAL_IDR = 5
    private const val NAL_SPS = 7
    private const val NAL_PPS = 8

    fun inspect(data: ByteArray, lengthPrefixBytes: Int = 4): H264Inspection {
        if (data.isEmpty()) return invalid()
        if (startsWithAnnexB(data, 0)) {
            return inspectAnnexB(data)
        }
        return inspectLengthPrefixed(data, lengthPrefixBytes)
    }

    private fun startsWithAnnexB(data: ByteArray, offset: Int): Boolean {
        if (offset + 3 <= data.size &&
            data[offset] == 0.toByte() && data[offset + 1] == 0.toByte() && data[offset + 2] == 1.toByte()
        ) return true
        return offset + 4 <= data.size &&
            data[offset] == 0.toByte() && data[offset + 1] == 0.toByte() &&
            data[offset + 2] == 0.toByte() && data[offset + 3] == 1.toByte()
    }

    private fun findStartCode(data: ByteArray, from: Int): Pair<Int, Int>? {
        var i = from
        while (i + 3 <= data.size) {
            if (data[i] == 0.toByte() && data[i + 1] == 0.toByte()) {
                if (data[i + 2] == 1.toByte()) return i to 3
                if (i + 4 <= data.size && data[i + 2] == 0.toByte() && data[i + 3] == 1.toByte()) {
                    return i to 4
                }
            }
            i++
        }
        return null
    }

    private fun inspectAnnexB(data: ByteArray): H264Inspection {
        var hasSps = false
        var hasPps = false
        var hasIdr = false
        var hasNonIdr = false
        var sps: ByteArray? = null
        var pps: ByteArray? = null
        var nalCount = 0

        var first = findStartCode(data, 0) ?: return invalid()
        while (true) {
            val nalStart = first.first + first.second
            val next = findStartCode(data, nalStart)
            val nalEnd = next?.first ?: data.size
            if (nalEnd > nalStart) {
                nalCount++
                val nalType = data[nalStart].toInt() and 0x1F
                when (nalType) {
                    NAL_SPS -> {
                        hasSps = true
                        sps = data.copyOfRange(nalStart, nalEnd)
                    }
                    NAL_PPS -> {
                        hasPps = true
                        pps = data.copyOfRange(nalStart, nalEnd)
                    }
                    NAL_IDR -> hasIdr = true
                    in NAL_NON_IDR_MIN..NAL_NON_IDR_MAX -> hasNonIdr = true
                }
            }
            first = next ?: break
        }
        if (nalCount == 0) return invalid()
        return H264Inspection(true, H264Framing.ANNEX_B, hasSps, hasPps, hasIdr, hasNonIdr, sps, pps)
    }

    private fun inspectLengthPrefixed(data: ByteArray, lengthPrefixBytes: Int): H264Inspection {
        if (lengthPrefixBytes !in listOf(1, 2, 4)) return invalid()
        var pos = 0
        var hasSps = false
        var hasPps = false
        var hasIdr = false
        var hasNonIdr = false
        var sps: ByteArray? = null
        var pps: ByteArray? = null
        var nalCount = 0

        while (pos < data.size) {
            if (pos + lengthPrefixBytes > data.size) return invalid()
            var length = 0L
            for (b in 0 until lengthPrefixBytes) {
                length = (length shl 8) or (data[pos + b].toLong() and 0xFFL)
            }
            pos += lengthPrefixBytes
            if (length <= 0L || length > (data.size - pos).toLong()) return invalid()
            val nalEnd = pos + length.toInt()
            nalCount++
            val nalType = data[pos].toInt() and 0x1F
            when (nalType) {
                NAL_SPS -> {
                    hasSps = true
                    sps = data.copyOfRange(pos, nalEnd)
                }
                NAL_PPS -> {
                    hasPps = true
                    pps = data.copyOfRange(pos, nalEnd)
                }
                NAL_IDR -> hasIdr = true
                in NAL_NON_IDR_MIN..NAL_NON_IDR_MAX -> hasNonIdr = true
            }
            pos = nalEnd
        }
        if (nalCount == 0) return invalid()
        return H264Inspection(true, H264Framing.LENGTH_PREFIXED, hasSps, hasPps, hasIdr, hasNonIdr, sps, pps)
    }

    private fun invalid() = H264Inspection(
        valid = false,
        framing = H264Framing.UNKNOWN,
        hasSps = false,
        hasPps = false,
        hasIdr = false,
        hasNonIdrSlice = false,
        sps = null,
        pps = null
    )
}

data class EncodedPicture(
    val ptsNs: Long,
    val data: ByteArray,
    val isCodecConfig: Boolean = false
)

data class QueuedPicture(
    val ptsNs: Long,
    val data: ByteArray,
    val framing: H264Framing,
    val isIdr: Boolean,
    val hasInlineParameterSets: Boolean,
    val sps: ByteArray?,
    val pps: ByteArray?
)

sealed class OfferResult {
    data class CodecConfigStored(val hasSps: Boolean, val hasPps: Boolean) : OfferResult()
    data class Accepted(val resumed: Boolean, val hasInlineParameterSets: Boolean) : OfferResult()
    data class DroppedAwaitingIdr(val missingParameterSets: Boolean) : OfferResult()
    data class DroppedInvalid(val reason: String) : OfferResult()
    data class Overflowed(val flushedPictures: Int, val requestSyncFrame: Boolean) : OfferResult()
}

data class HandoffStats(
    val accepted: Long,
    val droppedAwaitingIdr: Long,
    val droppedInvalid: Long,
    val overflowCount: Long,
    val flushedPictures: Long,
    val syncRequestsEmitted: Long,
    val queuedCount: Int,
    val awaitingIdr: Boolean,
    val hasParameterSets: Boolean
)

/**
 * Bounded non-blocking handoff for encoded H.264 access units (default capacity: 2 pictures).
 * Never blocks the camera/encoder callback and never overwrites dependent P-frames.
 * On overflow it flushes the broken chain, emits a sync-frame request, discards frames
 * until a decodable IDR with SPS/PPS arrives, and resumes cleanly.
 */
class EncodedHandoff(
    private val capacity: Int = DEFAULT_CAPACITY,
    private val lengthPrefixBytes: Int = 4
) {
    private val queue = ArrayDeque<QueuedPicture>(capacity)
    private var cachedSps: ByteArray? = null
    private var cachedPps: ByteArray? = null
    private var awaitingIdr: Boolean = true

    private var accepted: Long = 0L
    private var droppedAwaitingIdr: Long = 0L
    private var droppedInvalid: Long = 0L
    private var overflowCount: Long = 0L
    private var flushedPictures: Long = 0L
    private var syncRequestsEmitted: Long = 0L

    init {
        require(capacity >= 1) { "capacity must be >= 1" }
    }

    @Synchronized
    fun offer(picture: EncodedPicture): OfferResult {
        val info = H264NalInspector.inspect(picture.data, lengthPrefixBytes)
        if (!info.valid) {
            droppedInvalid++
            return OfferResult.DroppedInvalid("unparseable H.264 access unit")
        }
        info.sps?.let { cachedSps = it }
        info.pps?.let { cachedPps = it }

        if (picture.isCodecConfig) {
            return OfferResult.CodecConfigStored(hasSps = info.hasSps, hasPps = info.hasPps)
        }
        if (picture.ptsNs < 0L) {
            droppedInvalid++
            return OfferResult.DroppedInvalid("negative PTS")
        }

        val inlinePs = info.hasSps && info.hasPps
        val havePs = cachedSps != null && cachedPps != null

        if (awaitingIdr) {
            if (!info.hasIdr || !havePs) {
                droppedAwaitingIdr++
                return OfferResult.DroppedAwaitingIdr(missingParameterSets = info.hasIdr && !havePs)
            }
            queue.addLast(
                QueuedPicture(
                    ptsNs = picture.ptsNs,
                    data = picture.data,
                    framing = info.framing,
                    isIdr = true,
                    hasInlineParameterSets = inlinePs,
                    sps = cachedSps?.copyOf(),
                    pps = cachedPps?.copyOf()
                )
            )
            awaitingIdr = false
            accepted++
            return OfferResult.Accepted(resumed = true, hasInlineParameterSets = inlinePs)
        }

        if (queue.size >= capacity) {
            val flushed = queue.size
            queue.clear()
            overflowCount++
            flushedPictures += flushed
            droppedAwaitingIdr++
            awaitingIdr = true
            syncRequestsEmitted++
            return OfferResult.Overflowed(flushedPictures = flushed, requestSyncFrame = true)
        }

        queue.addLast(
            QueuedPicture(
                ptsNs = picture.ptsNs,
                data = picture.data,
                framing = info.framing,
                isIdr = info.hasIdr,
                hasInlineParameterSets = inlinePs,
                sps = if (info.hasIdr) cachedSps?.copyOf() else null,
                pps = if (info.hasIdr) cachedPps?.copyOf() else null
            )
        )
        accepted++
        return OfferResult.Accepted(resumed = false, hasInlineParameterSets = inlinePs)
    }

    @Synchronized
    fun poll(): QueuedPicture? = queue.removeFirstOrNull()

    @Synchronized
    fun reset(clearParameterSets: Boolean = true) {
        queue.clear()
        awaitingIdr = true
        if (clearParameterSets) {
            cachedSps = null
            cachedPps = null
        }
    }

    @Synchronized
    fun snapshot(): HandoffStats = HandoffStats(
        accepted = accepted,
        droppedAwaitingIdr = droppedAwaitingIdr,
        droppedInvalid = droppedInvalid,
        overflowCount = overflowCount,
        flushedPictures = flushedPictures,
        syncRequestsEmitted = syncRequestsEmitted,
        queuedCount = queue.size,
        awaitingIdr = awaitingIdr,
        hasParameterSets = cachedSps != null && cachedPps != null
    )

    companion object {
        const val DEFAULT_CAPACITY: Int = 2
    }
}
