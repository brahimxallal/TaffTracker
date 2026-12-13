package com.tafftracker.taffcam.rtc

import java.util.Base64

/**
 * Pure Kotlin helpers for the Android RTC sender orchestrator (`RtcSessionController`).
 * Contains zero Android framework imports so it runs directly in host JVM tests.
 */

/**
 * Computes the exact FNV-1a 64-bit `geometry_id` used by Rust's
 * `phone_rtc::geometry::StreamGeometry::geometry_id`.
 */
object StreamGeometryId {
    private const val FNV_OFFSET_BASIS: ULong = 0xcbf2_9ce4_8422_2325uL
    private const val FNV_PRIME: ULong = 0x0000_0100_0000_01b3uL

    fun compute(
        lensId: String,
        crop: CropRect,
        size: PixelSize,
        rotation: Rotation,
        mirrored: Boolean,
        streamOrientation: StreamOrientation
    ): ULong {
        var h = FNV_OFFSET_BASIS

        fun writeByte(b: Int) {
            h = (h xor (b.toULong() and 0xFFuL)) * FNV_PRIME
        }

        fun writeU32Le(v: Int) {
            writeByte(v)
            writeByte(v ushr 8)
            writeByte(v ushr 16)
            writeByte(v ushr 24)
        }

        fun writeU16Le(v: Int) {
            writeByte(v)
            writeByte(v ushr 8)
        }

        for (b in lensId.toByteArray(Charsets.UTF_8)) {
            writeByte(b.toInt())
        }
        writeByte(0xFF)
        writeU32Le(crop.x)
        writeU32Le(crop.y)
        writeU32Le(crop.width)
        writeU32Le(crop.height)
        writeU32Le(size.width)
        writeU32Le(size.height)
        writeU16Le(rotation.degrees)
        writeByte(if (mirrored) 1 else 0)
        writeByte(
            when (streamOrientation) {
                StreamOrientation.UPRIGHT -> 0
                StreamOrientation.SENSOR -> 1
            }
        )
        return h
    }
}

/**
 * Converts a [QueuedPicture] (Annex B or big-endian AVCC length-prefixed) into
 * self-contained Annex B byte-stream format expected by GStreamer `appsrc`.
 * On IDR pictures without inline SPS/PPS, prepends cached parameter sets.
 */
object AnnexBFormatter {
    private val START_CODE_4 = byteArrayOf(0, 0, 0, 1)

    fun format(picture: QueuedPicture, lengthPrefixBytes: Int = 4): ByteArray? {
        val body = when (picture.framing) {
            H264Framing.ANNEX_B -> picture.data
            H264Framing.LENGTH_PREFIXED -> lengthPrefixedToAnnexB(picture.data, lengthPrefixBytes) ?: return null
            H264Framing.UNKNOWN -> return null
        }
        if (body.isEmpty()) return null

        val needsPrefix = picture.isIdr && !picture.hasInlineParameterSets
        if (!needsPrefix) {
            return body
        }
        val sps = picture.sps
        val pps = picture.pps
        if (sps == null || sps.isEmpty() || pps == null || pps.isEmpty()) {
            return null
        }

        val totalSize = START_CODE_4.size + sps.size + START_CODE_4.size + pps.size + body.size
        val out = ByteArray(totalSize)
        var pos = 0
        START_CODE_4.copyInto(out, pos); pos += START_CODE_4.size
        sps.copyInto(out, pos); pos += sps.size
        START_CODE_4.copyInto(out, pos); pos += START_CODE_4.size
        pps.copyInto(out, pos); pos += pps.size
        body.copyInto(out, pos)
        return out
    }

    private fun lengthPrefixedToAnnexB(data: ByteArray, lengthPrefixBytes: Int): ByteArray? {
        if (lengthPrefixBytes !in listOf(1, 2, 4) || data.isEmpty()) return null
        // Pass 1: validate framing and compute exact output length.
        var pos = 0
        var total = 0
        var count = 0
        while (pos < data.size) {
            if (pos + lengthPrefixBytes > data.size) return null
            var len = 0L
            for (b in 0 until lengthPrefixBytes) {
                len = (len shl 8) or (data[pos + b].toLong() and 0xFFL)
            }
            pos += lengthPrefixBytes
            if (len <= 0L || len > (data.size - pos).toLong()) return null
            total += START_CODE_4.size + len.toInt()
            pos += len.toInt()
            count++
        }
        if (count == 0) return null

        // Pass 2: emit 4-byte Annex B start code before each NAL unit.
        val out = ByteArray(total)
        pos = 0
        var dst = 0
        while (pos < data.size) {
            var len = 0
            for (b in 0 until lengthPrefixBytes) {
                len = (len shl 8) or (data[pos + b].toInt() and 0xFF)
            }
            pos += lengthPrefixBytes
            START_CODE_4.copyInto(out, dst)
            dst += START_CODE_4.size
            data.copyInto(out, dst, pos, pos + len)
            dst += len
            pos += len
        }
        return out
    }
}

/**
 * Outbound candidate filter keeping WebRTC ICE traffic strictly direct UDP over IPv4 host
 * candidates. Never allows srflx/prflx/relay, TCP, IPv6, mDNS, loopback, multicast,
 * unspecified, or broadcast addresses to leave the phone over signalling.
 */
object LocalIceFilter {
    fun isAllowedHostUdpIpv4(rawLine: String, allowLoopback: Boolean = false): Boolean {
        if (rawLine.isEmpty() || rawLine.toByteArray(Charsets.UTF_8).size > RtcProtocol.MAX_CANDIDATE_BYTES) {
            return false
        }
        // libnice splits the original line at single spaces, so nothing else may look like a separator here.
        if (rawLine.any { it != ' ' && (it.isWhitespace() || it.isISOControl()) }) return false
        val line = rawLine.removePrefix("a=")
        if (!line.startsWith("candidate:")) return false
        val fields = line.removePrefix("candidate:").split(' ')
        if (fields.size < 8) return false
        if (fields[6] != "typ" || fields[7] != "host") return false
        if (!fields[2].equals("udp", ignoreCase = true)) return false
        val component = fields[1].toLongOrNull() ?: return false
        if (component <= 0L || component > 0xFFFF_FFFFL) return false
        val priority = fields[3].toLongOrNull() ?: return false
        if (priority < 0L || priority > 0xFFFF_FFFFL) return false
        val port = fields[5].toIntOrNull() ?: return false
        if (port !in 1..65535) return false

        val ipParts = fields[4].split('.')
        if (ipParts.size != 4) return false
        val octets = IntArray(4)
        for (i in 0..3) {
            val p = ipParts[i]
            if (p.isEmpty() || p.length > 3 || (p.length > 1 && p[0] == '0')) return false
            if (!p.all { it in '0'..'9' }) return false
            val v = p.toIntOrNull() ?: return false
            if (v !in 0..255) return false
            octets[i] = v
        }
        val b0 = octets[0]
        if (b0 == 0 && octets[1] == 0 && octets[2] == 0 && octets[3] == 0) return false
        if (b0 == 255 && octets[1] == 255 && octets[2] == 255 && octets[3] == 255) return false
        if (b0 in 224..239) return false
        if (b0 == 127 && !allowLoopback) return false
        return true
    }
}

/**
 * Ties the media connection to the PC of the pinned signalling connection: the DTLS certificate of
 * the peer must be the one whose fingerprint the SDP answer names.
 */
object PeerCertificate {
    private const val FINGERPRINT_LINE = "a=fingerprint:sha-256"
    private val SHA256_VALUE = Regex("(?:[0-9a-f]{2}:){31}[0-9a-f]{2}")

    /** False too if either side is missing or malformed, or if the answer names several certificates. */
    fun isAnnounced(answerSdp: String, certificatePem: String): Boolean {
        val announced = answerSdp.lineSequence()
            .filter { it.startsWith(FINGERPRINT_LINE, ignoreCase = true) }
            .map { it.drop(FINGERPRINT_LINE.length).trim().lowercase() }
            .toSet()
            .singleOrNull()
        if (announced == null || !SHA256_VALUE.matches(announced)) return false
        val body = certificatePem.substringAfter("-----BEGIN CERTIFICATE-----", "")
            .substringBefore("-----END CERTIFICATE-----", "")
        val der = try {
            Base64.getMimeDecoder().decode(body)
        } catch (_: IllegalArgumentException) {
            return false
        }
        return CertificatePin.verify(der, announced.split(':').map { it.toInt(16).toByte() }.toByteArray())
    }
}

/**
 * Mode selection preference persisted locally for the Android sender UI.
 */
enum class RtcModePreference(val label: String) {
    AUTO("Auto"),
    PREFER_720P("Prefer 720p")
}

/**
 * Immutable redacted status snapshot rendered in `MainActivity`.
 * Never includes IPs, endpoints, tokens, cert pins, SDP, or ICE candidates.
 */
data class RtcStatusSnapshot(
    val state: String,
    val paired: Boolean,
    val lensId: String? = null,
    val width: Int = 0,
    val height: Int = 0,
    val requestedFps: Int = 0,
    val aeFpsMin: Int = 0,
    val aeFpsMax: Int = 0,
    val deliveredFps: Double = 0.0,
    val encoderLabel: String? = null,
    val hardwareEncoder: Boolean? = null,
    val timebaseRealtime: Boolean? = null,
    val bitrateBps: Long = 0L,
    val lastReason: String? = null
) {
    fun formatSummary(): String = buildString {
        append("RTC: ").append(state)
        append(" | paired=").append(if (paired) "yes" else "no")
        if (!lensId.isNullOrEmpty()) {
            append(" | lens=").append(lensId)
        }
        if (width > 0 && height > 0) {
            append(" | ").append(width).append('x').append(height)
            append(" req=").append(requestedFps).append("fps")
            if (aeFpsMax > 0) {
                append(" ae=").append(aeFpsMin).append('-').append(aeFpsMax)
            }
            append(" tx=").append(String.format(java.util.Locale.ROOT, "%.1f", deliveredFps)).append("fps")
        }
        if (hardwareEncoder != null) {
            append(" | enc=").append(if (hardwareEncoder) "HW" else "SW")
        }
        if (timebaseRealtime != null) {
            append(" | clock=").append(if (timebaseRealtime) "REALTIME" else "UNKNOWN")
        }
        if (bitrateBps > 0L) {
            append(" | ").append(bitrateBps / 1_000L).append("kbps")
        }
        if (!lastReason.isNullOrEmpty()) {
            append(" | ").append(RtcProtocol.redactErrorText(lastReason))
        }
    }

    override fun toString(): String = formatSummary()
}
