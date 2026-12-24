package com.tafftracker.taffcam.rtc

private const val MAX_JSON_DEPTH = 32
private const val MAX_U32 = 0xFFFF_FFFFL

enum class RtcPeer {
    PHONE,
    PC
}

enum class RtcMessageType(val wireName: String) {
    CAPS("caps"),
    SELECT("select"),
    CONFIGURED("configured"),
    OFFER("offer"),
    ANSWER("answer"),
    ICE("ice"),
    STOP("stop"),
    ERROR("error"),
    PING("ping"),
    PONG("pong"),
    FRAME_TIME("frame_time"),
    HEALTH("health"),
    REQUEST_IDR("request_idr");

    fun allowedFrom(from: RtcPeer): Boolean = when (this) {
        ICE, STOP, ERROR -> true
        CAPS, CONFIGURED, OFFER, PONG, FRAME_TIME -> from == RtcPeer.PHONE
        SELECT, ANSWER, PING, HEALTH, REQUEST_IDR -> from == RtcPeer.PC
    }

    companion object {
        fun parse(text: String): RtcMessageType? = entries.firstOrNull { it.wireName == text }
    }
}

enum class Facing(val wireName: String) {
    BACK("back"),
    FRONT("front"),
    EXTERNAL("external"),
    UNKNOWN("unknown");

    companion object {
        fun parse(text: String): Facing = entries.firstOrNull { it.wireName == text } ?: UNKNOWN
    }
}

enum class Rotation(val degrees: Int) {
    R0(0),
    R90(90),
    R180(180),
    R270(270);

    companion object {
        fun fromDegrees(deg: Int): Rotation? = entries.firstOrNull { it.degrees == deg }
    }
}

enum class StreamOrientation(val wireName: String) {
    UPRIGHT("upright"),
    SENSOR("sensor");

    companion object {
        fun parse(text: String): StreamOrientation? = entries.firstOrNull { it.wireName == text }
    }
}

enum class ColorRange(val wireName: String) {
    LIMITED("limited"),
    FULL("full"),
    UNKNOWN("unknown");

    companion object {
        fun parse(text: String): ColorRange = entries.firstOrNull { it.wireName == text } ?: UNKNOWN
    }
}

enum class ColorMatrix(val wireName: String) {
    BT601("bt601"),
    BT709("bt709"),
    UNKNOWN("unknown");

    companion object {
        fun parse(text: String): ColorMatrix = entries.firstOrNull { it.wireName == text } ?: UNKNOWN
    }
}

enum class SensorTimebase(val wireName: String) {
    REALTIME("realtime"),
    UNKNOWN("unknown");

    companion object {
        fun parse(text: String): SensorTimebase = entries.firstOrNull { it.wireName == text } ?: UNKNOWN
    }
}

data class PixelSize(val width: Int, val height: Int)

data class CropRect(val x: Int, val y: Int, val width: Int, val height: Int)

data class FpsRange(val min: Int, val max: Int)

/** SDP text whose [toString] never exposes contents. */
@JvmInline
value class Sdp(val value: String) {
    override fun toString(): String = "Sdp(<${value.utf8Size()} bytes>)"
}

/** ICE candidate text whose [toString] never exposes contents. */
@JvmInline
value class CandidateLine(val value: String) {
    override fun toString(): String = "CandidateLine(<${value.utf8Size()} bytes>)"
}

data class ModeCaps(
    val size: PixelSize,
    val minFrameDurationNs: Long?
)

data class HighSpeedMode(
    val size: PixelSize,
    val fps: FpsRange
)

data class LensCaps(
    val id: String,
    val facing: Facing,
    val activeArray: PixelSize,
    val sensorOrientation: Rotation,
    val physicalSizeMm: Pair<Double, Double>? = null,
    val pixelArray: PixelSize? = null,
    val focalLengthsMm: List<Double> = emptyList(),
    val maxDigitalZoom: Double? = null,
    val aeFpsRanges: List<FpsRange> = emptyList(),
    val modes: List<ModeCaps> = emptyList(),
    val highSpeed: List<HighSpeedMode> = emptyList(),
    val stabilizationOffSupported: Boolean = false,
    val timebase: SensorTimebase
)

data class EncoderSizeCaps(
    val size: PixelSize,
    val maxFps: Double? = null
)

data class EncoderCaps(
    val name: String,
    val hardware: Boolean,
    val lowLatency: Boolean = false,
    val bitrateMinBps: Long,
    val bitrateMaxBps: Long,
    val sizes: List<EncoderSizeCaps> = emptyList()
)

data class PhoneCaps(
    val lenses: List<LensCaps> = emptyList(),
    val encoders: List<EncoderCaps> = emptyList(),
    val capabilityRevision: String
)

data class ModeRequest(
    val lensId: String,
    val size: PixelSize,
    val fps: Int,
    val highSpeed: Boolean = false,
    val bitrateBps: Long
)

data class ConfiguredStream(
    val lensId: String,
    val size: PixelSize,
    val fps: FpsRange,
    val crop: CropRect,
    val rotation: Rotation,
    val mirrored: Boolean,
    val colorRange: ColorRange,
    val colorMatrix: ColorMatrix,
    val encoder: String,
    val geometryId: ULong,
    val streamOrientation: StreamOrientation = StreamOrientation.UPRIGHT
)

data class IceCandidate(
    val candidate: CandidateLine,
    val sdpMid: String? = null,
    val sdpMlineIndex: Int? = null
)

data class FrameTime(
    val ssrc: Long,
    val rtpTimestamp: Long,
    val captureSeq: ULong,
    val sensorNs: Long,
    val exposureNs: Long?,
    val encoderOutputNs: Long,
    val timebase: SensorTimebase
)

data class Health(
    val lostPackets: ULong,
    val jitterNs: Long,
    val decodeQueueAgeNs: Long,
    val deliveredFps: Double
)

sealed class RtcBody(val type: RtcMessageType) {
    data class Caps(val caps: PhoneCaps) : RtcBody(RtcMessageType.CAPS)
    data class Select(val request: ModeRequest) : RtcBody(RtcMessageType.SELECT)
    data class Configured(val stream: ConfiguredStream) : RtcBody(RtcMessageType.CONFIGURED)
    data class Offer(val sdp: Sdp) : RtcBody(RtcMessageType.OFFER)
    data class Answer(val sdp: Sdp) : RtcBody(RtcMessageType.ANSWER)
    data class Ice(val ice: IceCandidate) : RtcBody(RtcMessageType.ICE)
    data class Stop(val reason: String) : RtcBody(RtcMessageType.STOP)
    data class Error(val code: String, val reason: String) : RtcBody(RtcMessageType.ERROR)
    data class Ping(val hostSendNs: Long) : RtcBody(RtcMessageType.PING)
    data class Pong(
        val hostSendNs: Long,
        val phoneReceiveNs: Long,
        val phoneReplyNs: Long
    ) : RtcBody(RtcMessageType.PONG)
    data class FrameTimeBody(val frameTime: FrameTime) : RtcBody(RtcMessageType.FRAME_TIME)
    data class HealthBody(val health: Health) : RtcBody(RtcMessageType.HEALTH)
    data object RequestIdr : RtcBody(RtcMessageType.REQUEST_IDR)
}

data class RtcEnvelope(
    val session: String,
    val generation: ULong,
    val seq: ULong,
    val body: RtcBody
)

/**
 * Redacted protocol errors. Neither [message] nor [toString] echoes SDP,
 * candidate lines, unknown types, or raw field values.
 */
sealed class RtcProtoError(val code: String, val message: String) {
    data class TooLarge(val bytes: Int) : RtcProtoError(
        "too_large",
        "message of $bytes bytes exceeds the ${RtcProtocol.MAX_MESSAGE_BYTES} byte limit"
    )
    data object Malformed : RtcProtoError("malformed", "message is not a valid JSON object")
    data object UnsupportedVersion : RtcProtoError(
        "unsupported_version",
        "unsupported protocol version; this host speaks v${RtcProtocol.PROTOCOL_VERSION}"
    )
    data object UnknownType : RtcProtoError("unknown_type", "unknown message type")
    data class InvalidField(val fieldName: String) : RtcProtoError(
        "invalid_field",
        "field `$fieldName` is missing or invalid"
    )
    data class InvalidBody(val type: RtcMessageType) : RtcProtoError(
        "invalid_body",
        "`${type.wireName}` fields are missing or malformed"
    )
    data class FieldTooLarge(val fieldName: String) : RtcProtoError(
        "field_too_large",
        "field `$fieldName` exceeds its size or length limit"
    )
    data class WrongDirection(val type: RtcMessageType) : RtcProtoError(
        "wrong_direction",
        "`${type.wireName}` is not accepted from this peer"
    )

    fun toErrorBody(): RtcBody.Error = RtcBody.Error(code = code, reason = RtcProtocol.redactErrorText(message))
}

sealed class RtcDecodeResult {
    data class Ok(val envelope: RtcEnvelope) : RtcDecodeResult()
    data class Err(val error: RtcProtoError) : RtcDecodeResult()
}

sealed class RtcEncodeResult {
    data class Ok(val json: String) : RtcEncodeResult()
    data class Err(val error: RtcProtoError) : RtcEncodeResult()
}

object RtcProtocol {
    const val PROTOCOL_VERSION: Long = 1L
    const val MAX_MESSAGE_BYTES: Int = 64 * 1024
    const val MAX_SDP_BYTES: Int = 16 * 1024
    const val MAX_CANDIDATE_BYTES: Int = 512
    const val MAX_MID_BYTES: Int = 32
    const val MAX_SESSION_ID_BYTES: Int = 64
    const val MAX_NAME_BYTES: Int = 128
    const val MAX_CODE_BYTES: Int = 64
    const val MAX_REASON_BYTES: Int = 512
    const val MAX_LIST_LEN: Int = 64

    private val sdpLineRegex = Regex("(?im)^(?:v|o|s|t|m|c|a|b|i|u|e|p|z|k)=[^\\r\\n]*")
    private val inlineSdpRegex = Regex("(?i)\\b(?:v|o|s|t|m|c|a)=\\S+")
    private val candidateRegex = Regex("(?i)candidate:[^\\s,;]*(?:\\s+[^\\s,;]+){0,12}")
    private val fingerprintRegex = Regex("(?i)(?:fingerprint|ice-pwd|ice-ufrag)\\s*[:=]\\s*\\S+")
    private val ipv4Regex = Regex("\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b")
    private val ipv6BracketRegex = Regex("\\[[0-9a-fA-F:]+(?:%[^\\]]+)?\\]")
    private val ipv6Regex = Regex("\\b(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}\\b")
    private val secretTokenRegex = Regex("(?i)\\b(?:typ\\s+(?:host|srflx|prflx|relay)|(?:[0-9a-f]{2}:){2,}[0-9a-f]{2})\\b")

    /**
     * Strips SDP lines, candidate text, fingerprints/ICE credentials, and IP literals,
     * then truncates safely to [MAX_REASON_BYTES] UTF-8 bytes.
     */
    fun redactErrorText(raw: String): String {
        var text = raw.replace(sdpLineRegex, "[redacted-sdp]")
        text = text.replace('\r', ' ').replace('\n', ' ')
        text = text.replace(candidateRegex, "[redacted-candidate]")
        text = text.replace(fingerprintRegex, "[redacted-credential]")
        text = text.replace(inlineSdpRegex, "[redacted-sdp]")
        text = text.replace(ipv6BracketRegex, "[redacted-ip]")
        text = text.replace(ipv6Regex, "[redacted-ip]")
        text = text.replace(ipv4Regex, "[redacted-ip]")
        text = text.replace(secretTokenRegex, "[redacted]")
        text = text.replace(Regex("\\s+"), " ").trim()
        return truncateUtf8(text, MAX_REASON_BYTES)
    }

    fun encode(env: RtcEnvelope): RtcEncodeResult {
        validate(env)?.let { return RtcEncodeResult.Err(it) }
        val fields = linkedMapOf<String, JsonValue>(
            "v" to JsonValue.Num(PROTOCOL_VERSION.toString(), isIntegral = true),
            "type" to JsonValue.Str(env.body.type.wireName),
            "session" to JsonValue.Str(env.session),
            "generation" to JsonValue.Num(env.generation.toString(), isIntegral = true),
            "seq" to JsonValue.Num(env.seq.toString(), isIntegral = true)
        )
        encodeBody(env.body, fields)?.let { return RtcEncodeResult.Err(it) }
        val text = JsonCodec.stringify(JsonValue.Obj(fields))
        val byteLen = text.utf8Size()
        if (byteLen > MAX_MESSAGE_BYTES) {
            return RtcEncodeResult.Err(RtcProtoError.TooLarge(byteLen))
        }
        return RtcEncodeResult.Ok(text)
    }

    fun decode(text: String): RtcDecodeResult {
        val byteLen = text.utf8Size()
        if (byteLen > MAX_MESSAGE_BYTES) {
            return RtcDecodeResult.Err(RtcProtoError.TooLarge(byteLen))
        }
        val root = (JsonCodec.parse(text) as? JsonValue.Obj)
            ?: return RtcDecodeResult.Err(RtcProtoError.Malformed)
        val map = root.entries
        val version = map["v"]?.asStrictULong()
            ?: return RtcDecodeResult.Err(RtcProtoError.InvalidField("v"))
        if (version != PROTOCOL_VERSION.toULong()) {
            return RtcDecodeResult.Err(RtcProtoError.UnsupportedVersion)
        }
        val typeText = map["type"]?.asStr()
            ?: return RtcDecodeResult.Err(RtcProtoError.InvalidField("type"))
        val kind = RtcMessageType.parse(typeText)
            ?: return RtcDecodeResult.Err(RtcProtoError.UnknownType)
        val session = map["session"]?.asStr()
            ?: return RtcDecodeResult.Err(RtcProtoError.InvalidField("session"))
        val generation = map["generation"]?.asStrictULong()
            ?: return RtcDecodeResult.Err(RtcProtoError.InvalidField("generation"))
        val seq = map["seq"]?.asStrictULong()
            ?: return RtcDecodeResult.Err(RtcProtoError.InvalidField("seq"))

        val bodyResult = decodeBody(kind, map)
        if (bodyResult is BodyDecode.Err) {
            return RtcDecodeResult.Err(bodyResult.error)
        }
        val body = (bodyResult as BodyDecode.Ok).body
        val env = RtcEnvelope(session = session, generation = generation, seq = seq, body = body)
        validate(env)?.let { return RtcDecodeResult.Err(it) }
        return RtcDecodeResult.Ok(env)
    }

    fun decodeFrom(text: String, from: RtcPeer): RtcDecodeResult {
        val decoded = decode(text)
        if (decoded is RtcDecodeResult.Ok && !decoded.envelope.body.type.allowedFrom(from)) {
            return RtcDecodeResult.Err(RtcProtoError.WrongDirection(decoded.envelope.body.type))
        }
        return decoded
    }

    private fun validate(env: RtcEnvelope): RtcProtoError? {
        if (env.session.isEmpty()) return RtcProtoError.InvalidField("session")
        checkLen("session", env.session, MAX_SESSION_ID_BYTES)?.let { return it }
        return when (val body = env.body) {
            is RtcBody.Caps -> checkCaps(body.caps)
            is RtcBody.Select -> {
                checkLen("lens_id", body.request.lensId, MAX_NAME_BYTES)
                    ?: checkNonNegativeInt("fps", body.request.fps)
                    ?: checkSize("size", body.request.size)
                    ?: checkU32("bitrate_bps", body.request.bitrateBps)
            }
            is RtcBody.Configured -> {
                val s = body.stream
                checkLen("lens_id", s.lensId, MAX_NAME_BYTES)
                    ?: checkLen("encoder", s.encoder, MAX_NAME_BYTES)
                    ?: checkSize("size", s.size)
                    ?: checkFpsRange("fps", s.fps)
                    ?: checkCrop(s.crop)
            }
            is RtcBody.Offer -> checkLen("sdp", body.sdp.value, MAX_SDP_BYTES)
            is RtcBody.Answer -> checkLen("sdp", body.sdp.value, MAX_SDP_BYTES)
            is RtcBody.Ice -> {
                checkLen("candidate", body.ice.candidate.value, MAX_CANDIDATE_BYTES)
                    ?: body.ice.sdpMid?.let { checkLen("sdp_mid", it, MAX_MID_BYTES) }
                    ?: body.ice.sdpMlineIndex?.let { checkNonNegativeInt("sdp_mline_index", it) }
            }
            is RtcBody.Stop -> checkLen("reason", body.reason, MAX_REASON_BYTES)
            is RtcBody.Error -> {
                checkLen("code", body.code, MAX_CODE_BYTES)
                    ?: checkLen("reason", body.reason, MAX_REASON_BYTES)
            }
            is RtcBody.FrameTimeBody -> {
                checkU32("ssrc", body.frameTime.ssrc)
                    ?: checkU32("rtp_timestamp", body.frameTime.rtpTimestamp)
            }
            is RtcBody.HealthBody -> {
                val fps = body.health.deliveredFps
                if (fps.isFinite() && fps >= 0.0) null else RtcProtoError.InvalidField("delivered_fps")
            }
            is RtcBody.Ping, is RtcBody.Pong, RtcBody.RequestIdr -> null
        }
    }

    private fun checkCaps(caps: PhoneCaps): RtcProtoError? {
        checkLen("capability_revision", caps.capabilityRevision, MAX_NAME_BYTES)?.let { return it }
        checkList("lenses", caps.lenses)?.let { return it }
        checkList("encoders", caps.encoders)?.let { return it }
        for (lens in caps.lenses) {
            checkLen("id", lens.id, MAX_NAME_BYTES)?.let { return it }
            checkSize("active_array", lens.activeArray)?.let { return it }
            lens.pixelArray?.let { checkSize("pixel_array", it) }?.let { return it }
            lens.physicalSizeMm?.let {
                if (!it.first.isFinite() || !it.second.isFinite()) {
                    return RtcProtoError.InvalidField("physical_size_mm")
                }
            }
            lens.maxDigitalZoom?.let {
                if (!it.isFinite()) return RtcProtoError.InvalidField("max_digital_zoom")
            }
            if (lens.focalLengthsMm.any { !it.isFinite() }) {
                return RtcProtoError.InvalidField("focal_lengths_mm")
            }
            checkList("focal_lengths_mm", lens.focalLengthsMm)?.let { return it }
            checkList("ae_fps_ranges", lens.aeFpsRanges)?.let { return it }
            checkList("modes", lens.modes)?.let { return it }
            checkList("high_speed", lens.highSpeed)?.let { return it }
            lens.aeFpsRanges.forEach { checkFpsRange("ae_fps_ranges", it)?.let { e -> return e } }
            lens.modes.forEach { checkSize("modes", it.size)?.let { e -> return e } }
            lens.highSpeed.forEach {
                checkSize("high_speed", it.size)?.let { e -> return e }
                checkFpsRange("high_speed", it.fps)?.let { e -> return e }
            }
        }
        for (enc in caps.encoders) {
            checkLen("name", enc.name, MAX_NAME_BYTES)?.let { return it }
            checkU32("bitrate_min_bps", enc.bitrateMinBps)?.let { return it }
            checkU32("bitrate_max_bps", enc.bitrateMaxBps)?.let { return it }
            checkList("sizes", enc.sizes)?.let { return it }
            enc.sizes.forEach { sz ->
                checkSize("sizes", sz.size)?.let { return it }
                sz.maxFps?.let { if (!it.isFinite()) return RtcProtoError.InvalidField("max_fps") }
            }
        }
        return null
    }

    private fun checkLen(name: String, text: String, max: Int): RtcProtoError? =
        if (text.utf8Size() > max) RtcProtoError.FieldTooLarge(name) else null

    private fun checkList(name: String, list: List<*>): RtcProtoError? =
        if (list.size > MAX_LIST_LEN) RtcProtoError.FieldTooLarge(name) else null

    private fun checkNonNegativeInt(name: String, value: Int): RtcProtoError? =
        if (value < 0) RtcProtoError.InvalidField(name) else null

    private fun checkU32(name: String, value: Long): RtcProtoError? =
        if (value !in 0L..MAX_U32) RtcProtoError.InvalidField(name) else null

    private fun checkSize(name: String, size: PixelSize): RtcProtoError? =
        if (size.width < 0 || size.height < 0) RtcProtoError.InvalidField(name) else null

    private fun checkCrop(crop: CropRect): RtcProtoError? =
        if (crop.x < 0 || crop.y < 0 || crop.width < 0 || crop.height < 0) {
            RtcProtoError.InvalidField("crop")
        } else null

    private fun checkFpsRange(name: String, range: FpsRange): RtcProtoError? =
        if (range.min < 0 || range.max < 0) RtcProtoError.InvalidField(name) else null

    private fun encodeBody(body: RtcBody, out: MutableMap<String, JsonValue>): RtcProtoError? {
        when (body) {
            is RtcBody.Caps -> {
                out["lenses"] = JsonValue.Arr(body.caps.lenses.map(::encodeLens))
                out["encoders"] = JsonValue.Arr(body.caps.encoders.map(::encodeEncoder))
                out["capability_revision"] = JsonValue.Str(body.caps.capabilityRevision)
            }
            is RtcBody.Select -> {
                val r = body.request
                out["lens_id"] = JsonValue.Str(r.lensId)
                out["size"] = encodeSize(r.size)
                out["fps"] = jsonInt(r.fps)
                out["high_speed"] = JsonValue.Bool(r.highSpeed)
                out["bitrate_bps"] = jsonLong(r.bitrateBps)
            }
            is RtcBody.Configured -> {
                val c = body.stream
                out["lens_id"] = JsonValue.Str(c.lensId)
                out["size"] = encodeSize(c.size)
                out["fps"] = encodeFpsRange(c.fps)
                out["crop"] = JsonValue.Obj(
                    linkedMapOf(
                        "x" to jsonInt(c.crop.x),
                        "y" to jsonInt(c.crop.y),
                        "width" to jsonInt(c.crop.width),
                        "height" to jsonInt(c.crop.height)
                    )
                )
                out["rotation"] = jsonInt(c.rotation.degrees)
                out["mirrored"] = JsonValue.Bool(c.mirrored)
                out["color_range"] = JsonValue.Str(c.colorRange.wireName)
                out["color_matrix"] = JsonValue.Str(c.colorMatrix.wireName)
                out["encoder"] = JsonValue.Str(c.encoder)
                out["geometry_id"] = JsonValue.Num(c.geometryId.toString(), isIntegral = true)
                if (c.streamOrientation != StreamOrientation.UPRIGHT) {
                    out["stream_orientation"] = JsonValue.Str(c.streamOrientation.wireName)
                }
            }
            is RtcBody.Offer -> out["sdp"] = JsonValue.Str(body.sdp.value)
            is RtcBody.Answer -> out["sdp"] = JsonValue.Str(body.sdp.value)
            is RtcBody.Ice -> {
                out["candidate"] = JsonValue.Str(body.ice.candidate.value)
                out["sdp_mid"] = body.ice.sdpMid?.let(JsonValue::Str) ?: JsonValue.Null
                out["sdp_mline_index"] = body.ice.sdpMlineIndex?.let(::jsonInt) ?: JsonValue.Null
            }
            is RtcBody.Stop -> out["reason"] = JsonValue.Str(body.reason)
            is RtcBody.Error -> {
                out["code"] = JsonValue.Str(body.code)
                out["reason"] = JsonValue.Str(body.reason)
            }
            is RtcBody.Ping -> out["host_send_ns"] = JsonValue.Str(body.hostSendNs.toString())
            is RtcBody.Pong -> {
                out["host_send_ns"] = JsonValue.Str(body.hostSendNs.toString())
                out["phone_receive_ns"] = JsonValue.Str(body.phoneReceiveNs.toString())
                out["phone_reply_ns"] = JsonValue.Str(body.phoneReplyNs.toString())
            }
            is RtcBody.FrameTimeBody -> {
                val f = body.frameTime
                out["ssrc"] = jsonLong(f.ssrc)
                out["rtp_timestamp"] = jsonLong(f.rtpTimestamp)
                out["capture_seq"] = JsonValue.Num(f.captureSeq.toString(), isIntegral = true)
                out["sensor_ns"] = JsonValue.Str(f.sensorNs.toString())
                out["exposure_ns"] = f.exposureNs?.let { JsonValue.Str(it.toString()) } ?: JsonValue.Null
                out["encoder_output_ns"] = JsonValue.Str(f.encoderOutputNs.toString())
                out["timebase"] = JsonValue.Str(f.timebase.wireName)
            }
            is RtcBody.HealthBody -> {
                val h = body.health
                out["lost_packets"] = JsonValue.Num(h.lostPackets.toString(), isIntegral = true)
                out["jitter_ns"] = JsonValue.Str(h.jitterNs.toString())
                out["decode_queue_age_ns"] = JsonValue.Str(h.decodeQueueAgeNs.toString())
                out["delivered_fps"] = jsonDouble(h.deliveredFps)
            }
            RtcBody.RequestIdr -> Unit
        }
        return null
    }

    private fun encodeLens(l: LensCaps): JsonValue.Obj = JsonValue.Obj(
        linkedMapOf(
            "id" to JsonValue.Str(l.id),
            "facing" to JsonValue.Str(l.facing.wireName),
            "active_array" to encodeSize(l.activeArray),
            "sensor_orientation" to jsonInt(l.sensorOrientation.degrees),
            "physical_size_mm" to (l.physicalSizeMm?.let {
                JsonValue.Arr(listOf(jsonDouble(it.first), jsonDouble(it.second)))
            } ?: JsonValue.Null),
            "pixel_array" to (l.pixelArray?.let(::encodeSize) ?: JsonValue.Null),
            "focal_lengths_mm" to JsonValue.Arr(l.focalLengthsMm.map(::jsonDouble)),
            "max_digital_zoom" to (l.maxDigitalZoom?.let(::jsonDouble) ?: JsonValue.Null),
            "ae_fps_ranges" to JsonValue.Arr(l.aeFpsRanges.map(::encodeFpsRange)),
            "modes" to JsonValue.Arr(l.modes.map { m ->
                JsonValue.Obj(
                    linkedMapOf(
                        "size" to encodeSize(m.size),
                        "min_frame_duration_ns" to (m.minFrameDurationNs?.let {
                            JsonValue.Str(it.toString())
                        } ?: JsonValue.Null)
                    )
                )
            }),
            "high_speed" to JsonValue.Arr(l.highSpeed.map { hs ->
                JsonValue.Obj(
                    linkedMapOf(
                        "size" to encodeSize(hs.size),
                        "fps" to encodeFpsRange(hs.fps)
                    )
                )
            }),
            "stabilization_off_supported" to JsonValue.Bool(l.stabilizationOffSupported),
            "timebase" to JsonValue.Str(l.timebase.wireName)
        )
    )

    private fun encodeEncoder(e: EncoderCaps): JsonValue.Obj = JsonValue.Obj(
        linkedMapOf(
            "name" to JsonValue.Str(e.name),
            "hardware" to JsonValue.Bool(e.hardware),
            "low_latency" to JsonValue.Bool(e.lowLatency),
            "bitrate_min_bps" to jsonLong(e.bitrateMinBps),
            "bitrate_max_bps" to jsonLong(e.bitrateMaxBps),
            "sizes" to JsonValue.Arr(e.sizes.map { s ->
                JsonValue.Obj(
                    linkedMapOf(
                        "size" to encodeSize(s.size),
                        "max_fps" to (s.maxFps?.let(::jsonDouble) ?: JsonValue.Null)
                    )
                )
            })
        )
    )

    private fun encodeSize(s: PixelSize) = JsonValue.Obj(
        linkedMapOf("width" to jsonInt(s.width), "height" to jsonInt(s.height))
    )

    private fun encodeFpsRange(r: FpsRange) = JsonValue.Obj(
        linkedMapOf("min" to jsonInt(r.min), "max" to jsonInt(r.max))
    )

    private sealed class BodyDecode {
        data class Ok(val body: RtcBody) : BodyDecode()
        data class Err(val error: RtcProtoError) : BodyDecode()
    }

    private fun decodeBody(kind: RtcMessageType, map: Map<String, JsonValue>): BodyDecode {
        val bad = BodyDecode.Err(RtcProtoError.InvalidBody(kind))
        val body = when (kind) {
            RtcMessageType.CAPS -> return decodeCaps(map)
            RtcMessageType.SELECT -> decodeSelect(map)?.let(RtcBody::Select)
            RtcMessageType.CONFIGURED -> decodeConfigured(map)?.let(RtcBody::Configured)
            RtcMessageType.OFFER -> map["sdp"]?.asStr()?.let { RtcBody.Offer(Sdp(it)) }
            RtcMessageType.ANSWER -> map["sdp"]?.asStr()?.let { RtcBody.Answer(Sdp(it)) }
            RtcMessageType.ICE -> {
                val cand = map["candidate"]?.asStr() ?: return bad
                val mid = decodeOptStr(map, "sdp_mid") ?: return bad
                val mline = decodeOptInt(map, "sdp_mline_index") ?: return bad
                RtcBody.Ice(IceCandidate(CandidateLine(cand), mid.value, mline.value))
            }
            RtcMessageType.STOP -> map["reason"]?.asStr()?.let(RtcBody::Stop)
            RtcMessageType.ERROR -> {
                val code = map["code"]?.asStr() ?: return bad
                val reason = map["reason"]?.asStr() ?: return bad
                RtcBody.Error(code, reason)
            }
            RtcMessageType.PING -> map["host_send_ns"]?.asNsString()?.let(RtcBody::Ping)
            RtcMessageType.PONG -> {
                val h = map["host_send_ns"]?.asNsString() ?: return bad
                val p1 = map["phone_receive_ns"]?.asNsString() ?: return bad
                val p2 = map["phone_reply_ns"]?.asNsString() ?: return bad
                RtcBody.Pong(h, p1, p2)
            }
            RtcMessageType.FRAME_TIME -> {
                val ssrc = map["ssrc"]?.asU32Long() ?: return bad
                val rtpTs = map["rtp_timestamp"]?.asU32Long() ?: return bad
                val seq = map["capture_seq"]?.asStrictULong() ?: return bad
                val sensorNs = map["sensor_ns"]?.asNsString() ?: return bad
                val exposure = decodeOptPositiveNs(map, "exposure_ns") ?: return bad
                val encOut = map["encoder_output_ns"]?.asNsString() ?: return bad
                val timebase = map["timebase"]?.asStr()?.let(SensorTimebase::parse) ?: return bad
                RtcBody.FrameTimeBody(FrameTime(ssrc, rtpTs, seq, sensorNs, exposure.value, encOut, timebase))
            }
            RtcMessageType.HEALTH -> {
                val lost = map["lost_packets"]?.asStrictULong() ?: return bad
                val jitter = map["jitter_ns"]?.asNsString() ?: return bad
                val queueAge = map["decode_queue_age_ns"]?.asNsString() ?: return bad
                val fps = map["delivered_fps"]?.asDouble() ?: return bad
                RtcBody.HealthBody(Health(lost, jitter, queueAge, fps))
            }
            RtcMessageType.REQUEST_IDR -> RtcBody.RequestIdr
        } ?: return bad
        return BodyDecode.Ok(body)
    }

    private fun decodeCaps(map: Map<String, JsonValue>): BodyDecode {
        val bad = BodyDecode.Err(RtcProtoError.InvalidBody(RtcMessageType.CAPS))
        val rev = map["capability_revision"]?.asStr() ?: return bad
        val lensesRaw = when (val v = map["lenses"]) {
            null -> emptyList()
            is JsonValue.Arr -> v.items
            else -> return bad
        }
        val encodersRaw = when (val v = map["encoders"]) {
            null -> emptyList()
            is JsonValue.Arr -> v.items
            else -> return bad
        }
        if (lensesRaw.size > MAX_LIST_LEN) {
            return BodyDecode.Err(RtcProtoError.FieldTooLarge("lenses"))
        }
        if (encodersRaw.size > MAX_LIST_LEN) {
            return BodyDecode.Err(RtcProtoError.FieldTooLarge("encoders"))
        }
        val lenses = lensesRaw.map { decodeLens(it) ?: return bad }
        val encoders = encodersRaw.map { decodeEncoder(it) ?: return bad }
        return BodyDecode.Ok(RtcBody.Caps(PhoneCaps(lenses, encoders, rev)))
    }

    private fun decodeLens(value: JsonValue): LensCaps? {
        val map = (value as? JsonValue.Obj)?.entries ?: return null
        val id = map["id"]?.asStr() ?: return null
        val facing = map["facing"]?.asStr()?.let(Facing::parse) ?: return null
        val activeArray = map["active_array"]?.let(::decodeSize) ?: return null
        val orientation = map["sensor_orientation"]?.asNonNegInt()?.let(Rotation::fromDegrees) ?: return null
        val physical = when (val p = map["physical_size_mm"]) {
            null, JsonValue.Null -> null
            is JsonValue.Arr -> {
                if (p.items.size != 2) return null
                val w = p.items[0].asDouble() ?: return null
                val h = p.items[1].asDouble() ?: return null
                w to h
            }
            else -> return null
        }
        val pixelArray = when (val p = map["pixel_array"]) {
            null, JsonValue.Null -> null
            else -> decodeSize(p) ?: return null
        }
        val focal = when (val f = map["focal_lengths_mm"]) {
            null -> emptyList()
            is JsonValue.Arr -> f.items.map { it.asDouble() ?: return null }
            else -> return null
        }
        val maxZoom = when (val z = map["max_digital_zoom"]) {
            null, JsonValue.Null -> null
            else -> z.asDouble() ?: return null
        }
        val aeRanges = when (val a = map["ae_fps_ranges"]) {
            null -> emptyList()
            is JsonValue.Arr -> a.items.map { decodeFpsRange(it) ?: return null }
            else -> return null
        }
        val modes = when (val m = map["modes"]) {
            null -> emptyList()
            is JsonValue.Arr -> m.items.map { item ->
                val mm = (item as? JsonValue.Obj)?.entries ?: return null
                val sz = mm["size"]?.let(::decodeSize) ?: return null
                val dur = decodeOptPositiveNs(mm, "min_frame_duration_ns") ?: return null
                ModeCaps(sz, dur.value)
            }
            else -> return null
        }
        val highSpeed = when (val h = map["high_speed"]) {
            null -> emptyList()
            is JsonValue.Arr -> h.items.map { item ->
                val hm = (item as? JsonValue.Obj)?.entries ?: return null
                val sz = hm["size"]?.let(::decodeSize) ?: return null
                val fps = hm["fps"]?.let(::decodeFpsRange) ?: return null
                HighSpeedMode(sz, fps)
            }
            else -> return null
        }
        val stabOff = when (val s = map["stabilization_off_supported"]) {
            null -> false
            is JsonValue.Bool -> s.value
            else -> return null
        }
        val timebase = map["timebase"]?.asStr()?.let(SensorTimebase::parse) ?: return null
        return LensCaps(
            id = id,
            facing = facing,
            activeArray = activeArray,
            sensorOrientation = orientation,
            physicalSizeMm = physical,
            pixelArray = pixelArray,
            focalLengthsMm = focal,
            maxDigitalZoom = maxZoom,
            aeFpsRanges = aeRanges,
            modes = modes,
            highSpeed = highSpeed,
            stabilizationOffSupported = stabOff,
            timebase = timebase
        )
    }

    private fun decodeEncoder(value: JsonValue): EncoderCaps? {
        val map = (value as? JsonValue.Obj)?.entries ?: return null
        val name = map["name"]?.asStr() ?: return null
        val hardware = (map["hardware"] as? JsonValue.Bool)?.value ?: return null
        val lowLatency = when (val ll = map["low_latency"]) {
            null -> false
            is JsonValue.Bool -> ll.value
            else -> return null
        }
        val minBps = map["bitrate_min_bps"]?.asU32Long() ?: return null
        val maxBps = map["bitrate_max_bps"]?.asU32Long() ?: return null
        val sizes = when (val sz = map["sizes"]) {
            null -> emptyList()
            is JsonValue.Arr -> sz.items.map { item ->
                val sm = (item as? JsonValue.Obj)?.entries ?: return null
                val size = sm["size"]?.let(::decodeSize) ?: return null
                val maxFps = when (val mf = sm["max_fps"]) {
                    null, JsonValue.Null -> null
                    else -> mf.asDouble() ?: return null
                }
                EncoderSizeCaps(size, maxFps)
            }
            else -> return null
        }
        return EncoderCaps(name, hardware, lowLatency, minBps, maxBps, sizes)
    }

    private fun decodeSelect(map: Map<String, JsonValue>): ModeRequest? {
        val lensId = map["lens_id"]?.asStr() ?: return null
        val size = map["size"]?.let(::decodeSize) ?: return null
        val fps = map["fps"]?.asNonNegInt() ?: return null
        val highSpeed = when (val hs = map["high_speed"]) {
            null -> false
            is JsonValue.Bool -> hs.value
            else -> return null
        }
        val bitrate = map["bitrate_bps"]?.asU32Long() ?: return null
        return ModeRequest(lensId, size, fps, highSpeed, bitrate)
    }

    private fun decodeConfigured(map: Map<String, JsonValue>): ConfiguredStream? {
        val lensId = map["lens_id"]?.asStr() ?: return null
        val size = map["size"]?.let(::decodeSize) ?: return null
        val fps = map["fps"]?.let(::decodeFpsRange) ?: return null
        val cropMap = (map["crop"] as? JsonValue.Obj)?.entries ?: return null
        val crop = CropRect(
            x = cropMap["x"]?.asNonNegInt() ?: return null,
            y = cropMap["y"]?.asNonNegInt() ?: return null,
            width = cropMap["width"]?.asNonNegInt() ?: return null,
            height = cropMap["height"]?.asNonNegInt() ?: return null
        )
        val rotation = map["rotation"]?.asNonNegInt()?.let(Rotation::fromDegrees) ?: return null
        val mirrored = (map["mirrored"] as? JsonValue.Bool)?.value ?: return null
        val colorRange = map["color_range"]?.asStr()?.let(ColorRange::parse) ?: return null
        val colorMatrix = map["color_matrix"]?.asStr()?.let(ColorMatrix::parse) ?: return null
        val encoder = map["encoder"]?.asStr() ?: return null
        val geometryId = map["geometry_id"]?.asStrictULong() ?: return null
        val streamOrientation = when (val o = map["stream_orientation"]) {
            null, JsonValue.Null -> StreamOrientation.UPRIGHT
            else -> o.asStr()?.let(StreamOrientation::parse) ?: return null
        }
        return ConfiguredStream(
            lensId = lensId,
            size = size,
            fps = fps,
            crop = crop,
            rotation = rotation,
            mirrored = mirrored,
            colorRange = colorRange,
            colorMatrix = colorMatrix,
            encoder = encoder,
            geometryId = geometryId,
            streamOrientation = streamOrientation
        )
    }

    private fun decodeSize(value: JsonValue): PixelSize? {
        val map = (value as? JsonValue.Obj)?.entries ?: return null
        val w = map["width"]?.asNonNegInt() ?: return null
        val h = map["height"]?.asNonNegInt() ?: return null
        return PixelSize(w, h)
    }

    private fun decodeFpsRange(value: JsonValue): FpsRange? {
        val map = (value as? JsonValue.Obj)?.entries ?: return null
        val min = map["min"]?.asNonNegInt() ?: return null
        val max = map["max"]?.asNonNegInt() ?: return null
        return FpsRange(min, max)
    }

    private class Opt<T>(val value: T?)

    private fun decodeOptStr(map: Map<String, JsonValue>, key: String): Opt<String>? =
        when (val v = map[key]) {
            null, JsonValue.Null -> Opt(null)
            is JsonValue.Str -> Opt(v.value)
            else -> null
        }

    private fun decodeOptInt(map: Map<String, JsonValue>, key: String): Opt<Int>? =
        when (val v = map[key]) {
            null, JsonValue.Null -> Opt(null)
            else -> v.asNonNegInt()?.let(::Opt)
        }

    private fun decodeOptPositiveNs(map: Map<String, JsonValue>, key: String): Opt<Long>? {
        return when (val v = map[key]) {
            null, JsonValue.Null -> Opt(null)
            is JsonValue.Str -> {
                val n = v.value.toLongOrNull() ?: return null
                Opt(n.takeIf { it > 0L })
            }
            else -> null
        }
    }

    private fun jsonInt(v: Int) = JsonValue.Num(v.toString(), isIntegral = true)
    private fun jsonLong(v: Long) = JsonValue.Num(v.toString(), isIntegral = true)
    private fun jsonDouble(v: Double) = JsonValue.Num(v.toString(), isIntegral = false)
}

private fun String.utf8Size(): Int = toByteArray(Charsets.UTF_8).size

private fun truncateUtf8(text: String, maxBytes: Int): String {
    if (text.utf8Size() <= maxBytes) return text
    val out = StringBuilder()
    var used = 0
    var idx = 0
    while (idx < text.length) {
        val cp = text.codePointAt(idx)
        val charLen = Character.charCount(cp)
        val chunk = text.substring(idx, idx + charLen)
        val chunkBytes = chunk.utf8Size()
        if (used + chunkBytes > maxBytes) break
        out.append(chunk)
        used += chunkBytes
        idx += charLen
    }
    return out.toString()
}

private sealed class JsonValue {
    data class Obj(val entries: Map<String, JsonValue>) : JsonValue()
    data class Arr(val items: List<JsonValue>) : JsonValue()
    data class Str(val value: String) : JsonValue()
    data class Num(val raw: String, val isIntegral: Boolean) : JsonValue()
    data class Bool(val value: Boolean) : JsonValue()
    data object Null : JsonValue()

    fun asStr(): String? = (this as? Str)?.value

    fun asNsString(): Long? = (this as? Str)?.value?.toLongOrNull()

    fun asStrictULong(): ULong? {
        val n = this as? Num ?: return null
        if (!n.isIntegral || n.raw.startsWith('-')) return null
        return n.raw.toULongOrNull()
    }

    fun asU32Long(): Long? {
        val u = asStrictULong() ?: return null
        return if (u <= MAX_U32.toULong()) u.toLong() else null
    }

    fun asNonNegInt(): Int? {
        val u = asStrictULong() ?: return null
        return if (u <= Int.MAX_VALUE.toULong()) u.toInt() else null
    }

    fun asDouble(): Double? {
        val n = this as? Num ?: return null
        val d = n.raw.toDoubleOrNull() ?: return null
        return if (d.isFinite()) d else null
    }
}

private object JsonCodec {
    fun parse(text: String): JsonValue? {
        val parser = Parser(text)
        val value = parser.readValue(0) ?: return null
        parser.skipWhitespace()
        return if (parser.isAtEnd()) value else null
    }

    fun stringify(value: JsonValue): String {
        val sb = StringBuilder()
        write(value, sb)
        return sb.toString()
    }

    private fun write(value: JsonValue, sb: StringBuilder) {
        when (value) {
            is JsonValue.Obj -> {
                sb.append('{')
                var first = true
                for ((k, v) in value.entries) {
                    if (!first) sb.append(',')
                    first = false
                    writeString(k, sb)
                    sb.append(':')
                    write(v, sb)
                }
                sb.append('}')
            }
            is JsonValue.Arr -> {
                sb.append('[')
                value.items.forEachIndexed { idx, item ->
                    if (idx > 0) sb.append(',')
                    write(item, sb)
                }
                sb.append(']')
            }
            is JsonValue.Str -> writeString(value.value, sb)
            is JsonValue.Num -> sb.append(value.raw)
            is JsonValue.Bool -> sb.append(if (value.value) "true" else "false")
            JsonValue.Null -> sb.append("null")
        }
    }

    private fun writeString(text: String, sb: StringBuilder) {
        sb.append('"')
        for (ch in text) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (ch.code < 0x20) {
                    sb.append("\\u")
                    sb.append(ch.code.toString(16).padStart(4, '0'))
                } else {
                    sb.append(ch)
                }
            }
        }
        sb.append('"')
    }

    private class Parser(private val s: String) {
        private var pos = 0

        fun isAtEnd(): Boolean = pos >= s.length

        fun skipWhitespace() {
            while (pos < s.length) {
                when (s[pos]) {
                    ' ', '\t', '\r', '\n' -> pos++
                    else -> return
                }
            }
        }

        fun readValue(depth: Int): JsonValue? {
            if (depth > MAX_JSON_DEPTH) return null
            skipWhitespace()
            if (pos >= s.length) return null
            return when (s[pos]) {
                '{' -> readObject(depth + 1)
                '[' -> readArray(depth + 1)
                '"' -> readString()?.let(JsonValue::Str)
                't' -> readLiteral("true", JsonValue.Bool(true))
                'f' -> readLiteral("false", JsonValue.Bool(false))
                'n' -> readLiteral("null", JsonValue.Null)
                '-', in '0'..'9' -> readNumber()
                else -> null
            }
        }

        private fun readObject(depth: Int): JsonValue.Obj? {
            if (depth > MAX_JSON_DEPTH) return null
            pos++ // '{'
            skipWhitespace()
            val map = linkedMapOf<String, JsonValue>()
            if (pos < s.length && s[pos] == '}') {
                pos++
                return JsonValue.Obj(map)
            }
            while (pos < s.length) {
                skipWhitespace()
                if (pos >= s.length || s[pos] != '"') return null
                val key = readString() ?: return null
                if (map.containsKey(key)) return null // reject duplicate keys
                skipWhitespace()
                if (pos >= s.length || s[pos] != ':') return null
                pos++
                val value = readValue(depth) ?: return null
                map[key] = value
                skipWhitespace()
                if (pos >= s.length) return null
                when (s[pos]) {
                    ',' -> pos++
                    '}' -> {
                        pos++
                        return JsonValue.Obj(map)
                    }
                    else -> return null
                }
            }
            return null
        }

        private fun readArray(depth: Int): JsonValue.Arr? {
            if (depth > MAX_JSON_DEPTH) return null
            pos++ // '['
            skipWhitespace()
            val items = mutableListOf<JsonValue>()
            if (pos < s.length && s[pos] == ']') {
                pos++
                return JsonValue.Arr(items)
            }
            while (pos < s.length) {
                val value = readValue(depth) ?: return null
                items.add(value)
                skipWhitespace()
                if (pos >= s.length) return null
                when (s[pos]) {
                    ',' -> pos++
                    ']' -> {
                        pos++
                        return JsonValue.Arr(items)
                    }
                    else -> return null
                }
            }
            return null
        }

        private fun readString(): String? {
            pos++ // '"'
            val sb = StringBuilder()
            while (pos < s.length) {
                val ch = s[pos++]
                when {
                    ch == '"' -> return sb.toString()
                    ch.code < 0x20 -> return null
                    ch == '\\' -> {
                        if (pos >= s.length) return null
                        when (s[pos++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (pos + 4 > s.length) return null
                                val code = s.substring(pos, pos + 4).toIntOrNull(16) ?: return null
                                pos += 4
                                sb.append(code.toChar())
                            }
                            else -> return null
                        }
                    }
                    else -> sb.append(ch)
                }
            }
            return null
        }

        private fun readLiteral(literal: String, value: JsonValue): JsonValue? {
            if (!s.startsWith(literal, pos)) return null
            pos += literal.length
            return value
        }

        private fun readNumber(): JsonValue.Num? {
            val start = pos
            if (s[pos] == '-') pos++
            if (pos >= s.length) return null
            if (s[pos] == '0') {
                pos++
            } else if (s[pos] in '1'..'9') {
                while (pos < s.length && s[pos] in '0'..'9') pos++
            } else {
                return null
            }
            var isIntegral = true
            if (pos < s.length && s[pos] == '.') {
                isIntegral = false
                pos++
                val fracStart = pos
                while (pos < s.length && s[pos] in '0'..'9') pos++
                if (pos == fracStart) return null
            }
            if (pos < s.length && (s[pos] == 'e' || s[pos] == 'E')) {
                isIntegral = false
                pos++
                if (pos < s.length && (s[pos] == '+' || s[pos] == '-')) pos++
                val expStart = pos
                while (pos < s.length && s[pos] in '0'..'9') pos++
                if (pos == expStart) return null
            }
            return JsonValue.Num(s.substring(start, pos), isIntegral = isIntegral)
        }
    }
}
