package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class RtcProtocolTest {

    private fun loadVectors(): Map<String, Any?> {
        val candidates = listOfNotNull(
            System.getProperty("taffcam.rtcVectors")?.let(::File),
            File("../../rust/taff-tracker/src/phone_rtc/proto_vectors.json"),
            File("../../../rust/taff-tracker/src/phone_rtc/proto_vectors.json"),
            File("rust/taff-tracker/src/phone_rtc/proto_vectors.json")
        )
        val file = candidates.firstOrNull { it.isFile }
            ?: error("proto_vectors.json not found from user.dir=${System.getProperty("user.dir")}")
        @Suppress("UNCHECKED_CAST")
        return TestJson.parse(file.readText(Charsets.UTF_8)) as Map<String, Any?>
    }

    @Test
    fun goldenVectorsCoverAll13TypesAndRoundTrip() {
        val vectors = loadVectors()
        assertEquals(RtcMessageType.entries.size, vectors.size)
        for (type in RtcMessageType.entries) {
            val expectedValue = vectors[type.wireName] ?: error("missing vector for ${type.wireName}")
            val expectedJson = TestJson.stringify(expectedValue)
            val decoded = RtcProtocol.decode(expectedJson)
            assertTrue("failed to decode ${type.wireName}: $decoded", decoded is RtcDecodeResult.Ok)
            val envelope = (decoded as RtcDecodeResult.Ok).envelope
            assertEquals(type, envelope.body.type)

            val encoded = RtcProtocol.encode(envelope)
            assertTrue("failed to encode ${type.wireName}: $encoded", encoded is RtcEncodeResult.Ok)
            val actualValue = TestJson.parse((encoded as RtcEncodeResult.Ok).json)
            assertTrue(
                "${type.wireName} round-trip mismatch:\nexpected=$expectedValue\nactual=$actualValue",
                TestJson.equal(expectedValue, actualValue)
            )
        }
    }

    @Test
    fun nanosecondsAreDecimalStringsAndIntegersAreRejected() {
        val ping = RtcEnvelope(
            session = "s-1",
            generation = 3uL,
            seq = 7uL,
            body = RtcBody.Ping(hostSendNs = 1_234_567_890_123L)
        )
        val encoded = (RtcProtocol.encode(ping) as RtcEncodeResult.Ok).json
        @Suppress("UNCHECKED_CAST")
        val obj = TestJson.parse(encoded) as Map<String, Any?>
        assertEquals("1234567890123", obj["host_send_ns"])
        assertEquals(1L, obj["v"])
        assertEquals("ping", obj["type"])

        val intNs = """{"v":1,"type":"ping","session":"s-1","generation":3,"seq":7,"host_send_ns":1234}"""
        val err = RtcProtocol.decode(intNs) as RtcDecodeResult.Err
        assertEquals(RtcProtoError.InvalidBody(RtcMessageType.PING), err.error)
    }

    @Test
    fun versionCheckedBeforeTypeAndMissingHeaderRejected() {
        val wrongVersion = """{"v":2,"type":"no_such_type","session":"s","generation":0,"seq":1}"""
        val err = (RtcProtocol.decode(wrongVersion) as RtcDecodeResult.Err).error
        assertEquals(RtcProtoError.UnsupportedVersion, err)
        val errorBody = err.toErrorBody()
        assertEquals("unsupported_version", errorBody.code)
        assertTrue(errorBody.reason.contains("v1"))

        val floatVersion = """{"v":1.0,"type":"request_idr","session":"s","generation":0,"seq":1}"""
        assertEquals(
            RtcProtoError.InvalidField("v"),
            (RtcProtocol.decode(floatVersion) as RtcDecodeResult.Err).error
        )

        val missingVersion = """{"type":"ping"}"""
        assertEquals(
            RtcProtoError.InvalidField("v"),
            (RtcProtocol.decode(missingVersion) as RtcDecodeResult.Err).error
        )

        val vectors = loadVectors()
        @Suppress("UNCHECKED_CAST")
        val reqIdr = vectors["request_idr"] as Map<String, Any?>
        for (missing in listOf("session", "generation", "seq")) {
            val copy = reqIdr.toMutableMap()
            copy.remove(missing)
            val missingErr = (RtcProtocol.decode(TestJson.stringify(copy)) as RtcDecodeResult.Err).error
            assertEquals(RtcProtoError.InvalidField(missing), missingErr)
        }
    }

    @Test
    fun unknownTypeDoesNotEchoTypeText() {
        val raw = """{"v":1,"type":"secret_payload_xyz","session":"s","generation":0,"seq":1}"""
        val err = (RtcProtocol.decode(raw) as RtcDecodeResult.Err).error
        assertEquals(RtcProtoError.UnknownType, err)
        val body = err.toErrorBody()
        assertEquals("unknown_type", body.code)
        assertFalse(body.reason.contains("secret_payload_xyz"))
    }

    @Test
    fun oversizeMessageRejectedBeforeParsingAndFieldBoundsEnforced() {
        val oversize = "x".repeat(RtcProtocol.MAX_MESSAGE_BYTES + 1)
        val err = (RtcProtocol.decode(oversize) as RtcDecodeResult.Err).error
        assertEquals(RtcProtoError.TooLarge(RtcProtocol.MAX_MESSAGE_BYTES + 1), err)

        // Multi-byte UTF-8 check: 3 bytes per char exceeds 64 KiB even when char count < 65536.
        val utf8Oversize = "€".repeat(RtcProtocol.MAX_MESSAGE_BYTES / 3 + 1)
        val utf8Err = (RtcProtocol.decode(utf8Oversize) as RtcDecodeResult.Err).error
        assertTrue(utf8Err is RtcProtoError.TooLarge)

        val bigSdp = RtcEnvelope(
            session = "s-1",
            generation = 1uL,
            seq = 1uL,
            body = RtcBody.Offer(Sdp("a".repeat(RtcProtocol.MAX_SDP_BYTES + 1)))
        )
        assertEquals(
            RtcProtoError.FieldTooLarge("sdp"),
            (RtcProtocol.encode(bigSdp) as RtcEncodeResult.Err).error
        )

        @Suppress("UNCHECKED_CAST")
        val caps = (loadVectors()["caps"] as Map<String, Any?>).toMutableMap()
        val lens = (caps["lenses"] as List<Any?>)[0]
        caps["lenses"] = List(RtcProtocol.MAX_LIST_LEN + 1) { lens }
        assertEquals(
            RtcProtoError.FieldTooLarge("lenses"),
            (RtcProtocol.decode(TestJson.stringify(caps)) as RtcDecodeResult.Err).error
        )
    }

    @Test
    fun directionRulesEnforced() {
        val vectors = loadVectors()
        val select = TestJson.stringify(vectors["select"])
        assertEquals(
            RtcProtoError.WrongDirection(RtcMessageType.SELECT),
            (RtcProtocol.decodeFrom(select, RtcPeer.PHONE) as RtcDecodeResult.Err).error
        )
        assertTrue(RtcProtocol.decodeFrom(select, RtcPeer.PC) is RtcDecodeResult.Ok)

        val offer = TestJson.stringify(vectors["offer"])
        assertEquals(
            RtcProtoError.WrongDirection(RtcMessageType.OFFER),
            (RtcProtocol.decodeFrom(offer, RtcPeer.PC) as RtcDecodeResult.Err).error
        )
        assertTrue(RtcProtocol.decodeFrom(offer, RtcPeer.PHONE) is RtcDecodeResult.Ok)

        for (both in listOf(RtcMessageType.ICE, RtcMessageType.STOP, RtcMessageType.ERROR)) {
            assertTrue(both.allowedFrom(RtcPeer.PHONE))
            assertTrue(both.allowedFrom(RtcPeer.PC))
        }
    }

    @Test
    fun errorsAndToStringNeverLeakSdpOrCandidates() {
        val sampleSdp = "v=0\r\no=- 4611 2 IN IP4 10.20.30.40\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\n" +
            "a=fingerprint:sha-256 AA:BB:CC\r\na=ice-pwd:supersecretpwd\r\n"
        val sampleCand = "candidate:842163049 1 udp 2122260223 10.20.30.40 50432 typ host"

        val malformed = """{"v":1,"type":"offer","session":"s","generation":0,"seq":1,"sdp":123}"""
        val err = (RtcProtocol.decode(malformed) as RtcDecodeResult.Err).error
        assertEquals(RtcProtoError.InvalidBody(RtcMessageType.OFFER), err)
        assertFalse(err.message.contains("123"))

        val redacted = RtcProtocol.redactErrorText(
            "failed parsing $sampleSdp and $sampleCand from [fe80::1]:5000"
        )
        for (secret in listOf("10.20.30.40", "fe80::1", "candidate:842163049", "typ host", "v=0", "fingerprint", "supersecretpwd", "AA:BB:CC")) {
            assertFalse("redacted text leaked '$secret': $redacted", redacted.contains(secret))
        }
        assertTrue(redacted.toByteArray(Charsets.UTF_8).size <= RtcProtocol.MAX_REASON_BYTES)

        val iceEnv = RtcEnvelope(
            session = "s",
            generation = 1uL,
            seq = 1uL,
            body = RtcBody.Ice(IceCandidate(CandidateLine(sampleCand), "0", 0))
        )
        val offerEnv = RtcEnvelope(
            session = "s",
            generation = 1uL,
            seq = 2uL,
            body = RtcBody.Offer(Sdp(sampleSdp))
        )
        for (shown in listOf(iceEnv.toString(), offerEnv.toString())) {
            for (secret in listOf("10.20.30.40", "candidate:842163049", "typ host", "v=0", "fingerprint", "supersecretpwd")) {
                assertFalse("toString leaked '$secret': $shown", shown.contains(secret))
            }
        }
        assertEquals("Sdp(<3 bytes>)", Sdp("abc").toString())
        assertEquals("CandidateLine(<4 bytes>)", CandidateLine("abcd").toString())
    }

    @Test
    fun zeroOrNegativeMinFrameDurationReadsAsNull() {
        @Suppress("UNCHECKED_CAST")
        val caps = (loadVectors()["caps"] as Map<String, Any?>).toMutableMap()
        @Suppress("UNCHECKED_CAST")
        val lenses = (caps["lenses"] as List<Map<String, Any?>>).toMutableList()
        val lens = lenses[0].toMutableMap()
        @Suppress("UNCHECKED_CAST")
        val modes = (lens["modes"] as List<Map<String, Any?>>).toMutableList()
        val mode0 = modes[0].toMutableMap()
        mode0["min_frame_duration_ns"] = "0"
        modes[0] = mode0
        lens["modes"] = modes
        lenses[0] = lens
        caps["lenses"] = lenses

        val env = (RtcProtocol.decode(TestJson.stringify(caps)) as RtcDecodeResult.Ok).envelope
        val decodedCaps = (env.body as RtcBody.Caps).caps
        assertEquals(null, decodedCaps.lenses[0].modes[0].minFrameDurationNs)
    }

    @Test
    fun unknownFacingAndTimebaseMapToUnknown() {
        @Suppress("UNCHECKED_CAST")
        val caps = (loadVectors()["caps"] as Map<String, Any?>).toMutableMap()
        @Suppress("UNCHECKED_CAST")
        val lenses = (caps["lenses"] as List<Map<String, Any?>>).toMutableList()
        val lens = lenses[0].toMutableMap()
        lens["facing"] = "periscope"
        lens["timebase"] = "boottime"
        lenses[0] = lens
        caps["lenses"] = lenses

        val env = (RtcProtocol.decode(TestJson.stringify(caps)) as RtcDecodeResult.Ok).envelope
        val decodedLens = (env.body as RtcBody.Caps).caps.lenses[0]
        assertEquals(Facing.UNKNOWN, decodedLens.facing)
        assertEquals(SensorTimebase.UNKNOWN, decodedLens.timebase)
    }

    @Test
    fun duplicateKeysAndDeepNestingAndBadNumbersAreRejected() {
        val dup = """{"v":1,"v":1,"type":"request_idr","session":"s","generation":0,"seq":1}"""
        assertEquals(RtcProtoError.Malformed, (RtcProtocol.decode(dup) as RtcDecodeResult.Err).error)

        val deep = "[".repeat(64) + "]".repeat(64)
        assertEquals(RtcProtoError.Malformed, (RtcProtocol.decode(deep) as RtcDecodeResult.Err).error)

        val badFps = """{"v":1,"type":"health","session":"s","generation":1,"seq":1,"lost_packets":0,"jitter_ns":"0","decode_queue_age_ns":"0","delivered_fps":-1.0}"""
        assertEquals(
            RtcProtoError.InvalidField("delivered_fps"),
            (RtcProtocol.decode(badFps) as RtcDecodeResult.Err).error
        )

        val badRot = """{"v":1,"type":"configured","session":"s","generation":1,"seq":1,"lens_id":"0","size":{"width":1280,"height":720},"fps":{"min":30,"max":30},"crop":{"x":0,"y":0,"width":1280,"height":720},"rotation":45,"mirrored":false,"color_range":"limited","color_matrix":"bt709","encoder":"enc","geometry_id":1}"""
        assertEquals(
            RtcProtoError.InvalidBody(RtcMessageType.CONFIGURED),
            (RtcProtocol.decode(badRot) as RtcDecodeResult.Err).error
        )
    }

    @Test
    fun frameTimeSupportsFullU32RtpTimestampAndNullExposure() {
        val ft = RtcEnvelope(
            session = "s",
            generation = 1uL,
            seq = 1uL,
            body = RtcBody.FrameTimeBody(
                FrameTime(
                    ssrc = 0xFFFF_FFFFL,
                    rtpTimestamp = 4_294_960_000L,
                    captureSeq = ULong.MAX_VALUE,
                    sensorNs = 987_650_000_000L,
                    exposureNs = null,
                    encoderOutputNs = 987_662_000_000L,
                    timebase = SensorTimebase.REALTIME
                )
            )
        )
        val json = (RtcProtocol.encode(ft) as RtcEncodeResult.Ok).json
        val back = (RtcProtocol.decode(json) as RtcDecodeResult.Ok).envelope
        assertEquals(ft, back)
    }

    @Test
    fun streamOrientationOmitsDefaultUprightAndRoundTripsSensor() {
        val baseConfigured = (RtcProtocol.decode(TestJson.stringify(loadVectors()["configured"])) as RtcDecodeResult.Ok).envelope
        val uprightStream = (baseConfigured.body as RtcBody.Configured).stream
        assertEquals(StreamOrientation.UPRIGHT, uprightStream.streamOrientation)

        @Suppress("UNCHECKED_CAST")
        val uprightObj = TestJson.parse((RtcProtocol.encode(baseConfigured) as RtcEncodeResult.Ok).json) as Map<String, Any?>
        assertFalse(uprightObj.containsKey("stream_orientation"))

        val sensorEnv = baseConfigured.copy(
            body = RtcBody.Configured(uprightStream.copy(streamOrientation = StreamOrientation.SENSOR))
        )
        val sensorJsonStr = (RtcProtocol.encode(sensorEnv) as RtcEncodeResult.Ok).json
        @Suppress("UNCHECKED_CAST")
        val sensorObj = TestJson.parse(sensorJsonStr) as Map<String, Any?>
        assertEquals("sensor", sensorObj["stream_orientation"])
        val roundTrip = (RtcProtocol.decode(sensorJsonStr) as RtcDecodeResult.Ok).envelope
        assertEquals(sensorEnv, roundTrip)
    }
}

/** Independent test-only JSON reader/writer so JVM tests need no external JSON library. */
private object TestJson {
    fun parse(text: String): Any? {
        var i = 0
        fun skipWs() { while (i < text.length && text[i].isWhitespace()) i++ }
        fun readStr(): String {
            check(text[i++] == '"')
            val sb = StringBuilder()
            while (i < text.length) {
                val c = text[i++]
                if (c == '"') return sb.toString()
                if (c == '\\') {
                    val e = text[i++]
                    when (e) {
                        '"', '\\', '/' -> sb.append(e)
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            sb.append(text.substring(i, i + 4).toInt(16).toChar())
                            i += 4
                        }
                        else -> error("bad escape $e")
                    }
                } else sb.append(c)
            }
            error("unterminated string")
        }
        fun readVal(): Any? {
            skipWs()
            return when (text[i]) {
                '{' -> {
                    i++; val m = linkedMapOf<String, Any?>(); skipWs()
                    if (text[i] == '}') { i++; return m }
                    while (true) {
                        skipWs(); val k = readStr(); skipWs(); check(text[i++] == ':')
                        m[k] = readVal(); skipWs()
                        when (text[i++]) { ',' -> continue; '}' -> return m; else -> error("bad obj") }
                    }
                }
                '[' -> {
                    i++; val l = mutableListOf<Any?>(); skipWs()
                    if (text[i] == ']') { i++; return l }
                    while (true) {
                        l.add(readVal()); skipWs()
                        when (text[i++]) { ',' -> continue; ']' -> return l; else -> error("bad arr") }
                    }
                }
                '"' -> readStr()
                't' -> { i += 4; true }
                'f' -> { i += 5; false }
                'n' -> { i += 4; null }
                else -> {
                    val start = i
                    while (i < text.length && text[i] in "-+0123456789.eE") i++
                    val raw = text.substring(start, i)
                    if ('.' in raw || 'e' in raw || 'E' in raw) raw.toDouble() else raw.toLong()
                }
            }
        }
        return readVal()
    }

    fun equal(a: Any?, b: Any?): Boolean = when {
        a is Map<*, *> && b is Map<*, *> ->
            a.keys == b.keys && a.keys.all { equal(a[it], b[it]) }
        a is List<*> && b is List<*> ->
            a.size == b.size && a.indices.all { equal(a[it], b[it]) }
        a is Number && b is Number -> a.toDouble() == b.toDouble()
        else -> a == b
    }

    fun stringify(v: Any?): String = when (v) {
        null -> "null"
        is Boolean -> v.toString()
        is Number -> v.toString()
        is String -> buildString {
            append('"')
            for (c in v) when (c) {
                '"' -> append("\\\"")
                '\\' -> append("\\\\")
                '\r' -> append("\\r")
                '\n' -> append("\\n")
                '\t' -> append("\\t")
                '\b' -> append("\\b")
                '\u000C' -> append("\\f")
                else -> if (c.code < 0x20) append("\\u%04x".format(c.code)) else append(c)
            }
            append('"')
        }
        is List<*> -> v.joinToString(",", "[", "]") { stringify(it) }
        is Map<*, *> -> v.entries.joinToString(",", "{", "}") { (k, valItem) ->
            "${stringify(k.toString())}:${stringify(valItem)}"
        }
        else -> error("unsupported value ${v::class}")
    }
}
