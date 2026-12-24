package com.tafftracker.taffcam.rtc

import java.nio.charset.StandardCharsets
import java.security.MessageDigest

/**
 * Redacted pairing errors. Neither [message] nor [toString] echoes IP addresses,
 * invite tokens, device credentials, cert fingerprints, signatures, public keys,
 * session/device IDs, or raw JSON text.
 */
sealed class PairingError(val code: String, val message: String) {
    data class TooLarge(val bytes: Int, val limit: Int) : PairingError(
        "too_large",
        "message of $bytes bytes exceeds the $limit byte limit"
    )
    data object Malformed : PairingError("malformed", "message is not valid JSON")
    data object UnsupportedVersion : PairingError(
        "unsupported_version",
        "unsupported pairing version; this client speaks v${PairingConstants.PROTOCOL_VERSION}"
    )
    data object UnknownType : PairingError("unknown_type", "unknown pairing message type")
    data object WrongType : PairingError("wrong_type", "unexpected pairing message type")
    data class InvalidField(val fieldName: String) : PairingError(
        "invalid_field",
        "field `$fieldName` is missing or invalid"
    )
    data object Expired : PairingError("expired_invitation", "pairing invitation has expired")
    data object PinMismatch : PairingError("pin_mismatch", "server certificate pin mismatch")
    data object SessionMismatch : PairingError("session_mismatch", "pairing session mismatch")
    data object InvalidState : PairingError("invalid_state", "invalid pairing flow state")
}

sealed class PairingResult<out T> {
    data class Ok<out T>(val value: T) : PairingResult<T>()
    data class Err(val error: PairingError) : PairingResult<Nothing>()
}

object PairingConstants {
    const val PROTOCOL_VERSION: Long = 1L
    const val MAX_QR_BYTES: Int = 1024
    const val MAX_HANDSHAKE_BYTES: Int = 4096
    const val MAX_ID_BYTES: Int = 64
    const val CERT_SHA256_BYTES: Int = 32
    const val INVITE_BYTES: Int = 32
    const val CHALLENGE_BYTES: Int = 32
    const val P256_PUBLIC_KEY_BYTES: Int = 65
    const val MAX_DER_SIGNATURE_BYTES: Int = 72
    const val MAX_REASON_CODE_BYTES: Int = 64
    const val MAX_JSON_DEPTH: Int = 16
    val PAIRING_DOMAIN: ByteArray = "taff-rtc-pair-v1\u0000".toByteArray(StandardCharsets.UTF_8)
}

/**
 * QR pairing payload matching `signalling.rs`:
 * `{"v":1,"ws_endpoint":"wss://<ipv4>:<port>/rtc","cert_sha256":"<b64url 32B>","invite":"<b64url 32B>","expires_at_ns":"<i64>"}`.
 */
class QrPayload(
    val version: Long = PairingConstants.PROTOCOL_VERSION,
    val wsEndpoint: String,
    certSha256: ByteArray,
    invite: ByteArray,
    val expiresAtNs: Long
) {
    private val certSha256Internal: ByteArray = certSha256.copyOf()
    private val inviteInternal: ByteArray = invite.copyOf()

    init {
        require(version == PairingConstants.PROTOCOL_VERSION) { "unsupported pairing version" }
        require(PairingValidation.isValidWsEndpoint(wsEndpoint)) { "invalid ws_endpoint" }
        require(certSha256Internal.size == PairingConstants.CERT_SHA256_BYTES) { "invalid cert_sha256 length" }
        require(inviteInternal.size == PairingConstants.INVITE_BYTES) { "invalid invite length" }
    }

    fun certSha256Bytes(): ByteArray = certSha256Internal.copyOf()

    fun inviteBytes(): ByteArray = inviteInternal.copyOf()

    fun isExpired(nowNs: Long): Boolean = nowNs >= expiresAtNs

    fun encode(): PairingResult<String> {
        val obj = linkedMapOf<String, PairingJson>(
            "v" to PairingJson.Num(version.toString(), isIntegral = true),
            "ws_endpoint" to PairingJson.Str(wsEndpoint),
            "cert_sha256" to PairingJson.Str(Base64Url.encodeNoPad(certSha256Internal)),
            "invite" to PairingJson.Str(Base64Url.encodeNoPad(inviteInternal)),
            "expires_at_ns" to PairingJson.Str(expiresAtNs.toString())
        )
        val encoded = PairingJsonCodec.stringify(PairingJson.Obj(obj))
        val byteLen = encoded.pairingUtf8Size()
        if (byteLen > PairingConstants.MAX_QR_BYTES) {
            return PairingResult.Err(PairingError.TooLarge(byteLen, PairingConstants.MAX_QR_BYTES))
        }
        return PairingResult.Ok(encoded)
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is QrPayload) return false
        return version == other.version &&
            wsEndpoint == other.wsEndpoint &&
            certSha256Internal.contentEquals(other.certSha256Internal) &&
            inviteInternal.contentEquals(other.inviteInternal) &&
            expiresAtNs == other.expiresAtNs
    }

    override fun hashCode(): Int {
        var result = version.hashCode()
        result = 31 * result + wsEndpoint.hashCode()
        result = 31 * result + certSha256Internal.contentHashCode()
        result = 31 * result + inviteInternal.contentHashCode()
        result = 31 * result + expiresAtNs.hashCode()
        return result
    }

    override fun toString(): String =
        "QrPayload(v=$version, wsEndpoint=[redacted], certSha256=[redacted], invite=[redacted], expiresAtNs=$expiresAtNs)"

    companion object {
        fun decode(text: String): PairingResult<QrPayload> {
            val byteLen = text.pairingUtf8Size()
            if (byteLen > PairingConstants.MAX_QR_BYTES) {
                return PairingResult.Err(PairingError.TooLarge(byteLen, PairingConstants.MAX_QR_BYTES))
            }
            val map = (PairingJsonCodec.parse(text) as? PairingJson.Obj)?.entries
                ?: return PairingResult.Err(PairingError.Malformed)
            val version = map["v"]?.asStrictULong()
                ?: return PairingResult.Err(PairingError.InvalidField("v"))
            if (version != PairingConstants.PROTOCOL_VERSION.toULong()) {
                return PairingResult.Err(PairingError.UnsupportedVersion)
            }
            val endpoint = map["ws_endpoint"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("ws_endpoint"))
            if (!PairingValidation.isValidWsEndpoint(endpoint)) {
                return PairingResult.Err(PairingError.InvalidField("ws_endpoint"))
            }
            val certText = map["cert_sha256"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("cert_sha256"))
            val certBytes = Base64Url.decodeExactNoPad(certText, PairingConstants.CERT_SHA256_BYTES)
                ?: return PairingResult.Err(PairingError.InvalidField("cert_sha256"))
            val inviteText = map["invite"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("invite"))
            val inviteBytes = Base64Url.decodeExactNoPad(inviteText, PairingConstants.INVITE_BYTES)
                ?: return PairingResult.Err(PairingError.InvalidField("invite"))
            val expiresText = map["expires_at_ns"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("expires_at_ns"))
            val expiresAtNs = PairingValidation.parseStrictI64(expiresText)
                ?: return PairingResult.Err(PairingError.InvalidField("expires_at_ns"))
            return PairingResult.Ok(
                QrPayload(
                    version = PairingConstants.PROTOCOL_VERSION,
                    wsEndpoint = endpoint,
                    certSha256 = certBytes,
                    invite = inviteBytes,
                    expiresAtNs = expiresAtNs
                )
            )
        }
    }
}

/**
 * SHA-256 DER certificate pin using constant-time digest comparison.
 * [toString] never exposes the pin bytes.
 */
class CertificatePin(expectedSha256: ByteArray) {
    private val expectedInternal: ByteArray = expectedSha256.copyOf()

    init {
        require(expectedInternal.size == PairingConstants.CERT_SHA256_BYTES) {
            "expected cert_sha256 must be ${PairingConstants.CERT_SHA256_BYTES} bytes"
        }
    }

    fun bytes(): ByteArray = expectedInternal.copyOf()

    fun verify(certDer: ByteArray): Boolean = verify(certDer, expectedInternal)

    fun matchesSha256(actualSha256: ByteArray): Boolean =
        actualSha256.size == PairingConstants.CERT_SHA256_BYTES &&
            constantTimeEquals(actualSha256, expectedInternal)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is CertificatePin) return false
        return constantTimeEquals(expectedInternal, other.expectedInternal)
    }

    override fun hashCode(): Int = expectedInternal.contentHashCode()

    override fun toString(): String = "CertificatePin([redacted 32B])"

    companion object {
        fun sha256(certDer: ByteArray): ByteArray =
            MessageDigest.getInstance("SHA-256").digest(certDer)

        fun constantTimeEquals(a: ByteArray, b: ByteArray): Boolean {
            if (a.size != b.size) return false
            var diff = 0
            for (i in a.indices) {
                diff = diff or (a[i].toInt() xor b[i].toInt())
            }
            return diff == 0
        }

        fun verify(certDer: ByteArray, expectedSha256: ByteArray): Boolean {
            if (certDer.isEmpty() || expectedSha256.size != PairingConstants.CERT_SHA256_BYTES) {
                return false
            }
            return constantTimeEquals(sha256(certDer), expectedSha256)
        }
    }
}

/**
 * Builds the exact domain-separated signing payload matching `signalling.rs`:
 * `b"taff-rtc-pair-v1\0" || cert_sha256[32] || session_id_len(u16 BE) || session_id_bytes || challenge[32] || device_id_len(u16 BE) || device_id_bytes`.
 */
fun buildPairingSigningMessage(
    certSha256: ByteArray,
    sessionId: String,
    challenge: ByteArray,
    deviceId: String
): ByteArray {
    require(certSha256.size == PairingConstants.CERT_SHA256_BYTES) { "invalid cert_sha256 length" }
    require(challenge.size == PairingConstants.CHALLENGE_BYTES) { "invalid challenge length" }
    require(PairingValidation.isValidId(sessionId)) { "invalid session id" }
    require(PairingValidation.isValidId(deviceId)) { "invalid device id" }

    val sessionBytes = sessionId.toByteArray(StandardCharsets.UTF_8)
    val deviceBytes = deviceId.toByteArray(StandardCharsets.UTF_8)
    val domain = PairingConstants.PAIRING_DOMAIN
    val totalLen = domain.size + certSha256.size + 2 + sessionBytes.size + challenge.size + 2 + deviceBytes.size
    val out = ByteArray(totalLen)
    var pos = 0

    domain.copyInto(out, destinationOffset = pos); pos += domain.size
    certSha256.copyInto(out, destinationOffset = pos); pos += certSha256.size
    out[pos++] = ((sessionBytes.size ushr 8) and 0xFF).toByte()
    out[pos++] = (sessionBytes.size and 0xFF).toByte()
    sessionBytes.copyInto(out, destinationOffset = pos); pos += sessionBytes.size
    challenge.copyInto(out, destinationOffset = pos); pos += challenge.size
    out[pos++] = ((deviceBytes.size ushr 8) and 0xFF).toByte()
    out[pos++] = (deviceBytes.size and 0xFF).toByte()
    deviceBytes.copyInto(out, destinationOffset = pos)
    return out
}

enum class PairStatus(val wireName: String) {
    ACCEPTED("accepted"),
    PENDING("pending"),
    DENIED("denied");

    companion object {
        fun parse(text: String): PairStatus? = entries.firstOrNull { it.wireName == text }
    }
}

enum class PairReasonCode(val wireName: String) {
    UNSUPPORTED_VERSION("unsupported_version"),
    MALFORMED("malformed"),
    SESSION_MISMATCH("session_mismatch"),
    INVALID_PUBLIC_KEY("invalid_public_key"),
    INVALID_SIGNATURE("invalid_signature"),
    MISSING_INVITATION("missing_invitation"),
    INVALID_INVITATION("invalid_invitation"),
    EXPIRED_INVITATION("expired_invitation"),
    REPLAYED_INVITATION("replayed_invitation"),
    UNKNOWN_DEVICE("unknown_device"),
    IDENTITY_CHANGED("identity_changed"),
    REVOKED("revoked"),
    DENIED("denied"),
    TOO_MANY_DEVICES("too_many_devices"),
    TOO_MANY_PENDING("too_many_pending"),
    UNKNOWN("unknown");

    companion object {
        fun parse(text: String): PairReasonCode =
            entries.firstOrNull { it != UNKNOWN && it.wireName == text } ?: UNKNOWN
    }
}

/** Server -> Phone pairing challenge (`pair_challenge`). [toString] redacts session and nonce. */
class PairChallenge(
    val session: String,
    challenge: ByteArray
) {
    private val challengeInternal: ByteArray = challenge.copyOf()

    init {
        require(PairingValidation.isValidId(session)) { "invalid session id" }
        require(challengeInternal.size == PairingConstants.CHALLENGE_BYTES) { "invalid challenge length" }
    }

    fun challengeBytes(): ByteArray = challengeInternal.copyOf()

    fun encode(): PairingResult<String> {
        val obj = linkedMapOf<String, PairingJson>(
            "v" to PairingJson.Num(PairingConstants.PROTOCOL_VERSION.toString(), isIntegral = true),
            "type" to PairingJson.Str(WIRE_TYPE),
            "session" to PairingJson.Str(session),
            "challenge" to PairingJson.Str(Base64Url.encodeNoPad(challengeInternal))
        )
        return PairingHandshakeCodec.encodeBounded(obj)
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PairChallenge) return false
        return session == other.session && challengeInternal.contentEquals(other.challengeInternal)
    }

    override fun hashCode(): Int = 31 * session.hashCode() + challengeInternal.contentHashCode()

    override fun toString(): String = "PairChallenge(v=1, session=[redacted], challenge=[redacted 32B])"

    companion object {
        const val WIRE_TYPE = "pair_challenge"

        fun decode(text: String): PairingResult<PairChallenge> {
            val header = PairingHandshakeCodec.parseHeader(text, WIRE_TYPE)
            if (header is PairingResult.Err) return header
            val (session, map) = (header as PairingResult.Ok).value
            val challengeText = map["challenge"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("challenge"))
            val challengeBytes = Base64Url.decodeExactNoPad(challengeText, PairingConstants.CHALLENGE_BYTES)
                ?: return PairingResult.Err(PairingError.InvalidField("challenge"))
            return PairingResult.Ok(PairChallenge(session = session, challenge = challengeBytes))
        }
    }
}

/**
 * Phone -> Server pairing request (`pair_request`).
 * Omits `invite` on wire for returning connections. [toString] redacts all identifiers and credentials.
 */
class PairRequest(
    val session: String,
    val deviceId: String,
    publicKey: ByteArray,
    signature: ByteArray,
    invite: ByteArray? = null
) {
    private val publicKeyInternal: ByteArray = publicKey.copyOf()
    private val signatureInternal: ByteArray = signature.copyOf()
    private val inviteInternal: ByteArray? = invite?.copyOf()

    init {
        require(PairingValidation.isValidId(session)) { "invalid session id" }
        require(PairingValidation.isValidId(deviceId)) { "invalid device id" }
        require(PairingValidation.isUncompressedP256PublicKey(publicKeyInternal)) {
            "public_key must be 65-byte uncompressed SEC1 P-256 point"
        }
        require(signatureInternal.size in 1..PairingConstants.MAX_DER_SIGNATURE_BYTES) {
            "invalid DER signature length"
        }
        require(inviteInternal == null || inviteInternal.size == PairingConstants.INVITE_BYTES) {
            "invalid invite length"
        }
    }

    fun publicKeyBytes(): ByteArray = publicKeyInternal.copyOf()

    fun signatureBytes(): ByteArray = signatureInternal.copyOf()

    fun inviteBytes(): ByteArray? = inviteInternal?.copyOf()

    val hasInvite: Boolean
        get() = inviteInternal != null

    fun encode(): PairingResult<String> {
        val obj = linkedMapOf<String, PairingJson>(
            "v" to PairingJson.Num(PairingConstants.PROTOCOL_VERSION.toString(), isIntegral = true),
            "type" to PairingJson.Str(WIRE_TYPE),
            "session" to PairingJson.Str(session),
            "device_id" to PairingJson.Str(deviceId),
            "public_key" to PairingJson.Str(Base64Url.encodeNoPad(publicKeyInternal)),
            "signature" to PairingJson.Str(Base64Url.encodeNoPad(signatureInternal))
        )
        if (inviteInternal != null) {
            obj["invite"] = PairingJson.Str(Base64Url.encodeNoPad(inviteInternal))
        }
        return PairingHandshakeCodec.encodeBounded(obj)
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PairRequest) return false
        return session == other.session &&
            deviceId == other.deviceId &&
            publicKeyInternal.contentEquals(other.publicKeyInternal) &&
            signatureInternal.contentEquals(other.signatureInternal) &&
            (inviteInternal == null && other.inviteInternal == null ||
                inviteInternal != null && other.inviteInternal != null && inviteInternal.contentEquals(other.inviteInternal))
    }

    override fun hashCode(): Int {
        var result = session.hashCode()
        result = 31 * result + deviceId.hashCode()
        result = 31 * result + publicKeyInternal.contentHashCode()
        result = 31 * result + signatureInternal.contentHashCode()
        result = 31 * result + (inviteInternal?.contentHashCode() ?: 0)
        return result
    }

    override fun toString(): String =
        "PairRequest(v=1, session=[redacted], deviceId=[redacted], publicKey=[redacted 65B], " +
            "signature=[redacted ${signatureInternal.size}B], hasInvite=${inviteInternal != null})"

    companion object {
        const val WIRE_TYPE = "pair_request"

        fun decode(text: String): PairingResult<PairRequest> {
            val header = PairingHandshakeCodec.parseHeader(text, WIRE_TYPE)
            if (header is PairingResult.Err) return header
            val (session, map) = (header as PairingResult.Ok).value
            val deviceId = map["device_id"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("device_id"))
            if (!PairingValidation.isValidId(deviceId)) {
                return PairingResult.Err(PairingError.InvalidField("device_id"))
            }
            val pubText = map["public_key"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("public_key"))
            val pubBytes = Base64Url.decodeExactNoPad(pubText, PairingConstants.P256_PUBLIC_KEY_BYTES)
                ?: return PairingResult.Err(PairingError.InvalidField("public_key"))
            if (!PairingValidation.isUncompressedP256PublicKey(pubBytes)) {
                return PairingResult.Err(PairingError.InvalidField("public_key"))
            }
            val sigText = map["signature"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("signature"))
            val sigBytes = Base64Url.decodeNoPad(sigText)
                ?: return PairingResult.Err(PairingError.InvalidField("signature"))
            if (sigBytes.isEmpty() || sigBytes.size > PairingConstants.MAX_DER_SIGNATURE_BYTES) {
                return PairingResult.Err(PairingError.InvalidField("signature"))
            }
            val inviteBytes = if (map.containsKey("invite")) {
                val invText = map["invite"]?.asStr()
                    ?: return PairingResult.Err(PairingError.InvalidField("invite"))
                Base64Url.decodeExactNoPad(invText, PairingConstants.INVITE_BYTES)
                    ?: return PairingResult.Err(PairingError.InvalidField("invite"))
            } else {
                null
            }
            return PairingResult.Ok(
                PairRequest(
                    session = session,
                    deviceId = deviceId,
                    publicKey = pubBytes,
                    signature = sigBytes,
                    invite = inviteBytes
                )
            )
        }
    }
}

/** Server -> Phone pairing response (`pair_response`). Omits `reason_code` when `null`. */
data class PairResponse(
    val session: String,
    val status: PairStatus,
    val reasonCode: PairReasonCode? = null
) {
    init {
        require(PairingValidation.isValidId(session)) { "invalid session id" }
    }

    fun encode(): PairingResult<String> {
        val obj = linkedMapOf<String, PairingJson>(
            "v" to PairingJson.Num(PairingConstants.PROTOCOL_VERSION.toString(), isIntegral = true),
            "type" to PairingJson.Str(WIRE_TYPE),
            "session" to PairingJson.Str(session),
            "status" to PairingJson.Str(status.wireName)
        )
        if (reasonCode != null) {
            obj["reason_code"] = PairingJson.Str(reasonCode.wireName)
        }
        return PairingHandshakeCodec.encodeBounded(obj)
    }

    override fun toString(): String =
        "PairResponse(v=1, session=[redacted], status=${status.wireName}, reasonCode=${reasonCode?.wireName})"

    companion object {
        const val WIRE_TYPE = "pair_response"

        fun decode(text: String): PairingResult<PairResponse> {
            val header = PairingHandshakeCodec.parseHeader(text, WIRE_TYPE)
            if (header is PairingResult.Err) return header
            val (session, map) = (header as PairingResult.Ok).value
            val statusText = map["status"]?.asStr()
                ?: return PairingResult.Err(PairingError.InvalidField("status"))
            val status = PairStatus.parse(statusText)
                ?: return PairingResult.Err(PairingError.InvalidField("status"))
            val reasonCode = if (map.containsKey("reason_code")) {
                val reasonText = map["reason_code"]?.asStr()
                    ?: return PairingResult.Err(PairingError.InvalidField("reason_code"))
                if (reasonText.isEmpty() || reasonText.pairingUtf8Size() > PairingConstants.MAX_REASON_CODE_BYTES) {
                    return PairingResult.Err(PairingError.InvalidField("reason_code"))
                }
                PairReasonCode.parse(reasonText)
            } else {
                null
            }
            return PairingResult.Ok(PairResponse(session = session, status = status, reasonCode = reasonCode))
        }
    }
}

private object PairingHandshakeCodec {
    private val knownTypes = setOf(
        PairChallenge.WIRE_TYPE,
        PairRequest.WIRE_TYPE,
        PairResponse.WIRE_TYPE
    )

    fun parseHeader(text: String, expectedType: String): PairingResult<Pair<String, Map<String, PairingJson>>> {
        val byteLen = text.pairingUtf8Size()
        if (byteLen > PairingConstants.MAX_HANDSHAKE_BYTES) {
            return PairingResult.Err(PairingError.TooLarge(byteLen, PairingConstants.MAX_HANDSHAKE_BYTES))
        }
        val map = (PairingJsonCodec.parse(text) as? PairingJson.Obj)?.entries
            ?: return PairingResult.Err(PairingError.Malformed)
        val version = map["v"]?.asStrictULong()
            ?: return PairingResult.Err(PairingError.InvalidField("v"))
        if (version != PairingConstants.PROTOCOL_VERSION.toULong()) {
            return PairingResult.Err(PairingError.UnsupportedVersion)
        }
        val typeText = map["type"]?.asStr()
            ?: return PairingResult.Err(PairingError.InvalidField("type"))
        if (typeText !in knownTypes) {
            return PairingResult.Err(PairingError.UnknownType)
        }
        if (typeText != expectedType) {
            return PairingResult.Err(PairingError.WrongType)
        }
        val session = map["session"]?.asStr()
            ?: return PairingResult.Err(PairingError.InvalidField("session"))
        if (!PairingValidation.isValidId(session)) {
            return PairingResult.Err(PairingError.InvalidField("session"))
        }
        return PairingResult.Ok(session to map)
    }

    fun encodeBounded(obj: Map<String, PairingJson>): PairingResult<String> {
        val text = PairingJsonCodec.stringify(PairingJson.Obj(obj))
        val byteLen = text.pairingUtf8Size()
        if (byteLen > PairingConstants.MAX_HANDSHAKE_BYTES) {
            return PairingResult.Err(PairingError.TooLarge(byteLen, PairingConstants.MAX_HANDSHAKE_BYTES))
        }
        return PairingResult.Ok(text)
    }
}

enum class PairingPhase {
    AWAITING_PIN,
    PIN_VERIFIED,
    AWAITING_RESPONSE,
    PENDING_APPROVAL,
    ACCEPTED,
    DENIED
}

data class PairRequestStep(
    val request: PairRequest,
    val state: PairingFlowState
) {
    override fun toString(): String = "PairRequestStep(request=$request, state=$state)"
}

/**
 * Pure immutable client pairing state machine.
 * Enforces certificate pinning before signing, expiry before invoking signer,
 * first-pair (`invite` included) vs returning (`invite` omitted) request shape,
 * and session-bound response transitions. [toString] redacts all sensitive material.
 */
class PairingFlowState private constructor(
    private val certPin: CertificatePin,
    private val qrPayload: QrPayload?,
    val phase: PairingPhase,
    private val activeSession: String?,
    val lastReasonCode: PairReasonCode?
) {
    fun isExpired(nowNs: Long): Boolean = qrPayload?.isExpired(nowNs) ?: false

    fun checkPin(certDer: ByteArray): PairingResult<PairingFlowState> {
        if (phase != PairingPhase.AWAITING_PIN) {
            return PairingResult.Err(PairingError.InvalidState)
        }
        if (!certPin.verify(certDer)) {
            return PairingResult.Err(PairingError.PinMismatch)
        }
        return PairingResult.Ok(
            PairingFlowState(
                certPin = certPin,
                qrPayload = qrPayload,
                phase = PairingPhase.PIN_VERIFIED,
                activeSession = null,
                lastReasonCode = null
            )
        )
    }

    fun buildFirstPairRequest(
        challenge: PairChallenge,
        deviceId: String,
        publicKey: ByteArray,
        nowNs: Long,
        sign: (ByteArray) -> ByteArray
    ): PairingResult<PairRequestStep> {
        val qr = qrPayload ?: return PairingResult.Err(PairingError.InvalidState)
        if (phase != PairingPhase.PIN_VERIFIED) {
            return PairingResult.Err(PairingError.InvalidState)
        }
        if (qr.isExpired(nowNs)) {
            return PairingResult.Err(PairingError.Expired)
        }
        return buildSignedRequest(challenge, deviceId, publicKey, qr.inviteBytes(), sign)
    }

    fun buildReturningRequest(
        challenge: PairChallenge,
        deviceId: String,
        publicKey: ByteArray,
        sign: (ByteArray) -> ByteArray
    ): PairingResult<PairRequestStep> {
        if (phase != PairingPhase.PIN_VERIFIED) {
            return PairingResult.Err(PairingError.InvalidState)
        }
        return buildSignedRequest(challenge, deviceId, publicKey, null, sign)
    }

    fun handleResponse(response: PairResponse): PairingResult<PairingFlowState> {
        if (phase != PairingPhase.AWAITING_RESPONSE && phase != PairingPhase.PENDING_APPROVAL) {
            return PairingResult.Err(PairingError.InvalidState)
        }
        if (response.session != activeSession) {
            return PairingResult.Err(PairingError.SessionMismatch)
        }
        val (nextPhase, nextReason) = when (response.status) {
            PairStatus.ACCEPTED -> PairingPhase.ACCEPTED to null
            PairStatus.PENDING -> PairingPhase.PENDING_APPROVAL to response.reasonCode
            PairStatus.DENIED -> PairingPhase.DENIED to response.reasonCode
        }
        return PairingResult.Ok(
            PairingFlowState(
                certPin = certPin,
                qrPayload = qrPayload,
                phase = nextPhase,
                activeSession = activeSession,
                lastReasonCode = nextReason
            )
        )
    }

    private fun buildSignedRequest(
        challenge: PairChallenge,
        deviceId: String,
        publicKey: ByteArray,
        invite: ByteArray?,
        sign: (ByteArray) -> ByteArray
    ): PairingResult<PairRequestStep> {
        if (!PairingValidation.isValidId(deviceId)) {
            return PairingResult.Err(PairingError.InvalidField("device_id"))
        }
        if (!PairingValidation.isUncompressedP256PublicKey(publicKey)) {
            return PairingResult.Err(PairingError.InvalidField("public_key"))
        }
        val message = buildPairingSigningMessage(
            certSha256 = certPin.bytes(),
            sessionId = challenge.session,
            challenge = challenge.challengeBytes(),
            deviceId = deviceId
        )
        val signature = sign(message)
        if (signature.isEmpty() || signature.size > PairingConstants.MAX_DER_SIGNATURE_BYTES) {
            return PairingResult.Err(PairingError.InvalidField("signature"))
        }
        val request = PairRequest(
            session = challenge.session,
            deviceId = deviceId,
            publicKey = publicKey,
            signature = signature,
            invite = invite
        )
        val next = PairingFlowState(
            certPin = certPin,
            qrPayload = qrPayload,
            phase = PairingPhase.AWAITING_RESPONSE,
            activeSession = challenge.session,
            lastReasonCode = null
        )
        return PairingResult.Ok(PairRequestStep(request = request, state = next))
    }

    override fun toString(): String =
        "PairingFlowState(phase=$phase, hasInvite=${qrPayload != null}, " +
            "session=${if (activeSession != null) "[redacted]" else "none"}, " +
            "lastReasonCode=${lastReasonCode?.wireName})"

    companion object {
        fun forFirstPair(qrPayload: QrPayload): PairingFlowState = PairingFlowState(
            certPin = CertificatePin(qrPayload.certSha256Bytes()),
            qrPayload = qrPayload,
            phase = PairingPhase.AWAITING_PIN,
            activeSession = null,
            lastReasonCode = null
        )

        fun forReturning(certPin: CertificatePin): PairingFlowState = PairingFlowState(
            certPin = certPin,
            qrPayload = null,
            phase = PairingPhase.AWAITING_PIN,
            activeSession = null,
            lastReasonCode = null
        )
    }
}

private object PairingValidation {
    fun isValidId(id: String): Boolean {
        if (id.isEmpty() || id.length > PairingConstants.MAX_ID_BYTES) return false
        return id.all {
            it in 'A'..'Z' || it in 'a'..'z' || it in '0'..'9' || it == '.' || it == '_' || it == '-'
        }
    }

    fun isUncompressedP256PublicKey(bytes: ByteArray): Boolean =
        bytes.size == PairingConstants.P256_PUBLIC_KEY_BYTES && bytes[0] == 0x04.toByte()

    fun isValidWsEndpoint(endpoint: String): Boolean {
        if (!endpoint.startsWith("wss://") || !endpoint.endsWith("/rtc")) return false
        val authority = endpoint.substring("wss://".length, endpoint.length - "/rtc".length)
        if (authority.isEmpty() || authority.any { it == '@' || it == '/' || it == '?' || it == '#' || it == '[' || it == ']' }) {
            return false
        }
        val colon = authority.indexOf(':')
        if (colon <= 0 || colon != authority.lastIndexOf(':')) return false
        val host = authority.substring(0, colon)
        val portText = authority.substring(colon + 1)
        return isStrictIpv4(host) && isStrictPort(portText)
    }

    private fun isStrictIpv4(text: String): Boolean {
        val parts = text.split('.')
        if (parts.size != 4) return false
        for (part in parts) {
            if (part.isEmpty() || part.length > 3) return false
            if (part.length > 1 && part[0] == '0') return false
            if (!part.all { it in '0'..'9' }) return false
            if (part.toInt() !in 0..255) return false
        }
        return true
    }

    private fun isStrictPort(text: String): Boolean {
        if (text.isEmpty() || text.length > 5 || text[0] == '0') return false
        if (!text.all { it in '0'..'9' }) return false
        val port = text.toIntOrNull() ?: return false
        return port in 1..65535
    }

    fun parseStrictI64(text: String): Long? {
        if (text.isEmpty()) return null
        val start = if (text[0] == '-') 1 else 0
        if (start >= text.length) return null
        if (start == 1 && text[1] == '0') return null
        if (text.length - start > 1 && text[start] == '0') return null
        for (i in start until text.length) {
            if (text[i] !in '0'..'9') return null
        }
        return text.toLongOrNull()
    }
}

/**
 * Strict RFC 4648 base64url encoder/decoder without padding (`[A-Za-z0-9\-_]`).
 * Rejects padding, whitespace, invalid characters, and non-zero trailing unused bits.
 */
private object Base64Url {
    private const val ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"

    private val decodeTable = IntArray(128) { -1 }.apply {
        for (i in ALPHABET.indices) {
            this[ALPHABET[i].code] = i
        }
    }

    fun encodeNoPad(bytes: ByteArray): String {
        val out = StringBuilder((bytes.size * 4 + 2) / 3)
        var i = 0
        while (i < bytes.size) {
            val b0 = bytes[i].toInt() and 0xFF
            val rem = bytes.size - i
            val b1 = if (rem > 1) bytes[i + 1].toInt() and 0xFF else 0
            val b2 = if (rem > 2) bytes[i + 2].toInt() and 0xFF else 0
            val triple = (b0 shl 16) or (b1 shl 8) or b2
            out.append(ALPHABET[(triple ushr 18) and 0x3F])
            out.append(ALPHABET[(triple ushr 12) and 0x3F])
            if (rem > 1) out.append(ALPHABET[(triple ushr 6) and 0x3F])
            if (rem > 2) out.append(ALPHABET[triple and 0x3F])
            i += 3
        }
        return out.toString()
    }

    fun decodeNoPad(text: String): ByteArray? {
        val len = text.length
        if (len % 4 == 1) return null
        val outLen = (len * 3) / 4
        val out = ByteArray(outLen)
        var inIdx = 0
        var outIdx = 0
        while (inIdx < len) {
            val rem = len - inIdx
            val c0 = decodeChar(text[inIdx]) ?: return null
            val c1 = decodeChar(text[inIdx + 1]) ?: return null
            val c2 = if (rem >= 3) decodeChar(text[inIdx + 2]) ?: return null else 0
            val c3 = if (rem >= 4) decodeChar(text[inIdx + 3]) ?: return null else 0
            if (rem == 2 && (c1 and 0x0F) != 0) return null
            if (rem == 3 && (c2 and 0x03) != 0) return null
            val triple = (c0 shl 18) or (c1 shl 12) or (c2 shl 6) or c3
            out[outIdx++] = ((triple ushr 16) and 0xFF).toByte()
            if (rem >= 3) out[outIdx++] = ((triple ushr 8) and 0xFF).toByte()
            if (rem >= 4) out[outIdx++] = (triple and 0xFF).toByte()
            inIdx += 4
        }
        return out
    }

    fun decodeExactNoPad(text: String, expectedBytes: Int): ByteArray? {
        val expectedChars = (expectedBytes * 4 + 2) / 3
        if (text.length != expectedChars) return null
        val decoded = decodeNoPad(text) ?: return null
        return if (decoded.size == expectedBytes) decoded else null
    }

    private fun decodeChar(ch: Char): Int? {
        val code = ch.code
        if (code >= 128) return null
        val value = decodeTable[code]
        return if (value >= 0) value else null
    }
}

private fun String.pairingUtf8Size(): Int = toByteArray(StandardCharsets.UTF_8).size

private sealed class PairingJson {
    data class Obj(val entries: Map<String, PairingJson>) : PairingJson()
    data class Arr(val items: List<PairingJson>) : PairingJson()
    data class Str(val value: String) : PairingJson()
    data class Num(val raw: String, val isIntegral: Boolean) : PairingJson()
    data class Bool(val value: Boolean) : PairingJson()
    data object Null : PairingJson()

    fun asStr(): String? = (this as? Str)?.value

    fun asStrictULong(): ULong? {
        val n = this as? Num ?: return null
        if (!n.isIntegral || n.raw.startsWith('-')) return null
        return n.raw.toULongOrNull()
    }
}

private object PairingJsonCodec {
    fun parse(text: String): PairingJson? {
        val parser = Parser(text)
        val value = parser.readValue(0) ?: return null
        parser.skipWhitespace()
        return if (parser.isAtEnd()) value else null
    }

    fun stringify(value: PairingJson): String {
        val sb = StringBuilder()
        write(value, sb)
        return sb.toString()
    }

    private fun write(value: PairingJson, sb: StringBuilder) {
        when (value) {
            is PairingJson.Obj -> {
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
            is PairingJson.Arr -> {
                sb.append('[')
                value.items.forEachIndexed { idx, item ->
                    if (idx > 0) sb.append(',')
                    write(item, sb)
                }
                sb.append(']')
            }
            is PairingJson.Str -> writeString(value.value, sb)
            is PairingJson.Num -> sb.append(value.raw)
            is PairingJson.Bool -> sb.append(if (value.value) "true" else "false")
            PairingJson.Null -> sb.append("null")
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

        fun readValue(depth: Int): PairingJson? {
            if (depth > PairingConstants.MAX_JSON_DEPTH) return null
            skipWhitespace()
            if (pos >= s.length) return null
            return when (s[pos]) {
                '{' -> readObject(depth + 1)
                '[' -> readArray(depth + 1)
                '"' -> readString()?.let(PairingJson::Str)
                't' -> readLiteral("true", PairingJson.Bool(true))
                'f' -> readLiteral("false", PairingJson.Bool(false))
                'n' -> readLiteral("null", PairingJson.Null)
                '-', in '0'..'9' -> readNumber()
                else -> null
            }
        }

        private fun readObject(depth: Int): PairingJson.Obj? {
            if (depth > PairingConstants.MAX_JSON_DEPTH) return null
            pos++
            skipWhitespace()
            val map = linkedMapOf<String, PairingJson>()
            if (pos < s.length && s[pos] == '}') {
                pos++
                return PairingJson.Obj(map)
            }
            while (pos < s.length) {
                skipWhitespace()
                if (pos >= s.length || s[pos] != '"') return null
                val key = readString() ?: return null
                if (map.containsKey(key)) return null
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
                        return PairingJson.Obj(map)
                    }
                    else -> return null
                }
            }
            return null
        }

        private fun readArray(depth: Int): PairingJson.Arr? {
            if (depth > PairingConstants.MAX_JSON_DEPTH) return null
            pos++
            skipWhitespace()
            val items = mutableListOf<PairingJson>()
            if (pos < s.length && s[pos] == ']') {
                pos++
                return PairingJson.Arr(items)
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
                        return PairingJson.Arr(items)
                    }
                    else -> return null
                }
            }
            return null
        }

        private fun readString(): String? {
            pos++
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

        private fun readLiteral(literal: String, value: PairingJson): PairingJson? {
            if (!s.startsWith(literal, pos)) return null
            pos += literal.length
            return value
        }

        private fun readNumber(): PairingJson.Num? {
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
            return PairingJson.Num(s.substring(start, pos), isIntegral = isIntegral)
        }
    }
}
