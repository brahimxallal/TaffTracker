package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RtcPairingTest {

    private val sampleCertSha256 = ByteArray(32) { i -> (i + 1).toByte() }
    private val sampleInvite = ByteArray(32) { i -> (0xA0 + i).toByte() }
    private val sampleCertB64 = "AQIDBAUGBwgJCgsMDQ4PEBESExQVFhcYGRobHB0eHyA"
    private val sampleInviteB64 = "oKGio6SlpqeoqaqrrK2ur7CxsrO0tba3uLm6u7y9vr8"
    private val sampleEndpoint = "wss://192.0.2.10:8443/rtc"
    private val sampleExpiresNs = 1_735_689_600_000_000_000L

    @Test
    fun validQrPayloadRoundTripsAndRedactsToString() {
        val raw = """{"v":1,"ws_endpoint":"$sampleEndpoint","cert_sha256":"$sampleCertB64","invite":"$sampleInviteB64","expires_at_ns":"$sampleExpiresNs"}"""
        val decoded = QrPayload.decode(raw)
        assertTrue("expected Ok, got $decoded", decoded is PairingResult.Ok)
        val qr = (decoded as PairingResult.Ok).value
        assertEquals(1L, qr.version)
        assertEquals(sampleEndpoint, qr.wsEndpoint)
        assertArrayEquals(sampleCertSha256, qr.certSha256Bytes())
        assertArrayEquals(sampleInvite, qr.inviteBytes())
        assertEquals(sampleExpiresNs, qr.expiresAtNs)

        val encoded = qr.encode()
        assertTrue("expected Ok, got $encoded", encoded is PairingResult.Ok)
        assertEquals(raw, (encoded as PairingResult.Ok).value)

        val text = qr.toString()
        assertFalse("toString leaked endpoint IP", text.contains("192.0.2.10"))
        assertFalse("toString leaked endpoint", text.contains(sampleEndpoint))
        assertFalse("toString leaked cert pin", text.contains(sampleCertB64))
        assertFalse("toString leaked invite", text.contains(sampleInviteB64))
    }

    @Test
    fun invalidQrPayloadsAndExpiryRejectedWithoutLeakingSecrets() {
        fun qrJson(
            v: String = "1",
            endpoint: String = sampleEndpoint,
            cert: String = sampleCertB64,
            invite: String = sampleInviteB64,
            expires: String = "\"$sampleExpiresNs\""
        ): String = """{"v":$v,"ws_endpoint":"$endpoint","cert_sha256":"$cert","invite":"$invite","expires_at_ns":$expires}"""

        val oversize = "x".repeat(PairingConstants.MAX_QR_BYTES + 1)
        assertEquals(
            PairingError.TooLarge(PairingConstants.MAX_QR_BYTES + 1, PairingConstants.MAX_QR_BYTES),
            (QrPayload.decode(oversize) as PairingResult.Err).error
        )
        val utf8Oversize = "€".repeat(PairingConstants.MAX_QR_BYTES / 3 + 1)
        assertTrue((QrPayload.decode(utf8Oversize) as PairingResult.Err).error is PairingError.TooLarge)

        assertEquals(PairingError.UnsupportedVersion, (QrPayload.decode(qrJson(v = "2")) as PairingResult.Err).error)
        assertEquals(PairingError.InvalidField("v"), (QrPayload.decode(qrJson(v = "1.0")) as PairingResult.Err).error)
        assertEquals(PairingError.Malformed, (QrPayload.decode(qrJson() + " trailing") as PairingResult.Err).error)
        val dupKey = """{"v":1,"v":1,"ws_endpoint":"$sampleEndpoint","cert_sha256":"$sampleCertB64","invite":"$sampleInviteB64","expires_at_ns":"10"}"""
        assertEquals(PairingError.Malformed, (QrPayload.decode(dupKey) as PairingResult.Err).error)

        val badEndpoints = listOf(
            "ws://192.0.2.10:8443/rtc",
            "wss://example.com:8443/rtc",
            "wss://[::1]:8443/rtc",
            "wss://192.0.2.10:8443/other",
            "wss://192.0.2.10:8443/rtc?token=secret",
            "wss://192.0.2.10:8443/rtc#frag",
            "wss://user@192.0.2.10:8443/rtc",
            "wss://192.0.02.10:8443/rtc",
            "wss://256.0.2.10:8443/rtc",
            "wss://192.0.2.10:0/rtc",
            "wss://192.0.2.10:65536/rtc",
            "wss://192.0.2.10:08443/rtc",
            "wss://192.0.2.10/rtc"
        )
        for (ep in badEndpoints) {
            val err = (QrPayload.decode(qrJson(endpoint = ep)) as PairingResult.Err).error
            assertEquals("endpoint=$ep", PairingError.InvalidField("ws_endpoint"), err)
            assertFalse("error leaked endpoint", err.message.contains("192.0.2.10") || err.toString().contains("secret"))
        }

        // Non-canonical trailing bit on 43-char 32-byte base64url ('A' -> 'B'), padding, standard alphabet, short.
        val nonCanonicalCert = sampleCertB64.dropLast(1) + "B"
        val badB64 = listOf(nonCanonicalCert, "$sampleCertB64=", "short", sampleCertB64.dropLast(1) + "+")
        for (b in badB64) {
            val errCert = (QrPayload.decode(qrJson(cert = b)) as PairingResult.Err).error
            assertEquals(PairingError.InvalidField("cert_sha256"), errCert)
            assertFalse("error leaked cert", errCert.toString().contains(b))
            val errInv = (QrPayload.decode(qrJson(invite = b)) as PairingResult.Err).error
            assertEquals(PairingError.InvalidField("invite"), errInv)
            assertFalse("error leaked invite", errInv.toString().contains(b))
        }

        val badExpires = listOf("123", "\"+123\"", "\"00\"", "\"-0\"", "\"abc\"", "\"99999999999999999999\"")
        for (exp in badExpires) {
            assertEquals(
                "expires=$exp",
                PairingError.InvalidField("expires_at_ns"),
                (QrPayload.decode(qrJson(expires = exp)) as PairingResult.Err).error
            )
        }

        val valid = (QrPayload.decode(qrJson()) as PairingResult.Ok).value
        assertFalse(valid.isExpired(sampleExpiresNs - 1L))
        assertTrue(valid.isExpired(sampleExpiresNs))
        assertTrue(valid.isExpired(sampleExpiresNs + 1L))
    }

    @Test
    fun certificatePinVerifiesSha256InConstantTimeAndRedactsToString() {
        // FIPS 180-4 SHA-256("abc")
        val derBytes = "abc".toByteArray(Charsets.UTF_8)
        val expectedHex = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        val expectedPinBytes = hexToBytes(expectedHex)

        assertArrayEquals(expectedPinBytes, CertificatePin.sha256(derBytes))
        val pin = CertificatePin(expectedPinBytes)
        assertTrue(pin.verify(derBytes))
        assertTrue(CertificatePin.verify(derBytes, expectedPinBytes))

        val singleBitFlip = expectedPinBytes.copyOf().also { it[31] = (it[31].toInt() xor 1).toByte() }
        assertFalse(CertificatePin.verify(derBytes, singleBitFlip))
        assertFalse(pin.verify("abd".toByteArray(Charsets.UTF_8)))
        assertFalse(pin.verify(ByteArray(0)))
        assertFalse(CertificatePin.verify(derBytes, ByteArray(31)))
        assertTrue(CertificatePin.constantTimeEquals(expectedPinBytes, expectedPinBytes.copyOf()))
        assertFalse(CertificatePin.constantTimeEquals(expectedPinBytes, singleBitFlip))
        assertFalse(CertificatePin.constantTimeEquals(expectedPinBytes, ByteArray(31)))

        val text = pin.toString()
        assertFalse("toString leaked hex pin", text.contains(expectedHex.take(12)))
    }

    @Test
    fun pairingSigningMessageMatchesExactDomainSeparatedWireBytes() {
        val cert = ByteArray(32) { i -> (i + 1).toByte() }
        val challenge = ByteArray(32) { i -> (0x21 + i).toByte() }
        val actual = buildPairingSigningMessage(
            certSha256 = cert,
            sessionId = "s-1",
            challenge = challenge,
            deviceId = "ph_9.a"
        )
        val expectedHex = buildString {
            append("746166662d7274632d706169722d763100") // "taff-rtc-pair-v1\0" (17B)
            append("0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20") // cert_sha256 (32B)
            append("0003") // session_id len (u16 BE)
            append("732d31") // "s-1"
            append("2122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f40") // challenge (32B)
            append("0006") // device_id len (u16 BE)
            append("70685f392e61") // "ph_9.a"
        }
        val expected = hexToBytes(expectedHex)
        assertEquals(94, actual.size)
        assertArrayEquals(expected, actual)

        // Domain-separation guard: shifting boundary between sessionId and deviceId must differ.
        val shifted = buildPairingSigningMessage(cert, "s-1p", challenge, "h_9.a")
        assertFalse(actual.contentEquals(shifted))

        // Invalid inputs rejected without echoing values.
        val badCalls = listOf<() -> Unit>(
            { buildPairingSigningMessage(ByteArray(31), "s-1", challenge, "ph_9.a") },
            { buildPairingSigningMessage(cert, "", challenge, "ph_9.a") },
            { buildPairingSigningMessage(cert, "bad/id", challenge, "ph_9.a") },
            { buildPairingSigningMessage(cert, "s".repeat(65), challenge, "ph_9.a") },
            { buildPairingSigningMessage(cert, "s-1", ByteArray(33), "ph_9.a") },
            { buildPairingSigningMessage(cert, "s-1", challenge, "") },
            { buildPairingSigningMessage(cert, "s-1", challenge, "dev secret") },
            { buildPairingSigningMessage(cert, "s-1", challenge, "d".repeat(65)) }
        )
        for (call in badCalls) {
            val thrown = try {
                call()
                null
            } catch (e: IllegalArgumentException) {
                e
            }
            assertTrue("expected IllegalArgumentException", thrown != null)
            assertFalse(thrown!!.message.orEmpty().contains("secret"))
        }
    }

    @Test
    fun pairingHandshakeMessagesRoundTripValidateAndRedact() {
        val challengeBytes = ByteArray(32) { i -> (0x21 + i).toByte() }
        val pubKey = ByteArray(65).also {
            it[0] = 0x04
            for (i in 1 until 65) it[i] = (i + 7).toByte()
        }
        val signature = ByteArray(70).also {
            it[0] = 0x30
            it[1] = 0x44
            for (i in 2 until 70) it[i] = (0x50 + i).toByte()
        }

        // PairChallenge
        val challenge = PairChallenge(session = "sess-01", challenge = challengeBytes)
        val challengeJson = (challenge.encode() as PairingResult.Ok).value
        val challengeDecoded = (PairChallenge.decode(challengeJson) as PairingResult.Ok).value
        assertEquals(challenge, challengeDecoded)
        assertFalse(challenge.toString().contains("ISIiIyQl"))
        assertFalse(challenge.toString().contains("sess-01"))
        assertEquals(
            PairingError.InvalidField("challenge"),
            (PairChallenge.decode("""{"v":1,"type":"pair_challenge","session":"sess-01","challenge":"short"}""") as PairingResult.Err).error
        )
        assertEquals(
            PairingError.WrongType,
            (PairChallenge.decode("""{"v":1,"type":"pair_response","session":"sess-01","status":"accepted"}""") as PairingResult.Err).error
        )

        // PairRequest: first-pair includes "invite"
        val firstReq = PairRequest(
            session = "sess-01",
            deviceId = "phone-1",
            publicKey = pubKey,
            signature = signature,
            invite = sampleInvite
        )
        val firstJson = (firstReq.encode() as PairingResult.Ok).value
        assertTrue(firstJson.contains("\"invite\":\"$sampleInviteB64\""))
        assertTrue(firstJson.contains("\"type\":\"pair_request\""))
        assertEquals(firstReq, (PairRequest.decode(firstJson) as PairingResult.Ok).value)

        val reqStr = firstReq.toString()
        assertFalse(reqStr.contains(sampleInviteB64))
        assertFalse(reqStr.contains("phone-1"))
        assertFalse(reqStr.contains("sess-01"))
        assertFalse(reqStr.contains("BAgJCgsM"))
        assertFalse(reqStr.contains("MERPUFF"))

        // PairRequest: returning omits "invite" completely
        val returningReq = PairRequest(
            session = "sess-02",
            deviceId = "phone-1",
            publicKey = pubKey,
            signature = signature,
            invite = null
        )
        val returningJson = (returningReq.encode() as PairingResult.Ok).value
        assertFalse(returningJson.contains("\"invite\""))
        assertEquals(returningReq, (PairRequest.decode(returningJson) as PairingResult.Ok).value)

        // Reject "invite": null, non-0x04 or wrong-size pubkey, empty/oversize sig, oversize message.
        val nullInviteJson = returningJson.dropLast(1) + ",\"invite\":null}"
        assertEquals(PairingError.InvalidField("invite"), (PairRequest.decode(nullInviteJson) as PairingResult.Err).error)

        val compressedKey = ByteArray(65).also { it[0] = 0x02 }
        val compressedThrown = try {
            PairRequest("s", "d", compressedKey, signature, null)
            false
        } catch (_: IllegalArgumentException) {
            true
        }
        assertTrue("expected compressed key rejection", compressedThrown)

        val badPubJson = """{"v":1,"type":"pair_request","session":"s","device_id":"d","public_key":"${"A".repeat(87)}","signature":"MEUCIQ"}"""
        assertEquals(PairingError.InvalidField("public_key"), (PairRequest.decode(badPubJson) as PairingResult.Err).error)

        val oversize = "{" + " ".repeat(PairingConstants.MAX_HANDSHAKE_BYTES) + "}"
        assertEquals(
            PairingError.TooLarge(PairingConstants.MAX_HANDSHAKE_BYTES + 2, PairingConstants.MAX_HANDSHAKE_BYTES),
            (PairRequest.decode(oversize) as PairingResult.Err).error
        )

        // PairResponse: optional reason_code omitted when null; all documented reason codes decode.
        val accepted = PairResponse(session = "sess-01", status = PairStatus.ACCEPTED)
        val acceptedJson = (accepted.encode() as PairingResult.Ok).value
        assertFalse(acceptedJson.contains("reason_code"))
        assertEquals(accepted, (PairResponse.decode(acceptedJson) as PairingResult.Ok).value)

        val pendingChange = PairResponse(
            session = "sess-01",
            status = PairStatus.PENDING,
            reasonCode = PairReasonCode.IDENTITY_CHANGED
        )
        val pendingJson = (pendingChange.encode() as PairingResult.Ok).value
        assertTrue(pendingJson.contains("\"reason_code\":\"identity_changed\""))
        assertEquals(pendingChange, (PairResponse.decode(pendingJson) as PairingResult.Ok).value)
        assertFalse(pendingChange.toString().contains("sess-01"))

        val unknownReasonJson = """{"v":1,"type":"pair_response","session":"sess-01","status":"denied","reason_code":"future_secret_code"}"""
        val unknownDecoded = (PairResponse.decode(unknownReasonJson) as PairingResult.Ok).value
        assertEquals(PairReasonCode.UNKNOWN, unknownDecoded.reasonCode)
        assertFalse(unknownDecoded.toString().contains("future_secret_code"))

        // Known reason codes all round-trip.
        for (code in PairReasonCode.entries) {
            if (code == PairReasonCode.UNKNOWN) continue
            val resp = PairResponse(session = "s-1", status = PairStatus.DENIED, reasonCode = code)
            val json = (resp.encode() as PairingResult.Ok).value
            assertEquals(resp, (PairResponse.decode(json) as PairingResult.Ok).value)
        }
    }

    @Test
    fun pairingFlowStateEnforcesPinExpiryRequestShapeAndResponses() {
        val certDer = "server-der-cert".toByteArray(Charsets.UTF_8)
        val certPinBytes = CertificatePin.sha256(certDer)
        val qr = QrPayload(
            wsEndpoint = sampleEndpoint,
            certSha256 = certPinBytes,
            invite = sampleInvite,
            expiresAtNs = 1_000L
        )
        val challengeBytes = ByteArray(32) { i -> (0x30 + i).toByte() }
        val challenge = PairChallenge(session = "s-flow", challenge = challengeBytes)
        val pubKey = ByteArray(65).also {
            it[0] = 0x04
            for (i in 1 until 65) it[i] = i.toByte()
        }
        val fakeSig = ByteArray(70).also { it[0] = 0x30; it[1] = 0x44 }

        // Cannot build request before pin check.
        val initial = PairingFlowState.forFirstPair(qr)
        assertFalse(initial.isExpired(999L))
        assertTrue(initial.isExpired(1_000L))
        assertEquals(
            PairingError.InvalidState,
            (initial.buildFirstPairRequest(challenge, "phone-1", pubKey, 500L) { fakeSig } as PairingResult.Err).error
        )

        // Wrong cert fails pin check and does not advance.
        assertEquals(
            PairingError.PinMismatch,
            (initial.checkPin("wrong-cert".toByteArray(Charsets.UTF_8)) as PairingResult.Err).error
        )

        // Correct cert advances to PIN_VERIFIED.
        val pinned = (initial.checkPin(certDer) as PairingResult.Ok).value
        assertEquals(PairingPhase.PIN_VERIFIED, pinned.phase)

        // Expired invite fails before invoking signer.
        var signerCalled = false
        val expiredRes = pinned.buildFirstPairRequest(challenge, "phone-1", pubKey, 1_000L) {
            signerCalled = true
            fakeSig
        }
        assertEquals(PairingError.Expired, (expiredRes as PairingResult.Err).error)
        assertFalse(signerCalled)

        // Valid first-pair request passes exact signing message bytes and includes invite.
        var capturedMsg: ByteArray? = null
        val step = (pinned.buildFirstPairRequest(challenge, "phone-1", pubKey, 500L) { msg ->
            capturedMsg = msg
            fakeSig
        } as PairingResult.Ok).value
        val expectedMsg = buildPairingSigningMessage(certPinBytes, "s-flow", challengeBytes, "phone-1")
        assertArrayEquals(expectedMsg, capturedMsg)
        assertTrue(step.request.hasInvite)
        assertArrayEquals(sampleInvite, step.request.inviteBytes())
        assertEquals(PairingPhase.AWAITING_RESPONSE, step.state.phase)

        // Wrong session response rejected.
        assertEquals(
            PairingError.SessionMismatch,
            (step.state.handleResponse(PairResponse("other-s", PairStatus.ACCEPTED)) as PairingResult.Err).error
        )

        // Pending (first-time) -> Pending (identity_changed) -> Accepted.
        val pending1 = (step.state.handleResponse(PairResponse("s-flow", PairStatus.PENDING)) as PairingResult.Ok).value
        assertEquals(PairingPhase.PENDING_APPROVAL, pending1.phase)
        assertEquals(null, pending1.lastReasonCode)

        val pendingChange = (pending1.handleResponse(
            PairResponse("s-flow", PairStatus.PENDING, PairReasonCode.IDENTITY_CHANGED)
        ) as PairingResult.Ok).value
        assertEquals(PairingPhase.PENDING_APPROVAL, pendingChange.phase)
        assertEquals(PairReasonCode.IDENTITY_CHANGED, pendingChange.lastReasonCode)

        val accepted = (pendingChange.handleResponse(PairResponse("s-flow", PairStatus.ACCEPTED)) as PairingResult.Ok).value
        assertEquals(PairingPhase.ACCEPTED, accepted.phase)
        assertEquals(null, accepted.lastReasonCode)

        // Denied after terminal Accepted rejected.
        assertEquals(
            PairingError.InvalidState,
            (accepted.handleResponse(PairResponse("s-flow", PairStatus.DENIED, PairReasonCode.DENIED)) as PairingResult.Err).error
        )

        // All key denial reasons preserved.
        val denialReasons = listOf(
            PairReasonCode.IDENTITY_CHANGED,
            PairReasonCode.REVOKED,
            PairReasonCode.EXPIRED_INVITATION,
            PairReasonCode.REPLAYED_INVITATION
        )
        for (reason in denialReasons) {
            val denied = (step.state.handleResponse(
                PairResponse("s-flow", PairStatus.DENIED, reason)
            ) as PairingResult.Ok).value
            assertEquals(PairingPhase.DENIED, denied.phase)
            assertEquals(reason, denied.lastReasonCode)
        }

        // Returning flow omits invite and rejects buildFirstPairRequest.
        val returningInit = PairingFlowState.forReturning(CertificatePin(certPinBytes))
        assertFalse(returningInit.isExpired(Long.MAX_VALUE))
        val returningPinned = (returningInit.checkPin(certDer) as PairingResult.Ok).value
        assertEquals(
            PairingError.InvalidState,
            (returningPinned.buildFirstPairRequest(challenge, "phone-1", pubKey, 0L) { fakeSig } as PairingResult.Err).error
        )
        val returningStep = (returningPinned.buildReturningRequest(challenge, "phone-1", pubKey) { fakeSig } as PairingResult.Ok).value
        assertFalse(returningStep.request.hasInvite)
        assertFalse((returningStep.request.encode() as PairingResult.Ok).value.contains("\"invite\""))

        // Redaction check on state and step.
        val stateText = step.state.toString() + returningStep.toString()
        assertFalse(stateText.contains(sampleInviteB64))
        assertFalse(stateText.contains("s-flow"))
        assertFalse(stateText.contains("phone-1"))
    }

    private fun hexToBytes(hex: String): ByteArray {
        require(hex.length % 2 == 0)
        return ByteArray(hex.length / 2) { i ->
            hex.substring(i * 2, i * 2 + 2).toInt(16).toByte()
        }
    }
}
