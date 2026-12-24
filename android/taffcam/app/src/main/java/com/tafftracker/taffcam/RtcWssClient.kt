package com.tafftracker.taffcam

import com.tafftracker.taffcam.rtc.CertificatePin
import com.tafftracker.taffcam.rtc.PairingConstants
import com.tafftracker.taffcam.rtc.RtcProtocol
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.EOFException
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.net.SocketTimeoutException
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.security.SecureRandom
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.Base64
import java.util.Locale
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantLock
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLPeerUnverifiedException
import javax.net.ssl.SSLSocket
import javax.net.ssl.TrustManager
import javax.net.ssl.X509TrustManager

internal data class ParsedWsEndpoint(
    val hostIpv4: String,
    val ipv4Bytes: ByteArray,
    val port: Int
) {
    override fun toString(): String = "ParsedWsEndpoint(host=[redacted], port=[redacted])"
}

internal fun parseStrictIpv4Bytes(text: String): ByteArray? {
    val parts = text.split('.')
    if (parts.size != 4) return null
    val out = ByteArray(4)
    for (i in 0 until 4) {
        val part = parts[i]
        if (part.isEmpty() || part.length > 3) return null
        if (part.length > 1 && part[0] == '0') return null
        if (!part.all { it in '0'..'9' }) return null
        val value = part.toIntOrNull() ?: return null
        if (value !in 0..255) return null
        out[i] = value.toByte()
    }
    return out
}

internal fun isUsableIpv4Bytes(bytes: ByteArray): Boolean {
    if (bytes.size != 4) return false
    val b0 = bytes[0].toInt() and 0xFF
    val b1 = bytes[1].toInt() and 0xFF
    val b2 = bytes[2].toInt() and 0xFF
    val b3 = bytes[3].toInt() and 0xFF
    if (b0 == 0 && b1 == 0 && b2 == 0 && b3 == 0) return false
    if (b0 == 255 && b1 == 255 && b2 == 255 && b3 == 255) return false
    if (b0 in 224..239) return false
    return true
}

internal fun parseWsEndpoint(endpoint: String): ParsedWsEndpoint? {
    if (!endpoint.startsWith("wss://") || !endpoint.endsWith(RtcWssClient.WS_PATH)) return null
    val authority = endpoint.substring("wss://".length, endpoint.length - RtcWssClient.WS_PATH.length)
    if (authority.isEmpty()) return null
    if (authority.any { it == '@' || it == '/' || it == '?' || it == '#' || it == '[' || it == ']' }) {
        return null
    }
    val colon = authority.indexOf(':')
    if (colon <= 0 || colon != authority.lastIndexOf(':')) return null
    val host = authority.substring(0, colon)
    val portText = authority.substring(colon + 1)
    val ipv4Bytes = parseStrictIpv4Bytes(host) ?: return null
    if (!isUsableIpv4Bytes(ipv4Bytes)) return null
    if (portText.isEmpty() || portText.length > 5 || portText[0] == '0') return null
    if (!portText.all { it in '0'..'9' }) return null
    val port = portText.toIntOrNull() ?: return null
    if (port !in 1..65535) return null
    return ParsedWsEndpoint(hostIpv4 = host, ipv4Bytes = ipv4Bytes, port = port)
}

/** The server certificate is not the paired one. Unlike every other connect error, retrying cannot help. */
class PinMismatchException(message: String) : IOException(message)

/**
 * Minimal pure-JDK TLS + RFC 6455 WebSocket client targeting `wss://<ipv4>:<port>/rtc`
 * with mandatory constant-time DER certificate pinning, TLS 1.2/1.3 only, CSPRNG client
 * masking, strict server-frame validation, and bounded pre-auth / post-auth message limits.
 *
 * Compatible with Android API 26+. Never logs or echoes IPs, headers, certificates,
 * tokens, SDP, or ICE candidates.
 */
class RtcWssClient private constructor(
    private val rawSocket: Socket,
    private val sslSocket: SSLSocket,
    private val input: BufferedInputStream,
    private val output: OutputStream,
    private val secureRandom: SecureRandom
) : Closeable {
    private val writeLock = ReentrantLock()
    private val closed = AtomicBoolean(false)
    private var closeFrameSent = false
    @Volatile
    private var maxIncomingMessageBytes: Int = PRE_AUTH_MAX_MESSAGE_BYTES

    val isClosed: Boolean
        get() = closed.get()

    fun currentMaxIncomingMessageBytes(): Int = maxIncomingMessageBytes

    fun negotiatedProtocol(): String? = runCatching { sslSocket.session?.protocol }.getOrNull()

    /**
     * Returns a defensive copy of the verified peer leaf certificate DER bytes.
     * Throws [IOException] if closed or unavailable.
     */
    @Throws(IOException::class)
    fun peerLeafCertificateDer(): ByteArray {
        checkOpen()
        val certs = try {
            sslSocket.session.peerCertificates
        } catch (_: SSLPeerUnverifiedException) {
            throw IOException(redactedError("peer certificate unverified"))
        }
        val der = certs.firstOrNull()?.encoded
            ?: throw IOException(redactedError("missing leaf certificate"))
        return der.copyOf()
    }

    /**
     * Raises the incoming and outgoing message limit from [PRE_AUTH_MAX_MESSAGE_BYTES] (4096 B)
     * to [POST_AUTH_MAX_MESSAGE_BYTES] (65536 B). Call ONLY after server authentication succeeds.
     */
    fun setAuthenticatedFrameLimit() {
        checkOpen()
        maxIncomingMessageBytes = POST_AUTH_MAX_MESSAGE_BYTES
    }

    @Throws(IOException::class)
    fun setReadTimeoutMs(timeoutMs: Int) {
        require(timeoutMs > 0) { "read timeout must be positive" }
        checkOpen()
        sslSocket.soTimeout = timeoutMs
    }

    @Throws(IOException::class)
    fun sendText(text: String) {
        checkOpen()
        val payload = text.toByteArray(StandardCharsets.UTF_8)
        val limit = maxIncomingMessageBytes
        if (payload.size > limit) {
            throw IOException(redactedError("outbound websocket text exceeds ${limit} byte limit"))
        }
        sendFrame(opcode = OPCODE_TEXT, payload = payload)
    }

    @Throws(IOException::class)
    fun sendPing(payload: ByteArray = ByteArray(0)) {
        checkOpen()
        if (payload.size > MAX_CONTROL_PAYLOAD_BYTES) {
            throw IOException(redactedError("ping payload exceeds 125 bytes"))
        }
        sendFrame(opcode = OPCODE_PING, payload = payload)
    }

    /**
     * Reads the next complete UTF-8 text message, transparently handling Ping/Pong and
     * fragmented text frames up to [currentMaxIncomingMessageBytes].
     *
     * Returns `null` on a valid RFC 6455 Close frame.
     */
    @Throws(IOException::class)
    fun readTextMessage(): String? {
        checkOpen()
        var inFragment = false
        val fragmentBuffer = ByteArrayOutputStream()
        var controlFramesSeen = 0

        while (!closed.get()) {
            val frame = readFrame(
                currentAccumulatedBytes = if (inFragment) fragmentBuffer.size() else 0
            )
            when (frame.opcode) {
                OPCODE_CLOSE -> {
                    validateClosePayload(frame.payload)
                    sendCloseBestEffort()
                    closeResourcesAfterClose()
                    return null
                }
                OPCODE_PING -> {
                    controlFramesSeen++
                    if (controlFramesSeen > MAX_CONTROL_FRAMES_PER_READ) {
                        throw IOException(redactedError("too many interleaved control frames"))
                    }
                    sendFrame(opcode = OPCODE_PONG, payload = frame.payload)
                }
                OPCODE_PONG -> {
                    controlFramesSeen++
                    if (controlFramesSeen > MAX_CONTROL_FRAMES_PER_READ) {
                        throw IOException(redactedError("too many interleaved control frames"))
                    }
                }
                OPCODE_TEXT -> {
                    if (inFragment) {
                        throw IOException(redactedError("unexpected text frame during fragmentation"))
                    }
                    if (frame.fin) {
                        return decodeStrictUtf8(frame.payload)
                    }
                    inFragment = true
                    fragmentBuffer.write(frame.payload)
                }
                OPCODE_CONTINUATION -> {
                    if (!inFragment) {
                        throw IOException(redactedError("unexpected continuation frame"))
                    }
                    fragmentBuffer.write(frame.payload)
                    if (frame.fin) {
                        return decodeStrictUtf8(fragmentBuffer.toByteArray())
                    }
                }
                OPCODE_BINARY -> {
                    throw IOException(redactedError("binary websocket frames are rejected"))
                }
                else -> {
                    throw IOException(redactedError("unsupported websocket opcode"))
                }
            }
        }
        return null
    }

    /**
     * Cooperatively sends a masked Close frame (without blocking indefinitely if a writer
     * is stalled) and closes the underlying sockets.
     */
    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        var lockAcquired = false
        try {
            lockAcquired = writeLock.tryLock(CLOSE_LOCK_TIMEOUT_MS, TimeUnit.MILLISECONDS)
            if (lockAcquired) {
                try {
                    sendCloseFrameLocked()
                } catch (_: IOException) {
                    // Best-effort close frame only.
                }
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        } finally {
            closeSocketsQuietly(closeSsl = lockAcquired)
            if (lockAcquired) {
                writeLock.unlock()
            }
        }
    }

    override fun toString(): String =
        "RtcWssClient(closed=${closed.get()}, maxBytes=$maxIncomingMessageBytes)"

    private fun checkOpen() {
        if (closed.get()) {
            throw IOException(redactedError("websocket client is closed"))
        }
    }

    private fun sendCloseBestEffort() {
        if (closed.get()) return
        var lockAcquired = false
        try {
            lockAcquired = writeLock.tryLock(CLOSE_LOCK_TIMEOUT_MS, TimeUnit.MILLISECONDS)
            if (lockAcquired) {
                try {
                    sendCloseFrameLocked()
                } catch (_: IOException) {
                    // Ignore peer write failure while closing.
                }
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        } finally {
            if (lockAcquired) {
                writeLock.unlock()
            }
        }
    }

    private fun closeResourcesAfterClose() {
        if (!closed.compareAndSet(false, true)) return
        closeSocketsQuietly(closeSsl = true)
    }

    private fun closeSocketsQuietly(closeSsl: Boolean) {
        if (closeSsl) {
            try {
                sslSocket.close()
            } catch (_: IOException) {
                // Ignore close error.
            }
        }
        try {
            rawSocket.close()
        } catch (_: IOException) {
            // Ignore close error.
        }
    }

    private fun sendFrame(opcode: Int, payload: ByteArray) {
        writeLock.lock()
        try {
            if (closed.get()) {
                throw IOException(redactedError("websocket client is closed"))
            }
            writeMaskedFrameLocked(opcode, payload)
        } finally {
            writeLock.unlock()
        }
    }

    private fun sendCloseFrameLocked() {
        if (closeFrameSent) return
        closeFrameSent = true
        val payload = byteArrayOf(
            ((CLOSE_CODE_NORMAL ushr 8) and 0xFF).toByte(),
            (CLOSE_CODE_NORMAL and 0xFF).toByte()
        )
        writeMaskedFrameLocked(OPCODE_CLOSE, payload)
    }

    private fun writeMaskedFrameLocked(opcode: Int, payload: ByteArray) {
        val len = payload.size
        val headerSize = when {
            len <= 125 -> 2
            len <= 65535 -> 4
            else -> 10
        }
        val mask = ByteArray(4)
        secureRandom.nextBytes(mask)

        val frame = ByteArray(headerSize + 4 + len)
        var pos = 0
        frame[pos++] = (0x80 or (opcode and 0x0F)).toByte()
        when {
            len <= 125 -> {
                frame[pos++] = (0x80 or len).toByte()
            }
            len <= 65535 -> {
                frame[pos++] = (0x80 or 126).toByte()
                frame[pos++] = ((len ushr 8) and 0xFF).toByte()
                frame[pos++] = (len and 0xFF).toByte()
            }
            else -> {
                frame[pos++] = (0x80 or 127).toByte()
                val longLen = len.toLong()
                for (shift in 56 downTo 0 step 8) {
                    frame[pos++] = ((longLen ushr shift) and 0xFFL).toByte()
                }
            }
        }
        mask.copyInto(frame, destinationOffset = pos)
        pos += 4
        for (i in 0 until len) {
            frame[pos + i] = (payload[i].toInt() xor mask[i and 3].toInt()).toByte()
        }
        output.write(frame)
        output.flush()
    }

    private data class WsFrame(val fin: Boolean, val opcode: Int, val payload: ByteArray)

    private fun readFrame(currentAccumulatedBytes: Int): WsFrame {
        val b0 = input.read()
        if (b0 < 0) throw IOException(redactedError("websocket closed without close frame"))
        val b1 = readExactByte()

        val fin = (b0 and 0x80) != 0
        val rsv = b0 and 0x70
        if (rsv != 0) {
            throw IOException(redactedError("websocket reserved bits must be zero"))
        }
        val opcode = b0 and 0x0F
        val masked = (b1 and 0x80) != 0
        if (masked) {
            throw IOException(redactedError("server websocket frames must not be masked"))
        }

        val lenCode = b1 and 0x7F
        val payloadLenLong: Long = when (lenCode) {
            in 0..125 -> lenCode.toLong()
            126 -> {
                val ext = readExactBytes(2)
                val v = ((ext[0].toInt() and 0xFF) shl 8) or (ext[1].toInt() and 0xFF)
                if (v < 126) {
                    throw IOException(redactedError("non-minimal websocket 16-bit payload length"))
                }
                v.toLong()
            }
            else -> {
                val ext = readExactBytes(8)
                if ((ext[0].toInt() and 0x80) != 0) {
                    throw IOException(redactedError("invalid websocket 64-bit payload length"))
                }
                var v = 0L
                for (i in 0 until 8) {
                    v = (v shl 8) or (ext[i].toLong() and 0xFFL)
                }
                if (v <= 65535L) {
                    throw IOException(redactedError("non-minimal websocket 64-bit payload length"))
                }
                v
            }
        }

        val isControl = opcode >= 0x8
        if (isControl) {
            if (!fin) {
                throw IOException(redactedError("fragmented control frame is invalid"))
            }
            if (payloadLenLong > MAX_CONTROL_PAYLOAD_BYTES.toLong()) {
                throw IOException(redactedError("control frame exceeds 125 bytes"))
            }
        } else {
            val limit = maxIncomingMessageBytes.toLong()
            if (payloadLenLong > limit || currentAccumulatedBytes.toLong() + payloadLenLong > limit) {
                throw IOException(redactedError("incoming websocket message exceeds ${limit} byte limit"))
            }
        }

        val payload = readExactBytes(payloadLenLong.toInt())
        return WsFrame(fin = fin, opcode = opcode, payload = payload)
    }

    private fun readExactByte(): Int {
        val value = input.read()
        if (value < 0) throw EOFException(redactedError("unexpected websocket eof"))
        return value
    }

    private fun readExactBytes(length: Int): ByteArray {
        if (length == 0) return ByteArray(0)
        val out = ByteArray(length)
        var offset = 0
        while (offset < length) {
            val read = input.read(out, offset, length - offset)
            if (read < 0) throw EOFException(redactedError("unexpected websocket eof"))
            offset += read
        }
        return out
    }

    companion object {
        const val WS_PATH: String = "/rtc"
        const val PRE_AUTH_MAX_MESSAGE_BYTES: Int = PairingConstants.MAX_HANDSHAKE_BYTES
        const val POST_AUTH_MAX_MESSAGE_BYTES: Int = RtcProtocol.MAX_MESSAGE_BYTES
        const val DEFAULT_CONNECT_TIMEOUT_MS: Int = 5_000
        const val DEFAULT_READ_TIMEOUT_MS: Int = 10_000

        private const val RFC6455_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        private const val MAX_HTTP_HEADER_BYTES = 8_192
        private const val MAX_HTTP_HEADER_LINES = 64
        private const val MAX_CONTROL_PAYLOAD_BYTES = 125
        private const val MAX_CONTROL_FRAMES_PER_READ = 32
        private const val CLOSE_LOCK_TIMEOUT_MS = 250L
        private const val CLOSE_CODE_NORMAL = 1000

        private const val OPCODE_CONTINUATION = 0x0
        private const val OPCODE_TEXT = 0x1
        private const val OPCODE_BINARY = 0x2
        private const val OPCODE_CLOSE = 0x8
        private const val OPCODE_PING = 0x9
        private const val OPCODE_PONG = 0xA

        private val ALLOWED_TLS_PROTOCOLS = listOf("TLSv1.3", "TLSv1.2")

        @Throws(IOException::class)
        fun connect(
            wsEndpoint: String,
            expectedCertSha256: ByteArray,
            connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
            readTimeoutMs: Int = DEFAULT_READ_TIMEOUT_MS
        ): RtcWssClient = connect(
            wsEndpoint = wsEndpoint,
            certPin = CertificatePin(expectedCertSha256),
            connectTimeoutMs = connectTimeoutMs,
            readTimeoutMs = readTimeoutMs
        )

        /** Closing [callerSocket] from another thread cancels the connect, and later any blocked read or write. */
        @Throws(IOException::class)
        fun connect(
            wsEndpoint: String,
            certPin: CertificatePin,
            connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
            readTimeoutMs: Int = DEFAULT_READ_TIMEOUT_MS,
            callerSocket: Socket = Socket()
        ): RtcWssClient {
            require(connectTimeoutMs > 0) { "connect timeout must be positive" }
            require(readTimeoutMs > 0) { "read timeout must be positive" }
            val endpoint = parseWsEndpoint(wsEndpoint)
                ?: throw WssClientException(redactedError("invalid wss endpoint"))

            val secureRandom = SecureRandom()
            val rawSocket = callerSocket
            var sslSocket: SSLSocket? = null
            var pinRejected = false
            try {
                val addr = InetAddress.getByAddress(endpoint.ipv4Bytes)
                rawSocket.tcpNoDelay = true
                rawSocket.soTimeout = connectTimeoutMs
                rawSocket.connect(InetSocketAddress(addr, endpoint.port), connectTimeoutMs)

                val sslContext = buildPinnedSslContext(certPin, secureRandom) { pinRejected = true }
                val created = sslContext.socketFactory.createSocket(
                    rawSocket,
                    endpoint.hostIpv4,
                    endpoint.port,
                    true
                ) as SSLSocket
                sslSocket = created

                val protocols = selectTlsProtocols(created.supportedProtocols)
                if (protocols.isEmpty()) {
                    throw WssClientException(redactedError("no supported TLS 1.2/1.3 protocol"))
                }
                created.enabledProtocols = protocols
                created.tcpNoDelay = true
                created.soTimeout = connectTimeoutMs
                created.startHandshake()

                verifyNegotiatedPeerPin(created, certPin)

                val input = BufferedInputStream(created.inputStream, 8192)
                val output = created.outputStream
                performUpgrade(
                    input = input,
                    output = output,
                    hostHeader = "${endpoint.hostIpv4}:${endpoint.port}",
                    secureRandom = secureRandom
                )

                created.soTimeout = readTimeoutMs
                return RtcWssClient(
                    rawSocket = rawSocket,
                    sslSocket = created,
                    input = input,
                    output = output,
                    secureRandom = secureRandom
                )
            } catch (_: SocketTimeoutException) {
                closeFailedSockets(sslSocket, rawSocket)
                throw SocketTimeoutException(redactedError("wss connect timed out"))
            } catch (_: javax.net.ssl.SSLHandshakeException) {
                closeFailedSockets(sslSocket, rawSocket)
                if (pinRejected) throw PinMismatchException(redactedError("server certificate pin mismatch"))
                throw IOException(redactedError("wss tls handshake or pin verification failed"))
            } catch (e: IOException) {
                closeFailedSockets(sslSocket, rawSocket)
                if (e is PinMismatchException) throw e
                val msg = if (e is WssClientException) e.message ?: "wss connect failed" else "wss connect failed"
                throw IOException(redactedError(msg))
            } catch (_: Exception) {
                closeFailedSockets(sslSocket, rawSocket)
                throw IOException(redactedError("wss connect failed"))
            }
        }

        internal fun selectTlsProtocols(supportedProtocols: Array<String>): Array<String> =
            ALLOWED_TLS_PROTOCOLS.filter { supportedProtocols.contains(it) }.toTypedArray()

        internal fun computeAcceptHeader(wsKeyBase64: String): String {
            val digest = MessageDigest.getInstance("SHA-1")
                .digest((wsKeyBase64 + RFC6455_GUID).toByteArray(StandardCharsets.US_ASCII))
            return Base64.getEncoder().encodeToString(digest)
        }

        private fun buildPinnedSslContext(
            certPin: CertificatePin,
            secureRandom: SecureRandom,
            onPinRejected: () -> Unit
        ): SSLContext {
            val trustManager = object : X509TrustManager {
                override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                    throw CertificateException("client certificates are not accepted")
                }

                override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {
                    if (chain.isNullOrEmpty()) {
                        throw CertificateException("empty server certificate chain")
                    }
                    val leafDer = runCatching { chain[0].encoded }.getOrNull()
                        ?: throw CertificateException("server certificate encoding unavailable")
                    if (!certPin.verify(leafDer)) {
                        onPinRejected()
                        throw CertificateException("server certificate pin mismatch")
                    }
                }

                override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
            }
            return SSLContext.getInstance("TLS").apply {
                init(null, arrayOf<TrustManager>(trustManager), secureRandom)
                // Minimize session cache window; peer certificate pin is also re-verified post-handshake.
                clientSessionContext?.sessionTimeout = 1
            }
        }

        private fun verifyNegotiatedPeerPin(socket: SSLSocket, certPin: CertificatePin) {
            val certs = try {
                socket.session.peerCertificates
            } catch (_: SSLPeerUnverifiedException) {
                throw WssClientException(redactedError("peer certificate unverified"))
            }
            if (certs.isEmpty()) {
                throw WssClientException(redactedError("empty server certificate chain"))
            }
            val leafDer = certs[0].encoded
                ?: throw WssClientException(redactedError("missing leaf certificate"))
            if (!certPin.verify(leafDer)) {
                throw PinMismatchException(redactedError("server certificate pin mismatch"))
            }
        }

        private fun performUpgrade(
            input: InputStream,
            output: OutputStream,
            hostHeader: String,
            secureRandom: SecureRandom
        ) {
            val keyBytes = ByteArray(16)
            secureRandom.nextBytes(keyBytes)
            val wsKey = Base64.getEncoder().encodeToString(keyBytes)
            val expectedAccept = computeAcceptHeader(wsKey)

            val request = buildString {
                append("GET ").append(WS_PATH).append(" HTTP/1.1\r\n")
                append("Host: ").append(hostHeader).append("\r\n")
                append("Upgrade: websocket\r\n")
                append("Connection: Upgrade\r\n")
                append("Sec-WebSocket-Key: ").append(wsKey).append("\r\n")
                append("Sec-WebSocket-Version: 13\r\n")
                append("\r\n")
            }
            output.write(request.toByteArray(StandardCharsets.US_ASCII))
            output.flush()

            val headerLines = readHttpHeaders(input)
            if (headerLines.isEmpty()) {
                throw WssClientException(redactedError("empty websocket upgrade response"))
            }
            val statusLine = headerLines[0]
            if (statusLine != "HTTP/1.1 101" && !statusLine.startsWith("HTTP/1.1 101 ")) {
                throw WssClientException(redactedError("websocket upgrade rejected"))
            }

            var hasUpgrade = false
            var hasConnectionUpgrade = false
            var acceptValue: String? = null
            for (i in 1 until headerLines.size) {
                val line = headerLines[i]
                val colon = line.indexOf(':')
                if (colon <= 0) {
                    throw WssClientException(redactedError("malformed websocket response header"))
                }
                val name = line.substring(0, colon).trim().lowercase(Locale.ROOT)
                val value = line.substring(colon + 1).trim()
                when (name) {
                    "upgrade" -> {
                        if (value.equals("websocket", ignoreCase = true)) {
                            hasUpgrade = true
                        }
                    }
                    "connection" -> {
                        val tokens = value.split(',').map { it.trim().lowercase(Locale.ROOT) }
                        if (tokens.contains("upgrade")) {
                            hasConnectionUpgrade = true
                        }
                    }
                    "sec-websocket-accept" -> {
                        if (acceptValue != null) {
                            throw WssClientException(redactedError("duplicate websocket accept header"))
                        }
                        acceptValue = value
                    }
                    "sec-websocket-extensions" -> {
                        if (value.isNotEmpty()) {
                            throw WssClientException(redactedError("unexpected websocket extensions"))
                        }
                    }
                }
            }

            if (!hasUpgrade || !hasConnectionUpgrade || acceptValue == null) {
                throw WssClientException(redactedError("incomplete websocket upgrade response"))
            }
            val actualBytes = acceptValue.toByteArray(StandardCharsets.US_ASCII)
            val expectedBytes = expectedAccept.toByteArray(StandardCharsets.US_ASCII)
            if (!CertificatePin.constantTimeEquals(actualBytes, expectedBytes)) {
                throw WssClientException(redactedError("websocket accept mismatch"))
            }
        }

        private fun readHttpHeaders(input: InputStream): List<String> {
            val lines = ArrayList<String>(16)
            val lineBuffer = ByteArrayOutputStream(128)
            var totalBytes = 0
            while (true) {
                val b = input.read()
                if (b < 0) {
                    throw WssClientException(redactedError("unexpected eof during websocket upgrade"))
                }
                totalBytes++
                if (totalBytes > MAX_HTTP_HEADER_BYTES) {
                    throw WssClientException(redactedError("websocket upgrade response too large"))
                }
                if (b == '\n'.code) {
                    val raw = lineBuffer.toByteArray()
                    if (raw.isEmpty() || raw[raw.size - 1] != '\r'.code.toByte()) {
                        throw WssClientException(redactedError("invalid line ending in upgrade response"))
                    }
                    for (i in 0 until raw.size - 1) {
                        if (raw[i] == '\r'.code.toByte()) {
                            throw WssClientException(redactedError("invalid carriage return in upgrade response"))
                        }
                    }
                    val line = String(raw, 0, raw.size - 1, StandardCharsets.US_ASCII)
                    lineBuffer.reset()
                    if (line.isEmpty()) {
                        return lines
                    }
                    if (lines.size >= MAX_HTTP_HEADER_LINES) {
                        throw WssClientException(redactedError("too many websocket upgrade headers"))
                    }
                    lines.add(line)
                } else {
                    lineBuffer.write(b)
                }
            }
        }

        private fun validateClosePayload(payload: ByteArray) {
            if (payload.isEmpty()) return
            if (payload.size == 1) {
                throw IOException(redactedError("invalid close frame length"))
            }
            val code = ((payload[0].toInt() and 0xFF) shl 8) or (payload[1].toInt() and 0xFF)
            val validCode = code in 1000..1003 ||
                code in 1007..1014 ||
                code in 3000..4999
            if (!validCode) {
                throw IOException(redactedError("invalid websocket close code"))
            }
            if (payload.size > 2) {
                decodeStrictUtf8(payload.copyOfRange(2, payload.size))
            }
        }

        private fun decodeStrictUtf8(bytes: ByteArray): String {
            val decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
            return try {
                decoder.decode(ByteBuffer.wrap(bytes)).toString()
            } catch (_: CharacterCodingException) {
                throw IOException(redactedError("invalid utf-8 websocket payload"))
            }
        }

        private fun closeFailedSockets(sslSocket: SSLSocket?, rawSocket: Socket) {
            if (sslSocket != null) {
                try {
                    sslSocket.close()
                } catch (_: IOException) {
                    // Ignore close error.
                }
            }
            try {
                rawSocket.close()
            } catch (_: IOException) {
                // Ignore close error.
            }
        }

        private class WssClientException(message: String) : IOException(message)

        private fun redactedError(message: String): String = RtcProtocol.redactErrorText(message)
    }
}
