package com.tafftracker.taffcam

import android.content.Context
import android.net.wifi.WifiManager
import android.os.Build
import android.os.SystemClock
import com.tafftracker.taffcam.rtc.AnnexBFormatter
import com.tafftracker.taffcam.rtc.CandidateLine
import com.tafftracker.taffcam.rtc.CertificatePin
import com.tafftracker.taffcam.rtc.CropRect
import com.tafftracker.taffcam.rtc.EncodedHandoff
import com.tafftracker.taffcam.rtc.EncodedPicture
import com.tafftracker.taffcam.rtc.FrameTime
import com.tafftracker.taffcam.rtc.FrameTimeJoiner
import com.tafftracker.taffcam.rtc.IceCandidate
import com.tafftracker.taffcam.rtc.LocalIceFilter
import com.tafftracker.taffcam.rtc.LocalMedia
import com.tafftracker.taffcam.rtc.ModeRequest
import com.tafftracker.taffcam.rtc.OfferResult
import com.tafftracker.taffcam.rtc.OutboundQueue
import com.tafftracker.taffcam.rtc.PairChallenge
import com.tafftracker.taffcam.rtc.PairResponse
import com.tafftracker.taffcam.rtc.PairStatus
import com.tafftracker.taffcam.rtc.PairingFlowState
import com.tafftracker.taffcam.rtc.PairingPhase
import com.tafftracker.taffcam.rtc.PairingResult
import com.tafftracker.taffcam.rtc.PeerCertificate
import com.tafftracker.taffcam.rtc.PixelSize
import com.tafftracker.taffcam.rtc.QrPayload
import com.tafftracker.taffcam.rtc.RateControlAction
import com.tafftracker.taffcam.rtc.RateControlConfig
import com.tafftracker.taffcam.rtc.ReceiverFeedback
import com.tafftracker.taffcam.rtc.ReconnectDecision
import com.tafftracker.taffcam.rtc.ReconnectPolicy
import com.tafftracker.taffcam.rtc.Rotation
import com.tafftracker.taffcam.rtc.RtcBody
import com.tafftracker.taffcam.rtc.RtcDecodeResult
import com.tafftracker.taffcam.rtc.RtcEncodeResult
import com.tafftracker.taffcam.rtc.RtcModePreference
import com.tafftracker.taffcam.rtc.RtcPeer
import com.tafftracker.taffcam.rtc.RtcProtocol
import com.tafftracker.taffcam.rtc.RtcRateControl
import com.tafftracker.taffcam.rtc.RtcStatusSnapshot
import com.tafftracker.taffcam.rtc.Sdp
import com.tafftracker.taffcam.rtc.SensorTimebase
import com.tafftracker.taffcam.rtc.SessionEnd
import com.tafftracker.taffcam.rtc.StreamGeometryId
import com.tafftracker.taffcam.rtc.StreamOrientation
import com.tafftracker.taffcam.rtc.clockOffsetNs
import com.tafftracker.taffcam.rtc.stampedAtSend
import java.io.Closeable
import java.io.IOException
import java.net.Socket
import java.net.SocketTimeoutException
import java.util.ArrayDeque
import java.util.concurrent.ConcurrentLinkedDeque
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * End-to-end Android sender orchestrator connecting:
 *  - [RtcKeystore] + [RtcWssClient] + [PairingFlowState] (pinned TLS 1.2/1.3 WSS + ECDSA P-256 auth)
 *  - [RtcNsdHint] (hint-only `_taffrtc._tcp.` rediscovery)
 *  - [CameraCapsProbe] + [TaffCamController.startRtcMode] (Camera2 + HW-first AVC MediaCodec)
 *  - [EncodedHandoff] + [AnnexBFormatter] (bounded 2-frame queue, AVCC->Annex B, inline SPS/PPS)
 *  - [FrameTimeJoiner] (exact `SENSOR_TIMESTAMP` -> `frame_time` mapping)
 *  - [RtcGstBridge] (send-only H.264 WebRTC, `libtaff_gst_rtc.so`)
 *  - [RtcRateControl] (`health` bitrate adaptation + coalesced IDR requests + feedback timeout)
 *  - [ReconnectPolicy] (whether and when a lost session is opened again)
 *
 * Confidentiality invariant: NEVER logs or returns IP addresses, endpoints, pairing tokens,
 * certificate fingerprints, SDP text, ICE candidate lines, or video payloads.
 */
class RtcSessionController(
    context: Context,
    private val cameraController: TaffCamController,
    private val onStatus: (RtcStatusSnapshot) -> Unit,
    private val onLog: (String) -> Unit
) : Closeable {

    private class EndCause(val end: SessionEnd, val reason: String)

    private class PairingRefusedException(message: String) : IOException(message)

    /** What one connection owns. Its callbacks keep this object, so late ones cannot touch the next session. */
    private class Session(val id: String) {
        val outbound = OutboundQueue(id, MAX_OUTBOUND_QUEUE)
        val localMedia = LocalMedia(outbound)
        val end = AtomicReference<EndCause>()
        @Volatile var sendFailed = false
        @Volatile var answerSdp = ""
    }

    private data class RemoteIce(val mlineIndex: Int, val candidate: String)

    private val appContext = context.applicationContext
    private val prefs = appContext.getSharedPreferences(UI_PREFS_NAME, Context.MODE_PRIVATE)
    private val keystore = RtcKeystore(appContext)
    private val handoff = EncodedHandoff(capacity = EncodedHandoff.DEFAULT_CAPACITY)
    private val rateControl = RtcRateControl(
        config = RateControlConfig(),
        initialBitrateBps = DEFAULT_RTC_BITRATE_BPS,
        initialNowNs = monotonicNs()
    )

    private val stateLock = Any()
    private val mediaLock = Object()
    private val iceLock = Any()

    private val earlyRemoteCandidates = ArrayDeque<RemoteIce>(MAX_EARLY_CANDIDATES)

    private val running = AtomicBoolean(false)
    private val stopRequested = AtomicBoolean(false)
    private val captureSeqCounter = AtomicLong(0L)

    @Volatile private var stopSignal = CountDownLatch(1)
    @Volatile private var reconnectPolicy: ReconnectPolicy? = null
    @Volatile private var activeSession: Session? = null
    @Volatile private var activeSink: CameraSink? = null
    @Volatile private var activeGeneration: ULong = 0uL
    @Volatile private var remoteAnswerApplied: Boolean = false
    @Volatile private var bridgeOfferStarted: Boolean = false
    @Volatile private var offerSentLogged: Boolean = false
    @Volatile private var firstFramePushedLogged: Boolean = false
    @Volatile private var firstRtpMappedLogged: Boolean = false
    private val localIceSent = AtomicLong(0L)
    private val localIceDropped = AtomicLong(0L)
    @Volatile private var mediaPtsOriginNs: Long = -1L
    @Volatile private var activeSocket: Socket? = null
    @Volatile private var activeBridge: RtcGstBridge? = null
    /** Newest first. Any device can announce the service, so one bad entry must not hide the others. */
    private val nsdHints = ConcurrentLinkedDeque<RtcNsdHint.Hint>()
    @Volatile private var activeModeRequest: ModeRequest? = null
    @Volatile private var activeConfigured: ConfiguredStreamInfo? = null
    @Volatile private var lastDeliveredFps: Double = 0.0
    @Volatile private var lastBitrateBps: Long = DEFAULT_RTC_BITRATE_BPS
    @Volatile private var currentStateLabel: String = "idle"
    @Volatile private var lastReason: String? = null
    @Volatile private var preferredLensId: String? = loadPreferredLensId()
    @Volatile private var modePreference: RtcModePreference = loadModePreference()

    private var controlThread: Thread? = null
    private var writerThread: Thread? = null
    private var mediaThread: Thread? = null

    private val nsdHint = RtcNsdHint(
        appContext,
        object : RtcNsdHint.Listener {
            override fun onHintDiscovered(hint: RtcNsdHint.Hint) {
                nsdHints.remove(hint)
                nsdHints.addFirst(hint)
                onLog("Discovered LAN signalling hint.")
            }

            override fun onError(message: String) {
                onLog("Discovery note: ${RtcProtocol.redactErrorText(message)}")
            }
        }
    )

    private val wifiLock: WifiManager.WifiLock? =
        (appContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager)
            ?.createWifiLock(WIFI_LOCK_MODE, "taffcam:rtc")
            ?.apply { setReferenceCounted(false) }

    val isRunning: Boolean
        get() = running.get()

    /** A connection is wanted, and [connectPaired] can restore it after an interruption. */
    val canResume: Boolean
        get() = running.get() && reconnectPolicy?.paired == true

    fun hasPairing(): Boolean = runCatching { keystore.hasPairing() }.getOrDefault(false)

    fun getModePreference(): RtcModePreference = modePreference

    fun setModePreference(preference: RtcModePreference) {
        modePreference = preference
        prefs.edit().putString(KEY_MODE_PREF, preference.name).apply()
        emitStatus()
    }

    fun getPreferredLensId(): String? = preferredLensId

    fun setPreferredLensId(lensId: String?) {
        val cleaned = lensId?.takeIf { it.isNotBlank() }
        preferredLensId = cleaned
        val edit = prefs.edit()
        if (cleaned == null) edit.remove(KEY_PREFERRED_LENS) else edit.putString(KEY_PREFERRED_LENS, cleaned)
        edit.apply()
        emitStatus()
    }

    fun availableLensIds(): List<String> = runCatching {
        CameraCapsProbe.probe(appContext).lenses.map { it.id }
    }.getOrDefault(emptyList())

    fun startPairing(rawQrJson: String) {
        val decoded = QrPayload.decode(rawQrJson.trim())
        if (decoded is PairingResult.Err) {
            lastReason = decoded.error.message
            currentStateLabel = "pair_error"
            onLog("Pairing payload rejected: ${decoded.error.message}")
            emitStatus()
            return
        }
        val qr = (decoded as PairingResult.Ok).value
        if (qr.isExpired(wallClockNs())) {
            lastReason = "pairing invitation expired"
            currentStateLabel = "pair_error"
            onLog("Pairing invitation already expired.")
            emitStatus()
            return
        }
        startSessionWorker(qr)
    }

    fun connectPaired() {
        val stored = runCatching { keystore.loadPairing() }.getOrNull()
        if (stored == null) {
            lastReason = "not paired yet"
            currentStateLabel = "idle"
            onLog("No paired PC stored; paste or scan a pairing QR first.")
            emitStatus()
            return
        }
        startSessionWorker(qrPayload = null)
    }

    fun retestCapabilities(): String {
        val caps = runCatching { CameraCapsProbe.probe(appContext) }.getOrElse { ex ->
            val msg = "Capability probe failed (${ex.javaClass.simpleName})"
            onLog(msg)
            return msg
        }
        val hwEnc = caps.encoders.count { it.hardware }
        val swEnc = caps.encoders.count { !it.hardware }
        val summary = "Probed ${caps.lenses.size} lenses, $hwEnc HW / $swEnc SW AVC encoders (${caps.capabilityRevision})."
        onLog(summary)
        emitStatus()
        return summary
    }

    fun forgetPhone() {
        stop("forgotten")
        val error = runCatching { keystore.forgetPairing() }.exceptionOrNull()
        if (error != null) {
            lastReason = "failed clearing local pairing"
            onLog("Failed to forget pairing cleanly: ${RtcProtocol.redactErrorText(error.message ?: error.javaClass.simpleName)}")
        } else {
            lastReason = null
            currentStateLabel = "idle"
            onLog("Cleared local pairing and identity key.")
        }
        emitStatus()
    }

    /**
     * Ends the connection and any reconnect. A `stop` message is final for the PC, so pass
     * [notifyPc] = false when this phone is about to come back: the PC then only sees a disconnect.
     */
    fun stop(reason: String = "stopped", notifyPc: Boolean = true) {
        val wasRunning = running.get()
        stopRequested.set(true)
        stopSignal.countDown()
        val session = activeSession
        if (session != null) {
            if (notifyPc) {
                sendEnvelope(session, RtcBody.Stop(RtcProtocol.redactErrorText(reason)), droppable = false)
            }
            // The writer sends what is queued and then closes the connection.
            session.outbound.close()
        } else {
            closeActiveSocket()
        }
        nsdHint.stop()
        synchronized(mediaLock) { mediaLock.notifyAll() }
        val ctrl = synchronized(stateLock) { controlThread }
        if (ctrl != null && ctrl !== Thread.currentThread()) {
            try {
                ctrl.join(STOP_GRACE_MS)
                if (ctrl.isAlive) {
                    closeActiveSocket()
                    ctrl.join(JOIN_TIMEOUT_MS)
                }
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
        if (!wasRunning) {
            teardownMediaAndThreads()
            currentStateLabel = "idle"
            lastReason = if (reason == "stopped") null else RtcProtocol.redactErrorText(reason)
            emitStatus()
        }
    }

    /** Cancels a connect in progress and any blocked read or write. Safe on the main thread. */
    private fun closeActiveSocket() {
        activeSocket?.let { runCatching { it.close() } }
    }

    override fun close() {
        stop("closed")
    }

    override fun toString(): String =
        "RtcSessionController(running=${running.get()}, paired=${hasPairing()}, state=$currentStateLabel)"

    private fun startSessionWorker(qrPayload: QrPayload?) {
        // The same PC is about to see this phone again; only a new pairing ends the old session for good.
        stop("restart", notifyPc = qrPayload != null)
        if (!running.compareAndSet(false, true)) {
            onLog("The previous connection is still closing; try again.")
            return
        }
        stopSignal = CountDownLatch(1)
        stopRequested.set(false)
        val policy = ReconnectPolicy(pairedAtStart = qrPayload == null, nowNs = ::monotonicNs)
        reconnectPolicy = policy
        val worker = Thread({ superviseSessions(qrPayload, policy) }, "taff-rtc-ctrl")
        synchronized(stateLock) { controlThread = worker }
        worker.start()
    }

    private fun superviseSessions(firstQrPayload: QrPayload?, policy: ReconnectPolicy) {
        var qrPayload = firstQrPayload
        var finalState = "idle"
        var finalReason: String? = null
        try {
            while (!stopRequested.get()) {
                val cause = runSession(qrPayload, policy)
                val next = policy.onSessionEnded(cause.end)
                if (next is ReconnectDecision.RetryAfter) {
                    // An invitation is single-use: from here on only the stored pairing counts.
                    qrPayload = null
                    currentStateLabel = "reconnecting"
                    lastReason = "${cause.reason}; next try in ${next.delayMs / 1000.0} s"
                    onLog("RTC session lost: $lastReason")
                    emitStatus()
                    stopSignal.await(next.delayMs, TimeUnit.MILLISECONDS)
                    continue
                }
                if (cause.end == SessionEnd.STOPPED) break
                finalReason = if (next == ReconnectDecision.GiveUp) {
                    "gave up reconnecting after 10 minutes (${cause.reason})"
                } else {
                    cause.reason
                }
                if (cause.end != SessionEnd.PC_STOPPED) finalState = "error"
                onLog("RTC stopped: $finalReason")
                break
            }
        } finally {
            nsdHint.stop()
            currentStateLabel = finalState
            lastReason = finalReason
            running.set(false)
            emitStatus()
        }
    }

    /** One connection from connect to teardown. Returns why it ended. */
    private fun runSession(qrPayload: QrPayload?, policy: ReconnectPolicy): EndCause {
        val allowNsdFallback = qrPayload == null
        var wss: RtcWssClient? = null
        var session: Session? = null
        var cause = EndCause(SessionEnd.PC_LOST, "pc disconnected")
        try {
            resetSessionState()
            currentStateLabel = if (qrPayload != null) "pairing" else "connecting"
            lastReason = null
            emitStatus()
            if (allowNsdFallback) {
                nsdHint.start()
            }
            val deviceId = keystore.getOrCreateDeviceId()
            val publicKey = keystore.exportUncompressedPublicKey()
            val stored = if (qrPayload == null) keystore.loadPairing() else null
            val pin = qrPayload?.let { CertificatePin(it.certSha256Bytes()) }
                ?: stored?.certPin()
                ?: throw IOException("missing pinned server certificate")

            var activeEndpoint = qrPayload?.wsEndpoint ?: stored!!.wsEndpoint
            wss = try {
                connectWss(activeEndpoint, pin)
            } catch (mismatch: PinMismatchException) {
                throw mismatch
            } catch (firstErr: IOException) {
                val hint = nsdHints.firstOrNull { hintEndpoint(it) != activeEndpoint }
                if (allowNsdFallback && hint != null && !stopRequested.get()) {
                    onLog("Saved endpoint unreachable; trying pinned LAN discovery hint.")
                    activeEndpoint = hintEndpoint(hint)
                    // The next retry takes another hint. Discovery reports each one only once.
                    nsdHints.remove(hint)
                    nsdHints.addLast(hint)
                    try {
                        connectWss(activeEndpoint, pin)
                    } catch (_: PinMismatchException) {
                        nsdHints.remove(hint)
                        throw IOException("the discovered device is not the paired PC")
                    }
                } else {
                    throw firstErr
                }
            }

            val challenge = awaitChallenge(wss)
            var flow = if (qrPayload != null) {
                PairingFlowState.forFirstPair(qrPayload)
            } else {
                PairingFlowState.forReturning(pin)
            }

            val leafDer = wss.peerLeafCertificateDer()
            flow = when (val pinRes = flow.checkPin(leafDer)) {
                is PairingResult.Ok -> pinRes.value
                is PairingResult.Err -> throw PinMismatchException(pinRes.error.message)
            }

            val stepRes = if (qrPayload != null) {
                flow.buildFirstPairRequest(
                    challenge = challenge,
                    deviceId = deviceId,
                    publicKey = publicKey,
                    nowNs = wallClockNs(),
                    sign = keystore::sign
                )
            } else {
                flow.buildReturningRequest(
                    challenge = challenge,
                    deviceId = deviceId,
                    publicKey = publicKey,
                    sign = keystore::sign
                )
            }
            val requestStep = when (stepRes) {
                is PairingResult.Ok -> stepRes.value
                is PairingResult.Err -> throw IOException(stepRes.error.message)
            }
            flow = requestStep.state
            val reqJson = when (val enc = requestStep.request.encode()) {
                is PairingResult.Ok -> enc.value
                is PairingResult.Err -> throw IOException(enc.error.message)
            }
            wss.sendText(reqJson)

            flow = awaitPairingAccepted(wss, flow)
            if (flow.phase != PairingPhase.ACCEPTED) {
                throw PairingRefusedException(flow.lastReasonCode?.wireName ?: "pairing denied")
            }

            // Authenticated! Raise WebSocket message limit and persist pairing.
            wss.setAuthenticatedFrameLimit()
            if (qrPayload != null) {
                keystore.savePairing(qrPayload.certSha256Bytes(), activeEndpoint)
                policy.onPaired()
            } else if (stored != null && stored.wsEndpoint != activeEndpoint) {
                runCatching { keystore.updateLastWsEndpoint(activeEndpoint) }
            }
            nsdHint.stop()

            val live = Session(challenge.session)
            session = live
            activeGeneration = 0uL
            activeSession = live
            wifiLock?.acquire()
            captureSeqCounter.set(0L)
            rateControl.reset(DEFAULT_RTC_BITRATE_BPS, monotonicNs())
            rateControl.onSessionStarted(monotonicNs())
            lastBitrateBps = DEFAULT_RTC_BITRATE_BPS
            currentStateLabel = "probing"
            emitStatus()

            startWriterAndMediaThreads(wss, live)

            val caps = CameraCapsProbe.probe(appContext, preferredLensId, modePreference)
            onLog(
                "Paired (${wss.negotiatedProtocol() ?: "TLS"}); sent ${caps.lenses.size} lenses, " +
                    "${caps.encoders.count { it.hardware }} HW encoders."
            )
            sendEnvelope(live, RtcBody.Caps(caps), droppable = false)

            // Main signalling read loop.
            while (!isOver(live)) {
                val raw = try {
                    wss.readTextMessage()
                } catch (_: SocketTimeoutException) {
                    if (live.sendFailed) break
                    // Only after an empty read: a slow handler leaves unread messages in the socket.
                    if (rateControl.isPeerSilent(monotonicNs())) {
                        endSession(live, SessionEnd.PC_LOST, "nothing received from the PC")
                    }
                    handleTick(live)
                    continue
                }
                // Before decoding: the PC takes everything outside this stamp for network time.
                val receivedNs = monotonicNs()
                if (raw == null) break
                rateControl.onReceived(receivedNs)
                handleIncomingMessage(live, raw, receivedNs)
                handleTick(live)
            }
        } catch (ex: PinMismatchException) {
            cause = EndCause(SessionEnd.PIN_MISMATCH, describe(ex))
        } catch (ex: PairingRefusedException) {
            cause = EndCause(SessionEnd.PAIRING_REFUSED, describe(ex))
        } catch (ex: IOException) {
            cause = EndCause(SessionEnd.PC_LOST, describe(ex))
        } catch (ex: Exception) {
            cause = EndCause(SessionEnd.LOCAL_FAILURE, RtcProtocol.redactErrorText(ex.javaClass.simpleName))
        } finally {
            session?.let { endSession(it, cause.end, cause.reason) }
            teardownMediaAndThreads()
            wss?.close()
        }
        if (stopRequested.get()) return EndCause(SessionEnd.STOPPED, "stopped")
        return session?.end?.get() ?: cause
    }

    private fun hintEndpoint(hint: RtcNsdHint.Hint): String =
        "wss://${hint.hostIpv4}:${hint.port}${RtcWssClient.WS_PATH}"

    private fun describe(ex: IOException): String =
        RtcProtocol.redactErrorText(ex.message ?: ex.javaClass.simpleName)

    /** The socket is published first, so that [stop] can cancel a connect that is still blocking. */
    private fun connectWss(endpoint: String, pin: CertificatePin): RtcWssClient {
        val socket = Socket()
        activeSocket = socket
        if (stopRequested.get()) throw IOException("cancelled")
        return RtcWssClient.connect(
            wsEndpoint = endpoint,
            certPin = pin,
            connectTimeoutMs = CONNECT_TIMEOUT_MS,
            readTimeoutMs = READ_TIMEOUT_MS,
            callerSocket = socket
        )
    }

    private fun isOver(session: Session): Boolean = session.end.get() != null || stopRequested.get()

    /**
     * Ends [session]; the first cause counts. The writer then closes the connection, which the PC
     * sees at once. No `error` message is sent: the PC treats that as final and would not be there
     * for the reconnect.
     */
    private fun endSession(session: Session, end: SessionEnd, reason: String) {
        if (!session.end.compareAndSet(null, EndCause(end, reason))) return
        session.outbound.close()
        synchronized(mediaLock) { mediaLock.notifyAll() }
    }

    private fun awaitChallenge(wss: RtcWssClient): PairChallenge {
        val startNs = monotonicNs()
        while (!stopRequested.get()) {
            val raw = try {
                wss.readTextMessage() ?: throw IOException("closed before pairing challenge")
            } catch (_: SocketTimeoutException) {
                if (monotonicNs() - startNs >= CONNECT_TIMEOUT_MS * 1_000_000L) {
                    throw IOException("no pairing challenge from the PC")
                }
                continue
            }
            return when (val res = PairChallenge.decode(raw)) {
                is PairingResult.Ok -> res.value
                is PairingResult.Err -> throw IOException(res.error.message)
            }
        }
        throw IOException("cancelled during pairing")
    }

    private fun awaitPairingAccepted(wss: RtcWssClient, initial: PairingFlowState): PairingFlowState {
        var flow = initial
        val startNs = monotonicNs()
        while (!stopRequested.get()) {
            val waitedNs = monotonicNs() - startNs
            if (flow.phase == PairingPhase.PENDING_APPROVAL) {
                if (waitedNs >= PAIRING_APPROVAL_TIMEOUT_NS) throw PairingRefusedException("pairing approval timed out")
            } else if (waitedNs >= PAIRING_RESPONSE_TIMEOUT_NS) {
                // Nobody refused anything. The PC answers a request at once, so it is gone.
                throw IOException("no pairing response from the PC")
            }
            val raw = try {
                wss.readTextMessage() ?: throw IOException("closed during pairing handshake")
            } catch (_: SocketTimeoutException) {
                continue
            }
            val resp = when (val dec = PairResponse.decode(raw)) {
                is PairingResult.Ok -> dec.value
                is PairingResult.Err -> throw IOException(dec.error.message)
            }
            flow = when (val next = flow.handleResponse(resp)) {
                is PairingResult.Ok -> next.value
                is PairingResult.Err -> throw IOException(next.error.message)
            }
            when (flow.phase) {
                PairingPhase.ACCEPTED, PairingPhase.DENIED -> return flow
                PairingPhase.PENDING_APPROVAL -> {
                    currentStateLabel = "pending_approval"
                    lastReason = flow.lastReasonCode?.wireName ?: "approve on PC"
                    onLog("Waiting for PC operator approval.")
                    emitStatus()
                }
                else -> Unit
            }
            if (resp.status == PairStatus.DENIED) return flow
        }
        throw IOException("cancelled during pairing")
    }

    private fun handleIncomingMessage(session: Session, raw: String, receivedNs: Long) {
        val decoded = RtcProtocol.decodeFrom(raw, RtcPeer.PC)
        if (decoded is RtcDecodeResult.Err) {
            sendEnvelope(session, decoded.error.toErrorBody(), droppable = false)
            onLog("Ignored invalid PC message (${decoded.error.code}).")
            return
        }
        val env = (decoded as RtcDecodeResult.Ok).envelope
        if (env.session != session.id) {
            return
        }
        when (val body = env.body) {
            is RtcBody.Select -> handleSelect(session, env.generation, body.request)
            is RtcBody.Answer -> handleAnswer(session, env.generation, body.sdp)
            is RtcBody.Ice -> handleRemoteIce(env.generation, body.ice)
            is RtcBody.Ping -> sendEnvelope(
                session,
                RtcBody.Pong(
                    hostSendNs = body.hostSendNs,
                    phoneReceiveNs = receivedNs,
                    phoneReplyNs = receivedNs // replaced by the writer when it is really sent
                ),
                droppable = false
            )
            is RtcBody.HealthBody -> handleHealth(session, body.health.lostPackets, body.health.jitterNs, body.health.decodeQueueAgeNs, body.health.deliveredFps)
            RtcBody.RequestIdr -> maybeRequestSyncFrame()
            is RtcBody.Stop -> {
                onLog("PC requested stop.")
                endSession(session, SessionEnd.PC_STOPPED, "stopped by the PC")
            }
            is RtcBody.Error -> {
                onLog("PC reported error (${RtcProtocol.redactErrorText(body.code)}).")
                // The PC sends `error` only together with `stop`.
                endSession(session, SessionEnd.PC_STOPPED, "stopped by the PC after an error")
            }
            else -> Unit
        }
    }

    private fun handleSelect(session: Session, generation: ULong, req: ModeRequest) {
        if (generation < activeGeneration) return
        // Retires the previous sink first: its camera stops below, which is no loss of the camera.
        val sink = CameraSink(session, generation)
        activeSink = sink
        session.localMedia.onSelect()
        activeGeneration = generation
        activeModeRequest = req
        lastBitrateBps = req.bitrateBps.coerceAtLeast(MIN_BITRATE_BPS)
        rateControl.reset(lastBitrateBps, monotonicNs())
        rateControl.pauseFeedbackTimeout()
        handoff.reset(clearParameterSets = true)
        currentStateLabel = "configuring"
        lastReason = null
        emitStatus()

        val selectedLens = req.lensId.ifBlank { preferredLensId }
        val targetBitrate = req.bitrateBps.coerceIn(MIN_BITRATE_BPS, Int.MAX_VALUE.toLong()).toInt()
        onLog(
            "Selected mode ${req.size.width}x${req.size.height}@${req.fps} " +
                "highSpeed=${req.highSpeed} bitrate=${targetBitrate / 1000}kbps."
        )
        cameraController.startRtcMode(
            lensId = selectedLens,
            width = req.size.width,
            height = req.size.height,
            fps = req.fps,
            bitrateBps = targetBitrate,
            highSpeed = req.highSpeed,
            sink = sink
        )
    }

    private fun handleAnswer(session: Session, generation: ULong, sdp: Sdp) {
        if (generation != activeGeneration) return
        val bridge = activeBridge ?: return
        // The media connection can come up right after the next line.
        session.answerSdp = sdp.value
        if (!bridge.setRemoteAnswer(sdp.value)) {
            endSession(session, SessionEnd.LOCAL_FAILURE, "failed to apply remote sdp answer")
            return
        }
        remoteAnswerApplied = true
        onLog("Applied SDP answer (local ICE sent=${localIceSent.get()}, filtered=${localIceDropped.get()}).")
        flushEarlyRemoteCandidates(bridge)
        currentStateLabel = "streaming"
        emitStatus()
    }

    private fun handleRemoteIce(generation: ULong, ice: IceCandidate) {
        if (generation != activeGeneration) return
        val line = ice.candidate.value
        val mline = ice.sdpMlineIndex ?: 0
        if (!LocalIceFilter.isAllowedHostUdpIpv4(line)) {
            return
        }
        val bridge = activeBridge
        if (bridge != null && remoteAnswerApplied) {
            bridge.addRemoteIceCandidate(mline, line)
        } else {
            synchronized(iceLock) {
                if (earlyRemoteCandidates.size < MAX_EARLY_CANDIDATES) {
                    earlyRemoteCandidates.addLast(RemoteIce(mline, line))
                }
            }
        }
    }

    private fun handleHealth(
        session: Session,
        lostPackets: ULong,
        jitterNs: Long,
        decodeQueueAgeNs: Long,
        deliveredFps: Double
    ) {
        // The PC sends health only over a session whose media connection is up.
        reconnectPolicy?.onStreaming()
        lastDeliveredFps = deliveredFps
        val action = rateControl.onFeedback(
            ReceiverFeedback(
                nowNs = monotonicNs(),
                lostPackets = lostPackets,
                jitterNs = jitterNs,
                decodeQueueAgeNs = decodeQueueAgeNs,
                deliveredFps = deliveredFps
            )
        )
        when (action) {
            RateControlAction.Hold -> Unit
            is RateControlAction.SetBitrate -> {
                lastBitrateBps = action.bitrateBps
                cameraController.setEncoderBitrate(action.bitrateBps.toInt())
            }
            is RateControlAction.RenegotiateLowerMode -> {
                lastBitrateBps = action.bitrateBps
                cameraController.setEncoderBitrate(action.bitrateBps.toInt())
                lastReason = "overload at floor (${action.reason.name.lowercase()})"
                onLog("Sustained link pressure at minimum bitrate; awaiting PC mode step-down.")
            }
            is RateControlAction.Stop -> {
                endSession(session, SessionEnd.FEEDBACK_TIMEOUT, "feedback timeout")
            }
        }
        emitStatus()
    }

    private fun handleTick(session: Session) {
        // Enforce receiver feedback timeout only after the SDP answer is applied.
        if (!remoteAnswerApplied) return
        val action = rateControl.onTick(monotonicNs())
        if (action is RateControlAction.Stop) {
            endSession(session, SessionEnd.FEEDBACK_TIMEOUT, "feedback timeout")
        }
    }

    private fun maybeRequestSyncFrame() {
        if (rateControl.requestSyncFrame(monotonicNs())) {
            cameraController.requestSyncFrame()
        }
    }

    private fun flushEarlyRemoteCandidates(bridge: RtcGstBridge) {
        while (true) {
            val next = synchronized(iceLock) { earlyRemoteCandidates.pollFirst() } ?: return
            bridge.addRemoteIceCandidate(next.mlineIndex, next.candidate)
        }
    }

    private fun ensureBridgeStarted(session: Session) {
        if (bridgeOfferStarted) {
            maybeRequestSyncFrame()
            return
        }
        val bitrateHint = lastBitrateBps.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
        val bridge = RtcGstBridge(
            context = appContext,
            listener = GstListener(session),
            bitrateHintBps = bitrateHint
        )
        if (!bridge.start()) {
            bridge.close()
            endSession(session, SessionEnd.LOCAL_FAILURE, "GStreamer WebRTC bridge failed to start")
            return
        }
        activeBridge = bridge
        bridgeOfferStarted = true
        remoteAnswerApplied = false
        currentStateLabel = "negotiating"
        emitStatus()
        session.localMedia.onBridgeReady()
    }

    /** Camera callbacks of one `select`. */
    private inner class CameraSink(
        private val session: Session,
        private val generation: ULong
    ) : EncodedOutputSink {
        /** Sent with the first picture: until then the encoder can still fail in this mode. */
        @Volatile private var configured: RtcBody.Configured? = null
        @Volatile private var configuredAtNs: Long? = null
        @Volatile private var frameTimes: FrameTimeJoiner? = null

        override fun onStreamConfigured(info: ConfiguredStreamInfo) {
            if (activeSink !== this) return
            activeConfigured = info
            // session.rs accepts exactly one `configured` per `select` generation.
            if (configuredAtNs != null) {
                emitStatus()
                return
            }

            val crop = CropRect(info.cropX, info.cropY, info.cropWidth, info.cropHeight)
            val size = PixelSize(info.width, info.height)
            val rotation = Rotation.fromDegrees(info.rotationDeg) ?: Rotation.R0
            val geometryId = StreamGeometryId.compute(
                lensId = info.lensId,
                crop = crop,
                size = size,
                rotation = rotation,
                mirrored = info.mirrored,
                streamOrientation = StreamOrientation.SENSOR
            )
            val stream = com.tafftracker.taffcam.rtc.ConfiguredStream(
                lensId = info.lensId,
                size = size,
                fps = com.tafftracker.taffcam.rtc.FpsRange(info.minFps, info.maxFps),
                crop = crop,
                rotation = rotation,
                mirrored = info.mirrored,
                colorRange = info.colorRange,
                colorMatrix = info.colorMatrix,
                encoder = info.encoderName,
                geometryId = geometryId,
                streamOrientation = StreamOrientation.SENSOR
            )
            configured = RtcBody.Configured(stream)
            if (frameTimes == null) {
                frameTimes = FrameTimeJoiner(
                    timebase = if (info.timebaseRealtime) SensorTimebase.REALTIME else SensorTimebase.UNKNOWN,
                    sleptNs = clockOffsetNs(from = System::nanoTime, to = ::monotonicNs),
                    report = onLog
                )
                ensureBridgeStarted(session)
            }
            emitStatus()
        }

        private fun sendConfigured() {
            val body = configured
            if (body == null || activeSink !== this) return
            val nowNs = monotonicNs()
            configuredAtNs = nowNs
            rateControl.resumeFeedbackTimeout(nowNs)
            session.localMedia.sendConfigured(generation, body, answered = remoteAnswerApplied)
            // No new answer follows when the bridge outlives a mode change.
            if (remoteAnswerApplied) currentStateLabel = "streaming"
            emitStatus()
        }

        override fun onCaptureResult(sensorTimestampNs: Long, exposureNs: Long) {
            val captureSeq = captureSeqCounter.incrementAndGet().toULong()
            sendFrameTime(frameTimes?.onCapture(captureSeq, sensorTimestampNs, exposureNs))
        }

        fun onRtpMapped(ssrcU32: Long, rtpTimestampU32: Long, ptsNs: Long) {
            sendFrameTime(frameTimes?.onRtpMapped(ptsNs, ssrcU32, rtpTimestampU32))
        }

        private fun sendFrameTime(frameTime: FrameTime?) {
            if (frameTime == null || activeSink !== this) return
            if (!firstRtpMappedLogged) {
                firstRtpMappedLogged = true
                onLog("Mapped first frame_time (timebase=${frameTime.timebase.wireName}).")
            }
            session.outbound.offer(generation, RtcBody.FrameTimeBody(frameTime), droppable = true)
        }

        override fun onCodecConfig(spsPpsBytes: ByteArray, width: Int, height: Int) {
            handoff.offer(EncodedPicture(ptsNs = 0L, data = spsPpsBytes, isCodecConfig = true))
        }

        override fun onEncodedFrame(
            bytes: ByteArray,
            ptsUs: Long,
            isKeyFrame: Boolean,
            isCodecConfig: Boolean,
            width: Int,
            height: Int
        ) {
            val encoderOutputNs = monotonicNs()
            if (isCodecConfig) {
                handoff.offer(EncodedPicture(ptsNs = 0L, data = bytes, isCodecConfig = true))
                return
            }
            if (ptsUs < 0L || ptsUs > Long.MAX_VALUE / 1_000L) {
                return
            }
            if (configuredAtNs == null) sendConfigured()
            val ptsNs = ptsUs * 1_000L
            val origin = mediaPtsOriginNs.let { existing ->
                if (existing >= 0L && ptsNs >= existing) existing
                else ptsNs.also { mediaPtsOriginNs = it }
            }
            val gstPtsNs = ptsNs - origin
            sendFrameTime(frameTimes?.onEncoded(gstPtsNs, ptsUs, encoderOutputNs))
            when (val offer = handoff.offer(EncodedPicture(ptsNs = gstPtsNs, data = bytes, isCodecConfig = false))) {
                is OfferResult.Accepted -> {
                    synchronized(mediaLock) { mediaLock.notifyAll() }
                }
                is OfferResult.Overflowed -> {
                    if (offer.requestSyncFrame) {
                        maybeRequestSyncFrame()
                    }
                }
                is OfferResult.DroppedAwaitingIdr -> maybeRequestSyncFrame()
                is OfferResult.CodecConfigStored, is OfferResult.DroppedInvalid -> Unit
            }
        }

        override fun onEncoderStopped() {
            if (activeSink !== this || isOver(session)) return
            val runningNs = configuredAtNs?.let { monotonicNs() - it } ?: 0L
            if (runningNs > CAMERA_PROVEN_NS) {
                endSession(session, SessionEnd.CAMERA_LOST, "camera stopped")
            } else {
                // The PC answers a missing `configured` or missing pictures with another mode, or ends the session.
                onLog("The camera could not run this mode; waiting for the PC.")
            }
        }
    }

    private inner class GstListener(private val session: Session) : RtcGstBridge.Listener {
        override fun onLocalOffer(sdpText: String) {
            if (!offerSentLogged) {
                offerSentLogged = true
                onLog("SDP offer ready.")
            }
            session.localMedia.onOffer(RtcBody.Offer(Sdp(sdpText)))
        }

        override fun onLocalCandidate(mlineIndex: Int, candidateLine: String) {
            if (!LocalIceFilter.isAllowedHostUdpIpv4(candidateLine)) {
                localIceDropped.incrementAndGet()
                return
            }
            val n = localIceSent.incrementAndGet()
            if (n == 1L) {
                onLog("First allowed host-UDP ICE candidate ready.")
            }
            session.localMedia.onCandidate(
                RtcBody.Ice(
                    IceCandidate(
                        candidate = CandidateLine(candidateLine),
                        sdpMid = "0",
                        sdpMlineIndex = mlineIndex
                    )
                )
            )
        }

        override fun onPeerConnected(certificatePem: String): Boolean {
            if (!PeerCertificate.isAnnounced(session.answerSdp, certificatePem)) {
                endSession(session, SessionEnd.LOCAL_FAILURE, "the media connection does not have the PC's certificate")
                return false
            }
            // The key frame of an earlier request may still be stopped by the gate that opens now.
            rateControl.syncCoalescer.reset()
            return true
        }

        override fun onRtpMapped(ssrcU32: Long, rtpTimestampU32: Long, ptsNs: Long) {
            activeSink?.onRtpMapped(ssrcU32, rtpTimestampU32, ptsNs)
        }

        override fun onKeyframeRequested() {
            maybeRequestSyncFrame()
        }

        override fun onError(message: String) {
            val redacted = RtcProtocol.redactErrorText(message)
            onLog("WebRTC error: $redacted")
            endSession(session, SessionEnd.LOCAL_FAILURE, redacted)
        }
    }

    private fun startWriterAndMediaThreads(wss: RtcWssClient, session: Session) {
        val tx = Thread({ writerLoop(wss, session) }, "taff-rtc-tx")
        val media = Thread({ mediaPumpLoop(session) }, "taff-rtc-media")
        synchronized(stateLock) {
            writerThread = tx
            mediaThread = media
        }
        tx.start()
        media.start()
    }

    private fun writerLoop(wss: RtcWssClient, session: Session) {
        try {
            while (true) {
                val next = session.outbound.take() ?: break
                val encoded = RtcProtocol.encode(next.stampedAtSend(monotonicNs()))
                if (encoded is RtcEncodeResult.Ok) {
                    wss.sendText(encoded.json)
                }
            }
            // Also wakes the control thread out of its blocking read.
            wss.close()
        } catch (_: IOException) {
            // The control thread decides: a `stop` that the PC sent before it closed may still be unread.
            session.sendFailed = true
        }
    }

    private fun mediaPumpLoop(session: Session) {
        while (!isOver(session)) {
            if (rateControl.syncCoalescer.takeDue(monotonicNs())) cameraController.requestSyncFrame()
            val picture = synchronized(mediaLock) {
                var next = handoff.poll()
                while (next == null && !isOver(session)) {
                    try {
                        mediaLock.wait(100L)
                    } catch (_: InterruptedException) {
                        return
                    }
                    next = handoff.poll()
                }
                next
            } ?: break

            val bridge = activeBridge
            if (bridge == null || !bridge.isStarted) {
                handoff.reset(clearParameterSets = false)
                continue
            }
            val annexB = AnnexBFormatter.format(picture) ?: continue
            if (!bridge.pushAccessUnit(annexB = annexB, ptsNs = picture.ptsNs, isKeyFrame = picture.isIdr)) {
                maybeRequestSyncFrame()
                continue
            }
            if (picture.isIdr) rateControl.syncCoalescer.onKeyFrameSent()
            rateControl.onPictureSent(annexB.size)
            if (!firstFramePushedLogged) {
                firstFramePushedLogged = true
                onLog("Pushed first H.264 access unit (idr=${picture.isIdr}, bytes=${annexB.size}).")
            }
        }
    }

    private fun sendEnvelope(session: Session, body: RtcBody, droppable: Boolean) {
        session.outbound.offer(activeGeneration, body, droppable)
    }

    private fun teardownMediaAndThreads() {
        wifiLock?.release()
        activeSession = null
        activeSink = null
        cameraController.stopRtcMode()
        val bridge = activeBridge
        activeBridge = null
        bridgeOfferStarted = false
        remoteAnswerApplied = false
        bridge?.let { runCatching { it.close() } }

        synchronized(mediaLock) { mediaLock.notifyAll() }

        val media = synchronized(stateLock) { mediaThread.also { mediaThread = null } }
        if (media != null && media !== Thread.currentThread()) {
            try { media.join(JOIN_TIMEOUT_MS) } catch (_: InterruptedException) { Thread.currentThread().interrupt() }
        }
        val tx = synchronized(stateLock) { writerThread.also { writerThread = null } }
        if (tx != null && tx !== Thread.currentThread()) {
            try { tx.join(JOIN_TIMEOUT_MS) } catch (_: InterruptedException) { Thread.currentThread().interrupt() }
        }
        handoff.reset(clearParameterSets = true)
        synchronized(iceLock) { earlyRemoteCandidates.clear() }
    }

    private fun resetSessionState() {
        handoff.reset(clearParameterSets = true)
        synchronized(iceLock) { earlyRemoteCandidates.clear() }
        activeConfigured = null
        activeModeRequest = null
        lastDeliveredFps = 0.0
        bridgeOfferStarted = false
        remoteAnswerApplied = false
        offerSentLogged = false
        firstFramePushedLogged = false
        firstRtpMappedLogged = false
        localIceSent.set(0L)
        localIceDropped.set(0L)
        mediaPtsOriginNs = -1L
    }

    private fun emitStatus() {
        val cfg = activeConfigured
        val req = activeModeRequest
        onStatus(
            RtcStatusSnapshot(
                state = currentStateLabel,
                paired = hasPairing(),
                lensId = cfg?.lensId ?: preferredLensId,
                width = cfg?.width ?: req?.size?.width ?: 0,
                height = cfg?.height ?: req?.size?.height ?: 0,
                requestedFps = req?.fps ?: 0,
                aeFpsMin = cfg?.minFps ?: 0,
                aeFpsMax = cfg?.maxFps ?: 0,
                deliveredFps = lastDeliveredFps,
                encoderLabel = cfg?.encoderName,
                hardwareEncoder = cfg?.hardwareEncoder,
                timebaseRealtime = cfg?.timebaseRealtime,
                bitrateBps = lastBitrateBps,
                lastReason = lastReason
            )
        )
    }

    private fun loadPreferredLensId(): String? =
        prefs.getString(KEY_PREFERRED_LENS, null)?.takeIf { it.isNotBlank() }

    private fun loadModePreference(): RtcModePreference {
        val raw = prefs.getString(KEY_MODE_PREF, null) ?: return RtcModePreference.AUTO
        return RtcModePreference.entries.firstOrNull { it.name == raw } ?: RtcModePreference.AUTO
    }

    companion object {
        private const val UI_PREFS_NAME = "taffcam_rtc_ui_prefs"
        private const val KEY_PREFERRED_LENS = "preferred_lens_id"
        private const val KEY_MODE_PREF = "mode_pref"
        private const val DEFAULT_RTC_BITRATE_BPS = 4_000_000L
        private const val MIN_BITRATE_BPS = 500_000L
        private const val MAX_OUTBOUND_QUEUE = 128
        private const val MAX_EARLY_CANDIDATES = 32
        private const val CONNECT_TIMEOUT_MS = 5_000
        private const val READ_TIMEOUT_MS = 500
        private const val JOIN_TIMEOUT_MS = 1_500L
        private const val STOP_GRACE_MS = 500L
        private const val PAIRING_APPROVAL_TIMEOUT_NS = 60_000_000_000L
        private const val PAIRING_RESPONSE_TIMEOUT_NS = 8_000_000_000L
        /** Longer than the PC tries a mode before it remembers it. */
        private const val CAMERA_PROVEN_NS = 20_000_000_000L

        // From API 34 on the system turns the older mode into the low-latency one.
        @Suppress("DEPRECATION")
        private val WIFI_LOCK_MODE: Int = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            WifiManager.WIFI_MODE_FULL_LOW_LATENCY
        } else {
            WifiManager.WIFI_MODE_FULL_HIGH_PERF
        }

        private fun monotonicNs(): Long = SystemClock.elapsedRealtimeNanos()
        private fun wallClockNs(): Long = System.currentTimeMillis() * 1_000_000L
    }
}
