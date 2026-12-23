package com.tafftracker.taffcam.rtc

/** Why a session ended. Only a lost PC, camera or media bridge may lead to a reconnect. */
enum class SessionEnd(val retryable: Boolean) {
    /** I/O error, end of stream, or the PC could not be reached. */
    PC_LOST(true),
    FEEDBACK_TIMEOUT(true),
    CAMERA_LOST(true),
    /** WebRTC bridge or another local error. */
    LOCAL_FAILURE(true),
    /** Stop, "Forget PC", a legacy start or the app leaving the foreground. */
    STOPPED(false),
    PC_STOPPED(false),
    PAIRING_REFUSED(false),
    PIN_MISMATCH(false)
}

sealed class ReconnectDecision {
    data class RetryAfter(val delayMs: Long) : ReconnectDecision()
    data object GiveUp : ReconnectDecision()
    data object Finish : ReconnectDecision()
}

/**
 * Decides what follows the end of a session. One instance lives from the user's Connect or QR scan
 * until the connection is given up or stopped.
 */
class ReconnectPolicy(pairedAtStart: Boolean, private val nowNs: () -> Long) {
    /** Retries need the stored pairing, which a QR invitation creates only once it was accepted. */
    @Volatile
    var paired: Boolean = pairedAtStart
        private set

    private var nextDelayMs = FIRST_DELAY_MS
    private var failingSinceNs = nowNs()
    private var streamingSinceNs: Long? = null

    fun onPaired() {
        paired = true
    }

    fun onStreaming() {
        if (streamingSinceNs == null) streamingSinceNs = nowNs()
    }

    fun onSessionEnded(end: SessionEnd): ReconnectDecision {
        val now = nowNs()
        val streamedNs = streamingSinceNs?.let { now - it } ?: 0L
        streamingSinceNs = null
        if (!end.retryable || !paired) return ReconnectDecision.Finish
        if (streamedNs >= GOOD_SESSION_NS) {
            nextDelayMs = FIRST_DELAY_MS
            failingSinceNs = now
        }
        if (now - failingSinceNs >= GIVE_UP_AFTER_NS) return ReconnectDecision.GiveUp
        val delayMs = nextDelayMs
        nextDelayMs = minOf(delayMs * 2, MAX_DELAY_MS)
        return ReconnectDecision.RetryAfter(delayMs)
    }

    private companion object {
        const val FIRST_DELAY_MS = 500L
        const val MAX_DELAY_MS = 8_000L
        const val GOOD_SESSION_NS = 10_000_000_000L
        const val GIVE_UP_AFTER_NS = 600_000_000_000L
    }
}
