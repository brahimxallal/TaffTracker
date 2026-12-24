package com.tafftracker.taffcam.rtc

import kotlin.math.max
import kotlin.math.min

/**
 * Coalesces repeated IDR/sync-frame requests within a cooldown window. A request inside it can mean that
 * the key frame of the last one was damaged on its way, so [takeDue] makes up for it when the window
 * ends, unless another key frame went out after it.
 */
class SyncFrameCoalescer(private val cooldownNs: Long) {
    private var lastEmitNs: Long? = null
    private var owed = false
    var emittedCount: Long = 0L
        private set
    var coalescedCount: Long = 0L
        private set

    init {
        require(cooldownNs >= 0L) { "cooldownNs must be >= 0" }
    }

    @Synchronized
    fun request(nowNs: Long): Boolean {
        val last = lastEmitNs
        if (last != null) {
            val elapsed = nowNs - last
            if (elapsed < 0L || elapsed < cooldownNs) {
                coalescedCount++
                owed = true
                return false
            }
        }
        lastEmitNs = nowNs
        owed = false
        emittedCount++
        return true
    }

    @Synchronized
    fun takeDue(nowNs: Long): Boolean = owed && request(nowNs)

    @Synchronized
    fun onKeyFrameSent() {
        owed = false
    }

    @Synchronized
    fun reset() {
        lastEmitNs = null
        owed = false
    }
}

data class RateControlConfig(
    val minBitrateBps: Long = 500_000L,
    val maxBitrateBps: Long = 8_000_000L,
    val syncCooldownNs: Long = 150_000_000L,
    val feedbackTimeoutNs: Long = 3_000_000_000L,
    val peerSilenceTimeoutNs: Long = 8_000_000_000L,
    val firstMessageTimeoutNs: Long = 15_000_000_000L,
    val lossWindowNs: Long = 1_000_000_000L,
    val lossHoldShare: Double = 0.02,
    val lossCutShare: Double = 0.10,
    val jitterHighNs: Long = 15_000_000L,
    val queueAgeHighNs: Long = 30_000_000L,
    val reductionFactor: Double = 0.75,
    val minDecreaseIntervalNs: Long = 500_000_000L,
    val cleanWindowBeforeIncreaseNs: Long = 5_000_000_000L,
    val increaseStepBps: Long = 250_000L,
    val minIncreaseIntervalNs: Long = 2_000_000_000L,
    val overloadDurationForDowngradeNs: Long = 4_000_000_000L
) {
    init {
        require(minBitrateBps > 0L) { "minBitrateBps must be > 0" }
        require(maxBitrateBps >= minBitrateBps) { "maxBitrateBps must be >= minBitrateBps" }
        require(reductionFactor > 0.0 && reductionFactor < 1.0) { "reductionFactor must be in (0, 1)" }
        require(increaseStepBps > 0L) { "increaseStepBps must be > 0" }
        require(feedbackTimeoutNs > 0L) { "feedbackTimeoutNs must be > 0" }
    }
}

data class ReceiverFeedback(
    val nowNs: Long,
    val lostPackets: ULong,
    val jitterNs: Long,
    val decodeQueueAgeNs: Long,
    val deliveredFps: Double
)

enum class PressureReason {
    PACKET_LOSS,
    HIGH_JITTER,
    HIGH_QUEUE_AGE,
    RECOVERY
}

enum class StopReason {
    FEEDBACK_TIMEOUT
}

sealed class RateControlAction {
    data object Hold : RateControlAction()
    data class SetBitrate(val bitrateBps: Long, val reason: PressureReason) : RateControlAction()
    data class RenegotiateLowerMode(val bitrateBps: Long, val reason: PressureReason) : RateControlAction()
    data class Stop(val reason: StopReason) : RateControlAction()
}

/**
 * Receiver-feedback bitrate controller paired with a sync-frame coalescer.
 * Decreases bitrate quickly under heavy loss, jitter, or decode-queue age pressure, holds it under
 * moderate loss and ignores a stray lost packet (thresholds of Google Congestion Control),
 * recommends renegotiating a lower mode on sustained overload at the floor,
 * recovers slowly only after sustained clean delivery, and stops on feedback timeout.
 */
class RtcRateControl(
    private val config: RateControlConfig,
    initialBitrateBps: Long,
    initialNowNs: Long
) {
    val syncCoalescer = SyncFrameCoalescer(config.syncCooldownNs)

    @Volatile
    var currentBitrateBps: Long = initialBitrateBps.coerceIn(config.minBitrateBps, config.maxBitrateBps)
        private set

    private var lastFeedbackNs: Long = initialNowNs
    private var lastLostPackets: ULong? = null
    private var sentPackets: Long = 0L

    /** Where the open loss window began, and what the last complete one showed. */
    private var windowStartNs: Long = 0L
    private var windowLostPackets: ULong = 0uL
    private var windowSentPackets: Long = 0L
    private var lossShare: Double = 0.0
    private var lastDecreaseNs: Long? = null
    private var lastIncreaseNs: Long? = null
    private var cleanSinceNs: Long? = null
    private var overloadSinceNs: Long? = null
    private var downgradeRecommended: Boolean = false
    private var stopped: Boolean = false
    private var feedbackPaused: Boolean = false
    private var awaitingFirstFeedback: Boolean = false
    private var lastReceivedNs: Long = initialNowNs
    private var awaitingFirstMessage: Boolean = false

    /**
     * The PC opens its decoder before its first message, and sends its first feedback when the media
     * connection is up. A busy PC takes long for both.
     */
    @Synchronized
    fun onSessionStarted(nowNs: Long) {
        lastReceivedNs = nowNs
        awaitingFirstMessage = true
        awaitingFirstFeedback = true
    }

    @Synchronized
    fun requestSyncFrame(nowNs: Long): Boolean = syncCoalescer.request(nowNs)

    @Synchronized
    fun onPictureSent(bytes: Int) {
        sentPackets += (bytes + RTP_PACKET_BYTES - 1) / RTP_PACKET_BYTES
    }

    @Synchronized
    fun onFeedback(feedback: ReceiverFeedback): RateControlAction {
        if (stopped) return RateControlAction.Stop(StopReason.FEEDBACK_TIMEOUT)
        if (feedback.nowNs < lastFeedbackNs) return RateControlAction.Hold

        lastFeedbackNs = feedback.nowNs
        awaitingFirstFeedback = false
        val previousLoss = lastLostPackets
        lastLostPackets = feedback.lostPackets
        // A decrease in cumulative loss indicates a sender/receiver counter reset, not loss.
        val restarted = previousLoss == null || feedback.lostPackets < previousLoss
        val judged = !restarted && feedback.nowNs - windowStartNs >= config.lossWindowNs
        if (restarted) {
            lossShare = 0.0
        } else if (judged) {
            val lost = feedback.lostPackets - windowLostPackets
            lossShare = lost.toDouble() / max(1L, sentPackets - windowSentPackets)
        }
        if (restarted || judged) {
            windowStartNs = feedback.nowNs
            windowLostPackets = feedback.lostPackets
            windowSentPackets = sentPackets
        }

        val pressure = when {
            judged && lossShare > config.lossCutShare -> PressureReason.PACKET_LOSS
            feedback.decodeQueueAgeNs >= config.queueAgeHighNs -> PressureReason.HIGH_QUEUE_AGE
            feedback.jitterNs >= config.jitterHighNs -> PressureReason.HIGH_JITTER
            else -> null
        }

        if (pressure != null) {
            cleanSinceNs = null
            val overloadStart = overloadSinceNs ?: feedback.nowNs.also { overloadSinceNs = it }
            val canDecrease = lastDecreaseNs == null ||
                (feedback.nowNs - lastDecreaseNs!!) >= config.minDecreaseIntervalNs
            if (currentBitrateBps > config.minBitrateBps && canDecrease) {
                val next = max(config.minBitrateBps, (currentBitrateBps.toDouble() * config.reductionFactor).toLong())
                if (next < currentBitrateBps) {
                    currentBitrateBps = next
                    lastDecreaseNs = feedback.nowNs
                    return RateControlAction.SetBitrate(next, pressure)
                }
            }
            if (currentBitrateBps <= config.minBitrateBps &&
                !downgradeRecommended &&
                (feedback.nowNs - overloadStart) >= config.overloadDurationForDowngradeNs
            ) {
                downgradeRecommended = true
                return RateControlAction.RenegotiateLowerMode(currentBitrateBps, pressure)
            }
            return RateControlAction.Hold
        }

        // The share of the last window counts until the next one is judged, but it cuts only once.
        if (lossShare <= config.lossCutShare) {
            overloadSinceNs = null
            downgradeRecommended = false
        }
        if (lossShare > config.lossHoldShare) {
            cleanSinceNs = null
            return RateControlAction.Hold
        }
        val cleanStart = cleanSinceNs ?: feedback.nowNs.also { cleanSinceNs = it }
        val cleanLongEnough = (feedback.nowNs - cleanStart) >= config.cleanWindowBeforeIncreaseNs
        val canIncrease = lastIncreaseNs == null ||
            (feedback.nowNs - lastIncreaseNs!!) >= config.minIncreaseIntervalNs
        if (currentBitrateBps < config.maxBitrateBps && cleanLongEnough && canIncrease) {
            val next = min(config.maxBitrateBps, currentBitrateBps + config.increaseStepBps)
            currentBitrateBps = next
            lastIncreaseNs = feedback.nowNs
            return RateControlAction.SetBitrate(next, PressureReason.RECOVERY)
        }
        return RateControlAction.Hold
    }

    @Synchronized
    fun onTick(nowNs: Long): RateControlAction {
        if (stopped) return RateControlAction.Stop(StopReason.FEEDBACK_TIMEOUT)
        if (feedbackPaused || awaitingFirstFeedback) return RateControlAction.Hold
        val elapsed = nowNs - lastFeedbackNs
        if (elapsed >= config.feedbackTimeoutNs) {
            stopped = true
            return RateControlAction.Stop(StopReason.FEEDBACK_TIMEOUT)
        }
        return RateControlAction.Hold
    }

    /** The PC sends no feedback between `select` and `configured`, so the timeout rests that long. */
    @Synchronized
    fun pauseFeedbackTimeout() {
        feedbackPaused = true
    }

    @Synchronized
    fun resumeFeedbackTimeout(nowNs: Long) {
        feedbackPaused = false
        lastFeedbackNs = nowNs
    }

    /** Any message counts, not only feedback. */
    @Synchronized
    fun onReceived(nowNs: Long) {
        lastReceivedNs = nowNs
        awaitingFirstMessage = false
    }

    /** The PC pings in every state of an accepted session, so silence means that the link is dead. */
    @Synchronized
    fun isPeerSilent(nowNs: Long): Boolean = nowNs - lastReceivedNs >=
        if (awaitingFirstMessage) config.firstMessageTimeoutNs else config.peerSilenceTimeoutNs

    @Synchronized
    fun reset(initialBitrateBps: Long, nowNs: Long) {
        currentBitrateBps = initialBitrateBps.coerceIn(config.minBitrateBps, config.maxBitrateBps)
        lastFeedbackNs = nowNs
        lastLostPackets = null
        lastDecreaseNs = null
        lastIncreaseNs = null
        cleanSinceNs = null
        overloadSinceNs = null
        downgradeRecommended = false
        stopped = false
        feedbackPaused = false
        syncCoalescer.reset()
    }

    private companion object {
        /** `mtu` of rtph264pay in taff_gst_rtc.c. */
        const val RTP_PACKET_BYTES = 1200
    }
}
