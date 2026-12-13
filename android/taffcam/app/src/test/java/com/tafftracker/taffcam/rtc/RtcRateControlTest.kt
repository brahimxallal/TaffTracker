package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RtcRateControlTest {

    @Test
    fun syncFrameCoalescerSuppressesRepeatsInsideCooldownWindow() {
        val coalescer = SyncFrameCoalescer(cooldownNs = 250_000_000L)
        assertTrue(coalescer.request(1_000_000_000L))
        assertFalse(coalescer.request(1_100_000_000L))
        assertFalse(coalescer.request(1_249_999_999L))
        assertTrue(coalescer.request(1_250_000_000L))
        assertEquals(2L, coalescer.emittedCount)
        assertEquals(2L, coalescer.coalescedCount)

        // Backwards clock does not spam sync requests.
        assertFalse(coalescer.request(1_000_000_000L))

        coalescer.reset()
        assertTrue(coalescer.request(1_000_000_000L))
    }

    @Test
    fun aRequestInsideTheCooldownIsMadeUpForUnlessAKeyFrameFollowsIt() {
        val ms = 1_000_000L
        val coalescer = SyncFrameCoalescer(cooldownNs = 250 * ms)
        assertTrue(coalescer.request(0L))
        assertFalse("nothing was refused", coalescer.takeDue(300 * ms))

        // The loss that asked for this key frame is reported over two ways.
        assertTrue(coalescer.request(300 * ms))
        assertFalse(coalescer.request(305 * ms))
        coalescer.onKeyFrameSent()
        assertFalse("the key frame answers both", coalescer.takeDue(600 * ms))

        // This key frame is damaged on its way, and so is the next one.
        assertTrue(coalescer.request(600 * ms))
        coalescer.onKeyFrameSent()
        assertFalse(coalescer.request(660 * ms))
        assertFalse(coalescer.takeDue(849 * ms))
        assertTrue(coalescer.takeDue(850 * ms))
        assertFalse("once", coalescer.takeDue(851 * ms))
        coalescer.onKeyFrameSent()
        assertFalse(coalescer.request(910 * ms))
        assertTrue(coalescer.takeDue(1_100 * ms))

        coalescer.request(1_160 * ms)
        coalescer.reset()
        assertFalse(coalescer.takeDue(2_000 * ms))
    }

    @Test
    fun reducesBitrateOnLossJitterAndQueueAgeThenRecommendsLowerMode() {
        val cfg = RateControlConfig(
            minBitrateBps = 1_000_000L,
            maxBitrateBps = 6_000_000L,
            reductionFactor = 0.5,
            minDecreaseIntervalNs = 500_000_000L,
            overloadDurationForDowngradeNs = 2_000_000_000L,
            jitterHighNs = 15_000_000L,
            queueAgeHighNs = 30_000_000L
        )
        val rc = RtcRateControl(cfg, initialBitrateBps = 4_000_000L, initialNowNs = 0L)

        // Baseline feedback with 0 lost packets.
        assertEquals(
            RateControlAction.Hold,
            rc.onFeedback(ReceiverFeedback(0L, lostPackets = 0uL, jitterNs = 1_000_000L, decodeQueueAgeNs = 5_000_000L, deliveredFps = 60.0))
        )

        // Loss over one second cuts bitrate from 4M -> 2M.
        assertEquals(
            RateControlAction.SetBitrate(2_000_000L, PressureReason.PACKET_LOSS),
            rc.onFeedback(ReceiverFeedback(1_000_000_000L, lostPackets = 3uL, jitterNs = 1_000_000L, decodeQueueAgeNs = 5_000_000L, deliveredFps = 58.0))
        )

        // Debounced inside minDecreaseIntervalNs.
        assertEquals(
            RateControlAction.Hold,
            rc.onFeedback(ReceiverFeedback(1_300_000_000L, lostPackets = 5uL, jitterNs = 20_000_000L, decodeQueueAgeNs = 40_000_000L, deliveredFps = 55.0))
        )

        // High queue age cuts bitrate from 2M -> 1M (floor).
        assertEquals(
            RateControlAction.SetBitrate(1_000_000L, PressureReason.HIGH_QUEUE_AGE),
            rc.onFeedback(ReceiverFeedback(1_600_000_000L, lostPackets = 5uL, jitterNs = 2_000_000L, decodeQueueAgeNs = 35_000_000L, deliveredFps = 50.0))
        )

        // Sustained jitter overload at minimum bitrate recommends lower-mode renegotiation.
        assertEquals(
            RateControlAction.Hold,
            rc.onFeedback(ReceiverFeedback(2_400_000_000L, lostPackets = 5uL, jitterNs = 20_000_000L, decodeQueueAgeNs = 5_000_000L, deliveredFps = 45.0))
        )
        assertEquals(
            RateControlAction.RenegotiateLowerMode(1_000_000L, PressureReason.HIGH_JITTER),
            rc.onFeedback(ReceiverFeedback(3_100_000_000L, lostPackets = 5uL, jitterNs = 20_000_000L, decodeQueueAgeNs = 5_000_000L, deliveredFps = 40.0))
        )
    }

    /**
     * 60 pictures per second at the current bitrate. The PC sends health twice per second and refreshes
     * its loss counter once per second, between two health messages.
     */
    private class Link(private val rc: RtcRateControl) {
        val actions = ArrayList<RateControlAction>()
        private var picture = 0L
        private var lost = 0.0
        private var counted = 0uL

        fun run(seconds: Int, lossShare: Double = 0.0, lostEvery5s: Int = 0) = repeat(seconds * 60) {
            val bytes = (rc.currentBitrateBps / 8 / 60).toInt()
            rc.onPictureSent(bytes)
            lost += lossShare * ((bytes + 1_199) / 1_200)
            picture++
            if (picture % 300 == 100L) lost += lostEvery5s
            if (picture % 60 == 40L) counted = lost.toULong()
            if (picture % 30 == 0L) {
                actions += rc.onFeedback(ReceiverFeedback(picture * 1_000_000_000L / 60, counted, 1_000_000L, 2_000_000L, 60.0))
            }
        }

        fun cuts() = actions.count { it is RateControlAction.SetBitrate && it.reason == PressureReason.PACKET_LOSS }
    }

    @Test
    fun aLostPacketNowAndThenDoesNotKeepTheBitrateDown() {
        val rc = RtcRateControl(RateControlConfig(), initialBitrateBps = 6_000_000L, initialNowNs = 0L)
        val link = Link(rc)
        link.run(seconds = 180, lostEvery5s = 1)
        assertEquals(0, link.cuts())
        assertEquals(8_000_000L, rc.currentBitrateBps)

        // At the floor a packet is a bigger share of the few that are sent.
        val low = RtcRateControl(RateControlConfig(), initialBitrateBps = 500_000L, initialNowNs = 0L)
        Link(low).run(seconds = 180, lostEvery5s = 1)
        assertEquals(8_000_000L, low.currentBitrateBps)
    }

    @Test
    fun moderateLossHoldsTheBitrateAndRestartsTheCleanWindow() {
        val rc = RtcRateControl(RateControlConfig(), initialBitrateBps = 4_000_000L, initialNowNs = 0L)
        val link = Link(rc)
        link.run(seconds = 60, lossShare = 0.05)
        assertTrue(link.actions.all { it == RateControlAction.Hold })

        link.run(seconds = 5)
        assertEquals(4_000_000L, rc.currentBitrateBps)
        link.run(seconds = 3)
        assertEquals(4_250_000L, rc.currentBitrateBps)
    }

    @Test
    fun heavyLossGoesDownToTheFloorThenRecommendsLowerModeAndRecovers() {
        val rc = RtcRateControl(RateControlConfig(), initialBitrateBps = 6_000_000L, initialNowNs = 0L)
        val link = Link(rc)
        link.run(seconds = 5, lossShare = 0.2)
        // One cut per window of one second: the same loss does not count twice.
        assertEquals(4, link.cuts())
        link.run(seconds = 10, lossShare = 0.2)
        assertEquals(500_000L, rc.currentBitrateBps)
        assertEquals(
            listOf<RateControlAction>(RateControlAction.RenegotiateLowerMode(500_000L, PressureReason.PACKET_LOSS)),
            link.actions.filterIsInstance<RateControlAction.RenegotiateLowerMode>()
        )

        link.run(seconds = 5)
        assertEquals(500_000L, rc.currentBitrateBps)
        link.run(seconds = 70)
        assertEquals(8_000_000L, rc.currentBitrateBps)
    }

    @Test
    fun aBurstThatTheCounterShowsLaterCutsOnce() {
        val rc = RtcRateControl(RateControlConfig(), initialBitrateBps = 4_000_000L, initialNowNs = 0L)
        // A counter that already stands high is no loss of this session.
        val counter = listOf(900uL, 900uL, 900uL, 1_000uL, 1_000uL, 1_000uL, 1_000uL, 1_000uL)
        val actions = counter.mapIndexed { i, lost ->
            repeat(200) { rc.onPictureSent(1_000) }
            rc.onFeedback(ReceiverFeedback(i * 500_000_000L, lost, 0L, 0L, 60.0))
        }
        assertEquals(listOf(4), actions.indices.filter { actions[it] != RateControlAction.Hold })
        assertEquals(RateControlAction.SetBitrate(3_000_000L, PressureReason.PACKET_LOSS), actions[4])
    }

    @Test
    fun recoversSlowlyOnlyAfterSustainedCleanDelivery() {
        val cfg = RateControlConfig(
            minBitrateBps = 1_000_000L,
            maxBitrateBps = 4_000_000L,
            cleanWindowBeforeIncreaseNs = 5_000_000_000L,
            minIncreaseIntervalNs = 2_000_000_000L,
            increaseStepBps = 250_000L
        )
        val rc = RtcRateControl(cfg, initialBitrateBps = 2_000_000L, initialNowNs = 0L)

        // Clean at t=0, t=4s -> still holding.
        assertEquals(
            RateControlAction.Hold,
            rc.onFeedback(ReceiverFeedback(0L, 0uL, 1_000_000L, 4_000_000L, 60.0))
        )
        assertEquals(
            RateControlAction.Hold,
            rc.onFeedback(ReceiverFeedback(4_000_000_000L, 0uL, 1_000_000L, 4_000_000L, 60.0))
        )

        // Clean at t=5s -> increases slowly by 250 kbps.
        assertEquals(
            RateControlAction.SetBitrate(2_250_000L, PressureReason.RECOVERY),
            rc.onFeedback(ReceiverFeedback(5_000_000_000L, 0uL, 1_000_000L, 4_000_000L, 60.0))
        )

        // Inside increase interval -> hold.
        assertEquals(
            RateControlAction.Hold,
            rc.onFeedback(ReceiverFeedback(6_000_000_000L, 0uL, 1_000_000L, 4_000_000L, 60.0))
        )

        // After interval -> next step.
        assertEquals(
            RateControlAction.SetBitrate(2_500_000L, PressureReason.RECOVERY),
            rc.onFeedback(ReceiverFeedback(7_000_000_000L, 0uL, 1_000_000L, 4_000_000L, 60.0))
        )
    }

    @Test
    fun feedbackTimeoutSignalsStop() {
        val cfg = RateControlConfig(feedbackTimeoutNs = 3_000_000_000L)
        val rc = RtcRateControl(cfg, initialBitrateBps = 4_000_000L, initialNowNs = 1_000_000_000L)

        assertEquals(RateControlAction.Hold, rc.onTick(3_999_999_999L))
        assertEquals(
            RateControlAction.Stop(StopReason.FEEDBACK_TIMEOUT),
            rc.onTick(4_000_000_000L)
        )
        // Remains stopped until reset.
        assertEquals(
            RateControlAction.Stop(StopReason.FEEDBACK_TIMEOUT),
            rc.onTick(4_500_000_000L)
        )

        rc.reset(initialBitrateBps = 4_000_000L, nowNs = 5_000_000_000L)
        assertEquals(RateControlAction.Hold, rc.onTick(5_500_000_000L))
    }

    @Test
    fun feedbackTimeoutRestsWhileTheCameraChangesMode() {
        val cfg = RateControlConfig(feedbackTimeoutNs = 3_000_000_000L)
        val rc = RtcRateControl(cfg, initialBitrateBps = 4_000_000L, initialNowNs = 0L)

        // `select` arrives: the PC sends no health until the phone answers `configured`.
        rc.reset(initialBitrateBps = 6_000_000L, nowNs = 1_000_000_000L)
        rc.pauseFeedbackTimeout()
        assertEquals(RateControlAction.Hold, rc.onTick(6_000_000_000L))

        // `configured` is sent: the clock starts there, not at the last health before the switch.
        rc.resumeFeedbackTimeout(nowNs = 7_000_000_000L)
        assertEquals(6_000_000L, rc.currentBitrateBps)
        assertEquals(RateControlAction.Hold, rc.onTick(9_999_999_999L))
        assertEquals(
            RateControlAction.Stop(StopReason.FEEDBACK_TIMEOUT),
            rc.onTick(10_000_000_000L)
        )
    }

    @Test
    fun aNewSessionDoesNotInheritAPausedFeedbackTimeout() {
        val cfg = RateControlConfig(feedbackTimeoutNs = 3_000_000_000L)
        val rc = RtcRateControl(cfg, initialBitrateBps = 4_000_000L, initialNowNs = 0L)
        rc.pauseFeedbackTimeout()
        rc.reset(initialBitrateBps = 4_000_000L, nowNs = 0L)
        assertEquals(
            RateControlAction.Stop(StopReason.FEEDBACK_TIMEOUT),
            rc.onTick(3_000_000_000L)
        )
    }

    @Test
    fun feedbackTimeoutStartsWithTheFirstFeedbackOfTheSession() {
        val rc = RtcRateControl(RateControlConfig(), initialBitrateBps = 4_000_000L, initialNowNs = 0L)
        rc.onFeedback(ReceiverFeedback(0L, 0uL, 0L, 0L, 60.0))
        rc.onSessionStarted(nowNs = 10_000_000_000L)

        // The media connection may take longer than the timeout, also when the mode changes meanwhile.
        assertEquals(RateControlAction.Hold, rc.onTick(20_000_000_000L))
        rc.reset(initialBitrateBps = 4_000_000L, nowNs = 20_000_000_000L)
        rc.pauseFeedbackTimeout()
        rc.resumeFeedbackTimeout(nowNs = 21_000_000_000L)
        assertEquals(RateControlAction.Hold, rc.onTick(30_000_000_000L))

        rc.onFeedback(ReceiverFeedback(30_000_000_000L, 0uL, 0L, 0L, 60.0))
        assertEquals(RateControlAction.Hold, rc.onTick(32_999_999_999L))
        assertEquals(RateControlAction.Stop(StopReason.FEEDBACK_TIMEOUT), rc.onTick(33_000_000_000L))
    }

    @Test
    fun silentPcIsNoticedWhileTheFeedbackTimeoutRests() {
        val rc = RtcRateControl(RateControlConfig(), initialBitrateBps = 4_000_000L, initialNowNs = 0L)
        rc.pauseFeedbackTimeout()
        rc.onReceived(1_000_000_000L)
        assertFalse(rc.isPeerSilent(8_999_999_999L))
        assertTrue(rc.isPeerSilent(9_000_000_000L))

        rc.onReceived(9_100_000_000L)
        assertFalse(rc.isPeerSilent(17_099_999_999L))
        assertTrue(rc.isPeerSilent(17_100_000_000L))
    }

    @Test
    fun aNewSessionDoesNotInheritTheSilenceOfTheLastOneAndWaitsLongerForTheFirstMessage() {
        val rc = RtcRateControl(RateControlConfig(), initialBitrateBps = 4_000_000L, initialNowNs = 0L)
        rc.onReceived(1_000_000_000L)
        rc.onSessionStarted(nowNs = 60_000_000_000L)
        assertFalse(rc.isPeerSilent(74_999_999_999L))
        assertTrue(rc.isPeerSilent(75_000_000_000L))

        rc.onReceived(70_000_000_000L)
        assertFalse(rc.isPeerSilent(77_999_999_999L))
        assertTrue(rc.isPeerSilent(78_000_000_000L))
    }

    @Test
    fun lostPacketCounterResetDoesNotUnderflowOrTriggerFalseLoss() {
        val cfg = RateControlConfig()
        val rc = RtcRateControl(cfg, initialBitrateBps = 4_000_000L, initialNowNs = 0L)
        rc.onFeedback(ReceiverFeedback(0L, 10uL, 1_000_000L, 2_000_000L, 60.0))
        assertEquals(
            RateControlAction.Hold,
            rc.onFeedback(ReceiverFeedback(1_000_000_000L, 0uL, 1_000_000L, 2_000_000L, 60.0))
        )
    }
}
