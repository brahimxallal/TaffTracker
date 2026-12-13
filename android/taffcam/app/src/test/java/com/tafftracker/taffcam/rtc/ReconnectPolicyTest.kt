package com.tafftracker.taffcam.rtc

import com.tafftracker.taffcam.rtc.ReconnectDecision.Finish
import com.tafftracker.taffcam.rtc.ReconnectDecision.GiveUp
import com.tafftracker.taffcam.rtc.ReconnectDecision.RetryAfter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ReconnectPolicyTest {
    private var nowMs = 1_000_000L

    private fun policy(paired: Boolean = true) = ReconnectPolicy(paired) { nowMs * 1_000_000L }

    private fun ReconnectPolicy.streamFor(ms: Long, end: SessionEnd = SessionEnd.PC_LOST): ReconnectDecision {
        onStreaming()
        nowMs += ms
        return onSessionEnded(end)
    }

    @Test
    fun onlyALostPcOrLocalMediaIsRetried() {
        val retried = SessionEnd.entries.filter { policy().onSessionEnded(it) is RetryAfter }
        assertEquals(
            listOf(
                SessionEnd.PC_LOST,
                SessionEnd.FEEDBACK_TIMEOUT,
                SessionEnd.CAMERA_LOST,
                SessionEnd.LOCAL_FAILURE
            ),
            retried
        )
        for (end in listOf(
            SessionEnd.STOPPED,
            SessionEnd.PC_STOPPED,
            SessionEnd.PAIRING_REFUSED,
            SessionEnd.PIN_MISMATCH
        )) {
            assertEquals("$end", Finish, policy().streamFor(60_000L, end))
        }
    }

    @Test
    fun delayDoublesFromHalfASecondUpToEightSeconds() {
        val policy = policy()
        val delays = List(7) { (policy.onSessionEnded(SessionEnd.PC_LOST) as RetryAfter).delayMs }
        assertEquals(listOf(500L, 1_000L, 2_000L, 4_000L, 8_000L, 8_000L, 8_000L), delays)
    }

    @Test
    fun delayStartsOverOnlyAfterTenSecondsOfStreaming() {
        val policy = policy()
        assertEquals(RetryAfter(500L), policy.onSessionEnded(SessionEnd.PC_LOST))
        assertEquals(RetryAfter(1_000L), policy.streamFor(9_999L))
        assertEquals(RetryAfter(2_000L), policy.onSessionEnded(SessionEnd.PC_LOST))
        assertEquals(RetryAfter(500L), policy.streamFor(10_000L, SessionEnd.CAMERA_LOST))
        // The streaming time of the last session does not count for the next one.
        assertEquals(RetryAfter(1_000L), policy.onSessionEnded(SessionEnd.PC_LOST))
    }

    @Test
    fun aSecondModeInTheSameSessionKeepsTheStreamingTime() {
        val policy = policy()
        policy.onSessionEnded(SessionEnd.PC_LOST)
        policy.onStreaming()
        nowMs += 6_000L
        assertEquals(RetryAfter(500L), policy.streamFor(6_000L))
    }

    @Test
    fun givesUpAfterTenMinutesWithoutAGoodSession() {
        val policy = policy()
        val startMs = nowMs
        while (true) {
            val next = policy.onSessionEnded(SessionEnd.PC_LOST)
            if (next !is RetryAfter) {
                assertEquals(GiveUp, next)
                break
            }
            nowMs += next.delayMs + 5_000L // the attempt itself times out
            assertTrue("still trying after ${nowMs - startMs} ms", nowMs - startMs < 11 * 60_000L)
        }
        assertTrue(nowMs - startMs >= 10 * 60_000L)
    }

    @Test
    fun aGoodSessionRestartsTheTenMinutes() {
        val policy = policy()
        nowMs += 9 * 60_000L
        assertEquals(RetryAfter(500L), policy.onSessionEnded(SessionEnd.PC_LOST))
        // Losing a stream that ran for an hour must not count as an hour of failure.
        assertEquals(RetryAfter(500L), policy.streamFor(60 * 60_000L))
        nowMs += 9 * 60_000L
        assertEquals(RetryAfter(1_000L), policy.onSessionEnded(SessionEnd.PC_LOST))
        nowMs += 60_000L
        assertEquals(GiveUp, policy.onSessionEnded(SessionEnd.PC_LOST))
    }

    @Test
    fun qrInvitationIsNeverRepeatedBeforeItWasAccepted() {
        val policy = policy(paired = false)
        assertFalse(policy.paired)
        assertEquals(Finish, policy.onSessionEnded(SessionEnd.PC_LOST))
    }

    @Test
    fun acceptedQrPairingIsRetriedLikeAStoredOne() {
        val policy = policy(paired = false)
        policy.onPaired()
        assertTrue(policy.paired)
        assertEquals(RetryAfter(500L), policy.onSessionEnded(SessionEnd.PC_LOST))
    }
}
