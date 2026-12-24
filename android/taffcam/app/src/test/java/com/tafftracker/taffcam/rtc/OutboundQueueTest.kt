package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

class OutboundQueueTest {

    private fun stop(reason: String) = RtcBody.Stop(reason)

    private fun OutboundQueue.drain(): List<RtcEnvelope> {
        close()
        return generateSequence { take() }.toList()
    }

    @Test
    fun sequenceNumbersLeaveInIncreasingOrderWithManySenders() {
        val senders = 8
        val perSender = 50_000 // long enough for the senders to overlap
        val queue = OutboundQueue("s", capacity = senders * perSender)
        val go = CountDownLatch(1)
        val threads = List(senders) {
            thread {
                go.await()
                repeat(perSender) { queue.offer(1uL, RtcBody.RequestIdr, droppable = false) }
            }
        }
        go.countDown()
        threads.forEach { it.join() }

        val seqs = queue.drain().map { it.seq }
        assertEquals(senders * perSender, seqs.size)
        val firstReordered = seqs.zipWithNext().indexOfFirst { (a, b) -> b <= a }
        assertEquals("position of the first reordered message", -1, firstReordered)
    }

    @Test
    fun fullQueueDropsTelemetryFirstAndNeverReorders() {
        val queue = OutboundQueue("s", capacity = 3)
        queue.offer(1uL, stop("a"), droppable = false)
        queue.offer(1uL, stop("telemetry 1"), droppable = true)
        queue.offer(1uL, stop("telemetry 2"), droppable = true)
        queue.offer(1uL, stop("telemetry 3"), droppable = true) // full: dropped
        queue.offer(1uL, stop("b"), droppable = false) // evicts telemetry 1
        queue.offer(1uL, stop("c"), droppable = false) // evicts telemetry 2
        queue.offer(1uL, stop("d"), droppable = false) // only control left: evicts the oldest

        val sent = queue.drain()
        assertEquals(listOf("b", "c", "d"), sent.map { (it.body as RtcBody.Stop).reason })
        assertTrue(sent.zipWithNext().all { (a, b) -> a.seq < b.seq })
    }

    @Test
    fun closeLetsTheWriterFinishAndRefusesLaterMessages() {
        val queue = OutboundQueue("s", capacity = 4)
        queue.offer(7uL, stop("bye"), droppable = false)
        queue.close()
        queue.offer(7uL, stop("too late"), droppable = false)

        assertEquals(RtcEnvelope("s", 7uL, 1uL, stop("bye")), queue.take())
        assertNull(queue.take())
    }

    @Test
    fun closeWakesAWaitingWriter() {
        val queue = OutboundQueue("s", capacity = 4)
        val got = AtomicReference<Any?>("nothing yet")
        val writer = thread { got.set(queue.take()) }
        while (writer.state != Thread.State.WAITING) Thread.sleep(1)
        queue.close()
        writer.join(2_000)
        assertFalse(writer.isAlive)
        assertNull(got.get())
    }

    @Test
    fun pongCarriesTheTimeItIsSentNotTheTimeItWasQueued() {
        val queue = OutboundQueue("s", capacity = 4)
        queue.offer(1uL, RtcBody.Pong(hostSendNs = 5L, phoneReceiveNs = 100L, phoneReplyNs = 100L), droppable = false)

        // 40 ns in the queue belong to the phone, not to the network.
        val sent = queue.take()!!.stampedAtSend(nowNs = 140L)
        assertEquals(RtcBody.Pong(hostSendNs = 5L, phoneReceiveNs = 100L, phoneReplyNs = 140L), sent.body)

        val other = RtcEnvelope("s", 1uL, 2uL, stop("x"))
        assertEquals(other, other.stampedAtSend(nowNs = 140L))
    }
}
