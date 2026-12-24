package com.tafftracker.taffcam.rtc

/**
 * Bounded signalling queue of one session, filled by several threads and drained by one writer.
 *
 * The sequence number is assigned under the queue lock, so queue order is sequence order: the PC
 * ends the session on a number that does not increase. Gaps are fine.
 */
class OutboundQueue(private val session: String, private val capacity: Int) {
    private class Entry(val envelope: RtcEnvelope, val droppable: Boolean)

    private val lock = Object()
    private val entries = ArrayDeque<Entry>(capacity)
    private var lastSeq = 0uL
    private var closed = false

    fun offer(generation: ULong, body: RtcBody, droppable: Boolean) {
        synchronized(lock) {
            if (closed) return
            if (entries.size >= capacity) {
                if (droppable) return
                // Evict oldest droppable telemetry item before dropping control traffic.
                val evict = entries.indexOfFirst { it.droppable }
                entries.removeAt(if (evict >= 0) evict else 0)
            }
            lastSeq++
            entries.addLast(Entry(RtcEnvelope(session, generation, lastSeq, body), droppable))
            lock.notifyAll()
        }
    }

    /** Waits for the next message. Null once the queue is closed and everything in it was taken. */
    fun take(): RtcEnvelope? = synchronized(lock) {
        while (entries.isEmpty() && !closed) lock.wait()
        entries.removeFirstOrNull()?.envelope
    }

    fun close() {
        synchronized(lock) {
            closed = true
            lock.notifyAll()
        }
    }
}

/** A `pong` carries the time it is sent: any wait in the queue would look like network time to the PC. */
fun RtcEnvelope.stampedAtSend(nowNs: Long): RtcEnvelope {
    val pong = body as? RtcBody.Pong ?: return this
    return copy(body = pong.copy(phoneReplyNs = nowNs))
}
