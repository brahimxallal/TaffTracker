package com.tafftracker.taffcam

import org.junit.Assert.*
import org.junit.Test

class PendingCommandTest {
    @Test fun stopInvalidatesAlreadyDequeuedDelayedStart() {
        val commands = PendingCommand()
        var starts = 0
        val postedStart = commands.schedule { starts++ }
        commands.cancel()
        postedStart.run() // Handler removal may be too late if already dequeued.
        assertEquals(0, starts)
    }

    @Test fun newerStopSupersedesOldStartAndEachCommandRunsOnce() {
        val commands = PendingCommand()
        val emitted = mutableListOf<String>()
        val start = commands.schedule { emitted.add("start") }
        val stop = commands.schedule { emitted.add("stop") }
        start.run()
        stop.run()
        stop.run()
        assertEquals(listOf("stop"), emitted)
    }
}
