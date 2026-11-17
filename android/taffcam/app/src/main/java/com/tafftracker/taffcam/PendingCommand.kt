package com.tafftracker.taffcam

/** Invalidates delayed work even when a Handler has already dequeued it. */
class PendingCommand {
    private var generation = 0L

    @Synchronized fun cancel() { generation++ }

    @Synchronized fun schedule(action: () -> Unit): Runnable {
        val scheduled = ++generation
        return Runnable {
            synchronized(this) {
                if (scheduled == generation) {
                    generation++ // Commands are consumed once.
                    action()
                }
            }
        }
    }
}
