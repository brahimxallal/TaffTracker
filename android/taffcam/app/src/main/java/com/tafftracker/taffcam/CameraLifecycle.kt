package com.tafftracker.taffcam

/** Serializes resource adoption against stop/restart and retires late callbacks. */
class CameraLifecycle {
    private var generation = 0L
    private var active = false

    @Synchronized fun start(): Long? {
        if (active) return null
        active = true
        return ++generation
    }

    @Synchronized fun restart(): Long? = if (active) ++generation else null

    @Synchronized fun current(): Long? = if (active) generation else null

    @Synchronized fun isCurrent(run: Long): Boolean = active && generation == run

    @Synchronized fun runIfCurrent(
        run: Long,
        onStale: () -> Unit = {},
        action: () -> Unit
    ): Boolean {
        if (!isCurrent(run)) {
            onStale()
            return false
        }
        action()
        return true
    }

    @Synchronized fun stop(cleanup: () -> Unit) {
        active = false
        generation++
        cleanup() // Also clean partial allocations after a failure or repeated stop.
    }

    @Synchronized fun fail(run: Long, cleanup: () -> Unit): Boolean {
        if (!isCurrent(run)) return false
        stop(cleanup)
        return true
    }
}
