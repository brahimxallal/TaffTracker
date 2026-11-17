package com.tafftracker.taffcam

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class CameraLifecycleTest {
    @Test fun lateOpenedAndConfiguredResourcesAreClosedAfterStop() {
        val lifecycle = CameraLifecycle()
        val generation = lifecycle.start()!!
        var opened = 0
        var configured = 0
        var retired = 0
        lifecycle.stop {}
        assertFalse(lifecycle.runIfCurrent(generation, { retired++ }) { opened++ })
        assertFalse(lifecycle.runIfCurrent(generation, { retired++ }) { configured++ })
        assertEquals(0, opened)
        assertEquals(0, configured)
        assertEquals(2, retired)
    }

    @Test fun failureCleansUpAndRejectsLaterCallbacks() {
        val lifecycle = CameraLifecycle()
        val generation = lifecycle.start()!!
        var cleanups = 0
        assertTrue(lifecycle.fail(generation) { cleanups++ })
        assertFalse(lifecycle.isCurrent(generation))
        assertFalse(lifecycle.runIfCurrent(generation) { fail("callback after failure") })
        assertEquals(1, cleanups)
        lifecycle.stop { cleanups++ } // cleanup remains available after an error
        assertEquals(2, cleanups)
    }

    @Test fun restartRejectsOldCallbacksAndOldFailuresWithoutStoppingNewRun() {
        val lifecycle = CameraLifecycle()
        val previous = lifecycle.start()!!
        val current = lifecycle.restart()!!
        var closedOldSession = false
        assertFalse(lifecycle.runIfCurrent(previous, { closedOldSession = true }) {
            fail("old session installed in the restarted camera")
        })
        assertTrue(closedOldSession)
        assertFalse(lifecycle.fail(previous) { fail("old error cleaned up new run") })
        assertTrue(lifecycle.runIfCurrent(current) {})
    }

    @Test fun stopSerializesWithResourceInstallationThenRetiresLateSession() {
        val lifecycle = CameraLifecycle()
        val generation = lifecycle.start()!!
        val installing = CountDownLatch(1)
        val release = CountDownLatch(1)
        val stopping = CountDownLatch(1)
        val cleaned = CountDownLatch(1)
        val callback = Thread {
            lifecycle.runIfCurrent(generation) {
                installing.countDown()
                assertTrue(release.await(2, TimeUnit.SECONDS))
            }
        }
        callback.start()
        assertTrue(installing.await(2, TimeUnit.SECONDS))
        val stop = Thread {
            stopping.countDown()
            lifecycle.stop { cleaned.countDown() }
        }
        stop.start()
        try {
            assertTrue(stopping.await(2, TimeUnit.SECONDS))
            assertFalse(cleaned.await(50, TimeUnit.MILLISECONDS))
        } finally {
            release.countDown()
            callback.join(1000)
            stop.join(1000)
        }
        assertEquals(0L, cleaned.count)
        var closed = false
        assertFalse(lifecycle.runIfCurrent(generation, { closed = true }) {
            fail("late configured session installed after stop")
        })
        assertTrue(closed)
    }
}
