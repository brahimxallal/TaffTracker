package com.tafftracker.taffcam

import org.junit.Assert.*
import org.junit.Test
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketAddress
import java.net.SocketException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class StreamerLifecycleTest {
    private class ConnectingSocket : Socket() {
        val connecting = CountDownLatch(1)
        val closed = CountDownLatch(1)
        lateinit var worker: Thread

        override fun connect(endpoint: SocketAddress?, timeout: Int) {
            worker = Thread.currentThread()
            connecting.countDown()
            closed.await(3, TimeUnit.SECONDS)
            throw SocketException("cancelled fake connect")
        }

        override fun close() {
            super.close()
            closed.countDown()
        }
    }

    private fun verifyStopDuringConnect(create: (() -> Socket) -> Pair<() -> Unit, () -> Unit>) {
        val first = ConnectingSocket()
        val second = ConnectingSocket()
        val sockets = java.util.concurrent.LinkedBlockingQueue(listOf(first, second))
        val (start, stop) = create { sockets.remove() }
        try {
            start()
            assertTrue(first.connecting.await(2, TimeUnit.SECONDS))
            stop()
            assertTrue("stop must close a connecting socket", first.closed.await(100, TimeUnit.MILLISECONDS))
            // Immediate restart must not reactivate the previous worker's cancellation token.
            start()
            assertTrue(second.connecting.await(2, TimeUnit.SECONDS))
            first.worker.join(1000)
            assertFalse(first.worker.isAlive)
            stop()
            assertTrue(second.closed.await(100, TimeUnit.MILLISECONDS))
            second.worker.join(1000)
            assertFalse(second.worker.isAlive)
        } finally {
            stop()
        }
    }

    @Test fun yuvStopDuringConnectAndImmediateRestart() = verifyStopDuringConnect { factory ->
        val streamer = YuvTcpStreamer("127.0.0.1", 1, factory) {}
        Pair({ streamer.start() }, { streamer.stop() })
    }

    @Test fun encodedStopDuringConnectAndImmediateRestart() = verifyStopDuringConnect { factory ->
        val streamer = EncodedTcpStreamer("127.0.0.1", 1, factory) {}
        Pair({ streamer.start() }, { streamer.stop() })
    }

    @Test fun imuStopDuringConnectAndImmediateRestart() = verifyStopDuringConnect { factory ->
        val streamer = SensorTcpStreamer("127.0.0.1", 1, factory) {}
        Pair({ streamer.start() }, { streamer.stop() })
    }

    @Test fun yuvStopClosesBlockedWriter() {
        ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { server ->
            val worker = AtomicReference<Thread>()
            val connected = CountDownLatch(1)
            val streamer = YuvTcpStreamer("127.0.0.1", server.localPort) {
                if (it.startsWith("YUV stream connected")) {
                    worker.set(Thread.currentThread())
                    connected.countDown()
                }
            }
            streamer.start()
            server.accept().use { peer ->
                try {
                    assertTrue(connected.await(2, TimeUnit.SECONDS))
                    streamer.offer(YuvFramePacket(1, 1000, 4096, 2048, 0, 0, 0f,
                        ByteArray(4096 * 2048 * 3 / 2)))
                    // Reading the header ensures the worker has entered its socket write.
                    assertEquals('T'.code, peer.getInputStream().read())
                    streamer.stop()
                    worker.get().join(1000)
                    assertFalse("stop must close the socket even while write blocks", worker.get().isAlive)
                } finally {
                    streamer.stop()
                }
            }
        }
    }

    @Test fun encodedStopClosesBlockedWriter() {
        ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { server ->
            val worker = AtomicReference<Thread>()
            val connected = CountDownLatch(1)
            val streamer = EncodedTcpStreamer("127.0.0.1", server.localPort) {
                if (it.startsWith("MPEG stream connected")) {
                    worker.set(Thread.currentThread())
                    connected.countDown()
                }
            }
            streamer.start()
            server.accept().use { peer ->
                try {
                    assertTrue(connected.await(2, TimeUnit.SECONDS))
                    streamer.offer(EncodedFramePacket(1, 1000, 640, 480, 2, 1, 0, 0, 0f,
                        ByteArray(12 * 1024 * 1024)))
                    assertTrue(peer.getInputStream().read() >= 0)
                    streamer.stop()
                    worker.get().join(1000)
                    assertFalse("stop must close the socket even while write blocks", worker.get().isAlive)
                } finally {
                    streamer.stop()
                }
            }
        }
    }
}
