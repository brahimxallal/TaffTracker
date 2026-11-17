package com.tafftracker.taffcam

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.net.InetAddress
import java.net.ServerSocket
import java.net.SocketTimeoutException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class ControlProtocolTest {
    @Test fun immediateRestartCannotReactivateOldControlHandler() {
        ServerSocket(0, 4, InetAddress.getLoopbackAddress()).use { server ->
            server.soTimeout = 2000
            val entered = CountDownLatch(1)
            val release = CountDownLatch(1)
            val oldFinished = CountDownLatch(1)
            val client = TaffControlServer("127.0.0.1", server.localPort, {
                entered.countDown()
                while (release.count > 0) {
                    try { release.await() } catch (_: InterruptedException) { }
                }
                oldFinished.countDown()
                JSONObject().put("ok", true)
            }, {})
            client.start()
            try {
                server.accept().use { oldPeer ->
                    oldPeer.getOutputStream().write("{\"cmd\":\"blocked\"}\n".toByteArray())
                    assertTrue(entered.await(2, TimeUnit.SECONDS))
                    client.stop()
                    client.start()
                    server.accept().use { newPeer ->
                        release.countDown()
                        assertTrue(oldFinished.await(2, TimeUnit.SECONDS))
                        // The stopped handler must not reconnect as a second worker.
                        server.soTimeout = 1000
                        assertThrows(SocketTimeoutException::class.java) { server.accept().close() }
                        client.stop()
                        newPeer.soTimeout = 1000
                        assertEquals(-1, newPeer.getInputStream().read())
                    }
                }
            } finally {
                release.countDown()
                client.stop()
            }
        }
    }

    @Test fun unterminatedCommandIsNotExecutedOnEof() {
        ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { server ->
            server.soTimeout = 3000
            val calls = AtomicInteger()
            val client = TaffControlServer("127.0.0.1", server.localPort,
                { calls.incrementAndGet(); JSONObject().put("ok", true) }, {})
            client.start()
            try {
                server.accept().use { peer ->
                    peer.soTimeout = 2000
                    peer.getOutputStream().write("{\"cmd\":\"stop\"}".toByteArray())
                    peer.shutdownOutput()
                    assertEquals("EOF cannot turn a partial NDJSON line into a command", -1,
                        peer.getInputStream().read())
                    assertEquals(0, calls.get())
                }
            } finally {
                client.stop()
            }
        }
    }

    @Test fun partialLineWaitsForNewlineAndMalformedJsonDoesNotReachHandler() {
        ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { server ->
            server.soTimeout = 3000
            val calls = AtomicInteger()
            val client = TaffControlServer("127.0.0.1", server.localPort,
                { calls.incrementAndGet(); JSONObject().put("ok", true) }, {})
            client.start()
            try {
                server.accept().use { peer ->
                    peer.soTimeout = 100
                    peer.getOutputStream().write("{\"cmd\":\"stop\"}".toByteArray())
                    assertThrows(SocketTimeoutException::class.java) { peer.getInputStream().read() }
                    assertEquals(0, calls.get())
                    peer.getOutputStream().write("\ninvalid-json\n".toByteArray())
                    peer.soTimeout = 2000
                    val reader = peer.getInputStream().bufferedReader()
                    assertTrue(JSONObject(reader.readLine()).getBoolean("ok"))
                    assertFalse(JSONObject(reader.readLine()).getBoolean("ok"))
                    assertEquals(1, calls.get())
                }
                // EOF closes the old peer and the same worker reconnects without a device.
                server.accept().use { peer ->
                    peer.soTimeout = 2000
                    peer.getOutputStream().write(("x".repeat(8193) + "\n").toByteArray())
                    assertEquals(-1, peer.getInputStream().read())
                    assertEquals(1, calls.get())
                }
            } finally {
                client.stop()
            }
        }
    }
}
