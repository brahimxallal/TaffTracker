package com.tafftracker.taffcam

import org.junit.Assert.*
import org.junit.Test
import java.io.DataInputStream
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.util.Properties

class PacketCodecTest {
    private val vectors = Properties().apply {
        val path = System.getProperty("taffcam.vectors")
        (if (path != null) File(path) else File("../test-vectors.properties"))
            .inputStream().use { load(it) }
    }

    private fun expected(name: String): ByteArray = vectors.getProperty(name)
        .chunked(2).map { it.toInt(16).toByte() }.toByteArray()

    private fun verifyWire(name: String, start: (Int) -> (() -> Unit)) {
        ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { server ->
            server.soTimeout = 3000
            val stop = start(server.localPort)
            try {
                server.accept().use { peer ->
                    peer.soTimeout = 3000
                    val received = ByteArray(expected(name).size)
                    DataInputStream(peer.getInputStream()).readFully(received)
                    assertArrayEquals(expected(name), received)
                }
            } finally {
                stop()
            }
        }
    }

    @Test fun yuvMatchesPythonVectorAndKeepsLatestFrame() = verifyWire("yuv") { port ->
        val streamer = YuvTcpStreamer("127.0.0.1", port) {}
        repeat(100) {
            streamer.offer(YuvFramePacket(it.toLong(), 1, 2, 2, 0, 0, 0f, ByteArray(6)))
        }
        streamer.offer(YuvFramePacket(0x0102030405060708L, 1234567890123, 2, 2,
            8000000, 100, 1.25f, byteArrayOf(0x10, 0x20, 0x30, 0x40, 0x80.toByte(), 0x80.toByte())))
        streamer.start()
        ({ streamer.stop() })
    }

    @Test fun encodedMatchesPythonVector() = verifyWire("encoded") { port ->
        val streamer = EncodedTcpStreamer("127.0.0.1", port) {}
        repeat(100) {
            streamer.offer(EncodedFramePacket(it.toLong(), 1, 2, 2, 2, 1, 0, 0, 0f, byteArrayOf(1)))
        }
        streamer.offer(EncodedFramePacket(0x0102030405060708L, 1234567890123, 2, 2,
            2, 1, 8000000, 100, 1.25f, byteArrayOf(0, 0, 0, 1, 0x65)))
        streamer.start()
        ({ streamer.stop() })
    }

    @Test fun imuMatchesPythonVectorIncludingSignedAccuracy() = verifyWire("imu") { port ->
        val streamer = SensorTcpStreamer("127.0.0.1", port) {}
        streamer.offer(ImuSensorPacket(42, 1234567890123, 4, -1, floatArrayOf(1.25f, -2.5f, 3.75f), 3))
        streamer.start()
        ({ streamer.stop() })
    }

    @Test fun invalidYuvDimensionsAndPayloadAreRejectedAtOffer() {
        val streamer = YuvTcpStreamer("127.0.0.1", 1) {}
        for (packet in listOf(
            YuvFramePacket(1, 1, 0, 2, 0, 0, 0f, ByteArray(0)),
            YuvFramePacket(1, 1, 3, 2, 0, 0, 0f, ByteArray(9)),
            YuvFramePacket(1, 1, 2, 2, 0, 0, 0f, ByteArray(5)),
            YuvFramePacket(1, -1, 2, 2, 0, 0, 0f, ByteArray(6))
        )) {
            assertThrows(IllegalArgumentException::class.java) { streamer.offer(packet) }
        }
    }

    @Test fun encodedPayloadBoundAndCodecAreValidated() {
        val streamer = EncodedTcpStreamer("127.0.0.1", 1) {}
        for (packet in listOf(
            EncodedFramePacket(1, 1, 2, 2, 99, 0, 0, 0, 0f, byteArrayOf(1)),
            EncodedFramePacket(1, 1, 2, 2, 2, 0, 0, 0, 0f, ByteArray(16 * 1024 * 1024 + 1))
        )) {
            assertThrows(IllegalArgumentException::class.java) { streamer.offer(packet) }
        }
    }

    @Test fun malformedImuTimestampAndValuesAreRejected() {
        val streamer = SensorTcpStreamer("127.0.0.1", 1) {}
        for (packet in listOf(
            ImuSensorPacket(1, -1, 4, 0, floatArrayOf(1f), 1),
            ImuSensorPacket(1, 1, 4, 0, floatArrayOf(Float.NaN), 1),
            ImuSensorPacket(1, 1, 4, 0, floatArrayOf(1f), 2),
            ImuSensorPacket(1, 1, 4, 0, floatArrayOf(), 0)
        )) {
            assertThrows(IllegalArgumentException::class.java) { streamer.offer(packet) }
        }
    }

    @Test fun imuQueueDropsOldestSamplesWhenConsumerIsLate() {
        ServerSocket(0, 1, InetAddress.getLoopbackAddress()).use { server ->
            server.soTimeout = 3000
            val streamer = SensorTcpStreamer("127.0.0.1", server.localPort) {}
            repeat(600) {
                streamer.offer(ImuSensorPacket(it.toLong(), it.toLong(), 4, 0, floatArrayOf(1f), 1))
            }
            streamer.start()
            try {
                server.accept().use { peer ->
                    peer.soTimeout = 3000
                    val received = ByteArray(100)
                    DataInputStream(peer.getInputStream()).readFully(received)
                    val sequence = java.nio.ByteBuffer.wrap(received)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN).getLong(12)
                    assertEquals(88L, sequence) // newest 512 of 600 samples
                }
            } finally {
                streamer.stop()
            }
        }
    }
}
