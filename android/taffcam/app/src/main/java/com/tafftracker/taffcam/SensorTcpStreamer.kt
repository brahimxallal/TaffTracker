package com.tafftracker.taffcam

import java.io.BufferedOutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

data class ImuSensorPacket(
    val sequence: Long,
    val timestampNs: Long,
    val sensorType: Int,
    val accuracy: Int,
    val values: FloatArray,
    val valuesCount: Int,
    val flags: Int = 0
)

class SensorTcpStreamer(
    private val host: String,
    private val port: Int,
    private val status: (String) -> Unit
) {
    private val running = AtomicBoolean(false)
    private val queue = ArrayBlockingQueue<ImuSensorPacket>(MAX_QUEUE_PACKETS)
    private var worker: Thread? = null

    fun start() {
        if (running.getAndSet(true)) return
        worker = Thread(::runLoop, "TaffCamSensorTcp").apply { start() }
    }

    fun stop() {
        running.set(false)
        queue.clear()
        worker?.interrupt()
        worker = null
    }

    fun offer(packet: ImuSensorPacket) {
        if (queue.offer(packet)) return
        queue.poll()
        queue.offer(packet)
    }

    private fun runLoop() {
        while (running.get()) {
            try {
                Socket().use { socket ->
                    socket.tcpNoDelay = true
                    socket.connect(InetSocketAddress(host, port), CONNECT_TIMEOUT_MS)
                    status("Sensor stream connected to $host:$port.")
                    BufferedOutputStream(socket.getOutputStream(), 64 * 1024).use { out ->
                        while (running.get() && socket.isConnected) {
                            val packet = queue.poll(IDLE_POLL_MS, TimeUnit.MILLISECONDS) ?: continue
                            out.write(packet.header())
                            out.flush()
                        }
                    }
                }
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                return
            } catch (ex: Exception) {
                if (running.get()) {
                    status("Sensor stream waiting for $host:$port (${ex.message}).")
                    try {
                        Thread.sleep(RETRY_SLEEP_MS)
                    } catch (_: InterruptedException) {
                        Thread.currentThread().interrupt()
                        return
                    }
                }
            }
        }
    }

    private fun ImuSensorPacket.header(): ByteArray {
        val v0 = values.getOrNull(0) ?: 0f
        val v1 = values.getOrNull(1) ?: 0f
        val v2 = values.getOrNull(2) ?: 0f
        val v3 = values.getOrNull(3) ?: 0f
        val v4 = values.getOrNull(4) ?: 0f
        val v5 = values.getOrNull(5) ?: 0f
        val v6 = values.getOrNull(6) ?: 0f
        val v7 = values.getOrNull(7) ?: 0f
        val v8 = values.getOrNull(8) ?: 0f
        val v9 = values.getOrNull(9) ?: 0f
        val v10 = values.getOrNull(10) ?: 0f
        val v11 = values.getOrNull(11) ?: 0f
        val v12 = values.getOrNull(12) ?: 0f
        val v13 = values.getOrNull(13) ?: 0f
        val v14 = values.getOrNull(14) ?: 0f
        val v15 = values.getOrNull(15) ?: 0f
        return ByteBuffer.allocate(HEADER_SIZE)
            .order(ByteOrder.LITTLE_ENDIAN)
            .put(MAGIC)
            .putShort(VERSION.toShort())
            .putShort(HEADER_SIZE.toShort())
            .putLong(sequence)
            .putLong(timestampNs)
            .putShort(sensorType.toShort())
            .putShort(accuracy.toShort())
            .putShort(valuesCount.coerceIn(1, MAX_VALUES).toShort())
            .putShort(flags.toShort())
            .putFloat(v0)
            .putFloat(v1)
            .putFloat(v2)
            .putFloat(v3)
            .putFloat(v4)
            .putFloat(v5)
            .putFloat(v6)
            .putFloat(v7)
            .putFloat(v8)
            .putFloat(v9)
            .putFloat(v10)
            .putFloat(v11)
            .putFloat(v12)
            .putFloat(v13)
            .putFloat(v14)
            .putFloat(v15)
            .array()
    }

    private companion object {
        val MAGIC: ByteArray = "TAFFIMU1".toByteArray(Charsets.US_ASCII)
        const val VERSION = 1
        const val MAX_VALUES = 16
        const val HEADER_SIZE = 100
        const val MAX_QUEUE_PACKETS = 512
        const val CONNECT_TIMEOUT_MS = 500
        const val IDLE_POLL_MS = 20L
        const val RETRY_SLEEP_MS = 500L
    }
}
