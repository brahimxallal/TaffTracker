package com.tafftracker.taffcam

import java.io.BufferedOutputStream
import java.net.InetSocketAddress
import java.net.Socket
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
    private val socketFactory: () -> Socket = ::Socket,
    private val status: (String) -> Unit
) {
    @Volatile private var running = AtomicBoolean(false)
    private var activeSocket: Socket? = null
    private val queue = ArrayBlockingQueue<ImuSensorPacket>(MAX_QUEUE_PACKETS)
    private var worker: Thread? = null

    @Synchronized
    fun start() {
        if (running.get()) return
        val active = AtomicBoolean(true)
        running = active
        worker = Thread({ runLoop(active) }, "TaffCamSensorTcp").apply { start() }
    }

    @Synchronized
    fun stop() {
        running.set(false)
        try {
            activeSocket?.close()
        } catch (_: Exception) {
        }
        activeSocket = null
        queue.clear()
        worker?.interrupt()
        worker = null
    }

    fun offer(packet: ImuSensorPacket) {
        PacketCodec.validate(packet)
        if (queue.offer(packet)) return
        queue.poll()
        queue.offer(packet)
    }

    private fun runLoop(active: AtomicBoolean) {
        while (active.get()) {
            try {
                socketFactory().use { socket ->
                    synchronized(this) {
                        if (!active.get()) return
                        activeSocket = socket
                    }
                    socket.tcpNoDelay = true
                    socket.connect(InetSocketAddress(host, port), CONNECT_TIMEOUT_MS)
                    status("Sensor stream connected to $host:$port.")
                    BufferedOutputStream(socket.getOutputStream(), 64 * 1024).use { out ->
                        while (active.get() && socket.isConnected) {
                            val packet = queue.poll(IDLE_POLL_MS, TimeUnit.MILLISECONDS) ?: continue
                            out.write(PacketCodec.imuPacket(packet))
                            out.flush()
                        }
                    }
                }
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                return
            } catch (ex: Exception) {
                if (active.get()) {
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

    private companion object {
        const val MAX_QUEUE_PACKETS = 512
        const val CONNECT_TIMEOUT_MS = 500
        const val IDLE_POLL_MS = 20L
        const val RETRY_SLEEP_MS = 500L
    }
}
