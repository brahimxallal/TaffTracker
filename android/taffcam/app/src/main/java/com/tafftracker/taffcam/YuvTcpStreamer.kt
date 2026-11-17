package com.tafftracker.taffcam

import java.io.BufferedOutputStream
import java.net.InetSocketAddress
import java.net.Socket
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

data class YuvFramePacket(
    val sequence: Long,
    val timestampNs: Long,
    val width: Int,
    val height: Int,
    val exposureNs: Long,
    val iso: Int,
    val focusDiopters: Float,
    val payload: ByteArray
)

class YuvTcpStreamer(
    private val host: String,
    private val port: Int,
    private val socketFactory: () -> Socket = ::Socket,
    private val status: (String) -> Unit
) {
    @Volatile private var running = AtomicBoolean(false)
    private var activeSocket: Socket? = null
    private val latest = AtomicReference<YuvFramePacket?>(null)
    private var worker: Thread? = null

    @Synchronized
    fun start() {
        if (running.get()) return
        val active = AtomicBoolean(true)
        running = active
        worker = Thread({ runLoop(active) }, "TaffCamYuvTcp").apply { start() }
    }

    @Synchronized
    fun stop() {
        running.set(false)
        try {
            activeSocket?.close()
        } catch (_: Exception) {
        }
        activeSocket = null
        latest.set(null)
        worker?.interrupt()
        worker = null
    }

    fun offer(packet: YuvFramePacket) {
        PacketCodec.validate(packet)
        latest.set(packet)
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
                    status("YUV stream connected to $host:$port.")
                    BufferedOutputStream(socket.getOutputStream(), 1 shl 20).use { out ->
                        while (active.get() && socket.isConnected) {
                            val packet = latest.getAndSet(null)
                            if (packet == null) {
                                Thread.sleep(IDLE_SLEEP_MS)
                                continue
                            }
                            out.write(PacketCodec.yuvHeader(packet))
                            out.write(packet.payload)
                            out.flush()
                        }
                    }
                }
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                return
            } catch (ex: Exception) {
                if (active.get()) {
                    status("YUV stream waiting for $host:$port (${ex.message}).")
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
        const val CONNECT_TIMEOUT_MS = 500
        const val IDLE_SLEEP_MS = 2L
        const val RETRY_SLEEP_MS = 500L
    }
}
