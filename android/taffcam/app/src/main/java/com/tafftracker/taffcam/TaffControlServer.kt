package com.tafftracker.taffcam

import org.json.JSONObject
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.InetSocketAddress
import java.net.Socket
import java.util.concurrent.atomic.AtomicBoolean

class TaffControlServer(
    private val host: String,
    private val port: Int,
    private val handler: (JSONObject) -> JSONObject,
    private val status: (String) -> Unit
) {
    private class Run {
        val active = AtomicBoolean(true)
        var socket: Socket? = null
        var worker: Thread? = null
    }
    private var run: Run? = null

    @Synchronized
    fun start() {
        if (run?.active?.get() == true) return
        val current = Run()
        run = current
        current.worker = Thread({ runClient(current) }, "TaffCamControl").apply { start() }
    }

    @Synchronized
    fun stop() {
        val current = run ?: return
        current.active.set(false)
        try {
            current.socket?.close()
        } catch (_: Exception) {
        }
        current.socket = null
        current.worker?.interrupt()
        run = null
    }

    private fun runClient(current: Run) {
        while (current.active.get()) {
            try {
                Socket().use { socket ->
                    synchronized(this) {
                        if (!current.active.get()) return
                        current.socket = socket
                    }
                    socket.tcpNoDelay = true
                    socket.soTimeout = READ_TIMEOUT_MS
                    socket.connect(InetSocketAddress(host, port), CONNECT_TIMEOUT_MS)
                    if (!current.active.get()) return
                    status("Control connected to $host:$port.")
                    BufferedReader(InputStreamReader(socket.getInputStream(), Charsets.UTF_8)).use { reader ->
                        BufferedWriter(OutputStreamWriter(socket.getOutputStream(), Charsets.UTF_8)).use { writer ->
                            while (current.active.get() && socket.isConnected) {
                                val line = readBoundedLine(reader, current) ?: break
                                if (!current.active.get()) return
                                val response = handleLine(line)
                                if (!current.active.get()) return
                                writer.write(response.toString())
                                writer.write("\n")
                                writer.flush()
                            }
                        }
                    }
                }
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                return
            } catch (ex: Exception) {
                if (current.active.get()) {
                    status("Control waiting for $host:$port (${ex.message}).")
                    try {
                        Thread.sleep(RETRY_SLEEP_MS)
                    } catch (_: InterruptedException) {
                        Thread.currentThread().interrupt()
                        return
                    }
                }
            } finally {
                synchronized(this) { current.socket = null }
            }
        }
    }

    private fun readBoundedLine(reader: BufferedReader, current: Run): String? {
        val builder = StringBuilder()
        while (current.active.get()) {
            val value = reader.read()
            if (value == -1) {
                // Commands are NDJSON: a disconnected peer cannot finish a command.
                return null
            }
            if (value == '\n'.code) {
                return builder.toString().trimEnd('\r')
            }
            if (builder.length >= MAX_COMMAND_CHARS) {
                throw IllegalArgumentException("control command exceeds $MAX_COMMAND_CHARS chars")
            }
            builder.append(value.toChar())
        }
        return null
    }

    private fun handleLine(line: String): JSONObject {
        return try {
            val request = JSONObject(line)
            handler(request)
        } catch (ex: Exception) {
            JSONObject().put("ok", false).put("error", ex.message ?: "invalid command")
        }
    }

    private companion object {
        const val CONNECT_TIMEOUT_MS = 500
        const val READ_TIMEOUT_MS = 10000
        const val MAX_COMMAND_CHARS = 8192
        const val RETRY_SLEEP_MS = 500L
    }
}
