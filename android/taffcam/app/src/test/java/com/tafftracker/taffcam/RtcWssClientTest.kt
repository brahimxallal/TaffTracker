package com.tafftracker.taffcam

import com.tafftracker.taffcam.rtc.CertificatePin
import org.junit.AfterClass
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Test
import java.io.File
import java.io.IOException
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.file.Files
import java.security.KeyStore
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import javax.net.ssl.KeyManagerFactory
import javax.net.ssl.SSLContext
import kotlin.concurrent.thread

/** Loopback only: how a failed or cancelled connect is reported decides whether the phone reconnects. */
class RtcWssClientTest {

    private val loopback: InetAddress = InetAddress.getByName("127.0.0.1")

    private fun connectError(port: Int, pin: CertificatePin, socket: Socket = Socket()): IOException? = try {
        RtcWssClient.connect(
            wsEndpoint = "wss://127.0.0.1:$port/rtc",
            certPin = pin,
            connectTimeoutMs = 5_000,
            callerSocket = socket
        ).close()
        null
    } catch (ex: IOException) {
        ex
    }

    @Test
    fun wrongServerCertificateIsReportedAsPinMismatch() {
        val server = tls.serverSocketFactory.createServerSocket(0, 1, loopback)
        server.use {
            thread {
                runCatching { server.accept().use { it.getInputStream().read() } }
            }
            val error = connectError(server.localPort, CertificatePin(ByteArray(32)))
            assertTrue("got $error", error is PinMismatchException)
        }
    }

    @Test
    fun serverThatHangsUpDuringTheHandshakeIsNoPinMismatch() {
        ServerSocket(0, 1, loopback).use { server ->
            thread {
                runCatching { server.accept().use { it.getInputStream().read() } }
            }
            val error = connectError(server.localPort, CertificatePin(ByteArray(32)))
            assertNotNull(error)
            assertFalse("got $error", error is PinMismatchException)
        }
    }

    @Test
    fun closingTheCallersSocketCancelsAConnectInProgress() {
        ServerSocket(0, 1, loopback).use { server ->
            val accepted = CountDownLatch(1)
            val silent = AtomicReference<Socket>()
            thread {
                runCatching { silent.set(server.accept()) }
                accepted.countDown()
            }
            val socket = Socket()
            val error = AtomicReference<IOException?>()
            val client = thread { error.set(connectError(server.localPort, CertificatePin(ByteArray(32)), socket)) }
            assertTrue(accepted.await(5, TimeUnit.SECONDS))

            // The server never answers the handshake; only the close can end the connect this early.
            socket.close()
            client.join(2_000)
            assertFalse("connect still blocked", client.isAlive)
            assertNotNull(error.get())
            silent.get()?.close()
        }
    }

    companion object {
        private lateinit var dir: File
        private lateinit var tls: SSLContext

        @BeforeClass
        @JvmStatic
        fun createThrowawayCertificate() {
            dir = Files.createTempDirectory("taff-wss-test").toFile()
            val store = File(dir, "test.p12")
            val password = "throwaway"
            val keytool = ProcessBuilder(
                File(System.getProperty("java.home"), "bin/keytool").path,
                "-genkeypair", "-alias", "test", "-keyalg", "EC", "-groupname", "secp256r1",
                "-dname", "CN=test", "-storetype", "PKCS12", "-keystore", store.path, "-storepass", password
            ).redirectErrorStream(true).start()
            val output = keytool.inputStream.bufferedReader().readText()
            check(keytool.waitFor() == 0) { output }

            val keys = KeyStore.getInstance("PKCS12")
            store.inputStream().use { keys.load(it, password.toCharArray()) }
            val managers = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm())
            managers.init(keys, password.toCharArray())
            tls = SSLContext.getInstance("TLS").apply { init(managers.keyManagers, null, null) }
        }

        @AfterClass
        @JvmStatic
        fun deleteThrowawayCertificate() {
            dir.deleteRecursively()
        }
    }
}
