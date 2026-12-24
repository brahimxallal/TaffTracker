package com.tafftracker.taffcam

import android.content.Context
import com.tafftracker.taffcam.rtc.RtcProtocol
import java.io.Closeable
import java.util.concurrent.locks.ReentrantReadWriteLock

/**
 * Thread-safe Kotlin wrapper around the native GStreamer send-only H.264 WebRTC bridge
 * (`libtaff_gst_rtc.so`). Never logs SDP text, ICE candidates, IP addresses, or video payloads.
 *
 * Callbacks are invoked on GStreamer or caller threads and must not synchronously call [close]
 * or [start] on the same bridge instance. [close] waits for them with the handle lock held.
 */
class RtcGstBridge(
    private val context: Context,
    private val listener: Listener,
    private val bitrateHintBps: Int = 0
) : Closeable {

    interface Listener {
        fun onLocalOffer(sdpText: String)
        fun onLocalCandidate(mlineIndex: Int, candidateLine: String)

        /**
         * The media connection is up. [certificatePem] is what the peer used for it, or empty.
         * Pictures leave the phone only after this returned true.
         */
        fun onPeerConnected(certificatePem: String): Boolean
        fun onRtpMapped(ssrcU32: Long, rtpTimestampU32: Long, ptsNs: Long)
        fun onKeyframeRequested()
        fun onError(message: String)
    }

    /**
     * Method names and signatures must stay aligned with `GetMethodID` lookups in
     * `taff_gst_rtc.c` and with the keep rules in `proguard-rules.pro`.
     */
    private class CallbackAdapter(private val target: Listener) {
        @Suppress("unused")
        fun onLocalOffer(sdpText: String) {
            target.onLocalOffer(sdpText)
        }

        @Suppress("unused")
        fun onLocalCandidate(mlineIndex: Int, candidateLine: String) {
            target.onLocalCandidate(mlineIndex, candidateLine)
        }

        @Suppress("unused")
        fun onPeerConnected(certificatePem: String): Boolean = target.onPeerConnected(certificatePem)

        @Suppress("unused")
        fun onRtpMapped(ssrcU32: Long, rtpTimestampU32: Long, ptsNs: Long) {
            target.onRtpMapped(ssrcU32, rtpTimestampU32, ptsNs)
        }

        @Suppress("unused")
        fun onKeyframeRequested() {
            target.onKeyframeRequested()
        }

        @Suppress("unused")
        fun onError(message: String) {
            target.onError(RtcProtocol.redactErrorText(message))
        }
    }

    private val handleLock = ReentrantReadWriteLock()
    private val callbackAdapter = CallbackAdapter(listener)

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var started: Boolean = false

    val isStarted: Boolean
        get() = started && nativeHandle != 0L

    fun start(): Boolean {
        var errorToReport: String? = null
        val ok = handleLock.writeLock().let { lock ->
            lock.lock()
            try {
                if (started && nativeHandle != 0L) {
                    return@let true
                }
                val loadError = ensureNativeLoaded(context)
                if (loadError != null) {
                    errorToReport = loadError
                    return@let false
                }
                val handle = nativeCreate(callbackAdapter, bitrateHintBps.coerceAtLeast(0))
                if (handle == 0L) {
                    errorToReport = "GStreamer WebRTC pipeline creation failed"
                    return@let false
                }
                if (!nativeStart(handle)) {
                    nativeStopAndDestroy(handle)
                    errorToReport = "GStreamer WebRTC pipeline failed to start"
                    return@let false
                }
                nativeHandle = handle
                started = true
                true
            } finally {
                lock.unlock()
            }
        }
        errorToReport?.let { listener.onError(RtcProtocol.redactErrorText(it)) }
        return ok
    }

    fun pushAccessUnit(
        annexB: ByteArray,
        offset: Int = 0,
        length: Int = annexB.size - offset,
        ptsNs: Long,
        isKeyFrame: Boolean
    ): Boolean {
        if (offset < 0 || length <= 0 || offset > annexB.size - length || ptsNs < 0L) {
            return false
        }
        val lock = handleLock.readLock()
        lock.lock()
        return try {
            val handle = nativeHandle
            if (handle == 0L || !started) {
                false
            } else {
                nativePushFrame(handle, annexB, offset, length, ptsNs, isKeyFrame)
            }
        } finally {
            lock.unlock()
        }
    }

    fun setRemoteAnswer(sdpText: String): Boolean {
        if (sdpText.isBlank()) return false
        val lock = handleLock.readLock()
        lock.lock()
        return try {
            val handle = nativeHandle
            if (handle == 0L || !started) {
                false
            } else {
                nativeSetRemoteAnswer(handle, sdpText)
            }
        } finally {
            lock.unlock()
        }
    }

    fun addRemoteIceCandidate(mlineIndex: Int, candidateLine: String): Boolean {
        if (mlineIndex < 0 || candidateLine.isBlank()) return false
        val lock = handleLock.readLock()
        lock.lock()
        return try {
            val handle = nativeHandle
            if (handle == 0L || !started) {
                false
            } else {
                nativeAddRemoteIceCandidate(handle, mlineIndex, candidateLine)
            }
        } finally {
            lock.unlock()
        }
    }

    override fun close() {
        val lock = handleLock.writeLock()
        lock.lock()
        try {
            val handle = nativeHandle
            nativeHandle = 0L
            started = false
            if (handle != 0L) {
                nativeStopAndDestroy(handle)
            }
        } finally {
            lock.unlock()
        }
    }

    private external fun nativeCreate(callback: Any, bitrateHintBps: Int): Long
    private external fun nativeStart(handle: Long): Boolean
    private external fun nativePushFrame(
        handle: Long,
        annexB: ByteArray,
        offset: Int,
        length: Int,
        ptsNs: Long,
        isKeyFrame: Boolean
    ): Boolean

    private external fun nativeSetRemoteAnswer(handle: Long, sdpText: String): Boolean
    private external fun nativeAddRemoteIceCandidate(
        handle: Long,
        mlineIndex: Int,
        candidateLine: String
    ): Boolean

    private external fun nativeStopAndDestroy(handle: Long)

    companion object {
        @Volatile
        private var nativeInitialized: Boolean = false

        @Volatile
        private var cachedLoadError: String? = null

        @Synchronized
        private fun ensureNativeLoaded(context: Context): String? {
            if (nativeInitialized) return null
            cachedLoadError?.let { return it }
            return try {
                // Pre-load libc++_shared explicitly for older API 26-27 dynamic linkers.
                System.loadLibrary("c++_shared")
                System.loadLibrary("gstreamer_android")
                System.loadLibrary("taff_gst_rtc")
                val gstClass = Class.forName("org.freedesktop.gstreamer.GStreamer")
                val initMethod = gstClass.getMethod("init", Context::class.java)
                val appContext = context.applicationContext ?: context
                initMethod.invoke(null, appContext)
                nativeInitialized = true
                null
            } catch (ex: UnsatisfiedLinkError) {
                cacheLoadError("GStreamer native libraries unavailable (${ex.javaClass.simpleName})")
            } catch (ex: ClassNotFoundException) {
                cacheLoadError("GStreamer bootstrap class unavailable (${ex.javaClass.simpleName})")
            } catch (ex: LinkageError) {
                cacheLoadError("GStreamer native linkage failed (${ex.javaClass.simpleName})")
            } catch (ex: ReflectiveOperationException) {
                val causeName = (ex.cause ?: ex).javaClass.simpleName
                cacheLoadError("GStreamer initialization failed ($causeName)")
            } catch (ex: Exception) {
                cacheLoadError("GStreamer initialization failed (${ex.javaClass.simpleName})")
            }
        }

        private fun cacheLoadError(message: String): String {
            cachedLoadError = message
            return message
        }
    }
}
