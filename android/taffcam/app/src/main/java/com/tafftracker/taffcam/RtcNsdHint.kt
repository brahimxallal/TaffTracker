package com.tafftracker.taffcam

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.Build
import com.tafftracker.taffcam.rtc.RtcProtocol
import java.net.Inet4Address
import java.net.InetAddress
import java.util.ArrayDeque
import java.util.concurrent.Executor

/**
 * Android [NsdManager] discovery wrapper for `_taffrtc._tcp.`.
 *
 * Emits discovered `(hostIpv4, port)` entries as unauthenticated discovery **hints only**.
 * Never auto-connects or trusts an endpoint without a pinned certificate and pairing challenge.
 *
 * Supports Android API 26+ (serializing legacy `resolveService` calls on API 26–33 and using
 * `registerServiceInfoCallback` on API 34+). Never logs discovered IP addresses.
 */
class RtcNsdHint(
    context: Context,
    private val listener: Listener
) {
    /** Discovered endpoint hint. [toString] redacts the IPv4 address and port. */
    data class Hint(
        val hostIpv4: String,
        val port: Int
    ) {
        override fun toString(): String = "RtcNsdHint.Hint(endpoint=[redacted])"
    }

    interface Listener {
        fun onHintDiscovered(hint: Hint)
        fun onHintLost(hint: Hint) {}
        fun onDiscoveryStateChanged(active: Boolean) {}
        fun onError(message: String) {}
    }

    private val nsdManager: NsdManager? =
        context.applicationContext.getSystemService(Context.NSD_SERVICE) as? NsdManager
    private val stateLock = Any()

    private var active = false
    private var discoveryListener: NsdManager.DiscoveryListener? = null
    private var resolveInFlight = false
    private val pendingResolves = ArrayDeque<NsdServiceInfo>()
    private val resolvedHints = HashMap<String, Hint>()
    private val api34Callbacks = HashMap<String, Any>()

    fun isDiscovering(): Boolean = synchronized(stateLock) { active }

    fun start() {
        val manager = nsdManager
        if (manager == null) {
            listener.onError(redactedError("nsd service unavailable"))
            return
        }
        val discovery = synchronized(stateLock) {
            if (active) return
            active = true
            createDiscoveryListener(manager).also { discoveryListener = it }
        }
        try {
            manager.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, discovery)
        } catch (_: IllegalArgumentException) {
            resetStateAndNotifyInactive("nsd discovery start rejected")
        } catch (_: SecurityException) {
            resetStateAndNotifyInactive("nsd discovery permission denied")
        } catch (_: IllegalStateException) {
            resetStateAndNotifyInactive("nsd discovery unavailable")
        }
    }

    fun stop() {
        val manager = nsdManager
        val discoveryToStop: NsdManager.DiscoveryListener?
        val callbacksToUnregister: List<Any>
        synchronized(stateLock) {
            if (!active && discoveryListener == null && api34Callbacks.isEmpty()) return
            active = false
            discoveryToStop = discoveryListener
            discoveryListener = null
            resolveInFlight = false
            pendingResolves.clear()
            resolvedHints.clear()
            callbacksToUnregister = ArrayList(api34Callbacks.values)
            api34Callbacks.clear()
        }
        if (manager != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                for (cb in callbacksToUnregister) {
                    Api34Resolver.unregister(manager, cb)
                }
            }
            if (discoveryToStop != null) {
                safeStopDiscovery(manager, discoveryToStop)
            }
        }
        listener.onDiscoveryStateChanged(false)
    }

    override fun toString(): String = "RtcNsdHint(active=${isDiscovering()})"

    private fun createDiscoveryListener(manager: NsdManager): NsdManager.DiscoveryListener =
        object : NsdManager.DiscoveryListener {
            override fun onStartDiscoveryFailed(serviceType: String?, errorCode: Int) {
                val shouldStop = synchronized(stateLock) {
                    val mine = discoveryListener === this
                    if (mine) {
                        active = false
                        discoveryListener = null
                    }
                    mine
                }
                if (shouldStop) {
                    safeStopDiscovery(manager, this)
                    listener.onDiscoveryStateChanged(false)
                    listener.onError(redactedError("nsd discovery start failed (code=$errorCode)"))
                }
            }

            override fun onStopDiscoveryFailed(serviceType: String?, errorCode: Int) {
                safeStopDiscovery(manager, this)
                listener.onError(redactedError("nsd discovery stop failed (code=$errorCode)"))
            }

            override fun onDiscoveryStarted(serviceType: String?) {
                val stillActive = synchronized(stateLock) { active && discoveryListener === this }
                if (!stillActive) {
                    safeStopDiscovery(manager, this)
                    return
                }
                listener.onDiscoveryStateChanged(true)
            }

            override fun onDiscoveryStopped(serviceType: String?) {
                val wasActive = synchronized(stateLock) {
                    val mine = discoveryListener === this
                    if (mine) {
                        active = false
                        discoveryListener = null
                    }
                    mine
                }
                if (wasActive) {
                    listener.onDiscoveryStateChanged(false)
                }
            }

            override fun onServiceFound(serviceInfo: NsdServiceInfo?) {
                if (serviceInfo == null) return
                val type = serviceInfo.serviceType ?: return
                if (!matchesServiceType(type)) return
                val name = serviceInfo.serviceName ?: return
                if (name.isEmpty()) return
                synchronized(stateLock) {
                    if (!active || discoveryListener !== this) return
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                    startApi34Resolve(manager, name, serviceInfo)
                } else {
                    enqueueLegacyResolve(manager, serviceInfo)
                }
            }

            override fun onServiceLost(serviceInfo: NsdServiceInfo?) {
                val name = serviceInfo?.serviceName ?: return
                val lostHint: Hint?
                val callbackToUnregister: Any?
                synchronized(stateLock) {
                    lostHint = resolvedHints.remove(name)
                    callbackToUnregister = api34Callbacks.remove(name)
                    pendingResolves.removeAll { it.serviceName == name }
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && callbackToUnregister != null) {
                    Api34Resolver.unregister(manager, callbackToUnregister)
                }
                if (lostHint != null) {
                    listener.onHintLost(lostHint)
                }
            }
        }

    private fun startApi34Resolve(
        manager: NsdManager,
        serviceName: String,
        serviceInfo: NsdServiceInfo
    ) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return
        val callback = Api34Resolver.register(
            manager = manager,
            serviceInfo = serviceInfo,
            onUpdated = { updated ->
                val hint = extractHint(updated.hostAddresses, updated.port) ?: return@register
                val shouldEmit = synchronized(stateLock) {
                    if (!active) return@synchronized false
                    val previous = resolvedHints[serviceName]
                    resolvedHints[serviceName] = hint
                    previous != hint
                }
                if (shouldEmit) {
                    listener.onHintDiscovered(hint)
                }
            },
            onLost = {
                val lost = synchronized(stateLock) {
                    api34Callbacks.remove(serviceName)
                    resolvedHints.remove(serviceName)
                }
                if (lost != null) {
                    listener.onHintLost(lost)
                }
            },
            onFailed = { errorCode ->
                synchronized(stateLock) {
                    api34Callbacks.remove(serviceName)
                }
                listener.onError(redactedError("nsd service resolve failed (code=$errorCode)"))
            }
        )
        if (callback == null) {
            listener.onError(redactedError("nsd service resolve rejected"))
            return
        }
        val toUnregister: Any?
        synchronized(stateLock) {
            if (!active) {
                toUnregister = callback
            } else {
                toUnregister = api34Callbacks.put(serviceName, callback)
            }
        }
        if (toUnregister != null) {
            Api34Resolver.unregister(manager, toUnregister)
        }
    }

    private fun enqueueLegacyResolve(manager: NsdManager, serviceInfo: NsdServiceInfo) {
        val nextToResolve: NsdServiceInfo?
        synchronized(stateLock) {
            if (!active) return
            val name = serviceInfo.serviceName ?: return
            if (pendingResolves.any { it.serviceName == name }) return
            pendingResolves.addLast(serviceInfo)
            nextToResolve = if (!resolveInFlight) {
                resolveInFlight = true
                pendingResolves.removeFirst()
            } else {
                null
            }
        }
        if (nextToResolve != null) {
            resolveNextLegacy(manager, nextToResolve)
        }
    }

    @Suppress("DEPRECATION")
    private fun resolveNextLegacy(manager: NsdManager, serviceInfo: NsdServiceInfo) {
        val resolveListener = object : NsdManager.ResolveListener {
            override fun onResolveFailed(failedInfo: NsdServiceInfo?, errorCode: Int) {
                listener.onError(redactedError("nsd service resolve failed (code=$errorCode)"))
                pumpNextLegacy(manager)
            }

            override fun onServiceResolved(resolved: NsdServiceInfo?) {
                if (resolved != null) {
                    val name = resolved.serviceName
                    val host = resolved.host
                    val hint = if (host != null) extractHint(listOf(host), resolved.port) else null
                    if (name != null && hint != null) {
                        val shouldEmit = synchronized(stateLock) {
                            if (!active) return@synchronized false
                            val previous = resolvedHints[name]
                            resolvedHints[name] = hint
                            previous != hint
                        }
                        if (shouldEmit) {
                            listener.onHintDiscovered(hint)
                        }
                    }
                }
                pumpNextLegacy(manager)
            }
        }
        try {
            manager.resolveService(serviceInfo, resolveListener)
        } catch (_: IllegalArgumentException) {
            listener.onError(redactedError("nsd service resolve rejected"))
            pumpNextLegacy(manager)
        }
    }

    private fun pumpNextLegacy(manager: NsdManager) {
        val next = synchronized(stateLock) {
            if (!active || pendingResolves.isEmpty()) {
                resolveInFlight = false
                null
            } else {
                pendingResolves.removeFirst()
            }
        }
        if (next != null) {
            resolveNextLegacy(manager, next)
        }
    }

    private fun resetStateAndNotifyInactive(errorMessage: String) {
        synchronized(stateLock) {
            active = false
            discoveryListener = null
            resolveInFlight = false
            pendingResolves.clear()
            resolvedHints.clear()
            api34Callbacks.clear()
        }
        listener.onDiscoveryStateChanged(false)
        listener.onError(redactedError(errorMessage))
    }

    private fun safeStopDiscovery(manager: NsdManager, listener: NsdManager.DiscoveryListener) {
        try {
            manager.stopServiceDiscovery(listener)
        } catch (_: IllegalArgumentException) {
            // Expected when rapid stop races with start/failure or listener is unregistered.
        }
    }

    private object Api34Resolver {
        private val directExecutor = Executor { command -> command.run() }

        fun register(
            manager: NsdManager,
            serviceInfo: NsdServiceInfo,
            onUpdated: (NsdServiceInfo) -> Unit,
            onLost: () -> Unit,
            onFailed: (Int) -> Unit
        ): Any? {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return null
            val callback = object : NsdManager.ServiceInfoCallback {
                override fun onServiceInfoCallbackRegistrationFailed(errorCode: Int) {
                    onFailed(errorCode)
                }

                override fun onServiceUpdated(updatedInfo: NsdServiceInfo) {
                    onUpdated(updatedInfo)
                }

                override fun onServiceLost() {
                    onLost()
                }

                override fun onServiceInfoCallbackUnregistered() {
                    // Lifecycle tracked by stop()/onServiceLost().
                }
            }
            return try {
                manager.registerServiceInfoCallback(serviceInfo, directExecutor, callback)
                callback
            } catch (_: IllegalArgumentException) {
                null
            } catch (_: SecurityException) {
                null
            }
        }

        fun unregister(manager: NsdManager, callback: Any) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return
            val typed = callback as? NsdManager.ServiceInfoCallback ?: return
            try {
                manager.unregisterServiceInfoCallback(typed)
            } catch (_: IllegalArgumentException) {
                // Expected on rapid stop or already-unregistered callback.
            }
        }
    }

    companion object {
        const val SERVICE_TYPE: String = "_taffrtc._tcp."

        private fun matchesServiceType(type: String): Boolean {
            val normalized = if (type.endsWith('.')) type else "$type."
            return normalized.equals(SERVICE_TYPE, ignoreCase = true)
        }

        private fun extractHint(addresses: List<InetAddress>, port: Int): Hint? {
            if (port !in 1..65535) return null
            for (addr in addresses) {
                if (addr !is Inet4Address) continue
                val bytes = addr.address
                if (!isUsableIpv4Bytes(bytes)) continue
                val ipv4 = buildString(15) {
                    for (i in 0 until 4) {
                        if (i > 0) append('.')
                        append(bytes[i].toInt() and 0xFF)
                    }
                }
                return Hint(hostIpv4 = ipv4, port = port)
            }
            return null
        }

        private fun redactedError(message: String): String = RtcProtocol.redactErrorText(message)
    }
}
