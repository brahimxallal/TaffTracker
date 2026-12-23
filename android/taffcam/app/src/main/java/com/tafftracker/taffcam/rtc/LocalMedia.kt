package com.tafftracker.taffcam.rtc

/**
 * The one offer that the WebRTC bridge makes per session, and its candidates. They belong to the
 * bridge and not to a generation, but the PC refuses an offer before the `configured` of its
 * generation and drops one of an older generation. So they follow `configured`, and once more after
 * each later one until the PC has answered. The first offer also waits until the bridge can take the
 * answer, which can come at once and is never repeated.
 */
class LocalMedia(private val outbound: OutboundQueue) {
    /** The offer, then the candidates. */
    private val messages = ArrayList<RtcBody>()
    private var sent = 0
    private var configuredGeneration: ULong? = null
    private var bridgeReady = false

    @Synchronized
    fun onSelect() {
        configuredGeneration = null
    }

    @Synchronized
    fun sendConfigured(generation: ULong, configured: RtcBody.Configured, answered: Boolean) {
        outbound.offer(generation, configured, droppable = false)
        configuredGeneration = generation
        if (!answered) sent = 0
        sendRest()
    }

    @Synchronized
    fun onBridgeReady() {
        bridgeReady = true
        sendRest()
    }

    @Synchronized
    fun onOffer(offer: RtcBody.Offer) {
        messages.add(0, offer)
        sendRest()
    }

    @Synchronized
    fun onCandidate(candidate: RtcBody.Ice) {
        messages.add(candidate)
        sendRest()
    }

    private fun sendRest() {
        val generation = configuredGeneration ?: return
        if (!bridgeReady || messages.firstOrNull() !is RtcBody.Offer) return
        while (sent < messages.size) outbound.offer(generation, messages[sent++], droppable = false)
    }
}
