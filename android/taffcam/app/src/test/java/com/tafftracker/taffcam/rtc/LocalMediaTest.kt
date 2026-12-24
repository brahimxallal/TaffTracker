package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertEquals
import org.junit.Test

class LocalMediaTest {
    private val queue = OutboundQueue("s", capacity = 32)
    private val media = LocalMedia(queue)

    private val offer = RtcBody.Offer(Sdp("v=0"))

    private fun ice(n: Int) =
        RtcBody.Ice(IceCandidate(candidate = CandidateLine("candidate:$n"), sdpMid = "0", sdpMlineIndex = 0))

    private fun configure(generation: Int, answered: Boolean = false, bridgeReady: Boolean = true) {
        val stream = ConfiguredStream(
            lensId = "0",
            size = PixelSize(1280, 720),
            fps = FpsRange(60, 60),
            crop = CropRect(0, 0, 1280, 720),
            rotation = Rotation.R0,
            mirrored = false,
            colorRange = ColorRange.LIMITED,
            colorMatrix = ColorMatrix.BT709,
            encoder = "enc",
            geometryId = 1uL,
            streamOrientation = StreamOrientation.SENSOR
        )
        media.sendConfigured(generation.toULong(), RtcBody.Configured(stream), answered)
        if (bridgeReady) media.onBridgeReady()
    }

    /** Everything that was queued, as `type@generation`, with the number of each candidate. */
    private fun sent(): List<String> {
        queue.close()
        return generateSequence { queue.take() }.map { envelope ->
            val body = envelope.body
            val number = if (body is RtcBody.Ice) body.ice.candidate.value.removePrefix("candidate:") else ""
            "${body.type.wireName}$number@${envelope.generation}"
        }.toList()
    }

    @Test
    fun offerMadeDuringASecondSelectWaitsForItsConfigured() {
        media.onSelect()
        configure(1)
        media.onSelect()
        media.onOffer(offer)
        media.onCandidate(ice(1))
        configure(2)
        media.onCandidate(ice(2))
        assertEquals(listOf("configured@1", "configured@2", "offer@2", "ice1@2", "ice2@2"), sent())
    }

    @Test
    fun offerIsRepeatedAfterEachConfiguredUntilThePcHasAnswered() {
        configure(1)
        media.onOffer(offer)
        media.onCandidate(ice(1))
        media.onSelect()
        configure(2)
        media.onSelect()
        configure(3, answered = true)
        assertEquals(
            listOf("configured@1", "offer@1", "ice1@1", "configured@2", "offer@2", "ice1@2", "configured@3"),
            sent()
        )
    }

    @Test
    fun candidateFoundDuringAModeChangeFollowsConfiguredWithoutASecondOffer() {
        configure(1)
        media.onOffer(offer)
        media.onSelect()
        media.onCandidate(ice(1))
        configure(2, answered = true)
        assertEquals(listOf("configured@1", "offer@1", "configured@2", "ice1@2"), sent())
    }

    @Test
    fun offerMadeWhileTheBridgeStillStartsIsHeldBack() {
        configure(1, bridgeReady = false)
        media.onOffer(offer)
        media.onCandidate(ice(1))
        assertEquals(listOf("configured@1"), sent())
    }

    @Test
    fun heldBackOfferIsSentOnceTheBridgeIsReady() {
        configure(1, bridgeReady = false)
        media.onOffer(offer)
        media.onCandidate(ice(1))
        media.onBridgeReady()
        assertEquals(listOf("configured@1", "offer@1", "ice1@1"), sent())
    }

    @Test
    fun candidateFoundBeforeTheOfferFollowsIt() {
        configure(1)
        media.onCandidate(ice(1))
        media.onOffer(offer)
        assertEquals(listOf("configured@1", "offer@1", "ice1@1"), sent())
    }
}
