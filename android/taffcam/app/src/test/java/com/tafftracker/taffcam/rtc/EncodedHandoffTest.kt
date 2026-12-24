package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class EncodedHandoffTest {

    private fun annexB(vararg nals: ByteArray): ByteArray {
        val out = mutableListOf<Byte>()
        for (nal in nals) {
            out.addAll(listOf(0, 0, 0, 1))
            out.addAll(nal.toList())
        }
        return out.toByteArray()
    }

    private fun annexB3(vararg nals: ByteArray): ByteArray {
        val out = mutableListOf<Byte>()
        for (nal in nals) {
            out.addAll(listOf(0, 0, 1))
            out.addAll(nal.toList())
        }
        return out.toByteArray()
    }

    private fun avcc(vararg nals: ByteArray): ByteArray {
        val total = nals.sumOf { 4 + it.size }
        val buf = ByteBuffer.allocate(total).order(ByteOrder.BIG_ENDIAN)
        for (nal in nals) {
            buf.putInt(nal.size)
            buf.put(nal)
        }
        return buf.array()
    }

    private val sps = byteArrayOf(0x67, 0x42, 0xE0.toByte(), 0x1F)
    private val pps = byteArrayOf(0x68, 0xCE.toByte(), 0x3C, 0x80.toByte())
    private val idr = byteArrayOf(0x65, 0x88.toByte(), 0x84.toByte(), 0x01)
    private val pFrame = byteArrayOf(0x41, 0x9A.toByte(), 0x22, 0x02)

    private fun pic(seq: Long, data: ByteArray, isConfig: Boolean = false) = EncodedPicture(
        ptsNs = seq * 16_666_666L,
        data = data,
        isCodecConfig = isConfig
    )

    @Test
    fun nalInspectorHandlesAnnexB3And4ByteAndLengthPrefixed() {
        val a4 = H264NalInspector.inspect(annexB(sps, pps, idr))
        assertTrue(a4.valid)
        assertEquals(H264Framing.ANNEX_B, a4.framing)
        assertTrue(a4.hasSps && a4.hasPps && a4.hasIdr)
        assertArrayEquals(sps, a4.sps)
        assertArrayEquals(pps, a4.pps)

        val a3 = H264NalInspector.inspect(annexB3(pFrame))
        assertTrue(a3.valid)
        assertEquals(H264Framing.ANNEX_B, a3.framing)
        assertFalse(a3.hasIdr)
        assertTrue(a3.hasNonIdrSlice)

        val lp = H264NalInspector.inspect(avcc(sps, pps, idr))
        assertTrue(lp.valid)
        assertEquals(H264Framing.LENGTH_PREFIXED, lp.framing)
        assertTrue(lp.hasSps && lp.hasPps && lp.hasIdr)
        assertArrayEquals(sps, lp.sps)
        assertArrayEquals(pps, lp.pps)

        val malformed = byteArrayOf(0x00, 0x00, 0x00, 0x20, 0x65, 0x01)
        assertFalse(H264NalInspector.inspect(malformed).valid)
    }

    @Test
    fun discardsUntilDecodableIdrWithParameterSets() {
        val handoff = EncodedHandoff(capacity = 2)

        // P-frame before any IDR is dropped.
        assertEquals(
            OfferResult.DroppedAwaitingIdr(missingParameterSets = false),
            handoff.offer(pic(1, annexB(pFrame)))
        )

        // IDR without SPS/PPS is dropped too until parameter sets exist.
        assertEquals(
            OfferResult.DroppedAwaitingIdr(missingParameterSets = true),
            handoff.offer(pic(2, annexB(idr)))
        )

        // Inline SPS+PPS+IDR starts cleanly.
        val ok = handoff.offer(pic(3, annexB(sps, pps, idr)))
        assertEquals(OfferResult.Accepted(resumed = true, hasInlineParameterSets = true), ok)

        val polled = handoff.poll()!!
        assertEquals(3L * 16_666_666L, polled.ptsNs)
        assertTrue(polled.isIdr)
        assertArrayEquals(sps, polled.sps)
        assertArrayEquals(pps, polled.pps)
    }

    @Test
    fun cachesCodecConfigFromAvccAndNeverOverwritesDependentPFrames() {
        val handoff = EncodedHandoff(capacity = 2)
        val cfgRes = handoff.offer(pic(0, avcc(sps, pps), isConfig = true))
        assertEquals(OfferResult.CodecConfigStored(hasSps = true, hasPps = true), cfgRes)

        // IDR without inline SPS/PPS succeeds using cached parameter sets.
        assertEquals(
            OfferResult.Accepted(resumed = true, hasInlineParameterSets = false),
            handoff.offer(pic(1, avcc(idr)))
        )
        assertEquals(
            OfferResult.Accepted(resumed = false, hasInlineParameterSets = false),
            handoff.offer(pic(2, avcc(pFrame)))
        )

        // Queue is full (2 pictures: IDR #1, P #2). Third picture triggers overflow flush,
        // NOT overwriting P #2.
        val overflow = handoff.offer(pic(3, avcc(pFrame)))
        assertEquals(
            OfferResult.Overflowed(flushedPictures = 2, requestSyncFrame = true),
            overflow
        )
        assertNull(handoff.poll())

        // Subsequent P-frames are discarded until a fresh decodable IDR arrives.
        assertEquals(
            OfferResult.DroppedAwaitingIdr(missingParameterSets = false),
            handoff.offer(pic(4, avcc(pFrame)))
        )

        // Fresh IDR resumes cleanly with cached parameter sets.
        assertEquals(
            OfferResult.Accepted(resumed = true, hasInlineParameterSets = false),
            handoff.offer(pic(5, avcc(idr)))
        )
        val resumed = handoff.poll()!!
        assertEquals(5L * 16_666_666L, resumed.ptsNs)
        assertTrue(resumed.isIdr)
        assertArrayEquals(sps, resumed.sps)
        assertArrayEquals(pps, resumed.pps)

        val stats = handoff.snapshot()
        assertEquals(1L, stats.overflowCount)
        assertEquals(2L, stats.flushedPictures)
        assertEquals(1L, stats.syncRequestsEmitted)
    }

    @Test
    fun resetClearsQueueAndCachedParameterSets() {
        val handoff = EncodedHandoff(capacity = 2)
        handoff.offer(pic(0, annexB(sps, pps), isConfig = true))
        handoff.offer(pic(1, annexB(idr)))
        handoff.reset()

        assertNull(handoff.poll())
        assertEquals(
            OfferResult.DroppedAwaitingIdr(missingParameterSets = true),
            handoff.offer(pic(2, annexB(idr)))
        )
    }
}
