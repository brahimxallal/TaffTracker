package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RtcCapsTest {

    private fun encoder(
        name: String,
        hardware: Boolean,
        sizes: List<AvcEncoderSizeInput>
    ) = AvcEncoderInput(
        name = name,
        hardware = hardware,
        lowLatency = true,
        bitrateMinBps = 64_000L,
        bitrateMaxBps = 20_000_000L,
        sizes = sizes
    )

    @Test
    fun zeroOrNegativeOrMissingFrameDurationNormalizesToNull() {
        val lens = CameraLensInput(
            id = "opaque/lens-a",
            facing = Facing.BACK,
            activeArray = PixelSize(4000, 3000),
            sensorOrientation = Rotation.R90,
            physicalSizeMm = 5.5 to 4.25,
            pixelArray = PixelSize(4032, 3024),
            focalLengthsMm = listOf(4.25, Double.NaN, -1.0),
            maxDigitalZoom = 8.0,
            aeFpsRanges = listOf(FpsRange(30, 60), FpsRange(15, 30), FpsRange(0, 30), FpsRange(60, 30)),
            surfaceModes = listOf(
                CameraSurfaceModeInput(1280, 720, 16_666_666L),
                CameraSurfaceModeInput(640, 480, 0L),
                CameraSurfaceModeInput(640, 360, -100L),
                CameraSurfaceModeInput(320, 240, null),
                CameraSurfaceModeInput(0, 720, 16_666_666L)
            ),
            stabilizationOffSupported = true,
            timebase = SensorTimebase.REALTIME
        )
        val enc = encoder(
            "c2.hw.avc",
            hardware = true,
            sizes = listOf(
                AvcEncoderSizeInput(1280, 720, 60.0),
                AvcEncoderSizeInput(640, 480, Double.POSITIVE_INFINITY),
                AvcEncoderSizeInput(640, 360, 0.0),
                AvcEncoderSizeInput(320, 240, null)
            )
        )

        val caps = RtcCapsBuilder.build(
            lenses = listOf(lens),
            encoders = listOf(enc),
            capabilityRevision = RtcCapsBuilder.formatCapabilityRevision(12L, 34)
        )
        assertEquals("app-12/os-34", caps.capabilityRevision)
        assertEquals(1, caps.lenses.size)
        val builtLens = caps.lenses[0]
        assertEquals(listOf(4.25), builtLens.focalLengthsMm)
        assertEquals(listOf(FpsRange(15, 30), FpsRange(30, 60)), builtLens.aeFpsRanges)
        assertEquals(4, builtLens.modes.size)
        assertEquals(16_666_666L, builtLens.modes[0].minFrameDurationNs)
        assertNull(builtLens.modes[1].minFrameDurationNs)
        assertNull(builtLens.modes[2].minFrameDurationNs)
        assertNull(builtLens.modes[3].minFrameDurationNs)

        val builtEnc = caps.encoders[0]
        assertEquals(60.0, builtEnc.sizes[0].maxFps!!, 0.0)
        assertNull(builtEnc.sizes[1].maxFps)
        assertNull(builtEnc.sizes[2].maxFps)
        assertNull(builtEnc.sizes[3].maxFps)
    }

    @Test
    fun intersectsCameraDurationAeRangesAndEncoderLimitsPreferringHardware() {
        val lens = CameraLensInput(
            id = "cam-x",
            facing = Facing.BACK,
            activeArray = PixelSize(4000, 3000),
            sensorOrientation = Rotation.R90,
            aeFpsRanges = listOf(FpsRange(15, 30), FpsRange(30, 60)),
            surfaceModes = listOf(
                CameraSurfaceModeInput(1920, 1080, 33_333_333L), // camera caps at 30fps
                CameraSurfaceModeInput(1280, 720, 16_666_666L),  // camera allows 60fps
                CameraSurfaceModeInput(960, 540, 0L),            // unknown duration
                CameraSurfaceModeInput(640, 480, 16_666_666L)    // rejected by encoder
            ),
            timebase = SensorTimebase.REALTIME
        )
        val sw = encoder(
            "c2.sw.avc",
            hardware = false,
            sizes = listOf(
                AvcEncoderSizeInput(1920, 1080, 60.0),
                AvcEncoderSizeInput(1280, 720, 60.0),
                AvcEncoderSizeInput(960, 540, 60.0),
                AvcEncoderSizeInput(640, 480, null)
            )
        )
        val hw = encoder(
            "c2.hw.avc",
            hardware = true,
            sizes = listOf(
                AvcEncoderSizeInput(1920, 1080, 30.0),
                AvcEncoderSizeInput(1280, 720, 60.0),
                AvcEncoderSizeInput(960, 540, 30.0), // HW only up to 30
                AvcEncoderSizeInput(640, 480, 0.0)
            )
        )

        val caps = RtcCapsBuilder.build(listOf(lens), listOf(sw, hw), "app-1/os-35")
        val modes = RtcCapsBuilder.intersectModes(caps.lenses[0], caps.encoders, listOf(60, 30))

        // 1080p: 60 rejected by camera duration; 30 accepted on hardware encoder.
        assertFalse(modes.any { it.size == PixelSize(1920, 1080) && it.fps == 60 })
        val m1080 = modes.single { it.size == PixelSize(1920, 1080) && it.fps == 30 }
        assertEquals("c2.hw.avc", m1080.encoderName)
        assertTrue(m1080.hardwareEncoder)
        assertTrue(m1080.rateKnown)

        // 720p60: accepted on hardware encoder (1% tolerance covers 1_000_000_000/16_666_666 ~ 60.000002).
        val m720 = modes.single { it.size == PixelSize(1280, 720) && it.fps == 60 }
        assertEquals("c2.hw.avc", m720.encoderName)
        assertTrue(m720.hardwareEncoder)

        // 540p: unknown camera duration stays unknown (rateKnown == false); 60 falls back to SW, 30 uses HW.
        val m540_60 = modes.single { it.size == PixelSize(960, 540) && it.fps == 60 }
        assertNull(m540_60.cameraMaxFps)
        assertFalse(m540_60.rateKnown)
        assertEquals("c2.sw.avc", m540_60.encoderName)
        assertFalse(m540_60.hardwareEncoder)

        val m540_30 = modes.single { it.size == PixelSize(960, 540) && it.fps == 30 }
        assertEquals("c2.hw.avc", m540_30.encoderName)

        // 480p: rejected by all encoders.
        assertFalse(modes.any { it.size == PixelSize(640, 480) })
    }

    @Test
    fun missingAeRangesMarksRateUnknownWithoutDroppingModes() {
        val lens = CameraLensInput(
            id = "front",
            facing = Facing.FRONT,
            activeArray = PixelSize(3200, 2400),
            sensorOrientation = Rotation.R270,
            aeFpsRanges = emptyList(),
            surfaceModes = listOf(CameraSurfaceModeInput(1280, 720, 33_333_333L)),
            timebase = SensorTimebase.UNKNOWN
        )
        val enc = encoder("c2.hw.avc", true, listOf(AvcEncoderSizeInput(1280, 720, 30.0)))
        val caps = RtcCapsBuilder.build(listOf(lens), listOf(enc), "app-2/os-33")
        val modes = RtcCapsBuilder.intersectModes(caps.lenses[0], caps.encoders, listOf(30))
        assertEquals(1, modes.size)
        assertFalse(modes[0].aeKnown)
        assertFalse(modes[0].rateKnown)
    }

    @Test
    fun outputListsRespectProtocolBounds() {
        val manyModes = (1..100).map { CameraSurfaceModeInput(640 + it * 2, 480, 33_333_333L) }
        val lens = CameraLensInput(
            id = "0",
            facing = Facing.BACK,
            activeArray = PixelSize(4000, 3000),
            sensorOrientation = Rotation.R0,
            surfaceModes = manyModes,
            timebase = SensorTimebase.REALTIME
        )
        val enc = encoder("c2.hw", true, manyModes.map { AvcEncoderSizeInput(it.width, it.height, 30.0) })
        val caps = RtcCapsBuilder.build(listOf(lens), listOf(enc), "rev-1")
        assertEquals(RtcProtocol.MAX_LIST_LEN, caps.lenses[0].modes.size)
        assertEquals(RtcProtocol.MAX_LIST_LEN, caps.encoders[0].sizes.size)

        val encoded = RtcProtocol.encode(RtcEnvelope("s", 0uL, 1uL, RtcBody.Caps(caps)))
        assertTrue(encoded is RtcEncodeResult.Ok)
    }

    private fun offerLens(id: String, facing: Facing, vararg sizes: PixelSize) = CameraLensInput(
        id = id,
        facing = facing,
        activeArray = PixelSize(4000, 3000),
        sensorOrientation = Rotation.R90,
        surfaceModes = sizes.map { CameraSurfaceModeInput(it.width, it.height, 33_333_333L) },
        highSpeedModes = sizes.map { CameraHighSpeedInput(it.width, it.height, 120, 120) }
    )

    private val fullHd = PixelSize(1920, 1080)
    private val hd = PixelSize(1280, 720)
    private val vga = PixelSize(640, 480)
    private val offeredLenses = listOf(
        offerLens("main", Facing.BACK, fullHd, hd, vga),
        offerLens("tele", Facing.BACK, fullHd, vga),
        offerLens("front", Facing.FRONT, hd, vga)
    )

    @Test
    fun defaultChoiceOffersEverythingUnchanged() {
        assertEquals(offeredLenses, RtcCapsBuilder.applyUserChoice(offeredLenses, null, RtcModePreference.AUTO))
    }

    @Test
    fun chosenLensIsTheOnlyOneOfferedWhileItExists() {
        val chosen = RtcCapsBuilder.applyUserChoice(offeredLenses, "front", RtcModePreference.AUTO)
        assertEquals(listOf(offeredLenses[2]), chosen)
        val missing = RtcCapsBuilder.applyUserChoice(offeredLenses, "unplugged", RtcModePreference.AUTO)
        assertEquals(offeredLenses, missing)
    }

    @Test
    fun prefer720pOffersOnlyThatSizeOnLensesThatHaveIt() {
        val offer = RtcCapsBuilder.applyUserChoice(offeredLenses, null, RtcModePreference.PREFER_720P)
        assertEquals(listOf("main", "tele", "front"), offer.map { it.id })
        for (lens in listOf(offer[0], offer[2])) {
            assertEquals(listOf(hd), lens.surfaceModes.map { PixelSize(it.width, it.height) })
            assertEquals(listOf(hd), lens.highSpeedModes.map { PixelSize(it.width, it.height) })
        }
        assertEquals(offeredLenses[1], offer[1])

        val both = RtcCapsBuilder.applyUserChoice(offeredLenses, "main", RtcModePreference.PREFER_720P)
        assertEquals(listOf(offer[0]), both)
    }
}
