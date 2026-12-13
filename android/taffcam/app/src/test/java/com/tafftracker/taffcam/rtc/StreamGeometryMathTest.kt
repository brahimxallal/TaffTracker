package com.tafftracker.taffcam.rtc

import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamGeometryMathTest {
    private val math = StreamGeometryMath
    private val hd = PixelSize(1280, 720)

    /** The two checks of the PC's `StreamGeometry::resolve`: inside the array, aspect within 1 percent. */
    private fun assertAcceptedByPc(crop: CropRect, arrayWidth: Int, arrayHeight: Int, stream: PixelSize) {
        assertTrue("$crop", crop.x >= 0 && crop.y >= 0 && crop.width > 0 && crop.height > 0)
        assertTrue("$crop", crop.x + crop.width <= arrayWidth && crop.y + crop.height <= arrayHeight)
        val cropAspect = crop.width.toDouble() / crop.height
        val streamAspect = stream.width.toDouble() / stream.height
        assertTrue("$crop", abs(cropAspect - streamAspect) / streamAspect <= 0.01)
    }

    private fun streamCropOf(activeArray: CropRect, zoom: Float, stream: PixelSize): CropRect {
        val crop = math.streamCrop(math.zoomCrop(activeArray, zoom), stream)
        assertAcceptedByPc(crop, activeArray.width, activeArray.height, stream)
        return crop
    }

    @Test
    fun wideStreamFromFourByThreeArrayIsCroppedCentrally() {
        val array = CropRect(0, 0, 4000, 3000)
        assertEquals(CropRect(0, 375, 4000, 2250), streamCropOf(array, 1f, hd))
        assertEquals(CropRect(1000, 937, 2000, 1125), streamCropOf(array, 2f, hd))
    }

    @Test
    fun cropThatAlreadyMatchesTheStreamIsUnchanged() {
        assertEquals(CropRect(0, 0, 4000, 3000), streamCropOf(CropRect(0, 0, 4000, 3000), 1f, PixelSize(640, 480)))
        assertEquals(CropRect(0, 0, 3840, 2160), streamCropOf(CropRect(0, 0, 3840, 2160), 1f, hd))
    }

    @Test
    fun matchesTheWorkedExamplesOfTheCamera2Documentation() {
        // SCALER_CROP_REGION, cases 1, 2 and 4 for a 2000x1500 array.
        val fourByThree = CropRect(500, 375, 1000, 750)
        assertEquals(fourByThree, math.streamCrop(fourByThree, PixelSize(640, 480)))
        assertEquals(CropRect(500, 469, 1000, 562), math.streamCrop(fourByThree, hd))
        assertEquals(CropRect(625, 375, 750, 750), math.streamCrop(fourByThree, PixelSize(1024, 1024)))
        assertEquals(CropRect(666, 375, 1000, 750), math.streamCrop(CropRect(500, 375, 1333, 750), PixelSize(640, 480)))
    }

    @Test
    fun streamWiderOrNarrowerThanTheArrayStaysInsideIt() {
        // 4000 * 1080 / 2400 = 1800 rows; 3000 * 720 / 1280 = 1687.5 columns.
        assertEquals(CropRect(0, 600, 4000, 1800), streamCropOf(CropRect(0, 0, 4000, 3000), 1f, PixelSize(2400, 1080)))
        assertEquals(CropRect(1156, 0, 1687, 3000), streamCropOf(CropRect(0, 0, 4000, 3000), 1f, PixelSize(720, 1280)))
        assertEquals(CropRect(480, 0, 2880, 2160), streamCropOf(CropRect(0, 0, 3840, 2160), 1f, PixelSize(640, 480)))
    }

    @Test
    fun oddArraySizesStayInsideTheArrayAtEveryZoom() {
        // 4033 * 720 / 1280 = 2268.5 rows, (3025 - 2268) / 2 = 378.
        assertEquals(CropRect(0, 378, 4033, 2268), streamCropOf(CropRect(0, 0, 4033, 3025), 1f, hd))
        for (array in listOf(CropRect(0, 0, 4033, 3025), CropRect(0, 0, 4655, 3491), CropRect(0, 0, 3263, 2447))) {
            for (stream in listOf(hd, PixelSize(640, 480), PixelSize(720, 1280), PixelSize(2400, 1080))) {
                for (zoom in listOf(1f, 1.3f, 2f, 3.7f, 8f)) streamCropOf(array, zoom, stream)
            }
        }
    }

    @Test
    fun activeArrayOriginDoesNotShiftTheCrop() {
        val offset = CropRect(16, 12, 4000, 3000)
        assertEquals(CropRect(0, 0, 4000, 3000), math.zoomCrop(offset, 1f))
        assertEquals(CropRect(1000, 750, 2000, 1500), math.zoomCrop(offset, 2f))
        assertEquals(CropRect(0, 375, 4000, 2250), streamCropOf(offset, 1f, hd))
    }

    @Test
    fun zoomCropKeepsTheExistingResultForArraysAtTheOrigin() {
        val array = CropRect(0, 0, 4033, 3025)
        assertEquals(array, math.zoomCrop(array, 1f))
        // 4033 / 3 = 1344.33, 3025 / 3 = 1008.33
        assertEquals(CropRect(1344, 1008, 1344, 1008), math.zoomCrop(array, 3f))
        // Halves round up: 2016.5 -> 2017, 1512.5 -> 1513
        assertEquals(CropRect(1008, 756, 2017, 1513), math.zoomCrop(array, 2f))
    }

    @Test
    fun uprightRotationTable() {
        val devices = listOf(Rotation.R0, Rotation.R90, Rotation.R180, Rotation.R270)
        fun row(sensor: Int, facing: Facing) = devices.map { math.uprightRotation(sensor, facing, it).degrees }

        // Device 270 is the usual landscape position: right side at the top.
        assertEquals(listOf(90, 180, 270, 0), row(90, Facing.BACK))
        assertEquals(listOf(270, 0, 90, 180), row(270, Facing.BACK))
        assertEquals(listOf(90, 0, 270, 180), row(90, Facing.FRONT))
        assertEquals(listOf(270, 180, 90, 0), row(270, Facing.FRONT))
        // An external camera does not turn with the phone.
        assertEquals(listOf(0, 0, 0, 0), row(0, Facing.EXTERNAL))
    }

    @Test
    fun deviceOrientationRoundsToTheNearestQuadrant() {
        val expected = mapOf(
            0 to 0, 44 to 0, 45 to 90, 90 to 90, 134 to 90, 135 to 180, 180 to 180,
            224 to 180, 225 to 270, 270 to 270, 314 to 270, 315 to 0, 359 to 0
        )
        for ((degrees, quadrant) in expected) {
            assertEquals("$degrees", quadrant, math.deviceQuadrant(degrees)?.degrees)
        }
        assertNull(math.deviceQuadrant(-1)) // ORIENTATION_UNKNOWN
    }

    @Test
    fun displayRotationCountsAgainstTheDeviceOrientation() {
        assertEquals(listOf(0, 270, 180, 90), (0..3).map { math.deviceQuadrantFromDisplay(it).degrees })
    }

    @Test
    fun fallsBackToTheDisplayWithoutAReading() {
        // Landscape, display ROTATION_90: a back camera at 90 needs no rotation.
        assertEquals(Rotation.R0, StreamRotation().configure(90, Facing.BACK, displayRotation = 1))

        val flat = StreamRotation()
        flat.onDeviceOrientation(270)
        flat.onDeviceOrientation(-1)
        assertEquals(Rotation.R90, flat.configure(90, Facing.BACK, displayRotation = 0))
    }

    @Test
    fun readingWinsOverALockedDisplay() {
        val rotation = StreamRotation()
        rotation.onDeviceOrientation(268)
        assertEquals(Rotation.R0, rotation.configure(90, Facing.BACK, displayRotation = 0))
    }

    @Test
    fun rotationStaysFixedAndATurnIsReportedOnce() {
        val rotation = StreamRotation()
        assertFalse(rotation.onDeviceOrientation(270))
        assertFalse(rotation.onDeviceOrientation(0)) // not configured yet
        assertFalse(rotation.onDeviceOrientation(270))
        assertEquals(Rotation.R0, rotation.configure(90, Facing.BACK, displayRotation = 0))

        assertFalse(rotation.onDeviceOrientation(300)) // same quadrant
        assertFalse(rotation.onDeviceOrientation(-1)) // flat: no evidence of a turn
        assertTrue(rotation.onDeviceOrientation(5))
        assertEquals(Rotation.R0, rotation.configure(90, Facing.BACK, displayRotation = 0))
        assertFalse(rotation.onDeviceOrientation(90))
        assertFalse(rotation.onDeviceOrientation(270))
    }

    @Test
    fun lateFirstReadingThatContradictsTheFallbackIsReported() {
        val rotation = StreamRotation()
        assertEquals(Rotation.R90, rotation.configure(90, Facing.BACK, displayRotation = 0))
        assertTrue(rotation.onDeviceOrientation(270))
    }
}
