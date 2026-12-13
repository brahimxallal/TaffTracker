package com.tafftracker.taffcam.rtc

import kotlin.math.roundToInt

/**
 * Crop and rotation arithmetic behind the `configured` message. Contains zero Android
 * framework imports so it runs directly in host JVM tests.
 */
object StreamGeometryMath {
    /**
     * Centred digital-zoom region for Camera2 `SCALER_CROP_REGION`. That key has (0, 0) at the
     * top left of the active array, so the array's own origin must not be added.
     */
    fun zoomCrop(activeArray: CropRect, ratio: Float): CropRect {
        val width = (activeArray.width / ratio).roundToInt()
        val height = (activeArray.height / ratio).roundToInt()
        return CropRect(
            x = (activeArray.width - width) / 2,
            y = (activeArray.height - height) / 2,
            width = width,
            height = height
        )
    }

    /** The largest centred part of [cropRegion] with the stream's aspect: what Camera2 delivers. */
    fun streamCrop(cropRegion: CropRect, stream: PixelSize): CropRect {
        val width = minOf(cropRegion.width.toLong(), cropRegion.height.toLong() * stream.width / stream.height).toInt()
        val height = minOf(cropRegion.height.toLong(), cropRegion.width.toLong() * stream.height / stream.width).toInt()
        return CropRect(
            x = cropRegion.x + (cropRegion.width - width) / 2,
            y = cropRegion.y + (cropRegion.height - height) / 2,
            width = width,
            height = height
        )
    }

    /** Nearest quadrant of an `OrientationEventListener` angle; null for `ORIENTATION_UNKNOWN` (-1). */
    fun deviceQuadrant(orientationDeg: Int): Rotation? =
        if (orientationDeg < 0) null else Rotation.fromDegrees((orientationDeg + 45) / 90 * 90 % 360)

    /** [displayRotation] is `Surface.ROTATION_*` (0..3), which counts opposite to the device rotation. */
    fun deviceQuadrantFromDisplay(displayRotation: Int): Rotation = Rotation.entries[(4 - displayRotation) % 4]

    /**
     * Clockwise rotation that makes an unrotated sensor picture upright, as documented for
     * `CaptureRequest.JPEG_ORIENTATION`. External cameras do not turn with the phone.
     */
    fun uprightRotation(sensorOrientationDeg: Int, facing: Facing, device: Rotation): Rotation {
        val deviceDeg = when (facing) {
            Facing.BACK -> device.degrees
            Facing.FRONT -> -device.degrees
            Facing.EXTERNAL, Facing.UNKNOWN -> 0
        }
        return Rotation.fromDegrees((sensorOrientationDeg + deviceDeg).mod(360)) ?: Rotation.R0
    }
}

/**
 * Rotation of one stream generation. [configure] fixes it, because geometry may only change with
 * a new `configured`; a later turn of the phone is only reported.
 */
class StreamRotation {
    private var deviceQuadrant: Rotation? = null
    private var configured: Rotation? = null
    private var sensorOrientationDeg = 0
    private var facing = Facing.UNKNOWN
    private var mismatchReported = false

    /** Returns true once, when the phone is first held in a way that contradicts the fixed rotation. */
    @Synchronized
    fun onDeviceOrientation(orientationDeg: Int): Boolean {
        val quadrant = StreamGeometryMath.deviceQuadrant(orientationDeg)
        deviceQuadrant = quadrant
        val fixed = configured
        if (fixed == null || quadrant == null || mismatchReported) return false
        mismatchReported = StreamGeometryMath.uprightRotation(sensorOrientationDeg, facing, quadrant) != fixed
        return mismatchReported
    }

    @Synchronized
    fun configure(sensorOrientationDeg: Int, facing: Facing, displayRotation: Int): Rotation {
        configured?.let { return it }
        this.sensorOrientationDeg = sensorOrientationDeg
        this.facing = facing
        val device = deviceQuadrant ?: StreamGeometryMath.deviceQuadrantFromDisplay(displayRotation)
        return StreamGeometryMath.uprightRotation(sensorOrientationDeg, facing, device).also { configured = it }
    }
}
