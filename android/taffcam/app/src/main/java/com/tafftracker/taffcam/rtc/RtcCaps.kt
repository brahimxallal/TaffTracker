package com.tafftracker.taffcam.rtc

data class CameraSurfaceModeInput(
    val width: Int,
    val height: Int,
    val minFrameDurationNs: Long?
)

data class CameraHighSpeedInput(
    val width: Int,
    val height: Int,
    val fpsMin: Int,
    val fpsMax: Int
)

data class CameraLensInput(
    val id: String,
    val facing: Facing,
    val activeArray: PixelSize,
    val sensorOrientation: Rotation,
    val physicalSizeMm: Pair<Double, Double>? = null,
    val pixelArray: PixelSize? = null,
    val focalLengthsMm: List<Double> = emptyList(),
    val maxDigitalZoom: Double? = null,
    val aeFpsRanges: List<FpsRange> = emptyList(),
    val surfaceModes: List<CameraSurfaceModeInput> = emptyList(),
    val highSpeedModes: List<CameraHighSpeedInput> = emptyList(),
    val stabilizationOffSupported: Boolean = false,
    val timebase: SensorTimebase = SensorTimebase.UNKNOWN
)

data class AvcEncoderSizeInput(
    val width: Int,
    val height: Int,
    val maxFps: Double?
)

data class AvcEncoderInput(
    val name: String,
    val hardware: Boolean,
    val lowLatency: Boolean,
    val bitrateMinBps: Long,
    val bitrateMaxBps: Long,
    val sizes: List<AvcEncoderSizeInput>
)

data class IntersectedMode(
    val lensId: String,
    val size: PixelSize,
    val fps: Int,
    val encoderName: String,
    val hardwareEncoder: Boolean,
    val cameraMaxFps: Double?,
    val encoderMaxFps: Double,
    val aeKnown: Boolean
) {
    /** True only when both Camera2 min frame duration and AE FPS ranges are known. */
    val rateKnown: Boolean
        get() = cameraMaxFps != null && aeKnown
}

/**
 * Pure capability report builder and mode-intersection helper.
 * Camera IDs and encoder names are opaque strings; zero vendor/model branching.
 */
object RtcCapsBuilder {
    const val DEFAULT_RATE_TOLERANCE: Double = 0.01
    private val DEFAULT_CANDIDATE_FPS = listOf(60, 30, 24, 15)

    fun formatCapabilityRevision(appVersionCode: Long, osSdkInt: Int): String =
        "app-$appVersionCode/os-$osSdkInt"

    /** Zero, negative, or missing Camera2 minimum frame durations represent unknown rate. */
    fun fromRawDuration(minFrameDurationNs: Long?): Long? =
        minFrameDurationNs?.takeIf { it > 0L }

    fun build(
        lenses: List<CameraLensInput>,
        encoders: List<AvcEncoderInput>,
        capabilityRevision: String
    ): PhoneCaps {
        require(capabilityRevision.isNotEmpty() && capabilityRevision.toByteArray(Charsets.UTF_8).size <= RtcProtocol.MAX_NAME_BYTES) {
            "invalid capability_revision length"
        }
        val normalizedLenses = lenses
            .filter { it.id.isNotEmpty() && it.activeArray.width > 0 && it.activeArray.height > 0 }
            .distinctBy { it.id }
            .take(RtcProtocol.MAX_LIST_LEN)
            .map(::normalizeLens)

        val normalizedEncoders = encoders
            .filter { it.name.isNotEmpty() && it.bitrateMinBps >= 0L && it.bitrateMaxBps >= it.bitrateMinBps }
            .distinctBy { it.name }
            .sortedByDescending { it.hardware }
            .take(RtcProtocol.MAX_LIST_LEN)
            .map(::normalizeEncoder)

        return PhoneCaps(
            lenses = normalizedLenses,
            encoders = normalizedEncoders,
            capabilityRevision = capabilityRevision
        )
    }

    /**
     * Narrows the offer to what the user picked on the phone. A chosen lens that no longer exists
     * is ignored, and lenses without 1280x720 keep all their sizes. The defaults change nothing.
     */
    fun applyUserChoice(
        lenses: List<CameraLensInput>,
        preferredLensId: String?,
        modePreference: RtcModePreference
    ): List<CameraLensInput> {
        val offered = lenses.filter { it.id == preferredLensId }.ifEmpty { lenses }
        if (modePreference != RtcModePreference.PREFER_720P) return offered
        return offered.map { lens ->
            val modes720p = lens.surfaceModes.filter { it.width == 1280 && it.height == 720 }
            if (modes720p.isEmpty()) {
                lens
            } else {
                lens.copy(
                    surfaceModes = modes720p,
                    highSpeedModes = lens.highSpeedModes.filter { it.width == 1280 && it.height == 720 }
                )
            }
        }
    }

    /**
     * Intersects a lens's Camera2 surface sizes & min frame durations, AE FPS ranges,
     * and AVC encoder size/rate limits. Hardware encoders are preferred over software.
     * Unknown camera durations (`null`) or empty AE ranges remain candidates marked unknown.
     */
    fun intersectModes(
        lens: LensCaps,
        encoders: List<EncoderCaps>,
        candidateFps: List<Int> = DEFAULT_CANDIDATE_FPS,
        rateTolerance: Double = DEFAULT_RATE_TOLERANCE
    ): List<IntersectedMode> {
        val aeKnown = lens.aeFpsRanges.isNotEmpty()
        val hwEncoders = encoders.filter { it.hardware }
        val swEncoders = encoders.filter { !it.hardware }
        val out = mutableListOf<IntersectedMode>()

        for (mode in lens.modes) {
            val cameraMaxFps = mode.minFrameDurationNs?.takeIf { it > 0L }?.let { 1_000_000_000.0 / it.toDouble() }
            for (fps in candidateFps) {
                if (fps <= 0) continue
                if (cameraMaxFps != null && fps.toDouble() > cameraMaxFps * (1.0 + rateTolerance)) {
                    continue
                }
                if (aeKnown && lens.aeFpsRanges.none { fps in it.min..it.max }) {
                    continue
                }
                val match = findEncoder(hwEncoders, mode.size, fps, rateTolerance)
                    ?: findEncoder(swEncoders, mode.size, fps, rateTolerance)
                    ?: continue
                out.add(
                    IntersectedMode(
                        lensId = lens.id,
                        size = mode.size,
                        fps = fps,
                        encoderName = match.first.name,
                        hardwareEncoder = match.first.hardware,
                        cameraMaxFps = cameraMaxFps,
                        encoderMaxFps = match.second,
                        aeKnown = aeKnown
                    )
                )
            }
        }
        return out
    }

    private fun normalizeLens(input: CameraLensInput): LensCaps {
        val physical = input.physicalSizeMm?.takeIf {
            it.first.isFinite() && it.first > 0.0 && it.second.isFinite() && it.second > 0.0
        }
        val pixelArray = input.pixelArray?.takeIf { it.width > 0 && it.height > 0 }
        val focal = input.focalLengthsMm
            .filter { it.isFinite() && it > 0.0 }
            .distinct()
            .take(RtcProtocol.MAX_LIST_LEN)
        val maxZoom = input.maxDigitalZoom?.takeIf { it.isFinite() && it >= 1.0 }
        val aeRanges = input.aeFpsRanges
            .filter { it.min > 0 && it.max >= it.min }
            .distinct()
            .sortedWith(compareBy<FpsRange> { it.min }.thenBy { it.max })
            .take(RtcProtocol.MAX_LIST_LEN)
        val modes = input.surfaceModes
            .filter { it.width > 0 && it.height > 0 }
            .map { ModeCaps(PixelSize(it.width, it.height), fromRawDuration(it.minFrameDurationNs)) }
            .distinctBy { it.size }
            .take(RtcProtocol.MAX_LIST_LEN)
        val highSpeed = input.highSpeedModes
            .filter { it.width > 0 && it.height > 0 && it.fpsMin > 0 && it.fpsMax >= it.fpsMin }
            .map { HighSpeedMode(PixelSize(it.width, it.height), FpsRange(it.fpsMin, it.fpsMax)) }
            .distinct()
            .take(RtcProtocol.MAX_LIST_LEN)

        return LensCaps(
            id = input.id,
            facing = input.facing,
            activeArray = input.activeArray,
            sensorOrientation = input.sensorOrientation,
            physicalSizeMm = physical,
            pixelArray = pixelArray,
            focalLengthsMm = focal,
            maxDigitalZoom = maxZoom,
            aeFpsRanges = aeRanges,
            modes = modes,
            highSpeed = highSpeed,
            stabilizationOffSupported = input.stabilizationOffSupported,
            timebase = input.timebase
        )
    }

    private fun normalizeEncoder(input: AvcEncoderInput): EncoderCaps {
        val sizes = input.sizes
            .filter { it.width > 0 && it.height > 0 }
            .map { s ->
                val validFps = s.maxFps?.takeIf { it.isFinite() && it > 0.0 }
                EncoderSizeCaps(PixelSize(s.width, s.height), validFps)
            }
            .distinctBy { it.size }
            .take(RtcProtocol.MAX_LIST_LEN)
        return EncoderCaps(
            name = input.name,
            hardware = input.hardware,
            lowLatency = input.lowLatency,
            bitrateMinBps = input.bitrateMinBps,
            bitrateMaxBps = input.bitrateMaxBps,
            sizes = sizes
        )
    }

    private fun findEncoder(
        encoders: List<EncoderCaps>,
        size: PixelSize,
        fps: Int,
        rateTolerance: Double
    ): Pair<EncoderCaps, Double>? {
        for (enc in encoders) {
            val maxFps = enc.sizes.firstOrNull { it.size == size }?.maxFps ?: continue
            if (maxFps.isFinite() && maxFps > 0.0 && fps.toDouble() <= maxFps * (1.0 + rateTolerance)) {
                return enc to maxFps
            }
        }
        return null
    }
}
