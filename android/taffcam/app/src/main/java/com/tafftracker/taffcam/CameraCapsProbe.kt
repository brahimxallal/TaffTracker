package com.tafftracker.taffcam

import android.content.Context
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.os.Build
import com.tafftracker.taffcam.rtc.AvcEncoderInput
import com.tafftracker.taffcam.rtc.AvcEncoderSizeInput
import com.tafftracker.taffcam.rtc.CameraHighSpeedInput
import com.tafftracker.taffcam.rtc.CameraLensInput
import com.tafftracker.taffcam.rtc.CameraSurfaceModeInput
import com.tafftracker.taffcam.rtc.Facing
import com.tafftracker.taffcam.rtc.FpsRange
import com.tafftracker.taffcam.rtc.PhoneCaps
import com.tafftracker.taffcam.rtc.PixelSize
import com.tafftracker.taffcam.rtc.Rotation
import com.tafftracker.taffcam.rtc.RtcCapsBuilder
import com.tafftracker.taffcam.rtc.RtcModePreference
import com.tafftracker.taffcam.rtc.RtcProtocol
import com.tafftracker.taffcam.rtc.SensorTimebase
import java.security.MessageDigest
import java.util.Locale

/**
 * Probes Camera2 lenses and regular AVC MediaCodec encoders on Android API 26–35
 * without hardcoding device models, brands, lens IDs, or encoder names.
 */
object CameraCapsProbe {
    fun probe(
        context: Context,
        preferredLensId: String? = null,
        modePreference: RtcModePreference = RtcModePreference.AUTO
    ): PhoneCaps {
        val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val lenses = probeLenses(cameraManager)
        // Before the size lists are built: those are cut to the protocol limit, which could drop 720p.
        val offeredLenses = RtcCapsBuilder.applyUserChoice(lenses, preferredLensId, modePreference)
        val candidateSizes = collectCandidateSizes(offeredLenses)
        val encoders = probeAvcEncoders(candidateSizes)
        val revision = buildCapabilityRevision(context, lenses, encoders)
        return RtcCapsBuilder.build(
            lenses = offeredLenses,
            encoders = encoders,
            capabilityRevision = revision
        )
    }

    private fun probeLenses(cameraManager: CameraManager): List<CameraLensInput> {
        val cameraIds = try {
            cameraManager.cameraIdList
        } catch (_: Exception) {
            return emptyList()
        }
        val out = mutableListOf<CameraLensInput>()
        for (id in cameraIds) {
            if (id.isNullOrEmpty()) continue
            val chars = try {
                cameraManager.getCameraCharacteristics(id)
            } catch (_: Exception) {
                continue
            }
            val activeRect = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: continue
            if (activeRect.width() <= 0 || activeRect.height() <= 0) continue

            val facing = when (chars.get(CameraCharacteristics.LENS_FACING)) {
                CameraCharacteristics.LENS_FACING_BACK -> Facing.BACK
                CameraCharacteristics.LENS_FACING_FRONT -> Facing.FRONT
                CameraCharacteristics.LENS_FACING_EXTERNAL -> Facing.EXTERNAL
                else -> Facing.UNKNOWN
            }
            val rawOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
            val sensorOrientation = Rotation.fromDegrees(((rawOrientation % 360) + 360) % 360) ?: Rotation.R0

            val physicalSizeMm = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.let { size ->
                val w = size.width.toDouble()
                val h = size.height.toDouble()
                if (w.isFinite() && w > 0.0 && h.isFinite() && h > 0.0) w to h else null
            }
            val pixelArray = chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)?.let { size ->
                if (size.width > 0 && size.height > 0) PixelSize(size.width, size.height) else null
            }
            val focalLengthsMm = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                ?.map { it.toDouble() }
                .orEmpty()
            val maxDigitalZoom = chars.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM)
                ?.toDouble()
            val aeFpsRanges = chars.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                ?.map { FpsRange(it.lower, it.upper) }
                .orEmpty()

            val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            val surfaceModes = if (map != null) {
                try {
                    map.getOutputSizes(MediaCodec::class.java).orEmpty().mapNotNull { size ->
                        if (size.width <= 0 || size.height <= 0) return@mapNotNull null
                        val rawMinDuration = try {
                            map.getOutputMinFrameDuration(MediaCodec::class.java, size)
                        } catch (_: Exception) {
                            0L
                        }
                        CameraSurfaceModeInput(
                            width = size.width,
                            height = size.height,
                            minFrameDurationNs = RtcCapsBuilder.fromRawDuration(rawMinDuration)
                        )
                    }
                } catch (_: Exception) {
                    emptyList()
                }
            } else {
                emptyList()
            }

            val highSpeedModes = if (map != null) {
                try {
                    map.highSpeedVideoSizes.orEmpty().flatMap { size ->
                        if (size.width <= 0 || size.height <= 0) return@flatMap emptyList()
                        val ranges = try {
                            map.getHighSpeedVideoFpsRangesFor(size).orEmpty()
                        } catch (_: IllegalArgumentException) {
                            emptyArray()
                        } catch (_: Exception) {
                            emptyArray()
                        }
                        ranges.map { range ->
                            CameraHighSpeedInput(size.width, size.height, range.lower, range.upper)
                        }
                    }
                } catch (_: Exception) {
                    emptyList()
                }
            } else {
                emptyList()
            }

            val stabModes = chars.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)
            val stabilizationOffSupported = stabModes != null &&
                CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF in stabModes

            val timebase = when (chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)) {
                CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME -> SensorTimebase.REALTIME
                else -> SensorTimebase.UNKNOWN
            }

            out.add(
                CameraLensInput(
                    id = id,
                    facing = facing,
                    activeArray = PixelSize(activeRect.width(), activeRect.height()),
                    sensorOrientation = sensorOrientation,
                    physicalSizeMm = physicalSizeMm,
                    pixelArray = pixelArray,
                    focalLengthsMm = focalLengthsMm,
                    maxDigitalZoom = maxDigitalZoom,
                    aeFpsRanges = aeFpsRanges,
                    surfaceModes = surfaceModes,
                    highSpeedModes = highSpeedModes,
                    stabilizationOffSupported = stabilizationOffSupported,
                    timebase = timebase
                )
            )
        }
        return out
    }

    private fun collectCandidateSizes(lenses: List<CameraLensInput>): List<PixelSize> {
        val sizes = LinkedHashSet<PixelSize>()
        for (lens in lenses) {
            for (mode in lens.surfaceModes) {
                if (mode.width > 0 && mode.height > 0) {
                    sizes.add(PixelSize(mode.width, mode.height))
                }
            }
            for (hs in lens.highSpeedModes) {
                if (hs.width > 0 && hs.height > 0) {
                    sizes.add(PixelSize(hs.width, hs.height))
                }
            }
        }
        return sizes.toList()
    }

    private fun probeAvcEncoders(candidateSizes: List<PixelSize>): List<AvcEncoderInput> {
        val codecInfos = try {
            MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
        } catch (_: Exception) {
            return emptyList()
        }
        val mime = MediaFormat.MIMETYPE_VIDEO_AVC
        val out = mutableListOf<AvcEncoderInput>()
        for (info in codecInfos) {
            if (!info.isEncoder) continue
            if (info.supportedTypes.none { it.equals(mime, ignoreCase = true) }) continue
            val caps = try {
                info.getCapabilitiesForType(mime)
            } catch (_: Exception) {
                continue
            }
            val colorFormats = caps.colorFormats
            if (colorFormats != null && colorFormats.none { it == MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface }) {
                continue
            }
            val videoCaps = caps.videoCapabilities ?: continue
            val bitrateRange = try {
                videoCaps.bitrateRange
            } catch (_: Exception) {
                continue
            }
            val bitrateMin = bitrateRange.lower.toLong().coerceAtLeast(0L)
            val bitrateMax = bitrateRange.upper.toLong().coerceAtLeast(bitrateMin)
            val lowLatency = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                try {
                    caps.isFeatureSupported(MediaCodecInfo.CodecCapabilities.FEATURE_LowLatency)
                } catch (_: Exception) {
                    false
                }
            } else {
                false
            }
            val sizes = mutableListOf<AvcEncoderSizeInput>()
            for (size in candidateSizes) {
                val maxFps = try {
                    val fpsRange = videoCaps.getSupportedFrameRatesFor(size.width, size.height)
                    fpsRange.upper.takeIf { it.isFinite() && it > 0.0 }
                } catch (_: IllegalArgumentException) {
                    continue
                } catch (_: Exception) {
                    continue
                }
                sizes.add(AvcEncoderSizeInput(size.width, size.height, maxFps))
            }
            out.add(
                AvcEncoderInput(
                    name = info.name,
                    hardware = isHardwareEncoderInfo(info),
                    lowLatency = lowLatency,
                    bitrateMinBps = bitrateMin,
                    bitrateMaxBps = bitrateMax,
                    sizes = sizes
                )
            )
        }
        return out
    }

    private fun buildCapabilityRevision(
        context: Context,
        lenses: List<CameraLensInput>,
        encoders: List<AvcEncoderInput>
    ): String {
        val base = RtcCapsBuilder.formatCapabilityRevision(readAppVersionCode(context), Build.VERSION.SDK_INT)
        val digest = try {
            val md = MessageDigest.getInstance("SHA-256")
            md.update(base.toByteArray(Charsets.UTF_8))
            lenses.map { it.id }.sorted().forEach { id ->
                md.update(0)
                md.update(id.toByteArray(Charsets.UTF_8))
            }
            md.update(1)
            encoders.map { it.name }.sorted().forEach { name ->
                md.update(0)
                md.update(name.toByteArray(Charsets.UTF_8))
            }
            md.digest().take(4).joinToString("") { b -> String.format(Locale.ROOT, "%02x", b.toInt() and 0xFF) }
        } catch (_: Exception) {
            ""
        }
        val combined = if (digest.isNotEmpty()) "$base/$digest" else base
        return if (combined.toByteArray(Charsets.UTF_8).size <= RtcProtocol.MAX_NAME_BYTES) {
            combined
        } else {
            base
        }
    }

    private fun readAppVersionCode(context: Context): Long {
        return try {
            val pkgInfo = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                context.packageManager.getPackageInfo(
                    context.packageName,
                    PackageManager.PackageInfoFlags.of(0L)
                )
            } else {
                @Suppress("DEPRECATION")
                context.packageManager.getPackageInfo(context.packageName, 0)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                pkgInfo.longVersionCode
            } else {
                @Suppress("DEPRECATION")
                pkgInfo.versionCode.toLong()
            }
        } catch (_: Exception) {
            0L
        }
    }
}
