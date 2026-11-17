package com.tafftracker.taffcam

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * V1 little-endian packets, shared with the Python phone protocols.
 *
 * YUV timestampNs is Image.timestamp (camera sensor nanoseconds). Its origin is
 * camera-dependent: only SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME permits comparison
 * with Android elapsedRealtimeNanos; UNKNOWN must remain an independent domain.
 * Encoded timestampNs is MediaCodec presentationTimeUs * 1000; codec config uses 0.
 * IMU timestampNs is SensorEvent.timestamp, Android elapsedRealtimeNanos time base.
 * None is a host perf_counter timestamp; cross-device alignment needs measurement.
 */
object PacketCodec {
    const val FRAME_HEADER_SIZE = 56
    const val IMU_HEADER_SIZE = 100
    const val MAX_ENCODED_BYTES = 16 * 1024 * 1024
    const val MAX_YUV_BYTES = 64 * 1024 * 1024
    private val sensorTypes = setOf(1, 2, 4, 9, 10, 11, 14, 15, 16, 20, 28, 35, 37)

    fun validate(packet: YuvFramePacket) {
        dimensions(packet.width, packet.height)
        require(packet.timestampNs >= 0) { "negative camera timestamp" }
        require(packet.width % 2 == 0 && packet.height % 2 == 0) { "I420 dimensions must be even" }
        val expected = packet.width.toLong() * packet.height * 3 / 2
        require(expected <= MAX_YUV_BYTES && expected == packet.payload.size.toLong()) {
            "invalid I420 payload size"
        }
    }

    fun validate(packet: EncodedFramePacket) {
        dimensions(packet.width, packet.height)
        require(packet.timestampNs >= 0) { "negative presentation timestamp" }
        require(packet.codec in 1..3) { "unsupported encoded codec" }
        require(packet.payload.size in 1..MAX_ENCODED_BYTES) { "invalid encoded payload size" }
        require(packet.flags in 0..3) { "unsupported encoded flags" }
    }

    fun validate(packet: ImuSensorPacket) {
        require(packet.timestampNs >= 0) { "negative sensor timestamp" }
        require(packet.sensorType in sensorTypes) { "unsupported sensor type" }
        require(packet.accuracy in -1..3) { "invalid sensor accuracy" }
        require(packet.valuesCount in 1..16 && packet.values.size >= packet.valuesCount) {
            "invalid sensor value count"
        }
        require((0 until packet.valuesCount).all { packet.values[it].isFinite() }) {
            "non-finite sensor value"
        }
    }

    fun yuvHeader(packet: YuvFramePacket): ByteArray {
        validate(packet)
        return frameHeader("TAFFYUV1", packet.sequence, packet.timestampNs, packet.width,
            packet.height, 1, 0, packet.exposureNs, packet.iso, packet.focusDiopters, packet.payload.size)
    }

    fun encodedWireHeader(packet: EncodedFramePacket): ByteArray {
        validate(packet)
        val header = frameHeader("TAFFENC1", packet.sequence, packet.timestampNs, packet.width,
            packet.height, packet.codec, packet.flags, packet.exposureNs, packet.iso,
            packet.focusDiopters, packet.payload.size)
        return buffer(4 + FRAME_HEADER_SIZE).putInt(FRAME_HEADER_SIZE + packet.payload.size)
            .put(header).array()
    }

    fun imuPacket(packet: ImuSensorPacket): ByteArray {
        validate(packet)
        return buffer(IMU_HEADER_SIZE).apply {
            put("TAFFIMU1".toByteArray(Charsets.US_ASCII))
            putShort(1).putShort(IMU_HEADER_SIZE.toShort())
            putLong(packet.sequence).putLong(packet.timestampNs)
            putShort(packet.sensorType.toShort()).putShort(packet.accuracy.toShort())
            putShort(packet.valuesCount.toShort()).putShort(packet.flags.toShort())
            repeat(16) { putFloat(if (it < packet.valuesCount) packet.values[it] else 0f) }
        }.array()
    }

    private fun dimensions(width: Int, height: Int) {
        require(width in 1..65535 && height in 1..65535) { "invalid frame dimensions" }
    }

    private fun buffer(size: Int) = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN)

    private fun frameHeader(magic: String, sequence: Long, timestampNs: Long, width: Int,
        height: Int, format: Int, flags: Int, exposureNs: Long, iso: Int, focus: Float,
        payloadSize: Int): ByteArray = buffer(FRAME_HEADER_SIZE)
        .put(magic.toByteArray(Charsets.US_ASCII))
        .putShort(1).putShort(FRAME_HEADER_SIZE.toShort())
        .putLong(sequence).putLong(timestampNs)
        .putShort(width.toShort()).putShort(height.toShort())
        .putShort(format.toShort()).putShort(flags.toShort())
        .putLong(exposureNs).putInt(iso).putFloat(focus).putInt(payloadSize).array()
}
