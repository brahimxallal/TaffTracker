package com.tafftracker.taffcam.rtc

/**
 * `MediaFormat.KEY_LATENCY` for the encoder with this canonical name. Android's OMX path passes on
 * only values above 0, so 1 is the smallest one with an effect there. Codec2 takes 0 as "no delay".
 */
fun rtcEncoderLatencyFrames(canonicalName: String): Int = if (canonicalName.startsWith("OMX.")) 1 else 0

fun encoderLatencyReport(asked: Int, reported: Int?): String =
    "encoder latency: asked $asked, " + if (reported == null) "not reported" else "reported $reported frame(s)"
