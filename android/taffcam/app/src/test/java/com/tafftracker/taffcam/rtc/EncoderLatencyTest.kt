package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertEquals
import org.junit.Test

class EncoderLatencyTest {
    @Test
    fun omxEncodersGetTheSmallestValueThatAndroidPassesOn() {
        assertEquals(1, rtcEncoderLatencyFrames("OMX.vendor.video.encoder.avc"))
        assertEquals(1, rtcEncoderLatencyFrames("OMX.google.h264.encoder"))
    }

    @Test
    fun everyOtherEncoderGetsNoDelay() {
        assertEquals(0, rtcEncoderLatencyFrames("c2.vendor.avc.encoder"))
        assertEquals(0, rtcEncoderLatencyFrames("c2.android.avc.encoder"))
        assertEquals(0, rtcEncoderLatencyFrames("vendor.omx.encoder"))
    }

    @Test
    fun reportSaysWhetherTheEncoderAnswered() {
        assertEquals("encoder latency: asked 1, reported 1 frame(s)", encoderLatencyReport(1, 1))
        assertEquals("encoder latency: asked 0, reported 3 frame(s)", encoderLatencyReport(0, 3))
        assertEquals("encoder latency: asked 1, not reported", encoderLatencyReport(1, null))
    }
}
