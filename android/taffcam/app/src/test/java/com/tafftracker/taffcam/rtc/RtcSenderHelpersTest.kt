package com.tafftracker.taffcam.rtc

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RtcSenderHelpersTest {

    @Test
    fun geometryIdMatchesRustFnv1a64FormulaAndDistinguishesOrientation() {
        val base = StreamGeometryId.compute(
            lensId = "cam-a",
            crop = CropRect(0, 0, 4000, 3000),
            size = PixelSize(1280, 960),
            rotation = Rotation.R0,
            mirrored = false,
            streamOrientation = StreamOrientation.UPRIGHT
        )
        val sensor = StreamGeometryId.compute(
            lensId = "cam-a",
            crop = CropRect(0, 0, 4000, 3000),
            size = PixelSize(1280, 960),
            rotation = Rotation.R0,
            mirrored = false,
            streamOrientation = StreamOrientation.SENSOR
        )
        val flipped = StreamGeometryId.compute(
            lensId = "cam-a",
            crop = CropRect(0, 0, 4000, 3000),
            size = PixelSize(1280, 960),
            rotation = Rotation.R0,
            mirrored = true,
            streamOrientation = StreamOrientation.UPRIGHT
        )
        // Compute independent reference directly from geometry.rs byte layout.
        var ref = 0xcbf2_9ce4_8422_2325uL
        val prime = 0x0000_0100_0000_01b3uL
        val bytes = byteArrayOf(
            'c'.code.toByte(), 'a'.code.toByte(), 'm'.code.toByte(), '-'.code.toByte(), 'a'.code.toByte(),
            0xFF.toByte(),
            0, 0, 0, 0,
            0, 0, 0, 0,
            0xA0.toByte(), 0x0F, 0, 0,
            0xB8.toByte(), 0x0B, 0, 0,
            0x00, 0x05, 0, 0,
            0xC0.toByte(), 0x03, 0, 0,
            0, 0,
            0,
            0
        )
        for (b in bytes) {
            ref = (ref xor (b.toULong() and 0xFFuL)) * prime
        }
        assertEquals(ref, base)
        assertNotEquals(base, sensor)
        assertNotEquals(base, flipped)
    }

    @Test
    fun annexBFormatterConvertsAvccAndPrependsParameterSetsOnIdr() {
        val sps = byteArrayOf(0x67, 0x42, 0x00, 0x1F)
        val pps = byteArrayOf(0x68, 0xCE.toByte(), 0x3C, 0x80.toByte())
        val idr = byteArrayOf(0x65, 0x88.toByte(), 0x84.toByte())

        // 4-byte length-prefixed IDR without inline SPS/PPS.
        val avcc = byteArrayOf(0, 0, 0, 3, 0x65, 0x88.toByte(), 0x84.toByte())
        val pic = QueuedPicture(
            ptsNs = 1_000_000L,
            data = avcc,
            framing = H264Framing.LENGTH_PREFIXED,
            isIdr = true,
            hasInlineParameterSets = false,
            sps = sps,
            pps = pps
        )
        val out = AnnexBFormatter.format(pic)
        assertNotNull(out)
        val expected = byteArrayOf(
            0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1F,
            0, 0, 0, 1, 0x68, 0xCE.toByte(), 0x3C, 0x80.toByte(),
            0, 0, 0, 1, 0x65, 0x88.toByte(), 0x84.toByte()
        )
        assertArrayEquals(expected, out)

        // IDR missing cached SPS/PPS must return null rather than emitting undecodable frame.
        val missingPs = pic.copy(sps = null)
        assertNull(AnnexBFormatter.format(missingPs))

        // Already Annex B with inline parameter sets passes through unchanged.
        val inline = QueuedPicture(
            ptsNs = 2_000_000L,
            data = expected,
            framing = H264Framing.ANNEX_B,
            isIdr = true,
            hasInlineParameterSets = true,
            sps = sps,
            pps = pps
        )
        assertArrayEquals(expected, AnnexBFormatter.format(inline))

        // Non-IDR P-frame does not prepend parameter sets.
        val pFrame = byteArrayOf(0, 0, 0, 1, 0x41, 0x9A.toByte())
        val pPic = QueuedPicture(
            ptsNs = 3_000_000L,
            data = pFrame,
            framing = H264Framing.ANNEX_B,
            isIdr = false,
            hasInlineParameterSets = false,
            sps = sps,
            pps = pps
        )
        assertArrayEquals(pFrame, AnnexBFormatter.format(pPic))
        assertEquals(true, idr.isNotEmpty())
    }

    @Test
    fun localIceFilterAllowsOnlyDirectHostUdpIpv4() {
        assertTrue(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 2122252543 192.168.1.25 50000 typ host"))
        assertTrue(LocalIceFilter.isAllowedHostUdpIpv4("a=candidate:2 1 UDP 2122252543 10.0.0.5 12345 typ host generation 0"))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 tcp 1518280447 192.168.1.25 50000 typ host tcptype passive"))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 1686052607 203.0.113.5 50000 typ srflx raddr 192.168.1.25 rport 50000"))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 41885439 203.0.113.5 50000 typ relay"))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 2122252543 fe80::1 50000 typ host"))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 2122252543 127.0.0.1 50000 typ host"))
        assertTrue(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 2122252543 127.0.0.1 50000 typ host", allowLoopback = true))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 2122252543 0.0.0.0 50000 typ host"))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 2122252543 224.0.0.1 50000 typ host"))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 2122252543 192.168.1.25 0 typ host"))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1 1 udp 2122252543 local.local 50000 typ host"))
    }

    /** libnice takes the original line apart at single spaces, so the filter must not read it differently. */
    @Test
    fun localIceFilterRefusesWhatLibniceWouldReadDifferently() {
        val good = "candidate:1 1 udp 2122252543 192.168.1.25 50000 typ host"
        for (generation in listOf(" generation 0", " ")) assertTrue(LocalIceFilter.isAllowedHostUdpIpv4(good + generation))

        // With the tabs taken for separators the address is 192.168.1.25; libnice sees 203.0.113.5.
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("candidate:1\t1\tudp\t1\t192.168.1.25\t50000\ttyp\thost 1 udp 2122252543 203.0.113.5 50000 typ host"))
        for (c in "\t\n\r\u000b\u0000\u007f\u0085\u00a0\u2003\u2028") {
            assertFalse(LocalIceFilter.isAllowedHostUdpIpv4(good.replaceFirst(' ', c)))
            assertFalse(LocalIceFilter.isAllowedHostUdpIpv4(good + c))
            assertFalse(LocalIceFilter.isAllowedHostUdpIpv4("$good generation${c}0"))
        }
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4(good.replaceFirst(" ", "  ")))
        assertFalse(LocalIceFilter.isAllowedHostUdpIpv4(good.replace("candidate:", "candidate: ")))
    }

    @Test
    fun peerCertificateMustHaveTheFingerprintOfTheAnswer() {
        val line = "a=fingerprint:sha-256 $FINGERPRINT"
        // Media level, session level, both, and any letter case.
        assertTrue(PeerCertificate.isAnnounced("v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n$line\r\na=mid:0\r\n", CERTIFICATE))
        assertTrue(PeerCertificate.isAnnounced("v=0\n$line\nm=video 9 UDP/TLS/RTP/SAVPF 96\n", CERTIFICATE))
        assertTrue(PeerCertificate.isAnnounced("$line\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n${line.lowercase()}", CERTIFICATE))
        assertTrue(PeerCertificate.isAnnounced("a=fingerprint:SHA-256 $FINGERPRINT", CERTIFICATE))
        // Another algorithm next to it says nothing about this one.
        assertTrue(PeerCertificate.isAnnounced("a=fingerprint:sha-1 00:11\r\n$line", CERTIFICATE))

        val other = (if (FINGERPRINT.startsWith("11")) "22" else "11") + FINGERPRINT.drop(2)
        assertFalse(PeerCertificate.isAnnounced("a=fingerprint:sha-256 $other", CERTIFICATE))
        // Contradictory: which one webrtcbin or an attacker would mean is not ours to guess.
        assertFalse(PeerCertificate.isAnnounced("$line\r\na=fingerprint:sha-256 $other", CERTIFICATE))
        assertFalse(PeerCertificate.isAnnounced("$line\r\na=fingerprint:sha-256 ", CERTIFICATE))
        // Missing or malformed.
        assertFalse(PeerCertificate.isAnnounced("", CERTIFICATE))
        assertFalse(PeerCertificate.isAnnounced("v=0\r\na=fingerprint:sha-1 00:11", CERTIFICATE))
        assertFalse(PeerCertificate.isAnnounced(line.dropLast(3), CERTIFICATE))
        assertFalse(PeerCertificate.isAnnounced("$line:00", CERTIFICATE))
        assertFalse(PeerCertificate.isAnnounced(line.replace(":", ""), CERTIFICATE))
    }

    @Test
    fun peerWithoutAReadableCertificateIsRefused() {
        val answer = "a=fingerprint:sha-256 $FINGERPRINT"
        val body = CERTIFICATE.lines()
        assertTrue(PeerCertificate.isAnnounced(answer, CERTIFICATE.replace("\n", "\r\n")))
        assertFalse(PeerCertificate.isAnnounced(answer, ""))
        assertFalse(PeerCertificate.isAnnounced(answer, "no certificate"))
        assertFalse(PeerCertificate.isAnnounced(answer, body.first() + "\n" + body.last()))
        assertFalse(PeerCertificate.isAnnounced(answer, body.dropLast(1).joinToString("\n")))
        assertFalse(PeerCertificate.isAnnounced(answer, (body.take(1) + "A" + body.drop(1)).joinToString("\n")))
        assertFalse(PeerCertificate.isAnnounced(answer, (body.take(1) + body.drop(2)).joinToString("\n")))
    }

    @Test
    fun statusSnapshotRedactsIpAddressesFromReason() {
        val snap = RtcStatusSnapshot(
            state = "error",
            paired = true,
            lastReason = "connect failed to 192.168.1.99:9443"
        )
        val text = snap.formatSummary()
        assertFalse(text.contains("192.168.1.99"))
        assertTrue(text.contains("[redacted-ip]"))
    }

    private companion object {
        /** A throwaway certificate whose key was never stored, and what `openssl x509 -fingerprint -sha256` says of it. */
        const val FINGERPRINT = "4A:0C:10:89:02:AE:51:99:AD:51:40:BD:54:54:81:DE:" +
            "C7:FE:B1:5D:F4:BB:2A:F2:C0:E4:33:1E:35:C1:3D:C5"
        val CERTIFICATE = """
            -----BEGIN CERTIFICATE-----
            MIIBcjCCARmgAwIBAgIUF50T/vh+YzC8L6Uen12bpmfsLyMwCgYIKoZIzj0EAwIw
            DzENMAsGA1UEAwwEdGVzdDAeFw0yNjEyMjIxMDA3MjlaFw0zNjEyMTkxMDA3Mjla
            MA8xDTALBgNVBAMMBHRlc3QwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAATLWbsC
            oiWhmkD5OePE/qJ/rEZI9NGZwOtX+95usnyGVN8MGiJSOvzT3VLY5TX2wfQKCaYg
            Qk5mY2aNv7sOVIJfo1MwUTAdBgNVHQ4EFgQUywvSZexUULYQ6tdKelVCLQDT8Jow
            HwYDVR0jBBgwFoAUywvSZexUULYQ6tdKelVCLQDT8JowDwYDVR0TAQH/BAUwAwEB
            /zAKBggqhkjOPQQDAgNHADBEAiBElPgNWBHsqE0tLu3VmjsczUzaM5AUIdv4ydDj
            aNi0WQIgIiJ5tP+HMw9b2B0DZaKiFkaOHqfiDgxziFnYxYar3Hs=
            -----END CERTIFICATE-----
        """.trimIndent()
    }
}
