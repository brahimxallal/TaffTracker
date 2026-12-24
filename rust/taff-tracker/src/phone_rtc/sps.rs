//! Rewrites the picture-reorder limits an H.264 stream declares, so the decoder shows every
//! picture as soon as it is decoded.
//!
//! The phone sends no B-frames, so nothing ever needs reordering. `nvh264dec` (GStreamer 1.28.9)
//! still keeps one picture back when the stream declares room for its reference pictures only
//! (`max_dec_frame_buffering == max_num_ref_frames`), and several when a stream with picture order
//! count type 0 declares nothing. No decoder property avoids it. Declaring "no reordering, one
//! picture more than the references" does. WebRTC rewrites the same field for the same reason.

/// Returns the Annex B access unit with that declaration in every SPS, or `None` when the unit has
/// no SPS, already declares it, or carries one this parser cannot follow (it is then left alone).
pub fn without_reorder_delay(au: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut copied = 0;
    let mut at = next_start_code(au, 0)?;
    loop {
        let nal = at + 3;
        let Some(kind) = au.get(nal).map(|header| header & 0x1f) else { break };
        // Parameter sets come before the picture's slices.
        if (1..=5).contains(&kind) {
            break;
        }
        let next = next_start_code(au, nal);
        if kind == 7 {
            // Zero bytes before the next start code are padding or part of it, not of the SPS.
            let mut end = next.unwrap_or(au.len());
            while end > nal && au[end - 1] == 0 {
                end -= 1;
            }
            if let Some(rbsp) = rewrite(&unescape(&au[nal + 1..end])) {
                out.extend_from_slice(&au[copied..=nal]);
                escape_into(&rbsp, &mut out);
                copied = end;
            }
        }
        match next {
            Some(next) => at = next,
            None => break,
        }
    }
    if copied == 0 {
        return None;
    }
    out.extend_from_slice(&au[copied..]);
    Some(out)
}

/// Index of the next `00 00 01` at or after `from`.
fn next_start_code(data: &[u8], from: usize) -> Option<usize> {
    data.get(from..)?.windows(3).position(|w| w == [0, 0, 1]).map(|i| from + i)
}

/// `seq_parameter_set_data()` (H.264 7.3.2.1.1) without its NAL header byte.
fn rewrite(sps: &[u8]) -> Option<Vec<u8>> {
    let mut r = Bits { data: sps, at: 0 };
    let profile = r.u(8)?;
    r.u(16)?; // constraint flags, level
    r.ue()?; // seq_parameter_set_id
    if [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135].contains(&profile) {
        let chroma = r.ue()?;
        if chroma == 3 {
            r.u(1)?;
        }
        r.ue()?;
        r.ue()?;
        r.u(1)?;
        if r.u(1)? == 1 {
            for i in 0..if chroma == 3 { 12 } else { 8 } {
                if r.u(1)? == 1 {
                    r.skip_scaling_list(if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    r.ue()?; // log2_max_frame_num_minus4
    match r.ue()? {
        0 => {
            r.ue()?;
        }
        1 => {
            r.u(1)?;
            r.ue()?;
            r.ue()?;
            for _ in 0..r.ue()?.min(256) {
                r.ue()?;
            }
        }
        _ => {}
    }
    let references = r.ue()?;
    r.u(1)?;
    r.ue()?; // width
    r.ue()?; // height
    if r.u(1)? == 0 {
        r.u(1)?;
    }
    r.u(1)?;
    if r.u(1)? == 1 {
        for _ in 0..4 {
            r.ue()?;
        }
    }
    // The buffer may hold 16 pictures at most.
    let room = (references + 1).min(16);
    let vui_at = r.at;
    let mut w = Writer::default();
    if r.u(1)? == 0 {
        w.copy(sps, vui_at);
        // vui_parameters_present, then eight absent sections up to bitstream_restriction_flag.
        w.u(0b1_0000_0000, 9);
        w.restriction(None, room);
        return Some(w.finish());
    }
    if r.u(1)? == 1 && r.u(8)? == 255 {
        r.u(32)?;
    }
    if r.u(1)? == 1 {
        r.u(1)?;
    }
    if r.u(1)? == 1 {
        r.u(4)?;
        if r.u(1)? == 1 {
            r.u(24)?;
        }
    }
    if r.u(1)? == 1 {
        r.ue()?;
        r.ue()?;
    }
    if r.u(1)? == 1 {
        r.u(32)?;
        r.u(32)?;
        r.u(1)?;
    }
    let nal_hrd = r.skip_hrd()?;
    let vcl_hrd = r.skip_hrd()?;
    if nal_hrd || vcl_hrd {
        r.u(1)?;
    }
    r.u(1)?;
    let restriction_at = r.at;
    let limits = if r.u(1)? == 1 {
        let limits = [r.u(1)?, r.ue()?, r.ue()?, r.ue()?, r.ue()?];
        let (reorder, buffering) = (r.ue()?, r.ue()?);
        if reorder == 0 && buffering >= room {
            return None;
        }
        Some(limits)
    } else {
        None
    };
    w.copy(sps, restriction_at);
    w.restriction(limits, room);
    Some(w.finish())
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn u(&mut self, count: usize) -> Option<u32> {
        let mut value = 0;
        for _ in 0..count {
            let byte = *self.data.get(self.at / 8)?;
            value = value << 1 | u32::from(byte >> (7 - self.at % 8) & 1);
            self.at += 1;
        }
        Some(value)
    }

    /// Exp-Golomb value. The signed form uses the same bits, so this skips both.
    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.u(1)? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some((1 << zeros) - 1 + self.u(zeros)?)
    }

    fn skip_scaling_list(&mut self, size: usize) -> Option<()> {
        let (mut last, mut next) = (8, 8);
        for _ in 0..size {
            if next != 0 {
                let code = i64::from(self.ue()?);
                let delta = if code % 2 == 1 { (code + 1) / 2 } else { -(code / 2) };
                next = (last + delta).rem_euclid(256);
            }
            if next != 0 {
                last = next;
            }
        }
        Some(())
    }

    /// Skips an optional `hrd_parameters()` and tells whether it was there.
    fn skip_hrd(&mut self) -> Option<bool> {
        if self.u(1)? == 0 {
            return Some(false);
        }
        let schedules = self.ue()?.min(31) + 1;
        self.u(8)?;
        for _ in 0..schedules {
            self.ue()?;
            self.ue()?;
            self.u(1)?;
        }
        self.u(20)?;
        Some(true)
    }
}

#[derive(Default)]
struct Writer {
    data: Vec<u8>,
    bits: usize,
}

impl Writer {
    fn u(&mut self, value: u32, count: usize) {
        for i in (0..count).rev() {
            if self.bits % 8 == 0 {
                self.data.push(0);
            }
            let bit = (value >> i & 1) as u8;
            *self.data.last_mut().expect("a byte was just pushed") |= bit << (7 - self.bits % 8);
            self.bits += 1;
        }
    }

    fn ue(&mut self, value: u32) {
        let length = 32 - (value + 1).leading_zeros() as usize;
        self.u(0, length - 1);
        self.u(value + 1, length);
    }

    fn copy(&mut self, from: &[u8], bits: usize) {
        let mut r = Bits { data: from, at: 0 };
        for _ in 0..bits {
            self.u(r.u(1).expect("these bits were parsed before"), 1);
        }
    }

    /// `bitstream_restriction_flag` and its section: limits kept from the stream (or the values the
    /// standard infers when absent), then no reordering and `room` pictures of buffer.
    fn restriction(&mut self, limits: Option<[u32; 5]>, room: u32) {
        let [over_boundaries, limits @ ..] = limits.unwrap_or([1, 2, 1, 16, 16]);
        self.u(1, 1);
        self.u(over_boundaries, 1);
        for value in limits.into_iter().chain([0, room]) {
            self.ue(value);
        }
    }

    /// Adds the stop bit; the last byte is zero-filled.
    fn finish(mut self) -> Vec<u8> {
        self.u(1, 1);
        self.data
    }
}

/// Removes the emulation-prevention byte of every `00 00 03`.
fn unescape(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0;
    for &byte in data {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
    out
}

fn escape_into(data: &[u8], out: &mut Vec<u8>) {
    let mut zeros = 0;
    for &byte in data {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    /// Annex B unit: access unit delimiter, SPS, PPS, IDR slice.
    fn unit(sps: &[u8]) -> Vec<u8> {
        let before = [0, 0, 0, 1, 9, 0x10, 0, 0, 0, 1];
        let after = [0, 0, 0, 1, 0x68, 0xeb, 0xe3, 0xcb, 0, 0, 1, 0x65, 0x88, 0x84, 0, 0];
        [&before[..], sps, &after[..]].concat()
    }

    fn sps_of(au: &[u8]) -> Vec<u8> {
        let start = next_start_code(au, next_start_code(au, 0).unwrap() + 3).unwrap() + 3;
        let mut end = next_start_code(au, start).unwrap();
        while au[end - 1] == 0 {
            end -= 1;
        }
        au[start..end].to_vec()
    }

    // 1280x720 streams made with GStreamer 1.28.9: x264enc, nvh264enc and mfh264enc.
    const BASELINE: &str = "6742c01fda014016ec05a808080a000003000200000300791e306540";
    const HIGH: &str = "6764001facb402802dd80b50101014000003000400000300f23c60ca80";
    const HIGH_NO_VUI: &str = "6764001facb402802dc8";
    const HIGH_POC0: &str = "6764001facec05005bb016a0202028000003000800000301e478c189c0";
    const NVENC: &str = "6764001fac2b200a00b7602d4040405000003e80000ea60840";
    const MEDIA_FOUNDATION: &str = "6764001fac2b602802dd8088000003000800000301e06d044237";

    #[test]
    fn every_encoder_ends_up_declaring_no_reordering_and_one_spare_picture() {
        for sps in [BASELINE, HIGH, HIGH_NO_VUI, HIGH_POC0, NVENC, MEDIA_FOUNDATION] {
            let au = unit(&hex(sps));
            let new = without_reorder_delay(&au).unwrap_or_else(|| panic!("{sps} was left alone"));
            // Declared as wanted now, so a second pass changes nothing.
            assert_eq!(without_reorder_delay(&new), None, "{sps}");
            // Everything around the SPS is untouched.
            let (old_sps, new_sps) = (sps_of(&au), sps_of(&new));
            assert_eq!(old_sps, hex(sps));
            let tail = |au: &[u8], sps: &[u8]| au[10 + sps.len()..].to_vec();
            assert_eq!(au[..10], new[..10]);
            assert_eq!(tail(&au, &old_sps), tail(&new, &new_sps));
            assert_eq!(old_sps[..8], new_sps[..8], "profile, level and picture size stay");
        }
    }

    #[test]
    fn units_without_a_change_to_make_are_left_alone() {
        assert_eq!(without_reorder_delay(&[]), None);
        assert_eq!(without_reorder_delay(&[0, 0, 0, 1]), None);
        assert_eq!(without_reorder_delay(&[0, 0, 0, 1, 0x41, 0x9a, 0x02]), None);
        // An SPS-like pattern after the first slice is picture data.
        let mut late = vec![0, 0, 1, 0x65, 0x88, 0, 0, 1];
        late.extend(hex(HIGH));
        assert_eq!(without_reorder_delay(&late), None);
    }

    #[test]
    fn a_start_code_at_the_end_does_not_undo_the_rewrite() {
        let mut au = unit(&hex(HIGH));
        au.truncate(10 + hex(HIGH).len());
        let without_tail = without_reorder_delay(&au).unwrap();
        au.extend([0, 0, 1]);
        assert_eq!(without_reorder_delay(&au), Some([&without_tail[..], &[0, 0, 1]].concat()));
    }

    #[test]
    fn damaged_parameter_sets_never_panic() {
        for sps in [BASELINE, HIGH, HIGH_NO_VUI, HIGH_POC0, NVENC, MEDIA_FOUNDATION] {
            let sps = hex(sps);
            for cut in 0..sps.len() {
                let _ = without_reorder_delay(&unit(&sps[..cut]));
            }
            for bit in 0..sps.len() * 8 {
                let mut flipped = sps.clone();
                flipped[bit / 8] ^= 0x80 >> (bit % 8);
                let _ = without_reorder_delay(&unit(&flipped));
            }
        }
    }
}
