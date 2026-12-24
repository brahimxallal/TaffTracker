//! Repack decoder planes (possibly padded) into a tightly packed NV12 or I420 buffer.
//!
//! Pure: no GStreamer types. The caller passes the mapped buffer with the plane
//! offsets and strides from the video meta (or the caps' default layout).

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YuvLayout {
    Nv12,
    I420,
}

impl YuvLayout {
    /// (rows, row bytes) of each plane for an even `w` x `h` picture.
    fn planes(self, w: usize, h: usize) -> Vec<(usize, usize)> {
        match self {
            YuvLayout::Nv12 => vec![(h, w), (h / 2, w)],
            YuvLayout::I420 => vec![(h, w), (h / 2, w / 2), (h / 2, w / 2)],
        }
    }

    /// Tightly packed size in bytes.
    pub fn packed_len(self, width: u32, height: u32) -> usize {
        let (w, h) = (width as usize, height as usize);
        w * h + 2 * (w / 2) * (h / 2)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepackError {
    /// Width or height is zero or odd.
    BadSize {
        width: u32,
        height: u32,
    },
    MissingPlane {
        plane: usize,
    },
    NegativeStride {
        plane: usize,
    },
    StrideTooSmall {
        plane: usize,
        stride: usize,
        row: usize,
    },
    PlaneOutOfBounds {
        plane: usize,
        need: usize,
        len: usize,
    },
}

impl fmt::Display for RepackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            RepackError::BadSize { width, height } => {
                write!(f, "frame size {width}x{height} must be non-zero and even")
            }
            RepackError::MissingPlane { plane } => write!(f, "plane {plane} has no offset or stride"),
            RepackError::NegativeStride { plane } => write!(f, "plane {plane} has a negative stride"),
            RepackError::StrideTooSmall { plane, stride, row } => {
                write!(f, "plane {plane} stride {stride} is below its row size {row}")
            }
            RepackError::PlaneOutOfBounds { plane, need, len } => {
                write!(f, "plane {plane} needs {need} bytes but the buffer has {len}")
            }
        }
    }
}

impl std::error::Error for RepackError {}

/// Copies each plane row by row into `out` (cleared first, capacity reused).
pub fn repack(
    layout: YuvLayout,
    width: u32,
    height: u32,
    data: &[u8],
    offsets: &[usize],
    strides: &[i32],
    out: &mut Vec<u8>,
) -> Result<(), RepackError> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err(RepackError::BadSize { width, height });
    }
    let planes = layout.planes(width as usize, height as usize);
    // Validate everything before touching `out`.
    let mut spans = Vec::with_capacity(planes.len());
    for (plane, &(rows, row)) in planes.iter().enumerate() {
        let (Some(&offset), Some(&stride)) = (offsets.get(plane), strides.get(plane)) else {
            return Err(RepackError::MissingPlane { plane });
        };
        let stride = usize::try_from(stride).map_err(|_| RepackError::NegativeStride { plane })?;
        if stride < row {
            return Err(RepackError::StrideTooSmall { plane, stride, row });
        }
        let need = (rows - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(row))
            .and_then(|n| n.checked_add(offset))
            .unwrap_or(usize::MAX);
        if need > data.len() {
            return Err(RepackError::PlaneOutOfBounds { plane, need, len: data.len() });
        }
        spans.push((offset, stride, rows, row));
    }
    out.clear();
    out.reserve(layout.packed_len(width, height));
    for (offset, stride, rows, row) in spans {
        for r in 0..rows {
            let start = offset + r * stride;
            out.extend_from_slice(&data[start..start + row]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a padded buffer for `layout` and returns (buffer, offsets, strides, expected tight bytes).
    fn padded(layout: YuvLayout, w: usize, h: usize, pad: usize) -> (Vec<u8>, Vec<usize>, Vec<i32>, Vec<u8>) {
        let mut data = vec![0xEEu8; 7]; // leading junk so offsets are not zero
        let (mut offsets, mut strides, mut tight) = (Vec::new(), Vec::new(), Vec::new());
        for (p, (rows, row)) in layout.planes(w, h).into_iter().enumerate() {
            offsets.push(data.len());
            strides.push((row + pad) as i32);
            for r in 0..rows {
                for c in 0..row {
                    let v = (p * 61 + r * 7 + c) as u8;
                    data.push(v);
                    tight.push(v);
                }
                data.resize(data.len() + pad, 0xAA);
            }
        }
        (data, offsets, strides, tight)
    }

    #[test]
    fn padded_nv12_and_i420_repack_byte_exactly() {
        for layout in [YuvLayout::Nv12, YuvLayout::I420] {
            let (data, offs, strides, tight) = padded(layout, 6, 4, 10);
            let mut out = vec![1, 2, 3];
            repack(layout, 6, 4, &data, &offs, &strides, &mut out).unwrap();
            assert_eq!(out, tight, "{layout:?}");
            assert_eq!(out.len(), layout.packed_len(6, 4));
        }
    }

    #[test]
    fn tight_input_is_copied_unchanged() {
        for layout in [YuvLayout::Nv12, YuvLayout::I420] {
            let (data, offs, strides, tight) = padded(layout, 8, 6, 0);
            let mut out = Vec::new();
            repack(layout, 8, 6, &data, &offs, &strides, &mut out).unwrap();
            assert_eq!(out, tight);
            assert_eq!(&data[7..], &tight[..]);
        }
    }

    #[test]
    fn bad_input_is_rejected() {
        let (data, offs, strides, _) = padded(YuvLayout::Nv12, 6, 4, 2);
        let mut out = Vec::new();
        let r = |w, h, d: &[u8], o: &[usize], s: &[i32], out: &mut Vec<u8>| {
            repack(YuvLayout::Nv12, w, h, d, o, s, out)
        };
        assert_eq!(
            r(5, 4, &data, &offs, &strides, &mut out),
            Err(RepackError::BadSize { width: 5, height: 4 })
        );
        assert_eq!(
            r(0, 4, &data, &offs, &strides, &mut out),
            Err(RepackError::BadSize { width: 0, height: 4 })
        );
        let short = &data[..data.len() - 3]; // the last 2 bytes are row padding
        assert!(matches!(
            r(6, 4, short, &offs, &strides, &mut out),
            Err(RepackError::PlaneOutOfBounds { plane: 1, .. })
        ));
        assert_eq!(
            r(6, 4, &data, &offs, &[5, 8], &mut out),
            Err(RepackError::StrideTooSmall { plane: 0, stride: 5, row: 6 })
        );
        assert_eq!(r(6, 4, &data, &offs, &[8, -8], &mut out), Err(RepackError::NegativeStride { plane: 1 }));
        assert_eq!(
            r(6, 4, &data, &offs[..1], &strides, &mut out),
            Err(RepackError::MissingPlane { plane: 1 })
        );
        assert!(out.is_empty(), "nothing written on error");
    }
}
