//! Reversible mid/side decorrelation for 16-bit stereo-like streams.

use crate::transformation::{Transformation, TransformationKind};

const MIN_FRAMES: usize = 16;

pub struct StereoMidSideTransform;

impl StereoMidSideTransform {
    pub fn should_apply(data: &[u8]) -> bool {
        if data.len() / 4 < MIN_FRAMES {
            return false;
        }

        let mut raw_score = 0u64;
        let mut transformed_score = 0u64;
        let frames = (data.len() / 4).min(512);

        for frame_idx in 0..frames {
            let base = frame_idx * 4;
            let left = i16::from_le_bytes([data[base], data[base + 1]]);
            let right = i16::from_le_bytes([data[base + 2], data[base + 3]]);
            let (mid, side) = Self::forward_pair(left, right);
            raw_score += left.unsigned_abs() as u64 + right.unsigned_abs() as u64;
            transformed_score += mid.unsigned_abs() as u64 + side.unsigned_abs() as u64;
        }

        transformed_score.saturating_mul(100) < raw_score.max(1).saturating_mul(95)
    }

    fn forward_pair(left: i16, right: i16) -> (i16, i16) {
        let side = left.wrapping_sub(right);
        let mid = right.wrapping_add(side >> 1);
        (mid, side)
    }

    fn inverse_pair(mid: i16, side: i16) -> (i16, i16) {
        let right = mid.wrapping_sub(side >> 1);
        let left = side.wrapping_add(right);
        (left, right)
    }

    fn transform_impl(data: &[u8]) -> Vec<u8> {
        let complete_len = data.len() / 4 * 4;
        let mut output = Vec::with_capacity(data.len());

        let mut offset = 0usize;
        while offset < complete_len {
            let left = i16::from_le_bytes([data[offset], data[offset + 1]]);
            let right = i16::from_le_bytes([data[offset + 2], data[offset + 3]]);
            let (mid, side) = Self::forward_pair(left, right);
            output.extend_from_slice(&mid.to_le_bytes());
            output.extend_from_slice(&side.to_le_bytes());
            offset += 4;
        }

        output.extend_from_slice(&data[complete_len..]);
        output
    }

    fn inverse_impl(data: &[u8]) -> Vec<u8> {
        let complete_len = data.len() / 4 * 4;
        let mut output = Vec::with_capacity(data.len());

        let mut offset = 0usize;
        while offset < complete_len {
            let mid = i16::from_le_bytes([data[offset], data[offset + 1]]);
            let side = i16::from_le_bytes([data[offset + 2], data[offset + 3]]);
            let (left, right) = Self::inverse_pair(mid, side);
            output.extend_from_slice(&left.to_le_bytes());
            output.extend_from_slice(&right.to_le_bytes());
            offset += 4;
        }

        output.extend_from_slice(&data[complete_len..]);
        output
    }
}

impl Transformation for StereoMidSideTransform {
    fn kind(&self) -> TransformationKind {
        TransformationKind::StereoMidSide
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if Self::should_apply(data) {
            (Some(Self::transform_impl(data)), Vec::new())
        } else {
            (None, Vec::new())
        }
    }

    fn inverse(&self, data: Vec<u8>, _extra: &[u8]) -> Vec<u8> {
        Self::inverse_impl(&data)
    }

    fn extra_data_size(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_mid_side() {
        let data: Vec<u8> = (0i16..256)
            .flat_map(|sample| {
                let left = sample.wrapping_mul(3).to_le_bytes();
                let right = sample.wrapping_mul(3).wrapping_add(2).to_le_bytes();
                [left[0], left[1], right[0], right[1]]
            })
            .collect();

        let transformed = StereoMidSideTransform::transform_impl(&data);
        let recovered = StereoMidSideTransform::inverse_impl(&transformed);
        assert_eq!(recovered, data);
    }
}
