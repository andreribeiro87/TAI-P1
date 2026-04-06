//! Reversible 5/3 lifting over 16-bit little-endian sample streams.

use crate::transformation::{Transformation, TransformationKind};

const MIN_SAMPLES: usize = 32;

pub struct Wavelet53Transformation;

impl Wavelet53Transformation {
    pub fn should_apply(data: &[u8]) -> bool {
        if data.len() % 2 != 0 || data.len() / 2 < MIN_SAMPLES {
            return false;
        }

        let samples = Self::decode_samples(data);
        let raw_score = Self::diff_score(&samples).max(1);
        let transformed = Self::forward_samples(&samples);
        let transformed_score = Self::wavelet_score(&transformed);
        transformed_score.saturating_mul(100) < raw_score.saturating_mul(95)
    }

    fn decode_samples(data: &[u8]) -> Vec<i16> {
        data.chunks_exact(2)
            .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
            .collect()
    }

    fn encode_samples(samples: &[i16]) -> Vec<u8> {
        let mut output = Vec::with_capacity(samples.len() * 2);
        for sample in samples {
            output.extend_from_slice(&sample.to_le_bytes());
        }
        output
    }

    fn diff_score(samples: &[i16]) -> u64 {
        if samples.len() < 2 {
            return 0;
        }
        samples
            .windows(2)
            .map(|pair| (pair[1] as i32 - pair[0] as i32).unsigned_abs() as u64)
            .sum()
    }

    fn wavelet_score(transformed: &[i16]) -> u64 {
        let low_len = transformed.len().div_ceil(2);
        let low = &transformed[..low_len];
        let high = &transformed[low_len..];
        Self::diff_score(low)
            + high
                .iter()
                .map(|sample| sample.unsigned_abs() as u64)
                .sum::<u64>()
    }

    fn forward_samples(input: &[i16]) -> Vec<i16> {
        if input.len() < 2 {
            return input.to_vec();
        }

        let mut samples = input.to_vec();
        let len = samples.len();

        for index in (1..len).step_by(2) {
            let left = samples[index - 1];
            let right = if index + 1 < len {
                samples[index + 1]
            } else {
                samples[index - 1]
            };
            let predict = ((left as i32 + right as i32) >> 1) as i16;
            samples[index] = samples[index].wrapping_sub(predict);
        }

        for index in (0..len).step_by(2) {
            let left = if index == 0 {
                samples.get(1).copied().unwrap_or(0)
            } else {
                samples[index - 1]
            };
            let right = if index + 1 < len {
                samples[index + 1]
            } else {
                left
            };
            let update = ((left as i32 + right as i32 + 2) >> 2) as i16;
            samples[index] = samples[index].wrapping_add(update);
        }

        let mut packed = Vec::with_capacity(len);
        for index in (0..len).step_by(2) {
            packed.push(samples[index]);
        }
        for index in (1..len).step_by(2) {
            packed.push(samples[index]);
        }
        packed
    }

    fn inverse_samples(input: &[i16]) -> Vec<i16> {
        if input.len() < 2 {
            return input.to_vec();
        }

        let len = input.len();
        let low_len = len.div_ceil(2);
        let mut samples = vec![0i16; len];

        for (index, value) in input[..low_len].iter().enumerate() {
            samples[index * 2] = *value;
        }
        for (index, value) in input[low_len..].iter().enumerate() {
            samples[index * 2 + 1] = *value;
        }

        for index in (0..len).step_by(2) {
            let left = if index == 0 {
                samples.get(1).copied().unwrap_or(0)
            } else {
                samples[index - 1]
            };
            let right = if index + 1 < len {
                samples[index + 1]
            } else {
                left
            };
            let update = ((left as i32 + right as i32 + 2) >> 2) as i16;
            samples[index] = samples[index].wrapping_sub(update);
        }

        for index in (1..len).step_by(2) {
            let left = samples[index - 1];
            let right = if index + 1 < len {
                samples[index + 1]
            } else {
                samples[index - 1]
            };
            let predict = ((left as i32 + right as i32) >> 1) as i16;
            samples[index] = samples[index].wrapping_add(predict);
        }

        samples
    }
}

impl Transformation for Wavelet53Transformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::Wavelet53
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if !Self::should_apply(data) {
            return (None, Vec::new());
        }
        let samples = Self::decode_samples(data);
        let transformed = Self::forward_samples(&samples);
        (Some(Self::encode_samples(&transformed)), Vec::new())
    }

    fn inverse(&self, data: Vec<u8>, _extra: &[u8]) -> Vec<u8> {
        let samples = Self::decode_samples(&data);
        let recovered = Self::inverse_samples(&samples);
        Self::encode_samples(&recovered)
    }

    fn extra_data_size(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_wavelet53() {
        let samples: Vec<i16> = (0i16..512)
            .map(|value| value.wrapping_mul(5).wrapping_sub(300))
            .collect();
        let transformed = Wavelet53Transformation::forward_samples(&samples);
        let recovered = Wavelet53Transformation::inverse_samples(&transformed);
        assert_eq!(recovered, samples);
    }
}
