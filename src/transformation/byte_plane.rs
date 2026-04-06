//! Byte-plane reordering for multi-byte sample streams.

use crate::transformation::{Transformation, TransformationKind};

const WORD_SIZE_CANDIDATES: [usize; 2] = [2, 4];
const MIN_WORDS: usize = 32;

pub struct BytePlaneTransform;

impl BytePlaneTransform {
    pub fn should_apply(data: &[u8]) -> bool {
        Self::best_word_size(data).is_some()
    }

    fn best_word_size(data: &[u8]) -> Option<u8> {
        let baseline = Self::adjacent_score(data).max(1);
        let mut best: Option<(usize, u64)> = None;

        for word_size in WORD_SIZE_CANDIDATES {
            if data.len() / word_size < MIN_WORDS {
                continue;
            }

            let transformed = Self::transform_word_size(data, word_size);
            let score = Self::adjacent_score(&transformed);
            if score.saturating_mul(100) >= baseline.saturating_mul(92) {
                continue;
            }

            match best {
                None => best = Some((word_size, score)),
                Some((_, best_score)) if score < best_score => best = Some((word_size, score)),
                _ => {}
            }
        }

        best.map(|(word_size, _)| word_size as u8)
    }

    fn adjacent_score(data: &[u8]) -> u64 {
        if data.len() < 2 {
            return 0;
        }
        let sample_len = data.len().min(4096);
        let mut score = 0u64;
        for idx in 1..sample_len {
            let delta = data[idx].wrapping_sub(data[idx - 1]) as i8;
            score += delta.unsigned_abs() as u64;
        }
        score
    }

    fn transform_word_size(data: &[u8], word_size: usize) -> Vec<u8> {
        let complete_len = data.len() / word_size * word_size;
        let words = complete_len / word_size;
        let mut output = Vec::with_capacity(data.len());

        for plane in 0..word_size {
            for word in 0..words {
                output.push(data[word * word_size + plane]);
            }
        }
        output.extend_from_slice(&data[complete_len..]);
        output
    }

    fn inverse_word_size(data: &[u8], word_size: usize) -> Vec<u8> {
        let complete_len = data.len() / word_size * word_size;
        let words = complete_len / word_size;
        let mut output = vec![0u8; data.len()];

        let mut cursor = 0usize;
        for plane in 0..word_size {
            for word in 0..words {
                output[word * word_size + plane] = data[cursor];
                cursor += 1;
            }
        }
        output[complete_len..].copy_from_slice(&data[complete_len..]);
        output
    }
}

impl Transformation for BytePlaneTransform {
    fn kind(&self) -> TransformationKind {
        TransformationKind::BytePlane
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        match Self::best_word_size(data) {
            Some(word_size) => (
                Some(Self::transform_word_size(data, word_size as usize)),
                vec![word_size],
            ),
            None => (None, Vec::new()),
        }
    }

    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        let Some(&word_size) = extra.first() else {
            return data;
        };
        Self::inverse_word_size(&data, word_size as usize)
    }

    fn extra_data_size(&self) -> usize {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_byte_plane() {
        let data: Vec<u8> = (0u16..1024).flat_map(|value| value.to_le_bytes()).collect();
        let transformed = BytePlaneTransform::transform_word_size(&data, 2);
        let recovered = BytePlaneTransform::inverse_word_size(&transformed, 2);
        assert_eq!(recovered, data);
    }
}
