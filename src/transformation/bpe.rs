//! Byte-Pair Encoding (BPE) transformation.
//!
//! BPE identifies the most frequent byte-pair patterns and merges them into
//! single tokens. This can capture multi-byte tokens like HTML tags or common
//! words in text.
//!
//! # Algorithm
//!
//! 1. Count all byte-pair frequencies
//! 2. Merge the most frequent pair into a new symbol (256+)
//! 3. Repeat until vocabulary budget is exhausted
//! 4. Output: merged sequence + number of online-learned merges
//!
//! # Training
//!
//! The merge table can be:
//! - **Pre-trained**: Offline over a reference corpus, compiled into binary
//! - **Online**: Learned from the current stream (up to 256 extra merge rules)
//!
//! # Metadata
//!
//! Stores the merge rules applied during encoding:
//! - `num_online_merges: u8` - number of online-learned merges
//! - Per merge: `left: u8, right: u8` for online merges
//!
//! The decompressor replays the same static table + online-learned rules.

use std::collections::HashMap;

use crate::transformation::{Transformation, TransformationKind};

const MAX_MERGES: usize = 256;
const MIN_FREQUENCY: usize = 3;

static DEFAULT_MERGES: &[(u8, u8)] = &[
    (b't', b'h'),
    (b'h', b'e'),
    (b'i', b'n'),
    (b'e', b'r'),
    (b'a', b'n'),
    (b'r', b'e'),
    (b'o', b'n'),
    (b'e', b's'),
    (b's', b't'),
    (b'e', b'n'),
    (b'a', b't'),
    (b'e', b'd'),
    (b'o', b'r'),
    (b'n', b'd'),
    (b't', b'i'),
];

#[derive(Debug, Clone)]
pub struct BpeConfig {
    pub static_merges: Vec<(u16, u16)>,
    pub max_online_merges: usize,
}

impl Default for BpeConfig {
    fn default() -> Self {
        Self {
            static_merges: DEFAULT_MERGES
                .iter()
                .map(|&(l, r)| (l as u16, r as u16))
                .collect(),
            max_online_merges: MAX_MERGES,
        }
    }
}

pub struct BpeTransformation {
    config: BpeConfig,
}

impl BpeTransformation {
    pub fn new() -> Self {
        Self {
            config: BpeConfig::default(),
        }
    }

    pub fn with_config(config: BpeConfig) -> Self {
        Self { config }
    }

    pub fn bpe_encode(&self, data: &[u8]) -> (Vec<u16>, Vec<(u16, u16)>) {
        if data.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let mut sequence: Vec<u16> = data.iter().map(|&b| b as u16).collect();
        let mut online_merges: Vec<(u16, u16)> = Vec::new();
        let mut next_symbol: u16 = 256;

        for &(left, right) in &self.config.static_merges {
            if next_symbol >= 65535 {
                break;
            }
            sequence = Self::apply_merge(&sequence, left, right, next_symbol);
            next_symbol += 1;
        }

        for _ in 0..self.config.max_online_merges {
            if next_symbol >= 65535 {
                break;
            }

            let pair_counts = Self::count_pairs(&sequence);

            let best_pair = pair_counts
                .iter()
                .filter(|(_, count)| **count >= MIN_FREQUENCY)
                .max_by_key(|(_, count)| *count)
                .map(|(pair, _)| *pair);

            let (best_left, best_right) = match best_pair {
                Some((l, r)) => (l, r),
                None => break,
            };

            online_merges.push((best_left, best_right));
            sequence = Self::apply_merge(&sequence, best_left, best_right, next_symbol);
            next_symbol += 1;
        }

        (sequence, online_merges)
    }

    fn apply_merge(sequence: &[u16], left: u16, right: u16, new_symbol: u16) -> Vec<u16> {
        let mut result = Vec::with_capacity(sequence.len());

        let mut i = 0;
        while i < sequence.len() {
            if i + 1 < sequence.len() && sequence[i] == left && sequence[i + 1] == right {
                result.push(new_symbol);
                i += 2;
            } else {
                result.push(sequence[i]);
                i += 1;
            }
        }

        result
    }

    fn count_pairs(sequence: &[u16]) -> HashMap<(u16, u16), usize> {
        let mut counts: HashMap<(u16, u16), usize> = HashMap::new();

        for window in sequence.windows(2) {
            *counts.entry((window[0], window[1])).or_insert(0) += 1;
        }

        counts
    }

    fn decode_with_merges(
        sequence: &[u16],
        static_merges: &[(u16, u16)],
        online_merges: &[(u16, u16)],
    ) -> Vec<u8> {
        if sequence.is_empty() {
            return Vec::new();
        }

        let mut expanded: Vec<u16> = sequence.to_vec();

        let static_start_symbol = 256u16;
        let online_start_symbol = static_start_symbol + static_merges.len() as u16;

        for (i, &(left, right)) in online_merges.iter().enumerate().rev() {
            let non_terminal = online_start_symbol + i as u16;
            let mut new_expanded = Vec::with_capacity(expanded.len() * 2);

            for &symbol in &expanded {
                if symbol == non_terminal {
                    new_expanded.push(left);
                    new_expanded.push(right);
                } else {
                    new_expanded.push(symbol);
                }
            }
            expanded = new_expanded;
        }

        for (i, &(left, right)) in static_merges.iter().enumerate().rev() {
            let non_terminal = static_start_symbol + i as u16;
            let mut new_expanded = Vec::with_capacity(expanded.len() * 2);

            for &symbol in &expanded {
                if symbol == non_terminal {
                    new_expanded.push(left);
                    new_expanded.push(right);
                } else {
                    new_expanded.push(symbol);
                }
            }
            expanded = new_expanded;
        }

        expanded.into_iter().map(|s| s as u8).collect()
    }

    pub fn serialize_merges(merges: &[(u16, u16)]) -> Vec<u8> {
        let mut output = Vec::with_capacity(1 + merges.len() * 4);

        output.push(merges.len() as u8);

        for &(left, right) in merges {
            output.extend_from_slice(&left.to_le_bytes());
            output.extend_from_slice(&right.to_le_bytes());
        }

        output
    }

    pub fn deserialize_merges(data: &[u8]) -> Vec<(u16, u16)> {
        if data.is_empty() {
            return Vec::new();
        }

        let count = data[0] as usize;
        let mut merges = Vec::with_capacity(count);

        let mut offset = 1;
        for _ in 0..count {
            if offset + 4 > data.len() {
                break;
            }
            let left = u16::from_le_bytes([data[offset], data[offset + 1]]);
            let right = u16::from_le_bytes([data[offset + 2], data[offset + 3]]);
            merges.push((left, right));
            offset += 4;
        }

        merges
    }

    pub fn serialize_sequence(sequence: &[u16]) -> Vec<u8> {
        let mut output = Vec::with_capacity(4 + sequence.len() * 2);

        let len = sequence.len() as u32;
        output.extend_from_slice(&len.to_le_bytes());

        for &symbol in sequence {
            output.extend_from_slice(&symbol.to_le_bytes());
        }

        output
    }

    pub fn deserialize_sequence(data: &[u8]) -> Vec<u16> {
        if data.len() < 4 {
            return Vec::new();
        }

        let len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
        let mut sequence = Vec::with_capacity(len);

        let mut offset = 4;
        for _ in 0..len {
            if offset + 2 > data.len() {
                break;
            }
            let symbol = u16::from_le_bytes([data[offset], data[offset + 1]]);
            sequence.push(symbol);
            offset += 2;
        }

        sequence
    }

    pub fn should_apply(data: &[u8]) -> bool {
        if data.len() < 32 {
            return false;
        }

        let mut pair_counts: HashMap<(u8, u8), usize> = HashMap::new();
        for window in data.windows(2) {
            *pair_counts.entry((window[0], window[1])).or_insert(0) += 1;
        }

        let max_count = pair_counts.values().copied().max().unwrap_or(0);
        let text_like = data
            .iter()
            .all(|&b| b >= 32 || b == b'\n' || b == b'\t' || b == b'\r');

        max_count >= MIN_FREQUENCY && text_like
    }
}

impl Default for BpeTransformation {
    fn default() -> Self {
        Self::new()
    }
}

impl Transformation for BpeTransformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::Bpe
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if data.is_empty() {
            return (None, Vec::new());
        }

        let (sequence, online_merges) = self.bpe_encode(data);

        if online_merges.is_empty() && self.config.static_merges.is_empty() {
            return (None, Vec::new());
        }

        let serialized_sequence = Self::serialize_sequence(&sequence);
        let serialized_merges = Self::serialize_merges(&online_merges);

        let mut meta = vec![self.config.static_merges.len() as u8];
        meta.extend(serialized_merges);

        (Some(serialized_sequence), meta)
    }

    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return data;
        }

        let sequence = Self::deserialize_sequence(&data);

        let static_merge_count = extra.get(0).copied().unwrap_or(0) as usize;
        let online_merges = if extra.len() > 1 {
            Self::deserialize_merges(&extra[1..])
        } else {
            Vec::new()
        };

        let static_merges: Vec<(u16, u16)> = DEFAULT_MERGES
            .iter()
            .take(static_merge_count)
            .map(|&(l, r)| (l as u16, r as u16))
            .collect();

        Self::decode_with_merges(&sequence, &static_merges, &online_merges)
    }

    fn extra_data_size(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_encode_decode() {
        let bpe = BpeTransformation::new();
        let data = b"the quick brown fox jumps over the lazy dog the the the";

        let (sequence, merges) = bpe.bpe_encode(data);
        let decoded =
            BpeTransformation::decode_with_merges(&sequence, &bpe.config.static_merges, &merges);

        assert_eq!(decoded, data);
    }

    #[test]
    fn test_bpe_static_merges() {
        let bpe = BpeTransformation::new();
        let data = b"the the the the";

        let (sequence, _merges) = bpe.bpe_encode(data);

        assert!(sequence.len() < data.len());
    }

    #[test]
    fn test_serialize_deserialize_merges() {
        let merges: Vec<(u16, u16)> = vec![(0, 1), (256, 257), (1000, 2000)];

        let serialized = BpeTransformation::serialize_merges(&merges);
        let deserialized = BpeTransformation::deserialize_merges(&serialized);

        assert_eq!(deserialized, merges);
    }

    #[test]
    fn test_serialize_deserialize_sequence() {
        let sequence: Vec<u16> = vec![0, 1, 256, 257, 1000];

        let serialized = BpeTransformation::serialize_sequence(&sequence);
        let deserialized = BpeTransformation::deserialize_sequence(&serialized);

        assert_eq!(deserialized, sequence);
    }

    #[test]
    fn test_transformation_trait() {
        let bpe = BpeTransformation::new();
        let data = b"the cat sat on the mat";

        let (encoded, meta) = bpe.transform(data);
        if let Some(encoded) = encoded {
            let decoded = bpe.inverse(encoded, &meta);
            assert_eq!(decoded, data);
        }
    }

    #[test]
    fn test_should_apply() {
        let text = b"the the the the the the the the the the";
        let binary: Vec<u8> = (0..=255).collect();

        assert!(BpeTransformation::should_apply(text));
        assert!(!BpeTransformation::should_apply(&binary));
    }
}
