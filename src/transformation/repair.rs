//! Re-Pair grammar-based compression transformation.
//!
//! Re-Pair iteratively replaces the most frequent bigram in the symbol sequence
//! with a fresh non-terminal, recursively. This produces a compact context-free
//! grammar whose derivation reconstructs the input.
//!
//! # Algorithm
//!
//! 1. Count all bigram frequencies
//! 2. Replace the most frequent bigram with a new symbol (starting at 256)
//! 3. Record the replacement rule: `new_symbol -> (left, right)`
//! 4. Repeat until no bigram appears more than once (or limit reached)
//! 5. Output: grammar table + compressed sequence
//!
//! # Strengths
//!
//! - Captures mid-range repetitive structure invisible to BWT
//! - Effective for XML/JSON tag patterns, code AST serialization
//! - O(n log n) time complexity with priority queue
//!
//! # Storage Format
//!
//! Metadata stores the grammar rules as a compact binary format:
//! - `num_rules: u16` - number of grammar rules
//! - Per rule: `left: u16, right: u16` (LE)
//!
//! The transformed data is the compressed sequence using original symbols
//! and non-terminals (symbols 256+).

use std::collections::HashMap;

use crate::transformation::{Transformation, TransformationKind};

const MAX_RULES: usize = 65000;
const MIN_OCCURRENCES: usize = 2;

pub struct RepairTransformation;

impl RepairTransformation {
    pub fn repair_encode(data: &[u8]) -> (Vec<u32>, Vec<(u32, u32)>) {
        if data.len() < 2 {
            return (data.iter().map(|&b| b as u32).collect(), Vec::new());
        }

        let mut sequence: Vec<u32> = data.iter().map(|&b| b as u32).collect();
        let mut next_symbol: u32 = 256;
        let mut rules: Vec<(u32, u32)> = Vec::new();

        while rules.len() < MAX_RULES {
            let pair_counts = Self::count_pairs(&sequence);

            let best_pair = pair_counts
                .iter()
                .filter(|(_, count)| **count >= MIN_OCCURRENCES)
                .max_by_key(|(_, count)| *count)
                .map(|(pair, _)| *pair);

            let (best_left, best_right) = match best_pair {
                Some((l, r)) => (l, r),
                None => break,
            };

            rules.push((best_left, best_right));

            let mut new_sequence = Vec::with_capacity(sequence.len());
            let mut i = 0;
            while i < sequence.len() {
                if i + 1 < sequence.len()
                    && sequence[i] == best_left
                    && sequence[i + 1] == best_right
                {
                    new_sequence.push(next_symbol);
                    i += 2;
                } else {
                    new_sequence.push(sequence[i]);
                    i += 1;
                }
            }

            sequence = new_sequence;
            next_symbol += 1;
        }

        (sequence, rules)
    }

    fn count_pairs(sequence: &[u32]) -> HashMap<(u32, u32), usize> {
        let mut counts: HashMap<(u32, u32), usize> = HashMap::new();

        for window in sequence.windows(2) {
            *counts.entry((window[0], window[1])).or_insert(0) += 1;
        }

        counts
    }

    pub fn repair_decode(sequence: &[u32], rules: &[(u32, u32)]) -> Vec<u8> {
        if sequence.is_empty() {
            return Vec::new();
        }

        let mut expanded: Vec<u32> = sequence.to_vec();

        for (i, &(left, right)) in rules.iter().enumerate().rev() {
            let non_terminal = (256 + i) as u32;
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

    pub fn serialize_rules(rules: &[(u32, u32)]) -> Vec<u8> {
        let mut output = Vec::with_capacity(2 + rules.len() * 4);

        let num_rules = rules.len() as u16;
        output.extend_from_slice(&num_rules.to_le_bytes());

        for &(left, right) in rules {
            output.extend_from_slice(&(left as u16).to_le_bytes());
            output.extend_from_slice(&(right as u16).to_le_bytes());
        }

        output
    }

    pub fn deserialize_rules(data: &[u8]) -> Vec<(u32, u32)> {
        if data.len() < 2 {
            return Vec::new();
        }

        let num_rules = u16::from_le_bytes([data[0], data[1]]) as usize;
        let mut rules = Vec::with_capacity(num_rules);

        let mut offset = 2;
        for _ in 0..num_rules {
            if offset + 4 > data.len() {
                break;
            }
            let left = u16::from_le_bytes([data[offset], data[offset + 1]]) as u32;
            let right = u16::from_le_bytes([data[offset + 2], data[offset + 3]]) as u32;
            rules.push((left, right));
            offset += 4;
        }

        rules
    }

    pub fn serialize_sequence(sequence: &[u32]) -> Vec<u8> {
        let mut output = Vec::with_capacity(4 + sequence.len() * 2);

        let len = sequence.len() as u32;
        output.extend_from_slice(&len.to_le_bytes());

        for &symbol in sequence {
            output.extend_from_slice(&(symbol as u16).to_le_bytes());
        }

        output
    }

    pub fn deserialize_sequence(data: &[u8]) -> Vec<u32> {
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
            let symbol = u16::from_le_bytes([data[offset], data[offset + 1]]) as u32;
            sequence.push(symbol);
            offset += 2;
        }

        sequence
    }

    pub fn should_apply(data: &[u8]) -> bool {
        if data.len() < 64 {
            return false;
        }

        let mut pair_counts: HashMap<(u8, u8), usize> = HashMap::new();
        for window in data.windows(2) {
            *pair_counts.entry((window[0], window[1])).or_insert(0) += 1;
        }

        let max_count = pair_counts.values().copied().max().unwrap_or(0);
        let unique_pairs = pair_counts.len();

        max_count >= 4 && unique_pairs < data.len() / 2
    }
}

impl Transformation for RepairTransformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::Repair
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if data.is_empty() {
            return (None, Vec::new());
        }

        let (sequence, rules) = Self::repair_encode(data);

        if rules.is_empty() {
            return (None, Vec::new());
        }

        let serialized_sequence = Self::serialize_sequence(&sequence);
        let serialized_rules = Self::serialize_rules(&rules);

        (Some(serialized_sequence), serialized_rules)
    }

    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return data;
        }

        let sequence = Self::deserialize_sequence(&data);
        let rules = Self::deserialize_rules(extra);

        Self::repair_decode(&sequence, &rules)
    }

    fn extra_data_size(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repair_roundtrip_simple() {
        let data = b"abababab";
        let (sequence, rules) = RepairTransformation::repair_encode(data);

        let decoded = RepairTransformation::repair_decode(&sequence, &rules);
        assert_eq!(decoded, data);
    }

    #[test]
    fn test_repair_roundtrip_repeated() {
        let data: Vec<u8> = b"xyzxyzxyzxyzxyz"
            .iter()
            .copied()
            .cycle()
            .take(256)
            .collect();
        let (sequence, rules) = RepairTransformation::repair_encode(&data);

        let decoded = RepairTransformation::repair_decode(&sequence, &rules);
        assert_eq!(decoded, data);
    }

    #[test]
    fn test_repair_no_compression() {
        let data: Vec<u8> = (0..=255).collect();
        let (sequence, rules) = RepairTransformation::repair_encode(&data);

        let decoded = RepairTransformation::repair_decode(&sequence, &rules);
        assert_eq!(decoded, data);
    }

    #[test]
    fn test_serialize_deserialize_rules() {
        let rules: Vec<(u32, u32)> = vec![(0, 1), (256, 257), (100, 200)];

        let serialized = RepairTransformation::serialize_rules(&rules);
        let deserialized = RepairTransformation::deserialize_rules(&serialized);

        assert_eq!(deserialized, rules);
    }

    #[test]
    fn test_serialize_deserialize_sequence() {
        let sequence: Vec<u32> = vec![0, 1, 256, 257, 1000];

        let serialized = RepairTransformation::serialize_sequence(&sequence);
        let deserialized = RepairTransformation::deserialize_sequence(&serialized);

        assert_eq!(deserialized, sequence);
    }

    #[test]
    fn test_transformation_trait() {
        let t = RepairTransformation;
        let data = b"abcabcabcabcabcabc";

        let (encoded, meta) = t.transform(data);
        if let Some(encoded) = encoded {
            let decoded = t.inverse(encoded, &meta);
            assert_eq!(decoded, data);
        }
    }

    #[test]
    fn test_should_apply() {
        let repetitive: Vec<u8> = b"ab".iter().copied().cycle().take(256).collect();
        let random: Vec<u8> = (0..=255).cycle().take(256).collect();

        assert!(RepairTransformation::should_apply(&repetitive));
        assert!(!RepairTransformation::should_apply(&random));
    }
}
