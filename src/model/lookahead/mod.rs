//! Look-ahead models for arithmetic coding.
//!
//! These models exploit knowledge of the global byte-frequency histogram
//! (stored in the compressed-file header) to sharpen probability predictions
//! as encoding/decoding progresses.
//!
//! ## [`DepletingModel`]
//!
//! Maintains a *remaining* frequency count that starts at the global histogram
//! and decrements by one for every byte consumed.  Symbols whose remaining
//! count reaches zero are excluded from the probability distribution entirely,
//! giving them exactly 0 bits of overhead and redistributing their probability
//! mass to symbols that are still expected.
//!
//! ## [`LookaheadModel`]
//!
//! Blends the depleting distribution with a standard adaptive order-0 model
//! through a configurable `step_ratio ∈ [0, 1]`.  At `step_ratio = 1.0` the
//! model behaves like a pure [`DepletingModel`]; at `0.0` it behaves like a
//! pure adaptive order-0 model.  Intermediate values trade off between the
//! global look-ahead knowledge and local adaptivity.
//!
//! ## Decompressor symmetry
//!
//! Both models start from the same header-stored global histogram and update
//! identically on each decoded symbol, so compressor and decompressor remain
//! in lock-step with no extra metadata beyond the histogram itself.
//!
//! Credit for the arithmetic/range coding stage:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

use super::ALPHABET_SIZE;

const MAX_DENOM: u32 = 1 << 14;

// ── DepletingModel ───────────────────────────────────────────────────────────

pub struct DepletingModel {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    remaining: Vec<u32>,
    quantized: Vec<u32>,
    cumul: Vec<u32>,
    total_remaining: u64,
}

impl DepletingModel {
    pub fn new_with_alphabet_and_counts(alphabet: &[u8], global_counts: &[u32]) -> Self {
        let num_slots = alphabet.len();
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::with_capacity(num_slots);
        for (i, &b) in alphabet.iter().enumerate() {
            byte_to_slot[b as usize] = i as u16;
            slot_to_byte.push(b);
        }

        let remaining: Vec<u32> = global_counts.to_vec();
        let total_remaining: u64 = remaining.iter().map(|&c| c as u64).sum();

        let mut model = Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            remaining,
            quantized: vec![0; num_slots],
            cumul: vec![0; num_slots + 1],
            total_remaining,
        };
        model.rebuild_quantized();
        model
    }

    pub fn build_raw_counts(data: &[u8], alphabet: &[u8]) -> Vec<u32> {
        let num_slots = alphabet.len();
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        for (i, &b) in alphabet.iter().enumerate() {
            byte_to_slot[b as usize] = i as u16;
        }
        let mut counts = vec![0u32; num_slots];
        for &byte in data {
            let slot = byte_to_slot[byte as usize] as usize;
            counts[slot] += 1;
        }
        counts
    }

    fn rebuild_quantized(&mut self) {
        if self.total_remaining == 0 {
            for q in self.quantized.iter_mut() {
                *q = 1;
            }
            self.rebuild_cumul();
            return;
        }

        let active: usize = self.remaining.iter().filter(|&&r| r > 0).count();
        if active == 0 {
            for q in self.quantized.iter_mut() {
                *q = 1;
            }
            self.rebuild_cumul();
            return;
        }

        let budget = (MAX_DENOM as u64).saturating_sub(active as u64);

        for i in 0..self.num_slots {
            if self.remaining[i] == 0 {
                self.quantized[i] = 0;
            } else {
                self.quantized[i] =
                    1 + ((self.remaining[i] as u64 * budget) / self.total_remaining) as u32;
            }
        }
        self.rebuild_cumul();
    }

    fn rebuild_cumul(&mut self) {
        self.cumul[0] = 0;
        for i in 0..self.num_slots {
            self.cumul[i + 1] = self.cumul[i] + self.quantized[i];
        }
    }
}

impl Model for DepletingModel {
    type Symbol = u8;
    type ValueError = std::convert::Infallible;
    type B = u32;

    fn probability(
        &mut self,
        symbol: Option<&u8>,
        _index: u32,
    ) -> Result<Range<u32>, Self::ValueError> {
        let idx = symbol
            .map(|&b| self.byte_to_slot[b as usize] as usize)
            .expect("DepletingModel: EOF not supported");
        Ok(self.cumul[idx]..self.cumul[idx + 1])
    }

    fn max_denominator(&mut self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&mut self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        let idx = self
            .cumul
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        if idx >= self.num_slots {
            None
        } else {
            Some(self.slot_to_byte[idx])
        }
    }

    fn update(&mut self, symbol: Option<&u8>, _index: u32) {
        let idx = symbol
            .map(|&b| self.byte_to_slot[b as usize] as usize)
            .expect("DepletingModel: EOF not supported");
        if self.remaining[idx] > 0 {
            self.remaining[idx] -= 1;
            self.total_remaining -= 1;
        }
        self.rebuild_quantized();
    }

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> HashMap<u32, u8> {
        HashMap::new()
    }
}

// ── LookaheadModel ───────────────────────────────────────────────────────────

pub struct LookaheadModel {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,

    adaptive_counts: Vec<u32>,
    adaptive_total: u32,

    remaining: Vec<u32>,
    total_remaining: u64,

    step_ratio: f32,
    blended: Vec<u32>,
    cumul: Vec<u32>,
}

impl LookaheadModel {
    pub fn new_with_alphabet_and_counts(
        alphabet: &[u8],
        global_counts: &[u32],
        step_ratio: f32,
    ) -> Self {
        let num_slots = alphabet.len();
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::with_capacity(num_slots);
        for (i, &b) in alphabet.iter().enumerate() {
            byte_to_slot[b as usize] = i as u16;
            slot_to_byte.push(b);
        }

        let remaining: Vec<u32> = global_counts.to_vec();
        let total_remaining: u64 = remaining.iter().map(|&c| c as u64).sum();
        let adaptive_counts = vec![1u32; num_slots];
        let adaptive_total = num_slots as u32;

        let mut model = Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            adaptive_counts,
            adaptive_total,
            remaining,
            total_remaining,
            step_ratio: step_ratio.clamp(0.0, 1.0),
            blended: vec![0; num_slots],
            cumul: vec![0; num_slots + 1],
        };
        model.rebuild_blended();
        model
    }

    fn rebuild_blended(&mut self) {
        let active_depleting: usize = self.remaining.iter().filter(|&&r| r > 0).count();

        let half_budget = (MAX_DENOM / 2) as u64;

        for i in 0..self.num_slots {
            let adaptive_q = if self.adaptive_total > 0 {
                1 + ((self.adaptive_counts[i] as u64
                    * (half_budget.saturating_sub(self.num_slots as u64)))
                    / self.adaptive_total as u64) as u32
            } else {
                1
            };

            let depleting_q = if self.total_remaining > 0 && self.remaining[i] > 0 {
                let dep_budget = half_budget.saturating_sub(active_depleting as u64);
                1 + ((self.remaining[i] as u64 * dep_budget) / self.total_remaining) as u32
            } else if self.remaining[i] > 0 {
                1
            } else {
                0
            };

            let w_d = self.step_ratio;
            let w_a = 1.0 - self.step_ratio;

            let blended_f = w_a * adaptive_q as f32 + w_d * depleting_q as f32;
            self.blended[i] =
                (blended_f.round() as u32).max(if depleting_q > 0 || self.total_remaining == 0 {
                    1
                } else {
                    0
                });
        }

        let total: u32 = self.blended.iter().sum();
        if total == 0 {
            for b in self.blended.iter_mut() {
                *b = 1;
            }
        }

        if total > MAX_DENOM {
            let scale = MAX_DENOM as f64 / total as f64;
            for b in self.blended.iter_mut() {
                if *b > 0 {
                    *b = (*b as f64 * scale).round().max(1.0) as u32;
                }
            }
        }

        self.cumul[0] = 0;
        for i in 0..self.num_slots {
            self.cumul[i + 1] = self.cumul[i] + self.blended[i];
        }
    }

    fn rescale_adaptive(&mut self) {
        self.adaptive_total = 0;
        for c in self.adaptive_counts.iter_mut() {
            *c = (*c / 2).max(1);
            self.adaptive_total += *c;
        }
    }
}

impl Model for LookaheadModel {
    type Symbol = u8;
    type ValueError = std::convert::Infallible;
    type B = u32;

    fn probability(
        &mut self,
        symbol: Option<&u8>,
        _index: u32,
    ) -> Result<Range<u32>, Self::ValueError> {
        let idx = symbol
            .map(|&b| self.byte_to_slot[b as usize] as usize)
            .expect("LookaheadModel: EOF not supported");
        Ok(self.cumul[idx]..self.cumul[idx + 1])
    }

    fn max_denominator(&mut self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&mut self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        let idx = self
            .cumul
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        if idx >= self.num_slots {
            None
        } else {
            Some(self.slot_to_byte[idx])
        }
    }

    fn update(&mut self, symbol: Option<&u8>, _index: u32) {
        let idx = symbol
            .map(|&b| self.byte_to_slot[b as usize] as usize)
            .expect("LookaheadModel: EOF not supported");

        if self.remaining[idx] > 0 {
            self.remaining[idx] -= 1;
            self.total_remaining -= 1;
        }

        self.adaptive_counts[idx] += 1;
        self.adaptive_total += 1;

        if self.adaptive_total >= MAX_DENOM / 2 {
            self.rescale_adaptive();
        }

        self.rebuild_blended();
    }

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> HashMap<u32, u8> {
        HashMap::new()
    }
}

// ── CompressModel ────────────────────────────────────────────────────────────

use super::{CompressModel, decode_model_freq};

const DEFAULT_STEP_RATIO: f32 = 0.5;

impl CompressModel for DepletingModel {
    fn build_for_compress(data: &[u8], alphabet: &[u8]) -> (Self, Vec<u8>) {
        let counts = Self::build_raw_counts(data, alphabet);
        let meta: Vec<u8> = counts.iter().flat_map(|c| c.to_le_bytes()).collect();
        (Self::new_with_alphabet_and_counts(alphabet, &counts), meta)
    }

    fn build_from_header(
        alphabet: &[u8],
        _additions: HashMap<u32, u8>,
        model_metadata: &[u8],
    ) -> Self {
        let counts = decode_model_freq(model_metadata, alphabet.len());
        Self::new_with_alphabet_and_counts(alphabet, &counts)
    }
}

impl CompressModel for LookaheadModel {
    fn build_for_compress(data: &[u8], alphabet: &[u8]) -> (Self, Vec<u8>) {
        let counts = DepletingModel::build_raw_counts(data, alphabet);
        let ratio_byte = (DEFAULT_STEP_RATIO * 255.0).round() as u8;
        let quantized_ratio = ratio_byte as f32 / 255.0;
        let mut meta = vec![ratio_byte];
        meta.extend(counts.iter().flat_map(|c| c.to_le_bytes()));
        let model = Self::new_with_alphabet_and_counts(alphabet, &counts, quantized_ratio);
        (model, meta)
    }

    fn build_from_header(
        alphabet: &[u8],
        _additions: HashMap<u32, u8>,
        model_metadata: &[u8],
    ) -> Self {
        let ratio_byte = model_metadata[0];
        let step_ratio = ratio_byte as f32 / 255.0;
        let counts = decode_model_freq(&model_metadata[1..], alphabet.len());
        Self::new_with_alphabet_and_counts(alphabet, &counts, step_ratio)
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use arithmetic_coding::Model;

    #[test]
    fn depleting_decrements_remaining() {
        let alphabet = vec![b'A', b'B', b'C'];
        let counts = vec![3, 2, 1]; // A×3, B×2, C×1
        let mut model = DepletingModel::new_with_alphabet_and_counts(&alphabet, &counts);

        assert_eq!(model.remaining, vec![3, 2, 1]);
        model.update(Some(&b'A'), 0);
        assert_eq!(model.remaining, vec![2, 2, 1]);
        model.update(Some(&b'B'), 1);
        assert_eq!(model.remaining, vec![2, 1, 1]);
    }

    #[test]
    fn depleting_zero_remaining_gets_zero_range() {
        let alphabet = vec![b'A', b'B'];
        let counts = vec![2, 1]; // A×2, B×1
        let mut model = DepletingModel::new_with_alphabet_and_counts(&alphabet, &counts);

        model.update(Some(&b'B'), 0);
        assert_eq!(model.remaining[1], 0);

        let range = model.probability(Some(&b'B'), 1).unwrap();
        assert_eq!(
            range.start, range.end,
            "depleted symbol should have zero-width range"
        );
    }

    #[test]
    fn depleting_excludes_depleted_symbols() {
        let alphabet = vec![b'A', b'B', b'C'];
        let counts = vec![3, 2, 1];
        let mut model = DepletingModel::new_with_alphabet_and_counts(&alphabet, &counts);

        model.update(Some(&b'C'), 0);

        let range_c = model.probability(Some(&b'C'), 1).unwrap();
        assert_eq!(
            range_c.start, range_c.end,
            "C should be excluded after its single occurrence is consumed"
        );

        let range_a = model.probability(Some(&b'A'), 1).unwrap();
        assert!(
            range_a.end - range_a.start > 0,
            "A should still have probability mass"
        );
    }

    #[test]
    fn depleting_last_symbol_uses_minimal_bits() {
        let alphabet = vec![b'X'];
        let counts = vec![5];
        let mut model = DepletingModel::new_with_alphabet_and_counts(&alphabet, &counts);

        for i in 0..5 {
            let range = model.probability(Some(&b'X'), i).unwrap();
            assert_eq!(range.start, 0);
            assert!(range.end > 0);
            model.update(Some(&b'X'), i);
        }
    }

    #[test]
    fn depleting_symbol_lookup_roundtrip() {
        let alphabet = vec![b'A', b'B', b'C'];
        let counts = vec![3, 2, 1];
        let mut model = DepletingModel::new_with_alphabet_and_counts(&alphabet, &counts);

        for &byte in &alphabet {
            let range = model.probability(Some(&byte), 0).unwrap();
            let mid = (range.start + range.end) / 2;
            let decoded = model.symbol(mid, 0);
            assert_eq!(
                decoded,
                Some(byte),
                "symbol lookup should roundtrip for {byte}"
            );
        }
    }

    #[test]
    fn lookahead_ratio_zero_is_pure_adaptive() {
        let alphabet = vec![b'A', b'B'];
        let counts = vec![5, 5];
        let mut model = LookaheadModel::new_with_alphabet_and_counts(&alphabet, &counts, 0.0);

        let range_a = model.probability(Some(&b'A'), 0).unwrap();
        let range_b = model.probability(Some(&b'B'), 0).unwrap();
        let width_a = range_a.end - range_a.start;
        let width_b = range_b.end - range_b.start;
        assert_eq!(
            width_a, width_b,
            "at ratio=0.0 with uniform prior, both should be equal"
        );
    }

    #[test]
    fn lookahead_ratio_one_behaves_like_depleting() {
        let alphabet = vec![b'A', b'B'];
        let counts = vec![3, 1];
        let mut model = LookaheadModel::new_with_alphabet_and_counts(&alphabet, &counts, 1.0);

        model.update(Some(&b'B'), 0);

        let range_b = model.probability(Some(&b'B'), 1).unwrap();
        assert_eq!(
            range_b.start, range_b.end,
            "at ratio=1.0, depleted symbol should have zero width"
        );
    }

    #[test]
    fn lookahead_symbol_lookup_roundtrip() {
        let alphabet = vec![b'A', b'B', b'C'];
        let counts = vec![3, 2, 1];
        let mut model = LookaheadModel::new_with_alphabet_and_counts(&alphabet, &counts, 0.5);

        for &byte in &alphabet {
            let range = model.probability(Some(&byte), 0).unwrap();
            if range.start < range.end {
                let mid = (range.start + range.end) / 2;
                let decoded = model.symbol(mid, 0);
                assert_eq!(
                    decoded,
                    Some(byte),
                    "symbol lookup should roundtrip for {byte}"
                );
            }
        }
    }

    #[test]
    fn compress_model_roundtrip_depleting() {
        let data = b"AABBBCCCCC";
        let alphabet = vec![b'A', b'B', b'C'];

        let (model, meta) = DepletingModel::build_for_compress(data, &alphabet);
        let model2 = DepletingModel::build_from_header(&alphabet, HashMap::new(), &meta);

        assert_eq!(model.remaining, model2.remaining);
        assert_eq!(model.num_slots, model2.num_slots);
    }

    #[test]
    fn compress_model_roundtrip_lookahead() {
        let data = b"AABBBCCCCC";
        let alphabet = vec![b'A', b'B', b'C'];

        let (_model, meta) = LookaheadModel::build_for_compress(data, &alphabet);
        let model2 = LookaheadModel::build_from_header(&alphabet, HashMap::new(), &meta);

        let expected_ratio = DEFAULT_STEP_RATIO;
        assert!((model2.step_ratio - expected_ratio).abs() < 0.005);
    }
}
