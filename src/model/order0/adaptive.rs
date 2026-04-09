//! Adaptive order-0 model for arithmetic coding.
//!
//! Credit for the arithmetic/range coding stage:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

use super::super::ALPHABET_SIZE;

const INITIAL_COUNT: u32 = 1;

pub const MAX_DENOM: u32 = 1 << 14;

pub struct AdaptiveOrder0Model {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    counts: Vec<u32>,
    cumul: Vec<u32>,
}

impl AdaptiveOrder0Model {
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let num_slots = alphabet.len();
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::with_capacity(num_slots);
        for (i, &b) in alphabet.iter().enumerate() {
            byte_to_slot[b as usize] = i as u16;
            slot_to_byte.push(b);
        }
        let counts = vec![INITIAL_COUNT; num_slots];
        let mut cumul = vec![0u32; num_slots + 1];
        for i in 0..num_slots {
            cumul[i + 1] = cumul[i] + counts[i];
        }
        Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            counts,
            cumul,
        }
    }

    fn rebuild_cumul(&mut self) {
        self.cumul[0] = 0;
        for i in 0..self.num_slots {
            self.cumul[i + 1] = self.cumul[i] + self.counts[i];
        }
    }

    fn rescale(&mut self) {
        for c in self.counts.iter_mut() {
            *c = (*c / 2).max(1);
        }
        self.rebuild_cumul();
    }
}

impl Default for AdaptiveOrder0Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for AdaptiveOrder0Model {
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
            .expect("AdaptiveOrder0Model: EOF not supported");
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
            .expect("AdaptiveOrder0Model: EOF not supported");
        self.counts[idx] += 1;
        for i in (idx + 1)..=self.num_slots {
            self.cumul[i] += 1;
        }
        if self.cumul[self.num_slots] >= MAX_DENOM {
            self.rescale();
        }
    }

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> HashMap<u32, u8> {
        HashMap::new()
    }
}
