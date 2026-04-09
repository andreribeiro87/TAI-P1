//! Order-0 static model for arithmetic coding.
//!
//! Credit: Jordan – <https://crates.io/crates/arithmetic-coding>

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

use super::super::ALPHABET_SIZE;

pub const MAX_DENOM: u32 = 1 << 14;

pub struct Order0Model {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    cumul: Vec<u32>,
}

impl Order0Model {
    pub fn build_frequencies(data: &[u8], alphabet: &[u8]) -> Vec<u32> {
        let num_slots = alphabet.len();
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        for (i, &b) in alphabet.iter().enumerate() {
            byte_to_slot[b as usize] = i as u16;
        }
        let mut raw = vec![1u64; num_slots];
        for &byte in data {
            let slot = byte_to_slot[byte as usize];
            if slot != u16::MAX {
                raw[slot as usize] += 1;
            }
        }
        let raw_total: u64 = raw.iter().sum();
        let budget = (MAX_DENOM as u64) - (num_slots as u64);
        let mut freq = vec![0u32; num_slots];
        for (i, &r) in raw.iter().enumerate() {
            freq[i] = 1 + ((r * budget) / raw_total) as u32;
        }
        freq
    }

    pub fn new_with_alphabet_and_freq(alphabet: &[u8], freq: &[u32]) -> Self {
        let num_slots = alphabet.len();
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::with_capacity(num_slots);
        for (i, &b) in alphabet.iter().enumerate() {
            byte_to_slot[b as usize] = i as u16;
            slot_to_byte.push(b);
        }
        let mut cumul = vec![0u32; num_slots + 1];
        for i in 0..num_slots {
            cumul[i + 1] = cumul[i] + freq[i].max(1);
        }
        Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            cumul,
        }
    }

    pub fn new(data: &[u8]) -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        let freq = Self::build_frequencies(data, &alphabet);
        Self::new_with_alphabet_and_freq(&alphabet, &freq)
    }

    pub fn new_freq(freq: &[u32; ALPHABET_SIZE]) -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet_and_freq(&alphabet, freq)
    }
}

impl Model for Order0Model {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(
        &mut self,
        symbol: Option<&u8>,
        _index: u32,
    ) -> Result<Range<u32>, Self::ValueError> {
        let idx = symbol
            .map(|&b| self.byte_to_slot[b as usize] as usize)
            .expect("Order0Model: EOF not supported");
        Ok(self.cumul[idx]..self.cumul[idx + 1])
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

    fn max_denominator(&mut self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn denominator(&mut self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn update(&mut self, _symbol: Option<&u8>, _index: u32) {}

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> HashMap<u32, u8> {
        HashMap::new()
    }
}
