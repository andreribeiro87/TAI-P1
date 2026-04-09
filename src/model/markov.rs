//! Fixed-order adaptive Markov byte models for arithmetic coding.
//!
//! Credit: Jordan – <https://crates.io/crates/arithmetic-coding>

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

use super::ALPHABET_SIZE;

pub const MAX_DENOM: u32 = 1 << 14;

// ── Per-context frequency entry ───────────────────────────────────────────────

#[derive(Clone)]
struct FreqEntry {
    counts: Vec<u16>,
    cumul: Vec<u32>,
    total: u32,
    num_slots: usize,
}

impl FreqEntry {
    fn laplace(num_slots: usize) -> Self {
        let mut cumul = vec![0u32; num_slots + 1];
        for i in 0..num_slots {
            cumul[i + 1] = (i + 1) as u32;
        }
        Self {
            counts: vec![1; num_slots],
            cumul,
            total: num_slots as u32,
            num_slots,
        }
    }

    #[inline]
    fn probability(&self, slot: usize) -> Range<u32> {
        self.cumul[slot]..self.cumul[slot + 1]
    }

    #[inline]
    fn symbol(&self, value: u32) -> usize {
        self.cumul
            .partition_point(|&c| c <= value)
            .saturating_sub(1)
    }

    #[inline]
    fn update(&mut self, slot: usize) {
        if self.total >= MAX_DENOM {
            for c in self.counts.iter_mut() {
                *c = ((*c as u32) / 2).max(1) as u16;
            }
            self.cumul[0] = 0;
            for i in 0..self.num_slots {
                self.cumul[i + 1] = self.cumul[i] + self.counts[i] as u32;
            }
            self.total = self.cumul[self.num_slots];
        }
        self.counts[slot] += 1;
        self.total += 1;
        for i in (slot + 1)..=self.num_slots {
            self.cumul[i] += 1;
        }
    }
}

// ── Shared alphabet helpers ───────────────────────────────────────────────────

fn build_markov_alphabet(alphabet: &[u8]) -> ([u16; ALPHABET_SIZE], Vec<u8>, usize) {
    let num_slots = alphabet.len();
    let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
    let mut slot_to_byte = Vec::with_capacity(num_slots);
    for (i, &b) in alphabet.iter().enumerate() {
        byte_to_slot[b as usize] = i as u16;
        slot_to_byte.push(b);
    }
    (byte_to_slot, slot_to_byte, num_slots)
}

// ── Shared Model trait boilerplate ────────────────────────────────────────────

macro_rules! impl_markov_model_trait {
    ($Model:ty, $entry_fn:ident) => {
        impl Model for $Model {
            type B = u32;
            type Symbol = u8;
            type ValueError = std::convert::Infallible;

            fn probability(
                &mut self,
                symbol: Option<&u8>,
                _index: u32,
            ) -> Result<Range<u32>, Self::ValueError> {
                let slot = symbol
                    .map(|&b| self.byte_to_slot[b as usize] as usize)
                    .expect("MarkovModel: EOF not supported");
                Ok(self.$entry_fn().probability(slot))
            }

            fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
                let idx = self.$entry_fn().symbol(value);
                if idx >= self.num_slots {
                    None
                } else {
                    Some(self.slot_to_byte[idx])
                }
            }

            fn max_denominator(&mut self) -> u32 {
                MAX_DENOM
            }

            fn denominator(&mut self) -> u32 {
                self.$entry_fn().total
            }

            fn update(&mut self, symbol: Option<&u8>, _index: u32) {
                let slot = symbol
                    .map(|&b| self.byte_to_slot[b as usize] as usize)
                    .expect("MarkovModel: EOF not supported");
                self.update_impl(slot);
                if let Some(&b) = symbol {
                    self.advance_context(b);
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
    };
}

// ── Order-1 model ─────────────────────────────────────────────────────────────

pub struct Order1Model {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    tables: Box<[FreqEntry]>,
    ctx: u8,
}

impl Order1Model {
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_markov_alphabet(alphabet);
        let tables = (0..ALPHABET_SIZE)
            .map(|_| FreqEntry::laplace(num_slots))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            tables,
            ctx: 0,
        }
    }

    fn current_entry(&self) -> &FreqEntry {
        &self.tables[self.ctx as usize]
    }

    fn update_impl(&mut self, slot: usize) {
        self.tables[self.ctx as usize].update(slot);
    }

    fn advance_context(&mut self, b: u8) {
        self.ctx = b;
    }
}

impl Default for Order1Model {
    fn default() -> Self {
        Self::new()
    }
}

impl_markov_model_trait!(Order1Model, current_entry);

// ── Order-2 model ─────────────────────────────────────────────────────────────

#[inline(always)]
fn order2_key(hi: u8, lo: u8) -> usize {
    (hi as usize) * ALPHABET_SIZE + lo as usize
}

pub struct Order2Model {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    tables: Box<[FreqEntry]>,
    ctx_hi: u8,
    ctx_lo: u8,
}

impl Order2Model {
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_markov_alphabet(alphabet);
        let tables = (0..ALPHABET_SIZE * ALPHABET_SIZE)
            .map(|_| FreqEntry::laplace(num_slots))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            tables,
            ctx_hi: 0,
            ctx_lo: 0,
        }
    }

    fn current_entry(&self) -> &FreqEntry {
        &self.tables[order2_key(self.ctx_hi, self.ctx_lo)]
    }

    fn update_impl(&mut self, slot: usize) {
        self.tables[order2_key(self.ctx_hi, self.ctx_lo)].update(slot);
    }

    fn advance_context(&mut self, b: u8) {
        self.ctx_hi = self.ctx_lo;
        self.ctx_lo = b;
    }
}

impl Default for Order2Model {
    fn default() -> Self {
        Self::new()
    }
}

impl_markov_model_trait!(Order2Model, current_entry);

// ── Order-3 model ─────────────────────────────────────────────────────────────

const MAX_ORDER3_CONTEXTS: usize = 1_500_000;

pub struct Order3Model {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    tables: std::collections::HashMap<u32, FreqEntry>,
    fallback: FreqEntry,
    win: [u8; 3],
}

impl Order3Model {
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_markov_alphabet(alphabet);
        Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            tables: std::collections::HashMap::new(),
            fallback: FreqEntry::laplace(num_slots),
            win: [0; 3],
        }
    }

    #[inline(always)]
    fn context_key(&self) -> u32 {
        (self.win[0] as u32) << 16 | (self.win[1] as u32) << 8 | self.win[2] as u32
    }

    fn current_entry(&self) -> &FreqEntry {
        self.tables
            .get(&self.context_key())
            .unwrap_or(&self.fallback)
    }

    fn update_impl(&mut self, slot: usize) {
        let key = self.context_key();
        if let Some(entry) = self.tables.get_mut(&key) {
            entry.update(slot);
        } else if self.tables.len() < MAX_ORDER3_CONTEXTS {
            let mut entry = FreqEntry::laplace(self.num_slots);
            entry.update(slot);
            self.tables.insert(key, entry);
        }
    }

    fn advance_context(&mut self, b: u8) {
        self.win[0] = self.win[1];
        self.win[1] = self.win[2];
        self.win[2] = b;
    }
}

impl Default for Order3Model {
    fn default() -> Self {
        Self::new()
    }
}

impl_markov_model_trait!(Order3Model, current_entry);
