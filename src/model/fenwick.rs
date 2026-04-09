//! Adaptive models backed by Fenwick trees (Binary Indexed Trees).
//!
//! Credit: Jordan – <https://crates.io/crates/arithmetic-coding>
//! Fenwick tree design inspired by the `fenwick-model` crate by danieleades.

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

use super::ALPHABET_SIZE;

pub const MAX_DENOM: u32 = 1 << 14;

// ── Low-level Fenwick tree helpers ────────────────────────────────────────────

#[inline(always)]
fn lsb(i: usize) -> usize {
    i & i.wrapping_neg()
}

#[derive(Clone)]
struct FenwickTree {
    tree: Vec<u32>,
    num_slots: usize,
}

impl FenwickTree {
    fn uniform(num_slots: usize, init: u32) -> Self {
        let counts: Vec<u32> = vec![init; num_slots];
        Self {
            tree: Self::build_from_slice(&counts, num_slots),
            num_slots,
        }
    }

    fn build_from_slice(counts: &[u32], num_slots: usize) -> Vec<u32> {
        let mut tree = vec![0u32; num_slots + 1];
        for i in 1..=num_slots {
            tree[i] += counts[i - 1];
            let parent = i + lsb(i);
            if parent <= num_slots {
                let v = tree[i];
                tree[parent] += v;
            }
        }
        tree
    }

    fn rebuild(&mut self, counts: &[u32]) {
        self.tree = Self::build_from_slice(counts, self.num_slots);
    }

    #[inline]
    fn prefix_sum(&self, mut i: usize) -> u32 {
        let mut s = 0u32;
        while i > 0 {
            s += self.tree[i];
            i -= lsb(i);
        }
        s
    }

    #[inline]
    fn update(&mut self, mut i: usize, delta: u32) {
        while i <= self.num_slots {
            self.tree[i] += delta;
            i += lsb(i);
        }
    }

    #[inline]
    fn range(&self, slot: usize) -> Range<u32> {
        let low = self.prefix_sum(slot);
        let high = self.prefix_sum(slot + 1);
        low..high
    }

    #[inline]
    fn total(&self) -> u32 {
        self.prefix_sum(self.num_slots)
    }

    fn find_slot(&self, mut value: u32) -> usize {
        debug_assert!(value < self.total(), "value out of range");

        let mut pos = 0usize;
        let mut bit = {
            let mut b = 1usize;
            while b <= self.num_slots {
                b <<= 1;
            }
            b >> 1
        };

        while bit > 0 {
            let next = pos + bit;
            if next <= self.num_slots && self.tree[next] <= value {
                pos = next;
                value -= self.tree[next];
            }
            bit >>= 1;
        }
        pos
    }
}

fn build_fenwick_alphabet(alphabet: &[u8]) -> ([u16; ALPHABET_SIZE], Vec<u8>, usize) {
    let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
    let slot_to_byte: Vec<u8> = alphabet.to_vec();
    let num_slots = alphabet.len();
    for (i, &b) in alphabet.iter().enumerate() {
        byte_to_slot[b as usize] = i as u16;
    }
    (byte_to_slot, slot_to_byte, num_slots)
}

// ── FenwickOrder0Model ────────────────────────────────────────────────────────

pub struct FenwickOrder0Model {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    counts: Vec<u32>,
    tree: FenwickTree,
}

impl FenwickOrder0Model {
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_fenwick_alphabet(alphabet);
        Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            counts: vec![1u32; num_slots],
            tree: FenwickTree::uniform(num_slots, 1),
        }
    }

    fn rescale(&mut self) {
        for c in self.counts.iter_mut() {
            *c = (*c / 2).max(1);
        }
        self.tree.rebuild(&self.counts);
    }
}

impl Default for FenwickOrder0Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for FenwickOrder0Model {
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
            .expect("EOF not supported");
        Ok(self.tree.range(slot))
    }

    fn max_denominator(&mut self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&mut self) -> u32 {
        self.tree.total()
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        let slot = self.tree.find_slot(value);
        Some(self.slot_to_byte[slot])
    }

    fn update(&mut self, symbol: Option<&u8>, _index: u32) {
        if self.tree.total() >= MAX_DENOM {
            self.rescale();
        }
        let slot = symbol
            .map(|&b| self.byte_to_slot[b as usize] as usize)
            .expect("EOF not supported");
        self.counts[slot] += 1;
        self.tree.update(slot + 1, 1);
    }

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> HashMap<u32, u8> {
        HashMap::new()
    }
}

// ── FenwickOrder1Model ────────────────────────────────────────────────────────

pub struct FenwickOrder1Model {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    trees: Vec<FenwickTree>,
    counts: Vec<Vec<u32>>,
    context: usize,
}

impl FenwickOrder1Model {
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_fenwick_alphabet(alphabet);
        let trees: Vec<FenwickTree> = (0..ALPHABET_SIZE)
            .map(|_| FenwickTree::uniform(num_slots, 1))
            .collect();
        let counts: Vec<Vec<u32>> = (0..ALPHABET_SIZE)
            .map(|_| vec![1u32; num_slots])
            .collect();
        Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            trees,
            counts,
            context: 0,
        }
    }

    fn rescale_context(&mut self, ctx: usize) {
        for c in self.counts[ctx].iter_mut() {
            *c = (*c / 2).max(1);
        }
        self.trees[ctx].rebuild(&self.counts[ctx]);
    }
}

impl Default for FenwickOrder1Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for FenwickOrder1Model {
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
            .expect("EOF not supported");
        Ok(self.trees[self.context].range(slot))
    }

    fn max_denominator(&mut self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&mut self) -> u32 {
        self.trees[self.context].total()
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        let slot = self.trees[self.context].find_slot(value);
        Some(self.slot_to_byte[slot])
    }

    fn update(&mut self, symbol: Option<&u8>, _index: u32) {
        let ctx = self.context;
        if self.trees[ctx].total() >= MAX_DENOM {
            self.rescale_context(ctx);
        }
        let slot = symbol
            .map(|&b| self.byte_to_slot[b as usize] as usize)
            .expect("EOF not supported");
        self.counts[ctx][slot] += 1;
        self.trees[ctx].update(slot + 1, 1);

        if let Some(&b) = symbol {
            self.context = b as usize;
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

// ── FenwickOrder2Model ────────────────────────────────────────────────────────

struct ContextEntry {
    tree: FenwickTree,
    counts: Vec<u32>,
}

impl ContextEntry {
    fn uniform(num_slots: usize) -> Self {
        Self {
            tree: FenwickTree::uniform(num_slots, 1),
            counts: vec![1u32; num_slots],
        }
    }

    fn rescale(&mut self) {
        for c in self.counts.iter_mut() {
            *c = (*c / 2).max(1);
        }
        self.tree.rebuild(&self.counts);
    }
}

pub struct FenwickOrder2Model {
    byte_to_slot: [u16; ALPHABET_SIZE],
    slot_to_byte: Vec<u8>,
    num_slots: usize,
    contexts: HashMap<u16, ContextEntry>,
    context: u16,
    last_byte: Option<u8>,
}

impl FenwickOrder2Model {
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_fenwick_alphabet(alphabet);
        Self {
            byte_to_slot,
            slot_to_byte,
            num_slots,
            contexts: HashMap::new(),
            context: 0,
            last_byte: None,
        }
    }

    fn entry(&mut self) -> &mut ContextEntry {
        let ns = self.num_slots;
        self.contexts
            .entry(self.context)
            .or_insert_with(|| ContextEntry::uniform(ns))
    }

    fn entry_ref(&self) -> Option<&ContextEntry> {
        self.contexts.get(&self.context)
    }
}

impl Default for FenwickOrder2Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for FenwickOrder2Model {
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
            .expect("EOF not supported");
        match self.entry_ref() {
            Some(e) => Ok(e.tree.range(slot)),
            None => Ok(slot as u32..slot as u32 + 1),
        }
    }

    fn max_denominator(&mut self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&mut self) -> u32 {
        self.entry_ref()
            .map(|e| e.tree.total())
            .unwrap_or(self.num_slots as u32)
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        match self.entry_ref() {
            Some(e) => {
                let slot = e.tree.find_slot(value);
                Some(self.slot_to_byte[slot])
            }
            None => Some(self.slot_to_byte[value as usize]),
        }
    }

    fn update(&mut self, symbol: Option<&u8>, _index: u32) {
        let entry = self.entry();
        if entry.tree.total() >= MAX_DENOM {
            entry.rescale();
        }
        let b = *symbol.expect("EOF not supported");
        let slot = self.byte_to_slot[b as usize] as usize;
        let entry = self.entry();
        entry.counts[slot] += 1;
        entry.tree.update(slot + 1, 1);

        let prev = self.last_byte.unwrap_or(0);
        self.context = (prev as u16) << 8 | b as u16;
        self.last_byte = Some(b);
    }

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> HashMap<u32, u8> {
        HashMap::new()
    }
}
