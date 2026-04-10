use std::ops::Range;

use super::super::ALPHABET_SIZE;

#[inline(always)]
fn lsb(i: usize) -> usize {
    i & i.wrapping_neg()
}

#[derive(Clone)]
pub(super) struct FenwickTree {
    tree: Vec<u32>,
    num_slots: usize,
}

impl FenwickTree {
    pub(super) fn uniform(num_slots: usize, init: u32) -> Self {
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

    pub(super) fn rebuild(&mut self, counts: &[u32]) {
        self.tree = Self::build_from_slice(counts, self.num_slots);
    }

    #[inline]
    pub(super) fn prefix_sum(&self, mut i: usize) -> u32 {
        let mut s = 0u32;
        while i > 0 {
            s += self.tree[i];
            i -= lsb(i);
        }
        s
    }

    #[inline]
    pub(super) fn update(&mut self, mut i: usize, delta: u32) {
        while i <= self.num_slots {
            self.tree[i] += delta;
            i += lsb(i);
        }
    }

    #[inline]
    pub(super) fn range(&self, slot: usize) -> Range<u32> {
        let low = self.prefix_sum(slot);
        let high = self.prefix_sum(slot + 1);
        low..high
    }

    #[inline]
    pub(super) fn total(&self) -> u32 {
        self.prefix_sum(self.num_slots)
    }

    pub(super) fn find_slot(&self, mut value: u32) -> usize {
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

pub(super) fn build_fenwick_alphabet(
    alphabet: &[u8],
) -> ([u16; ALPHABET_SIZE], Vec<u8>, usize) {
    let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
    let slot_to_byte: Vec<u8> = alphabet.to_vec();
    let num_slots = alphabet.len();
    for (i, &b) in alphabet.iter().enumerate() {
        byte_to_slot[b as usize] = i as u16;
    }
    (byte_to_slot, slot_to_byte, num_slots)
}

pub(super) struct ContextEntry {
    pub(super) tree: FenwickTree,
    pub(super) counts: Vec<u32>,
}

impl ContextEntry {
    pub(super) fn uniform(num_slots: usize) -> Self {
        Self {
            tree: FenwickTree::uniform(num_slots, 1),
            counts: vec![1u32; num_slots],
        }
    }

    pub(super) fn rescale(&mut self) {
        for c in self.counts.iter_mut() {
            *c = (*c / 2).max(1);
        }
        self.tree.rebuild(&self.counts);
    }
}
