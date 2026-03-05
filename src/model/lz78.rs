//! LZ78-trie probability model for arithmetic coding.
//!
//! Adapts the LZ78 dictionary-building algorithm (Lempel & Ziv, 1978) into a
//! conditional probability model.  The trie of previously seen phrases IS the
//! context: each trie node holds a frequency distribution over the bytes that
//! have followed the corresponding phrase prefix, and the arithmetic coder
//! uses that distribution to encode the next symbol.
//!
//! ## LZ78 phrase parsing, repurposed as a context model
//!
//! Classic LZ78 encodes `(parent_phrase_index, new_byte)` pairs.  Here we
//! keep the same trie but, instead of emitting index/byte pairs, we pass the
//! per-node byte frequencies directly to the range coder:
//!
//! ```text
//! State:  current_node  (starts at root = 0)
//!
//! For each byte b to encode / decode:
//!   1.  Use current_node.counts  as the probability distribution.
//!   2.  Arithmetic-code b with that distribution.
//!   3.  current_node.counts[b]  += 1  (adapt).
//!   4.  If b ∈ children(current_node):  current_node ← child(b)   (extend phrase)
//!       Else:                           add child; current_node ← root  (new phrase)
//! ```
//!
//! Both encoder and decoder execute the same state machine, so they remain
//! perfectly synchronised without any side channel.
//!
//! ## Memory layout — Structure of Arrays (SoA)
//!
//! The trie is stored as four parallel vectors rather than a vector of
//! `TrieNode` structs.  Each vector is indexed by node id.
//!
//! | Field            | Element type | Notes                                        |
//! |------------------|--------------|----------------------------------------------|
//! | `node_counts`    | `u16`        | flat, stride = `num_slots`; one allocation   |
//! | `node_unique`    | `u16`        | distinct non-zero slots per node             |
//! | `node_total`     | `u32`        | sum of counts per node                       |
//! | `node_children`  | `HashMap<u8,u32>` | sparse child map per node              |
//!
//! The key optimisation versus an AoS layout (`Vec<TrieNode>` with
//! `counts: Vec<u16>`) is that `node_counts` is a **single allocation** no
//! matter how many nodes are created.  With 500 000 nodes at N = 256 active
//! bytes the old design caused 500 000 individual heap allocations for the
//! count vectors; the SoA design replaces all of those with one allocation of
//! 500 000 × 257 × 2 B ≈ 257 MB.
//!
//! ## Probability blend
//!
//! At each step two levels are blended with **Method D escape** and
//! **full exclusion**:
//!
//! | Level | Context                            | Notes                            |
//! |-------|------------------------------------|----------------------------------|
//! | L1    | current trie node's counts         | primary / richest signal         |
//! | L0    | root node's counts (Laplace +1)    | ensures every slot has mass > 0  |
//!
//! When the current node is at root (empty phrase) L1 and L0 coincide — the
//! root counts *are* the global unigram distribution — so the model
//! automatically degrades to order-0 at phrase boundaries.
//!
//! ## Credit
//!
//! Range-coding stage: `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.
//! LZ78 algorithm: Abraham Lempel & Jacob Ziv (1978).

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

use super::{ALPHABET_SIZE, NUM_SLOTS};

/// Maximum number of trie nodes (including root).
///
/// With the SoA layout the only truly large allocation is `node_counts`:
/// `MAX_TRIE_NODES × num_slots × 2 B`.  At N = 256, 500 000 nodes
/// that equals ≈ 257 MB — well under the 8 GB limit.
pub const MAX_TRIE_NODES: usize = 500_000;

/// Denominator cap shared across all models in this crate.
pub const MAX_DENOM: u32 = 1 << 14;

/// Fixed-point fractional bits for blend-weight arithmetic.
const FP_BITS: u32 = 24;

/// 1.0 in fixed-point.
const FP_ONE: u64 = 1u64 << FP_BITS;

// ── Active-alphabet helpers ──────────────────────────────────────────────────

/// Returns a `[bool; ALPHABET_SIZE]` presence mask; `mask[b]` is `true` iff byte `b`
/// appears at least once in `data`.
pub fn active_mask_from_data(data: &[u8]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for &b in data {
        mask[b as usize] = true;
    }
    mask
}

/// Encodes an active-byte mask as a `[u32; ALPHABET_SIZE]` header table.
pub fn mask_to_freq(mask: &[bool; ALPHABET_SIZE]) -> [u32; ALPHABET_SIZE] {
    let mut freq = [0u32; ALPHABET_SIZE];
    for (i, &active) in mask.iter().enumerate() {
        freq[i] = active as u32;
    }
    freq
}

/// Reconstructs an active-byte mask from a header frequency table.
pub fn freq_to_mask(freq: &[u32; ALPHABET_SIZE]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for (i, &f) in freq.iter().enumerate() {
        mask[i] = f != 0;
    }
    mask
}

// ── LZ78 model (Structure of Arrays) ─────────────────────────────────────────

/// LZ78 trie probability model.
///
/// Builds a phrase trie online; the current trie node's frequency distribution
/// conditions each symbol's probability.  The model degrades gracefully to
/// order-0 at phrase boundaries (when `current_node == 0` = root).
///
/// The trie is stored as four parallel vectors (Structure of Arrays) to avoid
/// the per-node heap allocation for count vectors that an AoS layout would
/// incur.  See the module-level memory-layout table for details.
///
/// Construct with [`Lz78Model::new_with_active`] for compression and
/// decompression (both sides must receive the same active-byte mask).  Use
/// [`Lz78Model::new`] in unit tests.
pub struct Lz78Model {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` = inactive.
    byte_to_slot: [u16; ALPHABET_SIZE],
    /// Maps slot index → raw byte value (length = `num_slots − 1`).
    slot_to_byte: Vec<u8>,

    // ── Trie — Structure of Arrays ────────────────────────────────────────────
    /// All per-node slot counts in one flat allocation, indexed as
    /// `node_counts[node_id * num_slots .. (node_id + 1) * num_slots]`.
    ///
    /// This replaces the per-node `Vec<u16>` from the AoS design, collapsing
    /// N separate heap allocations into one.
    node_counts: Vec<u16>,
    /// Number of distinct non-zero slots for each node (parallel to below).
    node_unique: Vec<u16>,
    /// Sum of all counts for each node.
    node_total: Vec<u32>,
    /// Sparse `byte → child_node_id` map for each node.
    node_children: Vec<HashMap<u8, u32>>,
    /// Number of nodes currently allocated (= `node_unique.len()`).
    num_nodes: usize,

    /// Index of the current trie node (active phrase-prefix context).
    current_node: usize,

    /// Cached cumulative distribution (`cumul[i]` = sum of weights for slots `0..i`).
    cumul: Vec<u32>,
}

impl Lz78Model {
    /// Constructs a model covering only the bytes flagged `true` in `active`
    /// plus the EOF sentinel.
    ///
    /// Both compressor and decompressor must be given the same mask so that
    /// their trie states evolve identically.
    pub fn new_with_active(active: &[bool; ALPHABET_SIZE]) -> Self {
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::new();
        for (b, &is_active) in active.iter().enumerate() {
            if is_active {
                byte_to_slot[b] = slot_to_byte.len() as u16;
                slot_to_byte.push(b as u8);
            }
        }
        let num_slots = slot_to_byte.len() + 1; // +1 for EOF sentinel

        // Reserve capacity for the root node (index 0).
        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,
            node_counts: Vec::with_capacity(num_slots * 1024),
            node_unique: Vec::with_capacity(1024),
            node_total: Vec::with_capacity(1024),
            node_children: Vec::with_capacity(1024),
            num_nodes: 0,
            current_node: 0,
            cumul: vec![0u32; num_slots + 1],
        };
        model.push_node(); // root node at index 0
        model.rebuild_cumul();
        model
    }

    /// Constructs a model covering all 256 byte values plus EOF.
    ///
    /// Intended for unit tests.  For compression / decompression use
    /// [`new_with_active`](Self::new_with_active).
    pub fn new() -> Self {
        Self::new_with_active(&[true; ALPHABET_SIZE])
    }

    /// Appends a new all-zero node, returning its index.
    #[inline]
    fn push_node(&mut self) -> usize {
        let idx = self.num_nodes;
        self.node_counts
            .extend(std::iter::repeat(0u16).take(self.num_slots));
        self.node_unique.push(0);
        self.node_total.push(0);
        self.node_children.push(HashMap::new());
        self.num_nodes += 1;
        idx
    }

    /// Returns the count slice for `node`.
    #[inline]
    fn counts_of(&self, node: usize) -> &[u16] {
        let base = node * self.num_slots;
        &self.node_counts[base..base + self.num_slots]
    }

    /// Increments the count for `slot` in `node`, rescaling first if needed.
    #[inline]
    fn update_node(&mut self, node: usize, slot: usize) {
        if self.node_total[node] >= MAX_DENOM {
            let base = node * self.num_slots;
            let ns = self.num_slots;
            let mut new_total = 0u32;
            for i in 0..ns {
                let c = &mut self.node_counts[base + i];
                if *c > 0 {
                    *c = (*c / 2).max(1);
                    new_total += *c as u32;
                }
            }
            self.node_total[node] = new_total;
            // unique is unchanged because .max(1) keeps all non-zero counts non-zero
        }
        let c = &mut self.node_counts[node * self.num_slots + slot];
        if *c == 0 {
            self.node_unique[node] += 1;
        }
        *c += 1;
        self.node_total[node] += 1;
    }

    /// Rebuilds the cumulative distribution from the current trie node.
    ///
    /// Uses a two-level Method D blend with full exclusion:
    ///   - L1: current trie node's counts (direct phrase-context signal).
    ///   - L0: root node's counts (global unigram Laplace-like fallback).
    ///
    /// When `current_node == 0` (root), L1 and L0 are the same node and the
    /// blend naturally collapses to a single-level distribution.
    fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; NUM_SLOTS];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; NUM_SLOTS];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        // ── L1: current node (phrase-context) ───────────────────────────────
        if self.current_node != 0 {
            let (active_unique, active_total) =
                count_active_soa(self.counts_of(self.current_node), excl, ns);
            if active_unique > 0 {
                let esc_fp = (active_unique as u64 * FP_ONE) / (active_total as u64 + 1);
                let match_w = (weight * (FP_ONE - esc_fp)) >> FP_BITS;
                let at = active_total as u64;
                let cur_counts = self.counts_of(self.current_node);
                for s in 0..ns {
                    if !excl[s] && cur_counts[s] > 0 {
                        blend[s] += match_w * cur_counts[s] as u64 / at;
                        excl[s] = true;
                    }
                }
                weight = (weight * esc_fp) >> FP_BITS;
            }
        }

        // ── L0: root counts (global fallback with Laplace +1) ───────────────
        if weight > 0 {
            let root_counts = self.counts_of(0);
            let mut active_total_0: u64 = 0;
            for s in 0..ns {
                if !excl[s] {
                    active_total_0 += root_counts[s] as u64 + 1;
                }
            }
            let root_counts = self.counts_of(0); // re-borrow after loop
            for s in 0..ns {
                if !excl[s] {
                    blend[s] += weight * (root_counts[s] as u64 + 1) / active_total_0;
                }
            }
        }

        // ── Scale to integers ────────────────────────────────────────────────
        let blend_total: u64 = blend[..ns].iter().sum();
        let budget = MAX_DENOM as u64 - ns as u64;

        self.cumul[0] = 0;
        for i in 0..ns {
            let scaled = if blend_total > 0 {
                1 + ((blend[i] * budget) / blend_total) as u32
            } else {
                1
            };
            self.cumul[i + 1] = self.cumul[i] + scaled;
        }

        debug_assert!(
            self.cumul[ns] <= MAX_DENOM,
            "lz78: denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM,
        );
    }

    /// Updates the trie and advances the current-node pointer.
    fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };

        self.update_node(self.current_node, slot);

        // For EOF, do not extend the trie — just reset to root.
        let b = match symbol {
            None => {
                self.current_node = 0;
                return;
            }
            Some(&b) => b,
        };

        // Advance trie state or create a new child.
        let child_idx = self.node_children[self.current_node].get(&b).copied();

        match child_idx {
            Some(idx) => {
                self.current_node = idx as usize;
            }
            None => {
                if self.num_nodes < MAX_TRIE_NODES {
                    let new_idx = self.push_node() as u32;
                    self.node_children[self.current_node].insert(b, new_idx);
                }
                self.current_node = 0;
            }
        }
    }
}

/// Counts non-excluded slots with non-zero count in a flat count slice,
/// returning `(active_unique, active_total)`.
#[inline]
fn count_active_soa(counts: &[u16], excl: &[bool], ns: usize) -> (u16, u32) {
    let mut unique: u16 = 0;
    let mut total: u32 = 0;
    for s in 0..ns {
        if !excl[s] && counts[s] > 0 {
            unique += 1;
            total += counts[s] as u32;
        }
    }
    (unique, total)
}

impl Default for Lz78Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for Lz78Model {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let idx = self.cumul.partition_point(|&c| c <= value).saturating_sub(1);
        if idx < self.num_slots - 1 {
            Some(self.slot_to_byte[idx])
        } else {
            None
        }
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn update(&mut self, symbol: Option<&u8>) {
        self.update_tables_and_advance(symbol);
        self.rebuild_cumul();
    }
}
