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
//! ## Probability blend
//!
//! At each step two levels are blended with **Method D escape** and
//! **full exclusion**:
//!
//! | Level | Context                            | Notes                            |
//! |-------|------------------------------------|----------------------------------|
//! | L1    | current trie node's counts         | primary / richest signal         |
//! | L0    | global Laplace fallback            | ensures every slot has mass > 0  |
//!
//! When the current node is at root (empty phrase) L1 and L0 coincide — the
//! root counts *are* the global unigram distribution — so the model
//! automatically degrades to order-0 at phrase boundaries.
//!
//! ## Memory layout
//!
//! | Structure             | Size                                            |
//! |-----------------------|-------------------------------------------------|
//! | Root counts (L0)      | `num_slots × 2 B` ≈ 514 B (N = 256)            |
//! | Trie nodes (L1)       | ≤ [`MAX_TRIE_NODES`] × (counts + children)      |
//! |                       | counts: `num_slots × 2 B`                       |
//! |                       | children: `HashMap<u8, u32>` ≈ sparse            |
//! | Total (N=256, 500K)   | ≈ **257 MB** counts + ≈ 20 MB children          |
//!
//! New trie nodes beyond [`MAX_TRIE_NODES`] are silently dropped: the
//! current node is reset to root without creating a child.  Both encoder
//! and decoder apply this cap identically, so synchrony is preserved.
//!
//! ## Credit
//!
//! Range-coding stage: `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.
//! LZ78 algorithm: Abraham Lempel & Jacob Ziv (1978).

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

/// Maximum number of trie nodes (including root).
///
/// Each node costs roughly `num_slots × 2` bytes for its count vector plus
/// sparse `HashMap<u8, u32>` children.  At N = 256 and 500 000 nodes the
/// count arrays alone occupy ≈ 257 MB — well under the 8 GB limit.
pub const MAX_TRIE_NODES: usize = 500_000;

/// Denominator cap shared across all models in this crate.
pub const MAX_DENOM: u32 = 1 << 14;

/// Fixed-point fractional bits for blend-weight arithmetic.
const FP_BITS: u32 = 24;

/// 1.0 in fixed-point.
const FP_ONE: u64 = 1u64 << FP_BITS;

// ── Active-alphabet helpers ──────────────────────────────────────────────────

/// Returns a `[bool; 256]` presence mask; `mask[b]` is `true` iff byte `b`
/// appears at least once in `data`.
pub fn active_mask_from_data(data: &[u8]) -> [bool; 256] {
    let mut mask = [false; 256];
    for &b in data {
        mask[b as usize] = true;
    }
    mask
}

/// Encodes an active-byte mask as a `[u32; 256]` header table.
pub fn mask_to_freq(mask: &[bool; 256]) -> [u32; 256] {
    let mut freq = [0u32; 256];
    for (i, &active) in mask.iter().enumerate() {
        freq[i] = active as u32;
    }
    freq
}

/// Reconstructs an active-byte mask from a header frequency table.
pub fn freq_to_mask(freq: &[u32; 256]) -> [bool; 256] {
    let mut mask = [false; 256];
    for (i, &f) in freq.iter().enumerate() {
        mask[i] = f != 0;
    }
    mask
}

// ── Trie node ────────────────────────────────────────────────────────────────

/// One node in the LZ78 phrase trie.
///
/// Stores the observed frequency of each coding slot (byte or EOF) following
/// this context phrase, plus a sparse map of byte → child-node index.
struct TrieNode {
    /// Per-slot occurrence counts (raw, Laplace-free; starts at 0).
    counts: Vec<u16>,
    /// Number of distinct slots seen at least once.
    unique: u16,
    /// Sum of all counts.
    total: u32,
    /// `byte → child_node_idx` in the flat [`Lz78Model::nodes`] vector.
    ///
    /// Uses a `HashMap` so that the full 256-slot children array is not
    /// allocated until actually needed (sparse = lower memory).
    children: HashMap<u8, u32>,
}

impl TrieNode {
    fn new_empty(num_slots: usize) -> Self {
        Self {
            counts: vec![0u16; num_slots],
            unique: 0,
            total: 0,
            children: HashMap::new(),
        }
    }

    fn update(&mut self, slot: usize) {
        if self.total >= MAX_DENOM {
            for c in self.counts.iter_mut() {
                if *c > 0 {
                    *c = (*c / 2).max(1);
                }
            }
            self.total = self.counts.iter().map(|&c| c as u32).sum();
        }
        if self.counts[slot] == 0 {
            self.unique += 1;
        }
        self.counts[slot] += 1;
        self.total += 1;
    }
}

// ── LZ78 model ───────────────────────────────────────────────────────────────

/// LZ78 trie probability model.
///
/// Builds a phrase trie online; the current trie node's frequency distribution
/// conditions each symbol's probability.  The model degrades gracefully to
/// order-0 at phrase boundaries (when `current_node == 0` = root).
///
/// Construct with [`Lz78Model::new_with_active`] for compression and
/// decompression (both sides must receive the same active-byte mask).  Use
/// [`Lz78Model::new`] in unit tests.
pub struct Lz78Model {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` = inactive.
    byte_to_slot: [u16; 256],
    /// Maps slot index → raw byte value (length = `num_slots − 1`).
    slot_to_byte: Vec<u8>,

    /// Flat storage for all trie nodes.  Root is at index 0.
    nodes: Vec<TrieNode>,
    /// Index of the current trie node (the active phrase-prefix context).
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
    pub fn new_with_active(active: &[bool; 256]) -> Self {
        let mut byte_to_slot = [u16::MAX; 256];
        let mut slot_to_byte = Vec::new();
        for (b, &is_active) in active.iter().enumerate() {
            if is_active {
                byte_to_slot[b] = slot_to_byte.len() as u16;
                slot_to_byte.push(b as u8);
            }
        }
        let num_slots = slot_to_byte.len() + 1; // +1 for EOF sentinel

        // Pre-allocate root node (index 0).
        let root = TrieNode::new_empty(num_slots);
        let mut nodes = Vec::with_capacity(1024);
        nodes.push(root);

        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,
            nodes,
            current_node: 0,
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Constructs a model covering all 256 byte values plus EOF.
    ///
    /// Intended for unit tests.  For compression / decompression use
    /// [`new_with_active`](Self::new_with_active).
    pub fn new() -> Self {
        Self::new_with_active(&[true; 256])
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

        let mut blend_arr = [0u64; 257];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; 257];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        // ── L1: current node (phrase-context) ───────────────────────────────
        if self.current_node != 0 {
            let node = &self.nodes[self.current_node];
            let (active_unique, active_total) = count_active_node(node, excl, ns);
            if active_unique > 0 {
                let esc_fp = (active_unique as u64 * FP_ONE) / (active_total as u64 + 1);
                let match_w = (weight * (FP_ONE - esc_fp)) >> FP_BITS;
                let at = active_total as u64;
                for s in 0..ns {
                    if !excl[s] && node.counts[s] > 0 {
                        blend[s] += match_w * node.counts[s] as u64 / at;
                        excl[s] = true;
                    }
                }
                weight = (weight * esc_fp) >> FP_BITS;
            }
        }

        // ── L0: root counts (global fallback) ───────────────────────────────
        if weight > 0 {
            let root = &self.nodes[0];
            let mut active_total_0: u64 = 0;
            for s in 0..ns {
                if !excl[s] {
                    // Add 1 for Laplace smoothing at the root level.
                    active_total_0 += root.counts[s] as u64 + 1;
                }
            }
            for s in 0..ns {
                if !excl[s] {
                    let smoothed = root.counts[s] as u64 + 1;
                    blend[s] += weight * smoothed / active_total_0;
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

        // Update the current node's counts.
        self.nodes[self.current_node].update(slot);

        // For EOF we do not extend the trie — just reset to root.
        let b = match symbol {
            None => {
                self.current_node = 0;
                return;
            }
            Some(&b) => b,
        };

        // Advance or create trie child.
        let child_idx = self.nodes[self.current_node].children.get(&b).copied();

        match child_idx {
            Some(idx) => {
                // Phrase continues: move deeper into the trie.
                self.current_node = idx as usize;
            }
            None => {
                // New phrase boundary.
                if self.nodes.len() < MAX_TRIE_NODES {
                    let new_idx = self.nodes.len() as u32;
                    self.nodes.push(TrieNode::new_empty(self.num_slots));
                    self.nodes[self.current_node]
                        .children
                        .insert(b, new_idx);
                }
                // Reset to root for the next phrase (whether or not we added a node).
                self.current_node = 0;
            }
        }
    }
}

/// Counts non-excluded slots with non-zero count, returning `(unique, total)`.
#[inline]
fn count_active_node(node: &TrieNode, excl: &[bool], ns: usize) -> (u16, u32) {
    let mut unique: u16 = 0;
    let mut total: u32 = 0;
    for s in 0..ns {
        if !excl[s] && node.counts[s] > 0 {
            unique += 1;
            total += node.counts[s] as u32;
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
