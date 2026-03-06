//! Adaptive models backed by Fenwick trees (Binary Indexed Trees).
//!
//! A Fenwick tree stores a sequence of counts and supports two operations in
//! O(log n) time each:
//!
//! * **point update** – increment the count at a single slot.
//! * **prefix sum** – compute the cumulative frequency up to (and including) a
//!   given slot.
//!
//! Compare with the naive cumulative-array approach used by
//! [`AdaptiveOrder0Model`](super::order0::adaptive::AdaptiveOrder0Model),
//! which needs O(n) to rebuild the cumulative table on every rescale, but
//! enjoys O(1) for both `probability` and O(log n) for `symbol`.  At our
//! scale (n = 257 slots, rescale every ≈ 16 384 symbols) the difference is
//! small in practice, but the Fenwick tree is an instructive alternative and
//! performs competitively on large, highly compressible inputs where rescales
//! are rare.
//!
//! | Operation       | Naive cumul array | Fenwick tree |
//! |-----------------|:-----------------:|:------------:|
//! | `probability`   | O(1)              | O(log n)     |
//! | `symbol`        | O(log n)          | O(log n)     |
//! | point `update`  | O(n)              | O(log n)     |
//! | `rescale`       | O(n)              | O(n)         |
//!
//! ## Models
//!
//! * [`FenwickOrder0Model`] – single shared Fenwick tree; no context.
//! * [`FenwickOrder1Model`] – 256 independent Fenwick trees, one per possible
//!   last-byte context (order-1 / bigram model).
//!
//! ## Credit
//!
//! The arithmetic/range coding stage is provided by the `arithmetic-coding`
//! crate by Jordan – <https://crates.io/crates/arithmetic-coding>.
//!
//! The Fenwick tree design was inspired by the `fenwick-model` crate by
//! danieleades – <https://crates.io/crates/fenwick-model>.

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

use super::{ALPHABET_SIZE, NUM_SLOTS};

/// Fenwick tree array length (1-indexed: valid positions are `1..=NUM_SLOTS`).
const TREE_LEN: usize = NUM_SLOTS + 1;

/// Maximum allowed cumulative frequency (denominator cap).
///
/// Matches the project-wide [`crate::model::MAX_DENOM`].  The 32-bit range
/// coder keeps its internal interval above `2^16`; staying at `2^14` leaves
/// comfortable headroom for all 257 probability slots.
pub const MAX_DENOM: u32 = 1 << 14;

// ── Low-level Fenwick tree helpers ────────────────────────────────────────────

/// Stripped-down Fenwick tree over a fixed `TREE_LEN`-element `u32` array.
///
/// All indices are **1-based** internally.
#[derive(Clone)]
struct FenwickTree {
    tree: [u32; TREE_LEN],
}

impl FenwickTree {
    /// Constructs a Fenwick tree where every slot starts with count `init`.
    fn uniform(init: u32) -> Self {
        let counts = [init; NUM_SLOTS];
        Self {
            tree: Self::build(&counts),
        }
    }

    /// Builds a Fenwick tree from a raw counts slice (0-indexed, length `NUM_SLOTS`)
    /// in O(n) time.
    fn build(counts: &[u32; NUM_SLOTS]) -> [u32; TREE_LEN] {
        let mut tree = [0u32; TREE_LEN];
        for i in 1..=NUM_SLOTS {
            tree[i] += counts[i - 1];
            let parent = i + lsb(i);
            if parent <= NUM_SLOTS {
                let v = tree[i];
                tree[parent] += v;
            }
        }
        tree
    }

    /// Rebuilds this tree in-place from a raw counts slice.
    fn rebuild(&mut self, counts: &[u32; NUM_SLOTS]) {
        self.tree = Self::build(counts);
    }

    /// Returns `∑ counts[1..=i]` (the prefix sum up to 1-indexed position `i`).
    ///
    /// `prefix_sum(0)` returns 0 (the loop never executes).
    #[inline]
    fn prefix_sum(&self, mut i: usize) -> u32 {
        let mut s = 0u32;
        while i > 0 {
            s += self.tree[i];
            i -= lsb(i);
        }
        s
    }

    /// Adds `delta` to the 1-indexed slot `i` in O(log n).
    #[inline]
    fn update(&mut self, mut i: usize, delta: u32) {
        while i <= NUM_SLOTS {
            self.tree[i] += delta;
            i += lsb(i);
        }
    }

    /// Returns the cumulative frequency range `[low, high)` for the
    /// **0-indexed** slot `slot`.
    ///
    /// * `low`  = `prefix_sum(slot)`      (i.e., prefix sum *before* slot)
    /// * `high` = `prefix_sum(slot + 1)`  (prefix sum *including* slot)
    #[inline]
    fn range(&self, slot: usize) -> Range<u32> {
        let low = self.prefix_sum(slot); // 1-indexed: slot+1-1 = slot
        let high = self.prefix_sum(slot + 1); // 1-indexed: slot+1
        low..high
    }

    /// Returns the total cumulative frequency (the denominator).
    #[inline]
    fn total(&self) -> u32 {
        self.prefix_sum(NUM_SLOTS)
    }

    /// Finds the 0-indexed slot `s` such that
    /// `prefix_sum(s) ≤ value < prefix_sum(s + 1)` using binary lifting in
    /// O(log n).
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `value ≥ total()`.
    fn find_slot(&self, mut value: u32) -> usize {
        debug_assert!(value < self.total(), "value out of range");

        let mut pos = 0usize;
        // Largest power-of-2 that does not exceed NUM_SLOTS.
        let mut bit = {
            let mut b = 1usize;
            while b <= NUM_SLOTS {
                b <<= 1;
            }
            b >> 1
        };

        while bit > 0 {
            let next = pos + bit;
            if next <= NUM_SLOTS && self.tree[next] <= value {
                pos = next;
                value -= self.tree[next];
            }
            bit >>= 1;
        }
        // `pos` is the 1-indexed position *before* the target slot.
        // The target 1-indexed slot is pos+1, and its 0-indexed slot is pos.
        pos
    }
}

/// Returns the lowest set bit of `i` (i.e., `i & -i`).
#[inline(always)]
fn lsb(i: usize) -> usize {
    i & i.wrapping_neg()
}

// ── FenwickOrder0Model ────────────────────────────────────────────────────────

/// Adaptive order-0 byte model backed by a Fenwick tree.
///
/// Maintains a single frequency table over the 257-symbol alphabet
/// (256 byte values + EOF sentinel).  Every symbol starts with count 1
/// (Laplace / uniform prior).  After each encoded or decoded byte the
/// matching counter is incremented in O(log n) time.
///
/// When the running total reaches [`MAX_DENOM`] all counts are halved
/// (floor division, but clamped to ≥ 1) and the tree is rebuilt in O(n).
///
/// # Synchronisation
///
/// The encoder and decoder must start from identical states.  Because both
/// apply the same `update` calls in the same order, they remain perfectly
/// synchronised with no header data required.
pub struct FenwickOrder0Model {
    counts: [u32; NUM_SLOTS],
    tree: FenwickTree,
}

impl FenwickOrder0Model {
    /// Creates a new model with a uniform prior (every slot starts at count 1).
    pub fn new() -> Self {
        Self {
            counts: [1u32; NUM_SLOTS],
            tree: FenwickTree::uniform(1),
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

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let slot = symbol.map_or(ALPHABET_SIZE, |&b| b as usize);
        Ok(self.tree.range(slot))
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.tree.total()
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let slot = self.tree.find_slot(value);
        if slot == ALPHABET_SIZE {
            None
        } else {
            Some(slot as u8)
        }
    }

    fn update(&mut self, symbol: Option<&u8>) {
        if self.denominator() >= MAX_DENOM {
            self.rescale();
        }
        let slot = symbol.map_or(ALPHABET_SIZE, |&b| b as usize);
        self.counts[slot] += 1;
        self.tree.update(slot + 1, 1); // Fenwick tree is 1-indexed
    }
}

// ── FenwickOrder1Model ────────────────────────────────────────────────────────

/// Adaptive order-1 (bigram context) byte model backed by per-context Fenwick
/// trees.
///
/// Maintains 256 independent Fenwick frequency tables, one for each possible
/// value of the previous byte.  On the very first symbol (before any byte has
/// been seen) the initial context is `0x00`.
///
/// This model has the same interface as [`crate::model::markov::Order1Model`]
/// but replaces the linear cumulative array with a Fenwick tree, trading
/// O(1) probability lookup for O(log n) in exchange for O(log n) per-symbol
/// update (versus O(n) rebuild in the naive implementation).
///
/// # Memory
///
/// 256 contexts × (257 counts `u32` + 258 tree entries `u32`)
/// ≈ 256 × 2 KiB ≈ **512 KiB** worst-case.
pub struct FenwickOrder1Model {
    /// One Fenwick tree per possible last-byte context (`ALPHABET_SIZE` contexts).
    trees: Box<[FenwickTree]>,
    /// Raw per-slot counts for every context (needed for halving on rescale).
    counts: Box<[[u32; NUM_SLOTS]]>,
    /// The previous byte seen (the current context).  Starts at 0x00.
    context: usize,
}

impl FenwickOrder1Model {
    /// Creates a new model with a uniform prior in every context.
    pub fn new() -> Self {
        // Heap-allocate to avoid blowing the stack with two large arrays.
        let trees: Box<[FenwickTree]> = (0..ALPHABET_SIZE)
            .map(|_| FenwickTree::uniform(1))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let counts: Box<[[u32; NUM_SLOTS]]> = (0..ALPHABET_SIZE)
            .map(|_| [1u32; NUM_SLOTS])
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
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

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let slot = symbol.map_or(ALPHABET_SIZE, |&b| b as usize);
        Ok(self.trees[self.context].range(slot))
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.trees[self.context].total()
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let slot = self.trees[self.context].find_slot(value);
        if slot == ALPHABET_SIZE {
            None
        } else {
            Some(slot as u8)
        }
    }

    fn update(&mut self, symbol: Option<&u8>) {
        let ctx = self.context;
        if self.trees[ctx].total() >= MAX_DENOM {
            self.rescale_context(ctx);
        }
        let slot = symbol.map_or(ALPHABET_SIZE, |&b| b as usize);
        self.counts[ctx][slot] += 1;
        self.trees[ctx].update(slot + 1, 1);

        // Advance context: after EOF the context stays at the last byte.
        if let Some(&b) = symbol {
            self.context = b as usize;
        }
    }
}

// ── FenwickOrder2Model ────────────────────────────────────────────────────────

/// Per-context state: a Fenwick tree plus the underlying raw counts used for
/// rescaling.
struct ContextEntry {
    tree: FenwickTree,
    counts: [u32; NUM_SLOTS],
}

impl ContextEntry {
    fn uniform() -> Self {
        Self {
            tree: FenwickTree::uniform(1),
            counts: [1u32; NUM_SLOTS],
        }
    }

    fn rescale(&mut self) {
        for c in self.counts.iter_mut() {
            *c = (*c / 2).max(1);
        }
        self.tree.rebuild(&self.counts);
    }
}

/// Adaptive order-2 (trigram context) byte model backed by lazy per-context
/// Fenwick trees.
///
/// Maintains one Fenwick frequency table per observed 2-byte context
/// (up to 65 536 distinct contexts = 256²).  Contexts are allocated on first
/// use, so on short or low-entropy files the actual memory footprint is far
/// below the theoretical maximum.
///
/// The context is the 16-bit value `(prev_prev << 8) | prev` where `prev_prev`
/// is the byte two positions back and `prev` is the immediately preceding
/// byte.  Before any bytes have been seen the initial context is `0x0000`.
///
/// # Memory
///
/// Each alive context entry holds a `FenwickTree` (`[u32; 258]`) and a raw
/// counts array (`[u32; 257]`), totalling ≈ 2 KiB.  At worst (all 65 536
/// contexts visited) this reaches **≈ 128 MiB**.
pub struct FenwickOrder2Model {
    contexts: HashMap<u16, ContextEntry>,
    /// The packed 2-byte context: high byte is prev_prev, low byte is prev.
    context: u16,
    /// The single byte seen most recently (used to shift the context window).
    last_byte: Option<u8>,
}

impl FenwickOrder2Model {
    /// Creates a new model.  No context entries are pre-allocated.
    pub fn new() -> Self {
        Self {
            contexts: HashMap::new(),
            context: 0,
            last_byte: None,
        }
    }

    fn entry(&mut self) -> &mut ContextEntry {
        self.contexts
            .entry(self.context)
            .or_insert_with(ContextEntry::uniform)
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

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let slot = symbol.map_or(ALPHABET_SIZE, |&b| b as usize);
        match self.entry_ref() {
            Some(e) => Ok(e.tree.range(slot)),
            // Context not yet seen: uniform probability (count 1 each out of NUM_SLOTS).
            None => Ok(slot as u32..slot as u32 + 1),
        }
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.entry_ref()
            .map(|e| e.tree.total())
            .unwrap_or(NUM_SLOTS as u32)
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        match self.entry_ref() {
            Some(e) => {
                let slot = e.tree.find_slot(value);
                if slot == ALPHABET_SIZE {
                    None
                } else {
                    Some(slot as u8)
                }
            }
            // Uniform fallback: value maps directly to slot.
            None => {
                if value as usize == ALPHABET_SIZE {
                    None
                } else {
                    Some(value as u8)
                }
            }
        }
    }

    fn update(&mut self, symbol: Option<&u8>) {
        let entry = self.entry();
        if entry.tree.total() >= MAX_DENOM {
            entry.rescale();
        }
        let slot = symbol.map_or(ALPHABET_SIZE, |&b| b as usize);
        entry.counts[slot] += 1;
        entry.tree.update(slot + 1, 1);

        // Advance the 2-byte context window.
        if let Some(&b) = symbol {
            let prev = self.last_byte.unwrap_or(0);
            self.context = (prev as u16) << 8 | b as u16;
            self.last_byte = Some(b);
        }
    }
}
