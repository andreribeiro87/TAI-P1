//! PPM* probability model for arithmetic coding.
//!
//! Implements Prediction by Partial Matching with **unbounded / high-order
//! contexts** and a **deterministic-context shortcut**, following the PPM*
//! design by Cleary, Teahan, and Witten and the practical extensions by
//! Shkarin.
//!
//! ## Key innovations over PPM-D
//!
//! ### 1 — Deterministic-context shortcut
//!
//! When a context of order k has been seen with only `unique == 1` distinct
//! following symbol and has accumulated at least [`MIN_TOTAL_DETERMINISTIC`]
//! total occurrences, the next symbol is predicted with certainty: the escape
//! probability for that order is forced to **zero**, so all remaining weight
//! concentrates on the single known symbol.
//!
//! If the actual next symbol turns out to be different (a context "breaks"
//! its determinism), the context table records it normally and future
//! predictions use the standard Method D formula again.
//!
//! ### 2 — Higher maximum order
//!
//! PPM* supports context orders 0 through [`MAX_ORDER`] (= 16).  Very long
//! contexts are tracked to exploit long-range regularities absent in shorter
//! contexts, at the cost of larger memory for order-4+ tables.  Context maps
//! are capped more aggressively as order increases.
//!
//! ## Escape estimation
//!
//! For non-deterministic contexts the same Method D formula is used:
//!
//! ```text
//! P(esc | ctx_k) = unique_k / (total_k + 1)
//! ```
//!
//! Full exclusion is applied: symbols matched at a higher order are excluded
//! from lower-order contributions.
//!
//! ## Memory layout
//!
//! | Order  | Storage         | Cap       | Worst-case (N = 256)  |
//! |--------|-----------------|-----------|-----------------------|
//! | 0      | global entry    | 1         | ≈ 0.5 KB              |
//! | 1      | eager (256)     | 256       | ≈ 128 KB              |
//! | 2      | lazy `HashMap`  | 65 536    | ≈ 32 MB               |
//! | 3      | lazy `HashMap`  | 500 000   | ≈ 244 MB              |
//! | 4      | lazy `HashMap`  | 200 000   | ≈ 98 MB               |
//! | 5      | lazy `HashMap`  | 100 000   | ≈ 49 MB               |
//! | 6–8    | lazy `HashMap`  | 40 000 ea | ≈ 20 MB each          |
//! | 9–12   | lazy `HashMap`  | 20 000 ea | ≈ 10 MB each          |
//! | 13–16  | lazy `HashMap`  | 5 000 ea  | ≈ 2.4 MB each         |
//!
//! ## Credit
//!
//! Range-coding stage: `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.
//! PPM* algorithm: Cleary, Teahan & Witten (1997); Shkarin (2002).

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

use arithmetic_coding::Model;

/// Maximum context order used by [`PpmStarModel`].
pub const MAX_ORDER: usize = 16;

/// Denominator cap shared with all models in this crate.
pub const MAX_DENOM: u32 = 1 << 14;

/// Fixed-point fractional bits for intermediate weight blending.
const FP_BITS: u32 = 24;

/// 1.0 in fixed-point.
const FP_ONE: u64 = 1u64 << FP_BITS;

/// Minimum total occurrences in a context before a `unique == 1` situation is
/// treated as **deterministic** (escape probability set to zero).
///
/// A value of 2 allows determinism after the second observation of the same
/// (context, symbol) pair; higher values require more evidence.
pub const MIN_TOTAL_DETERMINISTIC: u32 = 2;

/// Maximum context-table entries per order level.
///
/// Index `i` = order `i + 2`.
const MAX_CONTEXTS: [usize; MAX_ORDER - 1] = [
    65_536,  // order 2
    500_000, // order 3
    200_000, // order 4
    100_000, // order 5
    40_000,  // order 6
    40_000,  // order 7
    40_000,  // order 8
    20_000,  // order 9
    20_000,  // order 10
    20_000,  // order 11
    20_000,  // order 12
    5_000,   // order 13
    5_000,   // order 14
    5_000,   // order 15
    5_000,   // order 16
];

// ── Active-alphabet helpers ──────────────────────────────────────────────────

/// Returns a `[bool; 256]` presence mask: `mask[b]` is `true` iff byte `b`
/// appears at least once in `data`.
use super::{ALPHABET_SIZE, NUM_SLOTS};

pub fn active_mask_from_data(data: &[u8]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for &b in data {
        mask[b as usize] = true;
    }
    mask
}

/// Encodes an active-byte mask as a `[u32; 256]` header table
/// (`1` = active, `0` = absent).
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

// ── Frequency entries ────────────────────────────────────────────────────────

/// Order-0 global Laplace-initialised entry (all counts start at 1).
#[derive(Clone)]
struct LaplaceEntry {
    counts: Vec<u16>,
    total: u32,
}

impl LaplaceEntry {
    fn new(num_slots: usize) -> Self {
        Self {
            counts: vec![1u16; num_slots],
            total: num_slots as u32,
        }
    }

    fn update(&mut self, slot: usize) {
        if self.total >= MAX_DENOM {
            for c in self.counts.iter_mut() {
                *c = (*c / 2).max(1);
            }
            self.total = self.counts.iter().map(|&c| c as u32).sum();
        }
        self.counts[slot] += 1;
        self.total += 1;
    }
}

/// Per-context frequency entry for orders **2** through [`MAX_ORDER`].
///
/// Counts start at zero; `unique` tracks distinct observed slots.
/// Uses `Box<[u16]>` instead of `Vec<u16>` to eliminate the surplus capacity
/// field — entries are never resized after creation.
///
/// **Order-1 entries** are stored as three flat arrays in [`PpmStarModel`]
/// (fields `entries1_counts`, `entries1_unique`, `entries1_total`).
#[derive(Clone)]
struct ContextEntry {
    counts: Box<[u16]>,
    /// Number of distinct slots with `counts[s] > 0`.
    unique: u16,
    total: u32,
}

impl ContextEntry {
    fn new_empty(num_slots: usize) -> Self {
        Self {
            counts: vec![0u16; num_slots].into_boxed_slice(),
            unique: 0,
            total: 0,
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

// ── PPM* model ───────────────────────────────────────────────────────────────

/// PPM* model: unbounded context order (up to [`MAX_ORDER`] = 16), full
/// exclusion, Method D escape, and a deterministic-context shortcut.
///
/// Construct with [`PpmStarModel::new_with_active`] for both compression and
/// decompression using the same active-byte mask.  Use [`PpmStarModel::new`]
/// in unit tests.
pub struct PpmStarModel {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` means inactive.
    byte_to_slot: [u16; ALPHABET_SIZE],
    /// Maps slot index → raw byte value (length = `num_slots − 1`).
    slot_to_byte: Vec<u8>,

    /// Laplace-initialised order-0 global entry.
    entry0: LaplaceEntry,
    /// Order-1 counts — one flat allocation of `256 × num_slots` u16 values.
    ///
    /// Context `ctx` occupies indices `ctx * num_slots .. (ctx+1) * num_slots`.
    /// Replaces 256 separate `Vec<u16>` allocations with one contiguous block.
    entries1_counts: Box<[u16]>,
    /// Distinct non-zero slot count per order-1 context (length 256).
    entries1_unique: Box<[u16]>,
    /// Sum of counts per order-1 context (length 256).
    entries1_total: Box<[u32]>,
    /// Orders 2–[`MAX_ORDER`]: one lazy `HashMap` per order.
    ///
    /// Index `i` corresponds to order `i + 2`.  Keys pack the last `k` bytes
    /// into a `u64` with the most-recent byte in the lowest 8 bits.
    entries_high: Box<[HashMap<u64, ContextEntry>]>,

    /// Shift-register: most-recent byte is `ctx_buf & 0xFF`,
    /// updated as `ctx_buf = (ctx_buf << 8) | byte`.
    ///
    /// Supports orders up to 8.  For orders 9–16 a second register
    /// `ctx_buf_hi` carries bytes 9–16 (most-recent in lowest byte).
    ctx_buf: u64,
    /// High bytes for orders 9–[`MAX_ORDER`]: most-recent in lowest byte,
    /// updated with a carry from `ctx_buf` at each step.
    ctx_buf_hi: u64,
    /// Number of bytes seen so far, capped at [`MAX_ORDER`].
    seen: usize,

    /// Cached cumulative distribution (`cumul[i]` = sum of weights for slots `0..i`).
    cumul: Vec<u32>,
}

impl PpmStarModel {
    /// Constructs a model covering only the bytes flagged `true` in `active`
    /// plus the EOF sentinel.
    pub fn new_with_active(active: &[bool; ALPHABET_SIZE]) -> Self {
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::new();
        for (b, &is_active) in active.iter().enumerate() {
            if is_active {
                byte_to_slot[b] = slot_to_byte.len() as u16;
                slot_to_byte.push(b as u8);
            }
        }
        let num_slots = slot_to_byte.len() + 1;

        let entries1_counts = vec![0u16; ALPHABET_SIZE * num_slots].into_boxed_slice();
        let entries1_unique = vec![0u16; ALPHABET_SIZE].into_boxed_slice();
        let entries1_total = vec![0u32; ALPHABET_SIZE].into_boxed_slice();

        let entries_high = (0..MAX_ORDER - 1)
            .map(|_| HashMap::<u64, ContextEntry>::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,
            entry0: LaplaceEntry::new(num_slots),
            entries1_counts,
            entries1_unique,
            entries1_total,
            entries_high,
            ctx_buf: 0,
            ctx_buf_hi: 0,
            seen: 0,
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Increments `slot` in the order-1 table for context `ctx`,
    /// rescaling first if the total has reached [`MAX_DENOM`].
    #[inline]
    fn update_e1(&mut self, ctx: usize, slot: usize) {
        if self.entries1_total[ctx] >= MAX_DENOM {
            let base = ctx * self.num_slots;
            let ns = self.num_slots;
            let mut new_total = 0u32;
            for i in 0..ns {
                let c = &mut self.entries1_counts[base + i];
                if *c > 0 {
                    *c = (*c / 2).max(1);
                    new_total += *c as u32;
                }
            }
            self.entries1_total[ctx] = new_total;
        }
        let c = &mut self.entries1_counts[ctx * self.num_slots + slot];
        if *c == 0 {
            self.entries1_unique[ctx] += 1;
        }
        *c += 1;
        self.entries1_total[ctx] += 1;
    }

    /// Constructs a model covering all 256 byte values plus EOF.
    ///
    /// Intended for unit tests.
    pub fn new() -> Self {
        Self::new_with_active(&[true; ALPHABET_SIZE])
    }

    /// Returns the order-k context key packed into a `u64`.
    ///
    /// For orders 1–8 the key is the low `k` bytes of `ctx_buf`.
    /// For orders 9–16 the key combines bytes from both registers.
    #[inline]
    fn ctx_key(ctx_buf: u64, ctx_buf_hi: u64, k: usize) -> u64 {
        if k <= 8 {
            let mask = if k == 8 { u64::MAX } else { (1u64 << (8 * k)) - 1 };
            ctx_buf & mask
        } else {
            // Lower 8 bytes always from ctx_buf (full u64).
            // Upper (k-8) bytes from ctx_buf_hi, stored in the low bits of ctx_buf_hi.
            let hi_bytes = k - 8;
            let hi_mask = if hi_bytes >= 8 { u64::MAX } else { (1u64 << (8 * hi_bytes)) - 1 };
            let hi_part = ctx_buf_hi & hi_mask;
            // XOR-fold to produce a unique 64-bit key.
            hi_part.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ctx_buf
        }
    }

    /// Recomputes the cumulative distribution.
    fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; NUM_SLOTS];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; NUM_SLOTS];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        let ctx_buf = self.ctx_buf;
        let ctx_buf_hi = self.ctx_buf_hi;
        let active_orders = self.seen.min(MAX_ORDER);

        for k in (1..=active_orders).rev() {
            if weight == 0 {
                break;
            }

            if k == 1 {
                let idx = (ctx_buf & 0xFF) as usize;
                let base = idx * ns;
                apply_order(&self.entries1_counts[base..base + ns],
                            self.entries1_unique[idx], self.entries1_total[idx],
                            excl, ns, &mut weight, blend);
            } else {
                let key = Self::ctx_key(ctx_buf, ctx_buf_hi, k);
                if let Some(e) = self.entries_high[k - 2].get(&key) {
                    apply_order(&e.counts, e.unique, e.total, excl, ns, &mut weight, blend);
                }
            }
        }

        // Order-0 Laplace fallback.
        if weight > 0 {
            let mut active_total_0: u64 = 0;
            for s in 0..ns {
                if !excl[s] {
                    active_total_0 += self.entry0.counts[s] as u64;
                }
            }
            if active_total_0 > 0 {
                for s in 0..ns {
                    if !excl[s] {
                        blend[s] +=
                            weight * self.entry0.counts[s] as u64 / active_total_0;
                    }
                }
            } else {
                let per_slot = weight / ns as u64;
                for b in &mut blend[..ns] {
                    *b += per_slot;
                }
            }
        }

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
            "ppmstar: blended denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM,
        );
    }

    /// Updates all matching context tables and advances the context registers.
    fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };

        self.entry0.update(slot);

        if self.seen >= 1 {
            let idx = (self.ctx_buf & 0xFF) as usize;
            self.update_e1(idx, slot);
        }

        for k in 2..=self.seen.min(MAX_ORDER) {
            let key = Self::ctx_key(self.ctx_buf, self.ctx_buf_hi, k);
            let at_cap = self.entries_high[k - 2].len() >= MAX_CONTEXTS[k - 2];
            match self.entries_high[k - 2].entry(key) {
                Entry::Occupied(mut occ) => {
                    occ.get_mut().update(slot);
                }
                Entry::Vacant(vac) if !at_cap => {
                    let mut e = ContextEntry::new_empty(self.num_slots);
                    e.update(slot);
                    vac.insert(e);
                }
                _ => {}
            }
        }

        if let Some(&b) = symbol {
            // Carry the highest byte of ctx_buf into ctx_buf_hi.
            self.ctx_buf_hi = (self.ctx_buf_hi << 8) | (self.ctx_buf >> 56);
            self.ctx_buf = (self.ctx_buf << 8) | b as u64;
            self.seen = (self.seen + 1).min(MAX_ORDER);
        }
    }
}

/// Applies one order's contribution to the blend, with the PPM* deterministic
/// shortcut and Method D escape for non-deterministic contexts.
///
/// Accepts the raw count slice `counts` plus pre-extracted `unique` and
/// `total` (from the flat order-1 arrays or from a `ContextEntry`).
///
/// * **Deterministic** (`unique == 1` and sufficient evidence): escape = 0,
///   full `weight` flows to the one known symbol.
/// * **Non-deterministic**: Method D escape `unique / (total + 1)`, partial
///   `weight` flows to seen symbols; remainder escapes to lower orders.
///
/// Marks contributed slots as excluded so lower orders skip them.
#[inline]
fn apply_order(
    counts: &[u16],
    entry_unique: u16,
    entry_total: u32,
    excl: &mut [bool],
    ns: usize,
    weight: &mut u64,
    blend: &mut [u64],
) {
    let mut active_unique: u16 = 0;
    let mut active_total: u32 = 0;
    for s in 0..ns {
        if !excl[s] && counts[s] > 0 {
            active_unique += 1;
            active_total += counts[s] as u32;
        }
    }
    if active_unique == 0 {
        return;
    }

    let deterministic = active_unique == 1
        && entry_unique == 1
        && entry_total >= MIN_TOTAL_DETERMINISTIC;

    let (match_w, new_weight) = if deterministic {
        (*weight, 0u64)
    } else {
        let esc_fp = (active_unique as u64 * FP_ONE) / (active_total as u64 + 1);
        let mw = (*weight * (FP_ONE - esc_fp)) >> FP_BITS;
        let nw = (*weight * esc_fp) >> FP_BITS;
        (mw, nw)
    };

    let at = active_total as u64;
    for s in 0..ns {
        if !excl[s] && counts[s] > 0 {
            blend[s] += match_w * counts[s] as u64 / at;
            excl[s] = true;
        }
    }
    *weight = new_weight;
}

impl Default for PpmStarModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for PpmStarModel {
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
