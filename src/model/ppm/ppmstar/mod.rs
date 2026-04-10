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

mod impl_ppmstar;

use std::collections::HashMap;

use super::{build_alphabet, ContextEntry, LaplaceEntry, ALPHABET_SIZE};

/// Maximum context order used by [`PpmStarModel`].
pub const MAX_ORDER: usize = 16;

/// Denominator cap shared with all models in this crate.
pub const MAX_DENOM: u32 = 1 << 14;

const FP_BITS: u32 = 24;

const FP_ONE: u64 = 1u64 << FP_BITS;

/// Minimum total occurrences in a context before a `unique == 1` situation is
/// treated as **deterministic** (escape probability set to zero).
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

// ── PPM* model ───────────────────────────────────────────────────────────────

/// PPM* model: unbounded context order (up to [`MAX_ORDER`] = 16), full
/// exclusion, Method D escape, and a deterministic-context shortcut.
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
    entries1_counts: Box<[u16]>,
    /// Distinct non-zero slot count per order-1 context (length 256).
    entries1_unique: Box<[u16]>,
    /// Sum of counts per order-1 context (length 256).
    entries1_total: Box<[u32]>,
    /// Orders 2–[`MAX_ORDER`]: one lazy `HashMap` per order.
    entries_high: Box<[HashMap<u64, ContextEntry>]>,

    /// Shift-register: most-recent byte is `ctx_buf & 0xFF`.
    ctx_buf: u64,
    /// High bytes for orders 9–[`MAX_ORDER`].
    ctx_buf_hi: u64,
    /// Number of bytes seen so far, capped at [`MAX_ORDER`].
    seen: usize,

    /// Cached cumulative distribution.
    cumul: Vec<u32>,
}

impl PpmStarModel {
    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_alphabet(alphabet);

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

    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    #[inline]
    fn ctx_key(ctx_buf: u64, ctx_buf_hi: u64, k: usize) -> u64 {
        if k <= 8 {
            let mask = if k == 8 {
                u64::MAX
            } else {
                (1u64 << (8 * k)) - 1
            };
            ctx_buf & mask
        } else {
            let hi_bytes = k - 8;
            let hi_mask = if hi_bytes >= 8 {
                u64::MAX
            } else {
                (1u64 << (8 * hi_bytes)) - 1
            };
            let hi_part = ctx_buf_hi & hi_mask;
            hi_part.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ctx_buf
        }
    }
}

impl Default for PpmStarModel {
    fn default() -> Self {
        Self::new()
    }
}

crate::impl_ppm_model_trait!(PpmStarModel);
