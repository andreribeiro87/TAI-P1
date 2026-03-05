//! PPM-D probability model for arithmetic coding.
//!
//! Implements Prediction by Partial Matching with **Method D escape
//! estimation** (Shkarin's PPMd algorithm), adapted for the single-symbol
//! [`Model`] interface provided by the `arithmetic-coding` crate.
//!
//! ## Escape Method D (Shkarin)
//!
//! For each order-k context the escape probability is:
//!
//! ```text
//! P(esc | ctx_k) = unique_k / (total_k + 1)
//! ```
//!
//! where `unique_k` is the number of distinct symbols seen in that context
//! and `total_k` is the total occurrence count.  When `total >> unique` (a
//! "mature" context) the escape probability becomes small and most weight
//! concentrates on already-observed symbols, improving compression on
//! repetitive data compared with Method C.
//!
//! ## Full exclusion
//!
//! Symbols matched at a higher-order context are excluded from lower-order
//! probability contributions, avoiding duplicate probability mass.
//!
//! ## Higher-order contexts
//!
//! Orders 0 through [`MAX_ORDER`] (= 8) are supported.  Context tables are
//! allocated lazily and capped per order to bound memory.
//!
//! ## Adaptation to the `Model` trait
//!
//! Classic PPMd emits a binary escape symbol before back-off; the
//! `arithmetic-coding` [`Model`] trait encodes one symbol per call.  This
//! model uses an **interpolated mixture** with Method D weights that is
//! mathematically equivalent to the cascade when the context tables are the
//! same, while remaining compatible with the single-symbol interface.
//!
//! ## Memory layout
//!
//! | Order | Storage          | Cap       | Worst-case (N = 256)   |
//! |-------|------------------|-----------|------------------------|
//! | 0     | global entry     | 1         | ≈ 0.5 KB               |
//! | 1     | eager (256)      | 256       | ≈ 128 KB               |
//! | 2     | lazy `HashMap`   | 65 536    | ≈ 32 MB                |
//! | 3     | lazy `HashMap`   | 500 000   | ≈ 244 MB               |
//! | 4     | lazy `HashMap`   | 200 000   | ≈ 98 MB                |
//! | 5     | lazy `HashMap`   | 100 000   | ≈ 49 MB                |
//! | 6     | lazy `HashMap`   | 50 000    | ≈ 24 MB                |
//! | 7     | lazy `HashMap`   | 25 000    | ≈ 12 MB                |
//! | 8     | lazy `HashMap`   | 10 000    | ≈ 5 MB                 |
//!
//! ## Credit
//!
//! Range-coding stage: `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.
//! PPMd algorithm: Dmitry Shkarin — <https://www.7-zip.org/>.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

use arithmetic_coding::Model;

/// Maximum context order used by [`PpmdModel`].
pub const MAX_ORDER: usize = 8;

/// Denominator cap shared with all models in this crate.
pub const MAX_DENOM: u32 = 1 << 14;

/// Fixed-point fractional bits for intermediate weight blending.
const FP_BITS: u32 = 24;

/// 1.0 in fixed-point representation.
const FP_ONE: u64 = 1u64 << FP_BITS;

/// Maximum context-table entries per order level.
///
/// Index `i` corresponds to order `i + 2` (so index 0 = order 2, index 6 = order 8).
const MAX_CONTEXTS: [usize; MAX_ORDER - 1] = [
    65_536,  // order 2
    500_000, // order 3
    200_000, // order 4
    100_000, // order 5
    50_000,  // order 6
    25_000,  // order 7
    10_000,  // order 8
];

// ── Active-alphabet helpers ──────────────────────────────────────────────────

use super::{ALPHABET_SIZE, NUM_SLOTS};

/// Derives a presence mask from raw input: `mask[b]` is `true` iff byte `b`
/// appears at least once in `data`.
pub fn active_mask_from_data(data: &[u8]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for &b in data {
        mask[b as usize] = true;
    }
    mask
}

/// Encodes an active-byte mask as a `[u32; 256]` header table
/// (`freq[i] = 1` → active, `0` → absent).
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

/// Order-0 global Laplace-initialised entry (all symbol counts start at 1).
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

/// Per-context (non-Laplace) frequency entry for orders **2** through [`MAX_ORDER`].
///
/// Counts start at zero; `unique` tracks the number of distinct slots seen.
/// Uses `Box<[u16]>` instead of `Vec<u16>` to eliminate the surplus capacity
/// field — entries are never resized after creation.
///
/// **Order-1 entries** are stored as a flat contiguous array in [`PpmdModel`]
/// (fields `entries1_counts`, `entries1_unique`, `entries1_total`) to avoid
/// 256 separate heap allocations.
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

// ── PPM-D model ──────────────────────────────────────────────────────────────

/// PPM-D: PPM with Method D (Shkarin) escape estimation, full exclusion,
/// and context orders 0 through [`MAX_ORDER`] (= 8).
///
/// Method D gives lower escape probability than Method C when a context is
/// "confident" (`total >> unique`), shifting more probability mass onto
/// already-observed symbols and improving compression on structured data.
///
/// Construct with [`PpmdModel::new_with_active`] for both compression and
/// decompression.  Both sides must use the same active-byte mask so their
/// internal states remain identical.  Use [`PpmdModel::new`] in unit tests.
pub struct PpmdModel {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` means inactive.
    byte_to_slot: [u16; ALPHABET_SIZE],
    /// Maps slot index → raw byte value (length = `num_slots − 1`).
    slot_to_byte: Vec<u8>,

    /// Laplace-initialised order-0 global entry (always present).
    entry0: LaplaceEntry,
    /// Order-1 counts — one flat allocation of `256 × num_slots` u16 values.
    ///
    /// Context `ctx` occupies indices `ctx * num_slots .. (ctx+1) * num_slots`.
    /// This replaces 256 separate `Vec<u16>` allocations with one, improving
    /// allocation cost and cache locality on the hot order-1 path.
    entries1_counts: Box<[u16]>,
    /// Distinct non-zero slot count per order-1 context (length 256).
    entries1_unique: Box<[u16]>,
    /// Sum of counts per order-1 context (length 256).
    entries1_total: Box<[u32]>,
    /// Orders 2–[`MAX_ORDER`]: one lazy `HashMap` per order.
    ///
    /// Index `i` corresponds to order `i + 2`.  Keys are the last `k` bytes
    /// packed into a `u64` with the most-recent byte in the lowest 8 bits.
    entries_high: Box<[HashMap<u64, ContextEntry>]>,

    /// Shift-register context buffer: most-recent byte is `ctx_buf & 0xFF`,
    /// second-most-recent in bits 8–15, and so on.  Updated as
    /// `ctx_buf = (ctx_buf << 8) | byte`.
    ctx_buf: u64,
    /// Number of bytes seen so far, capped at [`MAX_ORDER`] once saturated.
    seen: usize,

    /// Cached blended cumulative distribution.
    ///
    /// `cumul[i]` is the sum of integer weights for slots `0..i`.
    /// `cumul[num_slots]` is the current denominator (≤ [`MAX_DENOM`]).
    cumul: Vec<u32>,
}

impl PpmdModel {
    /// Constructs a model covering only the bytes flagged `true` in `active`
    /// plus the EOF sentinel.
    ///
    /// Both the compressor and decompressor must be given the same mask so
    /// their internal states evolve identically.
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
            seen: 0,
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Constructs a model covering all 256 byte values plus EOF.
    ///
    /// Intended for unit tests.  For compression or decompression use
    /// [`new_with_active`](Self::new_with_active).
    pub fn new() -> Self {
        Self::new_with_active(&[true; ALPHABET_SIZE])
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

    /// Returns the order-k context key: the last `k` bytes from `ctx_buf`.
    ///
    /// `k` must be in `1..=8`.  For `k == 8` the mask covers all 64 bits.
    #[inline]
    fn ctx_key(ctx_buf: u64, k: usize) -> u64 {
        let mask = if k >= 8 { u64::MAX } else { (1u64 << (8 * k)) - 1 };
        ctx_buf & mask
    }

    /// Recomputes the cumulative distribution using Method D escape and full
    /// exclusion, iterating from the highest active order down to order 0.
    fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; NUM_SLOTS];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; NUM_SLOTS];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        // Extract context state before borrowing entries.
        let ctx_buf = self.ctx_buf;
        let active_orders = self.seen.min(MAX_ORDER);

        // Cascade from highest order down to order 1.
        for k in (1..=active_orders).rev() {
            if weight == 0 {
                break;
            }

            let contributed = if k == 1 {
                let idx = (ctx_buf & 0xFF) as usize;
                let base = idx * ns;
                apply_order_d(&self.entries1_counts[base..base + ns], excl, ns, &mut weight, blend)
            } else {
                let key = Self::ctx_key(ctx_buf, k);
                match self.entries_high[k - 2].get(&key) {
                    Some(e) => apply_order_d(&e.counts, excl, ns, &mut weight, blend),
                    None => false,
                }
            };
            let _ = contributed;
        }

        // Order-0 Laplace fallback: distribute remaining weight among
        // non-excluded slots, proportional to their Laplace counts.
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

        // Scale to integer denominator.  Each slot gets at least 1.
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
            "ppmd: blended denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM,
        );
    }

    /// Updates all matching context tables and advances the shift-register.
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
            let key = Self::ctx_key(self.ctx_buf, k);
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
            self.ctx_buf = (self.ctx_buf << 8) | b as u64;
            self.seen = (self.seen + 1).min(MAX_ORDER);
        }
    }
}

/// Applies Method D escape weighting for one context level.
///
/// Accepts the raw count slice `counts` for the context (already accounting
/// for whichever storage layout the caller uses — flat array slice or
/// `&entry.counts` from a HashMap entry).
///
/// Counts non-excluded active symbols, then computes:
/// - `esc_fp = active_unique * FP_ONE / (active_total + 1)`  (Method D)
/// - `match_w = weight * (1 − esc_fp)` — distributed among active slots
/// - Marks contributed slots as excluded
/// - Reduces `weight` by `esc_fp`
///
/// Returns `true` if at least one symbol contributed probability.
#[inline]
fn apply_order_d(
    counts: &[u16],
    excl: &mut [bool],
    ns: usize,
    weight: &mut u64,
    blend: &mut [u64],
) -> bool {
    let mut active_unique: u16 = 0;
    let mut active_total: u32 = 0;
    for s in 0..ns {
        if !excl[s] && counts[s] > 0 {
            active_unique += 1;
            active_total += counts[s] as u32;
        }
    }
    if active_unique == 0 {
        return false;
    }

    let esc_fp = (active_unique as u64 * FP_ONE) / (active_total as u64 + 1);
    let match_w = (*weight * (FP_ONE - esc_fp)) >> FP_BITS;
    let at = active_total as u64;

    for s in 0..ns {
        if !excl[s] && counts[s] > 0 {
            blend[s] += match_w * counts[s] as u64 / at;
            excl[s] = true;
        }
    }
    *weight = (*weight * esc_fp) >> FP_BITS;
    true
}

impl Default for PpmdModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for PpmdModel {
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
