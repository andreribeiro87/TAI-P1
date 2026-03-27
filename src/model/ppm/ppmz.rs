//! PPMZ probability model for arithmetic coding.
//!
//! Implements Prediction by Partial Matching with Secondary Escape Estimation
//! (SEE), adapting Charles Bloom's PPMZ algorithm to the single-symbol
//! [`Model`] interface provided by the `arithmetic-coding` crate.
//!
//! ## Algorithm overview
//!
//! ### PPM back-off with full exclusion
//!
//! Classic PPM C tries the highest-order context first.  If the symbol was
//! not seen there it emits an *escape* and tries the next lower order,
//! continuing until a match is found or order −1 (uniform) is reached.
//! Lower-order contributions *exclude* symbols already matched at higher
//! orders, so each symbol is coded at exactly one level.
//!
//! ### Adapting to the Model trait
//!
//! The `arithmetic-coding` [`Model`] trait produces a single probability
//! distribution per symbol; it cannot emit escape events.  We therefore use
//! the **interpolated-mixture** formulation, which is equivalent to the
//! cascade when escape probabilities are estimated correctly.
//!
//! For slot `s`, summing over orders k = MAX_ORDER down to 0:
//!
//! ```text
//! weight_k  =  Π_{j > k, ctx_j present, active_j > 0} esc_j
//! blend[s]  +=  weight_k × (1 − esc_k) × count_k(s) / active_total_k
//!              (only if s has count > 0 in ctx_k and s was not seen at any
//!               higher order — full exclusion)
//! ```
//!
//! Slots not seen at any of orders 1–3 fall back to the Laplace-initialised
//! order-0 entry weighted by the residual `weight`.
//!
//! ### Secondary Escape Estimation (SEE)
//!
//! The key PPMZ innovation: rather than computing the escape probability
//! from a simple formula (like PPMC Method C: `unique / (total + unique)`),
//! PPMZ maintains a second-level table indexed by statistics of the current
//! context.  The table accumulates observed hit/escape frequencies across all
//! contexts that share the same statistics bucket, giving a more accurate
//! empirical estimate.
//!
//! The SEE table is indexed by:
//! * `u = min(active_unique, SEE_U − 1)` — number of active unique symbols
//! * `r = min(active_total / (active_unique + 1), SEE_R − 1)` — average
//!   count per unique symbol (a proxy for context richness)
//!
//! Each cell stores `(hits, escapes)` and the escape probability is
//! `escapes / (hits + escapes)`.  Cells are primed with a small count so
//! the estimator starts with a reasonable prior.
//!
//! ## Dynamic alphabet
//!
//! Only byte values that actually appear in the file receive coding slots.
//! The active-byte mask is derived by [`active_mask_from_data`] during
//! compression and stored in the header; both sides build an identical model.
//!
//! ## Credit
//!
//! Range-coding stage: `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.
//! PPMZ algorithm: Charles Bloom — <https://www.cbloom.com/src/ppmz.html>.

use std::collections::hash_map::Entry;
use std::collections::HashMap;

use super::{build_alphabet, scale_blend_to_cumul, ContextEntry, LaplaceEntry};

/// Maximum context order used by [`PpmzModel`].
pub const MAX_ORDER: usize = 3;

/// Denominator cap shared with all models in this crate.
pub const MAX_DENOM: u32 = 1 << 14;

/// Maximum entries in the order-3 context map before new entries are dropped.
const MAX_CONTEXTS_ORDER3: usize = 500_000;

/// Number of unique-count rows in each SEE table.
const SEE_U: usize = 8;

/// Number of ratio columns in each SEE table.
const SEE_R: usize = 8;

/// Fixed-point fractional bits used for weight blending (24-bit precision).
const FP_BITS: u32 = 24;

/// 1.0 in fixed-point representation.
const FP_ONE: u64 = 1u64 << FP_BITS;

use super::{ALPHABET_SIZE, NUM_SLOTS};

// ── SEE (Secondary Escape Estimation) ───────────────────────────────────────

/// One cell in a SEE table: empirical hit / escape counts.
#[derive(Clone, Copy)]
struct SeeCell {
    /// Observed events where the symbol was found in the context (no escape).
    hits: u32,
    /// Observed events where the symbol was not found (escape to lower order).
    escapes: u32,
}

impl SeeCell {
    const fn primed() -> Self {
        Self {
            hits: 6,
            escapes: 2,
        }
    }

    #[inline]
    fn escape_prob_fp(self) -> u64 {
        let denom = (self.hits + self.escapes) as u64;
        if denom == 0 {
            return FP_ONE / 2;
        }
        ((self.escapes as u64) << FP_BITS) / denom
    }
}

/// Returns `(u_bucket, r_bucket)` for indexing into a SEE table.
///
/// * `u_bucket` = `min(unique, SEE_U − 1)`
/// * `r_bucket` = `min(active_total / (unique + 1), SEE_R − 1)`
#[inline]
fn see_index(unique: u16, active_total: u32) -> (usize, usize) {
    let u = (unique as usize).min(SEE_U - 1);
    let ratio = active_total / (unique as u32 + 1);
    let r = (ratio as usize).min(SEE_R - 1);
    (u, r)
}

/// A full SEE table for one context order.
type SeeTable = [[SeeCell; SEE_R]; SEE_U];

// ── PPMZ model ───────────────────────────────────────────────────────────────

/// PPMZ model: PPM C with full exclusion and Secondary Escape Estimation.
///
/// Construct with [`PpmzModel::new_with_active`] for both compression and
/// decompression; both sides must use the same active-byte mask so their
/// internal states stay identical.  Use [`PpmzModel::new`] in unit tests
/// when the full 256-byte alphabet is acceptable.
pub struct PpmzModel {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index (`u16::MAX` = inactive).
    byte_to_slot: [u16; ALPHABET_SIZE],
    /// Maps slot index → raw byte value (length = `num_slots − 1`).
    slot_to_byte: Vec<u8>,

    /// Order-0 Laplace entry: provides fallback probability for every slot.
    entry0: LaplaceEntry,
    /// Order-1 entries, one per preceding byte (256 pre-allocated).
    entries1: Box<[ContextEntry]>,
    /// Order-2 entries keyed by the last 2 bytes packed as `u16` (lazy).
    entries2: HashMap<u16, ContextEntry>,
    /// Order-3 entries keyed by the last 3 bytes in the low 24 bits of `u32` (lazy, capped).
    entries3: HashMap<u32, ContextEntry>,

    /// Incremental order-1 context key (last byte seen).
    ctx1: u8,
    /// Incremental order-2 context key (last 2 bytes, big-endian `u16`).
    ctx2: u16,
    /// Incremental order-3 context key (last 3 bytes, big-endian in low 24 bits).
    ctx3: u32,
    /// Number of bytes seen, capped at [`MAX_ORDER`] once saturated.
    seen: usize,

    /// SEE tables indexed as `see[order_idx]` where `order_idx` = 0/1/2 for orders 1/2/3.
    see: Box<[SeeTable; MAX_ORDER]>,

    /// Cached blended cumulative distribution.
    ///
    /// `cumul[i]` is the sum of integer weights for slots `0..i`.
    /// `cumul[num_slots]` is the current denominator (≤ [`MAX_DENOM`]).
    cumul: Vec<u32>,
}

impl PpmzModel {
    /// Creates a model covering only the bytes flagged `true` in `active`,
    /// plus the EOF sentinel.
    pub fn new_with_active(active: &[bool; ALPHABET_SIZE]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_alphabet(active);

        let entries1: Box<[ContextEntry]> = (0..ALPHABET_SIZE)
            .map(|_| ContextEntry::new_empty(num_slots))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,
            entry0: LaplaceEntry::new(num_slots),
            entries1,
            entries2: HashMap::new(),
            entries3: HashMap::new(),
            ctx1: 0,
            ctx2: 0,
            ctx3: 0,
            seen: 0,
            see: Box::new([
                [[SeeCell::primed(); SEE_R]; SEE_U],
                [[SeeCell::primed(); SEE_R]; SEE_U],
                [[SeeCell::primed(); SEE_R]; SEE_U],
            ]),
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Creates a model covering all `NUM_SLOTS` byte values plus EOF (`num_slots = NUM_SLOTS + 1`).
    ///
    /// Intended for unit tests.  For real compression use
    /// [`new_with_active`](Self::new_with_active).
    pub fn new() -> Self {
        Self::new_with_active(&[true; ALPHABET_SIZE])
    }

    /// Recomputes the cumulative distribution using the PPMZ cascade.
    ///
    /// Iterates from order 3 down to order 0 applying full exclusion and
    /// SEE-estimated escape weights, then scales into integers with a budget
    /// approach that guarantees the denominator never exceeds [`MAX_DENOM`].
    fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; NUM_SLOTS];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; NUM_SLOTS];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        // ── Order 3 ─────────────────────────────────────────────────────────
        if self.seen >= 3 {
            if let Some(e) = self.entries3.get(&self.ctx3) {
                let (active_unique, active_total) = count_active(e, excl, ns);
                if active_unique > 0 {
                    let (u, r) = see_index(active_unique, active_total);
                    let esc_fp = self.see[2][u][r].escape_prob_fp();
                    let match_w = (weight * (FP_ONE - esc_fp)) >> FP_BITS;
                    let at = active_total as u64;
                    for s in 0..ns {
                        if !excl[s] && e.counts[s] > 0 {
                            blend[s] += match_w * e.counts[s] as u64 / at;
                            excl[s] = true;
                        }
                    }
                    weight = (weight * esc_fp) >> FP_BITS;
                }
            }
        }

        // ── Order 2 ─────────────────────────────────────────────────────────
        if self.seen >= 2 {
            if let Some(e) = self.entries2.get(&self.ctx2) {
                let (active_unique, active_total) = count_active(e, excl, ns);
                if active_unique > 0 {
                    let (u, r) = see_index(active_unique, active_total);
                    let esc_fp = self.see[1][u][r].escape_prob_fp();
                    let match_w = (weight * (FP_ONE - esc_fp)) >> FP_BITS;
                    let at = active_total as u64;
                    for s in 0..ns {
                        if !excl[s] && e.counts[s] > 0 {
                            blend[s] += match_w * e.counts[s] as u64 / at;
                            excl[s] = true;
                        }
                    }
                    weight = (weight * esc_fp) >> FP_BITS;
                }
            }
        }

        // ── Order 1 ─────────────────────────────────────────────────────────
        if self.seen >= 1 {
            let e = &self.entries1[self.ctx1 as usize];
            let (active_unique, active_total) = count_active(e, excl, ns);
            if active_unique > 0 {
                let (u, r) = see_index(active_unique, active_total);
                let esc_fp = self.see[0][u][r].escape_prob_fp();
                let match_w = (weight * (FP_ONE - esc_fp)) >> FP_BITS;
                let at = active_total as u64;
                for s in 0..ns {
                    if !excl[s] && e.counts[s] > 0 {
                        blend[s] += match_w * e.counts[s] as u64 / at;
                        excl[s] = true;
                    }
                }
                weight = (weight * esc_fp) >> FP_BITS;
            }
        }

        // ── Order 0 (Laplace fallback) ───────────────────────────────────────
        {
            let mut active_total_0: u64 = 0;
            for s in 0..ns {
                if !excl[s] {
                    active_total_0 += self.entry0.counts[s] as u64;
                }
            }
            if active_total_0 > 0 && weight > 0 {
                for s in 0..ns {
                    if !excl[s] {
                        blend[s] += weight * self.entry0.counts[s] as u64 / active_total_0;
                    }
                }
            } else if weight > 0 {
                let per_slot = weight / ns as u64;
                for b in blend[..ns].iter_mut() {
                    *b += per_slot;
                }
            }
        }

        scale_blend_to_cumul(blend, &mut self.cumul);

        debug_assert!(
            self.cumul[ns] <= MAX_DENOM,
            "ppmz: blended denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM
        );
    }

    /// Updates SEE tables and context tables for `symbol`, then advances
    /// the incremental context keys.
    fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };

        // Update SEE tables first (based on pre-update context state) then
        // update context tables so both steps observe the same counts.

        if self.seen >= 3 {
            if let Some(e) = self.entries3.get(&self.ctx3) {
                let found = e.counts[slot] > 0;
                let unique = e.unique;
                let total = e.total;
                let (u, r) = see_index(unique, total);
                if found {
                    self.see[2][u][r].hits = self.see[2][u][r].hits.saturating_add(1);
                } else {
                    self.see[2][u][r].escapes = self.see[2][u][r].escapes.saturating_add(1);
                }
            }
        }

        if self.seen >= 2 {
            if let Some(e) = self.entries2.get(&self.ctx2) {
                let found = e.counts[slot] > 0;
                let unique = e.unique;
                let total = e.total;
                let (u, r) = see_index(unique, total);
                if found {
                    self.see[1][u][r].hits = self.see[1][u][r].hits.saturating_add(1);
                } else {
                    self.see[1][u][r].escapes = self.see[1][u][r].escapes.saturating_add(1);
                }
            }
        }

        if self.seen >= 1 {
            let e = &self.entries1[self.ctx1 as usize];
            let found = e.counts[slot] > 0;
            let unique = e.unique;
            let total = e.total;
            let (u, r) = see_index(unique, total);
            if found {
                self.see[0][u][r].hits = self.see[0][u][r].hits.saturating_add(1);
            } else {
                self.see[0][u][r].escapes = self.see[0][u][r].escapes.saturating_add(1);
            }
        }

        // Update context tables.
        self.entry0.update(slot);

        if self.seen >= 1 {
            self.entries1[self.ctx1 as usize].update(slot);
        }

        if self.seen >= 2 {
            self.entries2
                .entry(self.ctx2)
                .or_insert_with(|| ContextEntry::new_empty(self.num_slots))
                .update(slot);
        }

        if self.seen >= 3 {
            let at_cap = self.entries3.len() >= MAX_CONTEXTS_ORDER3;
            match self.entries3.entry(self.ctx3) {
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

        // Advance incremental context keys.
        if let Some(&b) = symbol {
            self.ctx3 = (self.ctx3 << 8) | b as u32;
            self.ctx2 = (self.ctx2 << 8) | b as u16;
            self.ctx1 = b;
            self.seen = (self.seen + 1).min(MAX_ORDER);
        }
    }
}

/// Counts non-excluded slots with non-zero count, returning `(unique, total)`.
#[inline]
fn count_active(entry: &ContextEntry, excl: &[bool], ns: usize) -> (u16, u32) {
    let mut unique: u16 = 0;
    let mut total: u32 = 0;
    for s in 0..ns {
        if !excl[s] && entry.counts[s] > 0 {
            unique += 1;
            total += entry.counts[s] as u32;
        }
    }
    (unique, total)
}

impl Default for PpmzModel {
    fn default() -> Self {
        Self::new()
    }
}

crate::impl_ppm_model_trait!(PpmzModel);
