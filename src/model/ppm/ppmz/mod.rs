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

mod impl_ppmz;

use std::collections::HashMap;

use super::{build_alphabet, ContextEntry, LaplaceEntry, ALPHABET_SIZE};

pub const MAX_ORDER: usize = 3;

pub const MAX_DENOM: u32 = 1 << 14;

const MAX_CONTEXTS_ORDER3: usize = 500_000;

const SEE_U: usize = 8;

const SEE_R: usize = 8;

const FP_BITS: u32 = 24;

const FP_ONE: u64 = 1u64 << FP_BITS;

// ── SEE (Secondary Escape Estimation) ───────────────────────────────────────

#[derive(Clone, Copy)]
struct SeeCell {
    hits: u32,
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

#[inline]
fn see_index(unique: u16, active_total: u32) -> (usize, usize) {
    let u = (unique as usize).min(SEE_U - 1);
    let ratio = active_total / (unique as u32 + 1);
    let r = (ratio as usize).min(SEE_R - 1);
    (u, r)
}

type SeeTable = [[SeeCell; SEE_R]; SEE_U];

// ── PPMZ model ───────────────────────────────────────────────────────────────

/// PPMZ model: PPM C with full exclusion and Secondary Escape Estimation.
///
/// Construct with [`PpmzModel::new_with_alphabet`] for both compression and
/// decompression using the same active-byte mask.  Use [`PpmzModel::new`]
/// in unit tests.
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
    cumul: Vec<u32>,
}

impl PpmzModel {
    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_alphabet(alphabet);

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

    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }
}

impl Default for PpmzModel {
    fn default() -> Self {
        Self::new()
    }
}

crate::impl_ppm_model_trait!(PpmzModel);
