//! LZ-family probability models for arithmetic coding.
//!
//! Groups [`Lz77Model`] and [`Lz78Model`] together and centralises their
//! shared infrastructure:
//!
//! * [`FP_BITS`] / [`FP_ONE`] — fixed-point arithmetic constants used by
//!   the blend-weight cascade in both models.
//! * [`build_alphabet`] — constructs `byte_to_slot` / `slot_to_byte` tables
//!   from an active-byte mask.
//! * [`scale_blend_to_cumul`] — budget-based integer scaling of a `u64`
//!   blend array into a cumulative distribution bounded by [`MAX_DENOM`].
//!
//! The coding stage is provided by the `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.

pub mod lz77;
pub mod lz78;

pub use lz77::Lz77Model;
pub use lz78::Lz78Model;

// Re-export shared constants so submodules can use `super::{…}` uniformly.
pub(crate) use super::{ALPHABET_SIZE, MAX_DENOM, NUM_SLOTS};

/// Fixed-point fractional bits for blend-weight arithmetic.
pub(crate) const FP_BITS: u32 = 24;

/// 1.0 in fixed-point (= `1 << FP_BITS`).
pub(crate) const FP_ONE: u64 = 1u64 << FP_BITS;

// ── Shared alphabet builder ───────────────────────────────────────────────────

/// Builds `byte_to_slot` / `slot_to_byte` lookup tables from an active-byte mask.
///
/// Returns `(byte_to_slot, slot_to_byte, num_slots)` where `num_slots`
/// includes one extra slot for the EOF sentinel.  `byte_to_slot[b] == u16::MAX`
/// means byte `b` is inactive.
pub(crate) fn build_alphabet(
    active: &[bool; ALPHABET_SIZE],
) -> ([u16; ALPHABET_SIZE], Vec<u8>, usize) {
    let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
    let mut slot_to_byte: Vec<u8> = Vec::new();
    for (b, &is_active) in active.iter().enumerate() {
        if is_active {
            byte_to_slot[b] = slot_to_byte.len() as u16;
            slot_to_byte.push(b as u8);
        }
    }
    let num_slots = slot_to_byte.len() + 1;
    (byte_to_slot, slot_to_byte, num_slots)
}

// ── Blend-to-cumulative scaling ───────────────────────────────────────────────

// ── Method D helper ──────────────────────────────────────────────────────────

/// Applies one Method D exclusion level to the blend accumulator.
///
/// Computes the escape probability from `counts`, mixes `weight × (1 − esc)`
/// into `blend` for every active non-excluded slot, marks those slots
/// excluded, and reduces `weight` by the escape factor.
/// When no active unseen slots exist the function returns immediately.
#[inline]
pub(crate) fn apply_method_d(
    counts: &[u16],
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
}

// ── Blend-to-cumulative scaling ───────────────────────────────────────────────

/// Scales a fixed-point `u64` blend array into an integer cumulative
/// distribution bounded by [`MAX_DENOM`].
///
/// Every slot receives at least 1 unit of probability mass.  `blend` must
/// have length `num_slots`; `cumul` must have length `blend.len() + 1`.
pub(crate) fn scale_blend_to_cumul(blend: &[u64], cumul: &mut [u32]) {
    let ns = blend.len();
    let blend_total: u64 = blend.iter().sum();
    let budget = MAX_DENOM as u64 - ns as u64;

    cumul[0] = 0;
    for i in 0..ns {
        let scaled = if blend_total > 0 {
            1 + ((blend[i] * budget) / blend_total) as u32
        } else {
            1
        };
        cumul[i + 1] = cumul[i] + scaled;
    }

    debug_assert!(
        cumul[ns] <= MAX_DENOM,
        "lz: blend denominator {} exceeded MAX_DENOM {}",
        cumul[ns],
        MAX_DENOM,
    );
}
