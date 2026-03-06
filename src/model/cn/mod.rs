//! Context-mixing (CMix / FxCmix) probability models for arithmetic coding.
//!
//! This module groups the two context-mixing models together and centralises
//! their shared infrastructure:
//!
//! * [`SubEntry`] — Laplace-initialised per-context frequency table used by
//!   every sub-model inside both CMix and FxCmix.
//!
//! The coding stage is provided by the `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.

pub mod cmix;
pub mod fxcmix;

pub use cmix::CMixModel;
pub use fxcmix::FxCmixModel;

// Re-export shared constants so submodules can use `super::{…}` uniformly.
pub(crate) use super::{ALPHABET_SIZE, MAX_DENOM, NUM_SLOTS};

/// Maximum order-3 context entries before new ones are silently dropped.
///
/// Both encoder and decoder apply the same cap, so they remain in sync.
pub(crate) const MAX_O3: usize = 200_000;

/// Maximum order-4 context entries before new ones are silently dropped.
pub(crate) const MAX_O4: usize = 150_000;

// ── Shared alphabet builder ───────────────────────────────────────────────────

/// Builds `byte_to_slot` / `slot_to_byte` tables from an active-byte mask.
///
/// Returns `(byte_to_slot, slot_to_byte, num_slots)` where `num_slots`
/// includes one extra slot for the EOF sentinel.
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

// ── Shared mixer utilities ────────────────────────────────────────────────────

/// Writes the softmax of `la` into `alpha` using the log-sum-exp trick.
///
/// Both slices must have the same length (= number of sub-models K).
#[inline]
pub(crate) fn softmax_into(la: &[f64], alpha: &mut [f64]) {
    let max_la = la.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0f64;
    for (i, &la_k) in la.iter().enumerate() {
        alpha[i] = (la_k - max_la).exp();
        sum += alpha[i];
    }
    let inv = 1.0 / sum;
    for a in alpha.iter_mut() {
        *a *= inv;
    }
}

/// Shifts `la` so its maximum element is 0.
///
/// Applied after each mixer update to prevent float underflow for
/// consistently-poor sub-models.
#[inline]
pub(crate) fn normalize_log_weights(la: &mut [f64]) {
    let max_la = la.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    for v in la.iter_mut() {
        *v -= max_la;
    }
}

// ── Shared blend-to-cumul quantiser ──────────────────────────────────────────

/// Quantises a float blend array into an integer cumulative distribution.
///
/// Guarantees every slot receives ≥ 1 unit of mass and the total
/// `cumul[blend.len()] ≤ MAX_DENOM`.  `cumul` must have length
/// `blend.len() + 1`.
pub(crate) fn blend_f64_to_cumul(blend: &[f64], cumul: &mut [u32]) {
    let ns = blend.len();
    let mut iw_arr = [0u32; NUM_SLOTS];
    let iw = &mut iw_arr[..ns];
    let mut total: u32 = 0;
    for s in 0..ns {
        let w = (blend[s] * MAX_DENOM as f64) as u32;
        iw[s] = w;
        total += w;
    }
    for s in 0..ns {
        if iw[s] == 0 {
            iw[s] = 1;
            total += 1;
        }
    }
    while total > MAX_DENOM {
        let max_idx = iw[..ns]
            .iter()
            .enumerate()
            .max_by_key(|(_, w)| *w)
            .map(|(i, _)| i)
            .unwrap();
        if iw[max_idx] > 1 {
            iw[max_idx] -= 1;
            total -= 1;
        } else {
            break;
        }
    }
    cumul[0] = 0;
    for s in 0..ns {
        cumul[s + 1] = cumul[s] + iw[s];
    }
}

// ── Shared per-context frequency entry ───────────────────────────────────────

/// Frequency counts and running total for one context slot.
///
/// Slot indices `0..num_slots-1` correspond to active byte values; the last
/// slot is the EOF sentinel.  Every slot starts at 1 (Laplace prior).
/// Counts are stored as `u16`; the rescaling policy keeps them well below
/// `u16::MAX`.
///
/// Used by every sub-model inside both [`CMixModel`] and [`FxCmixModel`].
pub(crate) struct SubEntry {
    pub(crate) counts: Vec<u16>,
    pub(crate) total: u32,
}

impl SubEntry {
    /// Allocates a new entry with `num_slots` slots, all initialised to 1.
    pub(crate) fn new_laplace(num_slots: usize) -> Self {
        Self {
            counts: vec![1u16; num_slots],
            total: num_slots as u32,
        }
    }

    /// Records a new observation at `slot`, rescaling first when needed.
    #[inline]
    pub(crate) fn observe(&mut self, slot: usize) {
        if self.total >= MAX_DENOM {
            let mut new_total = 0u32;
            for c in self.counts.iter_mut() {
                *c = ((*c as u32 / 2).max(1)) as u16;
                new_total += *c as u32;
            }
            self.total = new_total;
        }
        self.counts[slot] += 1;
        self.total += 1;
    }
}
