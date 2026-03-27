//! Shared infrastructure for all PPM-family probability models.
//!
//! This module centralises the primitives that are identical across
//! [`PpmModel`](ppm::PpmModel), [`PpmdModel`](ppmd::PpmdModel),
//! [`PpmzModel`](ppmz::PpmzModel), and
//! [`PpmStarModel`](ppmstar::PpmStarModel):
//!
//! * [`LaplaceEntry`] — order-0 / Laplace-initialised frequency table.
//! * [`ContextEntry`] — lazy per-context frequency table with unique tracking.
//! * [`build_alphabet`] — constructs `byte_to_slot` / `slot_to_byte` from an
//!   active-byte mask.
//! * [`scale_blend_to_cumul`] — integer-budget scaling of a blended weight
//!   array into a cumulative distribution bounded by [`MAX_DENOM`].
//! * [`impl_ppm_model_trait!`] — generates the `arithmetic_coding::Model`
//!   implementation (probability / symbol / denominator / update) for any
//!   PPM-family struct that exposes the standard fields and helper methods.

pub mod ppm;
pub mod ppmd;
pub mod ppmstar;
pub mod ppmz;

pub use ppm::PpmModel;
pub use ppmd::PpmdModel;
pub use ppmstar::PpmStarModel;
pub use ppmz::PpmzModel;

// Re-export shared constants so submodules can use `super::{…}` uniformly.
pub(crate) use super::{ALPHABET_SIZE, MAX_DENOM, NUM_SLOTS};

// ── Laplace-initialised frequency entry ──────────────────────────────────────

/// Order-0 global frequency entry, Laplace-initialised (all counts start at 1).
///
/// Used as the unconditional fallback in every PPM model.  When `total`
/// reaches [`MAX_DENOM`] all counts are halved (floor, minimum 1) so the
/// denominator stays in range for the arithmetic coder.
#[derive(Clone)]
pub(crate) struct LaplaceEntry {
    pub(crate) counts: Vec<u16>,
    pub(crate) total: u32,
}

impl LaplaceEntry {
    /// Allocates a new entry with `num_slots` slots, all initialised to 1.
    pub(crate) fn new(num_slots: usize) -> Self {
        Self {
            counts: vec![1u16; num_slots],
            total: num_slots as u32,
        }
    }

    /// Increments the count for `slot`, rescaling the table first if needed.
    pub(crate) fn update(&mut self, slot: usize) {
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

// ── Raw per-context frequency entry ──────────────────────────────────────────

/// Per-context frequency entry for orders ≥ 1: raw (non-Laplace) counts.
///
/// Slots begin at zero and `unique` tracks how many distinct slots have been
/// incremented at least once.  Both fields are used by escape estimators
/// (Method D, SEE).  Uses `Box<[u16]>` to avoid the extra capacity word from
/// `Vec<u16>` — entries are never resized after creation.
///
/// When `total` reaches [`MAX_DENOM`] non-zero counts are halved (minimum 1)
/// before the new increment.
#[derive(Clone)]
pub(crate) struct ContextEntry {
    pub(crate) counts: Box<[u16]>,
    /// Number of distinct slots with `counts[s] > 0`.
    pub(crate) unique: u16,
    pub(crate) total: u32,
}

impl ContextEntry {
    /// Allocates a new entry with `num_slots` slots, all initialised to 0.
    pub(crate) fn new_empty(num_slots: usize) -> Self {
        Self {
            counts: vec![0u16; num_slots].into_boxed_slice(),
            unique: 0,
            total: 0,
        }
    }

    /// Increments the count for `slot`, rescaling the table first if needed.
    pub(crate) fn update(&mut self, slot: usize) {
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

// ── Alphabet construction ─────────────────────────────────────────────────────

/// Builds the `byte_to_slot` / `slot_to_byte` tables from an active-byte mask.
///
/// Returns `(byte_to_slot, slot_to_byte, num_slots)` where:
/// * `byte_to_slot[b] == u16::MAX` → byte `b` is inactive.
/// * `slot_to_byte` lists active bytes in ascending order.
/// * `num_slots = slot_to_byte.len() + 1` (the extra slot is the EOF sentinel).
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
    let num_slots = slot_to_byte.len() + 1; // +1 for EOF sentinel
    (byte_to_slot, slot_to_byte, num_slots)
}

// ── Blend-to-cumulative scaling ───────────────────────────────────────────────

/// Scales a blended weight array into an integer cumulative distribution.
///
/// Guarantees that:
/// * Every slot receives at least 1 unit of probability mass.
/// * `cumul[blend.len()] ≤ MAX_DENOM`.
///
/// `blend.len()` must equal `num_slots`.  `cumul` must have length
/// `blend.len() + 1`.
///
/// The "budget" approach avoids the occasional rounding overflow that a
/// naïve `(count * MAX_DENOM) / total` formula produces.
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
        "ppm_common: blended denominator {} exceeded MAX_DENOM {}",
        cumul[ns],
        MAX_DENOM,
    );
}

// ── Model trait boilerplate macro ─────────────────────────────────────────────

/// Generates the `arithmetic_coding::Model` implementation for a PPM-family model.
///
/// The target struct must expose:
/// * Fields: `num_slots: usize`, `byte_to_slot: [u16; ALPHABET_SIZE]`,
///   `cumul: Vec<u32>`, `slot_to_byte: Vec<u8>`.
/// * Methods: `update_tables_and_advance(&mut self, symbol: Option<&u8>)` and
///   `rebuild_cumul(&mut self)`.
///
/// # Example
///
/// ```rust,ignore
/// impl_ppm_model_trait!(PpmzModel);
/// ```
#[doc(hidden)]
#[macro_export]
macro_rules! impl_ppm_model_trait {
    ($Model:ty) => {
        impl arithmetic_coding::Model for $Model {
            type B = u32;
            type Symbol = u8;
            type ValueError = std::convert::Infallible;

            fn probability(
                &self,
                symbol: Option<&u8>,
            ) -> Result<std::ops::Range<u32>, Self::ValueError> {
                let slot = match symbol {
                    None => self.num_slots - 1,
                    Some(&b) => self.byte_to_slot[b as usize] as usize,
                };
                Ok(self.cumul[slot]..self.cumul[slot + 1])
            }

            fn symbol(&self, value: u32) -> Option<u8> {
                let idx = self
                    .cumul
                    .partition_point(|&c| c <= value)
                    .saturating_sub(1);
                if idx < self.num_slots - 1 {
                    Some(self.slot_to_byte[idx])
                } else {
                    None
                }
            }

            fn max_denominator(&self) -> u32 {
                $crate::model::MAX_DENOM
            }

            fn denominator(&self) -> u32 {
                self.cumul[self.num_slots]
            }

            fn update(&mut self, symbol: Option<&u8>) {
                self.update_tables_and_advance(symbol);
                self.rebuild_cumul();
            }
        }
    };
}
