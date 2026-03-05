//! Adaptive order-0 model for arithmetic coding.
//!
//! An adaptive order-0 model maintains per-symbol frequency counts that are
//! updated after every symbol is encoded or decoded.  It starts with a uniform
//! prior (Laplace smoothing: every symbol, including the EOF sentinel, starts
//! with count 1) and increments the observed symbol's count after each call to
//! [`update`](arithmetic_coding::Model::update).
//!
//! When the running total would reach [`MAX_DENOM`] the counts are halved
//! (each still clamped to ≥ 1) and the cumulative table is rebuilt.  This
//! keeps the denominator within the bounds required by the `arithmetic-coding`
//! crate without ever zeroing out any symbol.
//!
//! This single-pass design requires no pre-scanning of the input, so it can
//! operate on arbitrary byte streams.  The encoder and decoder must start from
//! identical states; because the model is driven by the same symbol stream
//! they remain perfectly synchronised.
//!
//! Credit for the arithmetic/range coding stage:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::ops::Range;

use arithmetic_coding::Model;

use super::super::{ALPHABET_SIZE, NUM_SLOTS};

/// Initial frequency assigned to every symbol (Laplace / uniform prior).
const INITIAL_COUNT: u32 = 1;

/// Maximum allowed cumulative frequency (denominator cap).
///
/// The `arithmetic-coding` crate's `u32`-based coder asserts
/// `range >= max_denominator` before each symbol.  After renormalisation the
/// working range stays above `2^16`, so `MAX_DENOM` must not exceed that.
/// `2^14 = 16 384` matches the benchmark value used by the static model and
/// leaves comfortable room for 257 slots (each always ≥ 1).
pub const MAX_DENOM: u32 = 1 << 14;

/// Adaptive order-0 byte model with a uniform prior and incremental updates.
///
/// # Usage
///
/// Construct with [`AdaptiveOrder0Model::new`] (or `Default::default`) before
/// encoding **or** decoding.  Both sides must use identically-initialised
/// instances so their internal states remain synchronised.
///
/// The [`arithmetic_coding::Model::update`] method is called automatically by
/// the encoder/decoder after every symbol; you do not need to call it
/// yourself.
pub struct AdaptiveOrder0Model {
    /// Per-symbol frequency counts; index 256 is the EOF sentinel.
    counts: [u32; NUM_SLOTS],
    /// Prefix-sum table.  `cumul[i]` is the sum of `counts[0..i]`.
    /// `cumul[NUM_SLOTS]` is the live running total (the current denominator).
    cumul: [u32; NUM_SLOTS + 1],
}

impl AdaptiveOrder0Model {
    /// Creates a new model with a uniform prior.
    ///
    /// Every byte symbol and the EOF sentinel start with frequency
    /// [`INITIAL_COUNT`] (= 1), giving an initial denominator of 257.
    pub fn new() -> Self {
        let counts = [INITIAL_COUNT; NUM_SLOTS];
        let mut cumul = [0u32; NUM_SLOTS + 1];
        for i in 0..NUM_SLOTS {
            cumul[i + 1] = cumul[i] + counts[i];
        }
        Self { counts, cumul }
    }

    /// Rebuilds the cumulative table in full from [`counts`](Self::counts).
    fn rebuild_cumul(&mut self) {
        self.cumul[0] = 0;
        for i in 0..NUM_SLOTS {
            self.cumul[i + 1] = self.cumul[i] + self.counts[i];
        }
    }

    /// Halves every count (clamped to ≥ 1) and rebuilds the cumulative table.
    ///
    /// Called automatically when the total would reach [`MAX_DENOM`].
    fn rescale(&mut self) {
        for c in self.counts.iter_mut() {
            *c = (*c / 2).max(1);
        }
        self.rebuild_cumul();
    }
}

impl Default for AdaptiveOrder0Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for AdaptiveOrder0Model {
    type Symbol = u8;
    type ValueError = std::convert::Infallible;
    type B = u32;

    /// Returns the half-open probability range `[low, high)` for `symbol`.
    ///
    /// `None` encodes the EOF sentinel (index 256).  Ranges are over the
    /// current [`denominator`](Self::denominator).
    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let idx = symbol.map_or(ALPHABET_SIZE, |&b| b as usize);
        Ok(self.cumul[idx]..self.cumul[idx + 1])
    }

    /// The fixed precision cap used by the coder internals.
    ///
    /// This value never changes.  [`denominator`](Self::denominator) grows
    /// with each update but is always kept strictly below this cap.
    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    /// The live sum of all frequency counts.
    ///
    /// Starts at 257 (uniform prior) and grows by 1 per symbol until it
    /// approaches [`MAX_DENOM`], at which point a rescaling halves all counts.
    fn denominator(&self) -> u32 {
        self.cumul[NUM_SLOTS]
    }

    /// Returns the symbol whose probability interval contains `value`.
    ///
    /// `None` is returned when `value` falls in the EOF sentinel's range.
    fn symbol(&self, value: u32) -> Option<u8> {
        let idx = self
            .cumul
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        if idx >= ALPHABET_SIZE {
            None
        } else {
            Some(idx as u8)
        }
    }

    /// Increments the count for `symbol` and updates the cumulative table.
    ///
    /// An incremental O(n) shift is used rather than a full rebuild, so only
    /// the suffix of the cumulative array after the updated slot is touched.
    /// If the new total reaches [`MAX_DENOM`], [`rescale`](Self::rescale) is
    /// called before returning.
    fn update(&mut self, symbol: Option<&u8>) {
        let idx = symbol.map_or(ALPHABET_SIZE, |&b| b as usize);
        self.counts[idx] += 1;
        for i in (idx + 1)..=NUM_SLOTS {
            self.cumul[i] += 1;
        }
        if self.cumul[NUM_SLOTS] >= MAX_DENOM {
            self.rescale();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_prior_all_slots_equal_width() {
        let model = AdaptiveOrder0Model::new();
        for byte in 0u8..=255 {
            let r = model.probability(Some(&byte)).unwrap();
            assert_eq!(
                r.end - r.start,
                INITIAL_COUNT,
                "byte {byte} wrong initial width"
            );
        }
        let eof = model.probability(None).unwrap();
        assert_eq!(eof.end - eof.start, INITIAL_COUNT);
    }

    #[test]
    fn initial_denominator_equals_num_slots() {
        let model = AdaptiveOrder0Model::new();
        assert_eq!(model.denominator(), NUM_SLOTS as u32 * INITIAL_COUNT);
    }

    #[test]
    fn update_widens_observed_symbol_range() {
        let mut model = AdaptiveOrder0Model::new();
        let width_before = {
            let r = model.probability(Some(&b'a')).unwrap();
            r.end - r.start
        };
        model.update(Some(&b'a'));
        let width_after = {
            let r = model.probability(Some(&b'a')).unwrap();
            r.end - r.start
        };
        assert!(width_after > width_before);
    }

    #[test]
    fn denominator_never_exceeds_max() {
        let mut model = AdaptiveOrder0Model::new();
        for byte in (0u8..=255).cycle().take(100_000) {
            model.update(Some(&byte));
            assert!(
                model.denominator() < MAX_DENOM,
                "denominator {} reached MAX_DENOM",
                model.denominator()
            );
        }
    }

    #[test]
    fn ranges_partition_full_denominator() {
        let mut model = AdaptiveOrder0Model::new();
        for byte in b"hello world" {
            model.update(Some(byte));
        }
        let total: u32 = (0u8..=255)
            .map(|b| {
                let r = model.probability(Some(&b)).unwrap();
                r.end - r.start
            })
            .sum::<u32>()
            + {
                let r = model.probability(None).unwrap();
                r.end - r.start
            };
        assert_eq!(total, model.denominator());
    }

    #[test]
    fn symbol_is_inverse_of_probability() {
        let mut model = AdaptiveOrder0Model::new();
        for byte in b"the quick brown fox jumps over the lazy dog" {
            model.update(Some(byte));
        }
        for byte in 0u8..=255 {
            let r = model.probability(Some(&byte)).unwrap();
            assert_eq!(model.symbol(r.start), Some(byte));
        }
        let eof_r = model.probability(None).unwrap();
        assert_eq!(model.symbol(eof_r.start), None);
    }

    #[test]
    fn no_zero_width_ranges_after_many_rescales() {
        let mut model = AdaptiveOrder0Model::new();
        for byte in vec![0u8; 200_000] {
            model.update(Some(&byte));
        }
        for byte in 0u8..=255 {
            let r = model.probability(Some(&byte)).unwrap();
            assert!(
                r.start < r.end,
                "byte {byte} has zero-width range after rescaling"
            );
        }
        let eof = model.probability(None).unwrap();
        assert!(
            eof.start < eof.end,
            "EOF has zero-width range after rescaling"
        );
    }
}
