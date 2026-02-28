//! Order-0 static model for arithmetic coding.
//!
//! A static order-0 model counts the raw byte frequencies of the entire input
//! once, applies Laplace smoothing (each symbol starts at 1), scales the
//! frequencies to fit within [`MAX_DENOM`], and then uses those fixed
//! probabilities throughout the entire encoding or decoding pass.
//!
//! Because the model never adapts, the encoder and decoder must share the same
//! frequency table – which is stored verbatim in the compressed file header.
//!
//! This crate uses the [`arithmetic-coding`] crate (credit: Jordan
//! <https://crates.io/crates/arithmetic-coding>) for the actual range-coding
//! arithmetic.

use std::ops::Range;

use arithmetic_coding::Model;
use rayon::{
    iter::{
        IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator,
        ParallelIterator,
    },
    slice::ParallelSlice,
};

/// Number of coding slots: one per possible byte value plus one EOF sentinel.
const NUM_SLOTS: usize = 257;

/// Maximum allowed total frequency (denominator).
///
/// The `arithmetic-coding` crate's `u32`-based coder asserts
/// `range >= max_denominator` before encoding each symbol.  After
/// renormalization the range stays above `2^16`, so `MAX_DENOM` must never
/// exceed that value.  `2^14 = 16 384` matches the working benchmark value and
/// leaves plenty of room for 257 slots (256 bytes + EOF, each ≥ 1).
pub const MAX_DENOM: u32 = 1 << 14;

/// A static order-0 byte model.
///
/// Build the shared frequency table with [`Order0Model::build_frequencies`],
/// store it in the compressed file header, then construct the model for both
/// encoding and decoding with [`Order0Model::new`].
pub struct Order0Model {
    cumul: [u32; NUM_SLOTS + 1],
}

impl Order0Model {
    /// Scans `data` and returns a scaled 256-entry frequency table suitable
    /// for storing in the compressed-file header.
    ///
    /// Every byte symbol receives at least frequency 1 (Laplace smoothing) so
    /// that no symbol ever has a zero-probability range.  The EOF sentinel also
    /// receives frequency 1.  If the resulting total would exceed [`MAX_DENOM`]
    /// the counts are scaled down proportionally, preserving the minimum of 1.
    pub fn build_frequencies(data: &[u8]) -> [u32; 256] {
        let (raw, raw_total) = data
            .par_chunks(data.len() / rayon::current_num_threads().max(1))
            .fold(
                || ([1u64; 256], 0u64),
                |(mut local, mut total), chunk| {
                    for &byte in chunk {
                        local[byte as usize] += 1;
                    }
                    total += chunk.len() as u64;
                    (local, total)
                },
            )
            .reduce(
                || ([1u64; 256], 0u64),
                |(mut a, ta), (b, tb)| {
                    for i in 0..256 {
                        a[i] += b[i];
                    }
                    (a, ta + tb)
                },
            );

        let budget = (MAX_DENOM as u64) - 257;
        let mut freq = [0u32; 256];
        for (i, &r) in raw.iter().enumerate() {
            freq[i] = 1 + ((r * budget) / raw_total) as u32;
        }
        freq
    }

    /// Constructs the model from a pre-built 256-entry frequency table.
    ///
    /// The EOF sentinel is implicitly assigned frequency 1.  Use this
    /// constructor for both the encoder (after calling [`build_frequencies`])
    /// and the decoder (after reading the frequency table from the header).
    ///
    /// [`build_frequencies`]: Order0Model::build_frequencies
    pub fn new(data: &[u8]) -> Self {
        let freq = Self::build_frequencies(data);
        Self::new_freq(&freq)
    }

    pub fn new_freq(freq: &[u32; 256]) -> Self {
        let mut slots = [1u32; NUM_SLOTS];

        slots[..256]
            .par_iter_mut()
            .zip(freq.par_iter())
            .for_each(|(s, &f)| *s = f.max(1));

        let mut cumul = [0u32; NUM_SLOTS + 1];
        for i in 0..NUM_SLOTS {
            cumul[i + 1] = cumul[i] + slots[i];
        }

        Self { cumul }
    }
}

impl Model for Order0Model {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let idx = symbol.map_or(256, |&b| b as usize);
        Ok(self.cumul[idx]..self.cumul[idx + 1])
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let idx = self
            .cumul
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        if idx >= 256 {
            None // EOF sentinel
        } else {
            Some(idx as u8)
        }
    }

    fn max_denominator(&self) -> u32 {
        self.cumul[NUM_SLOTS]
    }

    fn denominator(&self) -> u32 {
        self.cumul[NUM_SLOTS]
    }

    fn update(&mut self, _symbol: Option<&u8>) {
        // Static model: probabilities are fixed after construction.
    }
}
