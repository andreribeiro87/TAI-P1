//! BWT (Burrows-Wheeler Transform) + order-1 adaptive Markov coder.
//!
//! This model is inspired by the M03 context-aware block-sort compression algorithm
//! invented by Michael Maniscalco and the bsc-m03 compressor by Ilya Grebnov
//! (<https://github.com/IlyaGrebnov/bsc-m03>).
//!
//! # Algorithm overview
//!
//! 1. **BWT transform** (in [`bwt_transform`]): sorts all cyclic rotations of the
//!    input block lexicographically and records the last column plus the *primary
//!    index* — the row that corresponds to the original text.  Adjacent characters
//!    in the BWT output tend to share the same preceding context, so order-1
//!    modelling achieves far better compression here than on the raw input.
//!
//! 2. **Order-1 adaptive Markov coder** ([`super::markov::Order1Model`]): the BWT
//!    output is fed to the same order-1 model used by the rest of the project.
//!
//! 3. **Inverse BWT** (in [`bwt_inverse`]): reconstructs the original block from
//!    the decoded BWT string and the stored primary index via standard LF-mapping
//!    in O(n) time.
//!
//! The primary index (a `u32` in little-endian byte order) is stored in
//! `Header::extra_data` (4 bytes) and is therefore available to the decompressor.

use std::ops::Range;

use arithmetic_coding::Model;

use super::{markov::Order1Model, ALPHABET_SIZE, MAX_DENOM};

// ── Cyclic suffix-array construction ─────────────────────────────────────────

/// Builds the cyclic suffix array of `text` using prefix-doubling (O(n log n)).
///
/// Returns a `Vec<u32>` where `sa[i]` is the starting position of the `i`-th
/// lexicographically smallest cyclic rotation.
fn cyclic_suffix_array(text: &[u8]) -> Vec<u32> {
    let n = text.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![0];
    }

    let mut rank: Vec<u32> = text.iter().map(|&b| b as u32).collect();
    let mut sa: Vec<u32> = (0..n as u32).collect();
    let mut tmp: Vec<u32> = vec![0; n];

    let mut gap = 1usize;
    loop {
        let rank_snap = rank.clone();
        sa.sort_unstable_by(|&a, &b| {
            let a = a as usize;
            let b = b as usize;
            let ra0 = rank_snap[a];
            let rb0 = rank_snap[b];
            if ra0 != rb0 {
                return ra0.cmp(&rb0);
            }
            rank_snap[(a + gap) % n].cmp(&rank_snap[(b + gap) % n])
        });

        tmp[sa[0] as usize] = 0;
        for i in 1..n {
            let prev = sa[i - 1] as usize;
            let cur = sa[i] as usize;
            let equal = rank_snap[cur] == rank_snap[prev]
                && rank_snap[(cur + gap) % n] == rank_snap[(prev + gap) % n];
            tmp[cur] = tmp[prev] + if equal { 0 } else { 1 };
        }
        rank.copy_from_slice(&tmp);

        if rank[sa[n - 1] as usize] as usize == n - 1 {
            break;
        }
        gap <<= 1;
        if gap >= n {
            break;
        }
    }
    sa
}

// ── Forward BWT ──────────────────────────────────────────────────────────────

/// Applies the cyclic Burrows-Wheeler Transform to `data`.
///
/// Returns `(bwt_output, primary_index)` where `primary_index` is the row in
/// the sorted rotation matrix that starts with the original text (i.e. the
/// rotation starting at position 0).
pub fn bwt_transform(data: &[u8]) -> (Vec<u8>, u32) {
    let n = data.len();
    if n == 0 {
        return (vec![], 0);
    }
    if n == 1 {
        return (data.to_vec(), 0);
    }

    let sa = cyclic_suffix_array(data);
    let primary_index = sa.iter().position(|&s| s == 0).unwrap() as u32;
    let bwt: Vec<u8> = sa
        .iter()
        .map(|&s| {
            let pos = s as usize;
            data[if pos == 0 { n - 1 } else { pos - 1 }]
        })
        .collect();
    (bwt, primary_index)
}

// ── Inverse BWT ──────────────────────────────────────────────────────────────

/// Reconstructs the original data from a cyclic BWT string and its primary index.
///
/// Uses standard LF-mapping in O(n).
pub fn bwt_inverse(bwt: &[u8], primary_index: u32) -> Vec<u8> {
    let n = bwt.len();
    if n == 0 {
        return vec![];
    }

    let pi = primary_index as usize;

    let mut cnt = [0u32; ALPHABET_SIZE];
    for &b in bwt {
        cnt[b as usize] += 1;
    }

    let mut c = [0u32; ALPHABET_SIZE + 1];
    for i in 0..ALPHABET_SIZE {
        c[i + 1] = c[i] + cnt[i];
    }

    let mut occ = [0u32; ALPHABET_SIZE];
    let mut lf = vec![0u32; n];
    for (i, &b) in bwt.iter().enumerate() {
        let b = b as usize;
        lf[i] = c[b] + occ[b];
        occ[b] += 1;
    }

    let mut result = vec![0u8; n];
    let mut pos = pi;
    for j in (0..n).rev() {
        result[j] = bwt[pos];
        pos = lf[pos] as usize;
    }
    result
}

// ── BwtM03Model ───────────────────────────────────────────────────────────────

/// BWT block-sort + order-1 adaptive Markov arithmetic coder.
///
/// The BWT groups positions that share the same one-byte context into runs,
/// which the order-1 Markov model can exploit for high compression ratios at
/// modest memory cost (~130 KB for the context table).
///
/// Streaming [`Model`] methods delegate to the inner [`Order1Model`]; block-level
/// preprocessing and postprocessing are handled by [`Self::preprocess`] and
/// [`Self::postprocess`], which are called by the compress/decompress pipelines
/// *before* the symbol-by-symbol arithmetic coding loop.
pub struct BwtM03Model {
    inner: Order1Model,
}

impl Default for BwtM03Model {
    fn default() -> Self {
        Self {
            inner: Order1Model::new(),
        }
    }
}

impl BwtM03Model {
    /// Creates a new [`BwtM03Model`] with flat initial probabilities.
    pub fn new() -> Self {
        Self::default()
    }

    /// Applies the BWT to `data` and returns `(bwt_output, primary_index_bytes)`.
    ///
    /// `primary_index_bytes` is a 4-byte little-endian `u32` stored in
    /// `Header::extra_data`.
    pub fn preprocess(data: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let (bwt, pi) = bwt_transform(data);
        (bwt, pi.to_le_bytes().to_vec())
    }

    /// Inverts the BWT on `data` using the primary index stored in `extra`.
    ///
    /// `extra` must be exactly 4 bytes (little-endian `u32`).
    pub fn postprocess(data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        assert!(extra.len() >= 4, "BwtM03: extra_data must be at least 4 bytes");
        let pi = u32::from_le_bytes([extra[0], extra[1], extra[2], extra[3]]);
        bwt_inverse(&data, pi)
    }
}

impl Model for BwtM03Model {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        self.inner.probability(symbol)
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        self.inner.symbol(value)
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.inner.denominator()
    }

    fn update(&mut self, symbol: Option<&u8>) {
        self.inner.update(symbol)
    }
}

// CompressModel is implemented via impl_adaptive_compress_model!(BwtM03Model) in mod.rs

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bwt_round_trip_empty() {
        let (bwt, pi) = bwt_transform(b"");
        let recovered = bwt_inverse(&bwt, pi);
        assert_eq!(recovered, b"");
    }

    #[test]
    fn bwt_round_trip_single_byte() {
        let (bwt, pi) = bwt_transform(b"a");
        let recovered = bwt_inverse(&bwt, pi);
        assert_eq!(recovered, b"a");
    }

    #[test]
    fn bwt_round_trip_classic() {
        let input = b"mississippi";
        let (bwt, pi) = bwt_transform(input);
        let recovered = bwt_inverse(&bwt, pi);
        assert_eq!(&recovered, input);
    }

    #[test]
    fn bwt_round_trip_all_same() {
        let input = b"aaaaaaaaaa";
        let (bwt, pi) = bwt_transform(input);
        let recovered = bwt_inverse(&bwt, pi);
        assert_eq!(&recovered, input);
    }

    #[test]
    fn bwt_round_trip_binary() {
        let input: Vec<u8> = (0u8..=255).collect();
        let (bwt, pi) = bwt_transform(&input);
        let recovered = bwt_inverse(&bwt, pi);
        assert_eq!(recovered, input);
    }

    #[test]
    fn bwt_round_trip_longer_text() {
        let input = b"the quick brown fox jumps over the lazy dog";
        let (bwt, pi) = bwt_transform(input);
        let recovered = bwt_inverse(&bwt, pi);
        assert_eq!(&recovered, input);
    }

    #[test]
    fn preprocess_postprocess_round_trip() {
        let input = b"abracadabra";
        let (transformed, extra) = BwtM03Model::preprocess(input);
        let recovered = BwtM03Model::postprocess(transformed, &extra);
        assert_eq!(&recovered, input);
    }

    #[test]
    fn preprocess_postprocess_repeated_pattern() {
        let input: Vec<u8> = b"abcabc".repeat(100);
        let (transformed, extra) = BwtM03Model::preprocess(&input);
        let recovered = BwtM03Model::postprocess(transformed, &extra);
        assert_eq!(recovered, input);
    }
}
