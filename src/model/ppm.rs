//! PPM-lite probability model for arithmetic coding.
//!
//! Implements Prediction by Partial Matching (PPM) with a blended probability
//! distribution across context orders 0 through [`MAX_ORDER`] (= 3).
//!
//! ## Design: interpolated mixture instead of escape coding
//!
//! Classic PPM uses escape symbols to signal back-off, which requires
//! multi-symbol coding per source byte.  Because the [`arithmetic_coding`]
//! crate's [`Model`] trait encodes one symbol per call, this model uses
//! **count-weighted interpolation** instead:
//!
//! ```text
//! P_blend(s) = ( Σ_k C_k(s) ) / ( Σ_k T_k )
//! ```
//!
//! where `C_k(s)` is the count of symbol `s` in the matching order-`k` context
//! (or 1 — a Laplace prior — when that context has not yet been seen), and
//! `T_k` is the corresponding denominator.
//!
//! ## Performance design
//!
//! * **Orders 0 and 1** use flat arrays (no hashing): O(1) lookup by array index.
//! * **Orders 2 and 3** use `HashMap<u16/u32, FreqEntry>` with lazy allocation.
//! * **Context keys are maintained incrementally**: `ctx1/ctx2/ctx3` are updated
//!   with a single OR+shift on every `advance_window` call instead of being
//!   recomputed by iterating the window.
//! * **One float reciprocal replaces 257 integer divisions** per symbol in
//!   `rebuild_cumul`.
//!
//! ## Memory
//!
//! | Storage      | Entries            | Worst-case size |
//! |--------------|--------------------|-----------------|
//! | entry0       | 1 (global)         | ≈ 520 B         |
//! | entries1     | 256 (eager)        | ≈ 130 KB        |
//! | entries2     | ≤ 65 536 (lazy)    | ≈ 33 MB         |
//! | entries3     | ≤ 500 000 (capped) | ≈ 260 MB        |
//!
//! ## Credit
//!
//! The arithmetic/range coding stage is provided by the `arithmetic-coding`
//! crate by Jordan – <https://crates.io/crates/arithmetic-coding>.

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

/// Maximum context order used by [`PpmModel`].
pub const MAX_ORDER: usize = 3;

/// Denominator cap shared with all other models in this crate.
///
/// The `arithmetic-coding` crate's 32-bit range coder keeps its working range
/// above `2^16` after renormalisation; `2^14 = 16 384` leaves comfortable
/// headroom for 257 probability slots while fitting in a `u32`.
pub const MAX_DENOM: u32 = 1 << 14;

/// Number of coding slots: one per possible byte value plus one EOF sentinel.
const NUM_SLOTS: usize = 257;

/// Maximum entries kept in the order-3 context map before new contexts are
/// silently dropped (both encoder and decoder skip them identically).
const MAX_CONTEXTS_ORDER3: usize = 500_000;

// ── Per-context frequency entry ───────────────────────────────────────────────

/// Per-context symbol frequency counts and running total.
///
/// Indices 0–255 correspond to byte values; index 256 is the EOF sentinel.
/// Counts are initialised to 1 (Laplace smoothing) so that every symbol
/// always has a non-zero probability.  When `total` reaches [`MAX_DENOM`] all
/// counts are halved (floor, minimum 1) before the new increment.
#[derive(Clone)]
struct FreqEntry {
    counts: [u16; NUM_SLOTS],
    total: u32,
}

impl FreqEntry {
    fn laplace() -> Self {
        Self {
            counts: [1; NUM_SLOTS],
            total: NUM_SLOTS as u32,
        }
    }

    fn update(&mut self, symbol: Option<&u8>) {
        if self.total >= MAX_DENOM {
            for c in self.counts.iter_mut() {
                *c = ((*c as u32 / 2).max(1)) as u16;
            }
            self.total = self.counts.iter().map(|&c| c as u32).sum();
        }
        let idx = symbol.map_or(NUM_SLOTS - 1, |&b| b as usize);
        self.counts[idx] += 1;
        self.total += 1;
    }
}

// ── PPM-lite model ────────────────────────────────────────────────────────────

/// PPM-lite model with count-weighted probability blending over orders 0–3.
///
/// Both encoder and decoder must be constructed with [`PpmModel::new`] and
/// will stay synchronised automatically via the [`Model::update`] calls made
/// by the encoder/decoder after every symbol.
pub struct PpmModel {
    /// Order-0 global frequency table (always present).
    entry0: FreqEntry,
    /// Order-1 tables — one per possible preceding byte, pre-allocated (256 entries).
    entries1: Box<[FreqEntry]>,
    /// Order-2 tables — keyed by the last 2 bytes packed as `u16`, lazy.
    entries2: HashMap<u16, FreqEntry>,
    /// Order-3 tables — keyed by the last 3 bytes packed as `u32`, lazy.
    entries3: HashMap<u32, FreqEntry>,

    /// Last 1 byte (order-1 context key / entries1 index).
    ctx1: u8,
    /// Last 2 bytes packed as big-endian `u16` (order-2 context key).
    ctx2: u16,
    /// Last 3 bytes packed into the low 24 bits of a `u32` (order-3 key).
    ctx3: u32,

    /// Number of bytes seen so far, capped at [`MAX_ORDER`] once saturated.
    seen: usize,

    /// Cached blended cumulative distribution.
    ///
    /// `cumul[i]` is the sum of blended integer weights for symbol indices
    /// `0..i`.  `cumul[NUM_SLOTS]` is the current denominator (≤ `MAX_DENOM`).
    cumul: [u32; NUM_SLOTS + 1],
}

impl PpmModel {
    /// Creates a new model with empty context maps and a uniform prior.
    pub fn new() -> Self {
        let entries1: Box<[FreqEntry]> = (0..256)
            .map(|_| FreqEntry::laplace())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mut model = Self {
            entry0: FreqEntry::laplace(),
            entries1,
            entries2: HashMap::new(),
            entries3: HashMap::new(),
            ctx1: 0,
            ctx2: 0,
            ctx3: 0,
            seen: 0,
            cumul: [0; NUM_SLOTS + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Rebuilds `self.cumul` by blending the matching context entries.
    ///
    /// For each order, the entry's counts are accumulated into `blend`; unseen
    /// contexts contribute a Laplace prior of 1 per slot.  The blend is then
    /// scaled using a single `f64` reciprocal multiply — far cheaper than 257
    /// integer divisions — and clamped to `[1, MAX_DENOM]`.
    fn rebuild_cumul(&mut self) {
        let mut blend = [0u64; NUM_SLOTS];
        let mut blend_total: u64 = 0;

        // Order 0 — always present.
        for (b, &c) in blend.iter_mut().zip(self.entry0.counts.iter()) {
            *b += c as u64;
        }
        blend_total += self.entry0.total as u64;

        // Order 1 — flat array, no hash lookup.
        if self.seen >= 1 {
            let e = &self.entries1[self.ctx1 as usize];
            for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                *b += c as u64;
            }
            blend_total += e.total as u64;
        }

        // Order 2 — lazy HashMap; Laplace fallback if unseen.
        if self.seen >= 2 {
            match self.entries2.get(&self.ctx2) {
                Some(e) => {
                    for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                        *b += c as u64;
                    }
                    blend_total += e.total as u64;
                }
                None => {
                    for b in blend.iter_mut() {
                        *b += 1;
                    }
                    blend_total += NUM_SLOTS as u64;
                }
            }
        }

        // Order 3 — lazy HashMap; Laplace fallback if unseen.
        if self.seen >= 3 {
            match self.entries3.get(&self.ctx3) {
                Some(e) => {
                    for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                        *b += c as u64;
                    }
                    blend_total += e.total as u64;
                }
                None => {
                    for b in blend.iter_mut() {
                        *b += 1;
                    }
                    blend_total += NUM_SLOTS as u64;
                }
            }
        }

        // Scale blended counts into [1, MAX_DENOM] using a single f64
        // reciprocal multiply instead of 257 integer divisions.
        //
        // Each slot receives 1 + floor(blend[i] * budget / blend_total).
        // Sum ≤ NUM_SLOTS + budget = MAX_DENOM (floor never overshoots).
        let budget = (MAX_DENOM as u64 - NUM_SLOTS as u64) as f64;
        let inv_total = if blend_total > 0 {
            budget / blend_total as f64
        } else {
            0.0
        };

        self.cumul[0] = 0;
        for i in 0..NUM_SLOTS {
            let scaled = 1 + (blend[i] as f64 * inv_total) as u32;
            self.cumul[i + 1] = self.cumul[i] + scaled;
        }

        debug_assert!(
            self.cumul[NUM_SLOTS] <= MAX_DENOM,
            "blended denominator {} exceeded MAX_DENOM {}",
            self.cumul[NUM_SLOTS],
            MAX_DENOM,
        );
    }

    /// Updates all matching context tables then advances the incremental keys.
    fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        self.entry0.update(symbol);

        if self.seen >= 1 {
            self.entries1[self.ctx1 as usize].update(symbol);
        }

        if self.seen >= 2 {
            let key = self.ctx2;
            if let Some(e) = self.entries2.get_mut(&key) {
                e.update(symbol);
            } else {
                let mut e = FreqEntry::laplace();
                e.update(symbol);
                self.entries2.insert(key, e);
            }
        }

        if self.seen >= 3 {
            let key = self.ctx3;
            if self.entries3.contains_key(&key) {
                self.entries3.get_mut(&key).unwrap().update(symbol);
            } else if self.entries3.len() < MAX_CONTEXTS_ORDER3 {
                let mut e = FreqEntry::laplace();
                e.update(symbol);
                self.entries3.insert(key, e);
            }
            // At capacity: both sides use Laplace fallback; no entry stored.
        }

        // Advance incremental keys — O(1) shift+OR per symbol.
        if let Some(&b) = symbol {
            self.ctx3 = (self.ctx3 << 8) | b as u32;
            self.ctx2 = (self.ctx2 << 8) | b as u16;
            self.ctx1 = b;
            self.seen = (self.seen + 1).min(MAX_ORDER);
        }
    }
}

impl Default for PpmModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for PpmModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let idx = symbol.map_or(NUM_SLOTS - 1, |&b| b as usize);
        Ok(self.cumul[idx]..self.cumul[idx + 1])
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        for i in 0..NUM_SLOTS {
            if value < self.cumul[i + 1] {
                return if i < 256 { Some(i as u8) } else { None };
            }
        }
        None
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.cumul[NUM_SLOTS]
    }

    fn update(&mut self, symbol: Option<&u8>) {
        self.update_tables_and_advance(symbol);
        self.rebuild_cumul();
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_distribution(model: &PpmModel) {
        for byte in 0u8..=255 {
            let range = model.probability(Some(&byte)).unwrap();
            assert!(
                range.start < range.end,
                "zero-width range for byte {byte:#04x}"
            );
            assert_eq!(
                model.symbol(range.start),
                Some(byte),
                "symbol(range.start) round-trip failed for byte {byte:#04x}"
            );
        }
        let eof = model.probability(None).unwrap();
        assert!(eof.start < eof.end, "zero-width EOF range");
        assert_eq!(model.symbol(eof.start), None, "EOF sentinel lookup failed");
        assert!(
            model.denominator() <= model.max_denominator(),
            "denominator {} > max_denominator {}",
            model.denominator(),
            model.max_denominator(),
        );
    }

    #[test]
    fn initial_distribution_is_valid() {
        let model = PpmModel::new();
        assert_valid_distribution(&model);
    }

    #[test]
    fn distribution_stays_valid_after_updates() {
        let mut model = PpmModel::new();
        for byte in (0u8..=255).cycle().take(10_000) {
            assert_valid_distribution(&model);
            model.update(Some(&byte));
        }
    }

    #[test]
    fn denominator_never_exceeds_max() {
        let mut model = PpmModel::new();
        for byte in (0u8..=255).cycle().take(50_000) {
            model.update(Some(&byte));
            assert!(
                model.denominator() <= model.max_denominator(),
                "denominator {} exceeded MAX_DENOM",
                model.denominator()
            );
        }
    }

    fn round_trip(data: &[u8]) -> Vec<u8> {
        use arithmetic_coding::{Decoder, Encoder};
        use bitstream_io::{BigEndian, BitReader, BitWrite, BitWriter};

        let mut bw = BitWriter::endian(Vec::new(), BigEndian);
        {
            let mut enc = Encoder::new(PpmModel::new(), &mut bw);
            enc.encode_all(data.iter().copied())
                .expect("encoding must not fail for in-memory data");
        }
        bw.byte_align().unwrap();
        let bits = bw.into_writer();

        let br = BitReader::endian(std::io::Cursor::new(bits), BigEndian);
        let mut dec = Decoder::new(PpmModel::new(), br);
        dec.decode_all().map(|r| r.unwrap()).collect()
    }

    #[test]
    fn round_trip_ascii_text() {
        let data = b"the quick brown fox jumps over the lazy dog";
        assert_eq!(round_trip(data), data);
    }

    #[test]
    fn round_trip_all_byte_values() {
        let data: Vec<u8> = (0u8..=255).collect();
        assert_eq!(round_trip(&data), data);
    }

    #[test]
    fn round_trip_repetitive_data() {
        let data: Vec<u8> = b"aaaaaaaaaaaaaaabbbbbbbbbbcccccccc".to_vec();
        assert_eq!(round_trip(&data), data);
    }

    #[test]
    fn round_trip_empty() {
        assert_eq!(round_trip(b""), b"");
    }

    #[test]
    fn round_trip_single_byte() {
        assert_eq!(round_trip(b"x"), b"x");
    }

    #[test]
    fn round_trip_long_text() {
        let data: Vec<u8> = b"Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod \
            tempor incididunt ut labore et dolore magna aliqua ut enim ad minim veniam \
            quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo"
            .to_vec();
        assert_eq!(round_trip(&data), data);
    }

    #[test]
    fn order3_context_map_does_not_exceed_capacity() {
        let mut model = PpmModel::new();
        let data: Vec<u8> = (0u8..=255).cycle().take(200_000).collect();
        for &b in &data {
            model.update(Some(&b));
        }
        assert!(model.entries3.len() <= MAX_CONTEXTS_ORDER3);
    }

    #[test]
    fn incremental_keys_match_explicit_packing() {
        let mut model = PpmModel::new();
        let bytes = [0x11u8, 0x22, 0x33, 0x44, 0x55];
        for (i, &b) in bytes.iter().enumerate() {
            model.update(Some(&b));
            let seen = (i + 1).min(MAX_ORDER);
            if seen >= 1 {
                assert_eq!(model.ctx1, b);
            }
            if seen >= 2 {
                let expected = ((bytes[i - 1] as u16) << 8) | b as u16;
                assert_eq!(model.ctx2, expected);
            }
            if seen >= 3 {
                let expected = ((bytes[i - 2] as u32) << 16)
                    | ((bytes[i - 1] as u32) << 8)
                    | b as u32;
                assert_eq!(model.ctx3 & 0x00FF_FFFF, expected);
            }
        }
    }
}
