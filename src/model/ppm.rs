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
//! ## Dynamic alphabet
//!
//! The number of coding slots is not fixed at 257.  Before compression the
//! caller scans the input, records which of the 256 byte values are actually
//! present, and constructs the model with only those `N` symbols plus one
//! EOF sentinel (`num_slots = N + 1`).  The active-byte bitmask is stored
//! in the compressed-file header so the decoder can reconstruct the identical
//! model.  Bytes that never appear in the file receive no probability mass,
//! improving the coding efficiency for files with small alphabets.
//!
//! ## Performance design
//!
//! * **Orders 0 and 1** use flat structures (no hashing): O(1) index lookup.
//! * **Orders 2 and 3** use `HashMap<u16/u32, FreqEntry>` with lazy alloc.
//! * **Context keys are maintained incrementally**: `ctx1/ctx2/ctx3` are
//!   updated with a single shift+OR per symbol.
//! * **One f64 reciprocal replaces N integer divisions** per symbol.
//!
//! ## Memory
//!
//! | Storage      | Entries            | Worst-case size |
//! |--------------|--------------------|-----------------|
//! | entry0       | 1 (global)         | ≈ N·2 B          |
//! | entries1     | 256 (eager)        | ≈ 256·N·2 B      |
//! | entries2     | ≤ 65 536 (lazy)    | ≈ 64K·N·2 B     |
//! | entries3     | ≤ 500 000 (capped) | ≈ 500K·N·2 B    |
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
/// headroom for even the largest (257-slot) alphabet while fitting in a `u32`.
pub const MAX_DENOM: u32 = 1 << 14;

/// Maximum entries kept in the order-3 context map before new contexts are
/// silently dropped (both encoder and decoder skip them identically).
const MAX_CONTEXTS_ORDER3: usize = 500_000;

// ── Active-alphabet helpers ─────────────────────────────────────────────────────

/// Derives the active-byte presence mask from raw input data.
///
/// Returns a `[bool; 256]` where `mask[b]` is `true` iff byte value `b`
/// appears at least once in `data`.
pub fn active_mask_from_data(data: &[u8]) -> [bool; 256] {
    let mut mask = [false; 256];
    for &b in data {
        mask[b as usize] = true;
    }
    mask
}

/// Encodes an active-byte mask as a `[u32; 256]` header frequency table.
///
/// `freq[i] = 1` means byte `i` is active; `0` means it is absent.  This
/// format re-uses the existing Order-0 frequency-table header slot.
pub fn mask_to_freq(mask: &[bool; 256]) -> [u32; 256] {
    let mut freq = [0u32; 256];
    for (i, &active) in mask.iter().enumerate() {
        freq[i] = active as u32;
    }
    freq
}

/// Reconstructs an active-byte mask from a header frequency table.
pub fn freq_to_mask(freq: &[u32; 256]) -> [bool; 256] {
    let mut mask = [false; 256];
    for (i, &f) in freq.iter().enumerate() {
        mask[i] = f != 0;
    }
    mask
}

// ── Per-context frequency entry ──────────────────────────────────────────────────

/// Per-context symbol frequency counts and running total.
///
/// Slot indices `0..num_slots-1` correspond to active byte values (in the
/// order defined by the model's `slot_to_byte` map); slot `num_slots - 1`
/// is the EOF sentinel.  All slots are initialised to 1 (Laplace smoothing).
/// When `total` reaches [`MAX_DENOM`] all counts are halved (floor, min 1)
/// before the new increment.
#[derive(Clone)]
struct FreqEntry {
    counts: Vec<u16>,
    total: u32,
}

impl FreqEntry {
    fn new_laplace(num_slots: usize) -> Self {
        Self {
            counts: vec![1; num_slots],
            total: num_slots as u32,
        }
    }

    /// Increments the count for `slot`, rescaling first if needed.
    fn update(&mut self, slot: usize) {
        if self.total >= MAX_DENOM {
            for c in self.counts.iter_mut() {
                *c = ((*c as u32 / 2).max(1)) as u16;
            }
            self.total = self.counts.iter().map(|&c| c as u32).sum();
        }
        self.counts[slot] += 1;
        self.total += 1;
    }
}

// ── PPM-lite model ────────────────────────────────────────────────────────────

/// PPM-lite model with count-weighted probability blending over orders 0–3.
///
/// Construct with [`PpmModel::new_with_active`] for compression/decompression
/// (both sides must use the same active-byte mask).  Use [`PpmModel::new`]
/// for tests where all 256 byte values should be available.
///
/// Both encoder and decoder will stay synchronised automatically via the
/// [`Model::update`] calls made by the encoder/decoder after every symbol.
pub struct PpmModel {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` means inactive.
    byte_to_slot: [u16; 256],
    /// Maps slot index → raw byte value (length = `num_slots - 1`; EOF has no byte).
    slot_to_byte: Vec<u8>,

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
    /// `cumul[i]` is the sum of blended integer weights for slot indices
    /// `0..i`.  `cumul[num_slots]` is the current denominator (≤ `MAX_DENOM`).
    cumul: Vec<u32>,
}

impl PpmModel {
    /// Creates a model that covers only the bytes flagged in `active`, plus
    /// the EOF sentinel.
    ///
    /// `active[i] == true` means byte value `i` is part of the alphabet.  Both
    /// the encoder and the decoder must be constructed with the same mask so
    /// their internal states remain identical.
    pub fn new_with_active(active: &[bool; 256]) -> Self {
        let mut byte_to_slot = [u16::MAX; 256];
        let mut slot_to_byte = Vec::new();
        for (b, &is_active) in active.iter().enumerate() {
            if is_active {
                byte_to_slot[b] = slot_to_byte.len() as u16;
                slot_to_byte.push(b as u8);
            }
        }
        let num_slots = slot_to_byte.len() + 1; // +1 for EOF

        let entries1: Box<[FreqEntry]> = (0..256)
            .map(|_| FreqEntry::new_laplace(num_slots))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,
            entry0: FreqEntry::new_laplace(num_slots),
            entries1,
            entries2: HashMap::new(),
            entries3: HashMap::new(),
            ctx1: 0,
            ctx2: 0,
            ctx3: 0,
            seen: 0,
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Creates a model covering all 256 byte values plus EOF (`num_slots = 257`).
    ///
    /// Intended for unit tests.  For compression or decompression use
    /// [`new_with_active`](Self::new_with_active) to avoid wasting probability
    /// mass on byte values absent from the input.
    pub fn new() -> Self {
        Self::new_with_active(&[true; 256])
    }

    /// Rebuilds `self.cumul` by blending the matching context entries.
    ///
    /// Uses a fixed-size stack buffer (`[u64; 257]`) so no heap allocation
    /// occurs on this hot path.
    fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        // Fixed-size stack accumulator — avoids a heap allocation per symbol.
        let mut blend_arr = [0u64; 257];
        let blend = &mut blend_arr[..ns];
        let mut blend_total: u64 = 0;

        // Order-0 — always present.
        for (b, &c) in blend.iter_mut().zip(self.entry0.counts.iter()) {
            *b += c as u64;
        }
        blend_total += self.entry0.total as u64;

        // Order-1.
        if self.seen >= 1 {
            let e = &self.entries1[self.ctx1 as usize];
            for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                *b += c as u64;
            }
            blend_total += e.total as u64;
        }

        // Order-2.
        if self.seen >= 2 {
            if let Some(e) = self.entries2.get(&self.ctx2) {
                for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                    *b += c as u64;
                }
                blend_total += e.total as u64;
            } else {
                for b in blend.iter_mut() {
                    *b += 1;
                }
                blend_total += ns as u64;
            }
        }

        // Order-3.
        if self.seen >= 3 {
            if let Some(e) = self.entries3.get(&self.ctx3) {
                for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                    *b += c as u64;
                }
                blend_total += e.total as u64;
            } else {
                for b in blend.iter_mut() {
                    *b += 1;
                }
                blend_total += ns as u64;
            }
        }

        // Scale into [1, MAX_DENOM]: reserve one unit per slot for the
        // mandatory minimum, distribute the rest with a single f64 reciprocal.
        let budget = (MAX_DENOM as u64 - ns as u64) as f64;
        let inv_total = if blend_total > 0 {
            budget / blend_total as f64
        } else {
            0.0
        };

        self.cumul[0] = 0;
        for i in 0..ns {
            let scaled = 1 + (blend[i] as f64 * inv_total) as u32;
            self.cumul[i + 1] = self.cumul[i] + scaled;
        }

        debug_assert!(
            self.cumul[ns] <= MAX_DENOM,
            "blended denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM,
        );
    }

    /// Updates all matching context tables then advances the incremental keys.
    fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };

        self.entry0.update(slot);

        if self.seen >= 1 {
            self.entries1[self.ctx1 as usize].update(slot);
        }

        if self.seen >= 2 {
            // Single lookup via entry API — avoids a redundant hash.
            self.entries2
                .entry(self.ctx2)
                .or_insert_with(|| FreqEntry::new_laplace(self.num_slots))
                .update(slot);
        }

        if self.seen >= 3 {
            // Pre-check capacity before acquiring the entry, since
            // `HashMap::len` cannot be called while an Entry is live.
            let at_cap = self.entries3.len() >= MAX_CONTEXTS_ORDER3;
            match self.entries3.entry(self.ctx3) {
                std::collections::hash_map::Entry::Occupied(mut occ) => {
                    occ.get_mut().update(slot);
                }
                std::collections::hash_map::Entry::Vacant(vac) if !at_cap => {
                    let mut e = FreqEntry::new_laplace(self.num_slots);
                    e.update(slot);
                    vac.insert(e);
                }
                _ => {}
            }
        }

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
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        // Binary search: O(log N) instead of O(N) linear scan.
        let idx = self.cumul.partition_point(|&c| c <= value).saturating_sub(1);
        if idx < self.num_slots - 1 {
            Some(self.slot_to_byte[idx])
        } else {
            None // EOF sentinel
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

// ── Unit tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_distribution(model: &PpmModel) {
        let ns = model.num_slots;
        for i in 0..ns - 1 {
            let byte = model.slot_to_byte[i];
            let range = model.probability(Some(&byte)).unwrap();
            assert!(
                range.start < range.end,
                "zero-width range for byte {byte:#04x}"
            );
            assert_eq!(
                model.symbol(range.start),
                Some(byte),
                "symbol round-trip failed for byte {byte:#04x}"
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
    fn initial_distribution_is_valid_full_alphabet() {
        let model = PpmModel::new();
        assert_valid_distribution(&model);
    }

    #[test]
    fn initial_distribution_is_valid_small_alphabet() {
        let mut active = [false; 256];
        for &b in b"abcde" {
            active[b as usize] = true;
        }
        let model = PpmModel::new_with_active(&active);
        assert_eq!(model.num_slots, 6); // 5 bytes + EOF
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
                "denominator {} exceeded MAX_DENOM after byte {byte:#04x}",
                model.denominator()
            );
        }
    }

    fn round_trip_with_model(data: &[u8], active: &[bool; 256]) -> Vec<u8> {
        use arithmetic_coding::{Decoder, Encoder};
        use bitstream_io::{BigEndian, BitReader, BitWrite, BitWriter};

        let mut bw = BitWriter::endian(Vec::new(), BigEndian);
        {
            let mut enc = Encoder::new(PpmModel::new_with_active(active), &mut bw);
            enc.encode_all(data.iter().copied())
                .expect("encoding must not fail for in-memory data");
        }
        bw.byte_align().unwrap();
        let bits = bw.into_writer();

        let br = BitReader::endian(std::io::Cursor::new(bits), BigEndian);
        let mut dec = Decoder::new(PpmModel::new_with_active(active), br);
        dec.decode_all().map(|r| r.unwrap()).collect()
    }

    fn round_trip(data: &[u8]) -> Vec<u8> {
        let mask = active_mask_from_data(data);
        round_trip_with_model(data, &mask)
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
    fn round_trip_small_alphabet() {
        let data = b"aaaaaaaaaaaaaaabbbbbbbbbbcccccccc";
        let mask = active_mask_from_data(data);
        let recovered = round_trip_with_model(data, &mask);
        assert_eq!(recovered, data);
        // Only 3 distinct bytes: num_slots should be 4
        let model = PpmModel::new_with_active(&mask);
        assert_eq!(model.num_slots, 4);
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
    fn mask_freq_round_trip() {
        let mask = active_mask_from_data(b"hello world");
        let freq = mask_to_freq(&mask);
        let recovered = freq_to_mask(&freq);
        assert_eq!(mask, recovered);
    }
}
