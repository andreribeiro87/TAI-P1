//! Fixed-order adaptive Markov byte models for arithmetic coding.
//!
//! # Overview
//!
//! Three model orders are available, all sharing the same design principles:
//!
//! | Model           | Context window | RAM (worst-case)       |
//! |-----------------|----------------|------------------------|
//! | [`Order1Model`] | last 1 byte    | ≈ 130 KB               |
//! | [`Order2Model`] | last 2 bytes   | ≈ 33 MB                |
//! | [`Order3Model`] | last 3 bytes   | ≤ 1 GB (lazy HashMap)  |
//!
//! ## Laplace smoothing
//!
//! Every `(context, symbol)` pair is initialised with count = 1.  This
//! guarantees a non-zero probability for every symbol in every context and
//! eliminates the need for back-off or escape codes.
//!
//! ## Adaptive rescaling
//!
//! When the cumulative frequency sum for a context reaches [`MAX_DENOM`], all
//! counts for that context are halved (floor division, minimum 1) before the
//! new count is added.  This keeps the denominator within the range the
//! arithmetic coder can handle.
//!
//! ## Context symmetry
//!
//! The context window is part of the model state and advances automatically
//! inside [`Model::update`].  Because the arithmetic-coding crate calls
//! `update` after every encoded *and* decoded symbol, both encoder and decoder
//! stay in identical state without storing any context information in the
//! compressed header.
//!
//! ## Credit
//!
//! The arithmetic-coding crate used for the range-coding stage is authored by
//! Jordan – <https://crates.io/crates/arithmetic-coding>.

use std::ops::Range;

use arithmetic_coding::Model;

/// Maximum cumulative frequency (denominator) allowed per context.
///
/// The 32-bit arithmetic coder maintains an internal range of at least `2^16`
/// after each renormalisation step, so `MAX_DENOM` must stay below that bound.
/// `2^14 = 16 384` matches the value used by [`crate::model::MAX_DENOM`] and
/// leaves comfortable headroom for all 257 probability slots.
pub const MAX_DENOM: u32 = 1 << 14;

/// Number of symbol slots per context: 256 byte values plus 1 EOF sentinel.
const NUM_SLOTS: usize = 257;

// ── Per-context frequency entry ───────────────────────────────────────────────

/// Per-context frequency counts and their running total.
///
/// `counts[0..=255]` correspond to byte values `0x00..=0xFF`.
/// `counts[256]` is reserved for the EOF sentinel (encoded as `None`).
///
/// Individual counts are stored as `u16`; the rescaling policy keeps each
/// value well below `u16::MAX` in practice.
#[derive(Clone)]
struct FreqEntry {
    counts: [u16; NUM_SLOTS],
    total: u32,
}

impl FreqEntry {
    /// Returns a new entry with Laplace smoothing (all counts initialised to 1).
    #[inline]
    fn laplace() -> Self {
        Self {
            counts: [1; NUM_SLOTS],
            total: NUM_SLOTS as u32,
        }
    }

    /// Returns the probability range `[lower, upper)` for `symbol`.
    ///
    /// `None` maps to the EOF sentinel at slot index 256.
    ///
    /// The probability of a symbol is `counts[idx] / total`; the range
    /// represents the corresponding sub-interval of `[0, total)`.
    #[inline]
    fn probability(&self, symbol: Option<&u8>) -> Range<u32> {
        let idx = symbol.map_or(NUM_SLOTS - 1, |&b| b as usize);
        let lower: u32 = self.counts[..idx].iter().map(|&c| c as u32).sum();
        lower..lower + self.counts[idx] as u32
    }

    /// Returns the symbol whose probability interval contains `value`.
    ///
    /// Returns `None` when `value` falls in the EOF sentinel interval.
    /// Performs a linear scan in O(256) — acceptable because this is called
    /// once per decoded symbol and the inner loop is branch-predictor-friendly.
    #[inline]
    fn symbol(&self, value: u32) -> Option<u8> {
        let mut acc = 0u32;
        for (i, &c) in self.counts.iter().enumerate() {
            acc += c as u32;
            if value < acc {
                return if i < 256 { Some(i as u8) } else { None };
            }
        }
        None
    }

    /// Increments the count for `symbol`, rescaling the entire entry first if
    /// `total` has already reached [`MAX_DENOM`].
    ///
    /// Rescaling halves every count (floor division) while keeping a minimum
    /// of 1, then recomputes `total` from scratch to avoid accumulated error.
    /// After rescaling the total is guaranteed to be strictly less than
    /// `MAX_DENOM`, so the subsequent increment keeps the invariant
    /// `total ≤ MAX_DENOM`.
    #[inline]
    fn update(&mut self, symbol: Option<&u8>) {
        if self.total >= MAX_DENOM {
            for c in self.counts.iter_mut() {
                *c = ((*c as u32) / 2).max(1) as u16;
            }
            self.total = self.counts.iter().map(|&c| c as u32).sum();
        }
        let idx = symbol.map_or(NUM_SLOTS - 1, |&b| b as usize);
        self.counts[idx] += 1;
        self.total += 1;
    }
}

// ── Order-1 model ─────────────────────────────────────────────────────────────

/// Adaptive first-order Markov model (bigram context).
///
/// Maintains one frequency table per byte value (256 tables total).  The
/// probability distribution for the next symbol is conditioned on the single
/// byte that was observed most recently.
///
/// The initial context is `0x00`; both encoder and decoder begin from the
/// same state and stay synchronised through the shared `update` calls.
///
/// **Memory footprint:** 256 × (257 × 2 + 4) bytes ≈ **130 KB** (heap).
pub struct Order1Model {
    tables: Box<[FreqEntry]>,
    ctx: u8,
}

impl Order1Model {
    /// Creates a new model with Laplace-smoothed priors and context `0x00`.
    pub fn new() -> Self {
        let tables = (0..256)
            .map(|_| FreqEntry::laplace())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { tables, ctx: 0 }
    }
}

impl Default for Order1Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for Order1Model {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        Ok(self.tables[self.ctx as usize].probability(symbol))
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        self.tables[self.ctx as usize].symbol(value)
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.tables[self.ctx as usize].total
    }

    fn update(&mut self, symbol: Option<&u8>) {
        self.tables[self.ctx as usize].update(symbol);
        if let Some(&b) = symbol {
            self.ctx = b;
        }
    }
}

// ── Order-2 model ─────────────────────────────────────────────────────────────

/// Packs two context bytes into a flat table index.
#[inline(always)]
fn order2_key(hi: u8, lo: u8) -> usize {
    (hi as usize) << 8 | lo as usize
}

/// Adaptive second-order Markov model (trigram context).
///
/// Maintains one frequency table per ordered pair of the two most recently
/// observed bytes (65 536 tables total).  Larger contexts allow sharper
/// predictions at the cost of higher memory usage.
///
/// The initial context is `(0x00, 0x00)`; both encoder and decoder begin from
/// identical state and stay synchronised automatically.
///
/// **Memory footprint:** 65 536 × (257 × 2 + 4) bytes ≈ **33 MB** (heap).
pub struct Order2Model {
    tables: Box<[FreqEntry]>,
    ctx_hi: u8,
    ctx_lo: u8,
}

impl Order2Model {
    /// Creates a new model with Laplace-smoothed priors and context `(0x00, 0x00)`.
    pub fn new() -> Self {
        let tables = (0..65536)
            .map(|_| FreqEntry::laplace())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            tables,
            ctx_hi: 0,
            ctx_lo: 0,
        }
    }
}

impl Default for Order2Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for Order2Model {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        Ok(self.tables[order2_key(self.ctx_hi, self.ctx_lo)].probability(symbol))
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        self.tables[order2_key(self.ctx_hi, self.ctx_lo)].symbol(value)
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.tables[order2_key(self.ctx_hi, self.ctx_lo)].total
    }

    fn update(&mut self, symbol: Option<&u8>) {
        self.tables[order2_key(self.ctx_hi, self.ctx_lo)].update(symbol);
        if let Some(&b) = symbol {
            self.ctx_hi = self.ctx_lo;
            self.ctx_lo = b;
        }
    }
}

// ── Order-3 model ─────────────────────────────────────────────────────────────

/// Maximum number of distinct 3-byte contexts held in [`Order3Model`].
///
/// At this limit the per-context data consumes at most
/// `MAX_ORDER3_CONTEXTS × 522 bytes ≈ 1 GB`.
const MAX_ORDER3_CONTEXTS: usize = 2_000_000;

/// Adaptive third-order Markov model (4-gram context).
///
/// Because 256³ = 16 777 216 possible contexts would require ≈ 8 GB of
/// pre-allocated memory, this model allocates frequency tables lazily using a
/// [`HashMap`].  Only 3-byte contexts that have actually been observed consume
/// memory.
///
/// When a context is encountered for the first time a fresh Laplace-smoothed
/// table is created and immediately updated with the current symbol.  Once the
/// table reaches [`MAX_ORDER3_CONTEXTS`] entries no new contexts are
/// registered; those unseen contexts use a read-only shared Laplace prior for
/// probability queries but are otherwise skipped during updates.
///
/// **Memory footprint:** at most `MAX_ORDER3_CONTEXTS × 522 bytes ≈ 1 GB`.
///
/// [`HashMap`]: std::collections::HashMap
pub struct Order3Model {
    tables: std::collections::HashMap<u32, FreqEntry>,
    fallback: FreqEntry,
    win: [u8; 3],
}

impl Order3Model {
    /// Creates a new model with an empty context map and context `(0, 0, 0)`.
    pub fn new() -> Self {
        Self {
            tables: std::collections::HashMap::new(),
            fallback: FreqEntry::laplace(),
            win: [0; 3],
        }
    }

    /// Encodes the current 3-byte window as a `u32` context key.
    #[inline(always)]
    fn context_key(&self) -> u32 {
        (self.win[0] as u32) << 16 | (self.win[1] as u32) << 8 | self.win[2] as u32
    }

    /// Advances the sliding context window by one byte.
    #[inline(always)]
    fn advance_window(&mut self, b: u8) {
        self.win[0] = self.win[1];
        self.win[1] = self.win[2];
        self.win[2] = b;
    }
}

impl Default for Order3Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for Order3Model {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let entry = self
            .tables
            .get(&self.context_key())
            .unwrap_or(&self.fallback);
        Ok(entry.probability(symbol))
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let entry = self
            .tables
            .get(&self.context_key())
            .unwrap_or(&self.fallback);
        entry.symbol(value)
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.tables
            .get(&self.context_key())
            .map_or(self.fallback.total, |e| e.total)
    }

    fn update(&mut self, symbol: Option<&u8>) {
        let key = self.context_key();
        if let Some(entry) = self.tables.get_mut(&key) {
            entry.update(symbol);
        } else if self.tables.len() < MAX_ORDER3_CONTEXTS {
            let mut entry = FreqEntry::laplace();
            entry.update(symbol);
            self.tables.insert(key, entry);
        }
        // At capacity with an unseen context: advance the window without
        // creating a new entry — the fallback Laplace prior is used on both
        // encoder and decoder sides, keeping them in sync.
        if let Some(&b) = symbol {
            self.advance_window(b);
        }
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_probability_symbol_inverse<M>(model: &M)
    where
        M: Model<B = u32, Symbol = u8>,
    {
        for byte in 0u8..=255 {
            let range = model.probability(Some(&byte)).unwrap();
            assert!(
                range.start < range.end,
                "zero-width probability range for byte {byte:#04x}"
            );
            assert_eq!(
                model.symbol(range.start),
                Some(byte),
                "symbol(range.start) round-trip failed for byte {byte:#04x}"
            );
        }
        let eof = model.probability(None).unwrap();
        assert!(eof.start < eof.end, "zero-width EOF probability range");
        assert_eq!(
            model.symbol(eof.start),
            None,
            "symbol(eof.start) should be None (EOF sentinel)"
        );
    }

    fn assert_denominator_bounded<M>(model: &M)
    where
        M: Model<B = u32, Symbol = u8>,
    {
        assert!(
            model.denominator() <= model.max_denominator(),
            "denominator {} exceeds max_denominator {}",
            model.denominator(),
            model.max_denominator()
        );
    }

    #[test]
    fn order1_initial_probability_symbol_inverse() {
        let model = Order1Model::new();
        assert_probability_symbol_inverse(&model);
        assert_denominator_bounded(&model);
    }

    #[test]
    fn order2_initial_probability_symbol_inverse() {
        let model = Order2Model::new();
        assert_probability_symbol_inverse(&model);
        assert_denominator_bounded(&model);
    }

    #[test]
    fn order3_initial_probability_symbol_inverse() {
        let model = Order3Model::new();
        assert_probability_symbol_inverse(&model);
        assert_denominator_bounded(&model);
    }

    #[test]
    fn freq_entry_rescaling_keeps_denominator_bounded() {
        let mut e = FreqEntry::laplace();
        for _ in 0..(MAX_DENOM * 3) as usize {
            e.update(Some(&0));
            assert!(
                e.total <= MAX_DENOM,
                "total {} exceeded MAX_DENOM {}",
                e.total,
                MAX_DENOM
            );
        }
    }

    #[test]
    fn order1_denominator_stays_bounded_under_load() {
        let mut model = Order1Model::new();
        for byte in (0u8..=255).cycle().take(100_000) {
            let _ = model.probability(Some(&byte)).unwrap();
            assert!(
                model.denominator() <= model.max_denominator(),
                "order-1 denominator exceeded max after byte {byte:#04x}"
            );
            model.update(Some(&byte));
        }
    }

    #[test]
    fn order2_denominator_stays_bounded_under_load() {
        let mut model = Order2Model::new();
        for byte in (0u8..=255).cycle().take(50_000) {
            let _ = model.probability(Some(&byte)).unwrap();
            assert!(model.denominator() <= model.max_denominator());
            model.update(Some(&byte));
        }
    }

    fn codec_round_trip<M>(data: &[u8], enc_model: M, dec_model: M) -> Vec<u8>
    where
        M: Model<B = u32, Symbol = u8, ValueError = std::convert::Infallible> + 'static,
    {
        use arithmetic_coding::{Decoder, Encoder};
        use bitstream_io::{BigEndian, BitReader, BitWrite, BitWriter};

        let mut bw = BitWriter::endian(Vec::new(), BigEndian);
        {
            let mut enc = Encoder::new(enc_model, &mut bw);
            enc.encode_all(data.iter().copied())
                .expect("encoding must not fail for in-memory data");
        }
        bw.byte_align().unwrap();
        let bits = bw.into_writer();

        let br = BitReader::endian(std::io::Cursor::new(bits), BigEndian);
        let mut dec = Decoder::new(dec_model, br);
        dec.decode_all().map(|r| r.unwrap()).collect()
    }

    #[test]
    fn order1_round_trip() {
        let data = b"hello order-1 markov world";
        let recovered = codec_round_trip(data, Order1Model::new(), Order1Model::new());
        assert_eq!(recovered, data);
    }

    #[test]
    fn order2_round_trip() {
        let data = b"second order markov model encodes this string losslessly";
        let recovered = codec_round_trip(data, Order2Model::new(), Order2Model::new());
        assert_eq!(recovered, data);
    }

    #[test]
    fn order3_round_trip() {
        let data = b"third order markov model - four-gram context - lossless round-trip";
        let recovered = codec_round_trip(data, Order3Model::new(), Order3Model::new());
        assert_eq!(recovered, data);
    }

    #[test]
    fn order1_round_trip_all_byte_values() {
        let data: Vec<u8> = (0u8..=255).collect();
        let recovered = codec_round_trip(&data, Order1Model::new(), Order1Model::new());
        assert_eq!(recovered, data);
    }

    #[test]
    fn order1_round_trip_repetitive() {
        let data: Vec<u8> = b"aaaaaaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbbcccccccc".to_vec();
        let recovered = codec_round_trip(&data, Order1Model::new(), Order1Model::new());
        assert_eq!(recovered, data);
    }

    #[test]
    fn order3_context_map_does_not_exceed_capacity() {
        let mut model = Order3Model::new();
        for i in 0u32..=(MAX_ORDER3_CONTEXTS as u32 + 100) {
            let b = (i % 256) as u8;
            model.update(Some(&b));
        }
        assert!(
            model.tables.len() <= MAX_ORDER3_CONTEXTS,
            "context map grew beyond MAX_ORDER3_CONTEXTS"
        );
    }
}
