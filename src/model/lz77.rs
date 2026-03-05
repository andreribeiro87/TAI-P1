//! LZ77-inspired probability model for arithmetic coding.
//!
//! Integrates an LZ77-style sliding-window / hash-chain match finder
//! directly into an adaptive probability model.  The "match byte" produced
//! by the match finder — the byte that previously *followed* the same
//! context in the history — is treated as an extra conditioning feature, in
//! the same spirit as LZMA's literal coder.
//!
//! ## Architecture
//!
//! ```text
//!                       ┌──────────────────────────────┐
//!  input stream ───────►│  sliding window (256 KB ring) │
//!                       │  + 3-byte hash chain          │
//!                       └───────────┬──────────────────┘
//!                                   │ match_byte  (predicted next byte)
//!                                   ▼
//!             ┌─────────────────────────────────────────┐
//!             │        three-level probability blend     │
//!             │                                         │
//!             │  L2: (match_byte, prev_byte) → counts   │  ← strongest
//!             │  L1: prev_byte              → counts   │
//!             │  L0: global Laplace fallback            │  ← weakest
//!             └──────────────────────┬──────────────────┘
//!                                    │ P(symbol)
//!                                    ▼
//!                           arithmetic coder
//! ```
//!
//! ## Match-byte semantics
//!
//! At step i the model computes a 3-byte rolling hash of the context
//! `buf[i-3..i]` and follows the hash chain into the history to find the
//! most-recently-seen position with the same 3-byte prefix.  The byte that
//! immediately *followed* that context in the past is the **match byte**:
//! LZMA's literal coder calls this the "matchByte".  If no 3-byte match is
//! found, the 2-byte hash table is consulted, and if that also misses, a
//! 1-byte context (the previous byte alone) is used.
//!
//! ## Probability blend (Method D + full exclusion)
//!
//! The same cascade used by [`PpmdModel`](super::ppmd::PpmdModel):
//!
//! ```text
//! esc_k = unique_k / (total_k + 1)          (Method D)
//! P(s)  = Σ_k  weight_k × (1 − esc_k) × count_k(s) / active_total_k
//! ```
//!
//! with full exclusion (symbols matched at level 2 do not contribute to
//! level 1 or 0).
//!
//! ## Memory layout
//!
//! | Structure             | Size                                   |
//! |-----------------------|----------------------------------------|
//! | Sliding window        | [`WINDOW_SIZE`] = 256 KB               |
//! | 3-byte hash table     | [`HASH3_SIZE`] × 4 B = 256 KB          |
//! | 3-byte hash chain     | [`WINDOW_SIZE`] × 4 B = 1 MB           |
//! | 2-byte hash table     | 64 K × 4 B = 256 KB                    |
//! | 1-byte frequency rows | 256 × [`ContextEntry`] ≈ 128 KB (N=256)|
//! | LZ context table      | ≤ 64 K × [`ContextEntry`] ≈ 32 MB      |
//! | Global entry          | [`LaplaceEntry`] ≈ 0.5 KB              |
//!
//! Total worst-case peak ≈ **34 MB** (N = 256 active bytes).
//!
//! ## Credit
//!
//! Range-coding stage: `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.
//! LZ77 algorithm: Abraham Lempel & Jacob Ziv (1977).
//! LZMA literal coder: Igor Pavlov — <https://www.7-zip.org/sdk.html>.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;

use arithmetic_coding::Model;

use super::{ALPHABET_SIZE, NUM_SLOTS};

// ── Window / hash parameters ─────────────────────────────────────────────────

/// Sliding-window size in bytes (must be a power of two).
///
/// 256 KB keeps peak RAM well below the 8 GB limit while capturing many
/// repetitive patterns.  Increase to `1 << 20` (1 MB) for better ratio on
/// very repetitive data at the cost of ~5× more hash-chain memory.
pub const WINDOW_SIZE: usize = 1 << 18; // 256 KB

/// Number of buckets in the primary 3-byte rolling-hash table (power of two).
const HASH3_SIZE: usize = 1 << 16; // 64 K

/// Mask derived from [`HASH3_SIZE`].
const HASH3_MASK: usize = HASH3_SIZE - 1;

/// Mask derived from [`WINDOW_SIZE`].
const WINDOW_MASK: usize = WINDOW_SIZE - 1;

/// Maximum chain-walk depth per symbol during match finding.
///
/// Deeper searches improve the match-byte hit rate at the cost of O(depth)
/// work per symbol.  64 is a good balance for most inputs.
const MAX_CHAIN_DEPTH: usize = 64;

/// Sentinel value meaning "no entry" in the hash chain.
///
/// Using `u32::MAX` keeps the chain arrays at 4 bytes/entry.
const NO_POS: u32 = u32::MAX;

/// Denominator cap: identical to the cap used across all models.
pub const MAX_DENOM: u32 = 1 << 14;

/// Fixed-point fractional bits for blending weights.
const FP_BITS: u32 = 24;

/// 1.0 in fixed-point.
const FP_ONE: u64 = 1u64 << FP_BITS;

/// Maximum entries in the LZ context table before new entries are silently
/// dropped (encoder and decoder skip them identically).
const MAX_LZ_CONTEXTS: usize = 65_536;

// ── Active-alphabet helpers ──────────────────────────────────────────────────

/// Returns a `[bool; ALPHABET_SIZE]` presence mask: `mask[b]` is `true` iff byte `b`
/// appears at least once in `data`.
pub fn active_mask_from_data(data: &[u8]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for &b in data {
        mask[b as usize] = true;
    }
    mask
}

/// Encodes an active-byte mask as a `[u32; ALPHABET_SIZE]` header table.
pub fn mask_to_freq(mask: &[bool; ALPHABET_SIZE]) -> [u32; ALPHABET_SIZE] {
    let mut freq = [0u32; ALPHABET_SIZE];
    for (i, &active) in mask.iter().enumerate() {
        freq[i] = active as u32;
    }
    freq
}

/// Reconstructs an active-byte mask from a header frequency table.
pub fn freq_to_mask(freq: &[u32; ALPHABET_SIZE]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for (i, &f) in freq.iter().enumerate() {
        mask[i] = f != 0;
    }
    mask
}

// ── Frequency entries ────────────────────────────────────────────────────────

/// Laplace-initialised global order-0 fallback entry (counts start at 1).
#[derive(Clone)]
struct LaplaceEntry {
    counts: Vec<u16>,
    total: u32,
}

impl LaplaceEntry {
    fn new(num_slots: usize) -> Self {
        Self {
            counts: vec![1u16; num_slots],
            total: num_slots as u32,
        }
    }

    fn update(&mut self, slot: usize) {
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

/// Non-Laplace frequency entry for the LZ context table (level 2).
///
/// `unique` tracks distinct seen slots; used for Method D escape estimation.
/// Uses `Box<[u16]>` instead of `Vec<u16>` to eliminate the surplus capacity
/// field — entries are never resized after creation.
///
/// **Level-1 (prev-byte) entries** are stored flat in [`Lz77Model`]
/// (fields `entries1_counts`, `entries1_unique`, `entries1_total`).
#[derive(Clone)]
struct ContextEntry {
    counts: Box<[u16]>,
    unique: u16,
    total: u32,
}

impl ContextEntry {
    fn new_empty(num_slots: usize) -> Self {
        Self {
            counts: vec![0u16; num_slots].into_boxed_slice(),
            unique: 0,
            total: 0,
        }
    }

    fn update(&mut self, slot: usize) {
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

// ── LZ77 model ───────────────────────────────────────────────────────────────

/// LZ77-inspired adaptive probability model.
///
/// Maintains a sliding-window history and a hash chain.  Before each symbol
/// is coded the model looks up the current context in the hash chain to
/// obtain a **match byte** — the byte that previously followed the same
/// 3-byte context — which conditions the probability distribution.
///
/// Construct with [`Lz77Model::new_with_active`] for both compression and
/// decompression (both sides must use the same active-byte mask).  Use
/// [`Lz77Model::new`] in unit tests.
pub struct Lz77Model {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` = inactive.
    byte_to_slot: [u16; ALPHABET_SIZE],
    /// Maps slot index → raw byte value (length = `num_slots − 1`).
    slot_to_byte: Vec<u8>,

    // ── Sliding window ---------------------------------------------------------
    /// Circular history buffer, size [`WINDOW_SIZE`].
    window: Box<[u8]>,
    /// Next write position in the circular buffer.
    window_pos: usize,
    /// Number of bytes written (capped at [`WINDOW_SIZE`] once full).
    window_fill: usize,

    // ── Hash chain -------------------------------------------------------------
    /// `hash3_head[h]` = most-recent absolute stream position with 3-byte hash `h`.
    ///
    /// Stored as a window-relative offset: `abs_pos & WINDOW_MASK`.
    hash3_head: Box<[u32]>,
    /// `hash3_chain[p & WINDOW_MASK]` = previous position with the same 3-byte hash.
    hash3_chain: Box<[u32]>,
    /// `hash2_head[b1 << 8 | b0]` = most-recent window position for 2-byte context.
    hash2_head: Box<[u32]>,

    // ── Probability tables -----------------------------------------------------
    /// Level-0: Laplace global fallback.
    entry0: LaplaceEntry,
    /// Level-1: one contiguous allocation of `256 × num_slots` u16 values.
    ///
    /// Context `ctx` occupies indices `ctx * num_slots .. (ctx+1) * num_slots`.
    /// This replaces 256 separate `Vec<u16>` heap allocations with one block.
    entries1_counts: Box<[u16]>,
    /// Distinct non-zero slot count per prev-byte context (length 256).
    entries1_unique: Box<[u16]>,
    /// Sum of counts per prev-byte context (length 256).
    entries1_total: Box<[u32]>,
    /// Level-2: LZ context table keyed by `(match_byte as u16) << 8 | prev_byte`.
    ///
    /// Lazily allocated; capped at [`MAX_LZ_CONTEXTS`] entries.
    entries_lz: HashMap<u16, ContextEntry>,

    // ── Per-symbol state -------------------------------------------------------
    /// Absolute stream position of the symbol most recently passed to `update`.
    stream_pos: u64,
    /// Previous byte value (used as level-1 context key).
    prev_byte: u8,
    /// Match byte derived from the hash chain (0 when no match found).
    match_byte: u8,
    /// Whether a valid match was found for the current position.
    has_match: bool,

    /// Cached cumulative distribution built by [`Self::rebuild_cumul`].
    cumul: Vec<u32>,
}

impl Lz77Model {
    /// Constructs a model covering only the bytes flagged `true` in `active`
    /// plus the EOF sentinel.
    pub fn new_with_active(active: &[bool; ALPHABET_SIZE]) -> Self {
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::new();
        for (b, &is_active) in active.iter().enumerate() {
            if is_active {
                byte_to_slot[b] = slot_to_byte.len() as u16;
                slot_to_byte.push(b as u8);
            }
        }
        let num_slots = slot_to_byte.len() + 1;

        let entries1_counts = vec![0u16; ALPHABET_SIZE * num_slots].into_boxed_slice();
        let entries1_unique = vec![0u16; ALPHABET_SIZE].into_boxed_slice();
        let entries1_total = vec![0u32; ALPHABET_SIZE].into_boxed_slice();

        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,
            window: vec![0u8; WINDOW_SIZE].into_boxed_slice(),
            window_pos: 0,
            window_fill: 0,
            hash3_head: vec![NO_POS; HASH3_SIZE].into_boxed_slice(),
            hash3_chain: vec![NO_POS; WINDOW_SIZE].into_boxed_slice(),
            hash2_head: vec![NO_POS; 65536].into_boxed_slice(),
            entry0: LaplaceEntry::new(num_slots),
            entries1_counts,
            entries1_unique,
            entries1_total,
            entries_lz: HashMap::new(),
            stream_pos: 0,
            prev_byte: 0,
            match_byte: 0,
            has_match: false,
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Constructs a model covering all 256 byte values plus EOF.
    ///
    /// Intended for unit tests.  For compression / decompression use
    /// [`new_with_active`](Self::new_with_active).
    pub fn new() -> Self {
        Self::new_with_active(&[true; ALPHABET_SIZE])
    }

    // ── Hash helpers ─────────────────────────────────────────────────────────

    /// Increments `slot` in the level-1 table for context `ctx`,
    /// rescaling first if the total has reached [`MAX_DENOM`].
    #[inline]
    fn update_e1(&mut self, ctx: usize, slot: usize) {
        if self.entries1_total[ctx] >= MAX_DENOM {
            let base = ctx * self.num_slots;
            let ns = self.num_slots;
            let mut new_total = 0u32;
            for i in 0..ns {
                let c = &mut self.entries1_counts[base + i];
                if *c > 0 {
                    *c = (*c / 2).max(1);
                    new_total += *c as u32;
                }
            }
            self.entries1_total[ctx] = new_total;
        }
        let c = &mut self.entries1_counts[ctx * self.num_slots + slot];
        if *c == 0 {
            self.entries1_unique[ctx] += 1;
        }
        *c += 1;
        self.entries1_total[ctx] += 1;
    }

    /// Computes a 3-byte rolling hash from bytes `(a, b, c)`.
    ///
    /// Uses a multiply-shift hash with a large prime multiplier for low
    /// collision probability.
    #[inline]
    fn hash3(a: u8, b: u8, c: u8) -> usize {
        let v = (a as u32) | ((b as u32) << 8) | ((c as u32) << 16);
        (v.wrapping_mul(0x9E37_79B9) >> 16) as usize & HASH3_MASK
    }

    /// Computes a 2-byte hash from bytes `(a, b)`.
    #[inline]
    fn hash2(a: u8, b: u8) -> usize {
        (a as usize) << 8 | (b as usize)
    }

    // ── Match finder ──────────────────────────────────────────────────────────

    /// Finds the match byte for the current stream position.
    ///
    /// Walks the 3-byte hash chain (fallback: 2-byte hash) to find the most
    /// recently seen identical context.  The byte immediately *after* that
    /// context in the history is returned as `(match_byte, true)`.
    ///
    /// Returns `(0, false)` when the window contains fewer than 2 bytes or no
    /// matching context is found within [`MAX_CHAIN_DEPTH`] steps.
    fn find_match_byte(&self) -> (u8, bool) {
        if self.window_fill < 2 {
            return (0, false);
        }

        let cur = self.window_pos; // position where the NEXT byte will land

        // ── 3-byte hash ──────────────────────────────────────────────────────
        if self.window_fill >= 3 {
            let b0 = self.window[(cur.wrapping_sub(3)) & WINDOW_MASK];
            let b1 = self.window[(cur.wrapping_sub(2)) & WINDOW_MASK];
            let b2 = self.window[(cur.wrapping_sub(1)) & WINDOW_MASK];
            let h = Self::hash3(b0, b1, b2);

            let mut candidate = self.hash3_head[h];
            let mut depth = 0usize;

            while candidate != NO_POS && depth < MAX_CHAIN_DEPTH {
                let cpos = candidate as usize & WINDOW_MASK;
                // Verify the 3-byte context actually matches.
                let cb0 = self.window[(cpos.wrapping_sub(3)) & WINDOW_MASK];
                let cb1 = self.window[(cpos.wrapping_sub(2)) & WINDOW_MASK];
                let cb2 = self.window[(cpos.wrapping_sub(1)) & WINDOW_MASK];
                if cb0 == b0 && cb1 == b1 && cb2 == b2 {
                    // The byte that followed is the one written at `cpos`.
                    return (self.window[cpos], true);
                }
                candidate = self.hash3_chain[cpos];
                depth += 1;
            }
        }

        // ── 2-byte hash fallback ─────────────────────────────────────────────
        let b0 = self.window[(cur.wrapping_sub(2)) & WINDOW_MASK];
        let b1 = self.window[(cur.wrapping_sub(1)) & WINDOW_MASK];
        let h2 = Self::hash2(b0, b1);
        let candidate2 = self.hash2_head[h2] as usize;

        if candidate2 != NO_POS as usize {
            return (self.window[candidate2 & WINDOW_MASK], true);
        }

        (0, false)
    }

    // ── Cumulative distribution ───────────────────────────────────────────────

    /// Rebuilds `cumul` using a three-level Method-D cascade with full exclusion.
    fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; NUM_SLOTS];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; NUM_SLOTS];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        // ── Level 2: (match_byte, prev_byte) context ─────────────────────────
        if self.has_match {
            let lz_key = (self.match_byte as u16) << 8 | self.prev_byte as u16;
            if let Some(e) = self.entries_lz.get(&lz_key) {
                apply_method_d(&e.counts, excl, ns, &mut weight, blend);
            }
        }

        // ── Level 1: prev_byte context ───────────────────────────────────────
        if weight > 0 {
            let ctx = self.prev_byte as usize;
            let base = ctx * ns;
            apply_method_d(&self.entries1_counts[base..base + ns], excl, ns, &mut weight, blend);
        }

        // ── Level 0: Laplace global fallback ─────────────────────────────────
        if weight > 0 {
            let mut active_total_0: u64 = 0;
            for s in 0..ns {
                if !excl[s] {
                    active_total_0 += self.entry0.counts[s] as u64;
                }
            }
            if active_total_0 > 0 {
                for s in 0..ns {
                    if !excl[s] {
                        blend[s] +=
                            weight * self.entry0.counts[s] as u64 / active_total_0;
                    }
                }
            } else {
                let per_slot = weight / ns as u64;
                for b in &mut blend[..ns] {
                    *b += per_slot;
                }
            }
        }

        // ── Scale to integers ─────────────────────────────────────────────────
        let blend_total: u64 = blend[..ns].iter().sum();
        let budget = MAX_DENOM as u64 - ns as u64;

        self.cumul[0] = 0;
        for i in 0..ns {
            let scaled = if blend_total > 0 {
                1 + ((blend[i] * budget) / blend_total) as u32
            } else {
                1
            };
            self.cumul[i + 1] = self.cumul[i] + scaled;
        }

        debug_assert!(
            self.cumul[ns] <= MAX_DENOM,
            "lz77: denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM,
        );
    }

    // ── Update ────────────────────────────────────────────────────────────────

    /// Updates frequency tables, advances the window, and refreshes the hash chain.
    fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };

        // Update frequency tables.
        self.entry0.update(slot);
        self.update_e1(self.prev_byte as usize, slot);

        if self.has_match {
            let lz_key = (self.match_byte as u16) << 8 | self.prev_byte as u16;
            let at_cap = self.entries_lz.len() >= MAX_LZ_CONTEXTS;
            match self.entries_lz.entry(lz_key) {
                Entry::Occupied(mut occ) => {
                    occ.get_mut().update(slot);
                }
                Entry::Vacant(vac) if !at_cap => {
                    let mut e = ContextEntry::new_empty(self.num_slots);
                    e.update(slot);
                    vac.insert(e);
                }
                _ => {}
            }
        }

        // Advance the window and update hash chains.
        if let Some(&b) = symbol {
            let wpos = self.window_pos;

            // 3-byte hash: the context ending here is (buf[wpos-2], buf[wpos-1], b).
            if self.window_fill >= 2 {
                let b0 = self.window[(wpos.wrapping_sub(2)) & WINDOW_MASK];
                let b1 = self.window[(wpos.wrapping_sub(1)) & WINDOW_MASK];
                let h3 = Self::hash3(b0, b1, b);
                // Prepend wpos to the chain.
                self.hash3_chain[wpos & WINDOW_MASK] = self.hash3_head[h3];
                self.hash3_head[h3] = wpos as u32;
            }

            // 2-byte hash: context (buf[wpos-1], b).
            if self.window_fill >= 1 {
                let b_prev = self.window[(wpos.wrapping_sub(1)) & WINDOW_MASK];
                let h2 = Self::hash2(b_prev, b);
                self.hash2_head[h2] = wpos as u32;
            }

            // Write b into the window.
            self.window[wpos & WINDOW_MASK] = b;
            self.window_pos = (wpos + 1) & WINDOW_MASK;
            self.window_fill = (self.window_fill + 1).min(WINDOW_SIZE);

            self.prev_byte = b;
            self.stream_pos += 1;

            // Find the match byte for the *next* symbol.
            let (mb, found) = self.find_match_byte();
            self.match_byte = mb;
            self.has_match = found;
        }
    }
}

/// Applies one level's Method D contribution to the blend with full exclusion.
///
/// Accepts the raw count slice `counts` directly (flat array slice for level-1
/// or `&entry.counts` for the LZ HashMap table).
/// Distributes `weight × (1 − esc)` among active unseen slots,
/// updates `weight`, and marks contributed slots as excluded.
#[inline]
fn apply_method_d(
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

impl Default for Lz77Model {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for Lz77Model {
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
        let idx = self.cumul.partition_point(|&c| c <= value).saturating_sub(1);
        if idx < self.num_slots - 1 {
            Some(self.slot_to_byte[idx])
        } else {
            None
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
