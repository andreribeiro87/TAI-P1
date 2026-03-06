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
//! * **Orders 2 and 3** use `HashMap<u16/u32, LaplaceEntry>` with lazy alloc.
//! * **Context keys are maintained incrementally**: `ctx1/ctx2/ctx3` are
//!   updated with a single shift+OR per symbol.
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
/// Maximum context order used by [`PpmModel`].
pub const MAX_ORDER: usize = 3;

use super::{ALPHABET_SIZE, NUM_SLOTS};
use super::{LaplaceEntry, build_alphabet, scale_blend_to_cumul};

/// Denominator cap shared with all other models in this crate.
///
/// The `arithmetic-coding` crate's 32-bit range coder keeps its working range
/// above `2^16` after renormalisation; `2^14 = 16 384` leaves comfortable
/// headroom for even the largest (257-slot) alphabet while fitting in a `u32`.
pub const MAX_DENOM: u32 = 1 << 14;

/// Maximum entries kept in the order-3 context map before new contexts are
/// silently dropped (both encoder and decoder skip them identically).
const MAX_CONTEXTS_ORDER3: usize = 500_000;


// ── PPM-lite model ────────────────────────────────────────────────────────────

/// PPM-lite model with count-weighted probability blending over orders 0–3.
///
/// Every context order — from 0 through 3 — uses a Laplace-initialised
/// [`LaplaceEntry`](super::ppm_common::LaplaceEntry) so the model naturally
/// smooths unseen symbols without an explicit escape mechanism.
///
/// Construct with [`PpmModel::new_with_active`] for compression/decompression
/// (both sides must use the same active-byte mask).  Use [`PpmModel::new`]
/// for tests where all 256 byte values should be available.
///
/// Both encoder and decoder will stay synchronised automatically via the
/// [`arithmetic_coding::Model::update`] calls made by the encoder/decoder
/// after every symbol.
pub struct PpmModel {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` means inactive.
    byte_to_slot: [u16; ALPHABET_SIZE],
    /// Maps slot index → raw byte value (length = `num_slots - 1`; EOF has no byte).
    slot_to_byte: Vec<u8>,

    /// Order-0 global frequency table (always present).
    entry0: LaplaceEntry,
    /// Order-1 tables — one per possible preceding byte, pre-allocated (256 entries).
    entries1: Box<[LaplaceEntry]>,
    /// Order-2 tables — keyed by the last 2 bytes packed as `u16`, lazy.
    entries2: HashMap<u16, LaplaceEntry>,
    /// Order-3 tables — keyed by the last 3 bytes packed as `u32`, lazy.
    entries3: HashMap<u32, LaplaceEntry>,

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
    pub fn new_with_active(active: &[bool; ALPHABET_SIZE]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_alphabet(active);

        let entries1: Box<[LaplaceEntry]> = (0..ALPHABET_SIZE)
            .map(|_| LaplaceEntry::new(num_slots))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,
            entry0: LaplaceEntry::new(num_slots),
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
        Self::new_with_active(&[true; ALPHABET_SIZE])
    }

    /// Rebuilds `self.cumul` by blending the matching context entries.
    ///
    /// Uses a fixed-size stack buffer so no heap allocation occurs on this
    /// hot path.  Delegates final integer scaling to [`scale_blend_to_cumul`].
    fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; NUM_SLOTS];
        let blend = &mut blend_arr[..ns];

        for (b, &c) in blend.iter_mut().zip(self.entry0.counts.iter()) {
            *b += c as u64;
        }

        if self.seen >= 1 {
            let e = &self.entries1[self.ctx1 as usize];
            for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                *b += c as u64;
            }
        }

        if self.seen >= 2 {
            if let Some(e) = self.entries2.get(&self.ctx2) {
                for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                    *b += c as u64;
                }
            } else {
                for b in blend.iter_mut() {
                    *b += 1;
                }
            }
        }

        if self.seen >= 3 {
            if let Some(e) = self.entries3.get(&self.ctx3) {
                for (b, &c) in blend.iter_mut().zip(e.counts.iter()) {
                    *b += c as u64;
                }
            } else {
                for b in blend.iter_mut() {
                    *b += 1;
                }
            }
        }

        scale_blend_to_cumul(blend, &mut self.cumul);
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
            self.entries2
                .entry(self.ctx2)
                .or_insert_with(|| LaplaceEntry::new(self.num_slots))
                .update(slot);
        }

        if self.seen >= 3 {
            let at_cap = self.entries3.len() >= MAX_CONTEXTS_ORDER3;
            match self.entries3.entry(self.ctx3) {
                std::collections::hash_map::Entry::Occupied(mut occ) => {
                    occ.get_mut().update(slot);
                }
                std::collections::hash_map::Entry::Vacant(vac) if !at_cap => {
                    let mut e = LaplaceEntry::new(self.num_slots);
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

crate::impl_ppm_model_trait!(PpmModel);
